"""Phase 11 Transaction-Cost-Aware Backtesting, Calibration & Model Drift Monitoring."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from alphasense.models.baseline import LinearRegressionForecaster, RandomForestForecaster
from alphasense.models.evaluation import (
    evaluate_model_walk_forward,
    generate_walk_forward_splits,
)
from alphasense.models.features import build_supervised_dataset
from alphasense.providers.base import Exchange, HistoricalSeries
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import canonicalize_symbol
from alphasense.risk.drawdown import compute_drawdown_metrics


class IndianTransactionCostModel(BaseModel):
    """Realistic Indian equity delivery/swing transaction cost & slippage model."""

    brokerage_pct: float = Field(default=0.0003, ge=0.0)  # 0.03%
    brokerage_cap_inr: float = Field(default=20.0, ge=0.0)  # Rs 20 flat cap per order
    stt_pct: float = Field(default=0.001, ge=0.0)  # 0.1% Securities Transaction Tax (delivery)
    exchange_txn_pct: float = Field(default=0.0000325, ge=0.0)
    sebi_fee_pct: float = Field(default=0.000001, ge=0.0)
    stamp_duty_buy_pct: float = Field(default=0.00015, ge=0.0)
    gst_on_fees_pct: float = Field(default=0.18, ge=0.0)
    slippage_bps: float = Field(default=5.0, ge=0.0)

    def estimate_order_cost_inr(self, order_value_inr: float, is_buy: bool) -> float:
        """Compute total rupee friction (brokerage + taxes + slippage) for one order."""
        if order_value_inr <= 0.0:
            return 0.0
        brokerage = min(self.brokerage_cap_inr, order_value_inr * self.brokerage_pct)
        exchange_fee = order_value_inr * self.exchange_txn_pct
        sebi_fee = order_value_inr * self.sebi_fee_pct
        gst = (brokerage + exchange_fee + sebi_fee) * self.gst_on_fees_pct
        stt = order_value_inr * self.stt_pct
        stamp = order_value_inr * self.stamp_duty_buy_pct if is_buy else 0.0
        slippage = order_value_inr * (self.slippage_bps / 10_000.0)
        return round(brokerage + exchange_fee + sebi_fee + gst + stt + stamp + slippage, 2)


class BacktestRequest(BaseModel):
    """API request payload to backtest a strategy against Buy-and-Hold & Nifty 50."""

    symbol: str = "RELIANCE"
    exchange: Exchange = Exchange.NSE
    period: str = "2y"
    strategy: str = Field(default="momentum_ema_rsi", pattern="^(momentum_ema_rsi|ml_ridge)$")
    initial_capital_inr: float = Field(default=100_000.0, ge=1_000.0)
    cost_model: IndianTransactionCostModel = Field(default_factory=IndianTransactionCostModel)


class EquityCurvePoint(BaseModel):
    """Sampled equity curve point comparing strategy vs. Buy-and-Hold."""

    date_utc: datetime
    strategy_value_inr: float
    buy_hold_value_inr: float


class BacktestReport(BaseModel):
    """Transaction-cost-aware backtesting summary vs. benchmarks."""

    symbol: str
    strategy: str
    initial_capital_inr: float
    final_equity_inr: float
    total_return_pct: float
    cagr_pct: float
    sharpe_ratio: Optional[float] = None
    max_drawdown_pct: float
    win_rate_pct: float
    trades_executed: int
    total_transaction_costs_inr: float
    benchmark_buy_hold_return_pct: float
    benchmark_nifty_return_pct: Optional[float] = None
    excess_vs_buy_hold_pct: float
    equity_curve: list[EquityCurvePoint] = Field(default_factory=list)
    disclaimer: str = (
        "Backtested performance includes modeled brokerage, STT, taxes, and slippage, "
        "but past historical simulation does not guarantee future live results."
    )


class CalibrationBin(BaseModel):
    """Reliability bin comparing predicted probability vs. realized positive-return rate."""

    bin_label: str
    sample_count: int
    avg_predicted_prob: float
    realized_positive_rate: float


class ModelDriftReport(BaseModel):
    """Out-of-sample calibration and rolling error-drift monitoring report."""

    symbol: str
    model_name: str
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    oos_samples: int
    baseline_rmse_pct: float
    recent_rmse_pct: float
    rmse_drift_ratio: float
    drift_detected: bool
    drift_status: str
    expected_calibration_error_pct: float
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    recommendation: str


def run_strategy_backtest(
    stock_series: HistoricalSeries,
    benchmark_series: Optional[HistoricalSeries] = None,
    strategy: str = "momentum_ema_rsi",
    initial_capital_inr: float = 100_000.0,
    cost_model: Optional[IndianTransactionCostModel] = None,
    risk_free_rate_annual: float = 0.0675,
) -> BacktestReport:
    """Execute a causal, transaction-cost-aware backtest against Buy-and-Hold & Nifty 50."""
    costs = cost_model or IndianTransactionCostModel()
    df = stock_series.to_dataframe()
    if len(df) < 80:
        raise ValueError("At least 80 trading sessions are required for backtesting.")

    close = df["adj_close"].where(df["adj_close"].notna(), df["close"]).astype(float)
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    if strategy == "ml_ridge":
        # Strictly causal expanding Ridge 5-day signal re-fit every 21 sessions.
        X_lab, y_lab, X_all = build_supervised_dataset(stock_series, horizon_days=5)
        signal = pd.Series(False, index=close.index)
        start_idx = max(60, len(X_lab) // 2)
        model = LinearRegressionForecaster()
        for t in range(start_idx, len(X_all)):
            dt = X_all.index[t]
            if (t - start_idx) % 21 == 0:
                # Purge last 5 bars before t so training labels never leak t.
                train_cutoff = dt - pd.Timedelta(days=8)
                X_tr = X_lab.loc[X_lab.index <= train_cutoff]
                y_tr = y_lab.loc[X_tr.index]
                if len(X_tr) >= 30:
                    model.fit(X_tr, y_tr)
            if len(X_lab.loc[X_lab.index < dt]) >= 30:
                pred = float(model.predict(X_all.iloc[[t]])[0])
                signal.loc[dt] = pred > 0.002
    else:
        signal = (ema20 > ema50) & (close > ema20)

    # Shift signal by 1 bar: decision at close(t-1) executes at close(t) (no look-ahead!).
    position = signal.shift(1).fillna(False).astype(bool)

    cash = float(initial_capital_inr)
    shares = 0
    total_costs = 0.0
    trades = 0
    entry_price = 0.0
    winning_trades = 0
    closed_trades = 0

    strat_values: list[float] = []
    buy_hold_shares = math.floor(initial_capital_inr / float(close.iloc[50]))
    buy_hold_cash = initial_capital_inr - buy_hold_shares * float(close.iloc[50])
    bh_values: list[float] = []
    eval_dates = close.index[50:]

    for dt in eval_dates:
        price = float(close.loc[dt])
        want_long = bool(position.loc[dt])

        if want_long and shares == 0:
            est_buy_qty = math.floor((cash * 0.995) / price)
            if est_buy_qty > 0:
                notional = est_buy_qty * price
                fee = costs.estimate_order_cost_inr(notional, is_buy=True)
                if notional + fee <= cash:
                    cash -= notional + fee
                    shares = est_buy_qty
                    entry_price = price
                    total_costs += fee
                    trades += 1
        elif not want_long and shares > 0:
            notional = shares * price
            fee = costs.estimate_order_cost_inr(notional, is_buy=False)
            cash += notional - fee
            total_costs += fee
            trades += 1
            closed_trades += 1
            if price > entry_price:
                winning_trades += 1
            shares = 0

        strat_values.append(round(cash + shares * price, 2))
        bh_values.append(round(buy_hold_cash + buy_hold_shares * price, 2))

    strat_series = pd.Series(strat_values, index=eval_dates)
    final_val = float(strat_series.iloc[-1])
    total_ret_pct = ((final_val / initial_capital_inr) - 1.0) * 100.0
    years = max(1.0 / 252.0, len(strat_series) / 252.0)
    cagr_pct = (((final_val / initial_capital_inr) ** (1.0 / years)) - 1.0) * 100.0

    daily_ret = strat_series.pct_change().dropna()
    sharpe: Optional[float] = None
    if len(daily_ret) >= 5 and float(daily_ret.std(ddof=1)) > 1e-9:
        rf_d = (1.0 + risk_free_rate_annual) ** (1.0 / 252.0) - 1.0
        sharpe = round(
            float(((daily_ret - rf_d).mean() / daily_ret.std(ddof=1)) * math.sqrt(252.0)),
            3,
        )

    dd = compute_drawdown_metrics(strat_series)
    win_rate = round((winning_trades / closed_trades) * 100.0, 2) if closed_trades > 0 else 0.0
    bh_ret_pct = ((bh_values[-1] / initial_capital_inr) - 1.0) * 100.0

    nifty_ret_pct: Optional[float] = None
    if benchmark_series is not None and not benchmark_series.to_dataframe().empty:
        bdf = benchmark_series.to_dataframe()
        b_close = bdf["adj_close"].where(bdf["adj_close"].notna(), bdf["close"]).astype(float)
        b_aligned = b_close.reindex(eval_dates).ffill().dropna()
        if len(b_aligned) >= 2:
            nifty_ret_pct = round(
                ((float(b_aligned.iloc[-1]) / float(b_aligned.iloc[0])) - 1.0) * 100.0,
                2,
            )

    # Sample up to 60 points for clean chart payloads.
    step = max(1, len(eval_dates) // 60)
    curve = [
        EquityCurvePoint(
            date_utc=eval_dates[i].to_pydatetime().replace(tzinfo=timezone.utc),
            strategy_value_inr=strat_values[i],
            buy_hold_value_inr=bh_values[i],
        )
        for i in range(0, len(eval_dates), step)
    ]

    return BacktestReport(
        symbol=stock_series.symbol,
        strategy=strategy,
        initial_capital_inr=initial_capital_inr,
        final_equity_inr=round(final_val, 2),
        total_return_pct=round(total_ret_pct, 2),
        cagr_pct=round(cagr_pct, 2),
        sharpe_ratio=sharpe,
        max_drawdown_pct=dd.max_drawdown_pct,
        win_rate_pct=win_rate,
        trades_executed=trades,
        total_transaction_costs_inr=round(total_costs, 2),
        benchmark_buy_hold_return_pct=round(bh_ret_pct, 2),
        benchmark_nifty_return_pct=nifty_ret_pct,
        excess_vs_buy_hold_pct=round(total_ret_pct - bh_ret_pct, 2),
        equity_curve=curve,
    )


def monitor_model_drift(
    stock_series: HistoricalSeries,
    horizon_days: int = 5,
) -> ModelDriftReport:
    """Measure out-of-sample calibration error and rolling RMSE drift."""
    X, y, _ = build_supervised_dataset(stock_series, horizon_days=horizon_days)
    folds = generate_walk_forward_splits(len(X), purge_gap=horizon_days, n_splits=4)
    metrics, oos_residuals = evaluate_model_walk_forward(
        model_factory=RandomForestForecaster,
        model_cls=RandomForestForecaster,
        X=X,
        y=y,
        folds=folds,
        horizon_days=horizon_days,
    )

    n_oos = len(oos_residuals)
    split_idx = max(5, int(n_oos * 0.7))
    baseline_res = oos_residuals[:split_idx]
    recent_res = oos_residuals[split_idx:] if split_idx < n_oos else oos_residuals

    base_rmse = float(np.sqrt(np.mean(np.square(baseline_res)))) * 100.0
    rec_rmse = float(np.sqrt(np.mean(np.square(recent_res)))) * 100.0
    drift_ratio = round(rec_rmse / max(1e-6, base_rmse), 3)
    drift_detected = drift_ratio >= 1.35

    if drift_ratio >= 1.35:
        status_label = "Drift Alert (Degraded Recent Accuracy)"
        rec_msg = "Recent OOS forecast error spiked >= 35% above baseline; reduce position sizing or retrain."
    elif drift_ratio >= 1.15:
        status_label = "Watchlist (Mild Error Elevation)"
        rec_msg = "Monitor recent error variance; maintain standard CVaR risk limits."
    else:
        status_label = "Stable (Within Baseline Tolerance)"
        rec_msg = "Out-of-sample residual error remains aligned with historical baseline."

    # Compute calibration across 3 probability buckets using recent OOS actuals.
    y_oos_actual = y.iloc[-n_oos:].to_numpy(dtype=float)
    y_oos_pred = y_oos_actual - oos_residuals
    res_std = max(1e-6, float(np.std(oos_residuals, ddof=1)))
    # Approximate Gaussian positive-return probability from point prediction / residual std.
    from scipy.stats import norm

    pred_probs = norm.cdf(y_oos_pred / res_std)
    actual_pos = (y_oos_actual > 0.0).astype(float)

    bins: list[CalibrationBin] = []
    ece = 0.0
    edges = [(0.0, 0.4, "0-40%"), (0.4, 0.6, "40-60%"), (0.6, 1.01, "60-100%")]
    for lo, hi, label in edges:
        mask = (pred_probs >= lo) & (pred_probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_p = float(np.mean(pred_probs[mask]))
            real_p = float(np.mean(actual_pos[mask]))
            ece += (cnt / n_oos) * abs(avg_p - real_p)
            bins.append(
                CalibrationBin(
                    bin_label=label,
                    sample_count=cnt,
                    avg_predicted_prob=round(avg_p, 4),
                    realized_positive_rate=round(real_p, 4),
                )
            )

    return ModelDriftReport(
        symbol=stock_series.symbol,
        model_name=metrics.model_name,
        oos_samples=n_oos,
        baseline_rmse_pct=round(base_rmse, 3),
        recent_rmse_pct=round(rec_rmse, 3),
        rmse_drift_ratio=drift_ratio,
        drift_detected=drift_detected,
        drift_status=status_label,
        expected_calibration_error_pct=round(ece * 100.0, 2),
        calibration_bins=bins,
        recommendation=rec_msg,
    )


class BacktestingService:
    """Service coordinating Phase 11 backtests and model drift diagnostics."""

    def __init__(
        self,
        market_service: MarketDataService,
        risk_free_rate_annual: float = 0.0675,
    ) -> None:
        self.market_service = market_service
        self.risk_free_rate_annual = risk_free_rate_annual

    def run_backtest(self, request: BacktestRequest) -> BacktestReport:
        canonical = canonicalize_symbol(request.symbol)
        stock_series = self.market_service.get_historical_ohlcv(
            symbol=canonical,
            exchange=request.exchange,
            period=request.period,
            interval="1d",
        )
        try:
            nifty = self.market_service.get_historical_ohlcv(
                symbol="NIFTY_50",
                exchange=Exchange.NSE,
                period=request.period,
                interval="1d",
            )
        except Exception:
            nifty = None

        return run_strategy_backtest(
            stock_series=stock_series,
            benchmark_series=nifty,
            strategy=request.strategy,
            initial_capital_inr=request.initial_capital_inr,
            cost_model=request.cost_model,
            risk_free_rate_annual=self.risk_free_rate_annual,
        )

    def check_model_drift(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        period: str = "2y",
    ) -> ModelDriftReport:
        canonical = canonicalize_symbol(symbol)
        stock_series = self.market_service.get_historical_ohlcv(
            symbol=canonical,
            exchange=exchange,
            period=period,
            interval="1d",
        )
        return monitor_model_drift(stock_series=stock_series, horizon_days=5)
