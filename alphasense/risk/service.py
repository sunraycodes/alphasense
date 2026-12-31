"""Risk Engine Service orchestrating stock-level and portfolio-level risk evaluation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from alphasense.analysis.technical import compute_atr
from alphasense.configs.logging_config import get_logger
from alphasense.core.schemas import InvestmentConstraints
from alphasense.providers.base import Exchange, HistoricalSeries, ProviderError
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import canonicalize_symbol
from alphasense.risk.drawdown import compute_drawdown_metrics, compute_performance_ratios
from alphasense.risk.portfolio_risk import evaluate_portfolio_risk
from alphasense.risk.position_sizing import (
    build_atr_stop_loss,
    calculate_risk_budgeted_position,
)
from alphasense.risk.schemas import PortfolioRiskReport, StockRiskReport
from alphasense.risk.var_cvar import compute_var_metrics

logger = get_logger(__name__)


class RiskEngineService:
    """High-level coordinator for Phase 4 risk assessment and position sizing."""

    def __init__(
        self,
        market_service: MarketDataService,
        risk_free_rate_annual: float = 0.0675,
    ) -> None:
        self.market_service = market_service
        self.risk_free_rate_annual = risk_free_rate_annual

    def _safe_nifty_returns(self, period: str = "1y") -> Optional[pd.Series]:
        try:
            nifty = self.market_service.get_historical_ohlcv(
                symbol="NIFTY_50",
                exchange=Exchange.NSE,
                period=period,
                interval="1d",
            )
            df = nifty.to_dataframe()
            if df.empty:
                return None
            close = df["adj_close"].where(df["adj_close"].notna(), df["close"])
            return close.pct_change().dropna()
        except (ProviderError, ValueError) as exc:
            logger.warning("Nifty 50 returns unavailable for beta calculation: %s", exc)
            return None

    def assess_stock_risk(
        self,
        symbol: str,
        constraints: InvestmentConstraints,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
    ) -> StockRiskReport:
        """Compute full risk profile and max-loss-enforced position size for a stock."""
        canonical = canonicalize_symbol(symbol)
        series = self.market_service.get_historical_ohlcv(
            symbol=canonical,
            exchange=exchange,
            period=period,
            interval="1d",
        )
        df = series.to_dataframe()
        if len(df) < 20:
            raise ValueError(
                f"At least 20 daily bars are required for risk modeling of '{canonical}'."
            )

        adj_close = df["adj_close"].where(df["adj_close"].notna(), df["close"])
        returns = adj_close.pct_change().dropna()
        bench_returns = self._safe_nifty_returns(period=period)
        horizon_days = constraints.horizon.trading_days

        latest_close = round(float(df["close"].iloc[-1]), 2)
        atr_series = compute_atr(df["high"], df["low"], df["close"], period=14).dropna()
        atr_14 = float(atr_series.iloc[-1]) if not atr_series.empty else latest_close * 0.02

        ratios = compute_performance_ratios(
            returns=returns,
            benchmark_returns=bench_returns,
            risk_free_rate_annual=self.risk_free_rate_annual,
            horizon_trading_days=horizon_days,
        )
        drawdown = compute_drawdown_metrics(adj_close)
        stop_loss = build_atr_stop_loss(
            entry_price=latest_close,
            atr_14=atr_14,
            risk_preference=constraints.risk_preference,
            horizon=constraints.horizon,
        )

        # First measure VaR/CVaR on a unit capital baseline to extract conservative tail %.
        unit_var = compute_var_metrics(
            returns=returns,
            evaluated_exposure_inr=constraints.capital_inr,
            horizon_trading_days=horizon_days,
        )
        conservative_cvar_pct = max(
            unit_var.horizon_hist_cvar_95_pct,
            unit_var.horizon_param_cvar_95_pct,
        )

        sizing = calculate_risk_budgeted_position(
            symbol=canonical,
            entry_price=latest_close,
            stop_loss=stop_loss,
            horizon_cvar_95_pct=conservative_cvar_pct,
            constraints=constraints,
            risk_budget_fraction=1.0,
        )

        # Re-scale VaR/CVaR INR numbers to the actual recommended position notional.
        exposed_var = compute_var_metrics(
            returns=returns,
            evaluated_exposure_inr=sizing.allocated_capital_inr,
            horizon_trading_days=horizon_days,
        )

        ann_vol = ratios["annualized_volatility_pct"] or 0.0
        # Risk score (0 = lowest risk, 100 = highest risk) from volatility, drawdown, beta.
        raw_risk = (
            min(45.0, ann_vol * 1.1)
            + min(35.0, drawdown.max_drawdown_pct * 0.9)
            + min(20.0, max(0.0, (ratios["beta_vs_nifty"] or 1.0) * 10.0))
        )
        risk_score = round(max(0.0, min(100.0, raw_risk)), 2)
        if risk_score < 35.0:
            risk_label = "Low Risk"
        elif risk_score < 60.0:
            risk_label = "Moderate Risk"
        elif risk_score < 80.0:
            risk_label = "Elevated Risk"
        else:
            risk_label = "High Risk"

        warnings: list[str] = []
        if drawdown.max_drawdown_pct >= 25.0:
            warnings.append(
                f"Historical max drawdown reached {drawdown.max_drawdown_pct:.1f}%."
            )
        if (ratios["beta_vs_nifty"] or 0.0) >= 1.3:
            warnings.append(
                f"High market sensitivity (Beta {ratios['beta_vs_nifty']:.2f} vs. Nifty 50)."
            )
        if sizing.recommended_shares == 0:
            warnings.append(
                "No safe whole-share allocation satisfies your maximum loss constraint."
            )

        return StockRiskReport(
            symbol=canonical,
            exchange=exchange,
            as_of_utc=datetime.now(timezone.utc),
            latest_close=latest_close,
            horizon_trading_days=horizon_days,
            annualized_volatility_pct=ann_vol,
            horizon_volatility_pct=ratios["horizon_volatility_pct"] or 0.0,
            beta_vs_nifty=ratios["beta_vs_nifty"],
            sharpe_ratio=ratios["sharpe_ratio"],
            sortino_ratio=ratios["sortino_ratio"],
            var_metrics=exposed_var,
            drawdown=drawdown,
            stop_loss=stop_loss,
            position_sizing=sizing,
            risk_score=risk_score,
            risk_label=risk_label,
            warnings=warnings,
        )

    def assess_portfolio_risk(
        self,
        allocations: dict[str, float],
        constraints: InvestmentConstraints,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
    ) -> PortfolioRiskReport:
        """Fetch historical data for allocated symbols and evaluate portfolio risk."""
        canonical_allocs: dict[str, float] = {}
        for raw_sym, weight in allocations.items():
            sym = canonicalize_symbol(raw_sym)
            canonical_allocs[sym] = canonical_allocs.get(sym, 0.0) + float(weight)

        series_map: dict[str, HistoricalSeries] = {}
        for sym, weight in canonical_allocs.items():
            if weight > 0.0:
                series_map[sym] = self.market_service.get_historical_ohlcv(
                    symbol=sym,
                    exchange=exchange,
                    period=period,
                    interval="1d",
                )

        return evaluate_portfolio_risk(
            series_map=series_map,
            weights=canonical_allocs,
            constraints=constraints,
            risk_free_rate_annual=self.risk_free_rate_annual,
        )
