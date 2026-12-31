"""Probabilistic ML Forecasting Service with out-of-sample model selection & tracking."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from alphasense.configs.logging_config import get_logger
from alphasense.core.schemas import InvestmentHorizon
from alphasense.database.models import AuditEventRecord, MarketPredictionRecord
from alphasense.models.baseline import (
    HistoricalMeanForecaster,
    LinearRegressionForecaster,
    RandomForestForecaster,
    ReturnForecaster,
)
from alphasense.models.evaluation import (
    evaluate_model_walk_forward,
    generate_walk_forward_splits,
)
from alphasense.models.features import FEATURE_COLUMNS, build_supervised_dataset
from alphasense.models.lstm_model import LSTMForecaster
from alphasense.models.schemas import (
    ModelPerformanceMetrics,
    ReturnDistributionForecast,
    StockForecastReport,
    TrackedPredictionItem,
)
from alphasense.models.xgboost_model import XGBoostForecaster
from alphasense.providers.base import Exchange, HistoricalSeries, ProviderError
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import canonicalize_symbol

logger = get_logger(__name__)

# Cap supervised label horizon slightly when history is short so walk-forward folds remain valid.
_MAX_FORECAST_HORIZON_DAYS = 63


def build_return_distribution(
    point_pred: float,
    oos_residuals: np.ndarray,
) -> ReturnDistributionForecast:
    """Construct calibrated return distribution from point forecast + empirical OOS residuals."""
    if len(oos_residuals) == 0:
        samples = np.array([point_pred], dtype=float)
    else:
        samples = point_pred + oos_residuals

    # Clip extreme unleveraged cash equity returns to [-99%, +300%].
    samples = np.clip(samples, -0.99, 3.0)
    expected_r = float(np.mean(samples))
    median_r = float(np.median(samples))
    p025 = float(np.quantile(samples, 0.025))
    p05 = float(np.quantile(samples, 0.05))
    p10 = float(np.quantile(samples, 0.10))
    p90 = float(np.quantile(samples, 0.90))
    p975 = float(np.quantile(samples, 0.975))

    tail = samples[samples <= p05]
    cvar_95 = float(np.mean(tail)) if len(tail) > 0 else p05
    prob_pos = float(np.mean(samples > 0.0))
    res_std = float(np.std(oos_residuals, ddof=1)) if len(oos_residuals) >= 2 else 0.0

    return ReturnDistributionForecast(
        expected_return_pct=round(expected_r * 100.0, 2),
        median_return_pct=round(median_r * 100.0, 2),
        downside_risk_p05_pct=round(p05 * 100.0, 2),
        downside_cvar_95_pct=round(cvar_95 * 100.0, 2),
        interval_80_low_pct=round(p10 * 100.0, 2),
        interval_80_high_pct=round(p90 * 100.0, 2),
        interval_95_low_pct=round(p025 * 100.0, 2),
        interval_95_high_pct=round(p975 * 100.0, 2),
        prob_positive_return=round(prob_pos, 4),
        residual_std_pct=round(res_std * 100.0, 2),
    )


def _calendar_days_for_sessions(trading_days: int) -> int:
    """Approximate calendar days corresponding to NSE/BSE trading sessions (~252/365)."""
    return max(1, int(round(trading_days * (365.0 / 252.0))))


class ForecastingService:
    """Orchestrates feature extraction, walk-forward model comparison, and forecast tracking."""

    def __init__(
        self,
        market_service: MarketDataService,
    ) -> None:
        self.market_service = market_service
        self._candidates: list[tuple[type[ReturnForecaster], Callable[[], ReturnForecaster]]] = [
            (HistoricalMeanForecaster, HistoricalMeanForecaster),
            (LinearRegressionForecaster, LinearRegressionForecaster),
            (RandomForestForecaster, RandomForestForecaster),
            (XGBoostForecaster, XGBoostForecaster),
            (LSTMForecaster, LSTMForecaster),
        ]

    def _safe_fetch_nifty(self, period: str = "2y") -> Optional[HistoricalSeries]:
        try:
            return self.market_service.get_historical_ohlcv(
                symbol="NIFTY_50",
                exchange=Exchange.NSE,
                period=period,
                interval="1d",
            )
        except (ProviderError, ValueError) as exc:
            logger.warning("Nifty 50 unavailable for ML features: %s", exc)
            return None

    def forecast_stock(
        self,
        symbol: str,
        horizon: InvestmentHorizon = InvestmentHorizon.ONE_MONTH,
        exchange: Exchange = Exchange.NSE,
        period: str = "2y",
        transaction_cost_bps: float = 15.0,
        db: Optional[Session] = None,
        persist_prediction: bool = False,
    ) -> StockForecastReport:
        """Compare candidate ML models via purged walk-forward CV and produce return distribution."""
        canonical = canonicalize_symbol(symbol)
        stock_series = self.market_service.get_historical_ohlcv(
            symbol=canonical,
            exchange=exchange,
            period=period,
            interval="1d",
        )
        nifty_series = self._safe_fetch_nifty(period=period)
        df = stock_series.to_dataframe()
        latest_close = round(float(df["close"].iloc[-1]), 2)

        requested_days = horizon.trading_days
        effective_horizon_days = min(requested_days, _MAX_FORECAST_HORIZON_DAYS)
        # Ensure dataset has enough labeled samples even for 3-month horizons.
        if len(df) - 50 - effective_horizon_days < 45:
            effective_horizon_days = max(5, min(effective_horizon_days, (len(df) - 95) // 2))

        X_labeled, y_labeled, X_all = build_supervised_dataset(
            stock_series=stock_series,
            horizon_days=effective_horizon_days,
            benchmark_series=nifty_series,
        )
        folds = generate_walk_forward_splits(
            n_samples=len(X_labeled),
            purge_gap=effective_horizon_days,
            n_splits=4,
        )

        evaluations: list[ModelPerformanceMetrics] = []
        residuals_by_model: dict[str, np.ndarray] = {}
        factory_by_name: dict[str, Callable[[], ReturnForecaster]] = {}

        for model_cls, factory in self._candidates:
            metrics, oos_res = evaluate_model_walk_forward(
                model_factory=factory,
                model_cls=model_cls,
                X=X_labeled,
                y=y_labeled,
                folds=folds,
                horizon_days=effective_horizon_days,
                transaction_cost_bps=transaction_cost_bps,
            )
            evaluations.append(metrics)
            if metrics.available:
                residuals_by_model[metrics.model_name] = oos_res
                factory_by_name[metrics.model_name] = factory

        available_evals = [m for m in evaluations if m.available and m.selection_score is not None]
        if not available_evals:
            raise RuntimeError("No forecasting models were available for evaluation.")

        # Select strictly on out-of-sample performance (higher selection_score wins).
        available_evals.sort(key=lambda m: float(m.selection_score or -1e9), reverse=True)
        winner_metrics = available_evals[0]
        winner_name = winner_metrics.model_name

        # Fit winning model on all labeled observations, then predict on latest feature vector T.
        winner_model = factory_by_name[winner_name]()
        winner_model.fit(X_labeled, y_labeled)
        live_features = X_all.iloc[[-1]]
        point_pred = float(winner_model.predict(live_features)[0])

        # Scale prediction & residuals if horizon > effective_horizon_days (e.g. 6M / 1Y).
        horizon_scale = requested_days / effective_horizon_days
        if horizon_scale > 1.0:
            point_pred_scaled = point_pred * horizon_scale
            res_scaled = residuals_by_model[winner_name] * np.sqrt(horizon_scale)
        else:
            point_pred_scaled = point_pred
            res_scaled = residuals_by_model[winner_name]

        distribution = build_return_distribution(point_pred_scaled, res_scaled)
        drivers = winner_model.get_top_drivers(FEATURE_COLUMNS, top_k=3)

        baseline_eval = next(
            (m for m in evaluations if m.model_name == HistoricalMeanForecaster.model_name),
            None,
        )
        rationale = (
            f"Selected '{winner_name}' based on highest purged walk-forward score "
            f"(OOS RMSE {winner_metrics.oos_rmse_pct:.2f}%, directional accuracy "
            f"{winner_metrics.directional_accuracy_pct:.1f}%, net Sharpe {winner_metrics.net_strategy_sharpe:.2f} "
            f"after {transaction_cost_bps:.0f} bps one-way costs)."
        )
        if baseline_eval and winner_name != HistoricalMeanForecaster.model_name:
            rationale += (
                f" Baseline mean RMSE was {baseline_eval.oos_rmse_pct:.2f}%."
            )

        persisted_id: Optional[int] = None
        if persist_prediction and db is not None:
            now_utc = datetime.now(timezone.utc)
            target_dt = now_utc + timedelta(days=_calendar_days_for_sessions(requested_days))
            rec = MarketPredictionRecord(
                symbol=canonical,
                exchange=exchange.value,
                horizon=horizon.value,
                target_trading_days=requested_days,
                model_used=winner_name,
                predicted_return_pct=distribution.expected_return_pct,
                prob_positive_return=distribution.prob_positive_return,
                entry_price=latest_close,
                created_at_utc=now_utc,
                target_date_utc=target_dt,
            )
            db.add(rec)
            db.add(
                AuditEventRecord(
                    event_type="ml_forecast_persisted",
                    detail=(
                        f"symbol={canonical}; model={winner_name}; horizon={horizon.value}; "
                        f"expected_return_pct={distribution.expected_return_pct}"
                    ),
                )
            )
            db.commit()
            db.refresh(rec)
            persisted_id = rec.id

        limitations = [
            "ML forecasts rely on historical price/volume patterns and cannot anticipate sudden earnings shocks, regulatory changes, or macro crises.",
            "Out-of-sample R² in noisy daily equity markets is typically modest; use probability intervals alongside fundamentals and Phase 4 CVaR limits.",
        ]
        if horizon_scale > 1.0:
            limitations.append(
                f"Long horizon ({requested_days} sessions) scaled from {effective_horizon_days}-session purged walk-forward validation."
            )

        return StockForecastReport(
            symbol=canonical,
            exchange=exchange,
            horizon=horizon,
            horizon_trading_days=requested_days,
            as_of_utc=datetime.now(timezone.utc),
            latest_close=latest_close,
            selected_model=winner_name,
            selection_rationale=rationale,
            distribution=distribution,
            model_comparison=evaluations,
            top_feature_drivers=drivers,
            transaction_cost_bps=transaction_cost_bps,
            persisted_prediction_id=persisted_id,
            limitations_and_disclosures=limitations,
        )

    def get_prediction_history(
        self,
        db: Session,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        evaluate_actuals: bool = True,
    ) -> list[TrackedPredictionItem]:
        """Retrieve past predictions and compare matured forecasts against realized prices."""
        canonical = canonicalize_symbol(symbol)
        rows = db.scalars(
            select(MarketPredictionRecord)
            .where(MarketPredictionRecord.symbol == canonical)
            .order_by(MarketPredictionRecord.id.desc())
        ).all()
        if not rows:
            return []

        df = None
        if evaluate_actuals:
            try:
                series = self.market_service.get_historical_ohlcv(
                    symbol=canonical,
                    exchange=exchange,
                    period="2y",
                    interval="1d",
                )
                df = series.to_dataframe()
            except (ProviderError, ValueError):
                df = None

        items: list[TrackedPredictionItem] = []
        now_utc = datetime.now(timezone.utc)
        for row in rows:
            target_dt = (
                row.target_date_utc.replace(tzinfo=timezone.utc)
                if row.target_date_utc.tzinfo is None
                else row.target_date_utc.astimezone(timezone.utc)
            )
            created_dt = (
                row.created_at_utc.replace(tzinfo=timezone.utc)
                if row.created_at_utc.tzinfo is None
                else row.created_at_utc.astimezone(timezone.utc)
            )
            actual_ret: Optional[float] = None
            abs_err: Optional[float] = None
            dir_ok: Optional[bool] = None
            status_label = "pending"

            if df is not None and not df.empty and target_dt <= now_utc:
                after_target = df.loc[df.index >= target_dt]
                if not after_target.empty and row.entry_price > 0:
                    realized_price = float(after_target["close"].iloc[0])
                    actual_ret = round(((realized_price / row.entry_price) - 1.0) * 100.0, 2)
                    abs_err = round(abs(actual_ret - row.predicted_return_pct), 2)
                    dir_ok = (actual_ret >= 0.0) == (row.predicted_return_pct >= 0.0)
                    status_label = "evaluated"

            items.append(
                TrackedPredictionItem(
                    id=row.id,
                    symbol=row.symbol,
                    exchange=row.exchange,
                    horizon=row.horizon,
                    target_trading_days=row.target_trading_days,
                    model_used=row.model_used,
                    predicted_return_pct=row.predicted_return_pct,
                    prob_positive_return=row.prob_positive_return,
                    entry_price=row.entry_price,
                    created_at_utc=created_dt,
                    target_date_utc=target_dt,
                    actual_return_pct=actual_ret,
                    absolute_error_pct=abs_err,
                    direction_correct=dir_ok,
                    status=status_label,
                )
            )
        return items
