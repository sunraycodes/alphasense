"""Pydantic v2 domain models for Phase 6 ML Return-Distribution Forecasting."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from alphasense.core.schemas import InvestmentHorizon
from alphasense.providers.base import Exchange


class ModelPerformanceMetrics(BaseModel):
    """Out-of-sample walk-forward evaluation metrics for one candidate model."""

    model_name: str
    available: bool = True
    unavailable_reason: Optional[str] = None
    folds_evaluated: int = 0
    oos_samples: int = 0

    oos_rmse_pct: Optional[float] = None
    oos_mae_pct: Optional[float] = None
    oos_r2: Optional[float] = None
    directional_accuracy_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    gross_strategy_return_pct: Optional[float] = None
    net_strategy_return_pct: Optional[float] = None
    net_strategy_sharpe: Optional[float] = None
    selection_score: Optional[float] = None


class ReturnDistributionForecast(BaseModel):
    """Calibrated probabilistic forecast of future return over the target horizon."""

    expected_return_pct: float
    median_return_pct: float
    downside_risk_p05_pct: float
    downside_cvar_95_pct: float
    interval_80_low_pct: float
    interval_80_high_pct: float
    interval_95_low_pct: float
    interval_95_high_pct: float
    prob_positive_return: float = Field(ge=0.0, le=1.0)
    residual_std_pct: float = Field(ge=0.0)


class ForecastRequest(BaseModel):
    """API request payload to generate an ML return-distribution forecast."""

    horizon: InvestmentHorizon = InvestmentHorizon.ONE_MONTH
    exchange: Exchange = Exchange.NSE
    period: str = "2y"
    persist_prediction: bool = True
    transaction_cost_bps: float = Field(
        default=15.0,
        ge=0.0,
        le=200.0,
        description="One-way brokerage, STT, taxes, and slippage assumption in basis points.",
    )


class TrackedPredictionItem(BaseModel):
    """Persisted forecast record with optional realized outcome evaluation."""

    id: int
    symbol: str
    exchange: str
    horizon: str
    target_trading_days: int
    model_used: str
    predicted_return_pct: float
    prob_positive_return: float
    entry_price: float
    created_at_utc: datetime
    target_date_utc: datetime
    actual_return_pct: Optional[float] = None
    absolute_error_pct: Optional[float] = None
    direction_correct: Optional[bool] = None
    status: str


class StockForecastReport(BaseModel):
    """Complete out-of-sample validated ML forecast report for one stock."""

    symbol: str
    exchange: Exchange
    horizon: InvestmentHorizon
    horizon_trading_days: int
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latest_close: float = Field(gt=0.0)

    selected_model: str
    selection_rationale: str
    distribution: ReturnDistributionForecast
    model_comparison: list[ModelPerformanceMetrics]
    top_feature_drivers: list[str] = Field(default_factory=list)
    transaction_cost_bps: float
    persisted_prediction_id: Optional[int] = None
    limitations_and_disclosures: list[str] = Field(default_factory=list)
