"""Pydantic v2 domain models for Phase 4 Risk Management Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from alphasense.providers.base import Exchange


class VaRMetrics(BaseModel):
    """Historical and parametric Value at Risk & Conditional VaR metrics."""

    horizon_trading_days: int = Field(ge=1)
    sample_observations: int = Field(ge=1)

    # Daily percentages (positive magnitude representing potential loss %)
    daily_var_95_pct: float = Field(ge=0.0)
    daily_cvar_95_pct: float = Field(ge=0.0)
    daily_var_99_pct: float = Field(ge=0.0)
    daily_cvar_99_pct: float = Field(ge=0.0)

    # Horizon-scaled percentages (sqrt(T) scaling under stated i.i.d. assumptions)
    horizon_hist_var_95_pct: float = Field(ge=0.0)
    horizon_hist_cvar_95_pct: float = Field(ge=0.0)
    horizon_param_var_95_pct: float = Field(ge=0.0)
    horizon_param_cvar_95_pct: float = Field(ge=0.0)
    horizon_hist_var_99_pct: float = Field(ge=0.0)
    horizon_hist_cvar_99_pct: float = Field(ge=0.0)

    # INR magnitudes on evaluated exposure
    evaluated_exposure_inr: float = Field(ge=0.0)
    horizon_var_95_inr: float = Field(ge=0.0)
    horizon_cvar_95_inr: float = Field(ge=0.0)


class DrawdownMetrics(BaseModel):
    """Peak-to-trough drawdown statistics over the analyzed history."""

    max_drawdown_pct: float = Field(ge=0.0)
    current_drawdown_pct: float = Field(ge=0.0)
    max_drawdown_duration_days: int = Field(ge=0)
    peak_date_utc: Optional[datetime] = None
    trough_date_utc: Optional[datetime] = None


class StopLossPlan(BaseModel):
    """ATR-based stop-loss estimate with explicit execution-gap disclosure."""

    entry_price: float = Field(gt=0.0)
    atr_14: float = Field(gt=0.0)
    atr_multiplier: float = Field(gt=0.0)
    stop_loss_price: float = Field(gt=0.0)
    risk_per_share_inr: float = Field(gt=0.0)
    stop_loss_pct: float = Field(gt=0.0)
    gap_risk_disclaimer: str = (
        "Stop-loss orders cannot guarantee execution at the exact trigger price. "
        "Overnight market gaps, earnings surprises, or NSE/BSE circuit limits can cause "
        "realized losses to exceed the planned stop-loss distance."
    )


class PositionSizingRecommendation(BaseModel):
    """Risk-budgeted whole-share position sizing obeying user max_loss_inr."""

    symbol: str
    recommended_shares: int = Field(ge=0)
    allocated_capital_inr: float = Field(ge=0.0)
    allocation_pct_of_capital: float = Field(ge=0.0, le=100.0)
    max_stop_loss_risk_inr: float = Field(ge=0.0)
    modeled_cvar_95_inr: float = Field(ge=0.0)
    user_risk_budget_inr: float = Field(gt=0.0)
    binding_constraint: str
    within_user_risk_limit: bool
    explanation: str


class StockRiskReport(BaseModel):
    """Comprehensive Phase 4 risk report and constraint-aware sizing for one stock."""

    symbol: str
    exchange: Exchange
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latest_close: float = Field(gt=0.0)
    horizon_trading_days: int = Field(ge=1)

    annualized_volatility_pct: float = Field(ge=0.0)
    horizon_volatility_pct: float = Field(ge=0.0)
    beta_vs_nifty: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None

    var_metrics: VaRMetrics
    drawdown: DrawdownMetrics
    stop_loss: StopLossPlan
    position_sizing: PositionSizingRecommendation

    risk_score: float = Field(ge=0.0, le=100.0)
    risk_label: str
    warnings: list[str] = Field(default_factory=list)


class CorrelationReport(BaseModel):
    """Pairwise correlation matrix and high-correlation pairs across holdings."""

    symbols: list[str]
    matrix: dict[str, dict[str, float]]
    avg_pairwise_correlation: float
    high_correlation_pairs: list[str] = Field(default_factory=list)


class ConcentrationMetrics(BaseModel):
    """Portfolio concentration and diversification metrics."""

    hhi: float = Field(ge=0.0, le=1.0)
    effective_holdings: float = Field(ge=0.0)
    max_single_weight_pct: float = Field(ge=0.0, le=100.0)
    sector_weights_pct: dict[str, float] = Field(default_factory=dict)
    concentration_warnings: list[str] = Field(default_factory=list)


class PortfolioRiskReport(BaseModel):
    """Portfolio-level risk, correlation, concentration, and constraint verification."""

    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    capital_inr: float = Field(gt=0.0)
    max_loss_inr: float = Field(gt=0.0)
    horizon_trading_days: int = Field(ge=1)

    equity_allocation_pct: float = Field(ge=0.0, le=100.0)
    cash_buffer_pct: float = Field(ge=0.0, le=100.0)
    equity_exposure_inr: float = Field(ge=0.0)
    cash_buffer_inr: float = Field(ge=0.0)

    portfolio_volatility_annual_pct: float = Field(ge=0.0)
    portfolio_sharpe: Optional[float] = None
    portfolio_sortino: Optional[float] = None
    portfolio_var_95_inr: float = Field(ge=0.0)
    portfolio_cvar_95_inr: float = Field(ge=0.0)
    portfolio_max_drawdown_pct: float = Field(ge=0.0)

    correlation: CorrelationReport
    concentration: ConcentrationMetrics
    constraint_satisfied: bool
    constraint_notes: list[str] = Field(default_factory=list)
    disclosure: str = (
        "VaR, CVaR, and drawdown estimates assume historical return distributions and "
        "may underestimate extreme tail events or overnight market gaps."
    )
