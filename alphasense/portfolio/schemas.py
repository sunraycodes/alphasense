"""Pydantic v2 domain models for Phase 5 Portfolio Optimisation & Recommendations."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from alphasense.core.schemas import InvestmentConstraints
from alphasense.providers.base import Exchange
from alphasense.risk.schemas import PortfolioRiskReport


class OptimizationStrategy(str, Enum):
    """Supported quantitative portfolio construction methodologies."""

    AUTO = "auto"
    MEAN_VARIANCE = "mean_variance"
    MINIMUM_VARIANCE = "minimum_variance"
    RISK_PARITY = "risk_parity"
    CVAR_OPTIMIZATION = "cvar_optimization"


class ConfidenceLevel(str, Enum):
    """Qualitative confidence tier reflecting data coverage and volatility."""

    HIGH = "High"
    MODERATE = "Moderate"
    LOW = "Low"


class RankedOpportunity(BaseModel):
    """Ranked stock recommendation with exact share count, P&L range, and rationale."""

    rank: int = Field(ge=1)
    symbol: str
    company_name: Optional[str] = None
    sector: str
    current_price: float = Field(gt=0.0)

    suggested_allocation_pct: float = Field(ge=0.0, le=100.0)
    recommended_shares: int = Field(ge=0)
    estimated_investment_inr: float = Field(ge=0.0)

    # Horizon expected return & INR profit/loss range
    expected_return_low_pct: float
    expected_return_mid_pct: float
    expected_return_high_pct: float
    expected_pnl_low_inr: float
    expected_pnl_mid_inr: float
    expected_pnl_high_inr: float

    # Downside & stop-loss protection
    downside_scenario_pct: float = Field(ge=0.0)
    downside_scenario_inr: float = Field(ge=0.0)
    stop_loss_price: float = Field(gt=0.0)
    max_stop_loss_risk_inr: float = Field(ge=0.0)

    composite_score: float = Field(ge=0.0, le=100.0)
    risk_score: float = Field(ge=0.0, le=100.0)
    confidence_level: ConfidenceLevel
    liquidity_inr_daily: Optional[float] = None
    investment_rationale: str


class PortfolioOptimizeRequest(BaseModel):
    """API request payload to generate a risk-first portfolio recommendation."""

    constraints: InvestmentConstraints
    strategy: OptimizationStrategy = OptimizationStrategy.AUTO
    candidate_symbols: Optional[list[str]] = Field(
        default=None,
        description="Optional custom ticker list; defaults to curated universe matching constraints.",
    )
    max_holdings: int = Field(default=6, ge=1, le=15)


class PortfolioRecommendationResponse(BaseModel):
    """Complete risk-first portfolio recommendation with cash buffer and ranked opportunities."""

    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    strategy_requested: OptimizationStrategy
    strategy_used: OptimizationStrategy
    exchange: Exchange = Exchange.NSE
    constraints: InvestmentConstraints

    opportunity_found: bool
    no_opportunity_reason: Optional[str] = None

    total_capital_inr: float = Field(gt=0.0)
    invested_equity_inr: float = Field(ge=0.0)
    cash_allocation_inr: float = Field(ge=0.0)
    invested_equity_pct: float = Field(ge=0.0, le=100.0)
    cash_allocation_pct: float = Field(ge=0.0, le=100.0)

    portfolio_expected_return_pct: float
    portfolio_expected_pnl_inr: float
    portfolio_downside_cvar_95_inr: float = Field(ge=0.0)
    portfolio_total_stop_loss_risk_inr: float = Field(ge=0.0)

    opportunities: list[RankedOpportunity] = Field(default_factory=list)
    skipped_candidates: dict[str, str] = Field(default_factory=dict)
    portfolio_risk: Optional[PortfolioRiskReport] = None
    summary_notes: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "All return ranges and downside estimates are probabilistic projections based on historical "
        "data and quantitative assumptions—never guaranteed returns. Cash remains an active risk-control asset."
    )
