"""Pydantic v2 domain models representing user investment constraints and API contracts."""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field, model_validator


class InvestmentHorizon(str, Enum):
    """Supported investment holding periods."""

    INTRADAY = "intraday"
    ONE_WEEK = "1_week"
    ONE_MONTH = "1_month"
    THREE_MONTHS = "3_months"
    SIX_MONTHS = "6_months"
    ONE_YEAR = "1_year"

    @property
    def trading_days(self) -> int:
        """Approximate NSE/BSE trading sessions in the selected horizon."""
        mapping = {
            InvestmentHorizon.INTRADAY: 1,
            InvestmentHorizon.ONE_WEEK: 5,
            InvestmentHorizon.ONE_MONTH: 21,
            InvestmentHorizon.THREE_MONTHS: 63,
            InvestmentHorizon.SIX_MONTHS: 126,
            InvestmentHorizon.ONE_YEAR: 252,
        }
        return mapping[self]

    @property
    def label(self) -> str:
        """Human-readable label for UI display."""
        labels = {
            InvestmentHorizon.INTRADAY: "Intraday (Same Day)",
            InvestmentHorizon.ONE_WEEK: "1 Week (~5 trading days)",
            InvestmentHorizon.ONE_MONTH: "1 Month (~21 trading days)",
            InvestmentHorizon.THREE_MONTHS: "3 Months (~63 trading days)",
            InvestmentHorizon.SIX_MONTHS: "6 Months (~126 trading days)",
            InvestmentHorizon.ONE_YEAR: "1 Year (~252 trading days)",
        }
        return labels[self]


class RiskPreference(str, Enum):
    """Investor risk appetite profiles."""

    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class MarketPreference(str, Enum):
    """Indian stock exchange filter."""

    NSE = "NSE"
    BSE = "BSE"
    BOTH = "BOTH"


class MarketCapPreference(str, Enum):
    """Market capitalisation bucket filter (SEBI-aligned tiers)."""

    LARGE_CAP = "large_cap"
    MID_CAP = "mid_cap"
    SMALL_CAP = "small_cap"
    NO_PREFERENCE = "no_preference"


class LossLimitType(str, Enum):
    """Whether the user specifies maximum acceptable loss in INR or as a percentage."""

    INR = "inr"
    PERCENTAGE = "percentage"


class InvestmentConstraints(BaseModel):
    """Risk-first user investment constraints used across all AlphaSense engines.

    The user provides either `max_loss_inr` (when `loss_limit_type == 'inr'`) or
    `max_loss_pct` (when `loss_limit_type == 'percentage'`). Both values are
    validated against `capital_inr` and normalized consistently.
    """

    capital_inr: float = Field(
        default=100_000.0,
        ge=1_000.0,
        le=1_000_000_000.0,
        description="Total capital available to invest in Indian Rupees (INR).",
    )
    loss_limit_type: LossLimitType = Field(
        default=LossLimitType.PERCENTAGE,
        description="Unit used to express maximum acceptable loss.",
    )
    max_loss_value: float = Field(
        default=5.0,
        gt=0.0,
        description="Maximum acceptable loss magnitude (INR or %, matching loss_limit_type).",
    )
    horizon: InvestmentHorizon = Field(
        default=InvestmentHorizon.THREE_MONTHS,
        description="Target investment holding duration.",
    )
    risk_preference: RiskPreference = Field(
        default=RiskPreference.MODERATE,
        description="Investor risk tolerance profile.",
    )
    preferred_market: MarketPreference = Field(
        default=MarketPreference.NSE,
        description="Target Indian exchange (NSE, BSE, or Both).",
    )
    market_cap_preference: MarketCapPreference = Field(
        default=MarketCapPreference.LARGE_CAP,
        description="Preferred market capitalisation segment.",
    )
    sector_preferences: list[str] = Field(
        default_factory=list,
        description="Optional list of preferred sectors (empty means all sectors).",
    )

    @model_validator(mode="after")
    def validate_loss_against_capital(self) -> "InvestmentConstraints":
        """Ensure maximum acceptable loss is strictly less than invested capital."""
        if self.loss_limit_type == LossLimitType.PERCENTAGE:
            if self.max_loss_value >= 100.0:
                raise ValueError(
                    "max_loss_value in percentage mode must be strictly below 100%."
                )
        else:
            if self.max_loss_value >= self.capital_inr:
                raise ValueError(
                    "max_loss_value in INR mode must be strictly less than capital_inr."
                )

        # Normalize sector tags (strip whitespace, drop empties, deduplicate preserving order).
        seen: set[str] = set()
        cleaned: list[str] = []
        for sector in self.sector_preferences:
            s = sector.strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                cleaned.append(s)
        self.sector_preferences = cleaned
        return self

    @computed_field
    @property
    def max_loss_inr(self) -> float:
        """Maximum acceptable financial loss expressed in INR."""
        if self.loss_limit_type == LossLimitType.INR:
            return round(self.max_loss_value, 2)
        return round(self.capital_inr * (self.max_loss_value / 100.0), 2)

    @computed_field
    @property
    def max_loss_pct(self) -> float:
        """Maximum acceptable financial loss expressed as a percentage of capital."""
        if self.loss_limit_type == LossLimitType.PERCENTAGE:
            return round(self.max_loss_value, 4)
        return round((self.max_loss_value / self.capital_inr) * 100.0, 4)

    def explain_implications(self) -> list[str]:
        """Generate beginner-friendly explanations of what these constraints mean."""
        implications: list[str] = [
            (
                f"Risk Budget: You are risking at most ₹{self.max_loss_inr:,.2f} "
                f"({self.max_loss_pct:.2f}% of your ₹{self.capital_inr:,.2f} capital). "
                "Position sizes and cash buffers will be scaled so modeled downside stays within this cap."
            ),
            (
                f"Holding Window: {self.horizon.label} (~{self.horizon.trading_days} market sessions). "
                + (
                    "Short horizons experience higher noise and brokerage/tax drag; tighter stop-loss discipline applies."
                    if self.horizon in (InvestmentHorizon.INTRADAY, InvestmentHorizon.ONE_WEEK)
                    else "Longer horizons allow fundamental quality and trend compounding to outweigh short-term noise."
                )
            ),
            (
                f"Profile ({self.risk_preference.value.title()}): "
                + {
                    RiskPreference.CONSERVATIVE: (
                        "Prioritises capital preservation, lower volatility stocks, and keeping unallocated cash when risk is elevated."
                    ),
                    RiskPreference.MODERATE: (
                        "Balances growth potential with drawdown control using diversified position sizing."
                    ),
                    RiskPreference.AGGRESSIVE: (
                        "Allows higher-beta opportunities while still strictly respecting your maximum acceptable loss limit."
                    ),
                }[self.risk_preference]
            ),
        ]

        if self.max_loss_pct < 2.0 and self.risk_preference == RiskPreference.AGGRESSIVE:
            implications.append(
                "Note: Your loss limit (<2%) is very tight for an Aggressive profile; "
                "AlphaSense will enforce your loss limit first, which may keep a large portion in cash."
            )
        elif self.max_loss_pct > 25.0:
            implications.append(
                "Caution: Accepting more than 25% loss carries substantial drawdown risk. "
                "Remember that a 33% loss requires a 50% gain just to break even."
            )

        implications.append(
            "Important Risk Disclosure: Stop-loss levels and VaR/CVaR estimates rely on historical and modeled distributions "
            "and cannot guarantee execution at an exact price during overnight market gaps or extreme illiquidity."
        )
        return implications


class ConstraintValidationResponse(BaseModel):
    """API response returning normalized constraints and plain-English guidance."""

    valid: bool = True
    constraints: InvestmentConstraints
    implications: list[str]
    disclaimer: str = (
        "AlphaSense provides quantitative decision support, not SEBI-registered investment advice. "
        "No return or stop-loss execution price is guaranteed."
    )


class HealthStatus(BaseModel):
    """Health check response for backend monitoring."""

    status: str
    app_name: str
    version: str
    environment: str
    database_ok: bool
    cache_ok: bool
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SystemInfo(BaseModel):
    """Capabilities and defaults exposed to the UI without leaking credentials."""

    app_name: str
    version: str
    environment: str
    market_timezone: str
    supported_markets: list[str]
    supported_horizons: list[dict[str, object]]
    supported_risk_profiles: list[str]
    supported_cap_tiers: list[str]
    defaults: dict[str, object]
    integrations: dict[str, object]
    phase_status: Optional[str] = "Phases 1-12 Complete: Full Risk-First Platform"
