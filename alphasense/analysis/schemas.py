"""Pydantic v2 domain models for technical, fundamental, and market-regime analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from alphasense.providers.base import DataFreshness, Exchange


class TrendDirection(str, Enum):
    """Directional classification for technical indicators and market regimes."""

    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"


class MarketRegimeType(str, Enum):
    """Macro and volatility regime classification for the Indian equity market."""

    BULL_LOW_VOL = "bull_low_vol"
    BULL_NORMAL_VOL = "bull_normal_vol"
    SIDEWAYS_CAUTIOUS = "sideways_cautious"
    BEAR_RISK_OFF = "bear_risk_off"
    HIGH_VOL_STRESS = "high_vol_stress"


class SupportResistanceLevels(BaseModel):
    """Nearest estimated support and resistance price zones."""

    nearest_support: Optional[float] = None
    secondary_support: Optional[float] = None
    nearest_resistance: Optional[float] = None
    secondary_resistance: Optional[float] = None
    period_low_52w: Optional[float] = None
    period_high_52w: Optional[float] = None
    distance_to_support_pct: Optional[float] = None
    distance_to_resistance_pct: Optional[float] = None


class TechnicalIndicatorsSnapshot(BaseModel):
    """Complete quantitative technical indicator snapshot for an equity."""

    symbol: str
    exchange: Exchange
    as_of_utc: datetime
    bars_analyzed: int
    latest_close: float
    freshness: DataFreshness

    # Trend & Moving Averages
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    ema_12: Optional[float] = None
    ema_20: Optional[float] = None
    ema_26: Optional[float] = None
    ema_50: Optional[float] = None

    # Oscillators & Trend Strength
    rsi_14: Optional[float] = None
    macd_line: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    adx_14: Optional[float] = None
    plus_di_14: Optional[float] = None
    minus_di_14: Optional[float] = None

    # Volatility & Bands
    bollinger_upper: Optional[float] = None
    bollinger_middle: Optional[float] = None
    bollinger_lower: Optional[float] = None
    bollinger_bandwidth_pct: Optional[float] = None
    bollinger_pct_b: Optional[float] = None
    atr_14: Optional[float] = None
    atr_pct: Optional[float] = None

    # Momentum & Relative Strength
    momentum_1m_pct: Optional[float] = None
    momentum_3m_pct: Optional[float] = None
    momentum_6m_pct: Optional[float] = None
    relative_strength_vs_nifty_1m_pct: Optional[float] = None
    relative_strength_vs_nifty_3m_pct: Optional[float] = None
    relative_strength_ratio: Optional[float] = None

    # Volume & Levels
    latest_volume: int = 0
    avg_volume_20d: Optional[float] = None
    volume_ratio_20d: Optional[float] = None
    volume_trend: TrendDirection = TrendDirection.NEUTRAL
    support_resistance: SupportResistanceLevels = Field(
        default_factory=SupportResistanceLevels
    )

    # Interpreted Score & Plain-English Takeaways
    technical_score: float = Field(ge=0.0, le=100.0)
    trend_direction: TrendDirection
    signals: list[str] = Field(default_factory=list)


class FundamentalSnapshot(BaseModel):
    """Normalized fundamental ratios and financial health metrics (never fabricated)."""

    symbol: str
    provider: str
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    currency: str = "INR"

    market_cap_inr: Optional[float] = None
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    pb_ratio: Optional[float] = None
    roe_pct: Optional[float] = None
    roce_pct: Optional[float] = None
    debt_to_equity: Optional[float] = None
    revenue_growth_pct: Optional[float] = None
    profit_growth_pct: Optional[float] = None
    earnings_growth_pct: Optional[float] = None
    operating_margin_pct: Optional[float] = None
    free_cash_flow_inr: Optional[float] = None
    fcf_yield_pct: Optional[float] = None
    dividend_yield_pct: Optional[float] = None

    data_completeness_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    fundamental_score: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    valuation_label: str = "Unavailable"
    strengths: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class SectorPerformanceItem(BaseModel):
    """Aggregated sector return and relative momentum snapshot."""

    sector: str
    stock_count: int
    avg_return_1m_pct: Optional[float] = None
    avg_return_3m_pct: Optional[float] = None
    trend: TrendDirection = TrendDirection.NEUTRAL


class MarketContextReport(BaseModel):
    """Macro, benchmark, volatility, and sector context for Indian equities."""

    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    regime: MarketRegimeType
    regime_label: str
    nifty_50_last: Optional[float] = None
    nifty_50_return_1m_pct: Optional[float] = None
    nifty_50_return_3m_pct: Optional[float] = None
    nifty_above_sma_50: Optional[bool] = None
    nifty_above_sma_200: Optional[bool] = None
    india_vix: Optional[float] = None
    vix_zone: str = "Unknown"
    realized_vol_annual_pct: Optional[float] = None
    risk_free_rate_annual_pct: float
    interest_rate_stance: str
    macro_notes: list[str] = Field(default_factory=list)
    sector_performance: list[SectorPerformanceItem] = Field(default_factory=list)


class StockAnalysisReport(BaseModel):
    """Combined Technical + Fundamental + Market-Context analysis for one stock."""

    symbol: str
    company_name: Optional[str] = None
    sector: Optional[str] = None
    exchange: Exchange
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    technical: TechnicalIndicatorsSnapshot
    fundamental: FundamentalSnapshot
    market_context: MarketContextReport
    composite_score: float = Field(ge=0.0, le=100.0)
    composite_bias: TrendDirection
    rationale: list[str] = Field(default_factory=list)
    risks_and_limitations: list[str] = Field(default_factory=list)
