"""Abstract market data provider contracts, normalized schemas, and typed errors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class DataFreshness(str, Enum):
    """Explicit classification of market data timeliness.

    AlphaSense never disguises delayed or end-of-day data as real-time quotes.
    """

    REAL_TIME = "real_time"
    DELAYED = "delayed"
    END_OF_DAY = "end_of_day"


class Exchange(str, Enum):
    """Indian equity exchanges and benchmark index namespace."""

    NSE = "NSE"
    BSE = "BSE"
    INDEX = "INDEX"


class ProviderError(Exception):
    """Base exception raised by market data providers."""


class SymbolNotFoundError(ProviderError):
    """Raised when a ticker symbol is invalid or has no market data."""


class RateLimitExceededError(ProviderError):
    """Raised when a provider's request quota is temporarily exhausted."""


class DataUnavailableError(ProviderError):
    """Raised when an upstream provider fails, times out, or returns empty data."""


class OHLCVBar(BaseModel):
    """Single normalized price/volume bar with optional corporate action events."""

    timestamp_utc: datetime
    open: float = Field(gt=0.0)
    high: float = Field(gt=0.0)
    low: float = Field(gt=0.0)
    close: float = Field(gt=0.0)
    volume: int = Field(ge=0)
    adj_close: Optional[float] = Field(default=None, gt=0.0)
    dividends: float = Field(default=0.0, ge=0.0)
    stock_splits: float = Field(default=0.0, ge=0.0)

    @field_validator("timestamp_utc")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        """Ensure bar timestamps are timezone-aware UTC datetimes."""
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class MarketQuote(BaseModel):
    """Point-in-time market quote with explicit freshness and delay disclosure."""

    symbol: str
    provider_symbol: str
    exchange: Exchange
    provider: str
    freshness: DataFreshness
    last_price: float = Field(gt=0.0)
    previous_close: Optional[float] = Field(default=None, gt=0.0)
    change: Optional[float] = None
    change_pct: Optional[float] = None
    day_high: Optional[float] = Field(default=None, gt=0.0)
    day_low: Optional[float] = Field(default=None, gt=0.0)
    volume: Optional[int] = Field(default=None, ge=0)
    market_cap_inr: Optional[float] = Field(default=None, ge=0.0)
    currency: str = "INR"
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    delay_minutes: Optional[int] = Field(default=None, ge=0)
    disclaimer: str = (
        "Indicative quote for research. Delayed data must not be treated as live execution pricing."
    )


class HistoricalSeries(BaseModel):
    """Normalized historical OHLCV time series returned by any provider."""

    symbol: str
    provider_symbol: str
    exchange: Exchange
    provider: str
    freshness: DataFreshness
    interval: str
    period: str
    bars: list[OHLCVBar]
    fetched_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    cached: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def bar_count(self) -> int:
        """Return total number of bars in the series."""
        return len(self.bars)

    @property
    def latest_close(self) -> Optional[float]:
        """Return the most recent closing price, or None when empty."""
        return self.bars[-1].close if self.bars else None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert normalized bars into a UTC-indexed Pandas OHLCV DataFrame."""
        if not self.bars:
            return pd.DataFrame(
                columns=[
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "adj_close",
                    "dividends",
                    "stock_splits",
                ]
            )
        rows = [
            {
                "timestamp_utc": bar.timestamp_utc,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "adj_close": bar.adj_close if bar.adj_close is not None else bar.close,
                "dividends": bar.dividends,
                "stock_splits": bar.stock_splits,
            }
            for bar in self.bars
        ]
        df = pd.DataFrame(rows)
        df = df.set_index("timestamp_utc").sort_index()
        return df


class BenchmarkSnapshot(BaseModel):
    """Snapshot and optional history of a market benchmark or volatility index."""

    benchmark_id: str
    name: str
    provider_symbol: str
    provider: str
    freshness: DataFreshness
    last_value: float = Field(gt=0.0)
    previous_close: Optional[float] = Field(default=None, gt=0.0)
    change_pct: Optional[float] = None
    as_of_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    bars: list[OHLCVBar] = Field(default_factory=list)


class MarketDataProvider(ABC):
    """Abstract base interface implemented by all historical and live data providers."""

    provider_name: str
    default_freshness: DataFreshness

    @abstractmethod
    def normalize_symbol(self, symbol: str, exchange: Exchange = Exchange.NSE) -> str:
        """Convert a canonical Indian ticker (e.g. RELIANCE) into provider format."""

    @abstractmethod
    def get_historical_ohlcv(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
        interval: str = "1d",
    ) -> HistoricalSeries:
        """Fetch historical OHLCV bars for an equity or index."""

    @abstractmethod
    def get_quote(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> MarketQuote:
        """Fetch the latest available market quote with explicit freshness tagging."""

    @abstractmethod
    def get_benchmark(
        self,
        benchmark_id: str,
        period: str = "6mo",
        interval: str = "1d",
    ) -> BenchmarkSnapshot:
        """Fetch an Indian market index or volatility benchmark snapshot."""
