"""Yahoo Finance market data provider for historical research and prototyping.

Note: Yahoo Finance data for NSE/BSE equities is delayed (~15 minutes intraday)
and intended for historical research and prototyping. Live brokerage execution
and real-time feeds integrate via Upstox in Phase 10.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import math
from typing import Any, Optional

import pandas as pd

from alphasense.configs.logging_config import get_logger
from alphasense.core.cache import CacheBackend, InMemoryTTLCache, TokenBucketRateLimiter
from alphasense.providers.base import (
    BenchmarkSnapshot,
    DataFreshness,
    DataUnavailableError,
    Exchange,
    HistoricalSeries,
    MarketDataProvider,
    MarketQuote,
    OHLCVBar,
    RateLimitExceededError,
    SymbolNotFoundError,
)
from alphasense.providers.universe import (
    canonicalize_symbol,
    get_benchmark_definition,
    resolve_yahoo_symbol,
)

logger = get_logger(__name__)

SUPPORTED_PERIODS = {"1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max"}
SUPPORTED_INTERVALS = {"15m", "1h", "1d", "1wk", "1mo"}


def _default_ticker_factory(yahoo_symbol: str) -> Any:
    """Create a `yfinance.Ticker` lazily so yfinance is imported only when needed."""
    import yfinance as yf

    return yf.Ticker(yahoo_symbol)


def _safe_float(value: Any) -> Optional[float]:
    """Convert numeric values safely to finite floats, returning None on NaN/errors."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _safe_int(value: Any) -> Optional[int]:
    """Convert numeric values safely to non-negative integers."""
    num = _safe_float(value)
    if num is None:
        return None
    return max(0, int(round(num)))


class YahooFinanceProvider(MarketDataProvider):
    """Modular Yahoo Finance provider with TTL caching and token-bucket rate limiting."""

    provider_name = "yahoo_finance"
    default_freshness = DataFreshness.DELAYED

    def __init__(
        self,
        cache: Optional[CacheBackend] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        ticker_factory: Optional[Callable[[str], Any]] = None,
        history_ttl_seconds: int = 900,
        quote_ttl_seconds: int = 60,
        rate_limit_timeout_seconds: float = 5.0,
    ) -> None:
        self._cache = cache or InMemoryTTLCache(max_items=1024)
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter(
            rate_per_second=3.0,
            capacity=6,
        )
        self._ticker_factory = ticker_factory or _default_ticker_factory
        self._history_ttl = history_ttl_seconds
        self._quote_ttl = quote_ttl_seconds
        self._rate_timeout = rate_limit_timeout_seconds

    def normalize_symbol(self, symbol: str, exchange: Exchange = Exchange.NSE) -> str:
        """Normalize an Indian equity ticker into Yahoo `.NS` / `.BO` format."""
        return resolve_yahoo_symbol(symbol=symbol, exchange=exchange)

    def _acquire_quota(self) -> None:
        """Acquire a rate-limiter token before hitting the upstream Yahoo endpoint."""
        if not self._rate_limiter.acquire(tokens=1.0, timeout_seconds=self._rate_timeout):
            raise RateLimitExceededError(
                "Yahoo Finance rate limit quota temporarily exhausted. Please retry shortly."
            )

    @staticmethod
    def _validate_period_and_interval(period: str, interval: str) -> tuple[str, str]:
        p = period.strip().lower()
        i = interval.strip().lower()
        if p not in SUPPORTED_PERIODS:
            raise ValueError(
                f"Unsupported period '{period}'. Allowed: {sorted(SUPPORTED_PERIODS)}"
            )
        if i not in SUPPORTED_INTERVALS:
            raise ValueError(
                f"Unsupported interval '{interval}'. Allowed: {sorted(SUPPORTED_INTERVALS)}"
            )
        return p, i

    @staticmethod
    def _parse_ohlcv_dataframe(df: pd.DataFrame, yahoo_symbol: str) -> list[OHLCVBar]:
        """Convert a yfinance DataFrame into validated, UTC-ordered OHLCVBar objects."""
        if df is None or df.empty:
            raise SymbolNotFoundError(
                f"No historical market data returned for '{yahoo_symbol}'."
            )

        frame = df.copy()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = [str(col[0]) for col in frame.columns]
        else:
            frame.columns = [str(col) for col in frame.columns]

        # Standardize column lookup case-insensitively.
        col_map = {col.strip().lower(): col for col in frame.columns}
        required = ("open", "high", "low", "close")
        for req in required:
            if req not in col_map:
                raise DataUnavailableError(
                    f"Provider response for '{yahoo_symbol}' missing required column '{req}'."
                )

        bars: list[OHLCVBar] = []
        for idx, row in frame.iterrows():
            ts = pd.Timestamp(idx)
            if pd.isna(ts):
                continue
            if ts.tzinfo is None:
                ts_utc = ts.to_pydatetime().replace(tzinfo=timezone.utc)
            else:
                ts_utc = ts.tz_convert("UTC").to_pydatetime()

            open_p = _safe_float(row[col_map["open"]])
            high_p = _safe_float(row[col_map["high"]])
            low_p = _safe_float(row[col_map["low"]])
            close_p = _safe_float(row[col_map["close"]])
            if None in (open_p, high_p, low_p, close_p):
                continue
            if min(open_p, high_p, low_p, close_p) <= 0.0:
                continue

            vol = _safe_int(row[col_map["volume"]]) if "volume" in col_map else 0
            adj_close = (
                _safe_float(row[col_map["adj close"]])
                if "adj close" in col_map
                else None
            )
            dividends = (
                _safe_float(row[col_map["dividends"]])
                if "dividends" in col_map
                else 0.0
            )
            splits = (
                _safe_float(row[col_map["stock splits"]])
                if "stock splits" in col_map
                else 0.0
            )

            bars.append(
                OHLCVBar(
                    timestamp_utc=ts_utc,
                    open=round(open_p, 4),
                    high=round(high_p, 4),
                    low=round(low_p, 4),
                    close=round(close_p, 4),
                    volume=vol or 0,
                    adj_close=round(adj_close, 4) if adj_close is not None else None,
                    dividends=max(0.0, dividends or 0.0),
                    stock_splits=max(0.0, splits or 0.0),
                )
            )

        if not bars:
            raise SymbolNotFoundError(
                f"All returned bars were invalid/empty for '{yahoo_symbol}'."
            )
        bars.sort(key=lambda b: b.timestamp_utc)
        return bars

    def get_historical_ohlcv(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
        interval: str = "1d",
    ) -> HistoricalSeries:
        """Fetch historical OHLCV bars with corporate actions and TTL caching."""
        norm_period, norm_interval = self._validate_period_and_interval(period, interval)
        yahoo_symbol = self.normalize_symbol(symbol, exchange=exchange)
        canonical = (
            symbol.strip().upper()
            if yahoo_symbol.startswith("^")
            else canonicalize_symbol(symbol)
        )
        cache_key = f"yf:hist:{yahoo_symbol}:{norm_period}:{norm_interval}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return HistoricalSeries(**{**cached, "cached": True})

        self._acquire_quota()
        try:
            ticker = self._ticker_factory(yahoo_symbol)
            df = ticker.history(
                period=norm_period,
                interval=norm_interval,
                auto_adjust=False,
                actions=True,
            )
        except SymbolNotFoundError:
            raise
        except Exception as exc:
            logger.warning("Yahoo history fetch failed for %s: %s", yahoo_symbol, exc)
            raise DataUnavailableError(
                f"Failed to retrieve historical data for '{yahoo_symbol}': {exc}"
            ) from exc

        bars = self._parse_ohlcv_dataframe(df, yahoo_symbol)
        freshness = (
            DataFreshness.END_OF_DAY
            if norm_interval in {"1d", "1wk", "1mo"}
            else DataFreshness.DELAYED
        )
        corporate_actions_count = sum(
            1 for b in bars if b.dividends > 0.0 or b.stock_splits > 0.0
        )

        series = HistoricalSeries(
            symbol=canonical,
            provider_symbol=yahoo_symbol,
            exchange=exchange,
            provider=self.provider_name,
            freshness=freshness,
            interval=norm_interval,
            period=norm_period,
            bars=bars,
            cached=False,
            metadata={
                "corporate_actions_events": corporate_actions_count,
                "delayed_source": True,
                "note": "Daily/historical research series via Yahoo Finance; dividends & splits tracked.",
            },
        )
        self._cache.set(cache_key, series.model_dump(mode="python"), ttl_seconds=self._history_ttl)
        return series

    def get_quote(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> MarketQuote:
        """Fetch latest delayed market quote for an Indian ticker."""
        yahoo_symbol = self.normalize_symbol(symbol, exchange=exchange)
        canonical = (
            symbol.strip().upper()
            if yahoo_symbol.startswith("^")
            else canonicalize_symbol(symbol)
        )
        cache_key = f"yf:quote:{yahoo_symbol}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return MarketQuote(**cached)

        self._acquire_quota()
        try:
            ticker = self._ticker_factory(yahoo_symbol)
            fast_info = getattr(ticker, "fast_info", None) or {}
            hist = ticker.history(period="5d", interval="1d", auto_adjust=False)
        except Exception as exc:
            logger.warning("Yahoo quote fetch failed for %s: %s", yahoo_symbol, exc)
            raise DataUnavailableError(
                f"Failed to retrieve quote for '{yahoo_symbol}': {exc}"
            ) from exc

        last_price = _safe_float(
            fast_info.get("lastPrice")
            if hasattr(fast_info, "get")
            else getattr(fast_info, "last_price", None)
        )
        prev_close = _safe_float(
            fast_info.get("previousClose")
            if hasattr(fast_info, "get")
            else getattr(fast_info, "previous_close", None)
        )
        day_high = _safe_float(
            fast_info.get("dayHigh")
            if hasattr(fast_info, "get")
            else getattr(fast_info, "day_high", None)
        )
        day_low = _safe_float(
            fast_info.get("dayLow")
            if hasattr(fast_info, "get")
            else getattr(fast_info, "day_low", None)
        )
        volume = _safe_int(
            fast_info.get("lastVolume")
            if hasattr(fast_info, "get")
            else getattr(fast_info, "last_volume", None)
        )
        market_cap = _safe_float(
            fast_info.get("marketCap")
            if hasattr(fast_info, "get")
            else getattr(fast_info, "market_cap", None)
        )

        # Fall back to the latest bar in 5d history if fast_info fields are missing.
        if hist is not None and not hist.empty:
            bars = self._parse_ohlcv_dataframe(hist, yahoo_symbol)
            latest_bar = bars[-1]
            if last_price is None:
                last_price = latest_bar.close
            if day_high is None:
                day_high = latest_bar.high
            if day_low is None:
                day_low = latest_bar.low
            if volume is None:
                volume = latest_bar.volume
            if prev_close is None and len(bars) >= 2:
                prev_close = bars[-2].close

        if last_price is None or last_price <= 0.0:
            raise SymbolNotFoundError(
                f"No valid market quote available for '{yahoo_symbol}'."
            )

        change = round(last_price - prev_close, 4) if prev_close else None
        change_pct = (
            round(((last_price - prev_close) / prev_close) * 100.0, 4)
            if prev_close
            else None
        )

        quote = MarketQuote(
            symbol=canonical,
            provider_symbol=yahoo_symbol,
            exchange=exchange,
            provider=self.provider_name,
            freshness=DataFreshness.DELAYED,
            last_price=round(last_price, 4),
            previous_close=round(prev_close, 4) if prev_close else None,
            change=change,
            change_pct=change_pct,
            day_high=round(day_high, 4) if day_high else None,
            day_low=round(day_low, 4) if day_low else None,
            volume=volume,
            market_cap_inr=round(market_cap, 2) if market_cap else None,
            currency="INR",
            as_of_utc=datetime.now(timezone.utc),
            delay_minutes=15,
            disclaimer=(
                "Delayed market quote via Yahoo Finance (~15 min delay). "
                "Real-time brokerage quotes will be integrated via Upstox in Phase 10."
            ),
        )
        self._cache.set(cache_key, quote.model_dump(mode="python"), ttl_seconds=self._quote_ttl)
        return quote

    def get_benchmark(
        self,
        benchmark_id: str,
        period: str = "6mo",
        interval: str = "1d",
    ) -> BenchmarkSnapshot:
        """Fetch historical series and latest snapshot for an Indian market benchmark."""
        definition = get_benchmark_definition(benchmark_id)
        series = self.get_historical_ohlcv(
            symbol=definition.benchmark_id,
            exchange=definition.exchange,
            period=period,
            interval=interval,
        )
        latest = series.bars[-1]
        prev_close = series.bars[-2].close if len(series.bars) >= 2 else None
        change_pct = (
            round(((latest.close - prev_close) / prev_close) * 100.0, 4)
            if prev_close
            else None
        )
        return BenchmarkSnapshot(
            benchmark_id=definition.benchmark_id,
            name=definition.name,
            provider_symbol=definition.yahoo_symbol,
            provider=self.provider_name,
            freshness=series.freshness,
            last_value=latest.close,
            previous_close=prev_close,
            change_pct=change_pct,
            as_of_utc=latest.timestamp_utc,
            bars=series.bars,
        )
