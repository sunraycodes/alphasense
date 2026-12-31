"""Unit and integration tests for Phase 2 market data providers, persistence, and API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache, TokenBucketRateLimiter
from alphasense.core.schemas import MarketCapPreference, MarketPreference
from alphasense.database.models import AuditEventRecord, MarketOHLCVRecord
from alphasense.providers.base import (
    DataFreshness,
    Exchange,
    RateLimitExceededError,
    SymbolNotFoundError,
)
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import (
    filter_universe,
    resolve_yahoo_symbol,
)
from alphasense.providers.yahoo import YahooFinanceProvider


class FakeTicker:
    """Deterministic in-memory stand-in for `yfinance.Ticker`."""

    def __init__(
        self,
        history_df: pd.DataFrame,
        fast_info: dict[str, Any] | None = None,
        fail_on_history: bool = False,
    ) -> None:
        self._history_df = history_df
        self.fast_info = fast_info if fast_info is not None else {}
        self._fail_on_history = fail_on_history
        self.history_calls: list[dict[str, Any]] = []

    def history(self, **kwargs: Any) -> pd.DataFrame:
        self.history_calls.append(kwargs)
        if self._fail_on_history:
            raise RuntimeError("Upstream simulated timeout")
        return self._history_df.copy()


def _sample_ohlcv_df(include_corporate_actions: bool = True) -> pd.DataFrame:
    dates = pd.to_datetime(
        ["2026-12-16 09:15:00", "2026-12-17 09:15:00", "2026-12-18 09:15:00"]
    ).tz_localize("Asia/Kolkata")
    data = {
        "Open": [2900.0, 2925.0, 2940.0],
        "High": [2930.0, 2955.0, 2975.0],
        "Low": [2890.0, 2910.0, 2935.0],
        "Close": [2920.0, 2945.0, 2960.0],
        "Adj Close": [2920.0, 2945.0, 2960.0],
        "Volume": [4_100_000, 3_800_000, 5_200_000],
    }
    if include_corporate_actions:
        data["Dividends"] = [0.0, 10.0, 0.0]
        data["Stock Splits"] = [0.0, 0.0, 0.0]
    return pd.DataFrame(data, index=dates)


def test_symbol_normalization_and_universe_filtering() -> None:
    assert resolve_yahoo_symbol("reliance", Exchange.NSE) == "RELIANCE.NS"
    assert resolve_yahoo_symbol("tcs", Exchange.BSE) == "TCS.BO"
    assert resolve_yahoo_symbol("INFY.NS", Exchange.BSE) == "INFY.NS"
    assert resolve_yahoo_symbol("NIFTY_50", Exchange.NSE) == "^NSEI"
    assert resolve_yahoo_symbol("NIFTY_500", Exchange.NSE) == "^CRSLDX"
    assert resolve_yahoo_symbol("INDIA_VIX", Exchange.INDEX) == "^INDIAVIX"

    bse_small = filter_universe(
        preferred_market=MarketPreference.BSE,
        market_cap_preference=MarketCapPreference.SMALL_CAP,
    )
    symbols = {s.symbol for s in bse_small}
    # CDSL is marked bse_listed=False in the curated universe
    assert "CDSL" not in symbols
    assert "KPITTECH" in symbols

    it_large = filter_universe(
        preferred_market=MarketPreference.NSE,
        market_cap_preference=MarketCapPreference.LARGE_CAP,
        sector_preferences=["information technology"],
    )
    assert {s.symbol for s in it_large} == {"TCS", "INFY"}


def test_yahoo_provider_parses_multiindex_actions_and_caches() -> None:
    df = _sample_ohlcv_df(include_corporate_actions=True)
    # Simulate yfinance MultiIndex columns like ('Close', 'RELIANCE.NS')
    df.columns = pd.MultiIndex.from_tuples([(c, "RELIANCE.NS") for c in df.columns])

    call_count = 0

    def factory(symbol: str) -> FakeTicker:
        nonlocal call_count
        call_count += 1
        assert symbol == "RELIANCE.NS"
        return FakeTicker(df)

    provider = YahooFinanceProvider(
        cache=InMemoryTTLCache(max_items=64),
        ticker_factory=factory,
    )

    series_1 = provider.get_historical_ohlcv("RELIANCE", Exchange.NSE, period="1mo", interval="1d")
    assert series_1.symbol == "RELIANCE"
    assert series_1.provider_symbol == "RELIANCE.NS"
    assert series_1.freshness == DataFreshness.END_OF_DAY
    assert series_1.cached is False
    assert series_1.bar_count == 3
    assert series_1.bars[1].dividends == 10.0
    assert series_1.metadata["corporate_actions_events"] == 1
    assert series_1.bars[0].timestamp_utc.tzinfo == timezone.utc

    frame = series_1.to_dataframe()
    assert list(frame.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_close",
        "dividends",
        "stock_splits",
    ]
    assert len(frame) == 3

    # Second identical call hits TTL cache and does not invoke factory
    series_2 = provider.get_historical_ohlcv("RELIANCE", Exchange.NSE, period="1mo", interval="1d")
    assert series_2.cached is True
    assert call_count == 1


def test_yahoo_provider_quote_falls_back_and_tags_delayed() -> None:
    df = _sample_ohlcv_df(include_corporate_actions=False)

    def factory(symbol: str) -> FakeTicker:
        return FakeTicker(df, fast_info={"marketCap": 19_500_000_000_000})

    provider = YahooFinanceProvider(
        cache=InMemoryTTLCache(max_items=32),
        ticker_factory=factory,
    )
    quote = provider.get_quote("RELIANCE", Exchange.NSE)
    assert quote.freshness == DataFreshness.DELAYED
    assert quote.delay_minutes == 15
    assert quote.last_price == 2960.0
    assert quote.previous_close == 2945.0
    assert quote.change == 15.0
    assert quote.market_cap_inr == 19_500_000_000_000.0


def test_yahoo_provider_raises_on_empty_or_rate_limit() -> None:
    empty_provider = YahooFinanceProvider(
        ticker_factory=lambda _s: FakeTicker(pd.DataFrame())
    )
    with pytest.raises(SymbolNotFoundError):
        empty_provider.get_historical_ohlcv("INVALIDTICKER", Exchange.NSE)

    exhausted_limiter = TokenBucketRateLimiter(rate_per_second=0.1, capacity=1)
    assert exhausted_limiter.try_acquire(1.0) is True
    limited_provider = YahooFinanceProvider(
        rate_limiter=exhausted_limiter,
        rate_limit_timeout_seconds=0.0,
        ticker_factory=lambda _s: FakeTicker(_sample_ohlcv_df()),
    )
    with pytest.raises(RateLimitExceededError):
        limited_provider.get_historical_ohlcv("TCS", Exchange.NSE)


def test_market_service_persists_idempotently_and_isolates_benchmark_errors(
    test_engine: Engine,
) -> None:
    sample_df = _sample_ohlcv_df()

    def factory(symbol: str) -> FakeTicker:
        if symbol == "^CRSLDX":
            return FakeTicker(pd.DataFrame(), fail_on_history=True)
        return FakeTicker(sample_df)

    provider = YahooFinanceProvider(
        cache=InMemoryTTLCache(max_items=64),
        ticker_factory=factory,
    )
    service = MarketDataService(provider=provider)

    with Session(test_engine) as session:
        first = service.get_historical_ohlcv(
            symbol="TCS",
            exchange=Exchange.NSE,
            period="1mo",
            interval="1d",
            db=session,
            persist=True,
        )
        assert first.metadata["persisted_inserted"] == 3
        assert first.metadata["persisted_updated"] == 0

        # Re-persisting the same bars should update instead of duplicating
        second = service.get_historical_ohlcv(
            symbol="TCS",
            exchange=Exchange.NSE,
            period="1mo",
            interval="1d",
            db=session,
            persist=True,
        )
        assert second.metadata["persisted_inserted"] == 0
        assert second.metadata["persisted_updated"] == 3

        stored = service.load_stored_historical(session, "TCS", Exchange.NSE, "1d")
        assert len(stored) == 3
        assert stored[-1].close == 2960.0

        db_count = len(session.scalars(select(MarketOHLCVRecord)).all())
        assert db_count == 3
        audit_rows = session.scalars(select(AuditEventRecord)).all()
        assert len(audit_rows) == 2

    overview = service.get_benchmarks_overview(
        benchmark_ids=["NIFTY_50", "NIFTY_500"],
        period="1mo",
        interval="1d",
    )
    assert len(overview["benchmarks"]) == 1
    assert overview["benchmarks"][0].benchmark_id == "NIFTY_50"
    assert "NIFTY_500" in overview["errors"]


def test_phase2_fastapi_endpoints(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    sample_df = _sample_ohlcv_df()

    def factory(symbol: str) -> FakeTicker:
        if symbol == "MISSING.NS":
            return FakeTicker(pd.DataFrame())
        return FakeTicker(
            sample_df,
            fast_info={"lastPrice": 2965.0, "previousClose": 2945.0},
        )

    cache = InMemoryTTLCache(max_items=64)
    provider = YahooFinanceProvider(cache=cache, ticker_factory=factory)
    service = MarketDataService(provider=provider, cache=cache)
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=cache,
        market_service=service,
    )

    with TestClient(app) as client:
        uni_resp = client.get(
            "/api/v1/market/universe",
            params={"preferred_market": "NSE", "market_cap_preference": "large_cap"},
        )
        assert uni_resp.status_code == 200
        assert len(uni_resp.json()) >= 10

        hist_resp = client.get(
            "/api/v1/market/historical/RELIANCE",
            params={"exchange": "NSE", "period": "1mo", "interval": "1d", "persist": "true"},
        )
        assert hist_resp.status_code == 200
        hist_body = hist_resp.json()
        assert hist_body["symbol"] == "RELIANCE"
        assert hist_body["freshness"] == "end_of_day"
        assert len(hist_body["bars"]) == 3
        assert hist_body["metadata"]["persisted_inserted"] == 3

        quote_resp = client.get("/api/v1/market/quote/RELIANCE")
        assert quote_resp.status_code == 200
        quote_body = quote_resp.json()
        assert quote_body["freshness"] == "delayed"
        assert quote_body["last_price"] == 2965.0

        bench_resp = client.get("/api/v1/market/benchmarks")
        assert bench_resp.status_code == 200
        bench_body = bench_resp.json()
        assert len(bench_body["benchmarks"]) == 5
        assert bench_body["errors"] == {}

        missing_resp = client.get("/api/v1/market/historical/MISSING")
        assert missing_resp.status_code == 404

        bad_period_resp = client.get(
            "/api/v1/market/historical/RELIANCE",
            params={"period": "invalid_period"},
        )
        assert bad_period_resp.status_code == 422
