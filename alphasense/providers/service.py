"""Market data service orchestrating providers, TTL cache, and SQLAlchemy persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from alphasense.configs.logging_config import get_logger
from alphasense.core.cache import CacheBackend
from alphasense.database.models import AuditEventRecord, MarketOHLCVRecord
from alphasense.providers.base import (
    BenchmarkSnapshot,
    Exchange,
    HistoricalSeries,
    MarketDataProvider,
    MarketQuote,
    OHLCVBar,
    ProviderError,
)
from alphasense.providers.universe import INDIAN_BENCHMARKS, canonicalize_symbol
from alphasense.providers.yahoo import YahooFinanceProvider

logger = get_logger(__name__)


class MarketDataService:
    """High-level coordinator for fetching, caching, and storing market data."""

    def __init__(
        self,
        provider: Optional[MarketDataProvider] = None,
        cache: Optional[CacheBackend] = None,
    ) -> None:
        self.provider: MarketDataProvider = provider or YahooFinanceProvider(cache=cache)

    def get_quote(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
    ) -> MarketQuote:
        """Return latest quote from the active provider."""
        return self.provider.get_quote(symbol=symbol, exchange=exchange)

    def get_historical_ohlcv(
        self,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
        interval: str = "1d",
        db: Optional[Session] = None,
        persist: bool = False,
    ) -> HistoricalSeries:
        """Fetch historical OHLCV bars and optionally upsert them into SQL storage."""
        series = self.provider.get_historical_ohlcv(
            symbol=symbol,
            exchange=exchange,
            period=period,
            interval=interval,
        )
        if persist and db is not None:
            inserted, updated = self.persist_historical_series(db, series)
            series.metadata["persisted_inserted"] = inserted
            series.metadata["persisted_updated"] = updated
        return series

    def persist_historical_series(
        self,
        db: Session,
        series: HistoricalSeries,
    ) -> tuple[int, int]:
        """Idempotently upsert a HistoricalSeries into `market_ohlcv_bars`."""
        if not series.bars:
            return 0, 0

        existing_rows = db.scalars(
            select(MarketOHLCVRecord).where(
                MarketOHLCVRecord.symbol == series.symbol,
                MarketOHLCVRecord.exchange == series.exchange.value,
                MarketOHLCVRecord.interval == series.interval,
            )
        ).all()
        by_ts: dict[datetime, MarketOHLCVRecord] = {
            (
                row.timestamp_utc.replace(tzinfo=timezone.utc)
                if row.timestamp_utc.tzinfo is None
                else row.timestamp_utc.astimezone(timezone.utc)
            ): row
            for row in existing_rows
        }

        inserted = 0
        updated = 0
        now_utc = datetime.now(timezone.utc)

        for bar in series.bars:
            existing = by_ts.get(bar.timestamp_utc)
            if existing is None:
                db.add(
                    MarketOHLCVRecord(
                        symbol=series.symbol,
                        exchange=series.exchange.value,
                        provider=series.provider,
                        interval=series.interval,
                        timestamp_utc=bar.timestamp_utc,
                        open=bar.open,
                        high=bar.high,
                        low=bar.low,
                        close=bar.close,
                        volume=bar.volume,
                        adj_close=bar.adj_close,
                        dividends=bar.dividends,
                        stock_splits=bar.stock_splits,
                        fetched_at_utc=now_utc,
                    )
                )
                inserted += 1
            else:
                existing.open = bar.open
                existing.high = bar.high
                existing.low = bar.low
                existing.close = bar.close
                existing.volume = bar.volume
                existing.adj_close = bar.adj_close
                existing.dividends = bar.dividends
                existing.stock_splits = bar.stock_splits
                existing.provider = series.provider
                existing.fetched_at_utc = now_utc
                updated += 1

        db.add(
            AuditEventRecord(
                event_type="market_ohlcv_persisted",
                detail=(
                    f"symbol={series.symbol}; exchange={series.exchange.value}; "
                    f"interval={series.interval}; inserted={inserted}; updated={updated}"
                ),
            )
        )
        db.commit()
        return inserted, updated

    def load_stored_historical(
        self,
        db: Session,
        symbol: str,
        exchange: Exchange = Exchange.NSE,
        interval: str = "1d",
        limit: Optional[int] = None,
    ) -> list[OHLCVBar]:
        """Load persisted OHLCV bars from SQLite/PostgreSQL in chronological order."""
        canonical = canonicalize_symbol(symbol)
        stmt = (
            select(MarketOHLCVRecord)
            .where(
                MarketOHLCVRecord.symbol == canonical,
                MarketOHLCVRecord.exchange == exchange.value,
                MarketOHLCVRecord.interval == interval,
            )
            .order_by(MarketOHLCVRecord.timestamp_utc.asc())
        )
        rows = db.scalars(stmt).all()
        if limit is not None and limit > 0:
            rows = rows[-limit:]
        return [
            OHLCVBar(
                timestamp_utc=row.timestamp_utc,
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
                volume=row.volume,
                adj_close=row.adj_close,
                dividends=row.dividends,
                stock_splits=row.stock_splits,
            )
            for row in rows
        ]

    def get_benchmarks_overview(
        self,
        benchmark_ids: Optional[list[str]] = None,
        period: str = "1mo",
        interval: str = "1d",
    ) -> dict[str, Any]:
        """Fetch benchmark snapshots while isolating per-index upstream failures."""
        targets = benchmark_ids or list(INDIAN_BENCHMARKS.keys())
        snapshots: list[BenchmarkSnapshot] = []
        errors: dict[str, str] = {}

        for bench_id in targets:
            try:
                snapshots.append(
                    self.provider.get_benchmark(
                        benchmark_id=bench_id,
                        period=period,
                        interval=interval,
                    )
                )
            except (ProviderError, ValueError) as exc:
                logger.warning("Benchmark fetch failed for %s: %s", bench_id, exc)
                errors[bench_id] = str(exc)

        return {"benchmarks": snapshots, "errors": errors}

    def fetch_universe_batch(
        self,
        symbols: list[str],
        exchange: Exchange = Exchange.NSE,
        period: str = "1y",
        interval: str = "1d",
        db: Optional[Session] = None,
        persist: bool = False,
    ) -> tuple[dict[str, HistoricalSeries], dict[str, str]]:
        """Fetch historical series for multiple tickers with per-symbol fault isolation."""
        results: dict[str, HistoricalSeries] = {}
        errors: dict[str, str] = {}

        for raw_symbol in symbols:
            try:
                series = self.get_historical_ohlcv(
                    symbol=raw_symbol,
                    exchange=exchange,
                    period=period,
                    interval=interval,
                    db=db,
                    persist=persist,
                )
                results[series.symbol] = series
            except (ProviderError, ValueError) as exc:
                logger.warning("Batch fetch skipped %s: %s", raw_symbol, exc)
                errors[raw_symbol] = str(exc)

        return results, errors
