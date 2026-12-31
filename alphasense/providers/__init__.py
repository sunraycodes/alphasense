"""Modular market data provider contracts, Indian market universe, and adapters."""

from alphasense.providers.base import (
    BenchmarkSnapshot,
    DataFreshness,
    DataUnavailableError,
    Exchange,
    HistoricalSeries,
    MarketDataProvider,
    MarketQuote,
    OHLCVBar,
    ProviderError,
    RateLimitExceededError,
    SymbolNotFoundError,
)
from alphasense.providers.news_provider import (
    CompositeNewsProvider,
    GDELTNewsProvider,
    NewsAPIProvider,
    NewsProvider,
    RawNewsArticle,
)
from alphasense.providers.service import MarketDataService
from alphasense.providers.universe import (
    CURATED_INDIAN_UNIVERSE,
    INDIAN_BENCHMARKS,
    BenchmarkDefinition,
    StockMetadata,
    filter_universe,
    get_benchmark_definition,
    get_stock_metadata,
    resolve_yahoo_symbol,
)
from alphasense.providers.upstox import (
    UpstoxAccountSummary,
    UpstoxFundsSummary,
    UpstoxHolding,
    UpstoxProvider,
    create_upstox_provider_from_settings,
)
from alphasense.providers.yahoo import YahooFinanceProvider

__all__ = [
    "BenchmarkDefinition",
    "BenchmarkSnapshot",
    "CURATED_INDIAN_UNIVERSE",
    "CompositeNewsProvider",
    "DataFreshness",
    "DataUnavailableError",
    "Exchange",
    "GDELTNewsProvider",
    "HistoricalSeries",
    "INDIAN_BENCHMARKS",
    "MarketDataProvider",
    "MarketDataService",
    "MarketQuote",
    "NewsAPIProvider",
    "NewsProvider",
    "OHLCVBar",
    "ProviderError",
    "RateLimitExceededError",
    "RawNewsArticle",
    "StockMetadata",
    "SymbolNotFoundError",
    "YahooFinanceProvider",
    "filter_universe",
    "get_benchmark_definition",
    "get_stock_metadata",
    "resolve_yahoo_symbol",
]
