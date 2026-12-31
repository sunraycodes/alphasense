"""Technical, fundamental, and market-regime quantitative analysis engines."""

from alphasense.analysis.fundamental import (
    FundamentalDataProvider,
    YahooFundamentalProvider,
    compute_roce_from_statements,
    evaluate_fundamentals,
)
from alphasense.analysis.market_regime import (
    analyze_market_context,
    classify_india_vix,
    classify_interest_rate_stance,
    compute_sector_performance,
)
from alphasense.analysis.news_service import NewsIntelligenceService
from alphasense.analysis.schemas import (
    FundamentalSnapshot,
    MarketContextReport,
    MarketRegimeType,
    SectorPerformanceItem,
    StockAnalysisReport,
    SupportResistanceLevels,
    TechnicalIndicatorsSnapshot,
    TrendDirection,
)
from alphasense.analysis.sentiment import (
    NewsEventCategory,
    NewsIntelligenceReport,
    NewsSummaryItem,
    SentimentLabel,
    StructuredNewsSummarizer,
    classify_news_event,
    score_financial_sentiment,
)
from alphasense.analysis.service import StockAnalysisService
from alphasense.analysis.technical import (
    analyze_technicals,
    compute_adx,
    compute_atr,
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
    estimate_support_resistance,
)

__all__ = [
    "FundamentalDataProvider",
    "FundamentalSnapshot",
    "MarketContextReport",
    "MarketRegimeType",
    "SectorPerformanceItem",
    "StockAnalysisReport",
    "StockAnalysisService",
    "SupportResistanceLevels",
    "TechnicalIndicatorsSnapshot",
    "TrendDirection",
    "YahooFundamentalProvider",
    "analyze_market_context",
    "analyze_technicals",
    "classify_india_vix",
    "classify_interest_rate_stance",
    "compute_adx",
    "compute_atr",
    "compute_bollinger_bands",
    "compute_macd",
    "compute_roce_from_statements",
    "compute_rsi",
    "compute_sector_performance",
    "estimate_support_resistance",
    "evaluate_fundamentals",
]
