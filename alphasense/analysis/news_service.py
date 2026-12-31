"""News Intelligence Service orchestrating news providers, NLP sentiment, and summaries."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from alphasense.analysis.sentiment import (
    NewsIntelligenceReport,
    NewsSummaryItem,
    SentimentLabel,
    StructuredNewsSummarizer,
)
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import CacheBackend
from alphasense.providers.news_provider import (
    CompositeNewsProvider,
    GDELTNewsProvider,
    NewsAPIProvider,
    NewsProvider,
)
from alphasense.providers.universe import canonicalize_symbol, get_stock_metadata


class NewsIntelligenceService:
    """High-level coordinator for financial news retrieval, sentiment scoring, and summaries."""

    def __init__(
        self,
        provider: Optional[NewsProvider] = None,
        summarizer: Optional[StructuredNewsSummarizer] = None,
        cache: Optional[CacheBackend] = None,
        settings: Optional[AppSettings] = None,
    ) -> None:
        if provider is not None:
            self.provider = provider
        else:
            providers: list[NewsProvider] = []
            if settings is not None and settings.newsapi_key.get_secret_value().strip():
                providers.append(
                    NewsAPIProvider(
                        api_key=settings.newsapi_key.get_secret_value(),
                        cache=cache,
                    )
                )
            providers.append(GDELTNewsProvider(cache=cache))
            self.provider = CompositeNewsProvider(providers)

        if summarizer is not None:
            self.summarizer = summarizer
        elif settings is not None:
            self.summarizer = StructuredNewsSummarizer(
                llm_provider=settings.llm_provider,
                llm_api_key=settings.llm_api_key.get_secret_value(),
                llm_model=settings.llm_model,
            )
        else:
            self.summarizer = StructuredNewsSummarizer()

    def _build_report(
        self,
        query_subject: str,
        related_stock: str,
        search_query: str,
        limit: int = 10,
        use_llm: bool = True,
    ) -> NewsIntelligenceReport:
        articles = self.provider.fetch_news(query=search_query, limit=limit)
        summaries: list[NewsSummaryItem] = []
        providers_used: set[str] = set()

        pos_count = 0
        neu_count = 0
        neg_count = 0
        pos_devs: list[str] = []
        neg_devs: list[str] = []

        for art in articles:
            providers_used.add(art.provider)
            item = self.summarizer.summarize_article(
                article=art,
                related_stock=related_stock,
                use_llm=use_llm,
            )
            summaries.append(item)
            if item.sentiment == SentimentLabel.POSITIVE:
                pos_count += 1
                if len(pos_devs) < 4:
                    pos_devs.append(f"{item.headline} ({item.source})")
            elif item.sentiment == SentimentLabel.NEGATIVE:
                neg_count += 1
                if len(neg_devs) < 4:
                    neg_devs.append(f"{item.headline} ({item.source})")
            else:
                neu_count += 1

        avg_score = (
            round(sum(s.sentiment_score for s in summaries) / len(summaries), 4)
            if summaries
            else 0.0
        )
        if avg_score >= 0.15:
            overall = SentimentLabel.POSITIVE
        elif avg_score <= -0.15:
            overall = SentimentLabel.NEGATIVE
        else:
            overall = SentimentLabel.NEUTRAL

        return NewsIntelligenceReport(
            query_subject=query_subject,
            as_of_utc=datetime.now(timezone.utc),
            article_count=len(summaries),
            overall_sentiment=overall,
            average_sentiment_score=avg_score,
            positive_count=pos_count,
            neutral_count=neu_count,
            negative_count=neg_count,
            positive_developments=pos_devs,
            negative_developments=neg_devs,
            summaries=summaries,
            providers_used=sorted(providers_used),
        )

    def get_stock_news_intelligence(
        self,
        symbol: str,
        limit: int = 10,
        use_llm: bool = True,
    ) -> NewsIntelligenceReport:
        """Fetch, classify, and summarize recent financial news for an Indian equity."""
        canonical = canonicalize_symbol(symbol)
        meta = get_stock_metadata(canonical)
        if meta is not None:
            short_name = meta.company_name.replace(" Ltd", "").strip()
            query = f'("{canonical}" OR "{short_name}") AND (NSE OR BSE OR India OR stock)'
        else:
            query = f'"{canonical}" AND (NSE OR BSE OR India)'

        return self._build_report(
            query_subject=canonical,
            related_stock=canonical,
            search_query=query,
            limit=limit,
            use_llm=use_llm,
        )

    def get_market_news_intelligence(
        self,
        limit: int = 12,
        use_llm: bool = True,
    ) -> NewsIntelligenceReport:
        """Fetch, classify, and summarize Indian macro & market-wide headlines."""
        query = '("Nifty 50" OR "Sensex" OR "RBI" OR "SEBI" OR "Indian stock market")'
        return self._build_report(
            query_subject="Indian Equity Market (NSE/BSE)",
            related_stock="MARKET",
            search_query=query,
            limit=limit,
            use_llm=use_llm,
        )
