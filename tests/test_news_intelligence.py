"""Unit and integration tests for Phase 7 Financial News Intelligence & Sentiment."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
import httpx
from sqlalchemy import Engine

from alphasense.analysis.news_service import NewsIntelligenceService
from alphasense.analysis.sentiment import (
    NewsEventCategory,
    SentimentLabel,
    StructuredNewsSummarizer,
    classify_news_event,
    score_financial_sentiment,
)
from alphasense.app.backend.main import create_app
from alphasense.configs.settings import AppSettings
from alphasense.core.cache import InMemoryTTLCache
from alphasense.providers.news_provider import (
    CompositeNewsProvider,
    GDELTNewsProvider,
    NewsAPIProvider,
)


def test_financial_sentiment_negation_and_event_classification() -> None:
    pos_label, pos_score = score_financial_sentiment(
        "TCS Q3 net profit beats estimates with record order win and dividend"
    )
    assert pos_label == SentimentLabel.POSITIVE
    assert pos_score > 0.3
    assert (
        classify_news_event("TCS Q3 net profit beats estimates", pos_label)
        == NewsEventCategory.EARNINGS
    )

    neg_label, neg_score = score_financial_sentiment(
        "SEBI imposes penalty after investigation into disclosure lapses"
    )
    assert neg_label == SentimentLabel.NEGATIVE
    assert neg_score < -0.3
    assert (
        classify_news_event("SEBI imposes penalty after investigation", neg_label)
        == NewsEventCategory.REGULATORY
    )

    # Negation flips negative words rather than falsely scoring bearish.
    negated_label, negated_score = score_financial_sentiment(
        "Company confirms no penalty and says margins are not weak"
    )
    assert negated_label != SentimentLabel.NEGATIVE
    assert negated_score >= 0.0

    assert (
        classify_news_event("Reliance announces acquisition of renewable energy stake", SentimentLabel.NEUTRAL)
        == NewsEventCategory.MERGERS_ACQUISITIONS
    )
    assert (
        classify_news_event("RBI keeps repo rate unchanged amid cooling inflation", SentimentLabel.NEUTRAL)
        == NewsEventCategory.MACROECONOMIC
    )
    assert (
        classify_news_event("Infosys board appoints new CFO after resignation", SentimentLabel.NEUTRAL)
        == NewsEventCategory.MANAGEMENT
    )


def test_news_providers_deduplicate_cache_and_handle_outages() -> None:
    newsapi_calls = 0

    def newsapi_handler(request: httpx.Request) -> httpx.Response:
        nonlocal newsapi_calls
        newsapi_calls += 1
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "Reliance Industries Q3 profit surges 18% on retail growth",
                        "source": {"name": "Mint"},
                        "publishedAt": "2026-12-20T08:00:00Z",
                        "url": "https://example.com/mint-rel",
                        "description": "Strong EBITDA margin expansion across Jio and retail.",
                    },
                    {
                        "title": "[Removed]",
                        "source": {"name": "Unknown"},
                        "publishedAt": "2026-12-20T07:00:00Z",
                        "url": "https://example.com/removed",
                    },
                ]
            },
        )

    def gdelt_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        # Duplicate headline should be deduplicated against NewsAPI.
                        "title": "Reliance Industries Q3 profit surges 18% on retail growth",
                        "domain": "economictimes.indiatimes.com",
                        "seendate": "20261220T080500Z",
                        "url": "https://example.com/et-dup",
                    },
                    {
                        "title": "SEBI approves new retail framework for Indian equities",
                        "domain": "business-standard.com",
                        "seendate": "20261220T090000Z",
                        "url": "https://example.com/bs-sebi",
                    },
                ]
            },
        )

    cache = InMemoryTTLCache(max_items=64)
    na_client = httpx.Client(transport=httpx.MockTransport(newsapi_handler))
    gd_client = httpx.Client(transport=httpx.MockTransport(gdelt_handler))

    composite = CompositeNewsProvider(
        [
            NewsAPIProvider(api_key="test-key", cache=cache, http_client=na_client),
            GDELTNewsProvider(cache=cache, http_client=gd_client),
        ]
    )

    items_1 = composite.fetch_news("Reliance", limit=10)
    items_2 = composite.fetch_news("Reliance", limit=10)
    assert len(items_1) == 2
    assert len(items_2) == 2
    assert newsapi_calls == 1  # Second call served from TTL cache

    # Outage / HTTP 500 must fail gracefully with [] rather than crashing.
    failing_client = httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500))
    )
    failing_gdelt = GDELTNewsProvider(cache=InMemoryTTLCache(16), http_client=failing_client)
    assert failing_gdelt.fetch_news("TCS", limit=5) == []


def test_structured_llm_summarizer_and_fallback() -> None:
    def openai_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "Reliance posted 18% profit growth driven by retail and telecom.",
                                    "potential_market_impact": "Positive earnings surprise may support near-term sentiment.",
                                }
                            )
                        }
                    }
                ]
            },
        )

    llm_client = httpx.Client(transport=httpx.MockTransport(openai_handler))
    summarizer = StructuredNewsSummarizer(
        llm_provider="openai",
        llm_api_key="sk-test-123",
        llm_model="gpt-4o-mini",
        http_client=llm_client,
    )

    from alphasense.providers.news_provider import RawNewsArticle
    from datetime import datetime, timezone

    art = RawNewsArticle(
        headline="Reliance Industries Q3 profit surges 18%",
        source="Mint",
        published_at_utc=datetime(2026, 12, 20, 8, 0, tzinfo=timezone.utc),
        url="https://example.com/rel",
        snippet="Strong quarterly numbers.",
        provider="newsapi",
    )
    item = summarizer.summarize_article(art, related_stock="RELIANCE", use_llm=True)
    assert item.summarizer_mode == "llm:gpt-4o-mini"
    assert item.related_stock == "RELIANCE"
    assert item.source_reference == "https://example.com/rel"
    assert "18% profit growth" in item.summary

    fallback = StructuredNewsSummarizer(llm_provider="none", llm_api_key="")
    fb_item = fallback.summarize_article(art, related_stock="RELIANCE", use_llm=True)
    assert fb_item.summarizer_mode == "extractive_nlp"
    assert fb_item.potential_market_impact != ""


def test_phase7_news_fastapi_endpoints(
    test_settings: AppSettings,
    test_engine: Engine,
) -> None:
    def gdelt_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "articles": [
                    {
                        "title": "Infosys wins major AI cloud contract in Europe",
                        "domain": "livemint.com",
                        "seendate": "20261220T100000Z",
                        "url": "https://example.com/infy-win",
                    },
                    {
                        "title": "IT sector faces mild margin warning amid client slowdown",
                        "domain": "reuters.com",
                        "seendate": "20261220T090000Z",
                        "url": "https://example.com/it-warn",
                    },
                ]
            },
        )

    cache = InMemoryTTLCache(max_items=64)
    gdelt = GDELTNewsProvider(
        cache=cache,
        http_client=httpx.Client(transport=httpx.MockTransport(gdelt_handler)),
    )
    news_service = NewsIntelligenceService(
        provider=gdelt,
        summarizer=StructuredNewsSummarizer(),
        cache=cache,
    )
    app = create_app(
        settings=test_settings,
        engine=test_engine,
        cache=cache,
        news_service=news_service,
    )

    with TestClient(app) as client:
        stock_resp = client.get("/api/v1/news/stock/INFY")
        assert stock_resp.status_code == 200
        body = stock_resp.json()
        assert body["query_subject"] == "INFY"
        assert body["article_count"] == 2
        assert body["positive_count"] == 1
        assert body["negative_count"] == 1
        assert "not a guaranteed predictor" in body["disclaimer"].lower()
        assert len(body["summaries"]) == 2
        assert body["summaries"][0]["related_stock"] == "INFY"
        assert body["summaries"][0]["source_reference"].startswith("https://")

        mkt_resp = client.get("/api/v1/news/market")
        assert mkt_resp.status_code == 200
        mkt_body = mkt_resp.json()
        assert mkt_body["summaries"][0]["related_stock"] == "MARKET"
