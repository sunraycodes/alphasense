"""Modular financial news providers (GDELT & NewsAPI) with caching and rate limiting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from alphasense.configs.logging_config import get_logger
from alphasense.core.cache import CacheBackend, InMemoryTTLCache, TokenBucketRateLimiter

logger = get_logger(__name__)


class RawNewsArticle(BaseModel):
    """Normalized raw news article returned by any upstream news provider."""

    headline: str
    source: str
    published_at_utc: datetime
    url: str
    snippet: str = ""
    provider: str


class NewsProvider(ABC):
    """Abstract contract implemented by all financial news adapters."""

    provider_name: str

    @abstractmethod
    def fetch_news(
        self,
        query: str,
        limit: int = 10,
    ) -> list[RawNewsArticle]:
        """Fetch recent news articles matching `query`."""


def _parse_datetime_utc(raw_value: Any) -> datetime:
    """Parse ISO-8601, GDELT compact (`YYYYMMDDTHHMMSSZ`), or RFC-2822 dates to UTC."""
    if isinstance(raw_value, datetime):
        return (
            raw_value.replace(tzinfo=timezone.utc)
            if raw_value.tzinfo is None
            else raw_value.astimezone(timezone.utc)
        )
    text = str(raw_value or "").strip()
    if not text:
        return datetime.now(timezone.utc)

    # GDELT seendate format: 20261220T093000Z
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        pass

    try:
        dt = parsedate_to_datetime(text)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)


class NewsAPIProvider(NewsProvider):
    """NewsAPI.org adapter requiring `ALPHASENSE_NEWSAPI_KEY`."""

    provider_name = "newsapi"
    _BASE_URL = "https://newsapi.org/v2/everything"

    def __init__(
        self,
        api_key: str,
        cache: Optional[CacheBackend] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        http_client: Optional[httpx.Client] = None,
        ttl_seconds: int = 900,
    ) -> None:
        self._api_key = api_key.strip()
        self._cache = cache or InMemoryTTLCache(max_items=256)
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter(rate_per_second=1.0, capacity=3)
        self._http_client = http_client
        self._ttl = ttl_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    def fetch_news(self, query: str, limit: int = 10) -> list[RawNewsArticle]:
        if not self.is_configured:
            return []
        clean_q = query.strip()
        if not clean_q:
            return []

        cache_key = f"newsapi:{clean_q.lower()}:{limit}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return [RawNewsArticle(**item) for item in cached]

        if not self._rate_limiter.acquire(tokens=1.0, timeout_seconds=3.0):
            logger.warning("NewsAPI rate limit reached for query '%s'", clean_q)
            return []

        params = {
            "q": clean_q,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": min(100, max(1, limit)),
        }
        headers = {"X-Api-Key": self._api_key}

        try:
            if self._http_client is not None:
                resp = self._http_client.get(self._BASE_URL, params=params, headers=headers, timeout=8.0)
            else:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.get(self._BASE_URL, params=params, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("NewsAPI request failed for '%s': %s", clean_q, exc)
            return []

        articles: list[RawNewsArticle] = []
        for item in payload.get("articles", [])[:limit]:
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            if not title or title == "[Removed]" or not url:
                continue
            source_name = str((item.get("source") or {}).get("name") or "NewsAPI").strip()
            snippet = str(item.get("description") or item.get("content") or "").strip()
            articles.append(
                RawNewsArticle(
                    headline=title,
                    source=source_name,
                    published_at_utc=_parse_datetime_utc(item.get("publishedAt")),
                    url=url,
                    snippet=snippet,
                    provider=self.provider_name,
                )
            )

        self._cache.set(
            cache_key,
            [a.model_dump(mode="python") for a in articles],
            ttl_seconds=self._ttl,
        )
        return articles


class GDELTNewsProvider(NewsProvider):
    """GDELT 2.0 Doc API adapter (zero-key public global financial news stream)."""

    provider_name = "gdelt"
    _BASE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

    def __init__(
        self,
        cache: Optional[CacheBackend] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        http_client: Optional[httpx.Client] = None,
        ttl_seconds: int = 900,
    ) -> None:
        self._cache = cache or InMemoryTTLCache(max_items=256)
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter(rate_per_second=1.0, capacity=3)
        self._http_client = http_client
        self._ttl = ttl_seconds

    def fetch_news(self, query: str, limit: int = 10) -> list[RawNewsArticle]:
        clean_q = query.strip()
        if not clean_q:
            return []

        cache_key = f"gdelt:{clean_q.lower()}:{limit}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return [RawNewsArticle(**item) for item in cached]

        if not self._rate_limiter.acquire(tokens=1.0, timeout_seconds=3.0):
            logger.warning("GDELT rate limit reached for query '%s'", clean_q)
            return []

        params = {
            "query": f"{clean_q} sourcelang:english",
            "mode": "ArtList",
            "format": "json",
            "maxrecords": str(min(50, max(1, limit))),
            "sort": "DateDesc",
        }
        try:
            if self._http_client is not None:
                resp = self._http_client.get(self._BASE_URL, params=params, timeout=8.0)
            else:
                with httpx.Client(timeout=8.0) as client:
                    resp = client.get(self._BASE_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("GDELT request failed for '%s': %s", clean_q, exc)
            return []

        articles: list[RawNewsArticle] = []
        for item in payload.get("articles", [])[:limit]:
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            if not title or not url:
                continue
            source_name = str(item.get("domain") or "GDELT").strip()
            articles.append(
                RawNewsArticle(
                    headline=title,
                    source=source_name,
                    published_at_utc=_parse_datetime_utc(item.get("seendate")),
                    url=url,
                    snippet="",
                    provider=self.provider_name,
                )
            )

        self._cache.set(
            cache_key,
            [a.model_dump(mode="python") for a in articles],
            ttl_seconds=self._ttl,
        )
        return articles


class CompositeNewsProvider(NewsProvider):
    """Aggregates multiple NewsProviders with URL/headline deduplication."""

    provider_name = "composite_news"

    def __init__(self, providers: list[NewsProvider]) -> None:
        self._providers = providers

    def fetch_news(self, query: str, limit: int = 10) -> list[RawNewsArticle]:
        merged: list[RawNewsArticle] = []
        seen_keys: set[str] = set()

        for provider in self._providers:
            for art in provider.fetch_news(query=query, limit=limit):
                dedup_key = art.headline.strip().lower()[:80]
                if dedup_key in seen_keys or art.url in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                seen_keys.add(art.url)
                merged.append(art)

        merged.sort(key=lambda a: a.published_at_utc, reverse=True)
        return merged[:limit]
