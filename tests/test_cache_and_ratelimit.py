"""Tests for TTL caching and token-bucket rate limiting."""

import time

from alphasense.core.cache import InMemoryTTLCache, TokenBucketRateLimiter


def test_ttl_cache_stores_expires_and_evicts_lru() -> None:
    cache = InMemoryTTLCache(max_items=2)
    cache.set("a", 1, ttl_seconds=60)
    cache.set("b", 2, ttl_seconds=60)
    assert cache.get("a") == 1  # refreshes "a" as most recently used
    cache.set("c", 3, ttl_seconds=60)  # should evict "b"
    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3

    cache.set("ephemeral", "gone-soon", ttl_seconds=0.05)
    time.sleep(0.08)
    assert cache.get("ephemeral") is None
    assert cache.ping() is True


def test_token_bucket_rate_limiter_enforces_burst_and_refills() -> None:
    limiter = TokenBucketRateLimiter(rate_per_second=20.0, capacity=2)
    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is True
    assert limiter.try_acquire() is False
    assert limiter.acquire(timeout_seconds=0.2) is True
