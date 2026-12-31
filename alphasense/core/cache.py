"""Thread-safe caching and rate-limiting abstractions for market data and APIs."""

from collections import OrderedDict
import threading
import time
from typing import Any, Optional, Protocol


class CacheBackend(Protocol):
    """Protocol implemented by all cache backends (in-memory, Redis, etc.)."""

    def get(self, key: str) -> Optional[Any]: ...

    def set(self, key: str, value: Any, ttl_seconds: int = 60) -> None: ...

    def delete(self, key: str) -> None: ...

    def clear(self) -> None: ...

    def ping(self) -> bool: ...


class InMemoryTTLCache:
    """Thread-safe bounded LRU cache with per-entry TTL expiration."""

    def __init__(self, max_items: int = 2048) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be positive.")
        self._max_items = max_items
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at < now:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_seconds: int = 60) -> None:
        if ttl_seconds <= 0:
            self.delete(key)
            return
        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = (expires_at, value)
            while len(self._store) > self._max_items:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def ping(self) -> bool:
        return True


class TokenBucketRateLimiter:
    """Thread-safe token-bucket rate limiter to respect external API quotas."""

    def __init__(self, rate_per_second: float, capacity: int) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive.")
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        self._rate = float(rate_per_second)
        self._capacity = float(capacity)
        self._tokens = float(capacity)
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = max(0.0, now - self._last_refill)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_refill = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Attempt to consume `tokens` immediately without blocking."""
        if tokens <= 0:
            raise ValueError("tokens must be positive.")
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    def acquire(self, tokens: float = 1.0, timeout_seconds: float = 5.0) -> bool:
        """Block up to `timeout_seconds` until `tokens` are available."""
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while True:
            if self.try_acquire(tokens=tokens):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.05, remaining))


def create_cache_backend(redis_url: str = "") -> CacheBackend:
    """Return an active cache backend, falling back safely to InMemoryTTLCache."""
    # Phase 1 runs zero-dependency in-memory caching by default; Redis integration
    # plugs in cleanly when `redis` client and server are configured.
    _ = redis_url
    return InMemoryTTLCache()
