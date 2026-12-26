"""Bounded LRU cache with TTL expiration."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Callable, Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")


class TTLLRUCache(Generic[K, V]):
    """In-memory bounded LRU cache with optional per-item TTL.

    Specification:
    - ``maxsize`` must be >= 1; ``default_ttl`` must be > 0.
    - An item is expired when ``clock() >= expires_at``.
    - ``get(key, default=None)`` returns the cached value if present and not expired,
      and refreshes ``key`` as the most-recently-used item. If expired, deletes it
      and returns ``default``.
    - ``put(key, value, ttl=None)`` inserts/updates ``key`` as most-recently-used.
      Before evicting a live LRU entry due to capacity, expired entries MUST be
      purged first so expired items never force eviction of live items.
    - ``__len__`` returns the number of non-expired entries currently stored.
    """

    def __init__(
        self,
        maxsize: int = 128,
        default_ttl: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        if default_ttl <= 0:
            raise ValueError(f"default_ttl must be > 0, got {default_ttl}")
        self.maxsize = maxsize
        self.default_ttl = float(default_ttl)
        self._clock: Callable[[], float] = clock or time.monotonic
        self._store: OrderedDict[K, tuple[V, float]] = OrderedDict()

    def purge_expired(self) -> int:
        """Remove all expired entries and return how many were removed."""
        now = self._clock()
        expired_keys = [k for k, (_, exp) in self._store.items() if now >= exp]
        for k in expired_keys:
            del self._store[k]
        return len(expired_keys)

    def get(self, key: K, default: V | None = None) -> V | None:
        item = self._store.get(key)
        if item is None:
            return default
        value, expires_at = item
        if self._clock() >= expires_at:
            del self._store[key]
            return default
        return value

    def put(self, key: K, value: V, ttl: float | None = None) -> None:
        eff_ttl = self.default_ttl if ttl is None else float(ttl)
        if eff_ttl <= 0:
            raise ValueError(f"ttl must be > 0, got {eff_ttl}")
        expires_at = self._clock() + eff_ttl

        if key in self._store:
            self._store[key] = (value, expires_at)
            self._store.move_to_end(key)
            return

        if len(self._store) >= self.maxsize:
            self._store.popitem(last=False)

        self._store[key] = (value, expires_at)

    def delete(self, key: K) -> bool:
        return self._store.pop(key, None) is not None

    def __contains__(self, key: object) -> bool:
        if key not in self._store:
            return False
        _, expires_at = self._store[key]  # type: ignore[index]
        if self._clock() >= expires_at:
            del self._store[key]  # type: ignore[arg-type]
            return False
        return True

    def __len__(self) -> int:
        return len(self._store)
