"""Unit tests for mini_lru.TTLLRUCache."""

import pytest

from mini_lru import TTLLRUCache


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_invalid_init_params() -> None:
    with pytest.raises(ValueError):
        TTLLRUCache(maxsize=0)
    with pytest.raises(ValueError):
        TTLLRUCache(default_ttl=0)


def test_basic_put_get_delete() -> None:
    clock = FakeClock()
    cache: TTLLRUCache[str, int] = TTLLRUCache(maxsize=2, default_ttl=10.0, clock=clock)
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert cache.get("missing", -1) == -1
    assert cache.delete("a") is True
    assert cache.delete("a") is False


def test_expiration_on_get_and_contains() -> None:
    clock = FakeClock()
    cache: TTLLRUCache[str, str] = TTLLRUCache(maxsize=2, default_ttl=5.0, clock=clock)
    cache.put("k", "v")
    clock.advance(5.0)
    assert "k" not in cache
    assert cache.get("k") is None


def test_overwrite_existing_key_refreshes_ttl() -> None:
    clock = FakeClock()
    cache: TTLLRUCache[str, int] = TTLLRUCache(maxsize=2, default_ttl=5.0, clock=clock)
    cache.put("a", 1)
    clock.advance(4.0)
    cache.put("a", 2)
    clock.advance(4.0)
    assert cache.get("a") == 2


def test_get_refreshes_lru_recency() -> None:
    clock = FakeClock()
    cache: TTLLRUCache[str, int] = TTLLRUCache(maxsize=2, default_ttl=50.0, clock=clock)
    cache.put("a", 1)
    cache.put("b", 2)
    # Reading "a" makes "b" the least-recently-used entry
    assert cache.get("a") == 1
    cache.put("c", 3)
    assert cache.get("a") == 1
    assert cache.get("b") is None
    assert cache.get("c") == 3


def test_put_purges_expired_entries_before_evicting_live_entries() -> None:
    clock = FakeClock()
    cache: TTLLRUCache[str, int] = TTLLRUCache(maxsize=2, default_ttl=10.0, clock=clock)
    # "live" inserted first with long TTL; "short" inserted second with short TTL
    cache.put("live", 100, ttl=50.0)
    cache.put("short", 200, ttl=5.0)
    clock.advance(6.0)
    # "short" is expired, "live" is still valid — inserting "new" must NOT evict "live"
    cache.put("new", 300, ttl=50.0)
    assert cache.get("live") == 100
    assert cache.get("new") == 300
    assert cache.get("short") is None


def test_len_excludes_expired_entries() -> None:
    clock = FakeClock()
    cache: TTLLRUCache[str, int] = TTLLRUCache(maxsize=3, default_ttl=5.0, clock=clock)
    cache.put("a", 1, ttl=5.0)
    cache.put("b", 2, ttl=20.0)
    clock.advance(6.0)
    assert len(cache) == 1
