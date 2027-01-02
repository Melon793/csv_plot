"""列级 LRU 缓存（ColumnCache）单元测试。"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

from src.data import _column_cache as cc
from src.data._column_cache import (
    DEFAULT_MAX_BYTES_HIGH,
    DEFAULT_MAX_BYTES_LOW,
    DEFAULT_MAX_ENTRIES,
    ColumnCache,
    _nbytes,
    default_column_cache_bytes,
)


class _Arr:
    """最小数组替身：只提供 nbytes 账本。"""

    def __init__(self, nbytes: int, tag: object = None) -> None:
        self.nbytes = nbytes
        self.tag = tag


class TestLookupStatsAndLru:
    def test_miss_then_hit_statistics(self):
        cache = ColumnCache(max_entries=4, max_bytes=1000)
        assert cache.get("missing") is None
        assert cache.misses == 1
        assert cache.hits == 0

        val = _Arr(10)
        cache.put("a", val)
        assert cache.get("a") is val
        assert cache.hits == 1
        assert cache.misses == 1
        assert "a" in cache
        assert len(cache) == 1
        assert cache.nbytes_total == 10

    def test_lru_order_moves_hit_to_recent(self):
        cache = ColumnCache(max_entries=3, max_bytes=10000)
        cache.put("a", _Arr(1))
        cache.put("b", _Arr(1))
        cache.put("c", _Arr(1))
        assert cache.get("a") is not None
        cache.put("d", _Arr(1))

        assert "b" not in cache
        assert "a" in cache and "c" in cache and "d" in cache
        assert cache.evictions == 1

    def test_entry_budget_evicts_oldest(self):
        cache = ColumnCache(max_entries=2, max_bytes=10000)
        cache.put("a", _Arr(1))
        cache.put("b", _Arr(1))
        cache.put("c", _Arr(1))
        assert "a" not in cache
        assert "b" in cache and "c" in cache
        assert len(cache) == 2
        assert cache.evictions == 1


class TestByteBudget:
    def test_byte_budget_evicts_oldest_until_fits(self):
        cache = ColumnCache(max_entries=10, max_bytes=100)
        cache.put("a", _Arr(40))
        cache.put("b", _Arr(40))
        cache.put("c", _Arr(40))

        assert "a" not in cache
        assert "b" in cache and "c" in cache
        assert cache.nbytes_total == 80
        assert cache.evictions == 1

    def test_single_entry_over_budget_is_ignored(self):
        cache = ColumnCache(max_entries=10, max_bytes=100)
        cache.put("big", _Arr(101))
        assert len(cache) == 0
        assert cache.nbytes_total == 0
        assert cache.evictions == 0
        assert cache.get("big") is None

    def test_overwrite_same_key_keeps_exact_byte_ledger(self):
        cache = ColumnCache(max_entries=10, max_bytes=1000)
        cache.put("k", _Arr(30))
        assert cache.nbytes_total == 30

        cache.put("k", _Arr(10))
        assert len(cache) == 1
        assert cache.nbytes_total == 10

        cache.put("k", _Arr(70))
        assert len(cache) == 1
        assert cache.nbytes_total == 70
        assert cache.evictions == 0

    def test_clear_resets_entries_and_bytes(self):
        cache = ColumnCache(max_entries=10, max_bytes=1000)
        cache.put("a", _Arr(15))
        cache.put("b", _Arr(25))
        cache.clear()

        assert len(cache) == 0
        assert cache.nbytes_total == 0
        assert "a" not in cache
        assert "b" not in cache
        assert cache.get("a") is None


class TestDefaultsAndMemoryDetection:
    def test_constants(self):
        assert DEFAULT_MAX_ENTRIES == 256
        assert DEFAULT_MAX_BYTES_LOW == 128 * 1024 * 1024
        assert DEFAULT_MAX_BYTES_HIGH == 256 * 1024 * 1024
        assert cc._HIGH_MEM_THRESHOLD_BYTES == 28 * 1024 * 1024 * 1024

    def test_low_memory_returns_low_budget(self, monkeypatch):
        monkeypatch.setattr(
            cc, "_total_physical_memory_bytes", lambda: 8 * 1024**3
        )
        assert default_column_cache_bytes() == DEFAULT_MAX_BYTES_LOW

    def test_high_memory_returns_high_budget(self, monkeypatch):
        monkeypatch.setattr(
            cc, "_total_physical_memory_bytes", lambda: 32 * 1024**3
        )
        assert default_column_cache_bytes() == DEFAULT_MAX_BYTES_HIGH

    def test_threshold_boundary_is_high(self, monkeypatch):
        monkeypatch.setattr(
            cc,
            "_total_physical_memory_bytes",
            lambda: cc._HIGH_MEM_THRESHOLD_BYTES,
        )
        assert default_column_cache_bytes() == DEFAULT_MAX_BYTES_HIGH

    def test_detection_exception_falls_back_to_low(self, monkeypatch):
        def boom():
            raise OSError("no sysconf")

        monkeypatch.setattr(cc, "_total_physical_memory_bytes", boom)
        assert default_column_cache_bytes() == DEFAULT_MAX_BYTES_LOW

    def test_none_max_bytes_uses_default_resolver(self, monkeypatch):
        monkeypatch.setattr(cc, "default_column_cache_bytes", lambda: 4321)
        cache = ColumnCache()
        assert cache.max_bytes == 4321
        assert cache.max_entries == DEFAULT_MAX_ENTRIES


class TestNbytesFallback:
    def test_uses_non_negative_int_nbytes(self):
        assert _nbytes(_Arr(123)) == 123

    def test_falls_back_to_getsizeof(self):
        value = object()
        assert _nbytes(value) == sys.getsizeof(value)

    def test_negative_nbytes_falls_back(self):
        class Bad:
            nbytes = -1

        value = Bad()
        assert _nbytes(value) == sys.getsizeof(value)


class TestThreadSafety:
    def test_concurrent_read_write_consistency(self):
        unit = 16
        cache = ColumnCache(max_entries=32, max_bytes=unit * 16)

        def worker(seed: int) -> None:
            for i in range(200):
                key = f"k{(seed * 7 + i) % 64}"
                cache.put(key, _Arr(unit, tag=(seed, i)))
                value = cache.get(key)
                if value is not None:
                    assert value.nbytes == unit
                cache.get(f"missing-{seed}-{i % 5}")

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, seed) for seed in range(8)]
            for future in futures:
                future.result()

        assert len(cache) <= 32
        assert cache.nbytes_total == len(cache) * unit
        assert cache.hits + cache.misses == 8 * 200 * 2
        assert cache.evictions >= 0
