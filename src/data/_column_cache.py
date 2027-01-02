"""通用线程安全双预算列级 LRU 缓存（按条数 + 字节预算）。

供惰性 CSV 列缓存等场景复用：缓存值是列数组（``numpy.ndarray`` /
``pandas.Series`` 等），按 ``nbytes`` 记账；单条超过字节预算时直接忽略，
避免一次超大列把整个缓存冲垮。
"""

from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict
from typing import Any

DEFAULT_MAX_ENTRIES = 256
DEFAULT_MAX_BYTES_LOW = 128 * 1024 * 1024
DEFAULT_MAX_BYTES_HIGH = 256 * 1024 * 1024
_HIGH_MEM_THRESHOLD_BYTES = 28 * 1024 * 1024 * 1024


def _total_physical_memory_bytes() -> int:
    """本机物理内存总量（字节）；无法获取时返回 0。"""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", wintypes.DWORD),
                ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return 0
        return int(status.ullTotalPhys)

    page_size = os.sysconf("SC_PAGE_SIZE")
    phys_pages = os.sysconf("SC_PHYS_PAGES")
    if page_size <= 0 or phys_pages <= 0:
        return 0
    return int(page_size) * int(phys_pages)


def default_column_cache_bytes() -> int:
    """按物理内存总量选择列缓存字节预算。

    >= 28 GB 用 256 MB，否则 128 MB；探测异常/不可用时静默回退 128 MB。
    """
    try:
        total = _total_physical_memory_bytes()
        if total >= _HIGH_MEM_THRESHOLD_BYTES:
            return DEFAULT_MAX_BYTES_HIGH
    except Exception:
        pass
    return DEFAULT_MAX_BYTES_LOW


def _nbytes(value: Any) -> int:
    """估算单个缓存值占用的字节数，优先使用 ``nbytes``。"""
    nbytes = getattr(value, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
        return nbytes
    try:
        return int(sys.getsizeof(value))
    except Exception:
        return 0


class ColumnCache:
    """线程安全的列级 LRU 缓存，同时受条数与字节预算约束。"""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int | None = None,
    ) -> None:
        if max_bytes is None:
            max_bytes = default_column_cache_bytes()
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._entries: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._nbytes_total = 0
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    @property
    def nbytes_total(self) -> int:
        with self._lock:
            return self._nbytes_total

    def get(self, key: Any) -> Any:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return None
            value, _ = item
            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def put(self, key: Any, value: Any) -> None:
        size = _nbytes(value)
        with self._lock:
            if size > self._max_bytes:
                return
            old = self._entries.pop(key, None)
            if old is not None:
                self._nbytes_total -= old[1]
            self._entries[key] = (value, size)
            self._nbytes_total += size
            while self._entries and (
                len(self._entries) > self._max_entries
                or self._nbytes_total > self._max_bytes
            ):
                _, (_, evicted_size) = self._entries.popitem(last=False)
                self._nbytes_total -= evicted_size
                self._evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._nbytes_total = 0

    def __contains__(self, key: Any) -> bool:
        with self._lock:
            return key in self._entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
