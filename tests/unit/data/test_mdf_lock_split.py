"""MDFLazyLoader 锁拆分（Phase 2 2A-1）并发/关闭/快路径测试。

目标（对应计划 §4.1 与复审 N1）：
- 慢 MDF.get 持有 _io_lock 期间，元数据接口与时间缓存命中只取
  _meta_lock/_state_lock，耗时保持微秒~毫秒级（不等待在途读盘）；
- 缓存未命中/时间缓存未命中仍需等待 _io_lock（预期语义）；
- close() 先置位 _closed（新调用立刻 KeyError），再等 _io_lock 让在途
  get 返回，不丢句柄、不二次关闭、支持幂等与早期构造失败兜底；
- 并发缓存 miss 只读一次（double-check），并发 clear/release 不破坏字节账；
- close 与元数据读并发不出现 AttributeError（容器以替换方式清理）。
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from src.data.mdf_lazy_loader import MDFLazyLoader
from tests.fixtures.data_factory import write_mdf_xy_variants


class _ProxyMDF:
    """包装 asammdf MDF 句柄：get/close 可注入事件门，其余属性透传。"""

    def __init__(self, target, *, hold_get: threading.Event | None = None):
        self._target = target
        self._hold_get = hold_get
        self.get_calls: list[tuple] = []
        self.get_started = threading.Event()
        self.close_called = False
        self.close_started = threading.Event()

    def __getattr__(self, name):
        return getattr(self._target, name)

    def get(self, *args, **kwargs):
        self.get_calls.append((args, kwargs))
        self.get_started.set()
        if self._hold_get is not None:
            self._hold_get.wait(10.0)
        return self._target.get(*args, **kwargs)

    def close(self):
        self.close_called = True
        self.close_started.set()
        return self._target.close()


@pytest.fixture()
def loader(tmp_path):
    path = write_mdf_xy_variants(tmp_path / "syn_lock.dat", version="4.10", n=16)
    ldr = MDFLazyLoader(str(path))
    yield ldr
    ldr.close()


def _assert_fast(elapsed: float, label: str, limit: float = 0.05):
    assert elapsed < limit, f"{label} 在慢 get 期间耗时 {elapsed * 1000:.1f} ms（应 <{limit * 1000:.0f} ms）"


def test_metadata_and_cache_hits_fast_during_slow_get(loader):
    """慢 get 持 _io_lock 期间：元数据与时间缓存命中均不等待 io 锁。"""
    # 预热第 0 组时间缓存，供缓存命中路径验证
    gi = loader.get_var_group_index("FloatCh")
    loader.get_group_time_array(gi)

    hold = threading.Event()
    proxy = _ProxyMDF(loader._mdf, hold_get=hold)
    loader._mdf = proxy
    try:
        result = {}

        def worker():
            try:
                result["value"] = loader.get_xy_arrays("IntCh")
            except Exception as exc:  # pragma: no cover - 失败时由断言暴露
                result["error"] = exc

        t = threading.Thread(target=worker)
        t.start()
        assert proxy.get_started.wait(2.0), "后台 get 未开始"

        calls = [
            ("get_metadata", lambda: loader.get_metadata("FloatCh")),
            ("get_var_group_index", lambda: loader.get_var_group_index("FloatCh")),
            ("get_group_label", lambda: loader.get_group_label(gi)),
            ("get_channel_info", lambda: loader.get_channel_info("FloatCh")),
            ("get_source_index", lambda: loader.get_source_index()),
            ("get_original_name_index", lambda: loader.get_original_name_index()),
            ("get_group_fingerprint", lambda: loader.get_group_fingerprint(gi)),
            ("get_header_info", lambda: loader.get_header_info()),
            ("get_group_variables", lambda: loader.get_group_variables(gi)),
            ("search_variables", lambda: loader.search_variables("Ch")),
            ("get_group_time_array_hit", lambda: loader.get_group_time_array(gi)),
        ]
        for label, fn in calls:
            t0 = time.perf_counter()
            value = fn()
            dt = time.perf_counter() - t0
            assert value is not None, label
            _assert_fast(dt, label)

        # 二次调用同样走短锁/快照，保持快路径
        for label, fn in calls:
            t0 = time.perf_counter()
            fn()
            _assert_fast(time.perf_counter() - t0, label + " (cached)")

        # 时间缓存未命中的另一组仍需等待 io 锁（预期语义）
        other_gi = loader.get_var_group_index("VmValue")
        miss_done = threading.Event()
        miss_elapsed = {}

        def miss_worker():
            t0 = time.perf_counter()
            try:
                loader.get_group_time_array(other_gi)
            except Exception as exc:  # pragma: no cover
                miss_elapsed["error"] = exc
            miss_elapsed["t"] = time.perf_counter() - t0
            miss_done.set()

        mt = threading.Thread(target=miss_worker)
        mt.start()
        assert not miss_done.wait(0.15), "io 未释放时时间缓存 miss 应等待 _io_lock"

        hold.set()
        assert miss_done.wait(3.0), "释放 io 后时间缓存 miss 应完成"
        assert "error" not in miss_elapsed
        assert miss_elapsed["t"] >= 0.15
        t.join(3.0)
        assert not t.is_alive()
        assert "error" not in result
    finally:
        hold.set()
        loader._mdf = proxy._target


def test_close_sets_closed_first_waits_inflight_get_and_is_idempotent(loader):
    """close 先置位 _closed，等待在途 get 返回后才关句柄；期间元数据快速 KeyError。"""
    hold = threading.Event()
    proxy = _ProxyMDF(loader._mdf, hold_get=hold)
    loader._mdf = proxy

    result = {}

    def read_worker():
        try:
            result["value"] = loader.get_xy_arrays("FloatCh")
        except Exception as exc:  # pragma: no cover
            result["error"] = exc

    reader = threading.Thread(target=read_worker)
    reader.start()
    assert proxy.get_started.wait(2.0)

    close_done = threading.Event()
    close_err = {}

    def close_worker():
        try:
            loader.close()
        except Exception as exc:  # pragma: no cover
            close_err["error"] = exc
        close_done.set()

    closer = threading.Thread(target=close_worker)
    closer.start()

    # close 已先置位 _closed，但阻塞在 _io_lock 等读盘返回
    deadline = time.monotonic() + 2.0
    while not loader._closed and time.monotonic() < deadline:
        time.sleep(0.001)
    assert loader._closed is True, "close 应先置 _closed 再等在途 get"
    assert not close_done.wait(0.1), "在途 get 未返回前 close 不应完成"
    assert proxy.close_called is False

    # 关闭等待窗口内元数据接口立即 KeyError，不等待 io，也不会 AttributeError
    for _ in range(20):
        for fn in (
            lambda: loader.get_metadata("FloatCh"),
            lambda: loader.get_channel_info("FloatCh"),
            lambda: loader.get_var_group_index("FloatCh"),
            lambda: loader.get_group_label(0),
            lambda: loader.get_group_fingerprint(0),
            lambda: loader.get_source_index(),
            lambda: loader.get_original_name_index(),
            lambda: loader.get_header_info(),
            lambda: loader.get_group_variables(0),
            lambda: loader.get_xy_arrays("FloatCh"),
            lambda: loader.get_group_time_array(0),
        ):
            t0 = time.perf_counter()
            with pytest.raises(KeyError):
                fn()
            _assert_fast(time.perf_counter() - t0, "close-window metadata")

    hold.set()
    assert close_done.wait(3.0), "在途 get 返回后 close 应完成"
    assert "error" not in close_err
    reader.join(3.0)
    assert not reader.is_alive()
    assert "error" not in result, "已进入读盘的在途 get 应正常完成并返回"

    assert proxy.close_called is True
    assert loader._mdf is None
    assert loader._closed is True

    # 幂等 + 关闭后统一 KeyError
    loader.close()
    loader.close()
    assert loader._mdf is None
    with pytest.raises(KeyError):
        loader.get_metadata("FloatCh")
    with pytest.raises(KeyError):
        loader.get_xy_arrays("FloatCh")


@pytest.mark.parametrize(
    "method",
    [
        "get_metadata",
        "get_channel_info",
        "get_var_group_index",
        "get_group_label",
        "get_group_fingerprint",
        "get_header_info",
        "get_original_name_index",
        "get_source_index",
        "get_group_variables",
        "search_variables",
        "get_xy_arrays",
        "get_series",
        "get_value_from_name",
        "get_group_time_array",
        "get_samples_chunked",
    ],
)
def test_post_close_methods_raise_keyerror(loader, method):
    name = loader.var_names[0]
    loader.close()
    with pytest.raises(KeyError):
        if method == "get_group_label" or method == "get_group_fingerprint":
            getattr(loader, method)(0)
        elif method == "get_group_variables":
            loader.get_group_variables(0)
        elif method == "get_group_time_array":
            loader.get_group_time_array(0)
        elif method == "search_variables":
            loader.search_variables("a")
        elif method == "get_samples_chunked":
            loader.get_samples_chunked(name, 0, 4)
        elif method == "get_header_info" or method == "get_original_name_index" or method == "get_source_index":
            getattr(loader, method)()
        else:
            getattr(loader, method)(name)


def test_concurrent_cache_miss_reads_once_and_shares_arrays(loader):
    """两线程同时冷读同一变量：double-check 保证只调一次 MDF.get、返回同一缓存对象。"""
    hold = threading.Event()
    proxy = _ProxyMDF(loader._mdf, hold_get=hold)
    loader._mdf = proxy
    loader.clear_cache()
    results = []
    errors = []

    def worker():
        try:
            results.append(loader.get_xy_arrays("FloatCh"))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    assert proxy.get_started.wait(2.0)
    # 让两线程都在等/覆盖不同阶段后再放行
    time.sleep(0.05)
    hold.set()
    for t in threads:
        t.join(3.0)
        assert not t.is_alive()

    assert errors == []
    assert len(results) == 2
    assert len(proxy.get_calls) == 1, "double-check 应使并发 miss 只读一次"
    x1, y1, unit1, enum1 = results[0]
    x2, y2, unit2, enum2 = results[1]
    assert x1 is x2 and y1 is y2, "两线程应拿到同一份缓存数组"
    assert unit1 == unit2 == "bar"
    assert enum1 == enum2

    loader._mdf = proxy._target
    assert loader._signal_cache_bytes == sum(
        a.nbytes for a in loader._signal_cache.values()
    )
    assert loader._time_cache_bytes == sum(
        a.nbytes for a in loader._time_cache.values()
    )


def test_concurrent_reads_and_cache_resets_keep_ledger_consistent(loader):
    """并发读 + clear_cache/release_memory：不抛异常，最终字节账与内容一致。"""
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader():
        names = ["FloatCh", "IntCh", "EnumCh", "BoolCh"]
        try:
            for i in range(60):
                loader.get_xy_arrays(names[i % len(names)])
                loader.get_value_from_name(names[(i + 1) % len(names)])
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def resetter():
        try:
            for i in range(60):
                if i % 2:
                    loader.clear_cache()
                else:
                    loader.release_memory()
                time.sleep(0.001)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
        finally:
            stop.set()

    threads = [threading.Thread(target=reader) for _ in range(3)]
    threads.append(threading.Thread(target=resetter))
    for t in threads:
        t.start()
    for t in threads:
        t.join(5.0)
        assert not t.is_alive()

    assert errors == []
    assert loader._signal_cache_bytes == sum(
        a.nbytes for a in loader._signal_cache.values()
    )
    assert loader._time_cache_bytes == sum(
        a.nbytes for a in loader._time_cache.values()
    )


def test_close_concurrent_with_metadata_reads(loader):
    """N1：元数据读与 close 并发只可能得到值或 KeyError，不出现 AttributeError/挂起。"""
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader():
        names = [loader.var_names[0], "EnumCh"]
        i = 0
        while not stop.is_set():
            name = names[i % 2]
            for fn in (
                lambda: loader.get_metadata(name),
                lambda: loader.get_channel_info(name),
                lambda: loader.get_group_label(0),
                lambda: loader.get_group_fingerprint(0),
                lambda: loader.get_source_index(),
                lambda: loader.get_header_info(),
                lambda: loader.get_original_name_index(),
                lambda: loader.get_var_group_index(name),
            ):
                try:
                    fn()
                except KeyError:
                    pass
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)
                    return
            i += 1

    t = threading.Thread(target=reader)
    t.start()
    time.sleep(0.05)
    loader.close()
    time.sleep(0.02)
    stop.set()
    t.join(5.0)
    assert not t.is_alive()
    assert errors == []
