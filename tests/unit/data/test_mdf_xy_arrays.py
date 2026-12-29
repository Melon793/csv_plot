"""MDFLazyLoader.get_xy_arrays / get_series 的等价性、缓存四态与异常安全测试。

全部夹具来自 tests.fixtures.data_factory.write_mdf_xy_variants（合成名称），
覆盖 MDF4/MDF3、enum raw、float/int/string/bool、带转换通道、虚拟 master 与
invalidation bits。
"""

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
from asammdf import MDF

from src.data.mdf_lazy_loader import MDFLazyLoader
from tests.fixtures.data_factory import ENUM_TEXTS, write_mdf_xy_variants


class _GetProxy:
    """包一层 _mdf.get，记录调用参数或注入失败，其余属性透传。"""

    def __init__(self, target, *, fail=False):
        self._target = target
        self.fail = fail
        self.calls = []

    def __getattr__(self, attr):
        return getattr(self._target, attr)

    def get(self, *args, **kwargs):
        if self.fail:
            raise RuntimeError("synthetic get failure")
        self.calls.append((args, kwargs))
        return self._target.get(*args, **kwargs)


class _LegacySignalResult:
    """模拟旧版/替身在 samples_only=True 下仍返回 Signal 对象的行为。"""

    def __init__(self, samples):
        self.samples = samples


class _LegacySamplesOnlyProxy(_GetProxy):
    def __init__(self, target, *, fail=False, return_signal=True):
        super().__init__(target, fail=fail)
        self.return_signal = return_signal

    def get(self, *args, **kwargs):
        result = super().get(*args, **kwargs)
        if (
            self.return_signal
            and kwargs.get("samples_only")
            and isinstance(result, tuple)
        ):
            return _LegacySignalResult(result[0])
        return result


def _assert_bitwise_equal(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype.str == expected.dtype.str
    assert actual.tobytes() == expected.tobytes()


@pytest.fixture(scope="module")
def xy_paths(tmp_path_factory):
    return {
        version: write_mdf_xy_variants(
            tmp_path_factory.mktemp(f"xy_{version.replace('.', '_')}") / "syn.dat",
            version=version,
            n=8,
        )
        for version in ("4.10", "3.30")
    }


@pytest.fixture(params=("4.10", "3.30"), ids=("mdf4", "mdf3"))
def env(request, xy_paths):
    version = request.param
    path = xy_paths[version]
    loader = MDFLazyLoader(str(path))
    raw = MDF(str(path))
    try:
        yield SimpleNamespace(loader=loader, raw=raw, path=path, version=version)
    finally:
        loader.close()
        raw.close()


def _reference(env, name):
    meta = env.loader.get_metadata(name)
    gi = meta.group_index
    ci = meta.channel_index
    master_ci = env.loader._group_master_ci.get(gi, 0)
    sig = env.raw.get(
        name=None, group=gi, index=ci, raw=meta.is_enum
    )
    old_y = sig.samples
    old_x = sig.timestamps.astype(np.float64)
    return meta, gi, ci, master_ci, old_x, old_y


def _names_in_group(loader, gi):
    return [n for n in loader.var_names if loader.get_metadata(n).group_index == gi]


# ---------------------------------------------------------------------------
# get_series：samples_only=True 等价性
# ---------------------------------------------------------------------------


class TestGetSeriesSamplesOnly:
    def test_samples_only_matches_old_default_bitwise(self, env):
        loader = env.loader
        for name in loader.var_names:
            loader.clear_cache()
            meta, gi, ci, _master_ci, _old_x, old_y = _reference(env, name)
            proxy = _GetProxy(loader._mdf)
            loader._mdf = proxy
            try:
                series = loader.get_series(name)
            finally:
                loader._mdf = proxy._target

            assert len(proxy.calls) == 1
            _args, kwargs = proxy.calls[0]
            assert kwargs.get("samples_only") is True
            assert kwargs["name"] is None
            assert kwargs["group"] == gi
            assert kwargs["index"] == ci
            assert kwargs["raw"] is meta.is_enum
            assert series.name == name
            _assert_bitwise_equal(series.to_numpy(), old_y)

    def test_legacy_signal_return_is_unpacked(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        _meta, _gi, _ci, _master_ci, _old_x, old_y = _reference(env, name)
        proxy = _LegacySamplesOnlyProxy(loader._mdf)
        loader._mdf = proxy
        try:
            series = loader.get_series(name)
        finally:
            loader._mdf = proxy._target
        _assert_bitwise_equal(series.to_numpy(), old_y)
        assert proxy.calls and proxy.calls[0][1].get("samples_only") is True


# ---------------------------------------------------------------------------
# get_xy_arrays / get_value_from_name 等价性
# ---------------------------------------------------------------------------


class TestGetXyArraysEquivalence:
    def test_xy_matches_old_reference_all_variants(self, env):
        loader = env.loader
        for name in loader.var_names:
            loader.clear_cache()
            meta, _gi, _ci, _master_ci, old_x, old_y = _reference(env, name)
            x, y, unit, enum_map = loader.get_xy_arrays(name)
            _assert_bitwise_equal(x, old_x)
            _assert_bitwise_equal(y, old_y)
            assert unit == meta.unit
            expected_enum = (meta.enum_map or {}) if meta.is_enum else {}
            assert enum_map == expected_enum

    def test_get_value_from_name_contract_unchanged(self, env):
        loader = env.loader
        for name in loader.var_names:
            loader.clear_cache()
            meta, _gi, _ci, _master_ci, old_x, old_y = _reference(env, name)
            result = loader.get_value_from_name(name)
            assert len(result) == 4
            x, y, unit, enum_map = result
            _assert_bitwise_equal(x, old_x)
            _assert_bitwise_equal(y, old_y)
            assert unit == meta.unit
            expected_enum = (meta.enum_map or {}) if meta.is_enum else {}
            assert enum_map == expected_enum

    def test_xy_and_value_get_share_cache(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        first = loader.get_value_from_name(name)
        proxy = _GetProxy(loader._mdf)
        loader._mdf = proxy
        try:
            second = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target
        assert proxy.calls == []
        assert second[0] is first[0]
        assert second[1] is first[1]
        assert second[2:] == first[2:]

    def test_enum_cache_scope(self, env):
        loader = env.loader
        loader.clear_cache()
        meta = loader.get_metadata("EnumCh")
        _x, _y, _unit, enum_map = loader.get_xy_arrays("EnumCh")
        expected = (meta.enum_map or {}) if meta.is_enum else {}
        assert enum_map == expected
        if meta.enum_map:
            assert loader._enum_cache["EnumCh"] == meta.enum_map
        else:
            assert "EnumCh" not in loader._enum_cache
        # loader 不维护 UI 侧值缓存/文本表
        assert not hasattr(loader, "_enum_text_maps")
        assert not hasattr(loader, "value_cache")
        # 非枚举变量不写入 _enum_cache
        loader.get_xy_arrays("FloatCh")
        assert "FloatCh" not in loader._enum_cache

    def test_returns_cached_arrays_without_copy(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        meta = loader.get_metadata(name)
        x, y, _u, _e = loader.get_xy_arrays(name)
        assert x is loader._time_cache[meta.group_index]
        assert y is loader._signal_cache[name]
        x2, y2, _u, _e = loader.get_xy_arrays(name)
        assert x2 is x and y2 is y


# ---------------------------------------------------------------------------
# 四态缓存矩阵与 LRU / 字节预算
# ---------------------------------------------------------------------------


class TestCacheStateMatrix:
    def test_both_miss_single_get_params_and_cache_write(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        meta, gi, ci, _master_ci, old_x, old_y = _reference(env, name)
        proxy = _GetProxy(loader._mdf)
        loader._mdf = proxy
        try:
            x, y, _unit, _enum = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target

        assert len(proxy.calls) == 1
        _args, kwargs = proxy.calls[0]
        assert kwargs == {
            "name": None,
            "group": gi,
            "index": ci,
            "raw": meta.is_enum,
        }
        assert "samples_only" not in kwargs
        _assert_bitwise_equal(x, old_x)
        _assert_bitwise_equal(y, old_y)
        assert x is loader._time_cache[gi]
        assert y is loader._signal_cache[name]
        assert loader._time_cache_bytes == x.nbytes
        assert loader._signal_cache_bytes == y.nbytes

    def test_y_miss_x_hit_uses_samples_only(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        meta, gi, ci, _master_ci, old_x, old_y = _reference(env, name)
        cached_x = loader.get_group_time_array(gi)
        assert list(loader._time_cache) == [gi]
        assert not loader._signal_cache

        proxy = _GetProxy(loader._mdf)
        loader._mdf = proxy
        try:
            x, y, _unit, _enum = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target

        assert len(proxy.calls) == 1
        _args, kwargs = proxy.calls[0]
        assert kwargs["samples_only"] is True
        assert kwargs["name"] is None
        assert kwargs["group"] == gi
        assert kwargs["index"] == ci
        assert kwargs["raw"] is meta.is_enum
        assert x is cached_x
        assert x is loader._time_cache[gi]
        _assert_bitwise_equal(x, old_x)
        _assert_bitwise_equal(y, old_y)
        assert y is loader._signal_cache[name]

    def test_y_hit_x_miss_reads_master_like_old(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        _meta, gi, _ci, master_ci, old_x, old_y = _reference(env, name)
        series = loader.get_series(name)
        assert list(loader._signal_cache) == [name]
        assert not loader._time_cache
        cached_y = loader._signal_cache[name]
        _assert_bitwise_equal(series.to_numpy(), old_y)

        proxy = _GetProxy(loader._mdf)
        loader._mdf = proxy
        try:
            x, y, _unit, _enum = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target

        assert len(proxy.calls) == 1
        _args, kwargs = proxy.calls[0]
        assert kwargs == {"name": None, "group": gi, "index": master_ci}
        assert "samples_only" not in kwargs
        _assert_bitwise_equal(x, old_x)
        _assert_bitwise_equal(y, old_y)
        assert y is cached_y
        assert x is loader._time_cache[gi]

    def test_y_hit_x_miss_master_equivalence_all_variants(self, env):
        loader = env.loader
        for name in loader.var_names:
            loader.clear_cache()
            meta, gi, ci, master_ci, old_x, old_y = _reference(env, name)
            series = loader.get_series(name)
            _assert_bitwise_equal(series.to_numpy(), old_y)
            assert not loader._time_cache
            assert not loader._channel_time_cache

            proxy = _GetProxy(loader._mdf)
            loader._mdf = proxy
            try:
                x, y, unit, enum_map = loader.get_xy_arrays(name)
            finally:
                loader._mdf = proxy._target

            assert len(proxy.calls) == 1
            _args, kwargs = proxy.calls[0]
            if env.version.startswith("4") and name == "InvCh":
                assert kwargs == {
                    "name": None,
                    "group": gi,
                    "index": ci,
                    "raw": meta.is_enum,
                }
                assert x is loader._channel_time_cache[name]
                assert gi not in loader._time_cache
            else:
                assert kwargs == {"name": None, "group": gi, "index": master_ci}
                assert x is loader._time_cache[gi]
                assert name not in loader._channel_time_cache
            _assert_bitwise_equal(x, old_x)
            _assert_bitwise_equal(y, old_y)
            assert unit == meta.unit
            expected_enum = (meta.enum_map or {}) if meta.is_enum else {}
            assert enum_map == expected_enum

    def test_y_miss_x_hit_legacy_signal_return(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        _meta, gi, _ci, _master_ci, _old_x, old_y = _reference(env, name)
        loader.get_group_time_array(gi)
        proxy = _LegacySamplesOnlyProxy(loader._mdf)
        loader._mdf = proxy
        try:
            _x, y, _unit, _enum = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target
        _assert_bitwise_equal(y, old_y)
        assert proxy.calls[0][1].get("samples_only") is True

    def test_both_hit_no_get_and_move_to_end(self, env):
        loader = env.loader
        loader.clear_cache()
        main_gi = loader.get_metadata("FloatCh").group_index
        other = "VmValue" if env.version.startswith("4") else "InvCh"
        other_gi = loader.get_metadata(other).group_index
        assert other_gi != main_gi
        names_main = _names_in_group(loader, main_gi)
        var_a, var_b = names_main[0], names_main[1]

        loader.get_xy_arrays(var_a)
        loader.get_xy_arrays(var_b)
        loader.get_xy_arrays(other)
        assert list(loader._signal_cache) == [var_a, var_b, other]
        assert list(loader._time_cache) == [main_gi, other_gi]

        proxy = _GetProxy(loader._mdf)
        loader._mdf = proxy
        try:
            x, y, _unit, _enum = loader.get_xy_arrays(var_a)
        finally:
            loader._mdf = proxy._target

        assert proxy.calls == []
        assert list(loader._signal_cache) == [var_b, other, var_a]
        assert list(loader._time_cache) == [other_gi, main_gi]
        assert x is loader._time_cache[main_gi]
        assert y is loader._signal_cache[var_a]

    def test_cache_size_eviction_through_xy(self, env, monkeypatch):
        loader = env.loader
        loader.clear_cache()
        main_gi = loader.get_metadata("FloatCh").group_index
        other = "VmValue" if env.version.startswith("4") else "InvCh"
        other_gi = loader.get_metadata(other).group_index
        names_main = _names_in_group(loader, main_gi)
        assert len(names_main) >= 3
        monkeypatch.setattr(MDFLazyLoader, "MAX_CACHE_SIZE", 2)
        monkeypatch.setattr(MDFLazyLoader, "MAX_TIME_CACHE_SIZE", 1)

        for name in names_main[:3]:
            loader.get_xy_arrays(name)
        assert list(loader._signal_cache) == names_main[1:3]
        assert loader._signal_cache_bytes == sum(
            a.nbytes for a in loader._signal_cache.values()
        )
        assert list(loader._time_cache) == [main_gi]

        loader.get_xy_arrays(other)
        assert list(loader._time_cache) == [other_gi]
        assert loader._time_cache_bytes == loader._time_cache[other_gi].nbytes
        assert list(loader._signal_cache) == [names_main[2], other]

    def test_byte_budget_eviction_through_xy(self, env, monkeypatch):
        loader = env.loader
        loader.clear_cache()
        main_gi = loader.get_metadata("FloatCh").group_index
        other = "VmValue" if env.version.startswith("4") else "InvCh"
        other_gi = loader.get_metadata(other).group_index
        names_main = _names_in_group(loader, main_gi)
        monkeypatch.setattr(MDFLazyLoader, "MAX_CACHE_BYTES", 1)
        monkeypatch.setattr(MDFLazyLoader, "MAX_TIME_CACHE_BYTES", 1)

        loader.get_xy_arrays(names_main[0])
        loader.get_xy_arrays(names_main[1])
        assert list(loader._signal_cache) == [names_main[1]]
        assert loader._signal_cache_bytes == loader._signal_cache[names_main[1]].nbytes
        assert list(loader._time_cache) == [main_gi]

        loader.get_xy_arrays(other)
        assert list(loader._time_cache) == [other_gi]
        assert loader._time_cache_bytes == loader._time_cache[other_gi].nbytes

    def test_invalidation_bits_keeps_aligned_xy_without_polluting_group_time_cache(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "InvCh"
        _meta, gi, ci, _master_ci, expected_x, expected_y = _reference(env, name)
        proxy = _GetProxy(loader._mdf)
        loader._mdf = proxy
        try:
            x, y, _unit, _enum = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target

        assert len(proxy.calls) == 1
        assert proxy.calls[0][1] == {
            "name": None,
            "group": gi,
            "index": ci,
            "raw": False,
        }
        assert len(x) == len(y)
        _assert_bitwise_equal(x, expected_x)
        _assert_bitwise_equal(y, expected_y)

        if env.version.startswith("4"):
            # invalidation bits 过滤后：5 点配对时间轴只写入通道级缓存，
            # 不得污染组级全长 _time_cache[gi]。
            assert len(x) == len(y) == 5
            assert x is loader._channel_time_cache[name]
            assert gi not in loader._time_cache
        else:
            assert len(x) == len(y) == 8
            assert x is loader._time_cache[gi]
            assert name not in loader._channel_time_cache

        # 第二次双命中：不再调用 asammdf，返回同一缓存对象
        proxy2 = _GetProxy(loader._mdf)
        loader._mdf = proxy2
        try:
            x2, y2, _unit, _enum = loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy2._target
        assert proxy2.calls == []
        assert x2 is x and y2 is y

        if env.version.startswith("4"):
            # 预热组级全长 _time_cache[gi]（8 点）后 x hit / y miss 读 InvCh：
            # 仍返回 5 点配对 x/y，且组级缓存保持 8 点全长不被污染。
            loader.clear_cache()
            group_x = loader.get_group_time_array(gi)
            assert len(group_x) == 8
            x3, y3, _unit, _enum = loader.get_xy_arrays(name)
            assert len(x3) == len(y3) == 5
            _assert_bitwise_equal(x3, expected_x)
            _assert_bitwise_equal(y3, expected_y)
            assert x3 is loader._channel_time_cache[name]
            assert loader._time_cache[gi] is group_x
            assert len(loader._time_cache[gi]) == 8

            loader.clear_cache()
            assert loader._channel_time_cache == OrderedDict()
            assert loader._channel_time_cache_bytes == 0


# ---------------------------------------------------------------------------
# 关闭 / 错误 / 失败不污染缓存
# ---------------------------------------------------------------------------


class TestErrorsAndCacheIsolation:
    def test_unknown_and_closed_raise_keyerror(self, env):
        loader = env.loader
        with pytest.raises(KeyError, match="不存在"):
            loader.get_xy_arrays("NoSuchVar__")
        with pytest.raises(KeyError, match="不存在"):
            loader.get_value_from_name("NoSuchVar__")

        name = "FloatCh"
        loader.close()
        for call in (
            lambda: loader.get_xy_arrays(name),
            lambda: loader.get_value_from_name(name),
            lambda: loader.get_series(name),
        ):
            with pytest.raises(KeyError, match="已关闭"):
                call()

    def test_get_failure_does_not_pollute_caches(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        meta = loader.get_metadata(name)
        gi = meta.group_index
        enum_before = dict(loader._enum_cache)
        proxy = _GetProxy(loader._mdf, fail=True)
        loader._mdf = proxy
        try:
            with pytest.raises(RuntimeError):
                loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target
        assert loader._signal_cache == OrderedDict()
        assert loader._time_cache == OrderedDict()
        assert loader._signal_cache_bytes == 0
        assert loader._time_cache_bytes == 0
        assert loader._enum_cache == enum_before

        # x hit / y miss 失败：不新增 y，不改变字节账
        loader.clear_cache()
        loader.get_group_time_array(gi)
        time_keys = list(loader._time_cache)
        time_bytes = loader._time_cache_bytes
        proxy = _GetProxy(loader._mdf, fail=True)
        loader._mdf = proxy
        try:
            with pytest.raises(RuntimeError):
                loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target
        assert not loader._signal_cache
        assert list(loader._time_cache) == time_keys
        assert loader._time_cache_bytes == time_bytes
        assert loader._signal_cache_bytes == 0

        # y hit / x miss 失败：不新增 x，不改变字节账
        loader.clear_cache()
        loader.get_series(name)
        signal_keys = list(loader._signal_cache)
        signal_bytes = loader._signal_cache_bytes
        proxy = _GetProxy(loader._mdf, fail=True)
        loader._mdf = proxy
        try:
            with pytest.raises(RuntimeError):
                loader.get_xy_arrays(name)
        finally:
            loader._mdf = proxy._target
        assert list(loader._signal_cache) == signal_keys
        assert loader._signal_cache_bytes == signal_bytes
        assert not loader._time_cache
        assert loader._time_cache_bytes == 0

    def test_failed_get_series_does_not_pollute_cache(self, env):
        loader = env.loader
        loader.clear_cache()
        name = "FloatCh"
        proxy = _GetProxy(loader._mdf, fail=True)
        loader._mdf = proxy
        try:
            with pytest.raises(RuntimeError):
                loader.get_series(name)
        finally:
            loader._mdf = proxy._target
        assert loader._signal_cache == OrderedDict()
        assert loader._signal_cache_bytes == 0
