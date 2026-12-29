"""PlotDataManager 的 xy 接入、回退兼容与首绘安全评估复用测试。

使用 tests/component/conftest.py 的 plot_factory（FakePlotContext / FakeHost）
与 tests/fixtures/data_factory.py 的合成数据；MDF 集成用例使用
write_mdf_xy_variants 生成的合成文件。
"""

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from src.core.config import _evaluate_float32_safety
from src.data.loader import FastDataLoader
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.widgets import plot_data_manager as pdm_module
from tests.fixtures.data_factory import write_csv, write_mdf_xy_variants


class FakeXYLoader:
    """带 get_xy_arrays 的合成 MDF 语义 loader 替身。"""

    LOADER_TYPE = "mdf"

    def __init__(
        self,
        x,
        y_map,
        *,
        enum_maps=None,
        units=None,
        x_by_var=None,
        with_group_api=True,
    ):
        self._x = np.asarray(x, dtype=np.float64)
        self._x_by_var = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (x_by_var or {}).items()
        }
        self._y_map = {k: np.asarray(v) for k, v in y_map.items()}
        self.enum_maps = dict(enum_maps or {})
        self.units = dict(units or {})
        self.datalength = len(self._x)
        self.var_names = list(y_map)
        self.df_validity = {k: 1 for k in y_map}
        self.xy_calls = []
        self.series_calls = []
        self.value_calls = []
        self.group_index_calls = []
        self.group_time_calls = []
        if not with_group_api:
            self.get_var_group_index = None
            self.get_group_time_array = None

    @property
    def global_time_range(self):
        return (float(self._x[0]), float(self._x[-1]))

    def get_var_group_index(self, var_name):
        if var_name not in self._y_map:
            raise KeyError(var_name)
        self.group_index_calls.append(var_name)
        return 0

    def get_group_time_array(self, group_index):
        self.group_time_calls.append(group_index)
        return self._x

    def get_xy_arrays(self, var_name):
        self.xy_calls.append(var_name)
        if var_name not in self._y_map:
            raise KeyError(var_name)
        x = self._x_by_var.get(var_name, self._x)
        return (
            x,
            self._y_map[var_name],
            self.units.get(var_name, ""),
            self.enum_maps.get(var_name, {}),
        )

    def get_series(self, var_name):
        self.series_calls.append(var_name)
        raise AssertionError("带 get_xy_arrays 的路径不应调用 get_series")

    def get_value_from_name(self, var_name):
        self.value_calls.append(var_name)
        raise AssertionError("带 get_xy_arrays 的路径不应调用 get_value_from_name")


class FakeGroupedNoXYLoader:
    """没有 get_xy_arrays 的分组 loader 替身，验证原回退路径不变。"""

    LOADER_TYPE = "mdf"

    def __init__(self, x, y_map, *, enum_maps=None):
        self._x = np.asarray(x, dtype=np.float64)
        self._y_map = {
            k: pd.Series(np.asarray(v), name=k) for k, v in y_map.items()
        }
        self.enum_maps = dict(enum_maps or {})
        self.datalength = len(self._x)
        self.var_names = list(y_map)
        self.df_validity = {k: 1 for k in y_map}
        self.units = {}
        self.series_calls = []
        self.value_calls = []

    @property
    def global_time_range(self):
        return (float(self._x[0]), float(self._x[-1]))

    def get_series(self, var_name):
        self.series_calls.append(var_name)
        return self._y_map[var_name]

    def get_value_from_name(self, var_name):
        self.value_calls.append(var_name)
        if var_name not in self._y_map:
            raise KeyError(var_name)
        return (
            self._x,
            self._y_map[var_name],
            "",
            self.enum_maps.get(var_name, {}),
        )


class _MdfGetProxy:
    def __init__(self, target):
        self._target = target
        self.calls = []

    def __getattr__(self, attr):
        return getattr(self._target, attr)

    def get(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._target.get(*args, **kwargs)


def _assert_bitwise_equal(actual, expected):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert actual.dtype.str == expected.dtype.str
    assert actual.tobytes() == expected.tobytes()


def _make_plot(plot_factory, loader, *, columns=None):
    if columns is None:
        columns = {"sig_a": [1.0, 2.0, 3.0]}
    df = columns if isinstance(columns, pd.DataFrame) else pd.DataFrame(columns)
    pw = plot_factory(df)
    pw.plot_context.loader = loader
    pw.plot_context.value_cache.clear()
    pw.plot_context._enum_text_maps.clear()
    return pw


# ---------------------------------------------------------------------------
# MDF xy 接入与 value_cache / enum 语义
# ---------------------------------------------------------------------------


def test_xy_loader_cold_prepare_single_xy_call_and_cache_raw_series(plot_factory):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    raw_y = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    loader = FakeXYLoader(x, {"sig_a": raw_y})
    pw = _make_plot(plot_factory, loader)

    prepared = pw._plot_data_manager._prepare_plot_data("sig_a")
    assert len(prepared) == 5
    success, error, x_array, y_array, y_format = prepared
    assert success and error == ""
    assert y_format == "number"
    _assert_bitwise_equal(x_array, x)
    np.testing.assert_allclose(y_array, raw_y)
    assert y_array.dtype == np.float32

    assert loader.xy_calls == ["sig_a"]
    assert loader.series_calls == []
    assert loader.value_calls == []
    assert loader.group_index_calls == []
    assert loader.group_time_calls == []

    cached_y, cached_fmt = pw.plot_context.value_cache["sig_a"]
    assert cached_fmt == "number"
    assert isinstance(cached_y, pd.Series)
    assert cached_y.name == "sig_a"
    _assert_bitwise_equal(cached_y.to_numpy(), raw_y)


def test_xy_loader_enum_preserves_text_maps_and_raw_cache(plot_factory):
    x = np.arange(3, dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.uint8)
    enum_map = {0: "off", 1: "on", 2: "err"}
    loader = FakeXYLoader(x, {"state": y}, enum_maps={"state": enum_map})
    pw = _make_plot(plot_factory, loader, columns={"state": y})

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("state")
    )
    assert success and y_format == "enum"
    _assert_bitwise_equal(x_array, x)
    np.testing.assert_allclose(y_array, y)
    assert pw.plot_context._enum_text_maps == {"state": enum_map}
    cached_y, cached_fmt = pw.plot_context.value_cache["state"]
    assert cached_fmt == "enum"
    assert isinstance(cached_y, pd.Series)
    _assert_bitwise_equal(cached_y.to_numpy(), y)
    assert loader.xy_calls == ["state"]
    assert loader.series_calls == []
    assert loader.value_calls == []


def test_value_cache_hit_fetches_x_from_time_cache_not_xy(plot_factory):
    x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    loader = FakeXYLoader(x, {"sig_a": np.array([1.0, 2.0, 3.0])})
    pw = _make_plot(plot_factory, loader)
    raw_cached = pd.Series(np.array([1.0, 2.0, 3.0]), name="sig_a")
    pw.plot_context.value_cache["sig_a"] = (raw_cached, "number")

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("sig_a")
    )
    assert success and y_format == "number"
    _assert_bitwise_equal(x_array, x)
    np.testing.assert_allclose(y_array, [1.0, 2.0, 3.0])
    assert loader.xy_calls == []
    assert loader.series_calls == []
    assert loader.value_calls == []
    assert loader.group_index_calls == ["sig_a"]
    assert loader.group_time_calls == [0]


def test_value_cache_hit_without_group_api_falls_back_to_xy(plot_factory):
    x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    loader = FakeXYLoader(
        x, {"sig_a": np.array([1.0, 2.0, 3.0])}, with_group_api=False
    )
    pw = _make_plot(plot_factory, loader)
    pw.plot_context.value_cache["sig_a"] = (
        pd.Series(np.array([1.0, 2.0, 3.0]), name="sig_a"),
        "number",
    )

    success, _error, x_array, _y, _fmt = (
        pw._plot_data_manager._prepare_plot_data("sig_a")
    )
    assert success
    _assert_bitwise_equal(x_array, x)
    assert loader.xy_calls == ["sig_a"]
    assert loader.series_calls == []
    assert loader.value_calls == []


def test_real_mdf_loader_single_xy_and_warm_cache_no_extra_get(
    plot_factory, tmp_path, monkeypatch
):
    path = write_mdf_xy_variants(tmp_path / "syn_xy.dat", version="4.10", n=8)
    loader = MDFLazyLoader(str(path))
    try:
        pw = _make_plot(plot_factory, loader, columns={"FloatCh": [0.0]})
        meta = loader.get_metadata("FloatCh")
        gi = meta.group_index
        ci = meta.channel_index
        master_ci = loader._group_master_ci.get(gi, 0)
        expected_x = np.arange(8, dtype=np.float64) * 0.1
        expected_y = np.linspace(-2.0, 3.0, 8).astype(np.float32)

        xy_calls = []
        series_calls = []
        value_calls = []
        orig_xy = loader.get_xy_arrays
        orig_series = loader.get_series
        orig_value = loader.get_value_from_name

        def spy_xy(name):
            xy_calls.append(name)
            return orig_xy(name)

        def spy_series(name):
            series_calls.append(name)
            return orig_series(name)

        def spy_value(name):
            value_calls.append(name)
            return orig_value(name)

        monkeypatch.setattr(loader, "get_xy_arrays", spy_xy)
        monkeypatch.setattr(loader, "get_series", spy_series)
        monkeypatch.setattr(loader, "get_value_from_name", spy_value)
        proxy = _MdfGetProxy(loader._mdf)
        loader._mdf = proxy

        success, _error, x_array, y_array, y_format = (
            pw._plot_data_manager._prepare_plot_data("FloatCh")
        )
        assert success and y_format == "number"
        _assert_bitwise_equal(x_array, expected_x)
        _assert_bitwise_equal(y_array, expected_y)
        assert xy_calls == ["FloatCh"]
        assert series_calls == []
        assert value_calls == []
        assert len(proxy.calls) == 1
        assert proxy.calls[0][1] == {
            "name": None,
            "group": gi,
            "index": ci,
            "raw": meta.is_enum,
        }

        # value_cache 命中 + x/y 缓存热：不触发任何 MDF.get，不重复 xy
        proxy.calls = []
        success, _error, x2, y2, _fmt = (
            pw._plot_data_manager._prepare_plot_data("FloatCh")
        )
        assert success
        _assert_bitwise_equal(x2, expected_x)
        _assert_bitwise_equal(y2, expected_y)
        assert proxy.calls == []
        assert xy_calls == ["FloatCh"]
        assert series_calls == []
        assert value_calls == []

        # y 缓存被逐出但 x 缓存仍在：仍需 x，走时间缓存，不得重读 y
        loader._signal_cache.clear()
        loader._signal_cache_bytes = 0
        proxy.calls = []
        success, _error, x3, _y3, _fmt = (
            pw._plot_data_manager._prepare_plot_data("FloatCh")
        )
        assert success
        _assert_bitwise_equal(x3, expected_x)
        assert proxy.calls == []
        assert xy_calls == ["FloatCh"]

        # x 缓存也被逐出：只读一次 master（不读数据通道、不走 xy 重读）
        loader._time_cache.clear()
        loader._time_cache_bytes = 0
        proxy.calls = []
        success, _error, x4, _y4, _fmt = (
            pw._plot_data_manager._prepare_plot_data("FloatCh")
        )
        assert success
        _assert_bitwise_equal(x4, expected_x)
        assert len(proxy.calls) == 1
        assert proxy.calls[0][1] == {
            "name": None,
            "group": gi,
            "index": master_ci,
        }
        assert xy_calls == ["FloatCh"]
        assert series_calls == []
        assert value_calls == []
    finally:
        loader.close()


def test_no_xy_loader_fallback_semantics_unchanged(plot_factory):
    x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    loader = FakeGroupedNoXYLoader(
        x,
        {
            "sig_a": np.array([1.0, 2.0, 3.0], dtype=np.float64),
            "state": np.array([0, 1, 2], dtype=np.uint8),
        },
        enum_maps={"state": {0: "off", 1: "on", 2: "err"}},
    )
    assert not hasattr(loader, "get_xy_arrays")
    pw = _make_plot(plot_factory, loader)

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("sig_a")
    )
    assert success and y_format == "number"
    _assert_bitwise_equal(x_array, x)
    np.testing.assert_allclose(y_array, [1.0, 2.0, 3.0])
    assert loader.series_calls == ["sig_a"]
    # 旧路径：枚举探测一次 + 取 x 一次
    assert loader.value_calls == ["sig_a", "sig_a"]
    cached = pw.plot_context.value_cache["sig_a"]
    assert isinstance(cached[0], pd.Series) and cached[1] == "number"

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("state")
    )
    assert success and y_format == "enum"
    _assert_bitwise_equal(x_array, x)
    np.testing.assert_allclose(y_array, [0, 1, 2])
    assert pw.plot_context._enum_text_maps["state"] == {0: "off", 1: "on", 2: "err"}
    cached_state = pw.plot_context.value_cache["state"]
    assert cached_state[1] == "enum"
    assert isinstance(cached_state[0], pd.Series)
    assert loader.series_calls == ["sig_a", "state"]
    assert loader.value_calls == ["sig_a", "sig_a", "state", "state"]


def test_csv_fallback_prepare_unchanged(plot_factory, tmp_path):
    path = write_csv(
        tmp_path / "syn.csv",
        header=["time", "speed"],
        units=["s", "km/h"],
        rows=[["0.0", "10.0"], ["0.1", "20.0"], ["0.2", "30.0"]],
    )
    loader = FastDataLoader(str(path), has_unit=True, sep=",")
    pw = _make_plot(plot_factory, loader, columns=loader.df)
    pw.data = loader.df
    pw.time_channels_info = {}

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("speed")
    )
    assert success and y_format == "number"
    assert len(x_array) == len(y_array) == 3
    assert x_array.dtype == np.float64
    np.testing.assert_allclose(y_array, [10.0, 20.0, 30.0])
    cached = pw.plot_context.value_cache["speed"]
    assert cached[1] == "number"
    assert isinstance(cached[0], pd.Series)


def test_time_channels_info_formats_preserved(plot_factory):
    df = pd.DataFrame(
        {
            "tod": ["14:59:45.731000", "14:59:45.831000"],
            "day": ["2020-01-02 03:04:05", "2020-01-02 03:04:06"],
            "flag": [True, False],
        }
    )
    pw = plot_factory(df)
    pw.time_channels_info = {
        "tod": "%H:%M:%S.%f",
        "day": "%Y-%m-%d %H:%M:%S",
    }

    manager = pw._plot_data_manager
    y_tod, fmt_tod = manager.get_value_from_name("tod")
    assert fmt_tod == "s"
    assert isinstance(y_tod, pd.Series)
    assert np.isfinite(y_tod.to_numpy(dtype=np.float64)).all()
    y_day, fmt_day = manager.get_value_from_name("day")
    assert fmt_day == "date"
    assert np.isfinite(y_day.to_numpy(dtype=np.float64)).all()
    y_flag, fmt_flag = manager.get_value_from_name("flag")
    assert fmt_flag == "number"
    assert y_flag.dtype == np.int32
    assert pw.plot_context.value_cache["tod"][1] == "s"
    assert pw.plot_context.value_cache["day"][1] == "date"


def test_xy_loader_time_channels_info_format_preserved(plot_factory):
    x = np.array([0.0, 0.1], dtype=np.float64)
    loader = FakeXYLoader(
        x, {"tod": np.array(["14:59:45.731000", "14:59:45.831000"])}
    )
    pw = _make_plot(plot_factory, loader, columns={"tod": ["00:00:00.000000"] * 2})
    pw.time_channels_info = {"tod": "%H:%M:%S.%f"}

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("tod")
    )
    assert success and y_format == "s"
    assert y_array.dtype == np.float64
    assert np.isfinite(y_array).all()
    _assert_bitwise_equal(x_array, x)
    assert loader.xy_calls == ["tod"]
    assert loader.series_calls == []
    assert loader.value_calls == []
    cached_y, cached_fmt = pw.plot_context.value_cache["tod"]
    assert cached_fmt == "s"
    assert isinstance(cached_y, pd.Series)


# ---------------------------------------------------------------------------
# sentinel / 全 NaN / value_cache 口径
# ---------------------------------------------------------------------------


def test_sentinel_filtering_preserves_cache_raw(plot_factory):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    raw_y = np.array([-1.7e38, 1.0, 2.0], dtype=np.float64)
    loader = FakeXYLoader(x, {"sig_a": raw_y})
    pw = _make_plot(plot_factory, loader, columns={"sig_a": raw_y})

    success, _error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("sig_a")
    )
    assert success and y_format == "number"
    _assert_bitwise_equal(x_array, x)
    assert y_array.dtype == np.float64
    assert np.isnan(y_array[0])
    np.testing.assert_allclose(y_array[1:], [1.0, 2.0])

    cached_y, cached_fmt = pw.plot_context.value_cache["sig_a"]
    assert cached_fmt == "number"
    assert isinstance(cached_y, pd.Series)
    # 缓存保存原始 Series，不能存转换/哨兵过滤后的 y_array
    assert cached_y.to_numpy()[0] == -1.7e38
    assert not np.isnan(cached_y.to_numpy()[0])

    # 空图首绘：最终 dtype 仍按清理后数组重新评估为 float32
    assert pw.plot_variable("sig_a") is True
    ci = pw.curves["sig_a"]
    assert ci.y_raw.dtype == np.float32
    assert np.isnan(ci.y_raw[0])
    np.testing.assert_allclose(ci.y_raw[1:], [1.0, 2.0], rtol=1e-6)
    assert len(ci.x_data) == 3


def test_all_nan_returns_invalid_data_error(plot_factory):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    loader = FakeXYLoader(x, {"allnan": np.full(3, np.nan)})
    pw = _make_plot(plot_factory, loader, columns={"allnan": [np.nan] * 3})

    success, error, x_array, y_array, y_format = (
        pw._plot_data_manager._prepare_plot_data("allnan")
    )
    assert not success
    assert "全为无效值" in error
    assert x_array is None and y_array is None and y_format == ""
    assert pw.plot_variable("allnan", quiet=True) is False
    assert not pw.curves


def test_value_cache_is_lru_bounded_to_128(plot_factory):
    x = np.array([0.0, 1.0], dtype=np.float64)
    y_map = {f"v{i}": np.array([float(i), float(i) + 1.0]) for i in range(130)}
    loader = FakeXYLoader(x, y_map)
    pw = _make_plot(plot_factory, loader, columns={"v0": [0.0, 1.0]})

    manager = pw._plot_data_manager
    for name in y_map:
        y_values, y_format = manager.get_value_from_name(name)
        assert y_format == "number"
        assert isinstance(y_values, pd.Series)
    cache = pw.plot_context.value_cache
    assert isinstance(cache, OrderedDict)
    assert len(cache) == 128
    assert "v0" not in cache and "v1" not in cache
    assert list(cache) == [f"v{i}" for i in range(2, 130)]
    assert loader.xy_calls == list(y_map)

    # value_cache 命中会 move_to_end 且不触发 loader 调用
    manager.get_value_from_name("v2")
    assert list(cache)[-1] == "v2"
    assert loader.xy_calls == list(y_map)


# ---------------------------------------------------------------------------
# 空图首绘：_evaluate_float32_safety 只评估一次
# ---------------------------------------------------------------------------


def test_empty_plot_first_draw_evaluates_safety_once(plot_factory, monkeypatch):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    loader = FakeXYLoader(
        x,
        {
            "sig_a": np.array([1.0, 2.0, 3.0], dtype=np.float64),
            "sig_b": np.array([4.0, 5.0, 6.0], dtype=np.float64),
        },
    )
    pw = _make_plot(
        plot_factory,
        loader,
        columns={"sig_a": [1.0, 2.0, 3.0], "sig_b": [4.0, 5.0, 6.0]},
    )
    calls = []

    def counting(values):
        calls.append(values)
        return _evaluate_float32_safety(values)

    monkeypatch.setattr(pdm_module, "_evaluate_float32_safety", counting)

    assert pw.plot_variable("sig_a") is True
    assert len(calls) == 1
    ci = pw.curves["sig_a"]
    assert ci.y_raw.dtype == np.float32
    assert ci.original_index.dtype == np.float64

    # 已有曲线路径同样每次添加仅评估一次
    assert pw.plot_variable("sig_b") is True
    assert len(calls) == 2
    assert pw.curves["sig_b"].y_raw.dtype == np.float32


def test_empty_plot_first_draw_keeps_float64_for_large_values(
    plot_factory, monkeypatch
):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    loader = FakeXYLoader(
        x,
        {"large": np.array([2.0e8, 2.1e8, 2.2e8], dtype=np.float64)},
    )
    pw = _make_plot(plot_factory, loader, columns={"large": [2.0e8, 2.1e8, 2.2e8]})
    calls = []

    def counting(values):
        calls.append(values)
        return _evaluate_float32_safety(values)

    monkeypatch.setattr(pdm_module, "_evaluate_float32_safety", counting)
    assert pw.plot_variable("large") is True
    assert len(calls) == 1
    assert pw.curves["large"].y_raw.dtype == np.float64


def test_fallback_loader_first_draw_evaluates_safety_once(
    plot_factory, monkeypatch
):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    loader = FakeGroupedNoXYLoader(
        x, {"sig_a": np.array([1.0, 2.0, 3.0], dtype=np.float64)}
    )
    pw = _make_plot(
        plot_factory, loader, columns={"sig_a": [1.0, 2.0, 3.0]}
    )
    calls = []

    def counting(values):
        calls.append(values)
        return _evaluate_float32_safety(values)

    monkeypatch.setattr(pdm_module, "_evaluate_float32_safety", counting)
    assert pw.plot_variable("sig_a") is True
    assert len(calls) == 1
    assert pw.curves["sig_a"].y_raw.dtype == np.float32


def test_mdf4_invalidation_bits_aligned_on_cold_and_warm_value_cache(
    plot_factory, tmp_path
):
    """MDF4 invalidation bits 通道在冷读与 value_cache 命中时都保持严格等长配对。"""
    path = write_mdf_xy_variants(tmp_path / "syn_inv.dat", version="4.10", n=8)
    loader = MDFLazyLoader(str(path))
    try:
        pw = _make_plot(plot_factory, loader, columns={"InvCh": [0.0]})
        meta = loader.get_metadata("InvCh")
        gi = meta.group_index
        expected_x = np.array([0.0, 0.4, 0.6, 1.0, 1.2], dtype=np.float64)
        expected_y = np.array([0, 2, 3, 5, 6], dtype=np.float32)

        success, error, x_array, y_array, _fmt = (
            pw._plot_data_manager._prepare_plot_data("InvCh")
        )
        assert success is True, error
        assert len(x_array) == len(y_array) == 5
        np.testing.assert_allclose(x_array, expected_x)
        np.testing.assert_allclose(y_array, expected_y)
        assert gi not in loader._time_cache
        assert "InvCh" in loader._channel_time_cache

        # 模拟通道级时间缓存被逐出、而组级全长 _time_cache[gi]（8 点）已预热：
        # value_cache 命中路径仍须返回 5 点配对时间轴，不得拿 8 点 master 截断错配。
        loader._channel_time_cache.clear()
        loader._channel_time_cache_bytes = 0
        group_x = loader.get_group_time_array(gi)
        assert len(group_x) == 8

        success2, error2, x2, y2, _fmt2 = (
            pw._plot_data_manager._prepare_plot_data("InvCh")
        )
        assert success2 is True, error2
        assert len(x2) == len(y2) == 5
        np.testing.assert_allclose(x2, expected_x)
        np.testing.assert_allclose(y2, expected_y)
        assert loader._time_cache[gi] is group_x
        assert len(loader._time_cache[gi]) == 8
    finally:
        loader.close()


def test_mismatched_xy_length_rejected_instead_of_silent_truncation(plot_factory):
    """loader 返回不等长 x/y 时必须显式失败告警，不得静默头部截断。"""
    x_long = np.arange(8, dtype=np.float64) * 0.1
    y_short = np.arange(5, dtype=np.float64)
    loader = FakeXYLoader(x_long, {"mismatch": y_short})
    pw = _make_plot(plot_factory, loader, columns={"mismatch": [0.0]})

    success, error, x_array, y_array, _fmt = (
        pw._plot_data_manager._prepare_plot_data("mismatch")
    )
    assert success is False
    assert "长度不匹配" in error
    assert x_array is None
    assert y_array is None
