"""Phase 2 2B-1：纯准备核心 / PreparedVariableData / 提交 API 等价性与纯净性测试。

验证：
- 同步 _prepare_plot_data_ex（= 纯核心 prepare_xy_core + 调用线程缓存写入）
  与异步准备路径输出逐位一致（MDF4/MDF3 全变体、枚举、布尔、字符串错误、
  缺失变量、全 NaN、哨兵过滤、时间格式、value_cache 命中只取 x）；
- 缓存副作用（value_cache/_enum_text_maps）与同步顺序一致，包括 all-NaN
  等错误项已写缓存的语义（复审 N4）；
- 提交 helper（plot_variable_prepared / _apply_prepared_first_draw /
  add_variable_to_plot(initial_mode) / _add_prepared_variables）不调用 loader
  读接口、不重跑 _evaluate_float32_safety / decide_initial_draw_mode，
  首绘/追加/占位复活/颜色/信号与同步路径一致。
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.widgets import plot_data_manager as pdm_module
from src.ui.widgets.plot_data_manager import (
    PreparedVariableData,
    prepare_xy_core,
)
from tests.fixtures.data_factory import write_mdf_xy_variants


class _XYFakeLoader:
    LOADER_TYPE = "mdf"

    def __init__(self, x, y_map, *, enum_maps=None, units=None, x_by_var=None, with_group_api=True):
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
        return (
            self._x_by_var.get(var_name, self._x),
            self._y_map[var_name],
            self.units.get(var_name, ""),
            self.enum_maps.get(var_name, {}),
        )

    def get_series(self, var_name):
        raise AssertionError("带 get_xy_arrays 的路径不应调用 get_series")

    def get_value_from_name(self, var_name):
        raise AssertionError("带 get_xy_arrays 的路径不应调用 get_value_from_name")


class _NoCallLoader:
    """提交阶段替身：任何读/元数据方法被调用立刻失败（只保留 LOADER_TYPE）。"""

    LOADER_TYPE = "mdf"

    def __getattr__(self, name):
        def _boom(*_a, **_k):
            raise AssertionError(f"提交阶段不得调用 loader.{name}")

        return _boom


def _assert_arr_equal(actual, expected, label: str = ""):
    if actual is None or expected is None:
        assert actual is expected, f"{label}: {actual!r} != {expected!r}"
        return
    a = np.asarray(actual)
    b = np.asarray(expected)
    assert a.shape == b.shape, f"{label} shape {a.shape} != {b.shape}"
    assert a.dtype.str == b.dtype.str, f"{label} dtype {a.dtype} != {b.dtype}"
    if a.dtype.kind == "f":
        assert np.array_equal(np.isnan(a), np.isnan(b)), f"{label} NaN 模式不同"
        keep = ~np.isnan(a)
        assert a[keep].tobytes() == b[keep].tobytes(), f"{label} 数值位不同"
    else:
        assert a.tobytes() == b.tobytes(), f"{label} 内容不同"


def _cache_snapshot(pw):
    value_cache = pw.plot_context.value_cache
    return {
        "keys": list(value_cache),
        "items": {
            k: (v[0], v[1]) for k, v in value_cache.items()
        },
        "enum": dict(pw.plot_context._enum_text_maps),
    }


def _assert_cache_equal(a, b):
    assert a["keys"] == b["keys"], f"value_cache 键顺序不同: {a['keys']} vs {b['keys']}"
    assert set(a["enum"]) == set(b["enum"])
    for k, v in a["enum"].items():
        assert dict(v) == dict(b["enum"][k])
    for k in a["keys"]:
        series_a, fmt_a = a["items"][k]
        series_b, fmt_b = b["items"][k]
        assert fmt_a == fmt_b
        if isinstance(series_a, np.ndarray) or isinstance(series_b, np.ndarray):
            _assert_arr_equal(series_a, series_b, f"cache[{k}]")
        else:
            assert type(series_a) is type(series_b)
            if hasattr(series_a, "to_numpy"):
                _assert_arr_equal(series_a.to_numpy(), series_b.to_numpy(), f"cache[{k}]")
            else:
                assert series_a == series_b


@pytest.fixture(params=["4.10", "3.30"])
def mdf_env(request, tmp_path):
    path = write_mdf_xy_variants(
        tmp_path / f"syn_{request.param}.dat", version=request.param, n=8
    )
    loader = MDFLazyLoader(str(path))
    yield loader, request.param
    loader.close()


def test_prepare_core_equivalence_with_sync_all_variants(mdf_env, plot_factory):
    loader, _ver = mdf_env
    names = list(loader.var_names)
    assert any(n == "FloatCh" for n in names)
    assert any(n == "EnumCh" for n in names)
    for name in names:
        loader.clear_cache()
        pw_sync = plot_factory(pd.DataFrame({"x": [0.0]}))
        pw_sync.plot_context.loader = loader
        pw_sync.plot_context.value_cache.clear()
        pw_sync.plot_context._enum_text_maps.clear()
        manager_sync = pw_sync._plot_data_manager
        sync_tuple = manager_sync._prepare_plot_data_ex(name)
        sync_cache = _cache_snapshot(pw_sync)

        loader.clear_cache()
        pw_async = plot_factory(pd.DataFrame({"x": [0.0]}))
        pw_async.plot_context.loader = loader
        pw_async.plot_context.value_cache.clear()
        pw_async.plot_context._enum_text_maps.clear()
        manager_async = pw_async._plot_data_manager
        prepared = prepare_xy_core(
            loader,
            name,
            time_channels_info=pw_async.time_channels_info,
            data_frame=pw_async.data,
        )
        # 纯核心本身不得触碰 UI 缓存（缓存由 UI 线程提交时写入）
        assert pw_async.plot_context.value_cache == OrderedDict(), name
        assert pw_async.plot_context._enum_text_maps == {}, name
        manager_async._commit_formatted_cache(pw_async, prepared)
        async_cache = _cache_snapshot(pw_async)

        ok, err, x_arr, y_arr, y_fmt, safe, abs_max = sync_tuple
        assert prepared.ok == ok, f"{name} ok {prepared.ok} != {ok} ({prepared.error_msg} / {err})"
        assert prepared.error_msg == err, f"{name} 错误文案不同"
        assert prepared.y_format == y_fmt
        _assert_arr_equal(prepared.x_array, x_arr, f"{name}.x")
        _assert_arr_equal(prepared.y_array, y_arr, f"{name}.y")
        assert prepared.float32_safe == safe
        if abs_max is None:
            assert prepared.abs_max is None
        else:
            assert prepared.abs_max == pytest.approx(abs_max)
        _assert_cache_equal(async_cache, sync_cache)


def test_prepare_core_error_and_cache_side_effects(plot_factory):
    """N4：缺失变量/全 NaN/空数据/字符串与同步错误文案、缓存键逐项一致。"""
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    loader = _XYFakeLoader(
        x,
        {
            "allnan": np.full(3, np.nan),
            "empty": np.array([], dtype=np.float64),
            "text": np.array(["aa", "bb", "cc"]),
            "good": np.array([1.0, 2.0, 3.0]),
        },
        enum_maps={"allnan": {}},  # 空 enum_map 不触发 text_map 分支
    )
    # 空数组：get_xy_arrays 返回空 raw_y；格式化（在 _format_raw_values 中）仍写缓存，
    # 随后 len==0 判定失败（同步缓存副作用必须一致）。
    loader._y_map["empty"] = np.array([], dtype=np.float64)
    for name in ("allnan", "empty", "text", "missing", "good"):
        loader.clear = None
        pw_sync = plot_factory(pd.DataFrame({"x": [0.0]}))
        pw_sync.plot_context.loader = loader
        pw_sync.plot_context.value_cache.clear()
        pw_sync.plot_context._enum_text_maps.clear()
        pw_sync.plot_context.value_cache.clear()
        loader.xy_calls.clear()
        try:
            sync_tuple = pw_sync._plot_data_manager._prepare_plot_data_ex(name)
            sync_error = None
        except Exception as exc:  # pragma: no cover
            sync_tuple = None
            sync_error = exc
        sync_cache = _cache_snapshot(pw_sync)

        pw_async = plot_factory(pd.DataFrame({"x": [0.0]}))
        pw_async.plot_context.loader = loader
        pw_async.plot_context.value_cache.clear()
        pw_async.plot_context._enum_text_maps.clear()
        prepared = prepare_xy_core(
            loader, name, time_channels_info={}, data_frame=pw_async.data
        )
        pw_async._plot_data_manager._commit_formatted_cache(pw_async, prepared)
        async_cache = _cache_snapshot(pw_async)

        assert sync_error is None
        ok, err, x_arr, y_arr, y_fmt, safe, abs_max = sync_tuple
        assert prepared.ok == ok, f"{name}: {prepared.error_msg} != {err}"
        assert prepared.error_msg == err
        _assert_arr_equal(prepared.x_array, x_arr, f"{name}.x")
        _assert_arr_equal(prepared.y_array, y_arr, f"{name}.y")
        _assert_cache_equal(async_cache, sync_cache)
    # 全 NaN 错误项在同步/异步两侧均应已写 value_cache（N4）
    # （上面循环已逐项比较；这里额外断言确实发生过写入，避免空过）
    pw_check = plot_factory(pd.DataFrame({"x": [0.0]}))
    pw_check.plot_context.loader = loader
    pw_check.plot_context.value_cache.clear()
    pw_check.plot_context._enum_text_maps.clear()
    prepared = prepare_xy_core(loader, "allnan", time_channels_info={}, data_frame=None)
    assert prepared.ok is False and "全为无效值" in prepared.error_msg
    assert prepared.cache_write is True
    pw_check._plot_data_manager._commit_formatted_cache(pw_check, prepared)
    assert "allnan" in pw_check.plot_context.value_cache


def test_value_cache_hit_fetches_x_only_and_cache_order_aligned(plot_factory):
    x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    loader = _XYFakeLoader(x, {"sig_a": np.array([1.0, 2.0, 3.0])})
    raw_cached = pd.Series(np.array([1.0, 2.0, 3.0]), name="sig_a")

    pw_sync = plot_factory(pd.DataFrame({"x": [0.0]}))
    pw_sync.plot_context.loader = loader
    pw_sync.plot_context.value_cache.clear()
    pw_sync.plot_context.value_cache["sig_a"] = (raw_cached, "number")
    pw_sync.plot_context.value_cache["other"] = (raw_cached, "number")
    sync_prepared = pw_sync._plot_data_manager._prepare_plot_data_for_commit("sig_a")
    assert loader.xy_calls == [], "value_cache 命中不得调用 get_xy_arrays"
    assert loader.group_index_calls == ["sig_a"]
    assert loader.group_time_calls == [0]
    assert sync_prepared.from_value_cache is True
    assert list(pw_sync.plot_context.value_cache)[-1] == "sig_a"

    pw_async = plot_factory(pd.DataFrame({"x": [0.0]}))
    pw_async.plot_context.loader = loader
    pw_async.plot_context.value_cache.clear()
    pw_async.plot_context.value_cache["sig_a"] = (raw_cached, "number")
    pw_async.plot_context.value_cache["other"] = (raw_cached, "number")
    loader.xy_calls.clear()
    loader.group_index_calls.clear()
    loader.group_time_calls.clear()
    prepared = prepare_xy_core(
        loader,
        "sig_a",
        time_channels_info={},
        cached_y=pw_async.plot_context.value_cache["sig_a"],
        data_frame=None,
    )
    prepared.from_value_cache = True
    pw_async._plot_data_manager._commit_formatted_cache(pw_async, prepared)
    assert loader.xy_calls == []
    assert loader.group_index_calls == ["sig_a"]
    assert loader.group_time_calls == [0]
    assert list(pw_async.plot_context.value_cache)[-1] == "sig_a"
    assert sync_prepared.x_array is not None and prepared.x_array is not None
    _assert_arr_equal(prepared.x_array, sync_prepared.x_array)
    _assert_arr_equal(prepared.y_array, sync_prepared.y_array)
    assert prepared.from_value_cache is True


def test_time_channels_info_formats_and_sentinel_core(plot_factory):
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
    for name in ("tod", "day", "flag"):
        prepared = prepare_xy_core(
            None, name, time_channels_info=pw.time_channels_info, data_frame=df
        )
        assert prepared.ok is True
        ok, err, x, y, fmt, safe, abs_max = pw._plot_data_manager._prepare_plot_data_ex(name)
        assert ok and fmt == prepared.y_format
        _assert_arr_equal(prepared.y_array, y)
        _assert_arr_equal(prepared.x_array, x)

    # 哨兵值：-1.7e38 替换 NaN，最终重新评估 float32（等长 x/y）
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    raw_y = np.array([-1.7e38, 1.0, 2.0], dtype=np.float64)
    loader = _XYFakeLoader(x, {"sig": raw_y})
    pw1 = plot_factory(pd.DataFrame({"sig": raw_y}))
    pw1.plot_context.loader = loader
    sync_tuple = pw1._plot_data_manager._prepare_plot_data_ex("sig")
    prepared = prepare_xy_core(loader, "sig", time_channels_info={}, data_frame=None)
    assert prepared.ok and prepared.y_array.dtype == np.float64
    assert np.isnan(prepared.y_array[0])
    _assert_arr_equal(prepared.x_array, sync_tuple[2])
    _assert_arr_equal(prepared.y_array, sync_tuple[3])
    assert prepared.float32_safe == sync_tuple[5]
    assert prepared.n_points == 3

    # 不等长 x/y：同步与异步等价拒绝，不再静默截断（B-4）
    x_long = np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    mismatch_loader = _XYFakeLoader(x_long, {"sig": raw_y})
    pw2 = plot_factory(pd.DataFrame({"sig": raw_y}))
    pw2.plot_context.loader = mismatch_loader
    sync_mm = pw2._plot_data_manager._prepare_plot_data_ex("sig")
    prep_mm = prepare_xy_core(mismatch_loader, "sig", time_channels_info={}, data_frame=None)
    assert sync_mm[0] is False and prep_mm.ok is False
    assert "长度不匹配" in prep_mm.error_msg
    assert sync_mm[1] == prep_mm.error_msg


def test_commit_paths_do_not_touch_loader_or_reevaluate(plot_factory, monkeypatch):
    """提交 helper 不得调用 loader 读接口、decide_initial_draw_mode、_evaluate_float32_safety。"""
    x = np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64)
    y = np.array([1.5, 2.5, 3.5, 3.0], dtype=np.float64)
    loader = _XYFakeLoader(x, {"sig": y})
    prepared = prepare_xy_core(loader, "sig", time_channels_info={}, data_frame=None)
    assert prepared.ok and prepared.draw_mode in ("auto", "step-post")

    pw = plot_factory(pd.DataFrame({"sig": y}))
    pw.plot_context.loader = _NoCallLoader()

    def _forbidden(*_a, **_k):
        raise AssertionError("提交阶段不得重跑安全评估/绘制方式判定")

    monkeypatch.setattr(pdm_module, "_evaluate_float32_safety", _forbidden)
    monkeypatch.setattr(
        pw._plot_data_manager, "decide_initial_draw_mode", _forbidden
    )
    monkeypatch.setattr(
        pw._plot_data_manager, "_prepare_plot_data_ex", _forbidden
    )

    assert pw.plot_variable_prepared(prepared) is True
    assert pw.curves["sig"].draw_mode == prepared.draw_mode
    assert len(pw.curves["sig"].x_data) == 4

    # 已有曲线追加：initial_mode 传入后同样不重跑 decide_initial_draw_mode
    second = prepare_xy_core(loader, "sig", time_channels_info={}, data_frame=None)
    pw.curves.clear()
    assert pw.add_variable_to_plot(
        "sig",
        x_values=x,
        y_values=y,
        y_format=second.y_format,
        initial_mode=second.draw_mode,
        original_index=second.x_array,
    ) is True
    assert pw.curves["sig"].original_index is not None
    _assert_arr_equal(pw.curves["sig"].original_index, x)


def test_prepared_first_draw_matches_sync_and_revives_placeholder(plot_factory):
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([2.0, 4.0, 6.0], dtype=np.float64)
    loader = _XYFakeLoader(x, {"sig": y})
    df = pd.DataFrame({"sig": y})

    # 占位复活：颜色/可见性/换算/显示名/样式策略
    for prepared_mode in (False, True):
        pw_sync = plot_factory(df)
        pw_sync.plot_context.loader = loader
        pw_sync.demote_to_invalid(
            "sig", "#123456", False, display_name="Demo", factor=2.0, offset=1.0
        )
        pw_async = plot_factory(df)
        pw_async.plot_context.loader = loader
        pw_async.demote_to_invalid(
            "sig", "#123456", False, display_name="Demo", factor=2.0, offset=1.0
        )
        if not prepared_mode:
            assert pw_sync.plot_variable("sig") is True
            pw_async.plot_context.loader = loader
            prepared = prepare_xy_core(loader, "sig", time_channels_info={}, data_frame=df)
            pw_async._plot_data_manager._commit_formatted_cache(pw_async, prepared)
            assert pw_async.plot_variable_prepared(prepared) is True
        else:
            assert pw_sync.plot_variable("sig") is True
            prepared = pw_sync._plot_data_manager._prepare_plot_data_for_commit("sig")
            pw_async.plot_context.loader = loader
            pw_async._plot_data_manager._commit_formatted_cache(pw_async, prepared)
            assert pw_async._plot_data_manager.plot_prepared_variable(prepared) is True
        ci_s = pw_sync.curves["sig"]
        ci_a = pw_async.curves["sig"]
        assert pw_sync.invalid_curves == {}
        assert pw_async.invalid_curves == {}
        assert ci_s.color == ci_a.color == "#123456"
        assert ci_s.visible == ci_a.visible is False
        assert ci_s.display_name == ci_a.display_name == "Demo"
        assert ci_s.factor == ci_a.factor == 2.0
        assert ci_s.offset == ci_a.offset == 1.0
        assert ci_s.draw_mode == ci_a.draw_mode
        _assert_arr_equal(ci_s.x_data, ci_a.x_data)
        _assert_arr_equal(ci_s.y_data, ci_a.y_data)
        _assert_arr_equal(ci_s.y_raw, ci_a.y_raw)
        _assert_arr_equal(ci_s.original_index, ci_a.original_index)


def test_prepared_append_matches_sync_and_emits_once(plot_factory):
    x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    loader = _XYFakeLoader(
        x,
        {
            "base": np.array([1.0, 2.0, 3.0]),
            "sig": np.array([4.0, 5.0, 6.0]),
        },
    )
    df = pd.DataFrame({"base": [1.0], "sig": [1.0]})

    pw_sync = plot_factory(df)
    pw_sync.plot_context.loader = loader
    assert pw_sync.plot_variable("base") is True
    sync_emit = []
    pw_sync.curves_changed.connect(lambda: sync_emit.append(1))
    assert pw_sync.plot_variable("sig") is True

    pw_async = plot_factory(df)
    pw_async.plot_context.loader = loader
    assert pw_async.plot_variable("base") is True
    async_emit = []
    pw_async.curves_changed.connect(lambda: async_emit.append(1))
    prepared = prepare_xy_core(loader, "sig", time_channels_info={}, data_frame=df)
    pw_async._plot_data_manager._commit_formatted_cache(pw_async, prepared)
    assert pw_async.plot_variable_prepared(prepared) is True

    assert sync_emit == [1] and async_emit == [1]
    assert list(pw_sync.curves) == list(pw_async.curves) == ["base", "sig"]
    for key in pw_sync.curves:
        a = pw_sync.curves[key]
        b = pw_async.curves[key]
        assert a.color == b.color
        assert a.draw_mode == b.draw_mode
        _assert_arr_equal(a.x_data, b.x_data, key)
        _assert_arr_equal(a.y_data, b.y_data, key)
        _assert_arr_equal(a.original_index, b.original_index, key)


def test_batch_add_prepared_items_matches_legacy_tuples_without_reeval(
    plot_factory, monkeypatch
):
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    loader = _XYFakeLoader(
        x,
        {
            "a": np.array([1.0, 2.0, 3.0]),
            "b": np.array([4.0, 5.0, 6.0]),
        },
    )
    df = pd.DataFrame({"a": [1.0], "b": [1.0]})
    prepared_a = prepare_xy_core(loader, "a", time_channels_info={}, data_frame=df)
    prepared_b = prepare_xy_core(loader, "b", time_channels_info={}, data_frame=df)

    pw_legacy = plot_factory(df)
    pw_legacy.plot_context.loader = loader
    pw_legacy._multi_curve_manager._add_prepared_variables(
        [("a", x, np.array([1.0, 2.0, 3.0]), "number")],
        [],
        [],
        defer_feedback=True,
    )

    pw_prepared = plot_factory(df)
    pw_prepared.plot_context.loader = loader
    monkeypatch.setattr(
        pw_prepared._plot_data_manager,
        "decide_initial_draw_mode",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("不得调用")),
    )
    success = pw_prepared._multi_curve_manager._add_prepared_variables(
        [prepared_a, prepared_b], [], [], defer_feedback=True
    )
    assert success == ["a", "b"]
    assert pw_prepared._batch_adding is False
    assert list(pw_prepared.curves) == ["a", "b"]
    assert pw_legacy.curves["a"].color == pw_prepared.curves["a"].color
    _assert_arr_equal(
        pw_prepared.curves["a"].y_data, np.array([1.0, 2.0, 3.0], dtype=np.float32)
    )
    # 批量分块接口：defer_feedback 不弹框；_finish_prepared_batch 收尾一次
    assert pw_prepared._batch_adding is False


def test_prepared_commit_preserves_original_index_with_nonidentity_factor_offset(
    plot_factory,
):
    """提交路径直接复用 prepared.x_array，不得在非 1/0 factor/offset 下反算。"""
    x = np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    y_map = {
        "base": np.array([5.0, 6.0, 7.0, 8.0, 9.0]),
        "sig": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
    }
    loader = _XYFakeLoader(x, y_map)
    prepared = prepare_xy_core(loader, "sig", time_channels_info={}, data_frame=None)
    assert prepared.ok
    factor, offset = 3.7, 1.0e9
    # 大 offset 下反算会丢精度（非恒等因子/偏移场景的可观测差异）
    projected = offset + factor * prepared.x_array
    inverse = (projected - offset) / factor
    assert inverse.tobytes() != prepared.x_array.tobytes(), "前提：反算与 x_array 逐位不同"

    # 1) 空图首绘
    pw = plot_factory(pd.DataFrame({"sig": [1.0]}))
    pw.plot_context.loader = loader
    pw.plot_context.value_cache.clear()
    pw.plot_context._enum_text_maps.clear()
    pw.factor, pw.offset = factor, offset
    pw._plot_data_manager._commit_formatted_cache(pw, prepared)
    assert pw.plot_variable_prepared(prepared) is True
    ci = pw.curves["sig"]
    assert ci.original_index is prepared.x_array, "空图首绘应直接复用 prepared.x_array"
    _assert_arr_equal(ci.original_index, prepared.x_array, "first.original_index")
    _assert_arr_equal(ci.x_data, projected, "first.x_data")

    # 2) 已有曲线追加（plot_prepared_variable 已有曲线分支）
    pw2 = plot_factory(pd.DataFrame({"base": [1.0], "sig": [1.0]}))
    pw2.plot_context.loader = loader
    pw2.plot_context.value_cache.clear()
    pw2.plot_context._enum_text_maps.clear()
    pw2.factor, pw2.offset = factor, offset
    assert pw2.add_variable_to_plot(
        "base",
        x_values=projected,
        y_values=np.asarray(y_map["base"], dtype=np.float64),
        y_format="number",
        initial_mode="auto",
        original_index=x,
    ) is True
    pw2._plot_data_manager._commit_formatted_cache(pw2, prepared)
    assert pw2.plot_variable_prepared(prepared) is True
    ci2 = pw2.curves["sig"]
    assert ci2.original_index is prepared.x_array, "追加分支应复用 prepared.x_array"
    _assert_arr_equal(ci2.original_index, prepared.x_array, "append.original_index")
    _assert_arr_equal(ci2.x_data, projected, "append.x_data")

    # 3) 编辑器搜索提交：add_variable_to_plot(original_index=prepared.x_array)
    pw3 = plot_factory(pd.DataFrame({"sig": [1.0]}))
    pw3.plot_context.loader = loader
    pw3.plot_context.value_cache.clear()
    pw3.plot_context._enum_text_maps.clear()
    pw3.factor, pw3.offset = factor, offset
    assert pw3.add_variable_to_plot(
        "sig",
        x_values=projected,
        y_values=prepared.y_array,
        y_format=prepared.y_format,
        show_duplicate_warning=False,
        initial_mode=prepared.draw_mode,
        original_index=prepared.x_array,
    ) is True
    ci3 = pw3.curves["sig"]
    assert ci3.original_index is prepared.x_array
    _assert_arr_equal(ci3.original_index, prepared.x_array, "editor.original_index")
    _assert_arr_equal(ci3.x_data, projected, "editor.x_data")


def test_prepare_core_cached_y_sets_from_value_cache_and_commit_move_or_backfill(
    plot_factory,
):
    """cached_y 命中：from_value_cache=True；提交时 move_to_end，缺失时回填。"""
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    loader = _XYFakeLoader(x, {"sig": np.array([1.0, 2.0, 3.0])})
    cached_series = pd.Series(np.array([10.0, 20.0, 30.0]), name="sig")
    loader.group_time_calls.clear()
    loader.group_index_calls.clear()
    prepared = prepare_xy_core(
        loader,
        "sig",
        time_channels_info={},
        cached_y=(cached_series, "number"),
        data_frame=None,
    )
    assert prepared.ok is True
    assert prepared.from_value_cache is True
    assert prepared.cache_write is False
    assert prepared.y_values is cached_series
    assert prepared.y_format == "number"
    assert loader.xy_calls == []
    assert loader.group_index_calls == ["sig"]
    assert loader.group_time_calls == [0]

    # 提交时 key 已被逐出 → 用原 (y_values, y_format) 回填
    pw = plot_factory(pd.DataFrame({"sig": [0.0]}))
    pw.plot_context.loader = loader
    pw.plot_context.value_cache.clear()
    pw.plot_context._enum_text_maps.clear()
    pw._plot_data_manager._commit_formatted_cache(pw, prepared)
    entry = pw.plot_context.value_cache.get("sig")
    assert isinstance(entry, tuple) and len(entry) == 2
    assert entry[0] is cached_series and entry[1] == "number"
    assert pw.plot_context._enum_text_maps == {}

    # 提交时 key 仍在且非末尾 → move_to_end，不重写对象
    other_series = pd.Series([1.0], name="other")
    pw.plot_context.value_cache.clear()
    pw.plot_context.value_cache["sig"] = (cached_series, "number")
    pw.plot_context.value_cache["other"] = (other_series, "number")
    pw._plot_data_manager._commit_formatted_cache(pw, prepared)
    assert list(pw.plot_context.value_cache) == ["other", "sig"]
    assert pw.plot_context.value_cache["sig"][0] is cached_series

    # 失败 item（cached_y 为全 NaN）：from_value_cache 与 y_format 保留，回填语义一致
    nan_series = pd.Series(np.array([np.nan, np.nan]), name="sig")
    prepared_bad = prepare_xy_core(
        loader,
        "sig",
        time_channels_info={},
        cached_y=(nan_series, "number"),
        data_frame=None,
    )
    assert prepared_bad.ok is False
    assert "全为无效值" in prepared_bad.error_msg
    assert prepared_bad.from_value_cache is True
    assert prepared_bad.y_format == "number"
    pw_bad = plot_factory(pd.DataFrame({"sig": [0.0]}))
    pw_bad.plot_context.loader = loader
    pw_bad.plot_context.value_cache.clear()
    pw_bad._plot_data_manager._commit_formatted_cache(pw_bad, prepared_bad)
    bad_entry = pw_bad.plot_context.value_cache.get("sig")
    assert isinstance(bad_entry, tuple) and bad_entry[1] == "number"
    assert bad_entry[0] is nan_series
