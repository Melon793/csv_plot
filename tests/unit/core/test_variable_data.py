"""src.core.variable_data 无 Qt 单元测试（R-14）。

全部用例不依赖 qapp / PySide6 / pyqtgraph，直接覆盖 prepare_xy_core 与辅助函数的
关键分支：冷/热路径、float32/float64、哨兵替换、长度不匹配、格式转换、回退与异常分类。
"""

from __future__ import annotations

import ast
import pathlib
import types

import numpy as np
import pandas as pd

from src.core.variable_data import (
    PreparedVariableData,
    _format_raw_values_pure,
    prepare_xy_core,
)


class _StubXYLoader:
    LOADER_TYPE = "mdf"

    def __init__(self, x_map, y_map, *, enum_maps=None, units=None, meta=None, closed=False):
        self._x_map = {k: np.asarray(v, dtype=np.float64) for k, v in x_map.items()}
        self._y_map = {k: np.asarray(v) for k, v in y_map.items()}
        self.enum_maps = dict(enum_maps or {})
        self.units = dict(units or {})
        self._meta = dict(meta or {})
        self._closed = closed
        self.xy_calls: list[str] = []
        self.time_calls: list[tuple[str, int | None]] = []

    def get_metadata(self, name):
        return self._meta.get(name)

    def get_xy_arrays(self, name):
        self.xy_calls.append(name)
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        return self._x_map[name], self._y_map[name], self.units.get(name, ""), self.enum_maps.get(name)

    def get_var_time_array(self, name, expected_len=None):
        self.time_calls.append((name, expected_len))
        return self._x_map[name]


class _GroupTimeOnlyLoader:
    LOADER_TYPE = "mdf"

    def __init__(self, x):
        self._x = np.asarray(x, dtype=np.float64)
        self.xy_calls = 0

    def get_xy_arrays(self, name):
        self.xy_calls += 1
        raise AssertionError("warm cached_y 路径不得重读 get_xy_arrays")

    def get_var_group_index(self, name):
        return 0

    def get_group_time_array(self, group_index):
        assert group_index == 0
        return self._x


def test_module_source_has_no_qt_imports():
    path = pathlib.Path(__file__).resolve().parents[3] / "src" / "core" / "variable_data.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("PySide6", "pyqtgraph"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("PySide6", "pyqtgraph"))


def test_cold_xy_numeric_downcast_large_float64_and_draw_mode():
    x = [0.0, 0.1, 0.2]
    loader = _StubXYLoader(
        {"small": x, "large": x, "state": x},
        {
            "small": np.array([1.0, 2.0, 3.0], dtype=np.float64),
            "large": np.array([2.0e8, 2.1e8, 2.2e8], dtype=np.float64),
            "state": np.array([0, 1, 0], dtype=np.int32),
        },
        enum_maps={"state": {0: "OFF", 1: "ON"}},
        units={"small": "V"},
        meta={
            "small": types.SimpleNamespace(is_enum=False, is_time_channel=False, is_date=False, is_time_of_day=False),
            "state": types.SimpleNamespace(is_enum=True, is_time_channel=False, is_date=False, is_time_of_day=False),
        },
    )

    p_small = prepare_xy_core(loader, "small")
    assert isinstance(p_small, PreparedVariableData)
    assert p_small.ok is True
    assert p_small.y_array.dtype == np.float32
    assert p_small.float32_safe is True
    assert p_small.unit == "V"
    assert p_small.draw_mode == "auto"
    assert p_small.cache_write is True
    assert p_small.from_value_cache is False
    assert p_small.n_points == 3
    assert p_small.approx_bytes == p_small.y_array.nbytes + p_small.x_array.nbytes

    p_large = prepare_xy_core(loader, "large")
    assert p_large.ok is True
    assert p_large.y_array.dtype == np.float64

    p_state = prepare_xy_core(loader, "state")
    assert p_state.ok is True
    assert p_state.y_format == "enum"
    assert p_state.text_map == {0: "OFF", 1: "ON"}
    assert p_state.draw_mode == "step-post"


def test_warm_cached_y_reads_time_only_without_xy_read():
    x = [0.0, 0.5, 1.0]
    y_cached = (pd.Series([1.0, 2.0, 3.0], name="sig"), "number")

    loader = _StubXYLoader({"sig": x}, {"sig": [9.0, 9.0, 9.0]})
    prepared = prepare_xy_core(loader, "sig", cached_y=y_cached)
    assert prepared.ok is True
    assert prepared.from_value_cache is True
    assert prepared.cache_write is False
    assert loader.xy_calls == []
    assert loader.time_calls == [("sig", 3)]
    np.testing.assert_array_equal(prepared.x_array, x)

    grp_loader = _GroupTimeOnlyLoader(x)
    prepared_grp = prepare_xy_core(grp_loader, "sig", cached_y=y_cached)
    assert prepared_grp.ok is True
    assert grp_loader.xy_calls == 0
    np.testing.assert_array_equal(prepared_grp.x_array, x)


def test_length_mismatch_rejected():
    loader = _StubXYLoader({"bad": [0.0, 1.0, 2.0, 3.0]}, {"bad": [1.0, 2.0]})
    prepared = prepare_xy_core(loader, "bad")
    assert prepared.ok is False
    assert prepared.error_kind == "invalid"
    assert "不匹配" in prepared.error_msg


def test_sentinel_replaced_and_all_invalid_rejected_preserving_cache_write():
    loader = _StubXYLoader(
        {"sent": [0.0, 1.0, 2.0], "all_sent": [0.0, 1.0], "all_nan": [0.0, 1.0]},
        {
            "sent": np.array([1.0, -1.7e38, 3.0], dtype=np.float64),
            "all_sent": np.array([-1.7e38, -2.0e38], dtype=np.float64),
            "all_nan": np.array([np.nan, np.nan], dtype=np.float64),
        },
    )
    p_sent = prepare_xy_core(loader, "sent")
    assert p_sent.ok is True
    assert np.isnan(p_sent.y_array[1])
    assert p_sent.float32_safe is True

    for name in ("all_sent", "all_nan"):
        p = prepare_xy_core(loader, name)
        assert p.ok is False
        assert p.error_kind == "invalid"
        assert p.cache_write is True


def test_format_raw_values_bool_time_date_numeric_and_non_numeric():
    y_b, fmt_b, wrote_b, _ = _format_raw_values_pure("b", pd.Series([True, False]), None, None)
    assert fmt_b == "number" and wrote_b is True and y_b.dtype == np.int32

    y_e, fmt_e, wrote_e, emap = _format_raw_values_pure(
        "e", pd.Series([0, 1]), {0: "A", 1: "B"}, None
    )
    assert fmt_e == "enum" and wrote_e is True and emap == {0: "A", 1: "B"} and len(y_e) == 2

    y_t, fmt_t, wrote_t, _ = _format_raw_values_pure(
        "t", pd.Series(["12:00:00", "12:00:05"]), None, {"t": "%H:%M:%S"}
    )
    assert fmt_t == "s" and wrote_t is True and np.isclose(y_t.iloc[1] - y_t.iloc[0], 5.0)

    y_d, fmt_d, wrote_d, _ = _format_raw_values_pure(
        "d",
        pd.Series(["2026-01-01 00:00:00", "2026-01-01 00:00:10"]),
        None,
        {"d": "%Y-%m-%d %H:%M:%S"},
    )
    assert fmt_d == "date" and wrote_d is True and np.isclose(y_d.iloc[1] - y_d.iloc[0], 10.0)

    y_n, fmt_n, wrote_n, _ = _format_raw_values_pure("n", pd.Series(["1.5", "2.5"]), None, None)
    assert fmt_n == "number" and wrote_n is True and np.allclose(y_n.to_numpy(), [1.5, 2.5])

    y_bad, fmt_bad, wrote_bad, _ = _format_raw_values_pure("bad", pd.Series(["foo", "bar"]), None, None)
    assert y_bad is None and fmt_bad is None and wrote_bad is False


def test_dataframe_fallback_generates_one_based_index():
    df = pd.DataFrame({"col": [10.0, 20.0, 30.0]})
    prepared = prepare_xy_core(None, "col", data_frame=df)
    assert prepared.ok is True
    np.testing.assert_array_equal(prepared.x_array, np.array([1.0, 2.0, 3.0], dtype=np.float32))
    np.testing.assert_array_equal(prepared.y_array, np.array([10.0, 20.0, 30.0], dtype=np.float32))


def test_exception_and_loader_closed_classification():
    closed_loader = _StubXYLoader({}, {}, closed=True)
    p_closed = prepare_xy_core(closed_loader, "missing")
    assert p_closed.ok is False
    assert p_closed.error_kind == "loader_closed"

    class _ExplodingLoader:
        def get_xy_arrays(self, _name):
            raise RuntimeError("boom")

    p_err = prepare_xy_core(_ExplodingLoader(), "x")
    assert p_err.ok is False
    assert p_err.error_kind == "exception"
    assert "boom" in p_err.error_msg
