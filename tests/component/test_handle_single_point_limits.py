"""handle_single_point_limits 的正交等价性测试（旧 set 实现 vs C 级 min/max）。

覆盖 0/1/2/N 点、全等/不全等、NaN/Inf/±0、list/pandas Series/ndarray 以及
大数组路径，确保改造不改变返回行为。
"""

import builtins

import numpy as np
import pandas as pd
import pytest


def _old_handle(manager, x_values, y_values):
    """改造前实现的原样参考（set 判定全等）。"""
    if (
        x_values is None
        or len(x_values) == 0
        or y_values is None
        or len(y_values) == 0
    ):
        return None

    if len(x_values) == 1:
        x = x_values[0]
        min_x, max_x = manager._axis_manager._get_safe_x_range(x, x)
        if len(y_values) == 1:
            y = y_values[0]
            min_y = y - 0.5 if y != 0 else -0.5
            max_y = y + 0.5 if y != 0 else 0.5
        else:
            min_y = np.nanmin(y_values)
            max_y = np.nanmax(y_values)
        return min_x, max_x, min_y, max_y

    unique_x = set(x_values)
    if len(unique_x) == 1:
        x = list(unique_x)[0]
        min_x, max_x = manager._axis_manager._get_safe_x_range(x, x)
        min_y = np.nanmin(y_values)
        max_y = np.nanmax(y_values)
        return min_x, max_x, min_y, max_y
    return None


def _same_scalar(a, b):
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        try:
            a_nan = bool(np.isnan(a))
            b_nan = bool(np.isnan(b))
        except TypeError:
            return a == b
        if a_nan or b_nan:
            return a_nan and b_nan
    return bool(a == b)


def _assert_limits_equal(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual is not None
    assert len(actual) == len(expected) == 4
    for a, b in zip(actual, expected):
        assert _same_scalar(a, b), f"{actual!r} != {expected!r}"


CASES = [
    (None, [1.0]),
    ([], []),
    ([1.0], []),
    ([1.0], [2.0]),
    ([1.0], [2.0, 3.0]),
    ([0.0], [0.0]),
    ([1.0, 1.0], [2.0, 3.0]),
    ([1.0, 1.0, 1.0], [2.0, np.nan, 4.0]),
    ([1.0, 2.0], [1.0, 2.0]),
    (np.array([5.0, 5.0, 5.0]), np.array([1.0, 2.0, 3.0])),
    (np.array([np.nan, np.nan]), np.array([1.0, 2.0])),
    (pd.Series([np.nan, np.nan]), pd.Series([1.0, 2.0])),
    ([np.nan, np.nan], [1.0, 2.0]),
    ([float("nan"), float("nan")], [1.0, 2.0]),
    (np.array([np.inf, np.inf]), np.array([1.0, 2.0])),
    (np.array([-np.inf, -np.inf]), np.array([1.0, 2.0])),
    (np.array([np.inf, -np.inf]), np.array([1.0, 2.0])),
    (np.array([-0.0, 0.0]), np.array([1.0, 2.0])),
    (np.array([0.0, -0.0, 0.0]), np.array([1.0, 2.0])),
    (pd.Series([0.0, 0.0]), pd.Series([1.0, 2.0])),
    ([3, 3], [4, 5]),
    (np.array([1.0], dtype=np.float32), np.array([2.0], dtype=np.float32)),
    (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)),
    (np.full(10_000, 2.5), np.arange(10_000, dtype=np.float64)),
    (
        np.arange(10_000, dtype=np.float64),
        np.arange(10_000, dtype=np.float64),
    ),
    ([True, True], [1, 2]),
]


@pytest.mark.parametrize(
    "x_values,y_values",
    CASES,
    ids=[f"case_{i}" for i in range(len(CASES))],
)
def test_handle_single_point_limits_matches_old(
    plot_factory, x_values, y_values
):
    pw = plot_factory()
    pw.factor = 1.0
    manager = pw._plot_data_manager
    expected = _old_handle(manager, x_values, y_values)
    actual = pw.handle_single_point_limits(x_values, y_values)
    _assert_limits_equal(actual, expected)


def test_does_not_materialize_python_set_for_x_array(plot_factory, monkeypatch):
    pw = plot_factory()
    real_set = builtins.set

    def guard(*args, **kwargs):
        if args and isinstance(args[0], np.ndarray):
            raise AssertionError("不应为 x_values 构造 Python set")
        return real_set(*args, **kwargs)

    monkeypatch.setattr(builtins, "set", guard)
    x = np.full(5_000, 7.5, dtype=np.float64)
    y = np.linspace(0.0, 1.0, 5_000)
    result = pw.handle_single_point_limits(x, y)
    assert result is not None
    assert result[0] == pytest.approx(7.0)
    assert result[1] == pytest.approx(8.0)
