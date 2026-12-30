"""core.config 单元测试：float32 安全检测、全局 X limits、安全回调。"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core import config as config_mod
from src.core import copy_text as copy_text_mod
from src.core import numeric as numeric_mod
from src.core import qt_safety as qt_safety_mod
from src.core import ui_metrics as ui_metrics_mod
from src.core.config import (
    DEFAULT_PADDING_VAL_X,
    FLOAT32_REPRESENTABLE_MAX,
    _evaluate_float32_safety,
    compute_global_x_limits,
    safe_callback,
    safe_qt_op,
)


class TestEvaluateFloat32Safety:
    def test_none_is_unsafe(self):
        assert _evaluate_float32_safety(None) == (False, None)

    def test_empty_is_safe(self):
        assert _evaluate_float32_safety([]) == (True, 0.0)

    def test_normal_values_safe(self):
        is_safe, abs_max = _evaluate_float32_safety([1.0, -5.0, 3.0])
        assert is_safe is True
        assert abs_max == pytest.approx(5.0)

    def test_huge_values_unsafe(self):
        values = [1.0, FLOAT32_REPRESENTABLE_MAX * 10]
        is_safe, abs_max = _evaluate_float32_safety(values)
        assert is_safe is False
        assert abs_max == pytest.approx(FLOAT32_REPRESENTABLE_MAX * 10)

    def test_all_nan_unsafe(self):
        is_safe, abs_max = _evaluate_float32_safety([np.nan, np.nan])
        assert is_safe is False
        assert abs_max is None

    def test_pandas_series_input(self):
        is_safe, abs_max = _evaluate_float32_safety(pd.Series([2.0, -8.0]))
        assert is_safe is True
        assert abs_max == pytest.approx(8.0)

    def test_inf_ignored_in_abs_max(self):
        is_safe, abs_max = _evaluate_float32_safety([np.inf, 3.0])
        assert is_safe is True
        assert abs_max == pytest.approx(3.0)


class _CsvLoaderStub:
    LOADER_TYPE = "csv"

    def __init__(self, datalength: int):
        self.datalength = datalength


class _MdfLoaderStub:
    LOADER_TYPE = "mdf"

    def __init__(self, time_range: tuple[float, float]):
        self.global_time_range = time_range


class TestComputeGlobalXLimits:
    def test_none_loader_returns_none(self):
        assert compute_global_x_limits(None) is None

    def test_csv_loader_range(self):
        result = compute_global_x_limits(_CsvLoaderStub(100))
        min_x, max_x, lim_min, lim_max = result
        assert min_x == pytest.approx(1.0)
        assert max_x == pytest.approx(100.0)
        span = max_x - min_x
        assert lim_min == pytest.approx(min_x - DEFAULT_PADDING_VAL_X * span)
        assert lim_max == pytest.approx(max_x + DEFAULT_PADDING_VAL_X * span)

    def test_factor_and_offset_applied(self):
        min_x, max_x, _, _ = compute_global_x_limits(
            _CsvLoaderStub(10), factor=2.0, offset=5.0
        )
        assert min_x == pytest.approx(5.0 + 2.0 * 1.0)
        assert max_x == pytest.approx(5.0 + 2.0 * 10.0)

    def test_single_row_expands_range(self):
        """min == max 时自动扩展，避免零宽范围"""
        min_x, max_x, _, _ = compute_global_x_limits(_CsvLoaderStub(1))
        assert min_x < max_x

    def test_mdf_loader_uses_global_time_range(self):
        min_x, max_x, _, _ = compute_global_x_limits(_MdfLoaderStub((0.0, 60.0)))
        assert min_x == pytest.approx(0.0)
        assert max_x == pytest.approx(60.0)

    def test_empty_loader_returns_none(self):
        assert compute_global_x_limits(_CsvLoaderStub(0)) is None


class TestSafeQtOp:
    def test_normal_return_value(self):
        assert safe_qt_op(lambda: 42) == 42

    def test_deleted_cpp_object_swallowed(self):
        def raise_deleted():
            raise RuntimeError("Internal C++ object already deleted")

        assert safe_qt_op(raise_deleted) is None

    def test_other_runtime_error_propagates(self):
        def raise_other():
            raise RuntimeError("some other error")

        with pytest.raises(RuntimeError):
            safe_qt_op(raise_other)

    def test_attribute_error_swallowed(self):
        def raise_attr():
            raise AttributeError("no such attr")

        assert safe_qt_op(raise_attr) is None


class TestSafeCallback:
    def test_normal_return_value(self):
        @safe_callback
        def fn(x):
            return x + 1

        assert fn(1) == 2

    def test_deleted_cpp_object_returns_none(self):
        @safe_callback
        def fn():
            raise RuntimeError("wrapped C/C++ object has been deleted")

        assert fn() is None

    def test_generic_exception_suppressed(self):
        @safe_callback
        def fn():
            raise ValueError("boom")

        assert fn() is None


class TestFloat32PrecisionGuard:
    """下转换的**精度**判据（全仓审查 P1-8）。

    旧实现只问「float32 装不装得下」（max_abs <= 3.4e38），于是量级大而分辨率细的
    列一路通过：epoch 秒 ~1.7e9 处 float32 的间距约 128 s，毫秒时间戳下转换后被
    整体抹平成同一秒 —— 不溢出、不报错，但读数已经错了，而且用户看不出来。
    """

    # epoch 秒（2026-01-01 前后）带毫秒：abs_max ~1.7e9，min_gap 0.001
    EPOCH_MS = [1_767_225_600.000 + i * 0.001 for i in range(200)]

    def test_epoch_milliseconds_are_refused(self):
        is_safe, abs_max = _evaluate_float32_safety(self.EPOCH_MS)
        assert is_safe is False, "间距 128s 会把毫秒抹平，必须拒绝下转换"
        assert abs_max == pytest.approx(1_767_225_600.199, abs=1e-3)

    def test_epoch_integer_seconds_are_refused_too(self):
        """整数取值也一样：超过 float32 连续整数上限（2^24）就未必精确。"""
        values = [1_767_225_600 + i for i in range(200)]
        is_safe, _ = _evaluate_float32_safety(np.asarray(values, dtype=np.float64))
        assert is_safe is False

    def test_sparse_large_integer_requires_exact_representation(self):
        values = np.asarray([1.0] * 200 + [16777217.0], dtype=np.float64)
        assert _evaluate_float32_safety(values)[0] is False

    def test_unsampled_close_values_are_refused(self):
        values = np.arange(5000, dtype=np.float64) * 400.0
        values[1] = 1_000_000_000.0
        values[3] = 1_000_000_000.125
        assert _evaluate_float32_safety(values)[0] is False

    def test_small_magnitude_decimal_data_still_downcasts(self):
        """常见工程量（0.1 网格、量级几百）必须照旧允许，别把内存收益一并砍掉。"""
        values = [10.0 + i * 0.1 for i in range(1200)]
        is_safe, _ = _evaluate_float32_safety(values)
        assert is_safe is True

    def test_integers_within_exact_range_are_allowed(self):
        values = [float(i) for i in range(1000)]  # max 999 << 2^24，gap 1
        is_safe, _ = _evaluate_float32_safety(values)
        assert is_safe is True

    def test_constant_column_requires_exact_representation(self):
        # 2^29 + 2^28 = 805306368 在 float32 里只有 24 位尾数 → 不精确
        inexact = [805_306_369.0] * 10
        assert _evaluate_float32_safety(inexact)[0] is False
        exact = [805_306_368.0] * 10  # = 0x30000000，可精确表示
        assert _evaluate_float32_safety(exact)[0] is True

    def test_round_trip_actually_changes_the_epoch_values(self):
        """判据本身之外，再钉住「确实会错」这个事实，防止判据被改松。"""
        arr = np.asarray(self.EPOCH_MS, dtype=np.float64)
        collapsed = np.unique(arr.astype(np.float32).astype(np.float64))
        assert collapsed.size < arr.size, "float32 下这些毫秒值会互相吞掉"

    def test_float32_input_is_accepted_directly(self):
        """已经是 float32 的数组不存在进一步损失，快速路径保持原样。"""
        arr = np.asarray([1_767_225_600.123], dtype=np.float32)
        assert _evaluate_float32_safety(arr)[0] is True

    @pytest.mark.parametrize(
        "values",
        [
            np.asarray([2**62, 2**62 + 1], dtype=np.int64),
            pd.Series([2**62, 2**62 + 1], dtype=np.int64),
            [2**62, 2**62 + 1],
        ],
    )
    def test_integers_beyond_float64_exact_range_are_refused(self, values):
        is_safe, _ = _evaluate_float32_safety(values)
        assert is_safe is False

    @pytest.mark.parametrize(
        "values",
        [
            pd.Series([2**53 + 1, pd.NA], dtype="Int64"),
            pd.Series([2**53 + 1, pd.NA], dtype="UInt64"),
            pd.Series([2**53 + 1, None], dtype=object),
            np.asarray([2**53 + 1, None], dtype=object),
            [2**53 + 1, None],
            [2**53 + 1, 1.5],
            (value for value in [2**53 + 1, None]),
        ],
    )
    def test_nullable_object_integers_beyond_float64_range_are_refused(self, values):
        is_safe, _ = _evaluate_float32_safety(values)
        assert is_safe is False

    @pytest.mark.parametrize(
        "values",
        [
            pd.Series([1, pd.NA], dtype="Int64"),
            pd.Series([1, None], dtype=object),
            [1, None],
        ],
    )
    def test_small_nullable_object_integers_remain_safe(self, values):
        is_safe, abs_max = _evaluate_float32_safety(values)
        assert is_safe is True
        assert abs_max == pytest.approx(1.0)

    @pytest.mark.parametrize("large_integer", [16_777_217.0, float(2**53 - 1)])
    def test_sparse_large_integer_mixed_with_float_requires_exact_representation(
        self, large_integer
    ):
        for values in ([large_integer, 1.5], pd.Series([large_integer, 1.5])):
            assert _evaluate_float32_safety(values)[0] is False

    @pytest.mark.parametrize("large_integer", [16_777_216.0, float(2**53)])
    def test_exact_sparse_large_integer_mixed_with_float_remains_safe(
        self, large_integer
    ):
        for values in ([large_integer, 1.5], pd.Series([large_integer, 1.5])):
            assert _evaluate_float32_safety(values)[0] is True


# ---------------------------------------------------------------------------
# R-15 拆分护栏：config 兼容层完整性 + 子模块零重依赖 / 零循环导入
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

#: copy_text 里只为生成 BLF_TEXT_TRUNCATED* 服务的内部格式化函数，不对外重导出。
_COPY_TEXT_INTERNAL = {"format_blf_truncated_text", "format_blf_truncated_payload_text"}

#: 各子模块「自己定义」的顶层符号数（防漂移：新增符号必须同步进 config 兼容层）。
_EXPECTED_OWN_COUNTS = {
    "qt_safety": 3,
    "numeric": 7,
    "ui_metrics": 64,
    "copy_text": 43,
}


def _own_definitions(module) -> set[str]:
    """模块自己定义的顶层符号（不含 import 进来的名字）。"""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.FunctionDef):
            names.add(node.name)
    names.discard("logger")
    return names - _COPY_TEXT_INTERNAL


@pytest.mark.parametrize(
    "module",
    [qt_safety_mod, numeric_mod, ui_metrics_mod, copy_text_mod],
    ids=lambda m: m.__name__,
)
def test_config_reexports_every_submodule_symbol(module):
    """子模块的每个自有符号都必须能在 config 上取到，且是同一个对象。"""
    names = _own_definitions(module)
    short = module.__name__.rsplit(".", 1)[-1]
    assert len(names) == _EXPECTED_OWN_COUNTS[short], (
        f"{short} 的顶层符号数变了（{len(names)}），config 兼容层要同步"
    )
    for name in sorted(names):
        assert hasattr(config_mod, name), f"config 漏了重导出 {short}.{name}"
        assert getattr(config_mod, name) is getattr(module, name), (
            f"config.{name} 与 {short}.{name} 不是同一个对象"
        )


def test_private_float32_alias_points_at_public_function():
    assert config_mod._evaluate_float32_safety is numeric_mod.evaluate_float32_safety


def test_blf_truncated_texts_are_exact():
    assert (
        config_mod.BLF_TEXT_TRUNCATED
        == "BLF 报文数超过上限 30,000,000，已停止扫描（其余报文不生成信号）。"
    )
    assert (
        config_mod.BLF_TEXT_TRUNCATED_PAYLOAD
        == "BLF 报文数据超过上限 512 MB，已停止扫描（其余报文不生成信号）。"
    )


def test_dunder_all_is_consistent():
    names = list(config_mod.__all__)
    assert len(names) == len(set(names)), "__all__ 里有重复项"
    for name in names:
        assert name in vars(config_mod), f"__all__ 里的 {name} 在模块里不存在"
        assert not name.startswith("_"), f"__all__ 不该暴露私有符号 {name}"


def _run_isolated(module_name: str, forbidden: tuple[str, ...]) -> None:
    code = (
        "import sys, importlib;"
        f"importlib.import_module({module_name!r});"
        f"bad=[m for m in {forbidden!r} if m in sys.modules];"
        "assert not bad, bad"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=str(ROOT),
    )


@pytest.mark.parametrize(
    "module_name",
    ["src.core.ui_metrics", "src.core.copy_text", "src.core.numeric"],
)
def test_pure_submodules_pull_no_heavy_dependencies(module_name):
    """纯 Python 子模块独立导入不得拉起 Qt / numpy / pandas。"""
    _run_isolated(module_name, ("PySide6", "shiboken6", "numpy", "pandas"))


@pytest.mark.parametrize("module_name", ["src.core.qt_safety", "src.core.config"])
def test_qt_safety_and_config_pull_no_numeric_stack(module_name):
    """qt_safety / config 独立导入不得拉起 numpy / pandas。

    注：src.core.logger 顶层就 ``from PySide6.QtCore import QObject, Signal``
    （R-15 之前即如此，且不在本次改动面内），因此这两个模块必然带进
    PySide6.QtCore；这里只钉住 R-15 真正负责的「不得意外拉起数值栈」。
    """
    _run_isolated(module_name, ("numpy", "pandas"))


@pytest.mark.parametrize(
    "module",
    [qt_safety_mod, numeric_mod, ui_metrics_mod, copy_text_mod],
    ids=lambda m: m.__name__,
)
def test_submodules_do_not_import_config_or_each_other(module):
    """零循环导入：4 个子模块不得 import src.core.config，也不得互相导入。"""
    siblings = {
        "src.core.qt_safety",
        "src.core.numeric",
        "src.core.ui_metrics",
        "src.core.copy_text",
    }
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "src.core.config", f"{module.__name__} 导入了 config（成环）"
            assert node.module not in siblings, f"{module.__name__} 导入了兄弟子模块"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("src.core.config"), "成环"
                assert alias.name not in siblings, f"{module.__name__} 导入了兄弟子模块"


def test_numeric_keeps_numpy_pandas_lazy():
    """numeric 顶层不得 import numpy / pandas（必须留在函数内惰性导入）。"""
    tree = ast.parse(Path(numeric_mod.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert not any(
                a.name.split(".")[0] in {"numpy", "pandas"} for a in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in {"numpy", "pandas"}
