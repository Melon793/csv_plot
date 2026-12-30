"""R-17 ①：``src.ui.table_selection_analysis`` 纯函数单测（免 QApplication）。

守卫三条不变量：

1. 零重依赖：只导入本模块时不得把 PySide6 / shiboken6 / numpy / pandas /
   ``src.ui.table_dialog`` 拉进 ``sys.modules``（子进程内验证，避免本进程
   已被其它用例污染）；
2. 判定口径与 ``DataTableDialog._analyze_selection`` 旧实现等价；
3. 顺序确定：冻结列永远先于主区列，并列视觉索引按逻辑列号 tie-break。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.table_selection_analysis import (  # noqa: E402
    SelectionAnalysis,
    analyze_selection,
)


# ---------- 零重依赖导入守卫 ----------

def test_import_pulls_no_heavy_dependencies():
    code = (
        "import sys; import src.ui.table_selection_analysis as m; "
        "assert m.analyze_selection is not None; "
        "bad = [n for n in ('PySide6', 'shiboken6', 'numpy', 'pandas', "
        "'src.ui.table_dialog') if n in sys.modules]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"子进程导入守卫失败:\n{proc.stdout}\n{proc.stderr}"


# ---------- 判空 ----------

def test_empty_list_returns_none():
    assert analyze_selection([]) is None


def test_empty_generator_returns_none():
    # 调用方传生成器：``if not cells`` 恒为 False，必须靠遍历后判空
    assert analyze_selection((row, col) for row, col in []) is None


# ---------- 单列 ----------

def test_single_cell():
    result = analyze_selection([(0, 3)])
    assert isinstance(result, SelectionAnalysis)
    assert result.total_cols == frozenset({3})
    assert result.can_copy is True
    assert result.ordered_cols == (3,)
    assert result.rows_order == (0,)
    assert result.plot_enabled is False
    assert result.x_col is None and result.y_col is None
    assert result.plot_rows == ()


def test_single_column_multiple_rows_sorted_and_deduped():
    result = analyze_selection([(5, 2), (1, 2), (5, 2), (3, 2)])
    assert result.can_copy is True
    assert result.ordered_cols == (2,)
    assert result.rows_order == (1, 3, 5)
    assert result.plot_enabled is False


# ---------- 多列同行对齐 ----------

def test_multi_columns_no_frozen_zone():
    cells = [(0, 0), (1, 0), (0, 1), (1, 1)]
    result = analyze_selection(cells)
    assert result.can_copy is True
    assert result.ordered_cols == (0, 1)
    assert result.rows_order == (0, 1)


def test_multi_columns_only_frozen():
    cells = [(0, 0), (1, 0), (0, 1), (1, 1)]
    result = analyze_selection(cells, frozen_cols={0, 1})
    assert result.ordered_cols == (0, 1)
    assert result.can_copy is True


def test_multi_columns_only_main():
    cells = [(0, 2), (1, 2), (0, 3), (1, 3)]
    result = analyze_selection(cells, frozen_cols=set())
    assert result.ordered_cols == (2, 3)
    assert result.can_copy is True


def test_frozen_columns_always_before_main_columns():
    # 冻结列逻辑列号更大，但仍必须排在主区列之前
    cells = [(0, 0), (1, 0), (0, 4), (1, 4), (0, 5), (1, 5)]
    result = analyze_selection(cells, frozen_cols={4, 5})
    assert result.ordered_cols == (4, 5, 0)
    assert result.rows_order == (0, 1)
    assert result.can_copy is True


def test_visual_index_reorders_within_each_zone():
    cells = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 4), (1, 4), (0, 5), (1, 5)]
    result = analyze_selection(
        cells,
        frozen_cols={4, 5},
        frozen_visual_index=lambda c: {4: 1, 5: 0}[c],
        main_visual_index=lambda c: {0: 1, 1: 0}[c],
    )
    assert result.ordered_cols == (5, 4, 1, 0)


# ---------- 多列行不齐 ----------

def test_ragged_rows_disable_copy():
    cells = [(0, 0), (1, 0), (0, 1)]
    result = analyze_selection(cells)
    assert result.can_copy is False
    assert result.ordered_cols == ()
    assert result.rows_order == ()


# ---------- 散点图 ----------

def test_two_columns_same_rows_enable_plot():
    cells = [(0, 0), (1, 0), (0, 1), (1, 1)]
    result = analyze_selection(cells)
    assert result.plot_enabled is True
    assert (result.x_col, result.y_col) == (0, 1)
    assert result.plot_rows == (0, 1)


def test_two_columns_staggered_rows_plot_but_no_copy():
    cells = [(0, 0), (1, 1)]
    result = analyze_selection(cells)
    assert result.can_copy is False
    assert result.plot_enabled is True
    assert result.plot_rows == (0, 1)


def test_two_columns_single_row_no_plot():
    cells = [(0, 0), (0, 1)]
    result = analyze_selection(cells)
    assert result.can_copy is True
    assert result.plot_enabled is False
    assert result.x_col is None and result.y_col is None
    assert result.plot_rows == ()


def test_three_columns_no_plot():
    cells = [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    result = analyze_selection(cells)
    assert result.plot_enabled is False
    assert result.can_copy is True


def test_plot_order_frozen_frozen():
    cells = [(0, 4), (1, 4), (0, 5), (1, 5)]
    result = analyze_selection(
        cells, frozen_cols={4, 5}, frozen_visual_index=lambda c: {4: 1, 5: 0}[c]
    )
    assert result.plot_enabled is True
    assert (result.x_col, result.y_col) == (5, 4)


def test_plot_order_main_main():
    cells = [(0, 2), (1, 2), (0, 3), (1, 3)]
    result = analyze_selection(
        cells, main_visual_index=lambda c: {2: 1, 3: 0}[c]
    )
    assert (result.x_col, result.y_col) == (3, 2)


def test_plot_order_frozen_then_main():
    cells = [(0, 1), (1, 1), (0, 6), (1, 6)]
    result = analyze_selection(cells, frozen_cols={6})
    assert (result.x_col, result.y_col) == (6, 1)


# ---------- 缺省 / 并列视觉索引 ----------

def test_missing_visual_index_falls_back_to_logical_column():
    cells = [(0, 3), (1, 3), (0, 1), (1, 1)]
    result = analyze_selection(cells)
    assert result.ordered_cols == (1, 3)


def test_tied_visual_index_tie_breaks_on_logical_column():
    cells = [(0, 3), (1, 3), (0, 1), (1, 1)]
    result = analyze_selection(
        cells, main_visual_index=lambda _c: -1, frozen_cols=set()
    )
    assert result.ordered_cols == (1, 3)
    assert (result.x_col, result.y_col) == (1, 3)


# ---------- frozen_cols 不得污染 total_cols ----------

def test_unselected_frozen_columns_do_not_pollute_total_cols():
    cells = [(0, 2), (1, 2)]
    result = analyze_selection(cells, frozen_cols={0, 1, 2})
    assert result.total_cols == frozenset({2})
    assert result.ordered_cols == (2,)
    assert result.plot_enabled is False


# ---------- to_dict ----------

def test_to_dict_default_has_eight_keys():
    result = analyze_selection([(0, 1), (1, 1)])
    payload = result.to_dict()
    assert len(payload) == 8
    assert "df" not in payload and "model" not in payload
    assert isinstance(payload["total_cols"], set)
    assert isinstance(payload["ordered_cols"], list)
    assert isinstance(payload["rows_order"], list)
    assert isinstance(payload["plot_rows"], list)


def test_to_dict_with_df_and_model_has_ten_keys():
    result = analyze_selection([(0, 1), (1, 1)])
    payload = result.to_dict(df="DF", model=None)
    assert len(payload) == 10
    assert payload["df"] == "DF"
    assert payload["model"] is None
    assert isinstance(payload["total_cols"], set)


def test_result_is_frozen():
    result = analyze_selection([(0, 1)])
    with pytest.raises(Exception):
        result.can_copy = False  # type: ignore[misc]
