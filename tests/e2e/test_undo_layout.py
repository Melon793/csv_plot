"""页级可见性 / 行列 / 行高的撤销 / 重做（e2e：真实 MainWindow + 真实页）。

覆盖需求 v0.7 §5.1 #7：先写回行高再 apply_visibility（顺序反了行高会被覆盖）、
``set_all_row_height`` 按逐行 dict 还原。
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QDialog

from src.ui.dialogs.layout_grid_selector import LayoutGridSelector


def _stub_layout_dialog(monkeypatch, rows: int, cols: int) -> None:
    """把「调整行列」对话框换成直接接受的替身。"""

    class _StubDialog:
        def __init__(self, *args, **kwargs):
            self._rows = rows
            self._cols = cols

        def exec(self):
            return QDialog.DialogCode.Accepted

        def values(self):
            return (self._rows, self._cols)

        def deleteLater(self):
            pass

    monkeypatch.setattr(
        "src.ui.layout_manager.LayoutGridSelector", _StubDialog
    )


def _ensure_capacity(page, rows: int = 5, cols: int = 3) -> None:
    """给页面补足行列容量。

    页面容量来自用户配置里的 ``layout_config``（``max_row`` / ``max_col``），
    e2e 读到的是本机真实配置，容量可能只有 1×1 —— 行列对话框的取值会被
    ``apply_visibility`` 按容量夹紧，测不出「行列变了」。
    """
    page.rows_max = max(int(page.rows_max or 1), rows)
    page.cols_max = max(int(page.cols_max or 1), cols)


def test_visibility_change_then_undo_restores(loaded_window, monkeypatch):
    """行列调整入撤销栈：撤销后可见行列回到调整前。"""
    mw = loaded_window
    page = mw.current_page
    _ensure_capacity(page)
    mw.layout_manager.set_plots_visible(1, 1)
    assert page.rows_current == 1 and page.cols_current == 1

    _stub_layout_dialog(monkeypatch, 2, 2)
    mw.layout_manager.open_layout_dialog()
    assert (page.rows_current, page.cols_current) == (2, 2)
    assert mw.undo_stack.undo_depth() == 1

    assert mw.undo_stack.undo() is not None
    assert (page.rows_current, page.cols_current) == (1, 1)

    assert mw.undo_stack.redo() is not None
    assert (page.rows_current, page.cols_current) == (2, 2)


def test_visibility_undo_does_not_restore_mark_range(loaded_window, monkeypatch):
    """可见性命令不还原 ``saved_mark_range``（视图态，需求 Q11）。"""
    mw = loaded_window
    page = mw.current_page
    _ensure_capacity(page)
    mw.layout_manager.set_plots_visible(1, 1)
    mw.saved_mark_range = (1.0, 2.0)

    _stub_layout_dialog(monkeypatch, 2, 2)
    mw.layout_manager.open_layout_dialog()

    mw.undo_stack.undo()
    assert mw.saved_mark_range == (1.0, 2.0), (
        "撤销可见性不得改动全局标记区间"
    )


def test_row_height_change_then_undo_restores(loaded_window):
    """行高调整入撤销栈：撤销后逐行行高回到调整前。"""
    mw = loaded_window
    page = mw.current_page
    mw.layout_manager.set_plots_visible(1, 2)
    before = dict(page.row_height_factors)

    pw = page.plot_widgets[0].plot_widget
    pw._event_handler._on_vb_set_row_height(50, pw)

    assert page.row_height_factors != before
    assert mw.undo_stack.undo_depth() == 1

    assert mw.undo_stack.undo() is not None
    assert page.row_height_factors == before


def test_set_all_row_height_undo_restores_per_row_dict(loaded_window):
    """「所有行高」按逐行 dict 还原（不是记一个统一百分比）。"""
    mw = loaded_window
    page = mw.current_page
    mw.layout_manager.set_plots_visible(1, 2)
    mw.layout_manager.set_all_row_height(75)
    before = dict(page.row_height_factors)

    pw = page.plot_widgets[0].plot_widget
    pw._event_handler._on_vb_set_all_row_height(50)

    assert page.row_height_factors != before
    assert mw.undo_stack.undo_depth() == 1

    assert mw.undo_stack.undo() is not None
    assert page.row_height_factors == before


@pytest.mark.parametrize("action", ["undo", "redo"])
def test_row_height_command_survives_undo_redo(loaded_window, action):
    """行高命令的撤销与重做都落在同一页上（目标存活才生效）。"""
    mw = loaded_window
    page = mw.current_page
    mw.layout_manager.set_plots_visible(1, 2)
    pw = page.plot_widgets[0].plot_widget
    pw._event_handler._on_vb_set_row_height(50, pw)
    assert mw.undo_stack.undo_depth() == 1

    if action == "undo":
        mw.undo_stack.undo()
        assert mw.undo_stack.can_redo is True
        mw.undo_stack.redo()
    else:
        mw.undo_stack.redo()
    assert page.row_height_factors.get(0) == 50
