"""页签改名 / 页签拖动的撤销 / 重做（e2e：真实 MainWindow）。

Q7（MRU 口径）按默认推进：MRU（``_prev_page``）是**视图态**（D7），
撤销页序**不**还原 MRU —— 用户下一次 Ctrl+Tab 的对比基准保持现状。
"""

from __future__ import annotations

import pytest


@pytest.fixture()
def three_pages(loaded_window, qtbot):
    """三个绘图页（当前页为第 3 个）。"""
    mw = loaded_window
    for _ in range(2):
        assert mw.new_page() is not None
    qtbot.wait(0)
    return mw


def test_rename_pushes_command_and_undo_restores(loaded_window, monkeypatch):
    """改名入撤销栈：撤销后标题与页签文字都回到原值。"""
    from PySide6.QtWidgets import QInputDialog

    mw = loaded_window
    page = mw.current_page
    original = page.title

    monkeypatch.setattr(
        QInputDialog, "getText", staticmethod(lambda *a, **k: ("改名后的页", True))
    )
    mw._on_tab_rename_requested(0)
    assert page.title == "改名后的页"
    assert mw.undo_stack.undo_depth() == 1

    assert mw.undo_stack.undo() is not None
    assert page.title == original
    assert mw.plot_tabs.tabText(0) == original

    assert mw.undo_stack.redo() is not None
    assert page.title == "改名后的页"
    assert mw.plot_tabs.tabText(0) == "改名后的页"


def test_tab_move_pushes_command_and_undo_restores_order(three_pages):
    """页签拖动入撤销栈：撤销后页序与页签顺序都回到原值。"""
    mw = three_pages
    before_pages = list(mw.pages)
    before_tabs = [mw.plot_tabs.tabText(i) for i in range(mw.plot_tabs.count())]

    mw._on_tab_moved(0, 2)
    assert mw.pages != before_pages
    assert mw.undo_stack.undo_depth() == 1

    assert mw.undo_stack.undo() is not None
    assert mw.pages == before_pages, "撤销后页序应还原"
    assert [mw.plot_tabs.tabText(i) for i in range(mw.plot_tabs.count())] == (
        before_tabs
    ), "撤销后页签顺序应还原"

    assert mw.undo_stack.redo() is not None
    assert mw.pages != before_pages


def test_tab_move_undo_does_not_push_a_new_command(three_pages):
    """回放期抑制：撤销搬运引发的 tabMoved 不得再推一条命令。"""
    mw = three_pages
    mw._on_tab_moved(0, 2)
    assert mw.undo_stack.undo_depth() == 1

    mw.undo_stack.undo()
    assert mw.undo_stack.undo_depth() == 0, "回放不得推新命令"
    assert mw.undo_stack.can_redo is True


def test_real_tab_drag_pushes_and_undo_restores(three_pages):
    """真实拖动路径：moveTab → tabMoved → _on_tab_moved → 入栈；撤销后还原。"""
    mw = three_pages
    before_pages = list(mw.pages)
    before_tabs = [mw.plot_tabs.tabText(i) for i in range(mw.plot_tabs.count())]

    mw.plot_tabs.tabBar().moveTab(0, 2)
    assert mw.pages != before_pages
    assert mw.undo_stack.undo_depth() == 1

    assert mw.undo_stack.undo() is not None
    assert mw.pages == before_pages
    assert [mw.plot_tabs.tabText(i) for i in range(mw.plot_tabs.count())] == (
        before_tabs
    )


def test_rename_and_move_are_separate_commands(three_pages, monkeypatch):
    """改名与拖动各推一条命令，逐条撤销。"""
    from PySide6.QtWidgets import QInputDialog

    mw = three_pages
    # 改名施加在页签 0 上，断言就必须查页签 0 那一页：查 current_page（第 3 页，
    # 从未被改名）会得到恒真断言。
    renamed = mw.pages[0]
    original_title = renamed.title
    monkeypatch.setattr(
        QInputDialog, "getText", staticmethod(lambda *a, **k: ("新标题", True))
    )
    mw._on_tab_rename_requested(0)
    assert renamed.title == "新标题", "改名必须真的落在被改名的页上"
    mw._on_tab_moved(0, 1)
    assert mw.undo_stack.undo_depth() == 2

    mw.undo_stack.undo()
    assert mw.undo_stack.undo_depth() == 1
    mw.undo_stack.undo()
    assert mw.undo_stack.undo_depth() == 0
    assert renamed.title == original_title, "两次撤销后页签名必须回到原值"
