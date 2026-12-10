"""加载反馈期的撤销闸门与按钮态回归。

顶栏按钮的禁用口径是「后台线程在跑」**或**「_status_busy 反馈期」，
而快捷键闸门只看后台线程：同步加载（小 CSV 走同步分支）根本不启后台
线程，于是按钮灰着、提示「请稍候」，⌘Z 却照样回放指向旧数据的快照。

覆盖：
- B-P1-1 加载期快捷键不得执行撤销回放
- B-P2-1 加载期播报的原因必须是「正在加载数据」
- B-P2-5 主窗口撤销栈的深度上限必须钉住
- B-P2-6 加载期两枚按钮都必须禁用
"""

from __future__ import annotations

import pytest


class FakeCommand:
    """只记录调用序列的命令替身。"""

    def __init__(self, label: str = "删除曲线 speed"):
        self.label = label
        self.calls: list[str] = []

    def undo(self) -> bool:
        self.calls.append("undo")
        return True

    def redo(self) -> bool:
        self.calls.append("redo")
        return True


@pytest.fixture()
def main_window(qapp, app_settings, monkeypatch, qtbot):
    """真实 MainWindow（离屏）：顶栏按钮与快捷键都在 MainWindow 里建。"""

    from tests.e2e.conftest import _build_main_window, _teardown_main_window

    mw = _build_main_window(monkeypatch, qtbot, ["csv_plot_component"])
    mw.resize(1440, 900)
    qapp.processEvents()
    yield mw
    _teardown_main_window(mw, qapp, qtbot, monkeypatch)


def test_undo_shortcut_is_blocked_while_loading(main_window):
    """加载反馈期：顶栏按钮已禁用，⌘Z 也不得回放。"""
    command = FakeCommand()
    main_window.undo_stack.push(command)

    main_window._status_busy = True
    try:
        main_window._refresh_undo_buttons()
        assert main_window._undo_btn.isEnabled() is False
        main_window._on_undo_shortcut()
    finally:
        main_window._status_busy = False

    assert command.calls == [], "加载期不得执行撤销回放"


def test_redo_shortcut_is_blocked_while_loading(main_window):
    """加载反馈期：重做同样不得回放。"""
    command = FakeCommand()
    main_window.undo_stack.push(command)
    main_window.undo_stack.undo()
    assert main_window.undo_stack.can_redo is True

    main_window._status_busy = True
    try:
        main_window._on_redo_shortcut()
    finally:
        main_window._status_busy = False

    assert command.calls == ["undo"], "加载期不得执行重做回放"


def test_loading_gate_reports_the_loading_reason(main_window):
    """加载期按 ⌘Z：播报必须是「正在加载数据」，不是「没有可撤销的操作」。"""
    main_window.undo_stack.push(FakeCommand())
    seen: list[str] = []
    main_window._broadcast = lambda text, level="info": seen.append(text)
    main_window._show_status_message = lambda text: seen.append(text)

    main_window._status_busy = True
    try:
        main_window._on_undo_shortcut()
    finally:
        main_window._status_busy = False

    assert seen, "加载期必须播报原因"
    assert any("正在加载数据" in text for text in seen), seen
    assert not any("没有可撤销的操作" in text for text in seen), seen


def test_main_window_undo_stack_limit_is_pinned(main_window):
    """主窗口撤销栈的深度上限必须钉住（变异后仍全绿是历史盲区）。"""
    assert main_window.undo_stack.limit == 50


def test_loading_disables_both_undo_buttons(main_window):
    """加载反馈期两枚按钮都必须禁用（不只是 tooltip）。"""
    main_window.undo_stack.push(FakeCommand())

    main_window._status_busy = True
    try:
        main_window._refresh_undo_buttons()
        assert main_window._undo_btn.isEnabled() is False
        assert main_window._redo_btn.isEnabled() is False
    finally:
        main_window._status_busy = False
