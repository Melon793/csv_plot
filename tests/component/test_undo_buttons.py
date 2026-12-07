"""撤销 / 重做按钮与快捷键：启用态、tooltip、点击与按键触发、文本控件让位。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit

from src.ui.widgets.ribbon_button import (
    BAR_BUTTON_HEIGHT,
    BAR_ICON_SIZE,
    COMPACT_WIDTH,
    RibbonButton,
)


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


def test_buttons_start_disabled_with_empty_stack_tooltip(main_window):
    """栈空：两枚按钮禁用但可见，tooltip 直说没有可撤销 / 重做的操作。"""

    assert main_window.undo_stack.can_undo is False
    assert main_window._undo_btn.isEnabled() is False
    assert main_window._redo_btn.isEnabled() is False
    assert main_window._undo_btn.toolTip() == "没有可撤销的操作"
    assert main_window._redo_btn.toolTip() == "没有可重做的操作"
    assert main_window._undo_btn.isVisible() is True


def test_push_enables_undo_button_and_shows_next_action(main_window):
    """入栈后：撤销按钮放行，tooltip 写下一步动作与快捷键。"""

    main_window.undo_stack.push(FakeCommand("删除曲线 speed"))
    assert main_window._undo_btn.isEnabled() is True
    assert main_window._undo_btn.toolTip() == (
        f"撤销：删除曲线 speed（{main_window._undo_shortcut_text()}）"
    )
    assert main_window._redo_btn.isEnabled() is False


def test_clicking_undo_button_undoes_the_top_command(main_window):
    command = FakeCommand("删除曲线 speed")
    main_window.undo_stack.push(command)

    main_window._undo_btn.click()
    assert command.calls == ["undo"]
    assert main_window.undo_stack.can_redo is True
    assert main_window._redo_btn.isEnabled() is True
    assert main_window._redo_btn.toolTip() == (
        f"重做：删除曲线 speed（{main_window._redo_shortcut_text()}）"
    )


def test_clicking_redo_button_redoes_the_command(main_window):
    command = FakeCommand("删除曲线 speed")
    main_window.undo_stack.push(command)
    main_window._undo_btn.click()

    main_window._redo_btn.click()
    assert command.calls == ["undo", "redo"]
    assert main_window.undo_stack.can_redo is False


def test_undo_stack_cleared_disables_buttons(main_window):
    main_window.undo_stack.push(FakeCommand())
    main_window._clear_undo_stack("测试")
    assert main_window._undo_btn.isEnabled() is False
    assert main_window._redo_btn.isEnabled() is False
    assert main_window._undo_btn.toolTip() == "没有可撤销的操作"


def test_undo_shortcut_triggers_undo(main_window, qtbot):
    command = FakeCommand()
    main_window.undo_stack.push(command)

    qtbot.keyClick(main_window, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert command.calls == ["undo"]


def test_redo_shortcut_triggers_redo(main_window, qtbot):
    command = FakeCommand()
    main_window.undo_stack.push(command)
    main_window._undo_btn.click()

    qtbot.keyClick(
        main_window,
        Qt.Key.Key_Z,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    assert command.calls == ["undo", "redo"]


def test_handler_yields_to_focused_text_editor(main_window):
    """文本控件聚焦时 handler 早退：控件自己的撤销不被抢。"""

    editor = QLineEdit(main_window)
    editor.show()
    editor.setFocus()
    main_window._undo_btn.setEnabled(True)
    command = FakeCommand()
    main_window.undo_stack.push(command)

    main_window._on_undo_shortcut()
    main_window._on_redo_shortcut()
    assert command.calls == [], "文本控件聚焦时不得触发撤销 / 重做"


def test_buttons_keep_the_narrow_window_fold_threshold(main_window, qtbot):
    """两枚按钮不得挪动窄窗折叠阈值（需求 F37）。

    旧占位槽按「空文字的 bar 按钮」口径计入展开宽；status 变体若沿用
    默认 icon_size=22，每枚会多算 2px，两枚共 4px，阈值就被悄悄挪动。
    """

    reference = RibbonButton("", "undo", "参考", variant="bar")
    qtbot.addWidget(reference)
    assert main_window._undo_btn.expanded_width() == reference.expanded_width()
    assert main_window._redo_btn.expanded_width() == reference.expanded_width()
    assert main_window._undo_btn.icon_size == BAR_ICON_SIZE
    assert main_window._redo_btn.icon_size == BAR_ICON_SIZE


def test_buttons_match_neighbour_geometry(main_window):
    """宽 30（status 口径）、高 28（与邻座顶栏按钮同高，不顶高顶栏行）。"""

    assert main_window._undo_btn.width() == COMPACT_WIDTH
    assert main_window._redo_btn.width() == COMPACT_WIDTH
    assert main_window._undo_btn.height() == BAR_BUTTON_HEIGHT
    assert main_window._redo_btn.height() == BAR_BUTTON_HEIGHT


def test_buttons_do_not_participate_in_label_folding(main_window):
    """两枚按钮不参与窄窗标签折叠：图标态按钮无标签可收。"""

    assert main_window._undo_btn not in main_window._top_bar_buttons
    assert main_window._redo_btn not in main_window._top_bar_buttons

    main_window.plot_widget.resize(360, 800)
    main_window._sync_top_bar_compact()
    assert main_window._undo_btn.is_compact() is False
    assert main_window._undo_btn.width() == COMPACT_WIDTH


def test_buttons_are_focusable_for_keyboard_users(main_window):
    """status 变体保留 StrongFocus：键盘用户能 Tab 到这两枚按钮。"""

    assert main_window._undo_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert main_window._redo_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
