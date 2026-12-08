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


def test_loading_tooltip_does_not_outlive_loading(main_window):
    """加载结束（begin/end_load_feedback 都走 sync_action_buttons）后，
    tooltip 必须拉回真实状态，不能停在「正在加载数据，请稍候」。

    回归来源：真机抓屏 ① 栈空态抓到的是加载文案——加载完成只调
    sync_action_buttons，而它此前不刷新撤销 / 重做按钮。
    """

    main_window._status_busy = True
    try:
        main_window.sync_action_buttons()
        assert main_window._undo_btn.toolTip() == "正在加载数据，请稍候"
    finally:
        main_window._status_busy = False
    main_window.sync_action_buttons()
    assert main_window._undo_btn.toolTip() == "没有可撤销的操作"
    assert main_window._redo_btn.toolTip() == "没有可重做的操作"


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

    两枚按「无文字的 bar 按钮」口径计入展开宽：10 + 20 + 6 + 0 + 10 = 46。
    若图标沿用 status 变体默认的 22，每枚会多算 2px，两枚共 4px，
    阈值就被悄悄挪动。
    """

    reference = RibbonButton("", "undo", "参考", variant="bar")
    qtbot.addWidget(reference)
    assert main_window._undo_btn.expanded_width() == reference.expanded_width()
    assert main_window._redo_btn.expanded_width() == reference.expanded_width()
    assert main_window._undo_btn.icon_size == BAR_ICON_SIZE
    assert main_window._redo_btn.icon_size == BAR_ICON_SIZE


def test_buttons_match_neighbour_geometry(main_window):
    """宽 30（无文字 bar 按钮的固定宽）、高 28（与邻座顶栏按钮同高，不顶高顶栏行）。"""

    assert main_window._undo_btn.width() == COMPACT_WIDTH
    assert main_window._redo_btn.width() == COMPACT_WIDTH
    assert main_window._undo_btn.height() == BAR_BUTTON_HEIGHT
    assert main_window._redo_btn.height() == BAR_BUTTON_HEIGHT
    assert main_window._undo_btn.height() == main_window.export_btn.height(), (
        "与邻座「导出」按钮同高"
    )


def test_buttons_do_not_participate_in_label_folding(main_window):
    """两枚按钮不参与窄窗标签折叠：无文字，无标签可收。"""

    assert main_window._undo_btn not in main_window._top_bar_buttons
    assert main_window._redo_btn not in main_window._top_bar_buttons

    main_window.plot_widget.resize(360, 800)
    main_window._sync_top_bar_compact()
    assert main_window._undo_btn.is_compact() is False
    assert main_window._undo_btn.width() == COMPACT_WIDTH


def test_buttons_are_focusable_for_keyboard_users(main_window):
    """按钮保留 StrongFocus：键盘用户能 Tab 到这两枚。"""

    assert main_window._undo_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert main_window._redo_btn.focusPolicy() == Qt.FocusPolicy.StrongFocus


# ---------------------------------------------------------------------------
# 壳语言（2026-12-08 拍板：改 bar 变体 + 无文字，与顶栏其余按钮同族）
# ---------------------------------------------------------------------------


def _shell_edge_colors(button) -> list[str]:
    """按钮四条边中点的像素色（外壳描边所在的那一圈）。"""
    image = button.grab().toImage()
    width, height = image.width(), image.height()
    return [
        image.pixelColor(width // 2, 2).name(),
        image.pixelColor(width // 2, height - 3).name(),
        image.pixelColor(2, height // 2).name(),
        image.pixelColor(width - 3, height // 2).name(),
    ]


def _colors_close(left: str, right: str, tol: int = 20) -> bool:
    """两个色值是否接近（1px 描边经抗锯齿后不是精确色值）。"""
    from PySide6.QtGui import QColor

    a, b = QColor(left), QColor(right)
    return (
        abs(a.red() - b.red()) <= tol
        and abs(a.green() - b.green()) <= tol
        and abs(a.blue() - b.blue()) <= tol
    )


def _ink_bbox(button):
    """按钮内圈（壳内侧）的墨迹（字形）包围盒；无墨迹返回 None。

    只扫内圈：可用态的外壳描边不是字形，扫进去会把整圈壳算成墨迹。
    """
    from src.ui import theme

    image = button.grab().toImage()
    xs, ys = [], []
    for y in range(3, image.height() - 3):
        for x in range(3, image.width() - 3):
            if image.pixelColor(x, y).name() != theme.BG:
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def test_enabled_buttons_share_the_neighbour_shell(main_window):
    """可用态：两枚与右邻「导出」同款壳（白底 + 1px 灰边圆角）。

    断言的是「壳语言一致」这个意图，故比描边像素色是否接近
    （1px 描边经抗锯齿后不是精确色值），不钉死坐标与色值。
    """
    main_window.set_action_availability(True)
    main_window.undo_stack.push(FakeCommand())
    assert main_window._undo_btn.isEnabled() is True

    export_edges = _shell_edge_colors(main_window.export_btn)
    for edges in (
        _shell_edge_colors(main_window._undo_btn),
        _shell_edge_colors(main_window._redo_btn),
    ):
        assert len(edges) == len(export_edges)
        for mine, neighbour in zip(edges, export_edges):
            assert _colors_close(mine, neighbour), (
                f"描边色 {mine} 与邻座 {neighbour} 不一致：壳语言不统一"
            )


def test_disabled_buttons_have_no_shell(main_window):
    """禁用态（栈空）：仍是裸灰字形——无壳、无底色。

    顶栏既有规则：未加载数据时不摆一排空框。
    """
    from src.ui import theme

    assert main_window._undo_btn.isEnabled() is False
    edges = _shell_edge_colors(main_window._undo_btn)
    assert theme.CHIP_OFF_BD not in edges, "禁用态不得画外壳描边"
    assert theme.CHIP_OFF_BG not in edges, "禁用态不得画外壳底色"
    # 仍要看得见字形（灰字形）
    bbox = _ink_bbox(main_window._undo_btn)
    assert bbox is not None, "禁用态仍应画出灰字形"
    assert _shell_edge_colors(main_window._undo_btn) == _shell_edge_colors(
        main_window._redo_btn
    )


def test_enabled_button_glyph_stays_inside_the_shell(main_window):
    """可用态：图标落在壳的内圈里（不压描边、不溢出）。"""

    main_window.set_action_availability(True)
    main_window.undo_stack.push(FakeCommand())
    bbox = _ink_bbox(main_window._undo_btn)
    assert bbox is not None
    left, top, right, bottom = bbox
    assert left >= 3 and right <= main_window._undo_btn.width() - 4, (
        "字形不得压到外壳描边"
    )
    assert top >= 3 and bottom <= main_window._undo_btn.height() - 4
