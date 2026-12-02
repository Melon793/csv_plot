"""ExportSplitButton 组件测试：原生壳、双命中区、键盘与焦点语义。

壳像素对照沿用 test_chrome_button.py 口径：offscreen 只认 Fusion，mac/vista
原生壳走真机截图验收（计划 §5.4）。
"""

from __future__ import annotations

import pytest

from PySide6.QtCore import QEvent, QPoint, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QKeyEvent, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu, QPushButton, QStyle, QStyleFactory

from src.ui import theme
from src.ui.widgets.export_split_button import ExportSplitButton

S = QStyle.StateFlag


class _FakeMenu:
    """只记录 popup 调用，避免测试真的弹出原生菜单。"""

    def __init__(self):
        self.popups: list[QPoint] = []

    def popup(self, pos: QPoint) -> None:  # noqa: N802 - Qt 命名
        self.popups.append(pos)


@pytest.fixture()
def fusion_style(qapp):
    prev = qapp.style().objectName()
    qapp.setStyle(QStyleFactory.create("Fusion"))
    yield qapp
    qapp.setStyle(QStyleFactory.create(prev or "Fusion"))


def _img_diff(a: QImage, b: QImage) -> int:
    assert a.size() == b.size()
    return sum(
        1
        for y in range(a.height())
        for x in range(a.width())
        if a.pixel(x, y) != b.pixel(x, y)
    )


def _apply_mode(btn, mode: str) -> None:
    if mode in ("down", "checked"):
        btn.setCheckable(True)
    if mode == "hover":
        btn.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
    elif mode == "down":
        btn.setDown(True)
        btn.setChecked(True)
    elif mode == "checked":
        btn.setChecked(True)
    elif mode == "disabled":
        btn.setEnabled(False)


def _make_button(qtbot=None, menu=None) -> ExportSplitButton:
    btn = ExportSplitButton(menu if menu is not None else QMenu())
    if qtbot is not None:
        qtbot.addWidget(btn)
    return btn


# ---------------------------------------------------------------------------
# 几何
# ---------------------------------------------------------------------------


def test_size_hint_follows_font(qapp):
    btn = _make_button()
    small = QFont("Helvetica", 9)
    large = QFont("Helvetica", 18)
    btn.setFont(small)
    small_w = btn.sizeHint().width()
    # FontChange 后高度与同字体原生按钮保持一致
    assert btn.sizeHint().height() == btn._height
    btn.setFont(large)
    large_w = btn.sizeHint().width()

    assert large_w > small_w
    assert btn.sizeHint().height() == btn._height
    assert btn._height > 0


def test_minimum_size_hint_width_is_zero(qapp):
    btn = _make_button()
    assert btn.minimumSizeHint().width() == 0
    assert btn.minimumSizeHint().height() == btn._height


# ---------------------------------------------------------------------------
# 壳像素＝同矩形原生 QPushButton（Fusion offscreen）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["rest", "hover", "down", "checked", "disabled"])
def test_shell_pixels_match_native_pushbutton(fusion_style, mode):
    btn = _make_button()
    size = QSize(96, btn._height)
    ref = QPushButton()
    ref.setAutoDefault(False)
    ref.setDefault(False)
    ref.setFixedSize(size)
    btn.setFixedSize(size)
    btn._draw_content = lambda painter: None  # 只对照壳
    for widget in (ref, btn):
        widget.ensurePolished()
        _apply_mode(widget, mode)
    assert _img_diff(ref.grab().toImage(), btn.grab().toImage()) == 0


# ---------------------------------------------------------------------------
# 双命中区
# ---------------------------------------------------------------------------


def test_main_region_emits_workbench_requested(qapp, qtbot):
    menu = _FakeMenu()
    btn = _make_button(qtbot, menu)
    btn.resize(btn.sizeHint())
    btn.show()
    QApplication.processEvents()
    calls = []
    btn.workbench_requested.connect(lambda: calls.append(True))

    QTest.mouseClick(btn, Qt.MouseButton.LeftButton, pos=QPoint(10, btn.height() // 2))

    assert calls == [True]
    assert menu.popups == []


def test_arrow_region_pops_menu(qapp, qtbot):
    menu = _FakeMenu()
    btn = _make_button(qtbot, menu)
    btn.resize(btn.sizeHint())
    btn.show()
    QApplication.processEvents()

    pos = QPoint(btn.width() - 5, btn.height() // 2)
    QTest.mouseClick(btn, Qt.MouseButton.LeftButton, pos=pos)

    expected = btn.mapToGlobal(
        QPoint(btn.width() - btn._ARROW_W, btn.height())
    )
    assert menu.popups == [expected]


def test_disabled_does_not_emit_or_popup(qapp, qtbot):
    menu = _FakeMenu()
    btn = _make_button(qtbot, menu)
    btn.resize(btn.sizeHint())
    btn.show()
    btn.setEnabled(False)
    QApplication.processEvents()
    calls = []
    btn.workbench_requested.connect(lambda: calls.append(True))

    QTest.mouseClick(btn, Qt.MouseButton.LeftButton, pos=QPoint(10, btn.height() // 2))
    QTest.mouseClick(
        btn,
        Qt.MouseButton.LeftButton,
        pos=QPoint(btn.width() - 5, btn.height() // 2),
    )
    btn._popup_menu()

    assert calls == []
    assert menu.popups == []


@pytest.mark.parametrize("press_arrow", [True, False])
def test_cross_region_release_does_not_trigger(qapp, qtbot, press_arrow):
    menu = _FakeMenu()
    btn = _make_button(qtbot, menu)
    btn.resize(btn.sizeHint())
    btn.show()
    QApplication.processEvents()
    calls = []
    btn.workbench_requested.connect(lambda: calls.append(True))

    arrow = QPoint(btn.width() - 5, btn.height() // 2)
    main = QPoint(10, btn.height() // 2)
    press_pos, release_pos = (arrow, main) if press_arrow else (main, arrow)
    QTest.mousePress(btn, Qt.MouseButton.LeftButton, pos=press_pos)
    QTest.mouseRelease(btn, Qt.MouseButton.LeftButton, pos=release_pos)

    assert calls == []
    assert menu.popups == []


# ---------------------------------------------------------------------------
# 键盘与焦点
# ---------------------------------------------------------------------------


def _key_event(key, *, autorep: bool = False) -> QKeyEvent:
    return QKeyEvent(
        QEvent.Type.KeyPress,
        key,
        Qt.KeyboardModifier.NoModifier,
        "",
        autorep,
    )


@pytest.mark.parametrize(
    "key", [Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter]
)
def test_keyboard_activation(qapp, qtbot, key):
    btn = _make_button(qtbot)
    calls = []
    btn.workbench_requested.connect(lambda: calls.append(True))
    btn.keyPressEvent(_key_event(key))
    assert calls == [True]


def test_keyboard_down_pops_menu(qapp, qtbot):
    menu = _FakeMenu()
    btn = _make_button(qtbot, menu)
    btn.resize(btn.sizeHint())
    btn.show()
    QApplication.processEvents()

    btn.keyPressEvent(_key_event(Qt.Key.Key_Down))

    expected = btn.mapToGlobal(
        QPoint(btn.width() - btn._ARROW_W, btn.height())
    )
    assert menu.popups == [expected]


def test_auto_repeat_does_not_retrigger(qapp, qtbot):
    btn = _make_button(qtbot)
    calls = []
    btn.workbench_requested.connect(lambda: calls.append(True))
    btn.keyPressEvent(_key_event(Qt.Key.Key_Space, autorep=True))
    assert calls == []


def test_focus_ring_only_for_keyboard_focus(qapp, qtbot):
    btn = _make_button(qtbot)
    btn.show()
    btn.setFocus(Qt.FocusReason.TabFocusReason)
    QApplication.processEvents()
    btn.grab()
    assert btn._last_paint_option is not None
    assert btn._last_paint_option.state & S.State_HasFocus

    btn.clearFocus()
    QApplication.processEvents()
    btn.setFocus(Qt.FocusReason.MouseFocusReason)
    QApplication.processEvents()
    btn.grab()
    assert btn._last_paint_option is not None
    assert not (btn._last_paint_option.state & S.State_HasFocus)


# ---------------------------------------------------------------------------
# 内容颜色
# ---------------------------------------------------------------------------


def test_content_colors(qapp):
    btn = _make_button()
    assert btn._content_color() == QColor(theme.ACCENT)

    btn.setDown(True)
    assert btn._content_color() == btn.palette().color(
        QPalette.ColorRole.ButtonText
    )
    btn.setDown(False)

    btn.setEnabled(False)
    assert btn._content_color() == QColor(theme.TEXT_MUTED)
    assert btn._arrow_color() == QColor(theme.TEXT_MUTED)

    btn.setEnabled(True)
    assert btn._arrow_color() == QColor(theme.ACCENT)
    btn._hover_region = "arrow"
    assert btn._arrow_color() != QColor(theme.ACCENT)


# ---------------------------------------------------------------------------
# 直接构造事件兜底：右键不触发左键逻辑
# ---------------------------------------------------------------------------


def test_right_button_is_ignored(qapp, qtbot):
    menu = _FakeMenu()
    btn = _make_button(qtbot, menu)
    btn.resize(btn.sizeHint())
    btn.show()
    QApplication.processEvents()
    calls = []
    btn.workbench_requested.connect(lambda: calls.append(True))

    QTest.mouseClick(
        btn,
        Qt.MouseButton.RightButton,
        pos=QPoint(10, btn.height() // 2),
    )

    assert calls == []
    assert menu.popups == []
