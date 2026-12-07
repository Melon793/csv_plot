"""C1：浮层外壳的开合、关闭策略与互斥。"""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QPushButton,
    QWidget,
)

from src.ui.export.popover import Popover, PopoverGroup


def _spawn(qtbot, host, *, width=320, title="参数"):
    # 浮层父级是 host；host 由 qtbot 关闭时会连带删除浮层，重复注册会让
    # pytest-qt 在 teardown 再 close 一次已删除对象。
    popover = Popover(host, width=width, title=title)
    body = QLabel("内容", popover)
    body.setMinimumHeight(120)
    popover.set_content(body)
    return popover, body


def test_show_for_positions_below_anchor(qapp, qtbot):
    host = QWidget()
    host.resize(640, 420)
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    anchor.move(40, 20)
    host.show()
    popover, _body = _spawn(qtbot, host)

    popover.show_for(anchor)

    assert popover.isVisible()
    assert popover.width() == 320
    assert popover.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    expected = anchor.mapToGlobal(QPoint(0, anchor.height() + 8))
    assert popover.pos() == expected


def test_toggle_for_opens_and_closes(qapp, qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    host.show()
    popover, _body = _spawn(qtbot, host)

    popover.toggle_for(anchor)
    assert popover.isVisible()
    popover.toggle_for(anchor)
    assert not popover.isVisible()


def test_escape_closes(qapp, qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    host.show()
    popover, _body = _spawn(qtbot, host)
    popover.show_for(anchor)
    popover.activateWindow()

    QTest.keyClick(popover, Qt.Key.Key_Escape)

    assert not popover.isVisible()


def test_outside_press_closes_but_anchor_and_content_do_not(qapp, qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    other = QPushButton("画布之外", host)
    host.show()
    popover, body = _spawn(qtbot, host)
    popover.show_for(anchor)

    popover._handle_press(anchor)
    assert popover.isVisible()
    popover._handle_press(body)
    assert popover.isVisible()
    popover._handle_press(None)
    assert popover.isVisible()

    popover._handle_press(other)
    assert not popover.isVisible()


def test_active_popup_or_modal_blocks_outside_close(qapp, qtbot, monkeypatch):
    host = QWidget()
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    other = QPushButton("外部", host)
    host.show()
    popover, _body = _spawn(qtbot, host)
    popover.show_for(anchor)

    monkeypatch.setattr(popover, "_has_active_py_popup", lambda: True)
    popover._handle_press(other)

    assert popover.isVisible()


def test_owned_window_blocks_outside_close(qapp, qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    host.show()
    popover, _body = _spawn(qtbot, host)
    dialog = QDialog(host)
    inner = QPushButton("元素", dialog)
    popover.add_owned_window(dialog)
    popover.show_for(anchor)

    popover._handle_press(inner)

    assert popover.isVisible()


def test_parent_hide_or_resize_closes(qapp, qtbot):
    host = QWidget()
    host.resize(640, 420)
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    host.show()
    popover, _body = _spawn(qtbot, host)

    popover.show_for(anchor)
    host.resize(700, 460)
    qapp.processEvents()
    assert not popover.isVisible()

    popover.show_for(anchor)
    host.hide()
    qapp.processEvents()
    assert not popover.isVisible()


def test_group_keeps_single_popover_open(qapp, qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    anchor_a = QPushButton("A", host)
    anchor_b = QPushButton("B", host)
    host.show()
    first, _ = _spawn(qtbot, host, title="画布")
    second, _ = _spawn(qtbot, host, title="导出")
    group = PopoverGroup()
    group.add(first)
    group.add(second)

    group.toggle(first, anchor_a)
    assert first.isVisible() and not second.isVisible()
    group.toggle(second, anchor_b)
    assert second.isVisible() and not first.isVisible()
    group.toggle(second, anchor_b)
    assert not second.isVisible()
    group.close_all()
    assert not first.isVisible() and not second.isVisible()


def test_right_alignment_stays_inside_available_screen(qapp, qtbot):
    host = QWidget()
    host.resize(900, 420)
    qtbot.addWidget(host)
    anchor = QPushButton("右缘", host)
    anchor.move(840, 20)
    host.show()
    popover, _body = _spawn(qtbot, host)
    screen = anchor.screen() or QGuiApplication.primaryScreen()
    available = screen.availableGeometry()
    anchor_right = anchor.mapToGlobal(QPoint(anchor.width(), 0)).x()

    popover.show_for(anchor, align="right")

    assert popover.geometry().right() <= available.right()
    assert popover.geometry().right() <= max(anchor_right, available.right())


def test_tall_content_is_capped_and_scrolls(qapp, qtbot):
    host = QWidget()
    host.resize(640, 420)
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    host.show()
    popover, body = _spawn(qtbot, host)
    body.setMinimumHeight(1600)
    popover.show_for(anchor)
    for _ in range(4):
        qapp.processEvents()

    screen = anchor.screen() or QGuiApplication.primaryScreen()
    available = screen.availableGeometry()
    assert popover.height() <= available.height() - 24
    assert popover._scroll.verticalScrollBar().maximum() > 0


def test_content_layout_request_refits_height(qapp, qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    host.show()
    popover, body = _spawn(qtbot, host)
    popover.show_for(anchor)
    for _ in range(4):
        qapp.processEvents()
    before = popover.height()

    body.setMinimumHeight(body.height() + 80)
    for _ in range(4):
        qapp.processEvents()

    assert popover.height() > before


def test_real_mouse_press_outside_closes(qapp, qtbot):
    host = QWidget()
    host.resize(640, 420)
    qtbot.addWidget(host)
    anchor = QPushButton("画布", host)
    anchor.move(20, 20)
    outside = QPushButton("外部", host)
    outside.move(400, 300)
    host.show()
    popover, _body = _spawn(qtbot, host)
    popover.show_for(anchor)
    qapp.processEvents()

    QTest.mouseClick(outside, Qt.MouseButton.LeftButton)

    assert not popover.isVisible()

