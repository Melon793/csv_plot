"""ViewBox 交互 component 测试（offscreen）：滚轮缩放 / XLink 同步 / 框选缩放 / 双击中键清除。

模拟 help.md 4️⃣「交互操作」中的用户动作：
- 滚轮缩放 X 轴（以鼠标位置为中心，factor=FACTOR_SCROLL_ZOOM）
- 绘图区内 Ctrl/Shift 与无修饰相同，轴上 Ctrl/Shift 保持轴专属缩放
- XLink：一个子图缩放，联动子图 X 范围同步
- Shift+左键框选放大（含 10% margin、过小框忽略）
- 双击中键清除单个图表

事件基于控件自身坐标构造，QWheelEvent/QNativeGestureEvent/QMouseEvent 手工构造后调用对应事件方法；
多列 / 同列不等宽两类宿主拓扑（``zoom_group``）例外——它们要靠子图的屏幕几何错开
才能测到 XLink 锚点问题，断言口径用「缩放前后同一像素处的数据值漂移（px）」。
"""

import math
import sys

import pandas as pd
import pytest

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QKeyEvent,
    QMouseEvent,
    QNativeGestureEvent,
    QPointingDevice,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsSceneWheelEvent,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

import pyqtgraph as pg

from src.core.config import (
    FACTOR_SCROLL_ZOOM,
    TRACKPAD_PAN_DIRECTION,
    TRACKPAD_PAN_UNITS_PER_SCREEN,
    TRACKPAD_SCAN_UNITS_PER_SCREEN,
    TRACKPAD_ZOOM_MAX_RATE,
    TRACKPAD_ZOOM_UNITS_PER_2X,
)


# ---------- 事件构造辅助 ----------

def _wheel_event(
    pw,
    local_pos: QPoint,
    delta_y: int,
    modifiers=Qt.KeyboardModifier.NoModifier,
    delta_x: int = 0,
    phase: Qt.ScrollPhase = Qt.ScrollPhase.NoScrollPhase,
    buttons: Qt.MouseButton = Qt.MouseButton.NoButton,
) -> QWheelEvent:
    """构造一个落在 pw 指定局部坐标的滚轮事件（每齿 120）"""
    pos = QPointF(local_pos)
    global_pos = QPointF(pw.mapToGlobal(local_pos))
    return QWheelEvent(
        pos,
        global_pos,
        QPoint(0, 0),                    # pixelDelta
        QPoint(delta_x, delta_y),        # angleDelta（>0 向前=放大）
        buttons,
        modifiers,
        phase,
        False,
    )


def _trackpad_event(
    pw,
    local_pos: QPoint,
    delta_y: int,
    modifiers=Qt.KeyboardModifier.NoModifier,
    delta_x: int = 0,
    buttons: Qt.MouseButton = Qt.MouseButton.NoButton,
) -> QWheelEvent:
    return _wheel_event(
        pw,
        local_pos,
        delta_y,
        modifiers,
        delta_x=delta_x,
        phase=Qt.ScrollPhase.ScrollUpdate,
        buttons=buttons,
    )


def _native_gesture_event(
    widget,
    local_pos: QPoint,
    value: float,
    gesture_type: Qt.NativeGestureType = Qt.NativeGestureType.ZoomNativeGesture,
) -> QNativeGestureEvent:
    pos = QPointF(local_pos)
    return QNativeGestureEvent(
        gesture_type,
        QPointingDevice.primaryPointingDevice(),
        2,
        pos,
        pos,
        QPointF(widget.mapToGlobal(local_pos)),
        value,
        QPointF(0, 0),
    )


def _mouse_event(event_type, pw, local_pos: QPoint, button, buttons, modifiers) -> QMouseEvent:
    pos = QPointF(local_pos)
    global_pos = QPointF(pw.mapToGlobal(local_pos))
    return QMouseEvent(event_type, pos, global_pos, button, buttons, modifiers)


@pytest.fixture()
def shown_plot(plot_factory, qapp):
    """显示一个带 100 行数据的 plot（几何尺寸生效，坐标映射可用）

    注意：宿主窗口必须一同 show，否则子控件（如 rubberBand）
    的 isVisible() 恒为 False。
    """
    pw = plot_factory(pd.DataFrame({"a": [float(i) for i in range(100)]}))
    pw.resize(800, 600)
    pw.window().show()
    pw.show()
    qapp.processEvents()
    return pw


def _zoom_center_mapping(pw, local_pos: QPoint) -> float:
    """复刻 wheelEvent 的鼠标位置→view 坐标映射，返回鼠标处 X 值"""
    vb = pw.plot_item.getViewBox()
    scene_pos = pw.mapToScene(local_pos)
    return vb.mapSceneToView(scene_pos).x()


# ---------- 滚轮缩放 ----------

def test_wheel_zoom_in_centered_on_mouse(shown_plot, qapp):
    """滚轮向前：X 范围以鼠标为中心收缩 (1-FACTOR_SCROLL_ZOOM) 倍"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(1, 100, padding=0)
    qapp.processEvents()

    pos = QPoint(400, 300)
    mouse_x = _zoom_center_mapping(pw, pos)
    left, right = vb.viewRange()[0]
    factor = max(0.000001, 1 - FACTOR_SCROLL_ZOOM)
    expected = (
        mouse_x - (mouse_x - left) * factor,
        mouse_x + (right - mouse_x) * factor,
    )

    pw.wheelEvent(_wheel_event(pw, pos, 120))

    actual = vb.viewRange()[0]
    assert actual[0] == pytest.approx(expected[0], rel=1e-6)
    assert actual[1] == pytest.approx(expected[1], rel=1e-6)
    # 新范围严格收缩
    assert actual[1] - actual[0] < right - left


def test_wheel_zoom_out_expands_range(shown_plot, qapp):
    """滚轮向后：X 范围以鼠标为中心放大 (1+FACTOR_SCROLL_ZOOM) 倍"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(20, 80, padding=0)
    qapp.processEvents()
    width_before = vb.viewRange()[0][1] - vb.viewRange()[0][0]

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), -120))

    width_after = vb.viewRange()[0][1] - vb.viewRange()[0][0]
    assert width_after == pytest.approx(width_before * (1 + FACTOR_SCROLL_ZOOM), rel=1e-6)


def test_ctrl_wheel_in_plot_uses_x_only_fine_zoom(shown_plot, qapp):
    """绘图区内 Ctrl 走 X-only 12%/齿，不再委托 pyqtgraph 双轴缩放。"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    vb.setYRange(-5, 105, padding=0)
    qapp.processEvents()
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    pos = QPoint(400, 300)
    center = _zoom_center_mapping(pw, pos)
    factor = 1 / 1.12

    pw.wheelEvent(_wheel_event(pw, pos, 120, Qt.KeyboardModifier.ControlModifier))

    assert vb.viewRange()[0] == pytest.approx(
        [
            center - (center - before_x[0]) * factor,
            center + (before_x[1] - center) * factor,
        ],
        abs=1e-9,
    )
    assert vb.viewRange()[1] == before_y


def test_shift_wheel_in_plot_matches_unmodified_x_zoom(shown_plot, qapp):
    """绘图区内 Shift 与无修饰同路径：整齿仍 0.7，且不破坏 Y autoRange。"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    vb.setYRange(-5, 105, padding=0)
    vb.enableAutoRange(axis=vb.YAxis, enable=True)
    qapp.processEvents()
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    pos = QPoint(400, 300)
    center = _zoom_center_mapping(pw, pos)
    factor = 1 - FACTOR_SCROLL_ZOOM
    expected_x = [
        center - (center - before_x[0]) * factor,
        center + (before_x[1] - center) * factor,
    ]

    pw.wheelEvent(_wheel_event(pw, pos, 120, Qt.KeyboardModifier.ShiftModifier))

    assert vb.viewRange()[0] == pytest.approx(expected_x, rel=1e-6)
    assert vb.viewRange()[1] == before_y
    assert bool(vb.state["autoRange"][1]) is True
    assert vb.scroll_scan_active is False


def test_five_ctrl_notches_preserve_y_autorange(shown_plot, qapp):
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    vb.setYRange(-5, 105, padding=0)
    vb.enableAutoRange(axis=vb.YAxis, enable=True)
    qapp.processEvents()
    width_before = vb.viewRange()[0][1] - vb.viewRange()[0][0]
    y_before = list(vb.viewRange()[1])

    for _ in range(5):
        pw.wheelEvent(
            _wheel_event(pw, QPoint(400, 300), 120, Qt.KeyboardModifier.ControlModifier)
        )

    width_after = vb.viewRange()[0][1] - vb.viewRange()[0][0]
    assert width_after == pytest.approx(width_before / 1.12**5, rel=1e-9)
    assert width_before / width_after <= 2.1
    assert vb.viewRange()[1] == y_before
    assert bool(vb.state["autoRange"][1]) is True


def test_ctrl_subnotches_use_continuous_zoom(shown_plot, monkeypatch):
    pw = shown_plot
    assert pw.plot_variable("a")
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor) or original(factor, center),
    )
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    pos = QPoint(400, 300)

    pw.wheelEvent(_wheel_event(pw, pos, 3, Qt.KeyboardModifier.ControlModifier))
    now[0] = 5
    pw.wheelEvent(_wheel_event(pw, pos, 3, Qt.KeyboardModifier.ControlModifier))
    assert calls == []
    now[0] = 40
    pw.wheelEvent(_wheel_event(pw, pos, 3, Qt.KeyboardModifier.ControlModifier))

    assert calls == [
        pytest.approx(math.exp(-math.log(2) * 9 / TRACKPAD_ZOOM_UNITS_PER_2X))
    ]


def test_ctrl_horizontal_scroll_is_ignored(shown_plot, monkeypatch):
    pw = shown_plot
    calls = []
    monkeypatch.setattr(pw._axis_manager, "pan_x", calls.append)
    monkeypatch.setattr(pw._axis_manager, "zoom_x", lambda *_: calls.append("zoom"))
    ev = _wheel_event(
        pw, QPoint(400, 300), 0, Qt.KeyboardModifier.ControlModifier, delta_x=80
    )

    pw.wheelEvent(ev)

    assert ev.isAccepted()
    assert calls == []
    assert not pw._scroll_apply_timer.isActive()


# ---------- macOS 原生捏合 ----------


@pytest.mark.parametrize("value", [0.1, -0.1])
def test_native_pinch_zooms_x_at_gesture_position(shown_plot, value):
    """双指张开（value>0）收缩 X 跨度，反向操作则扩展。"""
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    vb.setYRange(-5, 105, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    pos = QPoint(400, 300)
    center = _zoom_center_mapping(pw, pos)
    factor = 1.0 / (1.0 + value)

    ev = _native_gesture_event(pw, pos, value)

    assert pw.event(ev) is True
    assert ev.isAccepted()
    assert vb.viewRange()[0] == pytest.approx(
        [
            center - (center - before_x[0]) * factor,
            center + (before_x[1] - center) * factor,
        ],
        abs=1e-9,
    )
    assert vb.viewRange()[1] == before_y


def test_native_pinch_received_by_viewport_is_consumed(shown_plot, qapp):
    """真实 macOS 事件常落在 viewport，事件过滤器必须接住并完成缩放。"""
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    QApplication.processEvents()
    width_before = vb.viewRange()[0][1] - vb.viewRange()[0][0]
    pos = QPoint(400, 300)
    ev = _native_gesture_event(pw.viewport(), pos, 0.05)

    QApplication.sendEvent(pw.viewport(), ev)
    qapp.processEvents()

    assert ev.isAccepted()
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] == pytest.approx(
        width_before / 1.05, rel=1e-6
    )


def test_native_pinch_over_legend_does_not_zoom_plot(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    proxy = pw._legend_proxy
    pos = pw.mapFromScene(proxy.sceneBoundingRect().center())

    ev = _native_gesture_event(pw, pos, 0.1)

    assert pw.event(ev) is False
    assert vb.viewRange()[0] == before_x


def test_native_pinch_respects_x_lock(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw._x_mouse_locked = True

    ev = _native_gesture_event(pw, QPoint(400, 300), 0.1)

    assert pw.event(ev) is True
    assert vb.viewRange()[0] == before_x


def test_native_gesture_begin_discards_pending_wheel_zoom(shown_plot, monkeypatch):
    pw = shown_plot
    calls = []
    monkeypatch.setattr(pw._axis_manager, "zoom_x", lambda *args: calls.append(args))
    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 1))
    assert pw._scroll_apply_timer.isActive()

    begin = _native_gesture_event(
        pw,
        QPoint(400, 300),
        0.0,
        Qt.NativeGestureType.BeginNativeGesture,
    )

    assert pw.event(begin) is True
    assert not pw._scroll_apply_timer.isActive()
    pw._flush_trackpad_scroll()
    assert calls == []


def test_modifier_change_flushes_pending_scroll_before_reset(shown_plot, monkeypatch):
    pw = shown_plot
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor) or original(factor, center),
    )
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    pos = QPoint(400, 300)

    pw.wheelEvent(_trackpad_event(pw, pos, 1))
    assert calls == []
    now[0] = 5
    pw.wheelEvent(_wheel_event(pw, pos, 120, Qt.KeyboardModifier.ControlModifier))

    assert calls == [
        pytest.approx(math.exp(-math.log(2) / TRACKPAD_ZOOM_UNITS_PER_2X)),
        pytest.approx(1 / 1.12),
    ]
    assert not pw._scroll_apply_timer.isActive()
    assert pw._trackpad_scroll.mode == "unknown"
    now[0] = 50
    pw._flush_trackpad_scroll()
    assert len(calls) == 2


@pytest.mark.parametrize(
    "modifiers",
    [Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier],
)
@pytest.mark.parametrize(
    "buttons",
    [Qt.MouseButton.NoButton, Qt.MouseButton.MiddleButton],
)
def test_modified_wheel_on_y_axis_delegates_and_keeps_x_unchanged(
    shown_plot, qapp, monkeypatch, modifiers, buttons
):
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    vb.setYRange(-5, 105, padding=0)
    qapp.processEvents()
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    delegated = []
    monkeypatch.setattr(
        pg.GraphicsLayoutWidget,
        "wheelEvent",
        lambda _self, ev: delegated.append(ev) or ev.accept(),
    )
    zoom_calls = []
    monkeypatch.setattr(pw._axis_manager, "zoom_x", lambda *args: zoom_calls.append(args))
    axis_calls = []
    original_wheel = vb.wheelEvent

    def record_axis_wheel(event, axis=None):
        axis_calls.append((axis, event.delta()))
        return original_wheel(event, axis=axis)

    monkeypatch.setattr(vb, "wheelEvent", record_axis_wheel)
    rect = vb.sceneBoundingRect()
    pos = pw.mapFromScene(QPointF(rect.left() - 20, rect.center().y()))
    assert not rect.contains(pw.mapToScene(pos))

    pw.wheelEvent(_wheel_event(pw, pos, 120, modifiers, buttons=buttons))

    assert len(delegated) == 1
    assert zoom_calls == []

    axis_event = QGraphicsSceneWheelEvent(QEvent.Type.GraphicsSceneWheel)
    axis_pos = pw.axis_y.mapRectToScene(pw.axis_y.geometry()).center()
    axis_event.setPos(axis_pos)
    axis_event.setScenePos(axis_pos)
    axis_event.setScreenPos(axis_pos.toPoint())
    axis_event.setDelta(120)
    axis_event.setOrientation(Qt.Orientation.Vertical)
    axis_event.setButtons(buttons)
    axis_event.setModifiers(modifiers)
    assert pw.axis_y.linkedView() is vb
    pw.axis_y.wheelEvent(axis_event)
    qapp.processEvents()

    assert axis_calls == [(1, 120)]
    assert vb.viewRange()[0] == before_x
    assert vb.viewRange()[1] != before_y


def test_unmodified_horizontal_scroll_on_axis_does_not_pan(shown_plot, monkeypatch):
    pw = shown_plot
    vb = pw.view_box
    before_x = list(vb.viewRange()[0])
    delegated = []
    monkeypatch.setattr(
        pg.GraphicsLayoutWidget,
        "wheelEvent",
        lambda _self, ev: delegated.append(ev) or ev.accept(),
    )
    pan_calls = []
    monkeypatch.setattr(
        pw._axis_manager, "pan_x", lambda fraction: pan_calls.append(fraction)
    )
    rect = vb.sceneBoundingRect()
    pos = pw.mapFromScene(QPointF(rect.left() - 20, rect.center().y()))
    assert not rect.contains(pw.mapToScene(pos))

    pw.wheelEvent(_wheel_event(pw, pos, 0, delta_x=32))

    assert len(delegated) == 1
    assert pan_calls == []
    assert vb.viewRange()[0] == before_x
    assert pw._trackpad_scroll.flush(16) is None


def test_trackpad_subnotches_merge_before_zoom(shown_plot, qapp, monkeypatch):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    qapp.processEvents()
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append((factor, center)) or original(factor, center),
    )
    pos = QPoint(400, 300)

    pw.wheelEvent(_trackpad_event(pw, pos, 3))
    now[0] = 5
    pw.wheelEvent(_trackpad_event(pw, pos, 3))
    assert calls == []

    now[0] = 40
    pw.wheelEvent(_trackpad_event(pw, pos, 3))
    assert len(calls) == 1
    assert calls[0][0] == pytest.approx(
        math.exp(-math.log(2) * 9 / TRACKPAD_ZOOM_UNITS_PER_2X)
    )


def test_trackpad_tail_flush_uses_single_shot_timer(shown_plot, qtbot, monkeypatch):
    pw = shown_plot
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor) or original(factor, center),
    )

    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    assert pw._scroll_apply_timer.isActive()
    qtbot.waitUntil(lambda: bool(calls), timeout=500)

    assert len(calls) == 1
    assert calls[0] == pytest.approx(
        math.exp(-math.log(2) * 4 / TRACKPAD_ZOOM_UNITS_PER_2X)
    )
    assert not pw._scroll_apply_timer.isActive()


def test_trackpad_timer_is_not_restarted_by_each_event(shown_plot, monkeypatch):
    pw = shown_plot
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    starts = []
    original = pw._scroll_apply_timer.start

    def start(interval):
        starts.append(interval)
        return original(interval)

    monkeypatch.setattr(pw._scroll_apply_timer, "start", start)
    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    now[0] = 5
    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))

    assert starts == [16]
    assert pw._scroll_apply_timer.isActive()


@pytest.mark.parametrize(
    "platform,phase,delta,expected",
    [
        ("darwin", Qt.ScrollPhase.NoScrollPhase, 26, "mouse"),
        ("darwin", Qt.ScrollPhase.NoScrollPhase, 120, "mouse"),
        ("win32", Qt.ScrollPhase.NoScrollPhase, 26, "trackpad"),
        ("win32", Qt.ScrollPhase.NoScrollPhase, 120, "mouse"),
        ("linux", Qt.ScrollPhase.NoScrollPhase, 26, "trackpad"),
        ("linux", Qt.ScrollPhase.NoScrollPhase, 120, "mouse"),
        ("darwin", Qt.ScrollPhase.ScrollUpdate, 26, "trackpad"),
        ("win32", Qt.ScrollPhase.ScrollUpdate, 26, "trackpad"),
    ],
)
def test_wheel_input_kind_matrix(
    shown_plot, monkeypatch, platform, phase, delta, expected
):
    monkeypatch.setattr(sys, "platform", platform)

    assert shown_plot._wheel_input_kind(phase, delta) == expected


def test_windows_no_phase_subnotch_uses_bounded_continuous(
    shown_plot, monkeypatch
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "win32")
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor) or original(factor, center),
    )

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 4))
    now[0] = 20
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 20))

    assert len(calls) == 1
    assert calls[0] == pytest.approx(TRACKPAD_ZOOM_MAX_RATE**-0.02)
    assert calls[0] != pytest.approx(0.7)


def test_mouse_notches_keep_original_factor_at_high_rate(shown_plot, monkeypatch):
    pw = shown_plot
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 120))
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 120))

    assert calls == [0.7, 0.7]
    assert pw._trackpad_scroll.mode == "mouse"


@pytest.mark.parametrize(
    "delta,factor",
    [(26, 0.7), (120, 0.7), (-26, 1.3), (-120, 1.3)],
)
def test_middle_wheel_restores_original_factor(shown_plot, qapp, monkeypatch, delta, factor):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    qapp.processEvents()
    before = vb.viewRange()[0]
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda value, center: calls.append(value) or original(value, center),
    )

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            delta,
            buttons=Qt.MouseButton.MiddleButton,
        )
    )

    after = vb.viewRange()[0]
    assert calls == [pytest.approx(factor)]
    assert after[1] - after[0] == pytest.approx(
        (before[1] - before[0]) * factor, rel=1e-6
    )
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


@pytest.mark.parametrize(
    "buttons",
    [Qt.MouseButton.NoButton, Qt.MouseButton.MiddleButton],
)
def test_mac_subnotches_keep_original_factor_regardless_of_buttons(
    shown_plot, monkeypatch, buttons
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    for _ in range(10):
        pw.wheelEvent(
            _wheel_event(
                pw,
                QPoint(400, 300),
                26,
                buttons=buttons,
            )
        )

    assert calls == [0.7] * 10
    assert not pw._scroll_apply_timer.isActive()


def test_windows_no_phase_notch_uses_mouse_factor(shown_plot, monkeypatch):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 120))

    assert calls == [pytest.approx(0.7)]
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


def test_windows_subnotch_to_notch_flushes_tail_then_uses_mouse_factor(
    shown_plot, monkeypatch
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "win32")
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor) or original(factor, center),
    )

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 4))
    now[0] = 16
    pw.wheelEvent(_wheel_event(pw, QPoint(600, 300), 120))

    assert calls == [
        pytest.approx(math.exp(-math.log(2) * 4 / TRACKPAD_ZOOM_UNITS_PER_2X)),
        pytest.approx(0.7),
    ]
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


def test_scroll_phase_wins_over_middle_button(shown_plot, monkeypatch):
    pw = shown_plot
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(
        _trackpad_event(
            pw,
            QPoint(400, 300),
            26,
            buttons=Qt.MouseButton.MiddleButton,
        )
    )
    assert calls == []
    now[0] = 16
    pw._flush_trackpad_scroll()

    assert calls == [pytest.approx(TRACKPAD_ZOOM_MAX_RATE**-0.016)]
    assert calls[0] != pytest.approx(0.7)
    assert pw._trackpad_scroll.mode == "trackpad"


def test_mac_no_phase_subnotch_restores_mouse_factor(
    shown_plot, monkeypatch
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 26))

    assert calls == [pytest.approx(0.7)]
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


def test_middle_horizontal_wheel_pans_after_leaving_mouse_mode(shown_plot, monkeypatch):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    zoom_calls = []
    pan_calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: zoom_calls.append(factor),
    )
    monkeypatch.setattr(
        pw._axis_manager,
        "pan_x",
        lambda fraction: pan_calls.append(fraction),
    )
    middle = Qt.MouseButton.MiddleButton

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 26, buttons=middle))
    assert zoom_calls == [0.7]
    zoom_calls.clear()
    now[0] = 5
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 0, delta_x=32, buttons=middle))
    now[0] = 21
    pw._flush_trackpad_scroll()

    assert zoom_calls == []
    assert len(pan_calls) == 1
    assert pan_calls[0] == pytest.approx(TRACKPAD_PAN_DIRECTION * 3.0 * 0.016)
    assert pw._trackpad_scroll.mode == "trackpad"


@pytest.mark.parametrize("delta,factor", [(26, 0.7), (-26, 1.3)])
def test_middle_diagonal_wheel_zooms_once_without_pan(
    shown_plot, monkeypatch, delta, factor
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    zoom_calls = []
    pan_calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda value, center: zoom_calls.append(value),
    )
    monkeypatch.setattr(
        pw._axis_manager,
        "pan_x",
        lambda fraction: pan_calls.append(fraction),
    )

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            delta,
            delta_x=40,
            buttons=Qt.MouseButton.MiddleButton,
        )
    )

    assert zoom_calls == [pytest.approx(factor)]
    assert pan_calls == []
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


@pytest.mark.parametrize("delta,expected", [(3, "continuous"), (120, "notch")])
def test_ctrl_middle_wheel_keeps_fine_zoom(shown_plot, monkeypatch, delta, expected):
    pw = shown_plot
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            delta,
            Qt.KeyboardModifier.ControlModifier,
            buttons=Qt.MouseButton.MiddleButton,
        )
    )
    if expected == "continuous":
        assert calls == []
        now[0] = 20
        pw._flush_trackpad_scroll()
        expected_factor = math.exp(-math.log(2) * 3 / TRACKPAD_ZOOM_UNITS_PER_2X)
    else:
        expected_factor = 1 / 1.12

    assert calls == [pytest.approx(expected_factor)]
    assert calls[0] != pytest.approx(0.7)


def test_switch_from_trackpad_to_mouse_flushes_old_center_then_remaps_new_center(
    shown_plot, monkeypatch
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(1, 99, padding=0)
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    expected_new_center = []
    original = pw._axis_manager.zoom_x
    old_pos = QPoint(200, 300)
    new_pos = QPoint(600, 300)
    old_center = _zoom_center_mapping(pw, old_pos)
    new_scene_pos = pw.mapToScene(new_pos)

    def record_zoom(factor, center):
        if len(calls) == 1:
            expected_new_center.append(vb.mapSceneToView(new_scene_pos).x())
        calls.append((factor, center))
        return original(factor, center)

    monkeypatch.setattr(pw._axis_manager, "zoom_x", record_zoom)

    pw.wheelEvent(_trackpad_event(pw, old_pos, 4))
    now[0] = 16
    pw.wheelEvent(
        _wheel_event(pw, new_pos, 26, buttons=Qt.MouseButton.MiddleButton)
    )

    assert len(calls) == 2
    assert calls[0][0] == pytest.approx(
        math.exp(-math.log(2) * 4 / TRACKPAD_ZOOM_UNITS_PER_2X)
    )
    assert calls[0][1] == pytest.approx(old_center, rel=1e-6)
    assert calls[1][0] == pytest.approx(0.7)
    assert calls[1][1] == pytest.approx(expected_new_center[0], rel=1e-6)
    assert calls[0][1] != pytest.approx(calls[1][1], rel=1e-6)
    assert not pw._scroll_apply_timer.isActive()


def test_mouse_subnotches_ignore_button_state(shown_plot, monkeypatch):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(
        _wheel_event(pw, QPoint(400, 300), 26, buttons=Qt.MouseButton.MiddleButton)
    )
    now[0] = 5
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 4))

    assert calls == [pytest.approx(0.7), pytest.approx(0.7)]
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


def test_zero_delta_event_keeps_pending_trackpad_tail(shown_plot, monkeypatch):
    pw = shown_plot
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    pw.wheelEvent(
        _wheel_event(pw, QPoint(600, 300), 0, buttons=Qt.MouseButton.MiddleButton)
    )
    assert calls == []
    assert pw._explicit_wheel_kind == "trackpad"
    assert pw._scroll_apply_timer.isActive()
    now[0] = 20
    pw._flush_trackpad_scroll()

    assert calls == [
        pytest.approx(math.exp(-math.log(2) * 4 / TRACKPAD_ZOOM_UNITS_PER_2X))
    ]


def test_reset_clears_pending_trackpad_before_next_mouse_event(
    shown_plot, monkeypatch
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    assert pw._explicit_wheel_kind == "trackpad"
    pw._reset_trackpad_scroll()
    assert pw._explicit_wheel_kind is None
    now[0] = 5
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 26))
    now[0] = 21
    pw._flush_trackpad_scroll()

    assert calls == [pytest.approx(0.7)]
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


def test_idle_trackpad_tail_is_flushed_before_mouse_event(
    shown_plot, monkeypatch
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    assert pw._explicit_wheel_kind == "trackpad"
    now[0] = 300
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 26))

    assert calls == [
        pytest.approx(math.exp(-math.log(2) * 4 / TRACKPAD_ZOOM_UNITS_PER_2X)),
        pytest.approx(0.7),
    ]
    assert pw._trackpad_scroll.mode == "mouse"
    assert not pw._scroll_apply_timer.isActive()


def test_middle_wheel_is_noop_when_x_locked(shown_plot, monkeypatch):
    pw = shown_plot
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )
    pw._x_mouse_locked = True

    pw.wheelEvent(
        _wheel_event(pw, QPoint(400, 300), 26, buttons=Qt.MouseButton.MiddleButton)
    )

    assert calls == []
    assert pw._trackpad_scroll.mode == "unknown"
    assert pw._explicit_wheel_kind is None
    assert not pw._scroll_apply_timer.isActive()


@pytest.mark.parametrize(
    "flag",
    ["_is_updating_data", "_is_being_destroyed", "_x_mouse_locked"],
)
def test_trackpad_scroll_resets_when_input_is_blocked(shown_plot, monkeypatch, flag):
    pw = shown_plot
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])
    setattr(pw, flag, True)
    calls = []
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda factor, center: calls.append(factor),
    )

    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    assert calls == []
    assert not pw._scroll_apply_timer.isActive()
    assert pw._trackpad_scroll.flush(16) is None

    setattr(pw, flag, False)
    now[0] = 20
    pw.wheelEvent(_trackpad_event(pw, QPoint(400, 300), 4))
    now[0] = 36
    pw._flush_trackpad_scroll()

    assert len(calls) == 1
    assert calls[0] == pytest.approx(
        math.exp(-math.log(2) * 4 / TRACKPAD_ZOOM_UNITS_PER_2X)
    )


def test_trackpad_horizontal_scroll_pans_without_zoom_or_y_change(
    shown_plot, qapp, monkeypatch
):
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    vb.setYRange(-5, 105, padding=0)
    vb.enableAutoRange(axis=vb.YAxis, enable=True)
    qapp.processEvents()
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 0, delta_x=32))
    now[0] = 40
    pw._flush_trackpad_scroll()

    distance = (
        (before_x[1] - before_x[0])
        * 32
        / TRACKPAD_PAN_UNITS_PER_SCREEN
        * TRACKPAD_PAN_DIRECTION
    )
    assert vb.viewRange()[0] == pytest.approx(
        [before_x[0] + distance, before_x[1] + distance], abs=1e-9
    )
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] == pytest.approx(
        before_x[1] - before_x[0], abs=1e-9
    )
    assert vb.viewRange()[1] == before_y
    assert bool(vb.state["autoRange"][1]) is True


@pytest.mark.parametrize("arrange", ["row", "col"])
def test_trackpad_horizontal_scroll_uses_local_span_and_writes_xlink_source(
    qapp, zoom_group, monkeypatch, arrange
):
    _host, (master, child) = zoom_group(arrange, 2, left_margin=80)
    child_before = list(child.view_box.viewRange()[0])
    master_before = list(master.view_box.viewRange()[0])
    local_width = child_before[1] - child_before[0]
    now = [0.0]
    monkeypatch.setattr(child, "_scroll_now", lambda: now[0])
    local = QPoint(int(child.width() * 0.4), int(child.height() * 0.5))

    child.wheelEvent(_wheel_event(child, local, 0, delta_x=32))
    now[0] = 40
    child._flush_trackpad_scroll()
    qapp.processEvents()

    distance = local_width * 32 / TRACKPAD_PAN_UNITS_PER_SCREEN * TRACKPAD_PAN_DIRECTION
    assert child.view_box.viewRange()[0] == pytest.approx(
        [child_before[0] + distance, child_before[1] + distance], abs=1e-6
    )
    assert master.view_box.viewRange()[0] == pytest.approx(
        [master_before[0] + distance, master_before[1] + distance], abs=1e-6
    )
    assert child.view_box.linkedView(0) is master.view_box


def test_trackpad_horizontal_scroll_is_noop_when_x_locked(shown_plot, monkeypatch):
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    before_x = list(vb.viewRange()[0])
    pw._x_mouse_locked = True
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])

    pw._axis_manager.pan_x(0.25)
    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 0, delta_x=200))
    now[0] = 16
    pw._flush_trackpad_scroll()

    assert vb.viewRange()[0] == before_x
    assert not pw._scroll_apply_timer.isActive()
    assert pw._trackpad_scroll.flush(32) is None


@pytest.mark.parametrize("dy", [0, 20])
@pytest.mark.parametrize("dx", [200.0, -200.0])
@pytest.mark.parametrize(
    "buttons",
    [Qt.MouseButton.NoButton, Qt.MouseButton.MiddleButton],
)
def test_shift_horizontal_scroll_brushes_from_cursor_and_commits(
    shown_plot, dx, dy, buttons
):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    vb.setYRange(-5, 105, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    pos = QPoint(400, 300)
    anchor = _zoom_center_mapping(pw, pos)
    target = anchor + dx / TRACKPAD_SCAN_UNITS_PER_SCREEN * (before_x[1] - before_x[0])

    pw.wheelEvent(
        _wheel_event(
            pw,
            pos,
            dy,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=int(dx),
            buttons=buttons,
        )
    )

    assert vb.scroll_scan_active is True
    assert vb._scan_band is not None
    assert vb.viewRange()[0] == before_x
    assert pw.viewport().cursor().shape() == Qt.CursorShape.CrossCursor

    vb._finish_scroll_scan()

    assert vb.viewRange()[0] == pytest.approx(sorted([anchor, target]), abs=1e-9)
    assert vb.viewRange()[1] == before_y
    assert vb.scroll_scan_active is False
    assert vb._scan_band is None
    assert vb._scan_filter_view is None
    assert pw.viewport().testAttribute(Qt.WidgetAttribute.WA_SetCursor) is False


def test_shift_horizontal_scroll_commits_after_idle(shown_plot, qtbot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    anchor = _zoom_center_mapping(pw, QPoint(400, 300))

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )
    qtbot.waitUntil(lambda: not vb.scroll_scan_active, timeout=1000)

    assert vb.viewRange()[0] == pytest.approx(
        [anchor, anchor + 200 / TRACKPAD_SCAN_UNITS_PER_SCREEN * 100]
    )


def test_shift_horizontal_scroll_phase_end_commits_after_shift_release(shown_plot):
    """ScrollEnd 即使已松开 Shift 也应提交，且无需等待静默超时。"""
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pos = QPoint(400, 300)
    anchor = _zoom_center_mapping(pw, pos)
    target = anchor + 200 / TRACKPAD_SCAN_UNITS_PER_SCREEN * (before_x[1] - before_x[0])

    update = _wheel_event(
        pw,
        pos,
        20,
        Qt.KeyboardModifier.ShiftModifier,
        delta_x=200,
        phase=Qt.ScrollPhase.ScrollUpdate,
    )
    pw.wheelEvent(update)
    assert update.isAccepted()
    assert vb.scroll_scan_active is True
    assert vb.viewRange()[0] == before_x

    end = _wheel_event(
        pw,
        pos,
        0,
        Qt.KeyboardModifier.NoModifier,
        phase=Qt.ScrollPhase.ScrollEnd,
    )
    pw.wheelEvent(end)

    assert end.isAccepted()
    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0] == pytest.approx(sorted([anchor, target]), abs=1e-9)


def test_shift_vertical_scroll_keeps_direct_zoom_path(shown_plot):
    """Shift+竖滑按主轴进入缩放，不应因少量横向漂移启动刷选。"""
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    vb.setYRange(-5, 105, padding=0)
    QApplication.processEvents()
    width_before = vb.viewRange()[0][1] - vb.viewRange()[0][0]
    before_y = list(vb.viewRange()[1])

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            200,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=20,
            phase=Qt.ScrollPhase.ScrollUpdate,
        )
    )
    pw._flush_trackpad_scroll()

    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] < width_before
    assert vb.viewRange()[1] == before_y


@pytest.mark.parametrize("delta,factor", [(26, 0.7), (-26, 1.3)])
def test_shift_middle_vertical_scroll_keeps_original_factor(
    shown_plot, monkeypatch, delta, factor
):
    pw = shown_plot
    monkeypatch.setattr(sys, "platform", "darwin")
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    before_width = vb.viewRange()[0][1] - vb.viewRange()[0][0]
    calls = []
    original = pw._axis_manager.zoom_x
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda value, center: calls.append(value) or original(value, center),
    )

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            delta,
            Qt.KeyboardModifier.ShiftModifier,
            buttons=Qt.MouseButton.MiddleButton,
        )
    )

    assert calls == [pytest.approx(factor)]
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] == pytest.approx(
        before_width * factor, rel=1e-6
    )
    assert vb.scroll_scan_active is False
    assert not pw._scroll_apply_timer.isActive()


def test_shift_horizontal_short_brush_does_not_scan(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=1,
        )
    )
    vb._finish_scroll_scan()

    assert vb.viewRange()[0] == before_x
    assert vb._scan_band is None
    assert vb.scroll_scan_active is False


def test_escape_cancels_shift_horizontal_brush(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )

    QApplication.sendEvent(
        pw,
        QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier,
        ),
    )
    QApplication.processEvents()

    assert vb.viewRange()[0] == before_x
    assert vb.scroll_scan_active is False
    assert vb._scan_band is None
    assert vb._scan_filter_view is None


def test_modifier_change_cancels_pending_shift_brush(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )

    pw._sync_scroll_modifiers(Qt.KeyboardModifier.NoModifier)

    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0] == before_x
    assert vb._scan_band is None


def test_vertical_scroll_cancels_brush_without_double_apply(shown_plot, monkeypatch):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    actions = []
    monkeypatch.setattr(
        pw,
        "set_xrange_with_link_handling",
        lambda xmin, xmax, *args, **kwargs: actions.append("scan"),
    )
    monkeypatch.setattr(
        pw._axis_manager,
        "zoom_x",
        lambda *args, **kwargs: actions.append("zoom"),
    )
    pos = QPoint(400, 300)
    pw.wheelEvent(
        _wheel_event(pw, pos, 0, Qt.KeyboardModifier.ShiftModifier, delta_x=200)
    )

    pw.wheelEvent(_wheel_event(pw, pos, 120, Qt.KeyboardModifier.ShiftModifier))
    pw._flush_trackpad_scroll()

    assert vb.scroll_scan_active is False
    assert vb._scan_band is None
    assert actions == ["zoom"]


def test_trackpad_reset_cancels_pending_shift_brush(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )

    pw._reset_trackpad_scroll()

    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0] == before_x
    assert vb._scan_band is None


def test_destroy_cancels_pending_shift_brush(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )

    pw.mark_being_destroyed()

    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0] == before_x
    assert vb._scan_band is None


def test_shift_horizontal_brush_is_noop_when_x_locked(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw._x_mouse_locked = True

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )

    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0] == before_x
    assert vb._scan_band is None


def test_shift_horizontal_brush_is_noop_during_data_update(shown_plot):
    pw = shown_plot
    vb = pw.view_box
    vb.setXRange(0, 100, padding=0)
    QApplication.processEvents()
    before_x = list(vb.viewRange()[0])
    pw._is_updating_data = True

    pw.wheelEvent(
        _wheel_event(
            pw,
            QPoint(400, 300),
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )
    pw._is_updating_data = False
    QApplication.processEvents()

    assert vb.scroll_scan_active is False
    assert vb.viewRange()[0] == before_x
    assert vb._scan_band is None
    assert vb._scroll_scan_timer.isActive() is False


def test_shift_horizontal_brush_writes_xlink_source(qapp, zoom_group):
    _host, (master, child) = zoom_group("row", 2, left_margin=80)
    child_before = list(child.view_box.viewRange()[0])
    master_before = list(master.view_box.viewRange()[0])
    local = QPoint(int(child.width() * 0.4), int(child.height() * 0.5))
    anchor = _zoom_center_mapping(child, local)
    target = anchor + 200 / TRACKPAD_SCAN_UNITS_PER_SCREEN * (
        child_before[1] - child_before[0]
    )

    child.wheelEvent(
        _wheel_event(
            child,
            local,
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )
    child.view_box._finish_scroll_scan()
    qapp.processEvents()

    expected = sorted([anchor, target])
    assert child.view_box.viewRange()[0] == pytest.approx(expected, abs=1e-6)
    assert master.view_box.viewRange()[0] == pytest.approx(expected, abs=1e-6)


def test_shift_horizontal_brush_keeps_selected_range_on_unequal_width_stack(
    qapp, zoom_group
):
    """同列错位 XLink：刷选端点必须先换算到源视图，再写整组范围。"""
    _host, (master, child) = zoom_group("col", 2, left_margin=80)
    assert child.view_box.viewRange()[0] != pytest.approx(
        master.view_box.viewRange()[0], abs=1e-3
    ), "宿主未造出不等宽的像素对齐态，用例失去意义"
    child_before = list(child.view_box.viewRange()[0])
    master_before = list(master.view_box.viewRange()[0])
    local = QPoint(int(child.width() * 0.4), int(child.height() * 0.5))
    anchor = _zoom_center_mapping(child, local)
    target = anchor + 200 / TRACKPAD_SCAN_UNITS_PER_SCREEN * (
        child_before[1] - child_before[0]
    )

    child.wheelEvent(
        _wheel_event(
            child,
            local,
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )
    child.view_box._finish_scroll_scan()
    qapp.processEvents()

    assert child.view_box.viewRange()[0] == pytest.approx(
        sorted([anchor, target]), abs=1e-6
    )
    assert master.view_box.viewRange()[0] != pytest.approx(master_before, abs=1e-6)


def test_shift_horizontal_brush_replicates_range_when_xlink_views_do_not_overlap(
    qapp, zoom_group
):
    """跨列低重叠时即使范围暂时不一致，也必须整段复制而非按列距反推。"""
    _host, (master, child) = zoom_group("row", 2)
    child.view_box.blockLink(True)
    master.view_box.setXRange(20, 30, padding=0)
    child.view_box.blockLink(False)
    qapp.processEvents()
    assert child.view_box.viewRange()[0] != pytest.approx(
        master.view_box.viewRange()[0], abs=1e-3
    )
    local = QPoint(int(child.width() * 0.4), int(child.height() * 0.5))
    anchor = _zoom_center_mapping(child, local)
    target = anchor + 200 / TRACKPAD_SCAN_UNITS_PER_SCREEN * 99

    child.wheelEvent(
        _wheel_event(
            child,
            local,
            0,
            Qt.KeyboardModifier.ShiftModifier,
            delta_x=200,
        )
    )
    child.view_box._finish_scroll_scan()
    qapp.processEvents()

    expected = sorted([anchor, target])
    assert child.view_box.viewRange()[0] == pytest.approx(expected, abs=1e-6)
    assert master.view_box.viewRange()[0] == pytest.approx(expected, abs=1e-6)


def test_trackpad_axes_accumulate_and_apply_in_same_flush(shown_plot, monkeypatch):
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(10, 90, padding=0)
    vb.setYRange(-5, 105, padding=0)
    before_x = list(vb.viewRange()[0])
    before_y = list(vb.viewRange()[1])
    pos = QPoint(400, 300)
    center = _zoom_center_mapping(pw, pos)
    factor = math.exp(-math.log(2) * 8 / TRACKPAD_ZOOM_UNITS_PER_2X)
    zoomed_width = (before_x[1] - before_x[0]) * factor
    expected_left = center - (center - before_x[0]) * factor
    distance = (
        zoomed_width * 16 / TRACKPAD_PAN_UNITS_PER_SCREEN * TRACKPAD_PAN_DIRECTION
    )
    now = [0.0]
    monkeypatch.setattr(pw, "_scroll_now", lambda: now[0])

    pw.wheelEvent(_trackpad_event(pw, pos, 8, delta_x=16))
    now[0] = 40
    pw._flush_trackpad_scroll()

    assert vb.viewRange()[0] == pytest.approx(
        [expected_left + distance, expected_left + zoomed_width + distance],
        abs=1e-9,
    )
    assert vb.viewRange()[1] == before_y


@pytest.mark.parametrize(
    "modifiers",
    [Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier],
)
@pytest.mark.parametrize(
    "buttons",
    [Qt.MouseButton.NoButton, Qt.MouseButton.MiddleButton],
)
def test_legend_horizontal_scroll_is_swallowed(
    shown_plot, monkeypatch, modifiers, buttons
):
    pw = shown_plot
    assert pw.plot_variable("a")
    proxy = pw._legend_proxy
    assert proxy is not None
    calls = []
    monkeypatch.setattr(pw._axis_manager, "pan_x", calls.append)
    monkeypatch.setattr(pw._axis_manager, "zoom_x", lambda *_: calls.append("zoom"))
    pos = pw.mapFromScene(proxy.sceneBoundingRect().center())

    pw.wheelEvent(
        _wheel_event(pw, pos, 0, modifiers, delta_x=80, buttons=buttons)
    )

    assert calls == []
    assert not pw._scroll_apply_timer.isActive()
    assert pw.view_box.scroll_scan_active is False


def test_wheel_zoom_preserves_y_range(shown_plot, qapp):
    """滚轮仅缩放 X 轴：Y 范围不受影响"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(1, 100, padding=0)
    vb.setYRange(-10, 120, padding=0)
    qapp.processEvents()
    y_before = vb.viewRange()[1]

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 120))

    assert vb.viewRange()[1] == list(y_before)


def test_wheel_zoom_keeps_y_autorange_enabled(shown_plot, qapp):
    """P0-1 防回归：Ctrl+Y 开启「Y 跟随可见段」后，滚轮缩放 X 轴
    不得静默关掉 Y 轴 autoRange（用户显式开启的交互模式必须存活）。"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.enableAutoRange(x=False)
    vb.setYRange(-10, 120, padding=0)
    pw.auto_y_in_x_range()
    qapp.processEvents()

    assert bool(vb.state["autoRange"][1]) is True

    pw.wheelEvent(_wheel_event(pw, QPoint(400, 300), 120))
    qapp.processEvents()

    assert bool(vb.state["autoRange"][1]) is True, "滚轮缩放静默废掉了 Y 轴 autoRange"
    # X 仍按 factor 缩放
    assert vb.viewRange()[0][1] - vb.viewRange()[0][0] < 99


# ---------- XLink 同步 ----------

def test_xlink_sync_on_wheel_zoom(plot_factory, qapp):
    """XLink：pw1 滚轮缩放后，联动子图 pw2 的 X 范围同步一致"""
    df = pd.DataFrame({"a": [float(i) for i in range(100)]})
    pw1 = plot_factory(df)
    pw2 = plot_factory(df)
    for pw in (pw1, pw2):
        pw.resize(800, 300)
        pw.show()
        assert pw.plot_variable("a")
        pw.view_box.setXRange(1, 100, padding=0)
    qapp.processEvents()

    # 生产中等价于 layout_manager 建立 XLink：后续子图链接到首个子图
    pw2.view_box.setXLink(pw1.view_box)

    pw1.wheelEvent(_wheel_event(pw1, QPoint(400, 150), 120))
    qapp.processEvents()

    x1 = pw1.view_box.viewRange()[0]
    x2 = pw2.view_box.viewRange()[0]
    assert x2[0] == pytest.approx(x1[0], abs=1e-6)
    assert x2[1] == pytest.approx(x1[1], abs=1e-6)
    # 确实发生了缩放（范围比初始 1..100 窄）
    assert x1[1] - x1[0] < 99


def _two_linked_plots(plot_factory, qapp):
    """首图 + 一个 XLink 子图，两者 X 范围一致 (1, 100)"""
    df = pd.DataFrame({"a": [float(i) for i in range(100)]})
    master = plot_factory(df)
    child = plot_factory(df)
    for pw in (master, child):
        pw.resize(800, 300)
        pw.show()
        assert pw.plot_variable("a")
        pw.view_box.setXRange(1, 100, padding=0)
    qapp.processEvents()
    child.view_box.setXLink(master.view_box)
    qapp.processEvents()
    return master, child


def test_wheel_zoom_on_linked_child_shrinks_group(plot_factory, qapp):
    """在 XLink 子图（第 2~N 个）上滚轮：整组 X 范围必须真的被缩放。

    AxisManager 若走 unlink→setXRange→relink，relink 末尾 pyqtgraph 会用源的
    range 回调 linkedViewChanged → 子图 setXRange，把刚写入的新范围按源的旧
    范围静默覆盖，用户看到的就是「滚轮没反应」。
    """
    master, child = _two_linked_plots(plot_factory, qapp)
    before = child.view_box.viewRange()[0]
    assert (before[0], before[1]) == pytest.approx((1, 100), abs=1e-6)

    child.wheelEvent(_wheel_event(child, QPoint(400, 150), 120))
    qapp.processEvents()

    after = child.view_box.viewRange()[0]
    assert after[1] - after[0] < before[1] - before[0], "子图滚轮被 XLink relink 快照回收"
    # 整组一致：子图缩放后与首图同源
    assert after[0] == pytest.approx(master.view_box.viewRange()[0][0], abs=1e-6)
    assert after[1] == pytest.approx(master.view_box.viewRange()[0][1], abs=1e-6)


def test_wheel_zoom_equivalent_on_master_and_child(plot_factory, qapp):
    """共享 X 轴的语义：在子图上滚轮应与在首图上滚轮得到同一结果"""
    master_a, child_a = _two_linked_plots(plot_factory, qapp)
    master_b, _child_b = _two_linked_plots(plot_factory, qapp)
    pos = QPoint(400, 150)

    child_a.wheelEvent(_wheel_event(child_a, pos, 120))
    master_b.wheelEvent(_wheel_event(master_b, pos, 120))
    qapp.processEvents()

    got = child_a.view_box.viewRange()[0]
    expected = master_b.view_box.viewRange()[0]
    assert got[0] == pytest.approx(expected[0], abs=1e-6)
    assert got[1] == pytest.approx(expected[1], abs=1e-6)


def test_wheel_zoom_on_linked_child_keeps_y_autorange(plot_factory, qapp):
    """滚轮委托给 XLink 源后，子图自己的「Y 跟随可见段」仍不得被废掉。

    子图滚轮会经 XLink 级联收到 linkedViewChanged → setXRange，此路径只关 X 轴
    autoRange；一旦有人改回 rect 形式的 setRange，Y autoRange 会整组被关掉。
    """
    master, child = _two_linked_plots(plot_factory, qapp)
    child.auto_y_in_x_range()
    qapp.processEvents()
    assert bool(child.view_box.state["autoRange"][1]) is True

    child.wheelEvent(_wheel_event(child, QPoint(400, 150), 120))
    qapp.processEvents()

    assert bool(child.view_box.state["autoRange"][1]) is True
    assert child.view_box.viewRange()[0][1] - child.view_box.viewRange()[0][0] < 99


def test_middle_wheel_on_linked_child_keeps_group_and_y_autorange(
    plot_factory, qapp, monkeypatch
):
    monkeypatch.setattr(sys, "platform", "darwin")
    master, child = _two_linked_plots(plot_factory, qapp)
    child.auto_y_in_x_range()
    qapp.processEvents()
    before = child.view_box.viewRange()[0]
    assert bool(child.view_box.state["autoRange"][1]) is True

    child.wheelEvent(
        _wheel_event(
            child,
            QPoint(400, 150),
            26,
            buttons=Qt.MouseButton.MiddleButton,
        )
    )
    qapp.processEvents()

    after = child.view_box.viewRange()[0]
    assert after[1] - after[0] == pytest.approx(
        (before[1] - before[0]) * 0.7, rel=1e-6
    )
    assert after == pytest.approx(master.view_box.viewRange()[0], abs=1e-6)
    assert bool(child.view_box.state["autoRange"][1]) is True


class _NoopLayoutManager:
    """宿主 layout_manager 替身：覆盖绘图/滚轮路径上会被查询的少数成员（均 no-op）"""

    def request_mark_stats_refresh(self, immediate: bool = False):
        pass

    def _hide_drag_indicator_for_plot(self, pw):
        pass

    def _show_drag_indicator_for_plot(self, pw, var_names, text=None):
        pass

    def _get_plot_container(self, pw):
        return None


class _ZoomHost(QWidget):
    """XLink 组宿主：把多张真实子图装进同一个布局，让它们的屏幕几何真的错开。

    ``plot_factory`` 给每个 plot 各自一个 FakeHost（独立顶层窗口），offscreen 下二者
    ``screenGeometry().left()`` 相同 → 跨列类缺陷在该拓扑里天然测不到，故本文件自建。
    """

    def __init__(self):
        super().__init__()
        self.layout_manager = _NoopLayoutManager()


@pytest.fixture()
def zoom_group(qapp, plot_factory):
    """按拓扑建一组 XLink 子图，收尾删宿主。

    arrange="row" → 水平并排（跨列；pyqtgraph 走「整段复制」，两侧范围数值相同）
    arrange="col" → 垂直堆叠（同列；``left_margin`` 把第 2 张右移，造出「像素对齐」分支）
    """
    hosts = []

    def _make(arrange: str, n: int, left_margin: int = 0):
        host = _ZoomHost()
        lay = QHBoxLayout(host) if arrange == "row" else QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        hosts.append(host)

        df = pd.DataFrame({"a": [float(i) for i in range(100)]})
        pws = []
        for i in range(n):
            pw = plot_factory(df)
            assert pw.plot_variable("a")
            pw.setParent(host)
            pws.append(pw)
            if arrange == "col" and i == 1 and left_margin:
                wrap = QWidget()
                wl = QHBoxLayout(wrap)
                wl.setContentsMargins(left_margin, 0, 0, 0)
                wl.setSpacing(0)
                wl.addWidget(pw)
                lay.addWidget(wrap)
            else:
                lay.addWidget(pw)

        host.resize(1600, 900)
        host.show()
        qapp.processEvents()

        # 与生产同序：先关掉各图 X autoRange 再建链。子视图 X autoRange 为 True 时
        # ``ViewBox.linkView``（0.14.0 :1054-1059）不回调，整组停在「两侧范围不等」的
        # 非一致态，后面的锚点断言就失去前提。
        for pw in pws:
            pw.view_box.enableAutoRange(x=False)
        pws[0].view_box.setXRange(1, 100, padding=0)
        for pw in pws[1:]:
            pw.view_box.setXLink(pws[0].view_box)
        qapp.processEvents()
        pws[0].view_box.setXRange(1, 100, padding=0)
        qapp.processEvents()
        return host, pws

    yield _make

    for host in hosts:
        host.deleteLater()
    qapp.processEvents()


def _anchor_drift_px(pw, local: QPoint, x_before: float) -> float:
    """滚轮缩放后，鼠标所在像素对应的数据值偏了多少 px（0 = 鼠标点被钉住）。

    口径必须是像素漂移，不能用「与源逐位一致的范围」：后者在不等宽/非一致态下天然不成立。
    """
    vb = pw.view_box
    x_after = vb.mapSceneToView(pw.mapToScene(local)).x()
    lo, hi = vb.viewRange()[0]
    return (x_after - x_before) * vb.screenGeometry().width() / (hi - lo)


def test_wheel_zoom_anchor_pixel_stable_across_columns(qapp, zoom_group):
    """跨列并排：在第 2 列滚轮，鼠标像素处的数据值不得漂移。

    回归的是「把锚点按屏幕像素映射到 XLink 源视图」的缺陷 —— 跨列时 pyqtgraph 走
    整段复制（两侧 viewRange 数值相同），那次映射把两列之间的水平距离折进了缩放中心，
    实测把锚点推到视野外（偏 1 个多视宽），画面每齿缩放都整体横滑。
    """
    _host, (master, col2) = zoom_group("row", 2)
    # 前提：两列屏幕 left 必须不同，否则退化成同列拓扑、测不到本缺陷
    gap = col2.view_box.screenGeometry().left() - master.view_box.screenGeometry().left()
    assert gap > 50, f"宿主拓扑未错开列：left gap={gap}"
    assert col2.view_box.viewRange()[0] == pytest.approx(
        master.view_box.viewRange()[0], abs=1e-6
    )

    local = QPoint(int(col2.width() * 0.30), int(col2.height() * 0.5))
    x_before = col2.view_box.mapSceneToView(col2.mapToScene(local)).x()

    col2.wheelEvent(_wheel_event(col2, local, 120))
    qapp.processEvents()

    assert abs(_anchor_drift_px(col2, local, x_before)) < 0.01
    lo, hi = col2.view_box.viewRange()[0]
    assert hi - lo < 99, "滚轮未缩放"


def test_wheel_zoom_anchor_pixel_stable_on_three_columns(qapp, zoom_group):
    """3 列并排：每一列的滚轮都钉住鼠标点（缺陷在旧实现里按列序线性放大）。"""
    _host, pws = zoom_group("row", 3)
    for pw in pws[1:]:
        local = QPoint(int(pw.width() * 0.35), int(pw.height() * 0.5))
        x_before = pw.view_box.mapSceneToView(pw.mapToScene(local)).x()

        pw.wheelEvent(_wheel_event(pw, local, 120))
        qapp.processEvents()

        assert abs(_anchor_drift_px(pw, local, x_before)) < 0.01, (
            f"列 {pws.index(pw) + 1} 滚轮锚点漂移"
        )


def test_wheel_zoom_anchor_pixel_stable_on_unequal_width_stack(qapp, zoom_group):
    """同列上下两张、第 2 张视窗被右移（pyqtgraph 像素对齐分支）：不回归。

    该分支下「按屏幕像素映射锚点」与「不映射」数学上给出同一结果（同一像素在两视图里
    本就是同一数据值），所以删掉换算不影响这一形态 —— 这条用例就是钉这个结论的。
    """
    _host, (master, child) = zoom_group("col", 2, left_margin=80)
    # 前提：真的落在像素对齐分支（两侧 viewRange 数值不同）
    assert child.view_box.viewRange()[0] != pytest.approx(
        master.view_box.viewRange()[0], abs=1e-3
    ), "宿主未造出不等宽的像素对齐态，用例失去意义"

    local = QPoint(int(child.width() * 0.30), int(child.height() * 0.5))
    x_before = child.view_box.mapSceneToView(child.mapToScene(local)).x()

    child.wheelEvent(_wheel_event(child, local, 120))
    qapp.processEvents()

    assert abs(_anchor_drift_px(child, local, x_before)) < 0.01
    lo, hi = child.view_box.viewRange()[0]
    assert hi - lo < (
        master.view_box.viewRange()[0][1] - master.view_box.viewRange()[0][0]
    ) + 1e-6, "整组未按同一比例缩放"



def test_set_xrange_from_linked_child_writes_link_source(plot_factory, qapp):
    """set_xrange_with_link_handling 在有 XLink 时必须写源视图，而不是子图自身"""
    master, child = _two_linked_plots(plot_factory, qapp)

    child.set_xrange_with_link_handling(20, 40, padding=0)
    qapp.processEvents()

    assert master.view_box.viewRange()[0][0] == pytest.approx(20, abs=1e-6)
    assert master.view_box.viewRange()[0][1] == pytest.approx(40, abs=1e-6)
    assert child.view_box.viewRange()[0] == pytest.approx(
        master.view_box.viewRange()[0], abs=1e-6
    )
    # 不得残留临时 unlink/重连造成的 link 丢失
    assert child.view_box.linkedView(0) is master.view_box


# ---------- 框选缩放（Shift + 左键拖拽） ----------

def test_box_zoom_shift_drag_with_margin(shown_plot, qapp):
    """Shift+左键框选：释放后视图缩放到框区域（含 10% margin）"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(1, 100, padding=0)
    vb.setYRange(-5, 105, padding=0)
    qapp.processEvents()

    pa, pb = QPoint(100, 100), QPoint(400, 350)
    shift = Qt.KeyboardModifier.ShiftModifier

    # 期望值必须在释放前计算：释放后 viewRange 已变，坐标映射随之改变
    v1 = vb.mapSceneToView(pw.mapToScene(pa))
    v2 = vb.mapSceneToView(pw.mapToScene(pb))

    pw.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, pw, pa,
                                    Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, shift))
    assert pw.rubberBand.isVisible()
    pw.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, pw, pb,
                                   Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, shift))
    pw.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, pw, pb,
                                      Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, shift))
    qapp.processEvents()

    assert not pw.rubberBand.isVisible()

    x_min, x_max = sorted((v1.x(), v2.x()))
    y_min, y_max = sorted((v1.y(), v2.y()))
    dx, dy = x_max - x_min, y_max - y_min
    expected = (x_min - 0.1 * dx, x_max + 0.1 * dx, y_min - 0.1 * dy, y_max + 0.1 * dy)

    actual = vb.viewRange()
    assert actual[0][0] == pytest.approx(expected[0], rel=1e-6)
    assert actual[0][1] == pytest.approx(expected[1], rel=1e-6)
    assert actual[1][0] == pytest.approx(expected[2], rel=1e-6)
    assert actual[1][1] == pytest.approx(expected[3], rel=1e-6)


def test_box_zoom_too_small_is_ignored(shown_plot, qapp):
    """框选区域过小（宽或高 ≤10px）：视为误触，视图不变"""
    pw = shown_plot
    assert pw.plot_variable("a")
    vb = pw.view_box
    vb.setXRange(1, 100, padding=0)
    qapp.processEvents()
    before = [list(axis) for axis in vb.viewRange()]

    pa, pb = QPoint(100, 100), QPoint(105, 103)  # 5x3 px
    shift = Qt.KeyboardModifier.ShiftModifier
    pw.mousePressEvent(_mouse_event(QEvent.Type.MouseButtonPress, pw, pa,
                                    Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, shift))
    pw.mouseMoveEvent(_mouse_event(QEvent.Type.MouseMove, pw, pb,
                                   Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, shift))
    pw.mouseReleaseEvent(_mouse_event(QEvent.Type.MouseButtonRelease, pw, pb,
                                      Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, shift))
    qapp.processEvents()

    assert [list(axis) for axis in vb.viewRange()] == before


# ---------- 双击中键清除 ----------

def test_middle_double_click_clears_plot(shown_plot, qapp, monkeypatch):
    """双击中键：清空曲线并立即请求标记统计刷新"""
    pw = shown_plot
    assert pw.plot_variable("a")

    calls = []
    monkeypatch.setattr(
        pw.window().layout_manager,
        "request_mark_stats_refresh",
        lambda immediate=False: calls.append(immediate),
    )

    pw.mouseDoubleClickEvent(
        _mouse_event(QEvent.Type.MouseButtonDblClick, pw, QPoint(300, 300),
                     Qt.MouseButton.MiddleButton, Qt.MouseButton.MiddleButton,
                     Qt.KeyboardModifier.NoModifier)
    )

    assert len(pw.curves) == 0
    assert calls == [True]  # immediate=True
