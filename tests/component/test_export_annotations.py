"""B2 基础标注的真实鼠标、属性、历史与统一 PNG 绘制门。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QTransform,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPlainTextEdit

from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CanvasSpec,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.core.report_annotation import ReportAnnotation
from src.ui.export.annotation_items import (
    AnnotationItem,
    annotation_text_device_layout,
)
from src.ui.export.annotation_panel import AnnotationPanel
from src.ui.export.canvas_view import CanvasView
from src.ui.export.renderer import CanvasPainter
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture
def view(qtbot):
    snapshot = make_export_snapshot(source_width_px=800.0, source_height_px=600.0)
    from src.core.export_models import CanvasPreset, CanvasSpec, LengthUnit
    from src.core.export_math import contain_frame, PPT_16_9_SIZE_MM

    spec = CanvasSpec(
        size=PPT_16_9_SIZE_MM,
        preset=CanvasPreset.PPT_16_9,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=contain_frame(PPT_16_9_SIZE_MM, 4.0 / 3.0),
        background=BackgroundMode.TRANSPARENT,
    )
    widget = CanvasView(snapshot, spec)
    qtbot.addWidget(widget)
    widget.resize(900, 620)
    widget.show()
    widget.fit_canvas()
    qtbot.waitExposed(widget)
    yield widget
    widget.annotation_controller.cancel_gesture()


def _position(view: CanvasView, point: QPointF) -> QPoint:
    mapped = view.mapFromScene(point)
    return QPoint(round(mapped.x()), round(mapped.y()))


def _data_position(view: CanvasView, x: float, y: float) -> QPoint:
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    return _position(view, box.mapViewToScene(QPointF(x, y)))


def _blank_position(view: CanvasView, *, fx: float = 0.92) -> QPoint:
    """页内但子图外的空白带（版框两侧留白）。"""

    size = view.canvas.size
    return _position(view, QPointF(size.width_mm * fx, size.height_mm * 0.5))


def _drag(view: CanvasView, start: QPoint, end: QPoint) -> None:
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)


def _paint_foreground(view: CanvasView) -> QImage:
    """直接调 drawForeground：Qt 会吞掉虚函数异常，绕开绘制循环才暴露。"""

    image = QImage(view.viewport().size(), QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        view.drawForeground(painter, QRectF(view.viewport().rect()))
    finally:
        painter.end()
    return image


def _send_mouse(
    view: CanvasView,
    event_type: QEvent.Type,
    position: QPoint,
    *,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    event = QMouseEvent(
        event_type,
        QPointF(position),
        view.viewport().mapToGlobal(position),
        button,
        buttons,
        modifiers,
    )
    QCoreApplication.sendEvent(view.viewport(), event)


def _shift_drag(view: CanvasView, start: QPoint, end: QPoint) -> None:
    _send_mouse(view, QEvent.Type.MouseButtonPress, start)
    _send_mouse(
        view,
        QEvent.Type.MouseMove,
        end,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        end,
        buttons=Qt.MouseButton.NoButton,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )


def _red_pixel_masks(
    image: QImage,
) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    support: set[tuple[int, int]] = set()
    red: set[tuple[int, int]] = set()
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if (
                color.red() > 0
                and color.green() == 0
                and color.blue() == 0
                and color.alpha() > 0
            ):
                support.add((x, y))
            if (
                color.red() > 200
                and color.green() < 50
                and color.blue() < 50
                and color.alpha() > 20
            ):
                red.add((x, y))
    return support, red


def test_rectangle_draw_move_resize_delete_are_real_gestures(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("rect")
    _drag(view, _data_position(view, 20, 42), _data_position(view, 40, 58))
    assert controller.tool == "select"
    assert len(controller.history.items) == 1
    first = controller.history.items[0]
    assert first.kind == "rect"
    assert first.points[0] == pytest.approx((20, 42), abs=0.1)
    assert first.points[1] == pytest.approx((40, 58), abs=0.1)
    assert controller.history.undo_steps == 1

    start = _data_position(view, 30, 50)
    assert controller.hit_item(QPointF(start)) is not None
    _drag(view, start, start + QPoint(20, 10))
    moved = controller.history.items[0]
    assert moved.points != first.points
    assert controller.history.undo_steps == 2, "一次拖动只能增加一步"

    controller.undo()
    assert controller.history.items == (first,)
    handle = controller.handle_rects()["br"].center()
    _drag(
        view,
        QPoint(round(handle.x()), round(handle.y())),
        QPoint(round(handle.x()) - 20, round(handle.y()) - 15),
    )
    resized = controller.history.items[0]
    assert resized.points[1][0] < first.points[1][0]
    assert controller.history.undo_steps == 2
    assert controller.delete_selected()
    assert controller.history.items == ()
    controller.undo()
    assert controller.history.items == (resized,)
    controller.redo()
    assert controller.history.items == ()


def test_escape_unlocks_continuous_and_announces(view: CanvasView) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    controller.set_tool("rect")
    controller.set_continuous(True)
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert controller.tool == "select"
    assert controller.continuous is False
    assert "连续绘制已解除" in messages


def test_handles_not_painted_while_drawing_tool_active(view: CanvasView) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create("rect", ((20, 40), (45, 55)), plot_id="plot-demo")
    controller.history = controller.history.add(item)
    controller._sync_items()
    controller.selected_id = item.id
    controller.selection_changed.emit(item)

    handle = controller.handle_rects()["br"].center()
    x, y = round(handle.x()), round(handle.y())
    assert _paint_foreground(view).pixelColor(x, y) == QColor("#FFFFFF")

    controller.set_tool("arrow")
    assert _paint_foreground(view).pixelColor(x, y) != QColor("#FFFFFF")


def test_cancelled_draw_and_move_leave_no_half_item_or_history(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("arrow")
    start = _data_position(view, 20, 50)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(15, 5))
    QTest.keyClick(view, Qt.Key.Key_Escape)
    QTest.mouseRelease(
        view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(15, 5)
    )
    assert controller.history.items == () and controller.history.undo_steps == 0
    assert controller.draft is None

    item = ReportAnnotation.create("rect", ((20, 40), (40, 60)), plot_id="plot-demo")
    controller.history = controller.history.add(item)
    controller._sync_items()
    controller.selected_id = item.id
    controller._gesture = None
    from src.ui.export.annotation_controller import _Gesture

    controller._gesture = _Gesture(
        "move",
        annotation_id=item.id,
        start_scene=QPointF(),
        start_points=item.points,
        plot_id=item.plot_id,
    )
    controller.handle_move(_Move(start + QPoint(10, 5)))
    controller.cancel_gesture()
    assert controller.history.items == (item,)
    assert controller.history.undo_steps == 1


class _Move:
    def __init__(self, position: QPoint):
        self._position = QPointF(position)

    def position(self):
        return self._position

    def modifiers(self):
        return Qt.KeyboardModifier.NoModifier


def test_ellipse_line_target_use_real_gestures_shift_and_continuous_mode(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("ellipse")
    controller.set_continuous(True)
    start = _data_position(view, 20, 40)
    end = _data_position(view, 35, 50)
    _send_mouse(view, QEvent.Type.MouseButtonPress, start)
    _send_mouse(
        view,
        QEvent.Type.MouseMove,
        end,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        end,
        buttons=Qt.MouseButton.NoButton,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    assert controller.tool == "ellipse"
    ellipse = controller.history.items[0]
    assert ellipse.kind == "ellipse"
    screen_start = QPointF(
        view.mapFromScene(controller._scene_point(ellipse, ellipse.points[0]))
    )
    screen_end = QPointF(
        view.mapFromScene(controller._scene_point(ellipse, ellipse.points[1]))
    )
    screen_delta = screen_end - screen_start
    assert abs(screen_delta.x()) == pytest.approx(abs(screen_delta.y()), abs=1.5)

    view.setFocus()
    QTest.keyClick(view, Qt.Key.Key_L)
    assert controller.tool == "line"
    controller.set_continuous(True)
    start = _data_position(view, 20, 45)
    end = _data_position(view, 34, 46)
    _send_mouse(view, QEvent.Type.MouseButtonPress, start)
    assert controller._gesture is not None
    _send_mouse(
        view,
        QEvent.Type.MouseMove,
        end,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    assert controller.draft is not None and controller.draft[0] == "line"
    draft_start = view.mapFromScene(
        controller.scene_model.plot_items["plot-demo"]
        .getViewBox()
        .mapViewToScene(controller.draft[1])
    )
    draft_end = view.mapFromScene(
        controller.scene_model.plot_items["plot-demo"]
        .getViewBox()
        .mapViewToScene(controller.draft[2])
    )
    assert QPointF(draft_end).y() == pytest.approx(QPointF(draft_start).y(), abs=1.5)
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        end,
        buttons=Qt.MouseButton.NoButton,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    line = controller.history.items[1]
    assert line.kind == "line" and controller.tool == "line"
    line_start = QPointF(
        view.mapFromScene(controller._scene_point(line, line.points[0]))
    )
    line_end = QPointF(view.mapFromScene(controller._scene_point(line, line.points[1])))
    assert line_end.y() == pytest.approx(line_start.y(), abs=1.5)

    view.setFocus()
    QTest.keyClick(view, Qt.Key.Key_G)
    controller.set_continuous(True)
    for x in (25, 45):
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, x, 50)
        )
    assert controller.tool == "target"
    assert len(controller.history.items) == 4
    assert all(len(item.points) == 1 for item in controller.history.items[2:])
    assert controller.history.undo_steps == 4


def test_shift_geometry_constraints_use_screen_not_data_axes(
    view: CanvasView,
) -> None:
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    box.setXRange(0.0, 50.0, padding=0.0)
    box.setYRange(0.0, 100.0, padding=0.0)
    controller = view.annotation_controller
    controller.set_tool("rect")
    _shift_drag(
        view,
        _data_position(view, 10.0, 40.0),
        _data_position(view, 25.0, 55.0),
    )
    rect = controller.history.items[0]
    start = QPointF(view.mapFromScene(controller._scene_point(rect, rect.points[0])))
    end = QPointF(view.mapFromScene(controller._scene_point(rect, rect.points[1])))
    delta = end - start
    assert abs(delta.x()) == pytest.approx(abs(delta.y()), abs=1.5)
    assert abs(delta.x()) > 50.0, "测试必须处于 X/Y 屏幕比例显著不同的坐标系"

    controller.set_tool("arrow")
    _shift_drag(
        view,
        _data_position(view, 10.0, 60.0),
        _data_position(view, 25.0, 75.0),
    )
    arrow = controller.history.items[1]
    start = QPointF(view.mapFromScene(controller._scene_point(arrow, arrow.points[0])))
    end = QPointF(view.mapFromScene(controller._scene_point(arrow, arrow.points[1])))
    delta = end - start
    assert abs(delta.y()) < 1.5, "数据域 45° 在非均匀屏幕上不应再是 45°"
    assert abs(delta.x()) > 50.0


def test_polyline_click_vertices_insert_delete_and_cancel(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("polyline")
    for x, y in ((20, 45), (35, 55), (50, 42)):
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, x, y)
        )
    assert controller.history.items == ()
    assert len(controller._polyline_points) == 3
    QTest.keyClick(view, Qt.Key.Key_Return)
    item = controller.history.items[0]
    assert item.kind == "polyline" and len(item.points) == 3
    assert controller.history.undo_steps == 1 and controller.tool == "select"
    assert set(controller.handle_rects()) == {"vertex-0", "vertex-1", "vertex-2"}

    handle = controller.handle_rects()["vertex-1"].center()
    vertex_position = QPoint(round(handle.x()), round(handle.y()))
    _send_mouse(
        view,
        QEvent.Type.MouseButtonPress,
        vertex_position,
        modifiers=Qt.KeyboardModifier.AltModifier,
    )
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        vertex_position,
        buttons=Qt.MouseButton.NoButton,
        modifiers=Qt.KeyboardModifier.AltModifier,
    )
    shortened = controller.history.items[0]
    assert len(shortened.points) == 2 and controller.history.undo_steps == 2

    first = controller._scene_point(shortened, shortened.points[0])
    second = controller._scene_point(shortened, shortened.points[1])
    midpoint = _position(view, (first + second) / 2.0)
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint)
    inserted = controller.history.items[0]
    assert len(inserted.points) == 3 and controller.history.undo_steps == 3

    controller.set_tool("polyline")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 25, 40)
    )
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 40, 45)
    )
    before = controller.history
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert controller.history is before
    assert controller._polyline_points == () and controller.draft is None


def test_polyline_keeps_tool_after_finish(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("polyline")
    controller.set_continuous(True)
    view.setFocus()
    for expected_count in (1, 2):
        for x, y in ((20.0, 45.0), (35.0, 55.0)):
            QTest.mouseClick(
                view.viewport(),
                Qt.MouseButton.LeftButton,
                pos=_data_position(view, x, y),
            )
        QTest.keyClick(view, Qt.Key.Key_Return)
        assert len(controller.history.items) == expected_count
        assert controller.tool == "polyline"
        assert controller._polyline_points == () and controller.draft is None


def test_polyline_double_click_adds_vertex_while_tool_stays_armed(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    controller.set_tool("polyline")
    controller.set_continuous(True)
    for x, y in ((20, 45), (35, 55), (50, 42)):
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, x, y)
        )
    QTest.keyClick(view, Qt.Key.Key_Return)
    item = controller.history.items[0]
    assert controller.tool == "polyline"

    first = controller._scene_point(item, item.points[0])
    second = controller._scene_point(item, item.points[1])
    midpoint = _position(view, (first + second) / 2.0)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint)
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint)

    assert controller.tool == "polyline"
    assert len(controller.history.items) == 1
    assert len(controller.history.items[0].points) == 4
    assert controller.history.undo_steps == 2
    assert messages[-1] == "已在最近线段插入折线顶点"


def test_polyline_double_click_discards_jitter_tail(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("polyline")
    controller.set_continuous(True)
    for x, y in ((20, 45), (35, 55), (50, 42)):
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, x, y)
        )
    QTest.keyClick(view, Qt.Key.Key_Return)
    item = controller.history.items[0]

    first = controller._scene_point(item, item.points[0])
    second = controller._scene_point(item, item.points[1])
    midpoint = _position(view, (first + second) / 2.0)
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint)
    QTest.mouseRelease(
        view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint + QPoint(1, 0)
    )
    QTest.mouseDClick(view.viewport(), Qt.MouseButton.LeftButton, pos=midpoint)

    assert controller.tool == "polyline"
    assert len(controller.history.items) == 1, "抖动尾点不得生成微折线"
    assert len(controller.history.items[0].points) == 4


def test_double_click_on_polyline_ignored_outside_select_tool(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "polyline", ((20, 45), (35, 55), (50, 42)), plot_id="plot-demo"
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    controller.selected_id = item.id
    before = controller.history
    controller.set_tool("line")

    first = controller._scene_point(item, item.points[0])
    second = controller._scene_point(item, item.points[1])
    QTest.mouseDClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_position(view, (first + second) / 2.0),
    )

    assert controller.history is before
    assert len(controller.history.items[0].points) == 3
    assert controller.tool == "line"


def test_polyline_vertex_limit_does_not_raise_or_mutate_history(
    view: CanvasView,
) -> None:
    from src.core.report_annotation import MAX_POLYLINE_POINTS

    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "polyline",
        tuple((5.0 + index, 50.0) for index in range(MAX_POLYLINE_POINTS)),
        plot_id="plot-demo",
    )
    controller.history = controller.history.add(item)
    controller.selected_id = item.id
    controller._sync_items()
    before = controller.history
    messages: list[str] = []
    controller.message.connect(messages.append)
    QTest.mouseDClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_data_position(view, 10.5, 50.0),
    )
    assert controller.history is before
    assert len(controller.history.items[0].points) == MAX_POLYLINE_POINTS
    assert any("无法继续插入" in message for message in messages)


def test_target_marker_size_panel_and_degenerate_draw_cancellation(
    view: CanvasView, qtbot
) -> None:
    from src.ui.export.annotation_panel import AnnotationPanel

    controller = view.annotation_controller
    controller.set_tool("target")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 50)
    )
    item = controller.history.items[0]
    assert controller.tool == "select", "默认单次绘制完成后回到选择"
    panel = AnnotationPanel(view)
    qtbot.addWidget(panel)
    panel.show()
    changes = []
    panel.changed.connect(changes.append)
    panel.set_selection(item)
    assert panel.marker_spin.isVisible() and panel.marker_spin.isEnabled()
    assert not panel.fill_check.isVisible()
    assert panel.summary.text().startswith("标靶；数据锚")
    panel.marker_spin.setValue(16.0)
    assert changes == [{"marker_size_pt": 16.0}]

    controller.set_tool("rect")
    _drag(view, _data_position(view, 20, 40), _data_position(view, 40, 40))
    assert len(controller.history.items) == 1, "零面积矩形不生成半成品"


def test_text_inline_enter_escape_outside_empty_and_shortcut_isolation(
    view: CanvasView, qtbot
) -> None:
    controller = view.annotation_controller
    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 50)
    )
    editor = view.viewport().findChild(QPlainTextEdit)
    assert editor is not None and editor.hasFocus()
    QTest.keyClicks(editor, "Demo")
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    QTest.keyClick(editor, Qt.Key.Key_R)
    assert len(controller.history.items) == 0, "Del 与工具键不能删除/切换未提交标注"
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert controller.history.items[0].text.endswith("r")
    assert controller.history.undo_steps == 1
    item = controller.history.items[0]

    QTest.keyClick(view, Qt.Key.Key_Return)
    editor = controller._editor
    assert editor is not None and editor.toPlainText() == item.text
    QTest.keyClicks(editor, " changed")
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    assert controller.history.items == (item,)

    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 47)
    )
    editor = controller._editor
    assert editor is not None
    QTest.keyClicks(editor, "first")
    QTest.keyClick(editor, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    QTest.keyClicks(editor, "second")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert controller.history.items[-1].text == "first\nsecond"

    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 45)
    )
    editor = controller._editor
    assert editor is not None
    QTest.keyClicks(editor, "outside")
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
    qtbot.wait(10)
    assert any(current.text == "outside" for current in controller.history.items)

    before = controller.history
    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 40)
    )
    editor = controller._editor
    assert editor is not None
    QTest.keyClick(editor, Qt.Key.Key_Return)
    assert controller.history is before, "空文字不生成标注或撤销垃圾"


def test_text_click_hit_and_move_use_real_text_bounds(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 50)
    )
    editor = controller._editor
    assert editor is not None
    QTest.keyClicks(editor, "Demo text")
    QTest.keyClick(editor, Qt.Key.Key_Return)
    item = controller.history.items[0]
    controller.selected_id = ""

    center = controller._item_scene_rect(item).center()
    assert center.y() < controller._scene_point(item, item.points[0]).y()
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_position(view, center)
    )
    assert controller.selected_id == item.id
    assert controller.handle_rects() == {}, "文字只移动，不暴露无效缩放手柄"
    _drag(view, _position(view, center), _position(view, center) + QPoint(20, 10))
    assert controller.history.items[0].points != item.points
    assert controller.history.undo_steps == 2

    moved = controller.history.items[0]
    controller.selected_id = ""
    center = controller._item_scene_rect(moved).center()
    QTest.mouseDClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_position(view, center)
    )
    editor = controller._editor
    assert editor is not None and editor.toPlainText() == moved.text
    QTest.keyClick(editor, Qt.Key.Key_Escape)


def test_properties_and_fixed_presets_are_single_undo_commands(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "text", ((0.5, 0.5),), plot_id="plot-demo", text="keep"
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    controller.selected_id = item.id
    controller.selection_changed.emit(item)
    controller.update_selected(stroke_width_pt=2.0)
    assert controller.history.undo_steps == 2
    controller.apply_preset("preset-1")
    styled = controller.history.items[0]
    assert styled.text == "keep" and styled.font_size_pt == 18.0
    assert styled.stroke_color == "#D62728" and styled.preset_id == "preset-1"
    controller.undo()
    assert controller.history.items[0].stroke_width_pt == 2.0


def test_data_annotation_follows_range_and_selection_overlay_stays_out_of_png(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "rect",
        ((20, 40), (40, 60)),
        plot_id="plot-demo",
        stroke_color="#FF0000",
        fill_color="#FF0000",
        fill_alpha=255,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    controller.selected_id = item.id
    graphics = controller.items[item.id]
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    before = box.mapViewToScene(QPointF(20, 40))
    parent_transform = graphics.parentItem().transform()
    box.setXRange(0, 50, padding=0.0)
    box.setYRange(35, 65, padding=0.0)
    after = box.mapViewToScene(QPointF(20, 40))
    assert after.x() > before.x() and after.y() < before.y()
    assert graphics.parentItem().transform() != parent_transform

    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=300.0)
    image = CanvasPainter(view.scene_model, view.canvas, output).render_png_image()
    red_pixels = sum(
        1
        for y in range(0, image.height(), 4)
        for x in range(0, image.width(), 4)
        if (
            lambda c: (
                c.red() > 200 and c.green() < 50 and c.blue() < 50 and c.alpha() > 200
            )
        )(image.pixelColor(x, y))
    )
    assert red_pixels > 1000
    # 取消选中后同一快照的 PNG 必须逐像素一致：选框/手柄只属于预览覆盖层。
    controller.selected_id = ""
    clean = CanvasPainter(view.scene_model, view.canvas, output).render_png_image()
    assert image == clean


def test_canvas_annotation_uses_normalized_canvas_position(view: CanvasView) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "rect",
        ((0.45, 0.45), (0.55, 0.55)),
        plot_id="plot-demo",
        coordinate_space="canvas",
        stroke_color="#FF0000",
        fill_color="#FF0000",
        fill_alpha=255,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    image = CanvasPainter(view.scene_model, view.canvas, output).render_png_image()
    pixels = [
        (x, y)
        for y in range(0, image.height(), 2)
        for x in range(0, image.width(), 2)
        if (
            lambda c: (
                c.red() > 200 and c.green() < 50 and c.blue() < 50 and c.alpha() > 200
            )
        )(image.pixelColor(x, y))
    ]
    assert pixels
    xs = [point[0] for point in pixels]
    ys = [point[1] for point in pixels]
    assert (min(xs) + max(xs)) / 2 == pytest.approx(image.width() / 2, abs=3.0)
    assert (min(ys) + max(ys)) / 2 == pytest.approx(image.height() / 2, abs=3.0)
    assert max(xs) - min(xs) + 1 == pytest.approx(image.width() * 0.1, abs=5.0)


@pytest.mark.parametrize(
    ("scenario", "stroke_width_pt", "dpi"),
    [
        ("horizontal_seam", 0.0, 72.0),
        ("horizontal_seam", 2.0, 72.0),
        ("horizontal_seam", 8.0, 72.0),
        ("horizontal_above", 8.0, 72.0),
        ("horizontal_below", 8.0, 72.0),
        ("horizontal_head_seam", 8.0, 72.0),
        ("vertical_seam", 8.0, 72.0),
        ("vertical_two_seams", 8.0, 144.0),
        ("diagonal_seam", 8.0, 72.0),
        ("diagonal_head_seam", 8.0, 72.0),
        ("reverse_diagonal", 8.0, 72.0),
    ],
)
def test_canvas_arrow_crossing_render_band_preserves_direct_png_geometry(
    view: CanvasView,
    scenario: str,
    stroke_width_pt: float,
    dpi: float,
) -> None:
    width_px = round(view.canvas.size.width_mm * dpi / 25.4)
    height_px = round(view.canvas.size.height_mm * dpi / 25.4)
    seam_x = 512.0 / width_px
    seam_y = 512.0 / height_px
    lower_seam_y = 1024.0 / height_px
    points_by_scenario = {
        "horizontal_seam": ((0.1, seam_y), (0.9, seam_y)),
        "horizontal_above": (
            (0.1, seam_y - 0.25 / height_px),
            (0.9, seam_y - 0.25 / height_px),
        ),
        "horizontal_below": (
            (0.1, seam_y + 0.25 / height_px),
            (0.9, seam_y + 0.25 / height_px),
        ),
        "horizontal_head_seam": ((0.1, 0.5), (seam_x, 0.5)),
        "vertical_seam": ((0.5, 0.1), (0.5, 0.99)),
        "vertical_two_seams": ((0.5, 100 / height_px), (0.5, 0.99)),
        "diagonal_seam": (
            (100 / width_px, 100 / height_px),
            (700 / width_px, 520 / height_px),
        ),
        "diagonal_head_seam": (
            (100 / width_px, 100 / height_px),
            (seam_x, seam_y),
        ),
        "reverse_diagonal": (
            (100 / width_px, 520 / height_px),
            (700 / width_px, 100 / height_px),
        ),
    }
    assert lower_seam_y < 1.0 or scenario != "vertical_two_seams"
    item = ReportAnnotation.create(
        "arrow",
        points_by_scenario[scenario],
        plot_id="plot-demo",
        coordinate_space="canvas",
        stroke_color="#FF0000",
        stroke_width_pt=stroke_width_pt,
    )
    controller = view.annotation_controller
    controller.history = controller.history.add(item)
    controller._sync_items()
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=dpi)
    painter = CanvasPainter(view.scene_model, view.canvas, output)
    direct = painter.render_png_image()
    banded = painter.render_png_image(is_current=lambda: True)
    assert direct is not None and banded is not None

    direct_support, direct_red = _red_pixel_masks(direct)
    banded_support, banded_red = _red_pixel_masks(banded)
    assert direct_support and banded_support
    # 标注改为全幅 QPicture 前景录制：跨带不仅bbox一致，连抗锯齿支撑
    # 与红掩膜也必须逐像素一致，不能把几何丢失解释成“允许的像素差”。
    assert direct_support == banded_support
    assert direct_red == banded_red


def test_data_arrow_crossing_render_band_preserves_parent_transform(
    view: CanvasView,
) -> None:
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    start = box.mapSceneToView(QPointF(100.0, 100.0))
    end = box.mapSceneToView(QPointF(500.0, 520.0))
    item = ReportAnnotation.create(
        "arrow",
        ((start.x(), start.y()), (end.x(), end.y())),
        plot_id="plot-demo",
        coordinate_space="data",
        stroke_color="#FF0000",
        stroke_width_pt=8.0,
    )
    controller = view.annotation_controller
    controller.history = controller.history.add(item)
    controller._sync_items()
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    painter = CanvasPainter(view.scene_model, view.canvas, output)
    direct = painter.render_png_image()
    banded = painter.render_png_image(is_current=lambda: True)
    assert direct is not None and banded is not None
    assert _red_pixel_masks(direct) == _red_pixel_masks(banded)


def test_canvas_annotation_is_clipped_in_shared_scene(view: CanvasView) -> None:
    controller = view.annotation_controller
    group = view.scene_model._canvas_annotation_group
    assert not group.isVisible()
    assert group not in view.scene_model.cooperative_units()
    item = ReportAnnotation.create(
        "text",
        ((0.98, 0.98),),
        plot_id="plot-demo",
        coordinate_space="canvas",
        text="Edge\ntext",
        stroke_color="#FF0000",
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    assert group.isVisible()
    assert group in view.scene_model.cooperative_units()
    assert (
        controller.hit_item(
            QPointF(view.canvas.size.width_mm + 1.0, view.canvas.size.height_mm * 0.98)
        )
        is None
    )
    scene = view.scene_model
    scene.prepare_device(2.0, 2.0)
    source = QRectF(
        -10.0, -10.0, view.canvas.size.width_mm + 20, view.canvas.size.height_mm + 20
    )
    image = QImage(
        round(source.width() * 2),
        round(source.height() * 2),
        QImage.Format.Format_ARGB32,
    )
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        scene.scene.render(
            painter,
            QRectF(0.0, 0.0, image.width(), image.height()),
            source,
        )
    finally:
        painter.end()
    left = round(10.0 * 2)
    top = round(10.0 * 2)
    right = left + round(view.canvas.size.width_mm * 2)
    bottom = top + round(view.canvas.size.height_mm * 2)
    inside = outside = 0
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            if (
                color.red() > 200
                and color.green() < 50
                and color.blue() < 50
                and color.alpha() > 100
            ):
                if left <= x < right and top <= y < bottom:
                    inside += 1
                else:
                    outside += 1
    assert inside > 0
    assert outside == 0, "预览与输出共享场景必须把画布锚标注裁在画布内"


def test_preview_annotation_scale_is_not_divided_again(view: CanvasView) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "arrow", ((20.0, 40.0), (40.0, 60.0)), plot_id="plot-demo"
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    view.scene_model.prepare_preview_device(QTransform(), 10.0, pixel_dpr=2.0)
    assert controller.items[item.id].device_px_per_mm == pytest.approx(10.0)


def _arrow_head_span(scale: float) -> int:
    item = AnnotationItem(
        ReportAnnotation.create(
            "arrow",
            ((5.0, 5.0), (15.0, 5.0)),
            plot_id="plot-demo",
            stroke_width_pt=0.1,
        )
    )
    image = QImage(round(25 * scale), round(12 * scale), QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.scale(scale, scale)
        item.paint(painter, None)
    finally:
        painter.end()
    x = round(14.5 * scale)
    rows = [
        y
        for y in range(image.height())
        if (lambda c: c.blue() > 180 and c.alpha() > 100)(image.pixelColor(x, y))
    ]
    return max(rows) - min(rows) + 1 if rows else 0


def _render_red_scene_pixels(
    view: CanvasView,
    scale: float,
    source: QRectF | None = None,
) -> list[QPointF]:
    if source is None:
        source = QRectF(
            0.0,
            0.0,
            view.canvas.size.width_mm,
            view.canvas.size.height_mm,
        )
    image = QImage(
        max(1, round(source.width() * scale)),
        max(1, round(source.height() * scale)),
        QImage.Format.Format_ARGB32,
    )
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        view.scene_model.scene.render(
            painter,
            QRectF(0.0, 0.0, image.width(), image.height()),
            source,
        )
    finally:
        painter.end()
    return [
        QPointF(source.x() + (x + 0.5) / scale, source.y() + (y + 0.5) / scale)
        for y in range(image.height())
        for x in range(image.width())
        if (
            lambda color: (
                color.red() > 200
                and color.green() < 50
                and color.blue() < 50
                and color.alpha() > 20
            )
        )(image.pixelColor(x, y))
    ]


def _assert_red_annotation_pixels_are_hit_and_indexed(
    view: CanvasView,
    item: ReportAnnotation,
    scale: float,
    source: QRectF | None = None,
) -> None:
    visible = _render_red_scene_pixels(view, scale, source)
    assert visible
    controller = view.annotation_controller
    graphics = controller.items[item.id]
    edge_pixels = (
        min(visible, key=lambda point: point.x()),
        max(visible, key=lambda point: point.x()),
        min(visible, key=lambda point: point.y()),
        max(visible, key=lambda point: point.y()),
    )
    for scene_point in edge_pixels:
        assert graphics in view.scene_model.scene.items(scene_point)
    for scene_point in visible:
        assert controller.hit_item(QPointF(view.mapFromScene(scene_point))) == item


def test_text_bounds_follow_device_scale_changes(view: CanvasView) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "text",
        ((0.2, 0.2),),
        plot_id="plot-demo",
        text="gypQjÁÅ",
        font_size_pt=18.0,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    graphics = controller.items[item.id]
    view.scene_model.prepare_preview_device(QTransform(), 10.0, pixel_dpr=1.0)
    large = graphics.boundingRect()
    view.scene_model.prepare_preview_device(QTransform(), 0.5, pixel_dpr=1.0)
    small = graphics.boundingRect()
    assert small.width() * 0.5 < large.width() * 10.0
    assert graphics.sceneBoundingRect() == small


@pytest.mark.parametrize("reverse_axes", [False, True])
def test_data_text_shape_contains_real_tail_pixel(view: CanvasView, reverse_axes: bool):
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "text",
        ((20.0, 40.0),),
        plot_id="plot-demo",
        coordinate_space="data",
        text="gypQjÁÅ",
        font_size_pt=18.0,
        stroke_color="#FF0000",
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    box = view.scene_model.plot_items[item.plot_id].getViewBox()
    if reverse_axes:
        box.setXRange(50, 0, padding=0.0)
        box.setYRange(65, 35, padding=0.0)
    scale = 1.459
    view.setTransform(QTransform().scale(scale, scale))
    view.scene_model.prepare_preview_device(view.transform(), scale, pixel_dpr=1.0)
    _assert_red_annotation_pixels_are_hit_and_indexed(view, item, scale)


@pytest.mark.parametrize("kind", ["rect", "arrow"])
@pytest.mark.parametrize(
    ("reverse_x", "reverse_y"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_geometry_visible_pixels_are_hit_and_indexed(
    view: CanvasView,
    kind: str,
    reverse_x: bool,
    reverse_y: bool,
):
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        kind,
        ((20.0, 40.0), (40.0, 58.0)),
        plot_id="plot-demo",
        coordinate_space="data",
        stroke_color="#FF0000",
        stroke_width_pt=2.0,
        fill_color="#FF0000" if kind == "rect" else None,
        fill_alpha=255,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    box = view.scene_model.plot_items[item.plot_id].getViewBox()
    if reverse_x:
        box.setXRange(50, 0, padding=0.0)
    else:
        box.setXRange(0, 50, padding=0.0)
    if reverse_y:
        box.setYRange(65, 35, padding=0.0)
    else:
        box.setYRange(35, 65, padding=0.0)
    scale = 1.459
    view.setTransform(QTransform().scale(scale, scale))
    view.scene_model.prepare_preview_device(view.transform(), scale, pixel_dpr=1.0)
    _assert_red_annotation_pixels_are_hit_and_indexed(view, item, scale)


@pytest.mark.parametrize("delta", [0.001, 1e-9])
@pytest.mark.parametrize("stroke_width_pt", [0.0, 8.0])
@pytest.mark.parametrize(
    ("reverse_x", "reverse_y"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_short_arrow_head_pixels_are_hit_and_indexed(
    view: CanvasView,
    delta: float,
    stroke_width_pt: float,
    reverse_x: bool,
    reverse_y: bool,
):
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "arrow",
        ((20.0, 40.0), (20.0 + delta, 40.0 + delta)),
        plot_id="plot-demo",
        coordinate_space="data",
        stroke_color="#FF0000",
        stroke_width_pt=stroke_width_pt,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    box = view.scene_model.plot_items[item.plot_id].getViewBox()
    if reverse_x:
        box.setXRange(50, 0, padding=0.0)
    else:
        box.setXRange(0, 50, padding=0.0)
    if reverse_y:
        box.setYRange(65, 35, padding=0.0)
    else:
        box.setYRange(35, 65, padding=0.0)
    scale = 10.0
    view.setTransform(QTransform().scale(scale, scale))
    view.scene_model.prepare_preview_device(view.transform(), scale, pixel_dpr=1.0)
    origin = controller._scene_point(item, item.points[0])
    source = QRectF(origin.x() - 20.0, origin.y() - 20.0, 40.0, 40.0)
    _assert_red_annotation_pixels_are_hit_and_indexed(view, item, scale, source)


@pytest.mark.parametrize("delta", [0.0, 1e-12])
@pytest.mark.parametrize("stroke_width_pt", [0.0, 8.0])
def test_zero_and_device_underflow_arrows_have_no_hit_area(
    view: CanvasView,
    delta: float,
    stroke_width_pt: float,
):
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "arrow",
        ((20.0, 40.0), (20.0 + delta, 40.0 + delta)),
        plot_id="plot-demo",
        coordinate_space="data",
        stroke_color="#FF0000",
        stroke_width_pt=stroke_width_pt,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    scale = 10.0
    view.setTransform(QTransform().scale(scale, scale))
    view.scene_model.prepare_preview_device(view.transform(), scale, pixel_dpr=1.0)
    origin = controller._scene_point(item, item.points[0])
    source = QRectF(origin.x() - 20.0, origin.y() - 20.0, 40.0, 40.0)
    assert _render_red_scene_pixels(view, scale, source) == []
    graphics = controller.items[item.id]
    assert graphics not in view.scene_model.scene.items(origin)
    assert controller.hit_item(QPointF(view.mapFromScene(origin))) is None


@pytest.mark.parametrize(
    ("scale_x", "scale_y", "px_per_mm", "delta", "expected_ink"),
    [
        (10.0, 10.0, 0.1, 2e-10, True),
        (10.0, 10.0, None, 2e-10, True),
        (1.0, 10.0, 0.5, 2e-10, True),
        (10.0, 1.0, 0.5, 2e-10, True),
        (20.0, 20.0, 10.0, 2e-10, True),
        (0.1, 0.1, 10.0, 2e-10, False),
        (10.0, 10.0, 10.0, 0.0, False),
        (10.0, 10.0, 10.0, 1e-12, False),
    ],
)
def test_arrow_visibility_uses_the_same_full_device_transform_as_paint(
    view: CanvasView,
    scale_x: float,
    scale_y: float,
    px_per_mm: float | None,
    delta: float,
    expected_ink: bool,
) -> None:
    width_mm = view.canvas.size.width_mm
    height_mm = view.canvas.size.height_mm
    item = ReportAnnotation.create(
        "arrow",
        ((0.5, 0.5), (0.5 + delta / width_mm, 0.5 + delta / height_mm)),
        plot_id="plot-demo",
        coordinate_space="canvas",
        stroke_color="#FF0000",
        stroke_width_pt=2.0,
    )
    controller = view.annotation_controller
    controller.history = controller.history.add(item)
    controller._sync_items()
    graphics = controller.items[item.id]
    viewport_transform = QTransform(
        scale_x,
        0.0,
        0.0,
        scale_y,
        10.0 - width_mm * 0.5 * scale_x,
        10.0 - height_mm * 0.5 * scale_y,
    )
    view.scene_model.prepare_preview_device(
        viewport_transform,
        px_per_mm if px_per_mm is not None else 10.0,
        pixel_dpr=2.0 if scale_x == 20.0 else 1.0,
    )
    if px_per_mm is None:
        # 可见性只依赖完整设备变换；标量样式比例缺失时也不能推翻它。
        graphics.device_px_per_mm = None
    assert graphics.has_visible_ink() is expected_ink
    assert graphics.boundingRect().isEmpty() is not expected_ink
    assert graphics.shape().isEmpty() is not expected_ink

    image = QImage(24, 24, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setTransform(graphics.device_transform)
        graphics.paint(painter, None)
    finally:
        painter.end()
    red_pixels = sum(
        1
        for y in range(image.height())
        for x in range(image.width())
        if (
            lambda color: (
                color.red() > 0
                and color.green() == 0
                and color.blue() == 0
                and color.alpha() > 0
            )
        )(image.pixelColor(x, y))
    )
    assert bool(red_pixels) is expected_ink


@pytest.mark.parametrize("delta", [0.0, 2e-10])
def test_unprepared_arrow_visibility_is_conservative(delta: float) -> None:
    graphics = AnnotationItem(
        ReportAnnotation.create(
            "arrow",
            ((0.5, 0.5), (0.5 + delta, 0.5)),
            plot_id="plot-demo",
            coordinate_space="canvas",
        ),
        canvas_size_mm=(1.0, 1.0),
    )
    assert graphics.device_transform is None
    assert graphics.physical_device_transform is None
    assert graphics.has_visible_ink() is (delta > 0.0)
    assert graphics.boundingRect().isEmpty() is (delta == 0.0)
    assert graphics.shape().isEmpty() is (delta == 0.0)

    image = QImage(24, 24, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.scale(10.0, 10.0)
        graphics.paint(painter, None)
    finally:
        painter.end()
    red_pixels = sum(
        image.pixelColor(x, y).alpha() > 0
        for y in range(image.height())
        for x in range(image.width())
    )
    assert bool(red_pixels) is (delta > 0.0)


@pytest.mark.parametrize(("pixel_dpr", "expected_ink"), [(1.0, False), (2.0, True)])
def test_arrow_visibility_uses_physical_device_distance(
    pixel_dpr: float,
    expected_ink: bool,
) -> None:
    graphics = AnnotationItem(
        ReportAnnotation.create(
            "arrow",
            ((0.5, 0.5), (0.5 + 1e-9, 0.5)),
            plot_id="plot-demo",
            coordinate_space="canvas",
            stroke_color="#FF0000",
        ),
        canvas_size_mm=(1.0, 1.0),
    )
    logical = QTransform().scale(0.6, 0.6)
    physical = QTransform().scale(0.6 * pixel_dpr, 0.6 * pixel_dpr)
    graphics.set_device_transform(1.0, logical, physical)
    assert graphics.has_visible_ink() is expected_ink

    image = QImage(24, 24, QImage.Format.Format_ARGB32)
    image.setDevicePixelRatio(pixel_dpr)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setTransform(logical)
        assert painter.deviceTransform() == physical
        graphics.paint(painter, None)
    finally:
        painter.end()
    red_pixels = sum(
        image.pixelColor(x, y).alpha() > 0
        for y in range(image.height())
        for x in range(image.width())
    )
    assert bool(red_pixels) is expected_ink


@pytest.mark.parametrize("kind", ["text", "rect", "arrow"])
@pytest.mark.parametrize("reverse_axes", [False, True])
def test_nonuniform_render_ink_is_bounded_hit_and_indexed(
    qtbot,
    kind: str,
    reverse_axes: bool,
) -> None:
    from src.core.export_models import (
        CanvasPreset,
        CanvasSpec,
        LengthUnit,
        PlotFrame,
        Size2D,
    )

    snapshot = make_export_snapshot(source_width_px=800.0, source_height_px=600.0)
    spec = CanvasSpec(
        size=Size2D(30.0, 20.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=False,
        plot_frame=PlotFrame(1.666667, 0.0, 26.666666, 20.0),
        background=BackgroundMode.TRANSPARENT,
        scale_styles=False,
    )
    widget = CanvasView(snapshot, spec)
    qtbot.addWidget(widget)
    widget.resize(900, 620)
    widget.show()
    widget.fit_canvas()
    qtbot.waitExposed(widget)
    controller = widget.annotation_controller
    kwargs = {"text": "gypQjÁÅ", "font_size_pt": 18.0} if kind == "text" else {}
    if kind == "rect":
        kwargs.update(fill_color="#FF0000", fill_alpha=255)
    # 反向 X 轴会翻转文字伸出方向；选对称锚点，确保被测文字中心仍位于
    # PlotItem 裁剪框内，而不是把“正确拒绝裁剪外命中”误判成回归。
    text_x = 48.0 if reverse_axes else 2.0
    text_y = 45.0 if reverse_axes else 55.0
    points = ((text_x, text_y),) if kind == "text" else ((20.0, 40.0), (40.0, 58.0))
    annotation = ReportAnnotation.create(
        kind,
        points,
        plot_id="plot-demo",
        coordinate_space="data",
        stroke_color="#FF0000",
        stroke_width_pt=8.0 if kind == "arrow" else 1.0,
        **kwargs,
    )
    controller.history = controller.history.add(annotation)
    controller._sync_items()
    graphics = controller.items[annotation.id]
    old_transform = graphics.device_transform
    box = widget.scene_model.plot_items[annotation.plot_id].getViewBox()
    # pyqtgraph 会把降序范围规范为升序；反向轴必须显式 invert。
    box.setXRange(0, 50, padding=0.0)
    box.setYRange(35, 65, padding=0.0)
    if reverse_axes:
        box.invertX(True)
        box.invertY(True)
    assert box.xInverted() is reverse_axes
    assert box.yInverted() is reverse_axes
    fresh_transform = graphics.deviceTransform(widget.viewportTransform())
    assert fresh_transform != old_transform
    assert (fresh_transform.m11() > 0.0) is (not reverse_axes)
    assert (fresh_transform.m22() < 0.0) is (not reverse_axes)
    assert graphics.device_transform == fresh_transform

    # 范围变化后、下一次 paint 前，命中就必须使用新几何缓存。
    if kind == "text":
        _lines, left, top, width, height, _line_height = annotation_text_device_layout(
            annotation,
            max(widget.transform().m11(), 1e-6),
        )
        device_center = fresh_transform.map(QPointF(*points[0])) + QPointF(
            left + width / 2.0,
            top + height / 2.0,
        )
        inverse, ok = fresh_transform.inverted()
        assert ok
        local_center = inverse.map(device_center)
    else:
        local_center = QPointF(
            (points[0][0] + points[-1][0]) / 2.0,
            (points[0][1] + points[-1][1]) / 2.0,
        )
    immediate_scene_point = graphics.mapToScene(local_center)
    assert (
        controller.hit_item(QPointF(widget.mapFromScene(immediate_scene_point)))
        == annotation
    )

    scale_x, scale_y = 1.0, 10.0
    image = QImage(30, 200, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    try:
        CanvasPainter(widget.scene_model, widget.canvas, output).paint(
            painter, scale_x, scale_y
        )
    finally:
        painter.end()
    red_pixels = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if (
            lambda color: (
                color.red() > 200
                and color.green() < 50
                and color.blue() < 50
                and color.alpha() > 20
            )
        )(image.pixelColor(x, y))
    ]
    assert red_pixels
    for x, y in red_pixels:
        scene_point = QPointF((x + 0.5) / scale_x, (y + 0.5) / scale_y)
        assert graphics.sceneBoundingRect().contains(scene_point)
        assert (
            controller.hit_item(QPointF(widget.mapFromScene(scene_point))) == annotation
        )
        assert graphics in widget.scene_model.scene.items(scene_point)


def test_real_text_tail_pixel_is_hit(view: CanvasView) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "text",
        ((0.2, 0.2),),
        plot_id="plot-demo",
        text="gypQjÁÅ",
        font_size_pt=18.0,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    scale = 1.459
    view.setTransform(QTransform().scale(scale, scale))
    view.scene_model.prepare_preview_device(view.transform(), scale, pixel_dpr=1.0)
    render_item = AnnotationItem(
        item,
        canvas_size_mm=(
            view.canvas.size.width_mm,
            view.canvas.size.height_mm,
        ),
    )
    render_item.set_device_transform(scale, QTransform().scale(scale, scale))
    image = QImage(900, 260, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.scale(scale, scale)
        render_item.paint(painter, None)
    finally:
        painter.end()
    visible = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() > 20
    ]
    assert visible
    tail_pixel = max(visible, key=lambda point: point[0])
    tail_scene = QPointF(
        (tail_pixel[0] + 0.5) / scale,
        (tail_pixel[1] + 0.5) / scale,
    )
    position = QPointF(view.mapFromScene(tail_scene))
    assert controller.hit_item(position) == item


def test_bold_text_hit_covers_latin_tail(view: CanvasView) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "text",
        ((0.2, 0.2),),
        plot_id="plot-demo",
        text="gypQjÁÅ",
        font_size_pt=18.0,
        font_bold=True,
    )
    controller.history = controller.history.add(item)
    controller._sync_items()
    scale = 4.0
    bold_width = annotation_text_device_layout(item, scale)[3]
    plain_width = annotation_text_device_layout(
        replace(item, font_bold=False), scale
    )[3]
    assert bold_width > plain_width + 2.0, "前置：粗体排版必须比常规宽出 padding"
    view.setTransform(QTransform().scale(scale, scale))
    view.scene_model.prepare_preview_device(view.transform(), scale, pixel_dpr=1.0)
    render_item = AnnotationItem(
        item,
        canvas_size_mm=(
            view.canvas.size.width_mm,
            view.canvas.size.height_mm,
        ),
    )
    render_item.set_device_transform(scale, QTransform().scale(scale, scale))
    image = QImage(900, 260, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.scale(scale, scale)
        render_item.paint(painter, None)
    finally:
        painter.end()
    visible = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() > 20
    ]
    assert visible
    tail_pixel = max(visible, key=lambda point: point[0])
    tail_scene = QPointF(
        (tail_pixel[0] + 0.5) / scale,
        (tail_pixel[1] + 0.5) / scale,
    )
    position = QPointF(view.mapFromScene(tail_scene))
    assert controller.hit_item(position) == item


def test_clip_edge_visible_and_hidden_pixels_match_hit(view: CanvasView, qtbot) -> None:
    controller = view.annotation_controller
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    clip = box.sceneBoundingRect()
    first = box.mapSceneToView(QPointF(clip.center().x() - 5.0, clip.bottom() - 10.0))
    second = box.mapSceneToView(QPointF(clip.center().x() + 5.0, clip.bottom() + 10.0))
    annotation = ReportAnnotation.create(
        "rect",
        ((first.x(), first.y()), (second.x(), second.y())),
        plot_id="plot-demo",
        coordinate_space="data",
        stroke_color="#FF0000",
        fill_color="#FF0000",
        fill_alpha=255,
    )
    controller.history = controller.history.add(annotation)
    controller._sync_items()
    view.setTransform(QTransform().scale(2.0, 2.0))
    view.scene_model.prepare_preview_device(view.transform(), 2.0, pixel_dpr=1.0)
    qtbot.wait(20)

    bottom_viewport = view.mapFromScene(QPointF(clip.center().x(), clip.bottom())).y()
    column = round(view.mapFromScene(clip.center()).x())
    image = view.viewport().grab().toImage()
    dpr = image.devicePixelRatio()
    for row, expected in (
        (int(bottom_viewport // 1) - 1, annotation),
        (int(bottom_viewport // 1) + 1, None),
    ):
        color = image.pixelColor(round(column * dpr), round(row * dpr))
        visible = color.red() > 100 and color.green() < 50 and color.alpha() > 20
        assert visible is (expected is not None)
        assert controller.hit_item(QPointF(column, row)) == expected


@pytest.mark.parametrize("font_size_pt", [8.0, 12.0, 18.0, 48.0])
@pytest.mark.parametrize("scale", [0.5, 1.459, 10.0])
def test_text_bounding_rect_contains_accented_ink(font_size_pt: float, scale: float):
    item = AnnotationItem(
        ReportAnnotation.create(
            "text",
            ((10.0, 20.0),),
            plot_id="plot-demo",
            coordinate_space="data",
            text="gypQjÁÅ",
            font_size_pt=font_size_pt,
        )
    )
    transform = QTransform()
    transform.scale(scale, scale)
    item.set_device_transform(scale, transform)
    image = QImage(900, 260, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setTransform(transform)
        item.paint(painter, None)
    finally:
        painter.end()
    points = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() > 20
    ]
    assert points
    bounds = transform.mapRect(item.boundingRect())
    assert min(x for x, _y in points) >= bounds.left() - 1.0
    assert max(x for x, _y in points) <= bounds.right() + 1.0
    assert min(y for _x, y in points) >= bounds.top() - 1.0
    assert max(y for _x, y in points) <= bounds.bottom() + 1.0


def _arrow_shaft_span(scale: float) -> int:
    item = AnnotationItem(
        ReportAnnotation.create(
            "arrow",
            ((5.0, 5.0), (15.0, 5.0)),
            plot_id="plot-demo",
            stroke_width_pt=1.0,
        )
    )
    image = QImage(round(25 * scale), round(12 * scale), QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.scale(scale, scale)
        item.paint(painter, None)
    finally:
        painter.end()
    x = round(10.0 * scale)
    rows = [
        y
        for y in range(image.height())
        if (lambda c: c.blue() > 180 and c.alpha() > 100)(image.pixelColor(x, y))
    ]
    return max(rows) - min(rows) + 1 if rows else 0


def test_annotation_stroke_uses_absolute_point_size() -> None:
    # 100 px/mm 对应 2540 DPI；1 pt 必须画成 25.4/72*100 = 35.28 px。
    assert _arrow_shaft_span(100.0) == pytest.approx(35.28, abs=2.0)


def test_arrow_head_has_fixed_physical_size_under_device_scaling() -> None:
    small = _arrow_head_span(10.0)
    large = _arrow_head_span(20.0)
    assert small > 0
    assert large == pytest.approx(small * 2, abs=2.0)


def _select_only(view: CanvasView, item: ReportAnnotation) -> None:
    controller = view.annotation_controller
    controller.history = controller.history.replace((item,))
    controller.selected_id = item.id
    controller._sync_items()
    controller.selection_changed.emit(item)


def _assert_point_close(actual: QPointF, expected: QPointF) -> None:
    assert actual.x() == pytest.approx(expected.x(), abs=1e-7)
    assert actual.y() == pytest.approx(expected.y(), abs=1e-7)


@pytest.mark.parametrize(
    ("kind", "points"),
    [
        ("text", ((20.0, 50.0),)),
        ("arrow", ((20.0, 45.0), (40.0, 55.0))),
        ("rect", ((20.0, 45.0), (40.0, 55.0))),
        ("ellipse", ((20.0, 45.0), (40.0, 55.0))),
        ("line", ((20.0, 45.0), (40.0, 55.0))),
        ("polyline", ((20.0, 45.0), (30.0, 55.0), (40.0, 50.0))),
        ("target", ((20.0, 50.0),)),
    ],
)
def test_anchor_switch_preserves_scene_geometry_and_is_one_undo_step(
    view: CanvasView, kind: str, points: tuple[tuple[float, float], ...]
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        kind,
        points,
        plot_id="plot-demo",
        coordinate_space="data",
        text="Demo" if kind == "text" else "",
    )
    _select_only(view, item)
    before_steps = controller.history.undo_steps
    before = tuple(controller._scene_point(item, point) for point in item.points)

    assert controller.switch_anchor("canvas")
    canvas_item = controller.selected
    assert canvas_item is not None
    assert canvas_item.coordinate_space.value == canvas_item.anchor.value == "canvas"
    assert controller.history.undo_steps == before_steps + 1
    for old, point in zip(before, canvas_item.points, strict=True):
        _assert_point_close(controller._scene_point(canvas_item, point), old)

    assert controller.switch_anchor("canvas")
    assert controller.history.undo_steps == before_steps + 1, "无变化切换不得写入历史"
    controller.undo()
    assert controller.selected == item
    controller.redo()
    assert controller.selected == canvas_item
    assert controller.switch_anchor("data")
    data_item = controller.selected
    assert data_item is not None
    assert data_item.coordinate_space.value == data_item.anchor.value == "data"
    for old, point in zip(before, data_item.points, strict=True):
        _assert_point_close(controller._scene_point(data_item, point), old)
    assert controller.history.undo_steps == before_steps + 2


def test_anchor_combo_converts_through_controller(view: CanvasView, qtbot) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "target", ((25.0, 50.0),), plot_id="plot-demo", coordinate_space="data"
    )
    _select_only(view, item)
    before_steps = controller.history.undo_steps
    panel = AnnotationPanel()
    qtbot.addWidget(panel)
    panel.show()
    panel.anchor_requested.connect(controller.switch_anchor)
    panel.set_selection(item)
    assert panel.anchor_combo.currentData() == "data"

    panel.anchor_combo.setCurrentIndex(panel.anchor_combo.findData("canvas"))

    assert controller.selected is not None
    assert controller.selected.anchor.value == "canvas"
    assert panel.anchor_combo.currentData() == "canvas"
    assert controller.history.undo_steps == before_steps + 1


def test_out_of_canvas_data_anchor_switch_is_rejected_without_history(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "target", ((25.0, 50.0),), plot_id="plot-demo", coordinate_space="data"
    )
    _select_only(view, item)
    messages: list[str] = []
    controller.message.connect(messages.append)
    box = view.scene_model.plot_items[item.plot_id].getViewBox()
    box.setXRange(200.0, 300.0, padding=0.0)
    box.setYRange(40.0, 60.0, padding=0.0)
    before = controller.history

    assert any("超出当前视图" in message for message in messages)
    assert not controller.switch_anchor("canvas")
    assert controller.history is before
    assert controller.selected == item
    assert any("不能切换为画布锚" in message for message in messages)


def test_anchor_switch_rejects_target_clip_without_history(view: CanvasView) -> None:
    controller = view.annotation_controller
    canvas = view.canvas
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    outside_scene = QPointF(
        box.sceneBoundingRect().left() - 10.0,
        box.sceneBoundingRect().center().y(),
    )
    item = ReportAnnotation.create(
        "target",
        (
            (
                outside_scene.x() / canvas.size.width_mm,
                outside_scene.y() / canvas.size.height_mm,
            ),
        ),
        plot_id="plot-demo",
        coordinate_space="canvas",
    )
    _select_only(view, item)
    before = controller.history

    assert not controller.switch_anchor("data")
    assert controller.history is before
    assert controller.selected == item
    assert controller.items[item.id].annotation.anchor.value == "canvas"


def test_failed_anchor_switch_keeps_uncommitted_text_and_history(
    view: CanvasView, qtbot
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "text",
        ((25.0, 50.0),),
        plot_id="plot-demo",
        coordinate_space="data",
        text="old",
    )
    _select_only(view, item)
    center = controller._item_scene_rect(item).center()
    QTest.mouseDClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_position(view, center)
    )
    editor = controller._editor
    assert editor is not None and editor.toPlainText() == "old"
    editor.setPlainText("old new")
    before = controller.history
    box = view.scene_model.plot_items[item.plot_id].getViewBox()
    box.setXRange(200.0, 300.0, padding=0.0)
    box.setYRange(40.0, 60.0, padding=0.0)

    assert not controller.switch_anchor("canvas")
    assert controller._editor is editor
    assert editor.isVisible()
    assert editor.toPlainText() == "old new"
    assert controller.history is before
    assert controller.selected.text == "old"
    QTest.keyClick(editor, Qt.Key.Key_Escape)
    qtbot.wait(1)


def test_range_and_canvas_changes_recompute_both_anchor_spaces(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    data_item = ReportAnnotation.create(
        "target", ((25.0, 50.0),), plot_id="plot-demo", coordinate_space="data"
    )
    canvas_item = ReportAnnotation.create(
        "target", ((0.25, 0.5),), plot_id="plot-demo", coordinate_space="canvas"
    )
    controller.history = controller.history.replace((data_item, canvas_item))
    controller._sync_items()
    box = view.scene_model.plot_items[data_item.plot_id].getViewBox()
    data_before = controller._scene_point(data_item, data_item.points[0])
    canvas_before = controller._scene_point(canvas_item, canvas_item.points[0])

    box.setXRange(0.0, 50.0, padding=0.0)
    box.setYRange(40.0, 60.0, padding=0.0)

    data_after_range = controller._scene_point(data_item, data_item.points[0])
    canvas_after_range = controller._scene_point(canvas_item, canvas_item.points[0])
    assert data_after_range != data_before
    _assert_point_close(canvas_after_range, canvas_before)

    view.set_canvas(
        CanvasSpec(
            size=Size2D(60.0, 30.0),
            preset=CanvasPreset.CUSTOM,
            unit=LengthUnit.MM,
            ratio_locked=False,
            plot_frame=PlotFrame(0.0, 0.0, 60.0, 30.0),
            background=BackgroundMode.TRANSPARENT,
        )
    )
    new_box = view.scene_model.plot_items[data_item.plot_id].getViewBox()
    _assert_point_close(
        new_box.mapSceneToView(controller._scene_point(data_item, data_item.points[0])),
        QPointF(25.0, 50.0),
    )
    _assert_point_close(
        controller._scene_point(canvas_item, canvas_item.points[0]), QPointF(15.0, 15.0)
    )
    assert controller.items[data_item.id].annotation == data_item
    assert controller.items[canvas_item.id].annotation == canvas_item


def _red_ink_span(image: QImage) -> int:
    _support, red = _red_pixel_masks(image)
    assert red
    return max(x for x, _y in red) - min(x for x, _y in red) + 1


@pytest.mark.parametrize("coordinate_space", ["data", "canvas"])
def test_marker_physical_size_survives_dpi_and_canvas_resize(
    view: CanvasView, coordinate_space: str
) -> None:
    point = (25.0, 50.0) if coordinate_space == "data" else (0.25, 0.5)
    item = ReportAnnotation.create(
        "target",
        (point,),
        plot_id="plot-demo",
        coordinate_space=coordinate_space,
        stroke_color="#FF0000",
        stroke_width_pt=1.0,
        marker_size_pt=8.0,
    )
    _select_only(view, item)

    def render(dpi: float) -> QImage:
        output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=dpi)
        return CanvasPainter(view.scene_model, view.canvas, output).render_png_image()

    low = _red_ink_span(render(72.0))
    high = _red_ink_span(render(144.0))
    # 8 pt 标靶在 72/144 DPI 下直径为 8/16 px；抗锯齿与 1 pt 描边
    # 会让强红色支持带各扩张约 1–3 px，因此同时检查绝对尺寸与 DPI 增量。
    assert low == pytest.approx(8.0, abs=3.0)
    assert high == pytest.approx(16.0, abs=3.0)
    assert high - low == pytest.approx(8.0, abs=2.5)

    view.set_canvas(
        replace(
            view.canvas,
            size=Size2D(60.0, 30.0),
            plot_frame=PlotFrame(0.0, 0.0, 60.0, 30.0),
        )
    )
    resized = _red_ink_span(render(72.0))
    assert resized == pytest.approx(low, abs=1.5)


# -- 自由标记（sketch）：视口采样 → 识别 → 逆映射 → 提交 -----------------


def _sketch_stroke(view: CanvasView, points: list[QPoint], *, steps: int = 8) -> None:
    """按视口坐标发送一条笔迹；每段插值成多个 move，模拟真实采样。"""

    _send_mouse(view, QEvent.Type.MouseButtonPress, points[0])
    previous = points[0]
    for target in points[1:]:
        for step in range(1, steps + 1):
            _send_mouse(
                view,
                QEvent.Type.MouseMove,
                QPoint(
                    round(previous.x() + (target.x() - previous.x()) * step / steps),
                    round(previous.y() + (target.y() - previous.y()) * step / steps),
                ),
            )
        previous = target
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        points[-1],
        buttons=Qt.MouseButton.NoButton,
    )


def _square_path(center: QPoint, half: int = 100, *, edge_start: bool = True):
    left, top = center.x() - half, center.y() - half
    right, bottom = center.x() + half, center.y() + half
    corners = [
        QPoint(right, top),
        QPoint(right, bottom),
        QPoint(left, bottom),
        QPoint(left, top),
    ]
    if edge_start:
        # 从上方边中起笔：边中 → 右上 → 右下 → 左下 → 左上 → 边中
        start = QPoint(center.x(), top)
        return [start, *corners, start]
    return [*corners, corners[0]]


def _plot_rect(view: CanvasView) -> QRectF:
    box = view.scene_model.plot_items["plot-demo"].getViewBox().sceneBoundingRect()
    return view.mapFromScene(box).boundingRect()


def test_sketch_shortcut_sets_tool_and_message(view: CanvasView) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)

    QTest.keyClick(view, Qt.Key.Key_K)

    assert controller.tool == "sketch"
    assert "当前工具：自由标记" in messages


def test_sketch_square_from_edge_midpoint_commits_rect(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    controller.set_tool("sketch")
    center = view.viewport().rect().center()

    _sketch_stroke(view, _square_path(center, edge_start=True))

    assert len(controller.history.items) == 1
    item = controller.history.items[0]
    assert item.kind == "rect"
    assert controller.selected_id == item.id
    assert "已识别：正方形" in messages
    assert controller.tool == "select"
    assert controller.history.undo_steps == 1

    QTest.keyClick(view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert controller.history.items == ()


def test_sketch_fallback_polyline_is_editable(view: CanvasView) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    controller.set_tool("sketch")
    center = view.viewport().rect().center()
    zigzag = [
        QPoint(center.x() - 120 + 30 * index, center.y() + (-60 if index % 2 else 40))
        for index in range(9)
    ]

    _sketch_stroke(view, zigzag)

    item = controller.history.items[0]
    assert item.kind == "polyline"
    assert 2 <= len(item.points) <= 64
    assert "未识别为标准形状，已保留为折线" in messages

    scene_point = controller._scene_point(item, item.points[0])
    start = view.mapFromScene(scene_point)
    _drag(
        view,
        QPoint(round(start.x()), round(start.y())),
        QPoint(round(start.x()) + 12, round(start.y()) + 6),
    )
    assert controller.history.items[0].points != item.points
    assert controller.history.undo_steps == 2


def test_sketch_escape_and_page_outside_release_leave_no_item(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    controller.set_tool("sketch")
    center = view.viewport().rect().center()
    outside_page = QPoint(center.x(), 3)

    _send_mouse(view, QEvent.Type.MouseButtonPress, center)
    _send_mouse(view, QEvent.Type.MouseMove, outside_page)
    assert controller._gesture is not None, "页外移动不冻结手势"
    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert controller._gesture is None
    assert controller.sketch_points == ()
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        outside_page,
        buttons=Qt.MouseButton.NoButton,
    )
    assert controller.history.items == ()

    controller.set_tool("sketch")
    _send_mouse(view, QEvent.Type.MouseButtonPress, center)
    _send_mouse(view, QEvent.Type.MouseMove, outside_page)
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        outside_page,
        buttons=Qt.MouseButton.NoButton,
    )
    assert controller.history.items == ()
    assert messages[-1] in {"笔迹太短", "笔迹太小（视为误触）"}


def test_sketch_continuous_mode_keeps_tool(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("sketch")
    controller.set_continuous(True)
    center = view.viewport().rect().center()

    _sketch_stroke(view, _square_path(center))
    assert len(controller.history.items) == 1
    assert controller.tool == "sketch"

    _sketch_stroke(view, _square_path(QPoint(center.x() + 130, center.y() + 130), 80))
    assert len(controller.history.items) == 2
    assert controller.tool == "sketch"


def test_sketch_preview_points_are_viewport_and_cleared(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("sketch")
    center = view.viewport().rect().center()
    start = QPoint(center.x() - 80, center.y() - 80)

    _send_mouse(view, QEvent.Type.MouseButtonPress, start)
    for step in range(1, 6):
        _send_mouse(
            view, QEvent.Type.MouseMove, QPoint(start.x() + step * 20, start.y() + 10)
        )

    assert len(controller.sketch_points) > 2
    assert controller.draft is None
    # 预览点列是视口逻辑 px：首点就是按下位置本身。
    assert controller.sketch_points[0].toPoint() == start

    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        QPoint(start.x() + 100, start.y() + 10),
        buttons=Qt.MouseButton.NoButton,
    )
    assert controller.sketch_points == ()


def test_sketch_shortcut_is_isolated_in_text_editor(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 50, 50)
    )
    editor = controller._editor
    assert editor is not None

    QTest.keyClick(editor, Qt.Key.Key_K)

    assert controller.tool == "text"
    assert editor.toPlainText().endswith("k")


def test_sketch_per_plot_limit_does_not_raise(view: CanvasView) -> None:
    from src.core.report_annotation import MAX_ANNOTATIONS_PER_PLOT

    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    for index in range(MAX_ANNOTATIONS_PER_PLOT):
        item = ReportAnnotation.create(
            "line",
            ((20.0 + index * 0.01, 40.0), (21.0 + index * 0.01, 45.0)),
            plot_id="plot-demo",
        )
        controller.history = controller.history.add(item)
    controller._sync_items()
    controller.set_tool("sketch")
    center = view.viewport().rect().center()

    _sketch_stroke(view, _square_path(center))

    assert len(controller.history.items) == MAX_ANNOTATIONS_PER_PLOT
    assert messages[-1] == f"每个子图最多 {MAX_ANNOTATIONS_PER_PLOT} 条标注"


def test_sketch_crossing_out_of_plot_creates_canvas_annotation(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    controller.set_tool("sketch")
    plot_rect = _plot_rect(view)
    y = round(plot_rect.center().y())
    start = QPoint(round(plot_rect.left()) + 20, y)
    blank_right = QPoint(view.viewport().width() - 40, y)

    _send_mouse(view, QEvent.Type.MouseButtonPress, start)
    x = start.x()
    while x < blank_right.x():
        x = min(blank_right.x(), x + 40)
        _send_mouse(view, QEvent.Type.MouseMove, QPoint(x, y))
    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        blank_right,
        buttons=Qt.MouseButton.NoButton,
    )

    item = controller.history.items[0]
    assert item.anchor.value == "canvas"
    assert item.plot_id == "plot-demo", "宿主子图保留，便于必要时切回数据锚"
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in item.points)
    assert messages[-1] == "已跨出子图，整条标注按画布锚创建"


def test_sketch_can_start_in_blank_page_as_unbound_canvas_annotation(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("sketch")
    center = _blank_position(view)
    size = 40

    _sketch_stroke(
        view,
        [
            center,
            QPoint(center.x() + size, center.y()),
            QPoint(center.x() + size, center.y() + size),
            QPoint(center.x(), center.y() + size),
            center,
        ],
    )

    item = controller.history.items[0]
    assert item.anchor.value == "canvas"
    assert item.plot_id == "", "空白起笔的标注不绑定任何子图"
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in item.points)


def test_shape_and_polyline_crossing_into_blank_page_use_canvas_anchor(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)

    controller.set_tool("rect")
    _drag(view, _data_position(view, 40, 50), _blank_position(view))
    rect = controller.history.items[0]
    assert rect.kind == "rect" and rect.anchor.value == "canvas"
    assert rect.plot_id == "plot-demo"
    assert messages[-1] == "已跨出子图，整条标注按画布锚创建"

    controller.set_tool("polyline")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 20, 45)
    )
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_blank_position(view)
    )
    QTest.keyClick(view, Qt.Key.Key_Return)
    polyline = controller.history.items[1]
    assert polyline.kind == "polyline" and polyline.anchor.value == "canvas"
    assert len(polyline.points) == 2


def test_canvas_anchor_rect_corner_resize_is_a_real_gesture(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("rect")
    _drag(view, _data_position(view, 40, 50), _blank_position(view))
    drawn = controller.history.items[0]
    assert drawn.anchor.value == "canvas"

    handle = controller.handle_rects()["br"].center()
    start = QPoint(round(handle.x()), round(handle.y()))
    _drag(view, start, start + QPoint(-30, -20))

    resized = controller.history.items[0]
    assert resized.points[0] == drawn.points[0]
    assert resized.points[1][0] < drawn.points[1][0]
    assert resized.points[1][1] < drawn.points[1][1]
    assert controller.history.undo_steps == 2, "一次缩放只能增加一步"


def test_rect_tr_corner_resize_uses_visual_corner_not_storage_order(
    view: CanvasView,
) -> None:
    """反向绘制后 tr 手柄仍应抓视觉右上角，而不是按存储顺序抓端点。"""
    controller = view.annotation_controller
    controller.set_tool("rect")
    _drag(view, _data_position(view, 45, 55), _data_position(view, 20, 40))
    drawn = controller.history.items[0]

    handle = controller.handle_rects()["tr"].center()
    start = QPoint(round(handle.x()), round(handle.y()))
    _drag(view, start, start + QPoint(-20, 12))

    resized = controller.history.items[0]
    assert resized.points[0] != resized.points[1], "矩形不能塌成零面积"
    assert resized.points[1] == pytest.approx(drawn.points[1], abs=0.1)
    assert resized.points[0][0] < drawn.points[0][0]
    assert resized.points[0][1] < drawn.points[0][1]


def test_canvas_anchor_resize_clamps_to_page_instead_of_raising(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("rect")
    _drag(view, _data_position(view, 40, 50), _blank_position(view))
    drawn = controller.history.items[0]
    assert drawn.anchor.value == "canvas"

    outside = QPoint(4, 4)
    assert view.viewport().rect().contains(outside)
    assert not view.canvas_scene_rect().contains(view.mapToScene(outside))

    handle = controller.handle_rects()["br"].center()
    start = QPoint(round(handle.x()), round(handle.y()))
    _drag(view, start, outside)

    resized = controller.history.items[0]
    assert resized.points != drawn.points
    assert resized.points[1] == (0.0, 0.0), "越界角点应收敛到页面边界"


def test_canvas_anchor_polyline_vertex_drag_moves_only_that_vertex(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("polyline")
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_data_position(view, 20, 45)
    )
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_blank_position(view)
    )
    QTest.keyClick(view, Qt.Key.Key_Return)
    polyline = controller.history.items[0]
    assert polyline.anchor.value == "canvas"

    handle = controller.handle_rects()["vertex-0"].center()
    start = QPoint(round(handle.x()), round(handle.y()))
    _drag(view, start, start + QPoint(0, 24))

    moved = controller.history.items[0]
    assert moved.points[0] != polyline.points[0]
    assert moved.points[1] == polyline.points[1]


def test_draft_preview_paints_in_data_and_canvas_space(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("rect")

    start = _data_position(view, 30, 50)
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(30, 20))
    assert controller.draft is not None
    assert controller.draft_space == "data"
    _paint_foreground(view)
    QTest.mouseRelease(
        view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(30, 20)
    )

    start = _blank_position(view)
    controller.set_tool("rect")
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), start + QPoint(30, 20))
    assert controller.draft is not None
    assert controller.draft_space == "canvas"
    _paint_foreground(view)
    QTest.mouseRelease(
        view.viewport(), Qt.MouseButton.LeftButton, pos=start + QPoint(30, 20)
    )


def test_text_can_start_in_blank_page_as_unbound_canvas_anchor(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    controller.set_tool("text")

    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_blank_position(view)
    )
    editor = controller._editor
    assert editor is not None
    editor.setPlainText("说明")
    controller._commit_editor()

    item = controller.history.items[0]
    assert item.kind == "text" and item.anchor.value == "canvas"
    assert item.plot_id == ""


def test_unbound_canvas_annotation_is_rendered_without_plot(
    view: CanvasView,
) -> None:
    controller = view.annotation_controller
    item = ReportAnnotation.create(
        "line", ((0.1, 0.2), (0.9, 0.9)), coordinate_space="canvas"
    )
    controller.history = controller.history.add(item)
    controller._sync_items()

    graphics = controller.items[item.id]
    assert graphics.annotation.plot_id == ""
    assert graphics.parentItem() is view.scene_model._canvas_annotation_group


def test_sketch_inherits_current_style(view: CanvasView) -> None:
    from src.core.report_annotation import DEFAULT_FILL_ALPHA, AnnotationStyle

    controller = view.annotation_controller
    controller.style = AnnotationStyle(
        stroke_color="#B42318",
        stroke_width_pt=2.0,
        stroke_dash="dash",
        fill_color="#18864B",
        fill_alpha=32,
    )
    controller.set_tool("sketch")
    center = view.viewport().rect().center()

    _sketch_stroke(view, _square_path(center))
    rect = controller.history.items[0]
    assert rect.kind == "rect"
    assert rect.stroke_color == "#B42318"
    assert rect.stroke_width_pt == 2.0
    assert rect.stroke_dash == "dash"
    assert rect.fill_color == "#18864B"
    assert rect.fill_alpha == 32

    controller.set_tool("sketch")
    _sketch_stroke(
        view,
        [
            QPoint(center.x() - 150, center.y() - 140),
            QPoint(center.x(), center.y() - 155),
            QPoint(center.x() + 150, center.y() - 170),
        ],
    )
    line = controller.history.items[1]
    assert line.kind == "line"
    assert line.stroke_color == "#B42318"
    assert line.stroke_width_pt == 2.0
    assert line.stroke_dash == "dash"
    assert line.fill_color is None
    assert line.fill_alpha == DEFAULT_FILL_ALPHA


def _send_wheel(
    view: CanvasView,
    position: QPoint,
    delta_y: int,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    pos = QPointF(position)
    event = QWheelEvent(
        pos,
        QPointF(view.viewport().mapToGlobal(position)),
        QPoint(0, 0),
        QPoint(0, delta_y),
        Qt.MouseButton.NoButton,
        modifiers,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QCoreApplication.sendEvent(view.viewport(), event)


def test_wheel_is_ignored_during_sketch(view: CanvasView) -> None:
    controller = view.annotation_controller
    # fit 缩放下滚动条 maximum=0，"滚动条值不变"会是空断言；先放大到 200%。
    view.set_zoom_percent(200.0)
    controller.set_tool("sketch")
    center = view.viewport().rect().center()

    _send_mouse(view, QEvent.Type.MouseButtonPress, center)
    _send_mouse(view, QEvent.Type.MouseMove, center + QPoint(30, 10))
    assert view.horizontalScrollBar().maximum() > 0
    zoom_before = view.zoom_label()
    h_before = view.horizontalScrollBar().value()
    v_before = view.verticalScrollBar().value()

    _send_wheel(view, center, 240, Qt.KeyboardModifier.ControlModifier)
    _send_wheel(view, center, -240)

    assert view.zoom_label() == zoom_before
    assert view.horizontalScrollBar().value() == h_before
    assert view.verticalScrollBar().value() == v_before

    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        center + QPoint(30, 10),
        buttons=Qt.MouseButton.NoButton,
    )
    _send_wheel(view, center, 240, Qt.KeyboardModifier.ControlModifier)
    assert view.zoom_label() != zoom_before, "松手后滚轮必须恢复"


def test_focus_out_cancels_the_sketch_gesture(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("sketch")
    center = view.viewport().rect().center()

    _send_mouse(view, QEvent.Type.MouseButtonPress, center)
    _send_mouse(view, QEvent.Type.MouseMove, center + QPoint(40, 20))
    assert controller._gesture is not None

    # offscreen 下 focusOut 依赖窗口激活；直接投递事件本身就覆盖兜底路径。
    QCoreApplication.sendEvent(view, QFocusEvent(QEvent.Type.FocusOut))

    assert controller._gesture is None
    assert controller.sketch_points == ()
    assert controller.history.items == ()


def _accent_coverage(
    view: CanvasView, y: int, x0: int, x1: int
) -> tuple[int, int]:
    """统计列覆盖：抗锯齿后的描边像素仍保留品牌蓝的蓝>>红/绿特征。"""

    image = view.viewport().grab().toImage()
    hits = 0
    for x in range(x0, x1 + 1):
        for offset in range(-3, 4):
            color = image.pixelColor(x, y + offset)
            if (
                color.blue() - color.red() >= 60
                and color.blue() - color.green() >= 40
            ):
                hits += 1
                break
    return hits, x1 - x0 + 1


def test_sketch_preview_is_a_solid_accent_stroke(view: CanvasView) -> None:
    controller = view.annotation_controller
    controller.set_tool("sketch")
    center = view.viewport().rect().center()
    y = center.y() - 150
    x0, x1 = center.x() - 150, center.x() + 150

    _send_mouse(view, QEvent.Type.MouseButtonPress, QPoint(x0, y))
    for x in range(x0 + 10, x1 + 1, 10):
        _send_mouse(view, QEvent.Type.MouseMove, QPoint(x, y))

    hits, total = _accent_coverage(view, y, x0 + 5, x1 - 5)
    assert hits / total >= 0.8, "预览必须是实线（虚线只覆盖一半列）"

    _send_mouse(
        view,
        QEvent.Type.MouseButtonRelease,
        QPoint(x1, y),
        buttons=Qt.MouseButton.NoButton,
    )
