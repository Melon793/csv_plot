"""B2 基础标注的真实鼠标、属性、历史与统一 PNG 绘制门。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainter, QTransform
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPlainTextEdit

from src.core.export_models import (
    BackgroundMode,
    ExportAction,
    OutputFormat,
    OutputSpec,
)
from src.core.report_annotation import ReportAnnotation
from src.ui.export.annotation_items import AnnotationItem, annotation_text_layout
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


def _drag(view: CanvasView, start: QPoint, end: QPoint) -> None:
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)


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
    assert styled.stroke_color == "#B42318" and styled.preset_id == "preset-1"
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


def test_text_hit_padding_covers_pixel_font_rounding(view: CanvasView) -> None:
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
    view.scene_model.prepare_preview_device(QTransform(), scale, pixel_dpr=1.0)
    _lines, left, top, width, height, _line_height = annotation_text_layout(item)
    origin = controller._scene_point(item, item.points[0])
    tail = QPointF(
        origin.x() + left + width + 2.0 / scale,
        origin.y() + top + height / 2.0,
    )
    assert controller.hit_item(QPointF(view.mapFromScene(tail))) == item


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
    item.device_px_per_mm = scale
    image = QImage(900, 260, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    transform = QTransform()
    transform.scale(scale, scale)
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
