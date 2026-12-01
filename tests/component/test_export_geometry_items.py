"""B3 几何标注的真实绘制、设备边界、命中与场景索引门。"""

from __future__ import annotations

import math

import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage, QPainter, QTransform
from PySide6.QtTest import QTest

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
from src.core.report_annotation import ANNOTATION_KINDS, ReportAnnotation
from src.ui.export.annotation_items import PT_TO_MM, AnnotationItem
from src.ui.export.canvas_view import CanvasView
from src.ui.export.renderer import CanvasPainter
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture
def geometry_view(qtbot):
    snapshot = make_export_snapshot(source_width_px=800.0, source_height_px=600.0)
    spec = CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(30.0, 20.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=False,
        plot_frame=PlotFrame(1.666667, 0.0, 26.666666, 20.0),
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


def _add_annotation(view, kind, points, **style):
    coordinate_space = style.pop("coordinate_space", "data")
    annotation = ReportAnnotation.create(
        kind,
        points,
        plot_id="plot-demo",
        coordinate_space=coordinate_space,
        stroke_color="#FF0000",
        **style,
    )
    controller = view.annotation_controller
    controller.history = controller.history.add(annotation)
    controller._sync_items()
    return annotation, controller.items[annotation.id]


def _paint_canvas(view, scale_x=4.0, scale_y=None):
    if scale_y is None:
        scale_y = scale_x
    image = QImage(
        round(view.canvas.size.width_mm * scale_x),
        round(view.canvas.size.height_mm * scale_y),
        QImage.Format.Format_ARGB32,
    )
    image.fill(Qt.GlobalColor.transparent)
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    painter = QPainter(image)
    try:
        CanvasPainter(view.scene_model, view.canvas, output).paint(
            painter, scale_x, scale_y
        )
    finally:
        painter.end()
    return image


def _red_pixels(image):
    return [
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


def _assert_red_pixels_are_hit_and_indexed(
    view, annotation, graphics, image, scale_x=4.0, scale_y=None
):
    if scale_y is None:
        scale_y = scale_x
    pixels = _red_pixels(image)
    assert pixels
    controller = view.annotation_controller
    for x, y in pixels:
        scene_point = QPointF((x + 0.5) / scale_x, (y + 0.5) / scale_y)
        assert graphics.sceneBoundingRect().contains(scene_point)
        assert graphics in view.scene_model.scene.items(scene_point)
        assert (
            controller.hit_item(view.viewportTransform().map(scene_point)) == annotation
        )


def _pixel_at_scene(image, point, scale):
    x = min(image.width() - 1, max(0, math.floor(point.x() * scale)))
    y = min(image.height() - 1, max(0, math.floor(point.y() * scale)))
    return image.pixelColor(x, y)


def test_snapshot_scene_accepts_the_model_seven_kind_whitelist(geometry_view):
    points_by_kind = {
        "text": ((0.2, 0.2),),
        "rect": ((0.2, 0.3), (0.4, 0.5)),
        "ellipse": ((0.4, 0.3), (0.6, 0.5)),
        "line": ((0.2, 0.6), (0.5, 0.7)),
        "arrow": ((0.5, 0.6), (0.7, 0.7)),
        "polyline": ((0.1, 0.7), (0.3, 0.8), (0.5, 0.7)),
        "target": ((0.8, 0.5),),
    }
    annotations = tuple(
        ReportAnnotation.create(
            kind,
            points,
            id=f"geometry-{kind}",
            plot_id="plot-demo",
            coordinate_space="canvas",
            text="Demo" if kind == "text" else "",
        )
        for kind, points in points_by_kind.items()
    )
    controller = geometry_view.annotation_controller
    controller.history = controller.history.replace(annotations)
    controller._sync_items()

    assert tuple(points_by_kind) == ANNOTATION_KINDS
    assert set(controller.items) == {annotation.id for annotation in annotations}
    assert all(
        isinstance(item, AnnotationItem) and item.has_visible_ink()
        for item in controller.items.values()
    )

    controller.history = controller.history.replace(annotations[2:])
    controller._sync_items()
    assert set(controller.items) == {annotation.id for annotation in annotations[2:]}


@pytest.mark.parametrize(
    ("kind", "points", "blank"),
    [
        ("line", ((10.0, 40.0), (40.0, 60.0)), (25.0, 45.0)),
        (
            "polyline",
            ((10.0, 40.0), (40.0, 40.0), (40.0, 60.0)),
            (25.0, 50.0),
        ),
        ("ellipse", ((10.0, 40.0), (40.0, 60.0)), (25.0, 45.0)),
    ],
)
def test_unfilled_geometry_does_not_hit_its_bounding_box_interior(
    geometry_view, kind, points, blank
):
    annotation, graphics = _add_annotation(
        geometry_view, kind, points, stroke_width_pt=2.0
    )
    blank_scene = geometry_view.annotation_controller._scene_point(annotation, blank)
    assert graphics.sceneBoundingRect().contains(blank_scene)
    assert graphics not in geometry_view.scene_model.scene.items(blank_scene)
    assert (
        geometry_view.annotation_controller.hit_item(
            QPointF(geometry_view.mapFromScene(blank_scene))
        )
        is None
    )
    assert annotation.kind == kind


@pytest.mark.parametrize("coordinate_space", ["canvas", "data"])
def test_clipped_geometry_is_not_selectable_outside_its_clip(
    geometry_view, coordinate_space
):
    box = geometry_view.scene_model.plot_items["plot-demo"].getViewBox()
    box.setXRange(0.0, 50.0, padding=0.0)
    box.setYRange(40.0, 60.0, padding=0.0)
    if coordinate_space == "canvas":
        points = ((0.5, 0.5), (1.0, 0.5))
        outside = QPointF(30.1, 10.0)
    else:
        points = ((40.0, 50.0), (50.0, 50.0))
        outside = QPointF(50.1, 50.0)
    annotation, graphics = _add_annotation(
        geometry_view,
        "line",
        points,
        coordinate_space=coordinate_space,
        stroke_width_pt=8.0,
    )
    outside = (
        outside
        if coordinate_space == "canvas"
        else geometry_view.annotation_controller._scene_point(annotation, (50.1, 50.0))
    )
    assert graphics.sceneBoundingRect().contains(outside)
    assert graphics not in geometry_view.scene_model.scene.items(outside)
    controller = geometry_view.annotation_controller
    assert controller.hit_item(geometry_view.viewportTransform().map(outside)) is None

    position = geometry_view.viewportTransform().map(outside).toPoint()
    QTest.mouseClick(geometry_view.viewport(), Qt.MouseButton.LeftButton, pos=position)
    assert controller.selected_id == ""
    assert controller._gesture is None
    assert controller.history.items == (annotation,)


@pytest.mark.parametrize("kind", ["ellipse", "line", "polyline", "target"])
@pytest.mark.parametrize("reverse_axes", [False, True])
def test_geometry_pixels_are_bounded_hit_and_indexed_under_viewbox_transform(
    geometry_view, kind, reverse_axes
):
    points_by_kind = {
        "ellipse": ((20.0, 42.0), (42.0, 56.0)),
        "line": ((20.0, 42.0), (42.0, 56.0)),
        "polyline": ((18.0, 44.0), (18.0, 44.0), (34.0, 42.0), (44.0, 52.0)),
        "target": ((31.0, 49.0),),
    }
    annotation, graphics = _add_annotation(
        geometry_view,
        kind,
        points_by_kind[kind],
        stroke_width_pt=2.0,
        fill_color="#FF0000" if kind == "ellipse" else None,
        fill_alpha=255,
        marker_size_pt=8.0,
    )
    box = geometry_view.scene_model.plot_items[annotation.plot_id].getViewBox()
    box.setXRange(0.0, 50.0, padding=0.0)
    box.setYRange(40.0, 60.0, padding=0.0)
    if reverse_axes:
        box.invertX(True)
        box.invertY(True)
    geometry_view.scene_model.prepare_preview_device(
        geometry_view.viewportTransform(),
        max(geometry_view.transform().m11(), 1e-6),
        geometry_view.viewport().devicePixelRatioF(),
    )
    fresh_transform = graphics.deviceTransform(geometry_view.viewportTransform())
    assert not math.isclose(abs(fresh_transform.m11()), abs(fresh_transform.m22()))
    assert (fresh_transform.m11() > 0.0) is (not reverse_axes)
    assert (fresh_transform.m22() < 0.0) is (not reverse_axes)

    image = _paint_canvas(geometry_view)
    _assert_red_pixels_are_hit_and_indexed(geometry_view, annotation, graphics, image)


@pytest.mark.parametrize(
    ("kind", "points", "expected_ink"),
    [
        ("ellipse", ((0.5, 0.4), (0.5, 0.7)), True),
        ("ellipse", ((0.4, 0.5), (0.7, 0.5)), True),
        ("ellipse", ((0.5, 0.5), (0.5, 0.5)), False),
        ("line", ((0.4, 0.5), (0.4, 0.5)), False),
        ("polyline", ((0.4, 0.5), (0.4, 0.5), (0.4, 0.5)), False),
        (
            "polyline",
            ((0.2, 0.3), (0.2, 0.3), (0.7, 0.4), (0.7, 0.4), (0.45, 0.75)),
            True,
        ),
    ],
)
def test_degenerate_and_repeated_geometry_has_no_phantom_hit(
    geometry_view, kind, points, expected_ink
):
    annotation, graphics = _add_annotation(
        geometry_view,
        kind,
        points,
        coordinate_space="canvas",
        stroke_width_pt=2.0,
        fill_color="#FF0000" if kind == "ellipse" else None,
        fill_alpha=255,
    )
    image = _paint_canvas(geometry_view)
    assert graphics.has_visible_ink() is expected_ink
    assert graphics.boundingRect().isEmpty() is (not expected_ink)
    assert graphics.shape().isEmpty() is (not expected_ink)
    if expected_ink:
        _assert_red_pixels_are_hit_and_indexed(
            geometry_view, annotation, graphics, image
        )
        return

    assert _red_pixels(image) == []
    origin = geometry_view.annotation_controller._scene_point(annotation, points[0])
    assert graphics not in geometry_view.scene_model.scene.items(origin)
    assert (
        geometry_view.annotation_controller.hit_item(
            QPointF(geometry_view.mapFromScene(origin))
        )
        is None
    )


@pytest.mark.parametrize(
    ("kind", "points"),
    [
        ("line", ((10.0, 45.0), (25.0, 55.0))),
        (
            "polyline",
            ((10.0, 45.0), (10.0, 45.0), (10.0, 55.0), (10.0, 55.0), (25.0, 55.0)),
        ),
    ],
)
def test_line_caps_and_polyline_joins_are_round(geometry_view, kind, points):
    scale = 10.0
    annotation, graphics = _add_annotation(
        geometry_view, kind, points, stroke_width_pt=8.0
    )
    image = _paint_canvas(geometry_view, scale)
    _assert_red_pixels_are_hit_and_indexed(
        geometry_view, annotation, graphics, image, scale
    )
    controller = geometry_view.annotation_controller
    scene_points = tuple(controller._scene_point(annotation, point) for point in points)
    radius_mm = 8.0 * scale * PT_TO_MM / 2.0 / scale

    start = scene_points[0]
    next_point = next(point for point in scene_points[1:] if point != start)
    direction = next_point - start
    direction /= math.hypot(direction.x(), direction.y())
    cap = start - direction * radius_mm * 0.75
    assert _pixel_at_scene(image, cap, scale).red() > 200

    if kind == "polyline":
        vertex = scene_points[2]
        previous = scene_points[1]
        following = scene_points[-1]
        incoming = vertex - previous
        incoming /= math.hypot(incoming.x(), incoming.y())
        outgoing = following - vertex
        outgoing /= math.hypot(outgoing.x(), outgoing.y())
        outer = outgoing - incoming
        outer /= math.hypot(outer.x(), outer.y())
        join = vertex + outer * radius_mm * 0.75
        outgoing_normal = QPointF(outgoing.y(), -outgoing.x())
        miter_tip = (
            vertex + outgoing * radius_mm * 0.3 + outgoing_normal * radius_mm * 1.1
        )
        assert _pixel_at_scene(image, join, scale).red() > 200
        assert _pixel_at_scene(image, miter_tip, scale).red() < 50


@pytest.mark.parametrize("filled", [False, True])
def test_ellipse_fill_is_rendered_inside_the_outline(geometry_view, filled):
    annotation, graphics = _add_annotation(
        geometry_view,
        "ellipse",
        ((20.0, 42.0), (40.0, 58.0)),
        stroke_width_pt=2.0,
        fill_color="#FF0000" if filled else None,
        fill_alpha=255,
    )
    image = _paint_canvas(geometry_view)
    _assert_red_pixels_are_hit_and_indexed(geometry_view, annotation, graphics, image)
    center = geometry_view.annotation_controller._scene_point(annotation, (30.0, 50.0))
    assert (_pixel_at_scene(image, center, 4.0).red() > 200) is filled


def test_target_diameter_is_fixed_pt_when_data_axes_change(geometry_view):
    annotation, graphics = _add_annotation(
        geometry_view,
        "target",
        ((5.0, 50.0),),
        stroke_width_pt=1.0,
        marker_size_pt=8.0,
    )
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    painter = CanvasPainter(geometry_view.scene_model, geometry_view.canvas, output)
    box = geometry_view.scene_model.plot_items[annotation.plot_id].getViewBox()

    box.setXRange(0.0, 100.0, padding=0.0)
    box.setYRange(40.0, 60.0, padding=0.0)
    wide = _red_pixels(painter.render_png_image())
    box.setXRange(0.0, 10.0, padding=0.0)
    box.setYRange(49.0, 51.0, padding=0.0)
    box.invertX(True)
    box.invertY(True)
    narrow = _red_pixels(painter.render_png_image())

    assert wide and narrow
    wide_span = max(x for x, _y in wide) - min(x for x, _y in wide) + 1
    narrow_span = max(x for x, _y in narrow) - min(x for x, _y in narrow) + 1
    assert narrow_span == pytest.approx(wide_span, abs=1.0)
    assert wide_span == pytest.approx(9.0, abs=2.0)
    assert graphics.has_visible_ink()


@pytest.mark.parametrize("kind", ["line", "polyline"])
@pytest.mark.parametrize(("pixel_dpr", "expected_ink"), [(1.0, False), (2.0, True)])
def test_geometry_visibility_uses_physical_device_distance(
    kind, pixel_dpr, expected_ink
):
    points = ((0.5, 0.5), (0.5 + 1e-9, 0.5))
    if kind == "polyline":
        points = (*points, points[-1])
    graphics = AnnotationItem(
        ReportAnnotation.create(
            kind,
            points,
            plot_id="plot-demo",
            coordinate_space="canvas",
        ),
        canvas_size_mm=(1.0, 1.0),
    )
    logical = QTransform().scale(0.6, 0.6)
    physical = QTransform.fromScale(pixel_dpr, pixel_dpr) * logical
    graphics.set_device_transform(1.0, logical, physical)
    assert graphics.has_visible_ink() is expected_ink
    assert graphics.boundingRect().isEmpty() is (not expected_ink)
    assert graphics.shape().isEmpty() is (not expected_ink)

    if not expected_ink:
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
        assert not any(
            image.pixelColor(x, y).alpha() > 0
            for y in range(image.height())
            for x in range(image.width())
        )


@pytest.mark.parametrize("kind", ["ellipse", "line", "polyline", "target"])
def test_geometry_device_bounds_stay_close_to_real_ink(kind):
    points_by_kind = {
        "ellipse": ((10.0, 10.0), (40.0, 30.0)),
        "line": ((10.0, 10.0), (40.0, 30.0)),
        "polyline": ((10.0, 40.0), (25.0, 10.0), (45.0, 35.0)),
        "target": ((25.0, 25.0),),
    }
    graphics = AnnotationItem(
        ReportAnnotation.create(
            kind,
            points_by_kind[kind],
            plot_id="plot-demo",
            stroke_width_pt=1.0,
            fill_color="#FF0000" if kind == "ellipse" else None,
            fill_alpha=255,
            marker_size_pt=8.0,
        )
    )
    transform = QTransform().scale(3.0, 3.0).translate(5.0, 5.0)
    graphics.set_device_transform(3.0, transform)
    image = QImage(200, 200, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setTransform(transform)
        graphics.paint(painter, None)
    finally:
        painter.end()
    ink = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() > 20
    ]
    assert ink
    bounds = transform.mapRect(graphics.boundingRect())
    assert min(x for x, _y in ink) >= bounds.left() - 1.0
    assert max(x for x, _y in ink) <= bounds.right() + 1.0
    assert min(y for _x, y in ink) >= bounds.top() - 1.0
    assert max(y for _x, y in ink) <= bounds.bottom() + 1.0
    assert bounds.width() <= max(x for x, _y in ink) - min(x for x, _y in ink) + 9.0
    assert bounds.height() <= max(y for _x, y in ink) - min(y for _x, y in ink) + 9.0


def test_target_physical_diameter_scales_with_dpr_not_view_geometry():
    annotation = ReportAnnotation.create(
        "target",
        ((0.5, 0.5),),
        plot_id="plot-demo",
        coordinate_space="canvas",
        stroke_color="#FF0000",
        stroke_width_pt=1.0,
        marker_size_pt=8.0,
    )
    spans = {}
    for pixel_dpr in (1.0, 2.0):
        graphics = AnnotationItem(annotation, canvas_size_mm=(30.0, 20.0))
        logical = QTransform().scale(2.0, 2.0)
        physical = QTransform.fromScale(pixel_dpr, pixel_dpr) * logical
        graphics.set_device_transform(2.0, logical, physical)
        image = QImage(120, 80, QImage.Format.Format_ARGB32)
        image.setDevicePixelRatio(pixel_dpr)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            painter.setTransform(logical)
            graphics.paint(painter, None)
        finally:
            painter.end()
        pixels = _red_pixels(image)
        assert pixels
        spans[pixel_dpr] = (
            max(x for x, _y in pixels) - min(x for x, _y in pixels) + 1,
            max(y for _x, y in pixels) - min(y for _x, y in pixels) + 1,
        )
    assert spans[2.0][0] == pytest.approx(spans[1.0][0] * 2.0, abs=2.0)
    assert spans[2.0][1] == pytest.approx(spans[1.0][1] * 2.0, abs=2.0)
    expected = (annotation.marker_size_pt + annotation.stroke_width_pt) * 2.0 * PT_TO_MM
    assert spans[1.0][0] == pytest.approx(expected, abs=2.0)
    assert spans[2.0][0] == pytest.approx(expected * 2.0, abs=2.0)
