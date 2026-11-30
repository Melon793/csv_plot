"""A4 画布面板、独立预览覆盖层与固定 X 交互。"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGraphicsWidget

from src.core.export_math import (
    DEFAULT_DPI,
    MM_PER_INCH,
    PPT_16_9_SIZE_MM,
    contain_frame,
    from_mm,
    physical_to_pixels,
)
from src.core.export_models import (
    BackgroundMode,
    BrushSnapshot,
    CanvasPreset,
    CanvasSpec,
    CursorPointSnapshot,
    CursorSnapshot,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PenSnapshot,
    PlotFrame,
    RegionSnapshot,
    Size2D,
)
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.canvas_view import CanvasView
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture
def snapshot():
    return make_export_snapshot(source_width_px=800.0, source_height_px=600.0)


@pytest.fixture
def capture_spy(monkeypatch):
    state = {"revision": 0}

    def capture(_source, *, revision, capture_reason):
        state["revision"] += 1
        return make_export_snapshot(
            revision=revision, snapshot_id=f"snapshot-{revision}"
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    return state


@pytest.fixture
def panel(snapshot):
    widget = CanvasPanel()
    widget.sync_snapshot(snapshot)
    return widget


def _assert_expected_dpr(image: QImage) -> None:
    expected = os.environ.get("EXPORT_CANVAS_EXPECT_DPR")
    if expected is not None:
        assert image.devicePixelRatio() == pytest.approx(float(expected))


def _canvas(snapshot) -> CanvasSpec:
    return CanvasSpec(
        size=PPT_16_9_SIZE_MM,
        preset=CanvasPreset.PPT_16_9,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=contain_frame(PPT_16_9_SIZE_MM, 4.0 / 3.0),
        background=BackgroundMode.TRANSPARENT,
    )


def test_default_canvas_is_ppt_16_9_transparent_and_reports_300dpi(panel) -> None:
    spec = panel.canvas_spec
    assert spec is not None
    assert spec.preset == CanvasPreset.PPT_16_9
    assert spec.size == PPT_16_9_SIZE_MM
    assert spec.background == BackgroundMode.TRANSPARENT
    assert panel.fixed_x_check.isChecked()
    assert physical_to_pixels(spec.size, DEFAULT_DPI) == (4000, 2250)
    assert "4000 × 2250 px" in panel.output_value.text()


def test_presets_ratio_lock_and_unit_switch_keep_physical_size(panel) -> None:
    panel.preset_combo.setCurrentIndex(
        panel.preset_combo.findData(CanvasPreset.PPT_4_3)
    )
    spec = panel.canvas_spec
    assert spec.size.width_mm == pytest.approx(254.0)
    assert spec.size.height_mm == pytest.approx(190.5)

    original_height = spec.size.height_mm
    panel.width_spin.setValue(300.0)
    spec = panel.canvas_spec
    assert spec.preset == CanvasPreset.CUSTOM
    assert spec.size.height_mm == pytest.approx(original_height * 300.0 / 254.0)

    panel.ratio_check.setChecked(False)
    panel.height_spin.setValue(200.0)
    assert panel.canvas_spec.size.width_mm == pytest.approx(300.0)
    assert panel.canvas_spec.size.height_mm == pytest.approx(200.0)

    before = panel.canvas_spec.size
    panel.unit_combo.setCurrentIndex(panel.unit_combo.findData(LengthUnit.CM))
    assert panel.canvas_spec.size == before
    assert panel.width_spin.value() == pytest.approx(
        from_mm(before.width_mm, LengthUnit.CM)
    )
    assert panel.width_spin.suffix() == " cm"


def test_contain_center_and_cover_have_distinct_geometry(panel) -> None:
    panel._on_layout_action("contain")
    contain = panel.canvas_spec.plot_frame
    assert contain.x_mm > 0.0
    assert contain.y_mm == pytest.approx(0.0)
    assert contain.aspect == pytest.approx(4.0 / 3.0)

    panel._on_layout_action("center")
    centered = panel.canvas_spec.plot_frame
    assert centered.width_mm == pytest.approx(contain.width_mm)
    assert centered.height_mm == pytest.approx(contain.height_mm)
    assert centered.x_mm == pytest.approx(
        (PPT_16_9_SIZE_MM.width_mm - centered.width_mm) / 2.0
    )
    assert "居中" in panel.mode_value.text()

    panel._on_layout_action("cover")
    covered = panel.canvas_spec.plot_frame
    assert covered.width_mm == pytest.approx(PPT_16_9_SIZE_MM.width_mm)
    assert covered.height_mm > PPT_16_9_SIZE_MM.height_mm
    assert covered.y_mm < 0.0
    assert "裁切" in panel.mode_value.text()


def test_margin_and_background_changes_emit_new_spec(panel) -> None:
    changes = []
    panel.spec_changed.connect(changes.append)
    panel.margin_spin.setValue(10.0)
    assert panel.canvas_spec.margin_mm == pytest.approx(10.0)
    assert panel.canvas_spec.plot_frame.width_mm < PPT_16_9_SIZE_MM.width_mm - 20.0

    panel.background_combo.setCurrentIndex(
        panel.background_combo.findData(BackgroundMode.WHITE)
    )
    assert panel.canvas_spec.background == BackgroundMode.WHITE
    assert len(changes) == 2


def test_view_overlays_never_enter_snapshot_scene_or_png(snapshot, qtbot) -> None:
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    before = {id(item) for item in view.scene_model.scene.items()}

    view.set_checker(True)
    view.set_dark_preview(True)
    view.frame_edited.connect(lambda _frame: None)
    qtbot.wait(20)

    assert {id(item) for item in view.scene_model.scene.items()} == before

    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=150.0)
    image = CanvasPainter(view.scene_model, view.canvas, output).render_png_image()
    assert image.pixelColor(0, 0).alpha() == 0


def test_canvas_overlay_draws_frame_in_viewport_coordinates(snapshot, qtbot) -> None:
    """覆盖层按视口坐标绘制；否则边框/手柄会被再乘一次视图缩放。"""

    canvas = replace(
        _canvas(snapshot), plot_frame=PlotFrame(40.0, 30.0, 200.0, 100.0)
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 600)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    image = view.grab().toImage()
    dpr = image.devicePixelRatio()

    def has_accent(scene_x: float, scene_y: float, pad: int = 8) -> bool:
        point = view.mapFromScene(QPointF(scene_x, scene_y))
        cx, cy = int(round(point.x() * dpr)), int(round(point.y() * dpr))
        radius = max(1, int(round(pad * dpr)))
        for y in range(cy - radius, cy + radius + 1):
            for x in range(cx - radius, cx + radius + 1):
                if not (0 <= x < image.width() and 0 <= y < image.height()):
                    continue
                color = image.pixelColor(x, y)
                # 虚线 1px 抗锯齿后是强调色与棋盘格的混色，按"偏蓝"判定。
                if color.blue() - color.red() >= 50 and color.blue() >= 160:
                    return True
        return False

    frame = canvas.plot_frame
    mid_x = frame.x_mm + frame.width_mm / 2.0
    mid_y = frame.y_mm + frame.height_mm / 2.0
    assert has_accent(frame.x_mm, mid_y)
    assert has_accent(frame.x_mm + frame.width_mm, mid_y)
    assert has_accent(mid_x, frame.y_mm)
    assert has_accent(mid_x, frame.y_mm + frame.height_mm)

    corner = view.mapFromScene(QPointF(frame.x_mm, frame.y_mm))
    white = 0
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            x = int(round((corner.x() + dx) * dpr))
            y = int(round((corner.y() + dy) * dpr))
            if not (0 <= x < image.width() and 0 <= y < image.height()):
                continue
            color = image.pixelColor(x, y)
            if color.red() > 240 and color.green() > 240 and color.blue() > 240:
                white += 1
    assert white >= 12


def test_canvas_checker_cells_are_twelve_logical_pixels(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 600)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    image = view.grab().toImage()
    dpr = image.devicePixelRatio()

    y = int(round(2 * dpr))
    runs: list[int] = []
    previous = image.pixelColor(0, y).name()
    start = 0
    for x in range(1, image.width()):
        name = image.pixelColor(x, y).name()
        if name != previous:
            runs.append(x - start)
            previous = name
            start = x
    assert runs
    cell = 12 * dpr
    for run in runs[1:9]:
        assert abs(run - cell) <= 1


def test_current_ranges_normalize_inverted_axes_without_losing_direction(
    snapshot,
) -> None:
    plot = snapshot.plots[0]
    axis = replace(plot.axis, x_inverted=True, y_inverted=True)
    inverted = replace(snapshot, plots=(replace(plot, axis=axis),))
    view = CanvasView(inverted, _canvas(inverted))
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    assert view.current_ranges() == {"plot-demo": (*plot.x_range, *plot.y_range)}
    assert box.xInverted() and box.yInverted()


def test_fixed_x_only_disables_horizontal_mouse_axes(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    assert box.state["mouseEnabled"] == [False, True]

    view.set_fixed_x(False)
    assert box.state["mouseEnabled"] == [True, True]
    view.set_fixed_x(True)
    assert box.state["mouseEnabled"] == [False, True]


def test_fixed_x_keeps_vertical_wheel_zoom(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    before_x, before_y = box.viewRange()
    center = view.mapFromScene(view.canvas_scene_rect().center())
    event = QWheelEvent(
        QPointF(center),
        QPointF(view.viewport().mapToGlobal(center)),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(view.viewport(), event)
    after_x, after_y = box.viewRange()
    assert after_x == pytest.approx(before_x)
    assert after_y[1] - after_y[0] < before_y[1] - before_y[0]


@pytest.mark.parametrize("vertical", [False, True])
def test_actual_preview_and_png_share_physical_curve_width(
    snapshot, qtbot, vertical
) -> None:
    plot = snapshot.plots[0]
    curve = replace(
        plot.curves[0],
        x_data=np.array([50.0, 50.0] if vertical else [0.0, 100.0]),
        y_data=np.array([0.0, 100.0] if vertical else [50.0, 50.0]),
        line_width=4.0,
    )
    snapshot = replace(
        snapshot,
        plots=(replace(plot, curves=(curve,), show_title=False),),
    )
    canvas = replace(
        _canvas(snapshot),
        size=Size2D(25.4, 25.4),
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(500, 500)
    view.show()
    view.actual_size()
    qtbot.waitExposed(view)
    data_item = next(
        item for item in view.scene_model.items() if hasattr(item, "curve")
    )
    preview_curve = data_item.curve
    assert preview_curve.preview_width_px == pytest.approx(12.5)
    assert preview_curve.opts["pen"].isCosmetic()

    def curve_coverage(target: QImage, sample: int) -> float:
        coverage = 0.0
        positions = range(target.width()) if vertical else range(target.height())
        for position in positions:
            color = (
                target.pixelColor(position, sample)
                if vertical
                else target.pixelColor(sample, position)
            )
            if color.blue() > 150 and color.red() < 100 and color.green() < 180:
                coverage += color.alpha() / 255.0
        return coverage

    preview = view.viewport().grab().toImage()
    _assert_expected_dpr(preview)
    dpr = preview.devicePixelRatio()
    scene_point = data_item.curve.mapToScene(QPointF(50.0, 50.0))
    preview_point = view.mapFromScene(scene_point)
    preview_coordinate = round(
        (preview_point.y() if vertical else preview_point.x()) * dpr
    )
    preview_coverage = curve_coverage(preview, preview_coordinate)

    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=300.0,
        include_elements=view.scene_model.include_elements,
    )
    image = CanvasPainter(view.scene_model, view.canvas, output).render_png_image()
    sample = 100

    png_coverage = curve_coverage(image, sample)
    assert preview_coverage == pytest.approx(12.5 * dpr, abs=1.5 * dpr)
    assert png_coverage == pytest.approx(12.5, abs=0.8)
    # 输出会切换画笔语义；下一次预览重绘必须恢复，且不能改变场景数据。
    assert preview_curve.preview_width_px is None
    view.viewport().update()
    QApplication.processEvents()
    assert preview_curve.preview_width_px == pytest.approx(12.5)
    assert preview_curve.opts["pen"].isCosmetic()


def test_dpr2_preview_does_not_double_physical_curve_width() -> None:
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env.update(
        QT_QPA_PLATFORM="offscreen",
        QT_SCALE_FACTOR="2",
        EXPORT_CANVAS_EXPECT_DPR="2",
    )
    node_ids = [
        "tests/component/test_export_canvas.py::"
        "test_actual_preview_and_png_share_physical_curve_width[False]",
        "tests/component/test_export_canvas.py::"
        "test_dashed_curve_keeps_device_period_in_preview_and_png",
        "tests/component/test_export_canvas.py::"
        "test_pixel_mode_symbol_border_scales_in_preview_and_png[curve]",
        "tests/component/test_export_canvas.py::"
        "test_pixel_mode_symbol_border_scales_in_preview_and_png[cursor]",
    ]
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", *node_ids, "-q", "-n", "0"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_dashed_curve_keeps_device_period_in_preview_and_png(snapshot, qtbot) -> None:
    plot = snapshot.plots[0]
    curve = replace(
        plot.curves[0],
        x_data=np.array([0.0, 100.0]),
        y_data=np.array([50.0, 50.0]),
        line_width=4.0,
        line_style="dash",
        dash_pattern=(6.0, 3.0),
    )
    snapshot = replace(
        snapshot, plots=(replace(plot, curves=(curve,), show_title=False),)
    )
    canvas = replace(
        _canvas(snapshot),
        size=Size2D(76.2, 76.2),
        plot_frame=PlotFrame(0.0, 0.0, 76.2, 76.2),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 900)
    view.show()
    view.actual_size()
    qtbot.waitExposed(view)
    data_item = next(
        item for item in view.scene_model.items() if hasattr(item, "curve")
    )
    point = view.mapFromScene(data_item.curve.mapToScene(QPointF(50.0, 50.0)))

    def dash_period(target: QImage, row: int) -> float:
        active = []
        for x in range(target.width()):
            color = target.pixelColor(x, row)
            active.append(
                color.alpha() > 127
                and color.blue() > 150
                and color.red() < 100
                and color.green() < 180
            )
        # 粗线抗锯齿会在虚线段内部形成 1–4px 的细缝；只把完整空白段
        # 当作周期边界，避免把一条虚线误测成多条。
        gap_starts = [
            x
            for x, painted in enumerate(active)
            if not painted and (x == 0 or active[x - 1])
        ]
        gap_ends = [
            x
            for x, painted in enumerate(active)
            if not painted and (x == target.width() - 1 or active[x + 1])
        ]
        boundaries = [
            start
            for start, end in zip(gap_starts, gap_ends, strict=True)
            if end - start + 1 >= 10 and start > 0 and end < target.width() - 1
        ]
        assert len(boundaries) >= 5
        return float(np.mean(np.diff(boundaries)))

    preview = view.viewport().grab().toImage()
    _assert_expected_dpr(preview)
    dpr = preview.devicePixelRatio()
    preview_period = dash_period(preview, round(point.y() * dpr))
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=300.0)
    image = CanvasPainter(view.scene_model, canvas, output).render_png_image()
    png_point = view.mapToScene(point)
    png_row = round(png_point.y() * image.width() / canvas.size.width_mm)
    png_period = dash_period(image, png_row)
    assert preview_period == pytest.approx(112.5 * dpr, abs=2.0 * dpr)
    assert png_period == pytest.approx(112.5, abs=2.0)


def test_named_dash_without_pattern_survives_preview_to_png(snapshot, qtbot) -> None:
    plot = snapshot.plots[0]
    curve = replace(
        plot.curves[0],
        x_data=np.array([0.0, 100.0]),
        y_data=np.array([50.0, 50.0]),
        line_width=4.0,
        line_style="dash",
        dash_pattern=(),
    )
    snapshot = replace(
        snapshot, plots=(replace(plot, curves=(curve,), show_title=False),)
    )
    canvas = replace(
        _canvas(snapshot),
        size=Size2D(76.2, 76.2),
        plot_frame=PlotFrame(0.0, 0.0, 76.2, 76.2),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 900)
    view.show()
    view.actual_size()
    qtbot.waitExposed(view)
    data_item = next(
        item for item in view.scene_model.items() if hasattr(item, "curve")
    )

    def assert_named_dash() -> None:
        pen = data_item.curve.opts["pen"]
        assert pen.style() == Qt.PenStyle.DashLine
        assert tuple(pen.dashPattern()) == (4.0, 2.0)

    assert_named_dash()
    preview = view.viewport().grab().toImage()
    _assert_expected_dpr(preview)
    assert_named_dash()
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=300.0)
    image = CanvasPainter(view.scene_model, canvas, output).render_png_image()
    assert_named_dash()

    point = view.mapFromScene(data_item.curve.mapToScene(QPointF(50.0, 50.0)))
    for target in (preview, image):
        row = round(point.y() * target.width() / view.viewport().width())
        active = [
            target.pixelColor(x, row).blue() > 150
            and target.pixelColor(x, row).red() < 100
            for x in range(target.width())
        ]
        assert any(active)
        assert not all(active)


@pytest.mark.parametrize("kind", ["curve", "cursor"])
def test_pixel_mode_symbol_border_scales_in_preview_and_png(
    snapshot, qtbot, kind
) -> None:
    plot = snapshot.plots[0]
    if kind == "curve":
        curve = replace(
            plot.curves[0],
            x_data=np.array([50.0]),
            y_data=np.array([50.0]),
            has_pen=False,
            symbol="o",
            symbol_size=5.0,
            symbol_pen=PenSnapshot(color="#FFE53935", width_px=4.0),
            symbol_brush=BrushSnapshot(color="#00000000"),
            px_mode=True,
        )
        plot = replace(plot, curves=(curve,), show_title=False)
    else:
        point = CursorPointSnapshot(
            "curve-demo",
            50.0,
            50.0,
            symbol="o",
            size_px=5.0,
            px_mode=True,
            pen=PenSnapshot(color="#FFE53935", width_px=4.0),
            brush=BrushSnapshot(color="#00000000"),
        )
        plot = replace(
            plot,
            curves=(replace(plot.curves[0], visible=False),),
            show_title=False,
            cursors=(
                CursorSnapshot("cursor-a", 50.0, color="#1658DB", points=(point,)),
            ),
        )
    snapshot = replace(snapshot, plots=(plot,))
    canvas = replace(
        _canvas(snapshot),
        size=Size2D(25.4, 25.4),
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(500, 500)
    view.show()
    view.actual_size()
    qtbot.waitExposed(view)
    if kind == "curve":
        data_item = next(
            item for item in view.scene_model.items() if hasattr(item, "curve")
        )
        scatter = data_item.scatter
    else:
        scatter = next(
            item
            for item in view.scene_model.items()
            if isinstance(item, pg.ScatterPlotItem)
            and item.isVisible()
            and item.opts["pen"].color().name() == "#e53935"
        )
    point = view.mapFromScene(scatter.mapToScene(QPointF(50.0, 50.0)))

    def border_coverage(target: QImage, row: int) -> float:
        coverage = 0.0
        for x in range(target.width()):
            color = target.pixelColor(x, row)
            if color.red() > 180 and color.green() < 120 and color.blue() < 120:
                coverage += color.alpha() / 255.0
        return coverage

    preview = view.viewport().grab().toImage()
    _assert_expected_dpr(preview)
    dpr = preview.devicePixelRatio()
    assert scatter.opts["pen"].widthF() == pytest.approx(12.5 * dpr)
    assert scatter.opts["size"] == pytest.approx(15.625 * dpr)
    preview_coverage = border_coverage(preview, round(point.y() * dpr))
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=300.0)
    image = CanvasPainter(view.scene_model, canvas, output).render_png_image()
    assert scatter.opts["pen"].widthF() == pytest.approx(12.5)
    assert scatter.opts["size"] == pytest.approx(15.625)
    png_point = view.mapToScene(point)
    png_row = round(png_point.y() * image.width() / canvas.size.width_mm)
    png_coverage = border_coverage(image, png_row)
    assert preview_coverage == pytest.approx(25.0 * dpr, abs=2.0 * dpr)
    assert png_coverage == pytest.approx(25.0, abs=2.0)


@pytest.mark.parametrize("kind", ["cursor", "region"])
def test_axis_aligned_overlays_prepare_preview(snapshot, qtbot, kind) -> None:
    plot = snapshot.plots[0]
    if kind == "cursor":
        plot = replace(
            plot,
            cursors=(CursorSnapshot("cursor-a", 50.0, line_width=2.0),),
        )
    else:
        plot = replace(
            plot,
            regions=(RegionSnapshot(20.0, 30.0, pen=PenSnapshot(width_px=2.0)),),
        )
    snapshot = replace(snapshot, plots=(plot,))
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(500, 500)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    assert view.scene_model is not None


def test_small_frame_geometry_is_not_expanded_by_plot_layout(snapshot) -> None:
    canvas = replace(_canvas(snapshot), plot_frame=PlotFrame(45.0, 45.0, 10.0, 10.0))
    scene = SnapshotScene(snapshot, canvas)
    item = scene.plot_items["plot-demo"]
    assert item.geometry() == QRectF(45.0, 45.0, 10.0, 10.0)
    assert item.sceneBoundingRect() == item.geometry()
    assert item.flags() & QGraphicsWidget.GraphicsItemFlag.ItemClipsChildrenToShape

    elements = frozenset({"curves", "axes", "grid"})
    scene = SnapshotScene(snapshot, canvas, include_elements=elements)
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=300.0)
    image = CanvasPainter(
        scene, canvas, replace(output, include_elements=elements)
    ).render_png_image()
    scale = image.width() / canvas.size.width_mm
    just_outside = round(
        (canvas.plot_frame.x_mm + canvas.plot_frame.width_mm + 1) * scale
    )
    middle_y = round((canvas.plot_frame.y_mm + canvas.plot_frame.height_mm / 2) * scale)
    assert image.pixelColor(just_outside, middle_y).alpha() == 0


@pytest.mark.parametrize("corner", ["tl", "tr", "bl", "br"])
def test_corner_resize_stays_inside_canvas(snapshot, qtbot, corner) -> None:
    canvas = replace(
        _canvas(snapshot),
        plot_frame=PlotFrame(30.0, 20.0, 200.0, 150.0),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view._drag_start_frame = canvas.plot_frame
    view._drag_corner = corner
    frame = view._resized_frame(QPointF(1000.0, 1000.0))
    assert frame.x_mm >= -1e-9
    assert frame.y_mm >= -1e-9
    assert frame.x_mm + frame.width_mm <= canvas.size.width_mm + 1e-9
    assert frame.y_mm + frame.height_mm <= canvas.size.height_mm + 1e-9
    assert frame.aspect == pytest.approx(canvas.plot_frame.aspect)


def test_canvas_background_change_preserves_ranges_and_actual_size_is_idempotent(
    snapshot, qtbot
) -> None:
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    box.setYRange(42.0, 58.0, padding=0.0)
    expected = view.current_ranges()

    view.set_canvas(replace(canvas, background=BackgroundMode.WHITE))
    assert view.scene_model is not None
    assert view.current_ranges() == expected
    assert view.scene_model.canvas.background == BackgroundMode.WHITE

    view.actual_size()
    first = view.transform().m11()
    view.actual_size()
    assert view.transform().m11() == pytest.approx(first)
    assert first == pytest.approx(DEFAULT_DPI / MM_PER_INCH)

    box.setYRange(43.0, 57.0, padding=0.0)
    view.restore_opened_view()
    assert view.current_ranges()["plot-demo"] == pytest.approx((0.0, 100.0, 40.0, 60.0))


def test_manual_frame_move_and_corner_resize_keep_aspect(snapshot, qtbot) -> None:
    canvas = _canvas(snapshot)
    canvas = replace(
        canvas,
        plot_frame=PlotFrame(
            (canvas.size.width_mm - 200.0) / 2.0,
            (canvas.size.height_mm - 150.0) / 2.0,
            200.0,
            150.0,
        ),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    changes = []
    view.frame_edited.connect(changes.append)
    original = view.plot_frame
    original_view_box = (
        view.scene_model.plot_items["plot-demo"].getViewBox().sceneBoundingRect()
    )

    top_left = view.mapFromScene(QPointF(original.x_mm, original.y_mm))
    top_right = view.mapFromScene(
        QPointF(original.x_mm + original.width_mm, original.y_mm)
    )
    edge = (top_left + top_right) / 2.0
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=edge)
    moved_pos = QPoint(edge.x() + 20, edge.y() + 15)
    QTest.mouseMove(view.viewport(), moved_pos)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=moved_pos)
    assert changes
    moved = changes[-1]
    assert moved.x_mm > original.x_mm
    assert moved.y_mm > original.y_mm
    assert moved.aspect == pytest.approx(original.aspect)
    assert view.scene_model.canvas.plot_frame == moved
    moved_box = (
        view.scene_model.plot_items["plot-demo"].getViewBox().sceneBoundingRect()
    )
    assert moved_box.left() > original_view_box.left()
    assert moved_box.top() > original_view_box.top()

    handle = view._handle_rects()["br"].center()
    handle_pos = QPoint(handle.x(), handle.y())
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=handle_pos)
    resized_pos = QPoint(handle_pos.x() - 50, handle_pos.y() - 35)
    QTest.mouseMove(view.viewport(), resized_pos)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=resized_pos)
    resized = changes[-1]
    assert resized.width_mm < moved.width_mm
    assert resized.aspect == pytest.approx(moved.aspect)
    assert view.scene_model.canvas.plot_frame == resized


def test_refresh_replaces_preview_and_keeps_canvas_controls(
    qapp, qtbot, capture_spy
) -> None:
    from src.ui.export.export_workbench_service import ExportWorkbenchService

    ExportWorkbenchService._reset_for_tests()
    try:
        from PySide6.QtWidgets import QWidget

        source = QWidget()
        qtbot.addWidget(source)
        service = ExportWorkbenchService.get_instance()
        wb = service.open(source)
        first_scene = wb.canvas_view.scene_model
        assert first_scene is not None
        assert wb.ribbon.fit_button.isEnabled()
        assert wb.ribbon.actual_button.isEnabled()
        assert wb.ribbon.checker_button.isEnabled()
        assert wb.ribbon.export_button.isEnabled()
        assert all(
            button.isEnabled()
            for button in (
                wb.ribbon.select_button,
                wb.ribbon.text_button,
                wb.ribbon.arrow_button,
                wb.ribbon.rectangle_button,
            )
        )
        assert wb.ribbon.copy_button.isEnabled()
        from src.core.report_annotation import ReportAnnotation

        annotation = ReportAnnotation.create(
            "rect", ((20, 40), (40, 60)), plot_id="plot-demo"
        )
        wb.canvas_view.annotation_controller.history = (
            wb.canvas_view.annotation_controller.history.add(annotation)
        )

        wb.canvas_panel.background_combo.setCurrentIndex(
            wb.canvas_panel.background_combo.findData(BackgroundMode.WHITE)
        )
        wb.ribbon.refresh_button.click()
        assert wb.canvas_view.scene_model is not first_scene
        assert wb.canvas_view.snapshot.revision == 2
        assert wb.canvas_spec.background == BackgroundMode.WHITE
        assert wb.canvas_view.annotation_controller.history.items == (annotation,)
        assert wb.ribbon.copy_button.isEnabled()
        assert wb.step_bar.current_step == 1
    finally:
        ExportWorkbenchService._reset_for_tests()
