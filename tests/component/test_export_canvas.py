"""A4 画布面板、独立预览覆盖层与固定 X 交互。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest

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
    CanvasPreset,
    CanvasSpec,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
)
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.canvas_view import CanvasView
from src.ui.export.renderer import CanvasPainter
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
        return make_export_snapshot(revision=revision, snapshot_id=f"snapshot-{revision}")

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
    panel.preset_combo.setCurrentIndex(panel.preset_combo.findData(CanvasPreset.PPT_4_3))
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
    assert panel.width_spin.value() == pytest.approx(from_mm(before.width_mm, LengthUnit.CM))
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
    assert centered.x_mm == pytest.approx((PPT_16_9_SIZE_MM.width_mm - centered.width_mm) / 2.0)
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


def test_fixed_x_only_disables_horizontal_mouse_axes(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    assert box.state["mouseEnabled"] == [False, True]

    view.set_fixed_x(False)
    assert box.state["mouseEnabled"] == [True, True]
    view.set_fixed_x(True)
    assert box.state["mouseEnabled"] == [False, True]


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

    handle = view._handle_rects()["br"].center()
    handle_pos = QPoint(handle.x(), handle.y())
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=handle_pos)
    resized_pos = QPoint(handle_pos.x() - 50, handle_pos.y() - 35)
    QTest.mouseMove(view.viewport(), resized_pos)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=resized_pos)
    resized = changes[-1]
    assert resized.width_mm < moved.width_mm
    assert resized.aspect == pytest.approx(moved.aspect)


def test_refresh_replaces_preview_and_keeps_canvas_controls(qapp, qtbot, capture_spy) -> None:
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
        assert not wb.ribbon.export_button.isEnabled()
        assert not wb.ribbon.copy_button.isEnabled()

        wb.canvas_panel.background_combo.setCurrentIndex(
            wb.canvas_panel.background_combo.findData(BackgroundMode.WHITE)
        )
        wb.ribbon.refresh_button.click()
        assert wb.canvas_view.scene_model is not first_scene
        assert wb.canvas_view.snapshot.revision == 2
        assert wb.canvas_spec.background == BackgroundMode.WHITE
        assert wb.step_bar.current_step == 1
    finally:
        ExportWorkbenchService._reset_for_tests()
