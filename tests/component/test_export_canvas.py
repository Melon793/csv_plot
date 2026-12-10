"""A4 画布面板、独立预览覆盖层与双轴锁定。"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPoint, QPointF, QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGraphicsWidget

from src.core.export_math import (
    DEFAULT_DPI,
    MM_PER_INCH,
    PPT_16_9_SIZE_MM,
    contain_frame,
    from_mm,
    physical_to_pixels,
    to_mm,
)
from src.core.export_models import (
    BackgroundMode,
    BrushSnapshot,
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    CursorPointSnapshot,
    CursorSnapshot,
    ExportAction,
    LegendEntrySnapshot,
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
    # 本文件断言 96DPI 物理尺寸（px→mm），样式随版框缩放的用例见
    # test_export_style_scale.py。
    return CanvasSpec(
        size=PPT_16_9_SIZE_MM,
        preset=CanvasPreset.PPT_16_9,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=contain_frame(PPT_16_9_SIZE_MM, 4.0 / 3.0),
        background=BackgroundMode.TRANSPARENT,
        scale_styles=False,
    )


def test_default_canvas_is_ppt_16_9_transparent_and_reports_300dpi(panel) -> None:
    spec = panel.canvas_spec
    assert spec is not None
    assert spec.preset == CanvasPreset.PPT_16_9
    assert spec.size == PPT_16_9_SIZE_MM
    assert spec.background == BackgroundMode.TRANSPARENT
    assert physical_to_pixels(spec.size, DEFAULT_DPI) == (4000, 2250)
    assert "4000 × 2250 px" in panel.output_value.text()


def test_plot_preset_is_20_by_9_and_keeps_ppt_width(panel) -> None:
    panel.preset_combo.setCurrentIndex(
        panel.preset_combo.findData(CanvasPreset.PPT_16_9_PLOT)
    )
    spec = panel.canvas_spec
    assert spec is not None
    assert spec.preset == CanvasPreset.PPT_16_9_PLOT
    assert spec.size.width_mm == pytest.approx(PPT_16_9_SIZE_MM.width_mm)
    assert spec.size.width_mm / spec.size.height_mm == pytest.approx(20.0 / 9.0)
    assert "4000 × 1800 px" in panel.output_value.text()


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


def test_stretch_is_default_and_keep_has_distinct_geometry(panel) -> None:
    # 产品默认：拉伸填满（铺满画布、不裁切）。
    assert panel.stretch_radio.isChecked()
    assert not panel.keep_radio.isChecked()
    assert panel.canvas_spec.layout_mode == CanvasLayoutMode.STRETCH
    stretched = panel.canvas_spec.plot_frame
    assert stretched.x_mm == pytest.approx(0.0)
    assert stretched.y_mm == pytest.approx(0.0)
    assert stretched.width_mm == pytest.approx(PPT_16_9_SIZE_MM.width_mm)
    assert stretched.height_mm == pytest.approx(PPT_16_9_SIZE_MM.height_mm)
    # 338.67 / 254.0 = 1.333；190.5 / 190.5 = 1.00
    assert "拉伸填满" in panel.mode_value.text()
    assert "X ×1.33" in panel.mode_value.text()
    assert "Y ×1.00" in panel.mode_value.text()

    panel.keep_radio.setChecked(True)
    assert not panel.stretch_radio.isChecked()
    assert panel.canvas_spec.layout_mode == CanvasLayoutMode.CONTAIN
    keep = panel.canvas_spec.plot_frame
    assert keep.x_mm > 0.0
    assert keep.y_mm == pytest.approx(0.0)
    assert keep.aspect == pytest.approx(4.0 / 3.0)
    assert panel.mode_value.text().startswith("保持比例")
    assert "左右各" in panel.mode_value.text()


def test_layout_mode_cards_are_clickable_across_full_card(panel, qtbot) -> None:
    """卡片内容自绘、QRadioButton 文字为空，整块卡片都必须响应点击。"""

    panel.resize(380, 700)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)
    corner = QPoint(panel.keep_radio.width() - 6, panel.keep_radio.height() - 6)
    # 点右下角：远离原生 indicator/text 的默认命中矩形。
    qtbot.mouseClick(panel.keep_radio, Qt.MouseButton.LeftButton, pos=corner)
    assert panel.keep_radio.isChecked()
    assert panel.layout_mode is CanvasLayoutMode.CONTAIN
    # 已选中的卡再点不会取消选中。
    qtbot.mouseClick(panel.keep_radio, Qt.MouseButton.LeftButton, pos=corner)
    assert panel.keep_radio.isChecked()
    # 右侧卡同样整块可点，切回拉伸填满。
    qtbot.mouseClick(panel.stretch_radio, Qt.MouseButton.LeftButton, pos=corner)
    assert panel.stretch_radio.isChecked()
    assert panel.layout_mode is CanvasLayoutMode.STRETCH


def test_layout_mode_card_click_is_ignored_when_disabled(qtbot) -> None:
    """未捕获快照时面板禁用，点击卡片不得改变布局模式。"""

    panel = CanvasPanel()
    panel.resize(380, 700)
    qtbot.addWidget(panel)
    panel.show()
    qtbot.waitExposed(panel)
    card = panel.keep_radio
    qtbot.mouseClick(
        card,
        Qt.MouseButton.LeftButton,
        pos=QPoint(card.width() - 6, card.height() - 6),
    )
    assert not card.isChecked()
    assert panel.layout_mode is CanvasLayoutMode.STRETCH


def test_margin_and_background_changes_emit_new_spec(panel) -> None:
    changes = []
    panel.spec_changed.connect(changes.append)
    panel.margin_spin.setValue(10.0)
    assert panel.canvas_spec.margin_mm == pytest.approx(10.0)
    # 默认拉伸填满：版框 = 画布内缩边距。
    margin_frame = panel.canvas_spec.plot_frame
    assert margin_frame.x_mm == pytest.approx(10.0)
    assert margin_frame.width_mm == pytest.approx(
        PPT_16_9_SIZE_MM.width_mm - 20.0
    )

    panel.background_combo.setCurrentIndex(
        panel.background_combo.findData(BackgroundMode.WHITE)
    )
    assert panel.canvas_spec.background == BackgroundMode.WHITE
    assert len(changes) == 2


def test_margin_above_half_canvas_is_clamped(panel) -> None:
    changes = []
    panel.spec_changed.connect(changes.append)
    panel.margin_spin.setValue(200.0)

    assert panel.canvas_spec.margin_mm == 0.0
    assert changes
    assert changes[-1].margin_mm == 0.0
    assert panel.canvas_spec.plot_frame.width_mm == pytest.approx(
        PPT_16_9_SIZE_MM.width_mm
    )


def test_after_margin_clamp_preset_change_still_emits(panel) -> None:
    changes = []
    panel.spec_changed.connect(changes.append)
    panel.margin_spin.setValue(200.0)
    before = len(changes)

    panel.preset_combo.setCurrentIndex(
        panel.preset_combo.findData(CanvasPreset.PPT_4_3)
    )
    panel.background_combo.setCurrentIndex(
        panel.background_combo.findData(BackgroundMode.WHITE)
    )

    assert len(changes) == before + 2
    assert panel.canvas_spec.preset == CanvasPreset.PPT_4_3


def test_px_unit_raises_spin_maximum_to_cover_spec(panel) -> None:
    panel.unit_combo.setCurrentIndex(panel.unit_combo.findData(LengthUnit.PX))

    expected_max = from_mm(100_000.0, LengthUnit.PX, dpi=DEFAULT_DPI)
    assert panel.width_spin.maximum() == pytest.approx(expected_max)
    assert panel.height_spin.maximum() == pytest.approx(expected_max)
    assert panel.margin_spin.maximum() == pytest.approx(expected_max)

    # 旧实现把上限固定成 100000，300000px 会被静默钳制而控件与 spec 分叉。
    panel.width_spin.setValue(300_000.0)
    assert panel.canvas_spec.size.width_mm == pytest.approx(
        to_mm(300_000.0, LengthUnit.PX, dpi=DEFAULT_DPI)
    )


def test_snapshot_scene_dispose_releases_wrappers(snapshot) -> None:
    scene = SnapshotScene(snapshot, _canvas(snapshot))
    assert scene.curve_items

    scene.dispose()

    assert scene.scene.items() == []
    assert scene.plot_items == {}
    assert scene.curve_items == {}
    assert scene.legend_items == {}
    assert scene._device_prepared is False


def test_rebuild_scene_clears_old_scene_items(snapshot, qtbot) -> None:
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    old_model = view.scene_model
    old_scene = view.scene()
    assert old_scene.items()

    view.set_canvas(replace(canvas, text_scale=1.1))

    assert old_scene.items() == []
    assert old_model.plot_items == {}
    assert old_model.curve_items == {}
    assert old_model.legend_items == {}
    assert view.scene_model is not old_model


def test_rebuild_scene_disposes_old_model(snapshot, qtbot) -> None:
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    old_model = view.scene_model
    assert old_model.curve_items

    view.set_canvas(replace(canvas, text_scale=1.1))

    # 旧模型必须完整 dispose：场景清空、曲线表清空，预览只指向新模型。
    assert old_model.scene.items() == []
    assert old_model.curve_items == {}
    assert view.scene_model is not old_model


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


def test_canvas_page_border_is_drawn_in_viewport_coordinates(snapshot, qtbot) -> None:
    """页面实线是唯一成品边界；必须按视口坐标画，否则会被再乘一次视图缩放。

    透明背景下画布没有填充色，这条实线是用户唯一能看到的页面边界。
    """

    canvas = _canvas(snapshot)
    assert canvas.background == BackgroundMode.TRANSPARENT
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 600)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    image = view.grab().toImage()
    dpr = image.devicePixelRatio()

    def is_dark_near(scene_x: float, scene_y: float, pad: int = 3) -> bool:
        point = view.mapFromScene(QPointF(scene_x, scene_y))
        cx, cy = int(round(point.x() * dpr)), int(round(point.y() * dpr))
        radius = max(1, int(round(pad * dpr)))
        for y in range(cy - radius, cy + radius + 1):
            for x in range(cx - radius, cx + radius + 1):
                if not (0 <= x < image.width() and 0 <= y < image.height()):
                    continue
                color = image.pixelColor(x, y)
                if (color.red() + color.green() + color.blue()) / 3.0 < 140.0:
                    return True
        return False

    size = canvas.size
    mid_x = size.width_mm / 2.0
    mid_y = size.height_mm / 2.0
    assert is_dark_near(0.0, mid_y)
    assert is_dark_near(size.width_mm, mid_y)
    assert is_dark_near(mid_x, 0.0)
    assert is_dark_near(mid_x, size.height_mm)
    # 实线贴在画布边缘（1.5px），画布内侧不是边框。
    assert not is_dark_near(5.0, mid_y)


def test_page_border_visible_on_dark_preview_without_checker(snapshot, qtbot) -> None:
    """深色查看底 + 关棋盘格时，页面实线必须是浅色，否则边界与底色同色。"""

    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 600)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    view.set_dark_preview(True)
    view.set_checker(False)
    view.viewport().update()
    for _ in range(3):
        qtbot.wait(10)
    image = view.grab().toImage()
    dpr = image.devicePixelRatio()

    def max_luma_near(scene_x: float, scene_y: float, pad: int = 2) -> int:
        point = view.mapFromScene(QPointF(scene_x, scene_y))
        cx, cy = int(round(point.x() * dpr)), int(round(point.y() * dpr))
        radius = max(1, int(round(pad * dpr)))
        best = 0
        for y in range(cy - radius, cy + radius + 1):
            for x in range(cx - radius, cx + radius + 1):
                if not (0 <= x < image.width() and 0 <= y < image.height()):
                    continue
                color = image.pixelColor(x, y)
                best = max(best, (color.red() + color.green() + color.blue()) // 3)
        return best

    size = view.canvas.size
    mid_y = size.height_mm / 2.0
    assert max_luma_near(0.0, mid_y) >= 110
    assert max_luma_near(5.0, mid_y) <= 70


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


def test_preview_axes_stay_locked_to_snapshot(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    assert box.state["mouseEnabled"] == [False, False]

    before = box.viewRange()
    center = view.mapFromScene(view.canvas_scene_rect().center())
    wheel = QWheelEvent(
        QPointF(center),
        QPointF(view.viewport().mapToGlobal(center)),
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(view.viewport(), wheel)
    assert box.viewRange() == before

    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=center)
    QTest.mouseMove(view.viewport(), center + QPoint(36, 18), delay=1)
    QTest.mouseRelease(
        view.viewport(), Qt.MouseButton.LeftButton, pos=center + QPoint(36, 18)
    )
    qtbot.wait(20)
    assert box.viewRange() == before


def test_legend_offset_is_preserved_when_source_is_not_aligned(snapshot, qtbot) -> None:
    plot = snapshot.plots[0]
    legend = replace(
        plot.legend,
        entries=(
            LegendEntrySnapshot(
                curve_id=plot.curves[0].curve_id,
                label="speed",
                color="#1658DB",
            ),
        ),
        rect_normalized=(0.0, 0.0, 0.4, 0.2),
        align_to_viewbox=False,
    )
    snapshot = replace(
        snapshot, plots=(replace(plot, legend=legend, show_legend=True),)
    )
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    scene = view.scene_model
    plot_id = snapshot.layout.plot_ids[0]
    clip = scene.legend_items[plot_id]
    item = scene.plot_items[plot_id]
    view_box = item.getViewBox()
    view_rect = view_box.mapRectToScene(view_box.mapRectFromParent(view_box.geometry()))

    assert clip.geometry().left() < view_rect.left() - 1.0


def test_hidden_legend_creates_no_overlay_item(snapshot, qtbot) -> None:
    plot = snapshot.plots[0]
    legend = replace(plot.legend, visible=False)
    snapshot = replace(
        snapshot, plots=(replace(plot, legend=legend, show_legend=False),)
    )
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    assert snapshot.layout.plot_ids[0] not in view.scene_model.legend_items


def test_ctrl_wheel_zooms_preview_but_plain_wheel_does_not(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    center = view.mapFromScene(view.canvas_scene_rect().center())
    before = view.current_percent()

    def wheel(modifiers) -> None:
        event = QWheelEvent(
            QPointF(center),
            QPointF(view.viewport().mapToGlobal(center)),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            modifiers,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(view.viewport(), event)
        qtbot.wait(10)

    wheel(Qt.KeyboardModifier.NoModifier)
    assert view.current_percent() == pytest.approx(before)

    wheel(Qt.KeyboardModifier.ControlModifier)
    assert view.current_percent() == pytest.approx(before * 1.25, rel=0.01)


def test_export_legend_aligns_with_rebuilt_viewbox(snapshot, qtbot) -> None:
    plot = snapshot.plots[0]
    legend = replace(
        plot.legend,
        entries=(
            LegendEntrySnapshot(
                curve_id=plot.curves[0].curve_id,
                label="speed",
                color="#1658DB",
            ),
        ),
        align_to_viewbox=True,
    )
    snapshot = replace(
        snapshot, plots=(replace(plot, legend=legend, show_legend=True),)
    )
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    scene = view.scene_model
    plot_id = snapshot.layout.plot_ids[0]
    assert plot_id in scene.legend_items

    clip = scene.legend_items[plot_id]
    item = scene.plot_items[plot_id]
    view_box = item.getViewBox()
    view_rect = view_box.mapRectToScene(view_box.mapRectFromParent(view_box.geometry()))

    assert clip.geometry().left() == pytest.approx(view_rect.left(), abs=0.01)
    assert clip.geometry().width() == pytest.approx(view_rect.width(), abs=0.01)


def test_zoom_percent_roundtrip_and_clamps(snapshot, qtbot) -> None:
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()
    qtbot.waitExposed(view)
    labels: list[str] = []
    view.zoom_changed.connect(labels.append)

    view.actual_size()
    assert view.zoom_label() == "100%"
    assert view.current_percent() == pytest.approx(100.0, abs=0.01)
    center_before = view.mapToScene(view.viewport().rect().center())

    view.zoom_by(10.0)
    center_after = view.mapToScene(view.viewport().rect().center())
    assert center_after.x() == pytest.approx(center_before.x(), abs=1.0)
    assert center_after.y() == pytest.approx(center_before.y(), abs=1.0)
    assert view.current_percent() == pytest.approx(400.0, abs=0.01)
    assert labels[-1] == "400%"

    view.zoom_by(0.001)
    assert view.current_percent() == pytest.approx(10.0, abs=0.01)
    assert labels[-1] == "10%"

    view.fit_canvas()
    assert view.zoom_label() == "适应"
    assert labels[-1] == "适应"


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
        "tests/component/test_export_canvas.py::"
        "test_vertical_cursor_preview_thickness_ignores_data_range",
        "tests/component/test_export_canvas.py::"
        "test_vertical_cursor_preview_and_png_share_physical_width",
        "tests/component/test_export_canvas.py::"
        "test_axis_aligned_overlays_prepare_preview[cursor]",
        "tests/component/test_export_canvas.py::"
        "test_axis_aligned_overlays_prepare_preview[region]",
    ]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *node_ids,
            "-q",
            "-n",
            "0",
            "-p",
            "no:cacheprovider",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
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

    def red_extent(target: QImage) -> float:
        xs, ys = [], []
        for y in range(target.height()):
            for x in range(target.width()):
                color = target.pixelColor(x, y)
                if color.red() > 180 and color.green() < 120 and color.blue() < 120:
                    xs.append(x)
                    ys.append(y)
        return float(max(max(xs) - min(xs), max(ys) - min(ys)) + 1)

    preview = view.viewport().grab().toImage()
    _assert_expected_dpr(preview)
    dpr = preview.devicePixelRatio()
    assert scatter.opts["pen"].widthF() == pytest.approx(12.5 * dpr)
    # 尺寸是逻辑像素：DPR 由 Qt 在光栅阶段乘一次，预览不能再乘。
    assert scatter.opts["size"] == pytest.approx(15.625)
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
    # 外径：预览物理尺寸必须是 PNG 的 DPR 倍（覆盖率只测边框，抓不到尺寸错）。
    assert red_extent(preview) == pytest.approx(red_extent(image) * dpr, abs=3.0)


def _cursor_frame_view(snapshot, qtbot):
    plot = replace(
        snapshot.plots[0],
        cursors=(CursorSnapshot("cursor-a", 50.0, line_width=4.0),),
        show_title=False,
    )
    snapshot = replace(snapshot, plots=(plot,))
    canvas = replace(
        _canvas(snapshot),
        size=Size2D(25.4, 25.4),
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
    )
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(600, 600)
    view.show()
    view.actual_size()
    qtbot.waitExposed(view)
    line = next(
        item
        for item in view.scene_model.scene.items()
        if isinstance(item, pg.InfiniteLine)
    )
    return view, line


def test_vertical_cursor_preview_thickness_ignores_data_range(snapshot, qtbot) -> None:
    view, line = _cursor_frame_view(snapshot, qtbot)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    scale = view.transform().m11()
    expected = 4.0 * (MM_PER_INCH / 96.0) * scale

    def settle(edit) -> tuple[float, float]:
        # 信号被阻断的 setRange 不会自发落地矩阵；这正是首帧补偿容易读到
        # 旧缩放的真实路径，prepare_preview_device 必须先同步。
        with QSignalBlocker(box):
            edit()
        view.scene_model.prepare_preview_device(
            view.viewportTransform(), scale, view.viewport().devicePixelRatioF()
        )
        transform = line.deviceTransform(view.viewportTransform())
        thickness = line.pen.widthF() * math.hypot(transform.m21(), transform.m22())
        return line.pen.widthF(), thickness

    base_width, base = settle(lambda: box.setYRange(40.0, 60.0, padding=0.0))
    wide_width, wide = settle(lambda: box.setYRange(0.0, 1e6, padding=0.0))
    remote_width, remote = settle(
        lambda: box.setXRange(-1e5, 1e5, padding=0.0)
    )
    # Qt 的 QPen 宽度上限（1e4）之外只能变细，不能出现异常宽线。
    insane_width, insane = settle(
        lambda: box.setXRange(-5e8, 5e8, padding=0.0)
    )

    assert base == pytest.approx(expected, rel=1e-6)
    assert wide == pytest.approx(expected, rel=1e-6)
    assert remote == pytest.approx(expected, rel=1e-6)
    # 只改 Y：厚度轴缩放不变，补偿值原样；只改 X：补偿值必须变。
    assert wide_width == pytest.approx(base_width)
    assert not math.isclose(remote_width, base_width, rel_tol=1e-6)
    assert insane_width <= 1e4
    assert insane <= expected


def test_vertical_cursor_preview_and_png_share_physical_width(snapshot, qtbot) -> None:
    view, _line = _cursor_frame_view(snapshot, qtbot)
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    scene_point = box.mapViewToScene(QPointF(50.0, 50.0))
    preview_point = view.mapFromScene(scene_point)

    def red_coverage(target: QImage, row: int) -> float:
        coverage = 0.0
        for x in range(target.width()):
            color = target.pixelColor(x, row)
            if color.red() > 120 and color.green() < 120 and color.blue() < 120:
                coverage += color.alpha() / 255.0
        return coverage

    preview = view.viewport().grab().toImage()
    _assert_expected_dpr(preview)
    dpr = preview.devicePixelRatio()
    preview_coverage = red_coverage(preview, round(preview_point.y() * dpr))

    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=300.0)
    image = CanvasPainter(view.scene_model, view.canvas, output).render_png_image()
    png_row = round(scene_point.y() * image.width() / view.canvas.size.width_mm)
    png_coverage = red_coverage(image, png_row)

    assert preview_coverage == pytest.approx(12.5 * dpr, abs=2.0 * dpr)
    assert png_coverage == pytest.approx(12.5, abs=1.5)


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
    scale = view.transform().m11()
    view.scene_model.prepare_preview_device(
        view.viewportTransform(), scale, view.viewport().devicePixelRatioF()
    )
    lines = [
        item
        for item in view.scene_model.scene.items()
        if isinstance(item, pg.InfiniteLine)
    ]
    assert lines
    for line in lines:
        transform = line.deviceTransform(view.viewportTransform())
        thickness = line.pen.widthF() * math.hypot(transform.m21(), transform.m22())
        assert thickness == pytest.approx(
            2.0 * (MM_PER_INCH / 96.0) * scale, rel=1e-6
        )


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


def test_frame_drag_is_locked_in_both_modes(snapshot, qtbot) -> None:
    """两档都锁定版框：拖动不会移动内容，避免把子图推出画布。"""

    for mode in (CanvasLayoutMode.CONTAIN, CanvasLayoutMode.STRETCH):
        canvas = replace(_canvas(snapshot), layout_mode=mode)
        view = CanvasView(snapshot, canvas)
        qtbot.addWidget(view)
        view.resize(900, 620)
        view.show()
        view.fit_canvas()
        qtbot.waitExposed(view)
        changes = []
        view.frame_edited.connect(changes.append)
        frame = view.plot_frame
        left_top = view.mapFromScene(QPointF(frame.x_mm, frame.y_mm))
        right_top = view.mapFromScene(
            QPointF(frame.x_mm + frame.width_mm, frame.y_mm)
        )
        edge = (left_top + right_top) / 2.0
        start = QPoint(round(edge.x()), round(edge.y()))
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        moved = QPoint(start.x() + 20, start.y() + 15)
        QTest.mouseMove(view.viewport(), moved)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=moved)
        assert changes == []
        assert view.plot_frame == frame
        assert view._hit_frame(edge) == (None, None)
        view.close()


def test_blank_band_dots_only_for_opaque_keep_mode(snapshot, qtbot) -> None:
    """留白点阵只在“保持比例 + 非透明背景”时出现；拉伸没有留白。"""

    class _Recorder:
        def __init__(self) -> None:
            self.rects: list = []

        def setPen(self, *args, **kwargs) -> None:
            pass

        def setBrush(self, *args, **kwargs) -> None:
            pass

        def drawRect(self, rect) -> None:
            self.rects.append(rect)

    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)

    recorder = _Recorder()
    view._draw_blank_bands(recorder)
    assert recorder.rects == []

    view.set_canvas(replace(view.canvas, background=BackgroundMode.WHITE))
    recorder = _Recorder()
    view._draw_blank_bands(recorder)
    assert len(recorder.rects) == 2
    frame = view.canvas.plot_frame
    left_band, right_band = recorder.rects
    left_edge = view.mapFromScene(QPointF(frame.x_mm, 0.0)).x()
    right_edge = view.mapFromScene(
        QPointF(frame.x_mm + frame.width_mm, 0.0)
    ).x()
    assert left_band.right() == pytest.approx(left_edge, abs=0.5)
    assert right_band.left() == pytest.approx(right_edge, abs=0.5)
    assert left_band.height() > 0.0
    assert right_band.height() > 0.0

    view.set_canvas(
        replace(
            view.canvas,
            layout_mode=CanvasLayoutMode.STRETCH,
            plot_frame=PlotFrame(
                0.0,
                0.0,
                view.canvas.size.width_mm,
                view.canvas.size.height_mm,
            ),
        )
    )
    recorder = _Recorder()
    view._draw_blank_bands(recorder)
    assert recorder.rects == []


def test_stretch_keeps_axis_strip_physical_size(snapshot) -> None:
    """关闭样式缩放时：拉伸只放大 ViewBox，轴条按源物理尺寸固定。"""

    plot = snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(plot.axis.left, width_ratio=0.045, source_width_px=59.0),
        bottom=replace(plot.axis.bottom, height_ratio=0.05, source_height_px=20.0),
    )
    snapshot = replace(snapshot, plots=(replace(plot, axis=axis),))
    size = Size2D(600.0, 200.0)
    frame = PlotFrame(0.0, 0.0, size.width_mm, size.height_mm)
    stretch = CanvasSpec(
        size=size,
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=False,
        plot_frame=frame,
        layout_mode=CanvasLayoutMode.STRETCH,
        scale_styles=False,
    )
    contain = replace(stretch, layout_mode=CanvasLayoutMode.CONTAIN)
    stretch_scene = SnapshotScene(snapshot, stretch)
    contain_scene = SnapshotScene(snapshot, contain)
    stretch_item = stretch_scene.plot_items["plot-demo"]
    contain_item = contain_scene.plot_items["plot-demo"]

    left_mm = 59.0 * MM_PER_INCH / 96.0
    bottom_mm = 20.0 * MM_PER_INCH / 96.0
    assert stretch_item.getAxis("left").width() == pytest.approx(left_mm)
    assert stretch_item.getAxis("bottom").height() == pytest.approx(bottom_mm)
    # 保持比例仍按帧宽比例（0.045 × 600 = 27mm），与拉伸的源尺寸明显不同。
    assert contain_item.getAxis("left").width() == pytest.approx(27.0, rel=0.02)
    assert contain_item.getViewBox().geometry().width() == pytest.approx(
        600.0 - 27.0
    )
    assert stretch_item.getViewBox().geometry().width() == pytest.approx(
        600.0 - left_mm
    )

def test_layout_mode_change_rebuilds_scene(snapshot, qtbot) -> None:
    """纵横比一致时版框不变，也要靠 layout_mode 触发重建（否则轴条不切换）。"""

    plot = snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(plot.axis.left, width_ratio=0.045, source_width_px=59.0),
    )
    snapshot = replace(snapshot, plots=(replace(plot, axis=axis),))
    size = Size2D(600.0, 200.0)
    keep = CanvasSpec(
        size=size,
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=False,
        plot_frame=PlotFrame(0.0, 0.0, size.width_mm, size.height_mm),
        layout_mode=CanvasLayoutMode.CONTAIN,
        scale_styles=False,
    )
    view = CanvasView(snapshot, keep)
    qtbot.addWidget(view)
    before_scene = view.scene_model
    before_width = before_scene.plot_items["plot-demo"].getAxis("left").width()

    view.set_canvas(replace(keep, layout_mode=CanvasLayoutMode.STRETCH))

    assert view.scene_model is not before_scene
    after_width = view.scene_model.plot_items["plot-demo"].getAxis("left").width()
    assert before_width == pytest.approx(27.0, rel=0.02)
    assert after_width == pytest.approx(59.0 * MM_PER_INCH / 96.0)


def test_stretch_export_fills_canvas_width(snapshot) -> None:
    """端到端：拉伸导出铺满画布左右，保持比例仍左右留白。"""

    size = PPT_16_9_SIZE_MM
    stretch = CanvasSpec(
        size=size,
        preset=CanvasPreset.PPT_16_9,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, size.width_mm, size.height_mm),
        background=BackgroundMode.WHITE,
        layout_mode=CanvasLayoutMode.STRETCH,
    )
    keep = replace(
        stretch,
        layout_mode=CanvasLayoutMode.CONTAIN,
        plot_frame=contain_frame(size, 4.0 / 3.0),
    )
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=150.0,
        background=BackgroundMode.WHITE,
    )

    def ink_span(canvas: CanvasSpec) -> tuple[int, int, int]:
        scene = SnapshotScene(snapshot, canvas)
        image = CanvasPainter(scene, canvas, output).render_png_image()

        def has_ink(x: int) -> bool:
            for y in range(0, image.height(), 16):
                if image.pixelColor(x, y) != QColor(255, 255, 255):
                    return True
            return False

        first = next(x for x in range(image.width()) if has_ink(x))
        last = next(
            x for x in range(image.width() - 1, -1, -1) if has_ink(x)
        )
        return first, last, image.width()

    keep_first, keep_last, width = ink_span(keep)
    stretch_first, stretch_last, _ = ink_span(stretch)
    assert keep_first >= 0.05 * width
    assert keep_last <= 0.95 * width
    assert stretch_first < keep_first - 20
    assert stretch_last > keep_last + 20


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
        assert wb.ribbon.zoom_out_button.isEnabled()
        assert wb.ribbon.zoom_percent_button.isEnabled()
        assert wb.ribbon.zoom_in_button.isEnabled()
        assert wb.ribbon.checker_button.isEnabled()
        assert wb.ribbon.export_button.isEnabled()
        assert wb.ribbon.copy_button.isEnabled()

        wb.canvas_panel.background_combo.setCurrentIndex(
            wb.canvas_panel.background_combo.findData(BackgroundMode.WHITE)
        )
        wb.ribbon.refresh_button.click()
        assert wb.canvas_view.scene_model is not first_scene
        assert wb.canvas_view.snapshot.revision == 2
        assert wb.canvas_spec.background == BackgroundMode.WHITE
        assert wb.ribbon.copy_button.isEnabled()
        assert wb.ribbon.export_button.isEnabled()
    finally:
        ExportWorkbenchService._reset_for_tests()


def test_replace_snapshot_preserves_custom_zoom(snapshot, qtbot) -> None:
    """刷新只换内容：用户设的缩放与视口位置必须原样保留。

    旧实现无条件 fit_canvas()，把用户的 24% 推回「适应」。
    """
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.set_zoom_percent(24)
    assert view.zoom_mode == "custom"

    center_before = view.mapToScene(view.viewport().rect().center())
    view.replace_snapshot(
        make_export_snapshot(revision=2, snapshot_id="snapshot-2"), canvas
    )
    center_after = view.mapToScene(view.viewport().rect().center())

    assert view.zoom_mode == "custom"
    assert view.current_percent() == pytest.approx(24.0, abs=0.01)
    assert view.zoom_label() == "24%"
    # 中心漂移只可能来自 centerOn 的量化，容差沿用既有口径（见本文件 zoom 往返用例）。
    assert center_after.x() == pytest.approx(center_before.x(), abs=1.0)
    assert center_after.y() == pytest.approx(center_before.y(), abs=1.0)


def test_replace_snapshot_keeps_fit_mode(snapshot, qtbot) -> None:
    """守门用例：本来就是「适应」时，刷新后仍应是「适应」。"""
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.fit_canvas()

    view.replace_snapshot(
        make_export_snapshot(revision=2, snapshot_id="snapshot-2"), canvas
    )

    assert view.zoom_label() == "适应"
    assert view.zoom_mode == "fit"


def test_replace_snapshot_fits_when_geometry_changed(snapshot, qtbot) -> None:
    """守门用例：画布几何真变了就回到适应，避免旧比例套到新版式。"""
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.set_zoom_percent(24)

    bigger = replace(
        canvas,
        size=Size2D(canvas.size.width_mm * 1.5, canvas.size.height_mm * 1.5),
    )
    view.replace_snapshot(
        make_export_snapshot(revision=2, snapshot_id="snapshot-2"), bigger
    )

    assert view.zoom_label() == "适应"
    assert view.zoom_mode == "fit"


def test_replace_snapshot_fits_when_plot_frame_changed(snapshot, qtbot) -> None:
    """守门用例：版框变了也回到适应。

    只测 size 变化是不够的：判据若被挪到赋值之后，plot_frame 变化会静默失效
    而 size 用例仍然抓得住同一类错误，护栏会漏。
    """
    canvas = _canvas(snapshot)
    view = CanvasView(snapshot, canvas)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.set_zoom_percent(24)

    moved = replace(
        canvas,
        plot_frame=PlotFrame(
            canvas.plot_frame.x_mm + 5.0,
            canvas.plot_frame.y_mm + 5.0,
            canvas.plot_frame.width_mm,
            canvas.plot_frame.height_mm,
        ),
    )
    view.replace_snapshot(
        make_export_snapshot(revision=2, snapshot_id="snapshot-2"), moved
    )

    assert view.zoom_label() == "适应"
    assert view.zoom_mode == "fit"


def test_set_element_visibility_rebuild_keeps_zoom(snapshot, qtbot) -> None:
    """元素可见性切换会重建场景；重建后不得把用户的缩放推回「适应」。

    set_element_visibility 在三参数与当前值相同时会提前 return，
    必须先断言场景真的重建了，否则本例空跑。
    """
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.set_zoom_percent(24)
    old_model = view.scene_model

    view.set_element_visibility(frozenset({"curves"}), frozenset(), frozenset())

    assert view.scene_model is not old_model, "元素集合改变 → 必须真的重建场景"
    assert view.zoom_mode == "custom"
    assert view.current_percent() == pytest.approx(24.0, abs=0.01)
    assert view.zoom_label() == "24%"


def test_replace_snapshot_preserves_actual_size_zoom(snapshot, qtbot) -> None:
    """100%「实际大小」在换快照后必须保持（actual_size 与 set_zoom_percent 是两条路径）。"""
    view = CanvasView(snapshot, _canvas(snapshot))
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.actual_size()
    assert view.zoom_label() == "100%"

    view.replace_snapshot(
        make_export_snapshot(revision=2, snapshot_id="snapshot-2"), view.canvas
    )

    assert view.zoom_label() == "100%"
    assert view.current_percent() == pytest.approx(100.0, abs=0.01)
    assert view.zoom_mode == "actual"


def test_current_preset_refresh_fits_when_canvas_size_changes(qtbot) -> None:
    """「当前图」预设下源像素尺寸变化 → 画布尺寸变化 → 回到「适应」。

    该预设的画布尺寸由源像素推导，尺寸变了就属于新版式：旧缩放比例
    对应的可视范围已不再对应同一块画布，强行保留会让用户看错内容。
    """
    panel = CanvasPanel()
    qtbot.addWidget(panel)
    snap1 = make_export_snapshot(
        revision=1,
        snapshot_id="snapshot-1",
        source_width_px=800.0,
        source_height_px=600.0,
    )
    panel.sync_snapshot(snap1)
    panel.apply_export_preferences(
        preset=CanvasPreset.CURRENT, background=BackgroundMode.WHITE
    )
    spec1 = panel.canvas_spec
    assert spec1 is not None and spec1.preset == CanvasPreset.CURRENT

    view = CanvasView(snap1, spec1)
    qtbot.addWidget(view)
    view.resize(900, 620)
    view.show()
    view.set_zoom_percent(24)

    snap2 = make_export_snapshot(
        revision=2,
        snapshot_id="snapshot-2",
        source_width_px=1200.0,
        source_height_px=900.0,
    )
    spec2 = panel.sync_snapshot(snap2)
    assert spec2.size != spec1.size, "「当前图」预设下源尺寸变化必须改变画布尺寸"

    view.replace_snapshot(snap2, spec2)
    assert view.zoom_label() == "适应"
    assert view.zoom_mode == "fit"
