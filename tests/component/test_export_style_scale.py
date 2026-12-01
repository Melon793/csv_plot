"""版框样式缩放 k：字号/线宽随内容框放大，开关关闭与拉伸态保持物理尺寸。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.core.export_math import MM_PER_INCH
from src.core.export_models import (
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    LengthUnit,
    PlotFrame,
    Size2D,
)
from src.ui.export.snapshot_scene import SnapshotScene
from tests.fixtures.data_factory import make_export_snapshot

PX_TO_MM = MM_PER_INCH / 96.0

pytestmark = pytest.mark.usefixtures("qapp")


def _canvas(width_mm: float, *, scale_styles: bool = True, mode=None) -> CanvasSpec:
    return CanvasSpec(
        size=Size2D(width_mm, width_mm / 1.5),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, width_mm, width_mm / 1.5),
        layout_mode=mode or CanvasLayoutMode.CONTAIN,
        scale_styles=scale_styles,
    )


@pytest.fixture()
def demo_snapshot():
    return make_export_snapshot(source_width_px=800.0, source_height_px=600.0)


def test_style_scale_is_frame_over_source_physical_width(demo_snapshot) -> None:
    source_mm = 800.0 * PX_TO_MM
    scene = SnapshotScene(demo_snapshot, _canvas(source_mm * 1.5))
    assert scene._style_scale == pytest.approx(1.5)
    assert scene._px_to_mm == pytest.approx(PX_TO_MM * 1.5)


def test_style_scale_rescales_curve_pen_and_axis_font(demo_snapshot) -> None:
    source_mm = 800.0 * PX_TO_MM
    scene = SnapshotScene(demo_snapshot, _canvas(source_mm * 1.5))
    plot = demo_snapshot.plots[0]
    curve = plot.curves[0]
    curve_item = scene.curve_items[curve.curve_id]
    pen = curve_item.opts["pen"]
    assert pen.widthF() == pytest.approx(curve.line_width * PX_TO_MM * 1.5)

    plot_item = scene.plot_items[plot.plot_id]
    bottom = plot_item.getAxis("bottom")
    expected_pt = plot.axis.bottom.font_size_pt * 1.5 * PX_TO_MM
    assert bottom.style["tickFont"].pointSizeF() == pytest.approx(expected_pt)


def test_scale_styles_off_keeps_96dpi_physical_size(demo_snapshot) -> None:
    source_mm = 800.0 * PX_TO_MM
    scene = SnapshotScene(
        demo_snapshot, _canvas(source_mm * 1.5, scale_styles=False)
    )
    assert scene._style_scale == pytest.approx(1.0)
    curve = demo_snapshot.plots[0].curves[0]
    pen = scene.curve_items[curve.curve_id].opts["pen"]
    assert pen.widthF() == pytest.approx(curve.line_width * PX_TO_MM)


def test_stretch_mode_keeps_axis_strip_physical_size(demo_snapshot) -> None:
    source_mm = 800.0 * PX_TO_MM
    scene = SnapshotScene(
        demo_snapshot,
        _canvas(source_mm * 2.0, mode=CanvasLayoutMode.STRETCH),
    )
    assert scene._style_scale == pytest.approx(1.0)


def test_scale_is_clamped_for_tiny_and_huge_frames(demo_snapshot) -> None:
    tiny = SnapshotScene(demo_snapshot, _canvas(1.0))
    huge = SnapshotScene(
        demo_snapshot,
        _canvas(800.0 * PX_TO_MM * 100.0),
    )
    assert tiny._style_scale == pytest.approx(0.05)
    assert huge._style_scale == pytest.approx(4.0)


def test_scale_falls_back_without_source_size(demo_snapshot) -> None:
    snapshot = replace(
        demo_snapshot,
        layout=replace(demo_snapshot.layout, source_width_px=0.0),
    )
    scene = SnapshotScene(snapshot, _canvas(100.0))
    assert scene._style_scale == pytest.approx(1.0)


def test_annotation_device_scale_is_not_multiplied_by_k(demo_snapshot) -> None:
    """标注是页面绝对 pt，不随版框缩放：拖大版框不应改变便签字号。"""

    from PySide6.QtGui import QTransform

    source_mm = 800.0 * PX_TO_MM
    scene = SnapshotScene(demo_snapshot, _canvas(source_mm * 1.5))
    captured: list[float] = []
    original = scene._prepare_annotation_devices

    def spy(px_per_mm, device_transform, pixel_dpr=1.0):
        captured.append(float(px_per_mm))
        return original(px_per_mm, device_transform, pixel_dpr)

    scene._prepare_annotation_devices = spy
    scene.prepare_preview_device(QTransform().scale(2.0, 2.0), 2.0)
    assert captured == [pytest.approx(2.0)]
