"""版框样式缩放 k：字号/线宽随内容框放大；关闭开关回到 96DPI 物理尺寸。"""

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


def _canvas(
    width_mm: float,
    *,
    height_mm: float | None = None,
    scale_styles: bool = True,
    mode=None,
) -> CanvasSpec:
    height = width_mm * 0.75 if height_mm is None else height_mm
    return CanvasSpec(
        size=Size2D(width_mm, height),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, width_mm, height),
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
    # 实际绘制的是 PlotDataItem 的曲线子项，opts 里的副本不参与绘制。
    curve_item = scene.curve_items[curve.curve_id]
    pen = curve_item.curve.opts["pen"]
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
    pen = scene.curve_items[curve.curve_id].curve.opts["pen"]
    assert pen.widthF() == pytest.approx(curve.line_width * PX_TO_MM)


def test_stretch_mode_uses_geometric_mean_scale(demo_snapshot) -> None:
    """拉伸填满会改变纵横比，字号/线宽取两轴倍率的几何均值做折中。"""

    width = 800.0 * PX_TO_MM * 2.0
    height = 600.0 * PX_TO_MM * 1.0
    scene = SnapshotScene(
        demo_snapshot,
        _canvas(width, height_mm=height, mode=CanvasLayoutMode.STRETCH),
    )
    assert scene._style_scale == pytest.approx(2.0 ** 0.5)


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
        layout=replace(
            demo_snapshot.layout, source_width_px=0.0, source_height_px=0.0
        ),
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


def _horizontal_curve_snapshot(demo_snapshot):
    import numpy as np

    plot = demo_snapshot.plots[0]
    curve = replace(
        plot.curves[0],
        x_data=np.array([0.0, 100.0]),
        y_data=np.array([50.0, 50.0]),
        line_width=4.0,
    )
    return replace(
        demo_snapshot,
        plots=(replace(plot, curves=(curve,), x_range=(0.0, 100.0), y_range=(0.0, 100.0)),),
    )


def _curve_ink_rows(snapshot, canvas) -> int:
    """96DPI 光栅里水平曲线的实心行数（真实渲染路径，不是属性断言）。"""

    from src.core.export_models import ExportAction, OutputFormat, OutputSpec
    from src.ui.export.renderer import CanvasPainter

    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=96.0,
        include_elements=frozenset({"curves"}),
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=frozenset({"curves"}))
    painter = CanvasPainter(scene, canvas, output)
    image = painter.render_png_image()
    assert image is not None
    x = image.width() // 2
    return sum(
        1
        for y in range(image.height())
        if (color := image.pixelColor(x, y)).blue() > 150
        and color.red() < 100
        and color.alpha() > 200
    )


def test_raster_stroke_width_follows_style_scale(demo_snapshot) -> None:
    snapshot = _horizontal_curve_snapshot(demo_snapshot)
    source_mm = 800.0 * PX_TO_MM
    base = _curve_ink_rows(snapshot, _canvas(source_mm))
    scaled = _curve_ink_rows(snapshot, _canvas(source_mm * 1.5))
    assert base == pytest.approx(4.0, abs=1.0)
    assert scaled == pytest.approx(6.0, abs=1.5)


def test_multi_plot_shares_one_style_scale(demo_snapshot) -> None:
    """多子图用整页内容框推导 k，两张子图字号一致（不是按单格再推一次）。"""

    from src.core.export_math import plot_frames_for_layout
    from src.core.export_models import LayoutSnapshot

    first = demo_snapshot.plots[0]
    second = replace(first, plot_id="plot-demo-2")
    layout = LayoutSnapshot(
        rows=2,
        cols=1,
        row_weights=(1.0, 1.0),
        plot_ids=(first.plot_id, second.plot_id),
        source_width_px=800.0,
        source_height_px=600.0,
    )
    snapshot = replace(
        demo_snapshot, plots=(first, second), layout=layout
    )
    source_mm = 800.0 * PX_TO_MM
    canvas = _canvas(source_mm * 1.5)
    frames = plot_frames_for_layout(layout, canvas.plot_frame)
    scene = SnapshotScene(snapshot, canvas, plot_frames=frames)
    assert scene._style_scale == pytest.approx(1.5)
    fonts = {
        plot_id: item.getAxis("bottom").style["tickFont"].pointSizeF()
        for plot_id, item in scene.plot_items.items()
    }
    assert len(fonts) == 2
    assert len(set(fonts.values())) == 1


def test_raster_stroke_width_follows_style_scale_in_stretch(demo_snapshot) -> None:
    """拉伸填满是面板默认档位，光栅笔画同样要吃 k（几何均值）。"""

    snapshot = _horizontal_curve_snapshot(demo_snapshot)
    source_mm = 800.0 * PX_TO_MM
    width = source_mm * 2.0
    height = 600.0 * PX_TO_MM
    canvas = _canvas(width, height_mm=height, mode=CanvasLayoutMode.STRETCH)
    assert SnapshotScene(snapshot, canvas)._style_scale == pytest.approx(2.0 ** 0.5)
    assert _curve_ink_rows(snapshot, canvas) == pytest.approx(6.0, abs=1.5)


def test_stretch_axis_strip_scales_with_style_scale(demo_snapshot) -> None:
    plot = demo_snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(plot.axis.left, width_ratio=0.045, source_width_px=59.0),
    )
    snapshot = replace(demo_snapshot, plots=(replace(plot, axis=axis),))
    width = 800.0 * PX_TO_MM * 2.0
    height = 600.0 * PX_TO_MM
    canvas = _canvas(width, height_mm=height, mode=CanvasLayoutMode.STRETCH)
    scene = SnapshotScene(snapshot, canvas)
    expected_mm = 59.0 * PX_TO_MM * (2.0 ** 0.5)
    assert scene.plot_items[plot.plot_id].getAxis("left").width() == pytest.approx(
        expected_mm
    )
