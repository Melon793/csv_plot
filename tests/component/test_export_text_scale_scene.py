"""文字倍率：100% 保持旧公式、随画布缩放、版框/轴带/图例几何。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QPainter, QPicture

from src.core.export_math import MM_PER_INCH, plot_frames_for_layout
from src.core.export_models import (
    DEFAULT_EXPORT_ELEMENTS,
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    ExportAction,
    LegendEntrySnapshot,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene
from tests.fixtures.data_factory import make_export_snapshot

PX_TO_MM = MM_PER_INCH / 96.0

pytestmark = pytest.mark.usefixtures("qapp")


def _canvas(
    width_mm: float,
    *,
    height_mm: float | None = None,
    scale_styles: bool = True,
    text_scale: float = 1.0,
    mode=CanvasLayoutMode.CONTAIN,
) -> CanvasSpec:
    height = width_mm * 0.75 if height_mm is None else height_mm
    return CanvasSpec(
        size=Size2D(width_mm, height),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, width_mm, height),
        layout_mode=mode,
        scale_styles=scale_styles,
        text_scale=text_scale,
    )


def _legend_snapshot(demo_snapshot, *, align: bool = True):
    plot = demo_snapshot.plots[0]
    legend = replace(
        plot.legend,
        entries=(
            LegendEntrySnapshot(
                curve_id=plot.curves[0].curve_id,
                label=plot.curves[0].display_name,
                color=plot.curves[0].color,
            ),
        ),
        visible=True,
        html="",
        rect_normalized=(0.0, 0.0, 1.0, 0.15),
        align_to_viewbox=align,
        line_height_px=12.0,
        wrap_width_px=100.0,
    )
    return replace(
        demo_snapshot,
        plots=(
            replace(
                plot,
                legend=legend,
                plot_rect_normalized=(0.0, 0.15, 1.0, 0.85),
            ),
        ),
    )


def _assert_rect(rect: QRectF, x: float, y: float, w: float, h: float) -> None:
    assert rect.x() == pytest.approx(x)
    assert rect.y() == pytest.approx(y)
    assert rect.width() == pytest.approx(w)
    assert rect.height() == pytest.approx(h)


@pytest.fixture()
def demo_snapshot():
    return make_export_snapshot(source_width_px=800.0, source_height_px=600.0)


def test_scene_text_scale_multiplies_style_scale(demo_snapshot) -> None:
    source_mm = 800.0 * PX_TO_MM
    scene = SnapshotScene(
        demo_snapshot, _canvas(source_mm * 1.5, text_scale=1.2)
    )
    assert scene._style_scale == pytest.approx(1.8)
    assert scene._px_to_mm == pytest.approx(PX_TO_MM * 1.8)

def _axis_tick_labels(scene, snapshot, name: str = "left") -> list[str]:
    """读成品轴上实际画出的刻度标签（与绘制同一套判定）。"""

    plot_id = snapshot.plots[0].plot_id
    axis = scene.plot_items[plot_id].getAxis(name)
    picture = QPicture()
    painter = QPainter(picture)
    try:
        _axis_spec, _tick_specs, text_specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    return [spec[2] for spec in text_specs]


def test_text_scale_keeps_tick_density(demo_snapshot) -> None:
    """字号变化不再改刻度间隔与标签数量。

    pyqtgraph 用「标签总高 ÷ 轴长」估算拥挤度，字号一大就整级丢掉更细的
    刻度（实测 130% 时 Y 轴从 1 单位一格退化成 5 单位一格）；导出场景按
    100% 的参考字号判定，密度只由数据范围与轴长决定。
    """

    labels = []
    for scale in (0.8, 1.0, 1.3):
        scene = SnapshotScene(demo_snapshot, _canvas(200.0, text_scale=scale))
        labels.append(sorted(_axis_tick_labels(scene, demo_snapshot)))

    assert labels[0] == labels[1] == labels[2]
    assert len(labels[1]) > 3


def test_scene_text_scale_one_matches_legacy_formulas(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(plot.axis.left, width_ratio=0.05),
    )
    snapshot = replace(snapshot, plots=(replace(plot, axis=axis),))
    canvas = _canvas(200.0, height_mm=150.0)
    scene = SnapshotScene(snapshot, canvas)
    item = scene.plot_items[plot.plot_id]

    _assert_rect(item.geometry(), 0.0, 22.5, 200.0, 127.5)
    assert scene.legend_items[plot.plot_id].geometry().height() == pytest.approx(
        22.5
    )
    assert item.getAxis("left").width() == pytest.approx(10.0)


def test_text_scale_one_raster_is_identical(demo_snapshot) -> None:
    canvas = _canvas(40.0, height_mm=30.0)
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=96.0,
        include_elements=DEFAULT_EXPORT_ELEMENTS,
    )
    baseline = CanvasPainter(
        SnapshotScene(demo_snapshot, canvas), canvas, output
    ).render_png_image()
    explicit = CanvasPainter(
        SnapshotScene(demo_snapshot, replace(canvas, text_scale=1.0)),
        canvas,
        output,
    ).render_png_image()
    assert baseline is not None and explicit is not None
    assert baseline == explicit


def test_near_one_text_scale_uses_legacy_path(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot,
        _canvas(200.0, height_mm=150.0, text_scale=1.0000000001),
    )
    item = scene.plot_items[plot.plot_id]

    _assert_rect(item.geometry(), 0.0, 22.5, 200.0, 127.5)
    assert scene.legend_items[plot.plot_id].geometry().height() == pytest.approx(
        22.5
    )


def test_scene_text_scale_ignored_when_scale_styles_off(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot,
        _canvas(200.0, height_mm=150.0, scale_styles=False, text_scale=1.2),
    )
    assert scene._style_scale == pytest.approx(1.0)
    _assert_rect(
        scene.plot_items[plot.plot_id].geometry(), 0.0, 22.5, 200.0, 127.5
    )
    assert scene.legend_items[plot.plot_id].geometry().height() == pytest.approx(
        22.5
    )


def test_text_scale_shrinks_plot_frame_top_inset(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.2)
    )
    item = scene.plot_items[plot.plot_id]

    assert item.geometry().top() == pytest.approx(27.0)
    assert item.geometry().bottom() == pytest.approx(150.0)
    assert item.geometry().height() == pytest.approx(123.0)


def test_text_scale_ratio_axis_band_uses_base_frame(demo_snapshot) -> None:
    plot = demo_snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(
            plot.axis.left,
            width_ratio=0.1,
            source_width_px=None,
            fixed_width_px=None,
        ),
        top=replace(
            plot.axis.top,
            height_ratio=0.1,
            source_height_px=None,
            fixed_height_px=None,
        ),
    )
    snapshot = replace(
        demo_snapshot,
        plots=(
            replace(
                plot,
                axis=axis,
                plot_rect_normalized=(0.0, 0.15, 1.0, 0.85),
            ),
        ),
    )
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.2)
    )
    item = scene.plot_items[plot.plot_id]

    assert item.getAxis("left").width() == pytest.approx(24.0)
    # base_frame 高 127.5；0.1 × 127.5 × 1.2 = 15.3（不是已缩 frame 的 14.76）。
    assert item.getAxis("top").height() == pytest.approx(15.3)


def test_text_scale_scales_fallback_axis_band(demo_snapshot) -> None:
    plot = demo_snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(
            plot.axis.left,
            width_ratio=None,
            source_width_px=None,
            fixed_width_px=None,
            show_values=True,
        ),
    )
    snapshot = replace(demo_snapshot, plots=(replace(plot, axis=axis),))
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.2)
    )
    assert scene.plot_items[plot.plot_id].getAxis("left").width() == pytest.approx(
        200.0 * 0.08 * 1.2
    )


def test_text_scale_scales_aligned_header_legend_height(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.2)
    )
    clip = scene.legend_items[plot.plot_id]
    item = scene.plot_items[plot.plot_id]

    assert clip.geometry().height() == pytest.approx(27.0)
    assert clip.geometry().bottom() <= item.geometry().top() + 1e-6


def test_text_scale_at_80_legend_band_clamp_keeps_floor(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    snapshot = replace(
        snapshot,
        plots=(replace(plot, plot_rect_normalized=(0.0, 0.0005, 1.0, 0.9995)),),
    )
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=0.8)
    )
    clip = scene.legend_items[plot.plot_id]

    assert clip.geometry().height() == pytest.approx(0.1)


def test_text_scale_keeps_offset_or_inline_legend_unchanged(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot, align=False)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.2)
    )
    assert scene.legend_items[plot.plot_id].geometry().height() == pytest.approx(
        22.5
    )


def test_text_scale_at_130_keeps_positive_viewbox_and_title(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )
    item = scene.plot_items[plot.plot_id]
    view = item.getViewBox()

    assert view.width() > 0.0 and view.height() > 0.0
    assert scene.legend_items[plot.plot_id].geometry().bottom() <= (
        item.geometry().top() + 1e-6
    )
    assert item.titleLabel.item.boundingRect().height() <= item.geometry().height()


def test_text_scale_in_stretch_and_multi_plot(demo_snapshot) -> None:
    first = demo_snapshot.plots[0]
    second = replace(first, plot_id="plot-demo-2")
    layout = replace(
        demo_snapshot.layout,
        rows=2,
        cols=1,
        row_weights=(1.0, 1.0),
        plot_ids=(first.plot_id, second.plot_id),
    )
    snapshot = replace(demo_snapshot, plots=(first, second), layout=layout)
    canvas = _canvas(
        200.0,
        height_mm=150.0,
        text_scale=1.2,
        mode=CanvasLayoutMode.STRETCH,
    )
    frames = plot_frames_for_layout(layout, canvas.plot_frame)
    scene = SnapshotScene(snapshot, canvas, plot_frames=frames)

    fonts = {
        plot_id: item.getAxis("bottom").style["tickFont"].pointSizeF()
        for plot_id, item in scene.plot_items.items()
    }
    assert len(set(fonts.values())) == 1


def test_text_scale_manual_inline_frame_remains_valid(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    snapshot = replace(
        snapshot,
        plots=(
            replace(
                plot,
                legend=replace(plot.legend, align_to_viewbox=False),
                plot_rect_normalized=(0.0, 0.0, 1.0, 1.0),
            ),
        ),
    )
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )
    assert scene.legend_items[plot.plot_id].geometry().height() == pytest.approx(
        22.5
    )


def test_text_scale_preserves_style_parity(demo_snapshot) -> None:
    baseline = SnapshotScene(demo_snapshot, _canvas(120.0, text_scale=1.0))
    scaled = SnapshotScene(demo_snapshot, _canvas(120.0, text_scale=1.2))
    scaled.verify_style_parity()

    baseline_font = baseline.plot_items[
        demo_snapshot.plots[0].plot_id
    ].getAxis("bottom").style["tickFont"].pointSizeF()
    scaled_font = scaled.plot_items[
        demo_snapshot.plots[0].plot_id
    ].getAxis("bottom").style["tickFont"].pointSizeF()
    assert scaled_font / baseline_font == pytest.approx(1.2)


def test_text_scale_no_source_size_falls_back_to_factor(demo_snapshot) -> None:
    snapshot = replace(
        demo_snapshot,
        layout=replace(
            demo_snapshot.layout,
            source_width_px=0.0,
            source_height_px=0.0,
        ),
    )
    scene = SnapshotScene(snapshot, _canvas(100.0, text_scale=1.2))
    assert scene._style_scale == pytest.approx(1.2)


def test_canvas_panel_text_scale_quantizes_and_preserves_on_refresh(
    demo_snapshot,
) -> None:
    panel = CanvasPanel()
    try:
        panel.sync_snapshot(demo_snapshot)
        seen = []
        panel.spec_changed.connect(seen.append)
        panel.set_text_scale(1.1)
        assert panel.canvas_spec.text_scale == pytest.approx(1.1)
        assert len(seen) == 1
        panel.set_text_scale(1.1)
        assert len(seen) == 1
        panel.set_text_scale(9.0)
        assert panel.canvas_spec.text_scale == pytest.approx(1.3)
        panel.set_text_scale(0.0)
        assert panel.canvas_spec.text_scale == pytest.approx(0.8)
        panel.set_text_scale(1.1)
        panel.sync_snapshot(
            make_export_snapshot(
                revision=2,
                snapshot_id="snapshot-refreshed",
                source_width_px=1200.0,
                source_height_px=600.0,
            )
        )
        assert panel.canvas_spec.text_scale == pytest.approx(1.1)
    finally:
        panel.deleteLater()


def _html_legend_snapshot(
    demo_snapshot,
    *,
    rect=(0.0, 0.0129, 1.0, 0.0302),
    plot_rect=(0.0, 0.0432, 1.0, 0.9568),
    align: bool = True,
    padding: float = 4.0,
):
    plot = demo_snapshot.plots[0]
    legend = replace(
        plot.legend,
        entries=(
            LegendEntrySnapshot(
                curve_id=plot.curves[0].curve_id,
                label=plot.curves[0].display_name,
                color=plot.curves[0].color,
            ),
        ),
        visible=True,
        html=(
            "<p style='margin:0;'>"
            "<span style='color:#1658db;'>■</span> Demo</p>"
        ),
        rect_normalized=rect,
        align_to_viewbox=align,
        line_height_px=15.0,
        wrap_width_px=100.0,
        bottom_padding_px=padding,
    )
    return replace(
        demo_snapshot,
        plots=(replace(plot, legend=legend, plot_rect_normalized=plot_rect),),
    )


def test_aligned_legend_bottom_hugs_plot_when_text_scaled(demo_snapshot) -> None:
    snapshot = _html_legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]
    text = clip.childItems()[0]
    pad = plot.legend.bottom_padding_px * scene._px_to_mm

    assert clip.geometry().bottom() == pytest.approx(item.geometry().top())
    assert clip.geometry().bottom() - text.sceneBoundingRect().bottom() == (
        pytest.approx(pad, abs=0.02)
    )
    assert text.boundingRect().height() <= clip.geometry().height() + 1e-6


def test_legend_anchor_works_without_align_flag(demo_snapshot) -> None:
    snapshot = _html_legend_snapshot(demo_snapshot, align=False)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]
    text = clip.childItems()[0]
    pad = plot.legend.bottom_padding_px * scene._px_to_mm

    assert clip.geometry().bottom() == pytest.approx(item.geometry().top())
    assert clip.geometry().bottom() - text.sceneBoundingRect().bottom() == (
        pytest.approx(pad, abs=0.02)
    )


def test_legend_anchor_skips_non_hugging_legend(demo_snapshot) -> None:
    snapshot = _html_legend_snapshot(
        demo_snapshot,
        rect=(0.0, 0.06, 1.0, 0.06),
        plot_rect=(0.0, 0.15, 1.0, 0.85),
        align=False,
    )
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.2)
    )

    assert scene.legend_items[plot.plot_id].geometry().height() == (
        pytest.approx(9.0)
    )


def test_legend_anchor_skips_manual_branch(demo_snapshot) -> None:
    snapshot = _legend_snapshot(demo_snapshot)
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )

    assert scene.legend_items[plot.plot_id].geometry().height() == (
        pytest.approx(29.25)
    )


def test_legend_fit_falls_back_when_band_too_short(demo_snapshot) -> None:
    snapshot = _html_legend_snapshot(
        demo_snapshot,
        rect=(0.0, 0.0, 1.0, 0.00077),
        plot_rect=(0.0, 0.00077, 1.0, 0.99923),
    )
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]

    assert clip.geometry().height() == pytest.approx(0.15015, abs=0.01)
    assert clip.geometry().bottom() == pytest.approx(item.geometry().top())


def test_legend_fit_clamps_padding_only(demo_snapshot) -> None:
    snapshot = _html_legend_snapshot(
        demo_snapshot,
        rect=(0.0, 0.0129, 1.0, 0.0148),
        plot_rect=(0.0, 0.0277, 1.0, 0.9723),
    )
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, _canvas(200.0, height_mm=150.0, text_scale=1.3)
    )
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]
    text = clip.childItems()[0]
    pad = plot.legend.bottom_padding_px * scene._px_to_mm
    avail = item.geometry().top()

    assert clip.geometry().height() == pytest.approx(
        min(text.boundingRect().height() + pad, avail), abs=0.02
    )
    assert clip.geometry().bottom() == pytest.approx(item.geometry().top())
    assert text.boundingRect().height() <= clip.geometry().height() + 1e-6
    assert clip.geometry().height() > 2.886 + 0.3


def test_legend_anchor_with_title_and_multi_plot(demo_snapshot) -> None:
    first = _html_legend_snapshot(demo_snapshot).plots[0]
    second = replace(first, plot_id="plot-demo-2")
    layout = replace(
        demo_snapshot.layout,
        rows=2,
        cols=1,
        row_weights=(1.0, 1.0),
        plot_ids=(first.plot_id, second.plot_id),
    )
    snapshot = replace(demo_snapshot, plots=(first, second), layout=layout)
    canvas = _canvas(
        220.0,
        height_mm=300.0,
        text_scale=1.3,
        mode=CanvasLayoutMode.STRETCH,
    )
    frames = plot_frames_for_layout(layout, canvas.plot_frame)
    scene = SnapshotScene(snapshot, canvas, plot_frames=frames)

    for plot_id in frames:
        item = scene.plot_items[plot_id]
        clip = scene.legend_items[plot_id]
        text = clip.childItems()[0]
        assert clip.geometry().bottom() == pytest.approx(item.geometry().top())
        assert text.boundingRect().height() <= clip.geometry().height() + 1e-6
        assert (
            item.titleLabel.item.boundingRect().height()
            <= item.geometry().height()
        )
