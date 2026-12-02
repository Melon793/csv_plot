"""独立快照场景与统一 PNG 绘制闭环。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import struct
import weakref
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QTransform
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsTextItem

from src.core.export_math import (
    MM_PER_INCH,
    PPT_16_9_SIZE_MM,
    contain_frame,
    pixels_per_meter_to_dpi,
)
from src.core.export_models import (
    AxisSnapshot,
    BackgroundMode,
    BrushSnapshot,
    CanvasPreset,
    CanvasSpec,
    CaptureReason,
    CurveSnapshot,
    CursorLabelSnapshot,
    CursorPointSnapshot,
    CursorSnapshot,
    CursorTextSnapshot,
    ExportAction,
    ExportScope,
    ExportSnapshot,
    LayoutSnapshot,
    LegendEntrySnapshot,
    LegendSnapshot,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PenSnapshot,
    PlotFrame,
    PlotSnapshot,
    RegionSnapshot,
    Size2D,
    SourceSignature,
    TextStyleSnapshot,
)
from src.core.export_png import canonicalize_png, parse_png
from src.ui.export import renderer as renderer_module
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene
from src.ui.export.style_parity import StyleParityError
from tests.fixtures.data_factory import make_timeseries

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def snapshot() -> ExportSnapshot:
    x, y = make_timeseries(n=60)
    curves = (
        CurveSnapshot(
            "curve-a",
            "speed",
            x,
            y,
            color="#1658DB",
            line_width=2.0,
            display_name="车速",
            unit="km/h",
        ),
        CurveSnapshot(
            "curve-b",
            "rpm",
            x,
            y * 2.0,
            color="#C62828",
            line_style="dash",
            display_name="转速",
            unit="rpm",
        ),
    )
    plot = PlotSnapshot(
        plot_id="speed",
        curves=curves,
        x_range=(0.0, 100.0),
        y_range=(20.0, 130.0),
        axis=AxisSnapshot(x_label="时间", y_label="数值", x_unit="s"),
        legend=LegendSnapshot(
            entries=(
                LegendEntrySnapshot("curve-a", "车速", "#1658DB"),
                LegendEntrySnapshot("curve-b", "转速", "#C62828", "dash"),
            )
        ),
        title="合成曲线",
    )
    return ExportSnapshot(
        snapshot_id="snapshot-test",
        revision=1,
        data_version=0,
        scope=ExportScope.CURRENT_PLOT,
        plots=(plot,),
        layout=LayoutSnapshot(1, 1, (1.0,), ("speed",), 800.0, 600.0),
        source_signature=SourceSignature(
            0,
            ("curve-a", "curve-b"),
            (("speed", 0.0, 100.0, 20.0, 130.0),),
            (1, 1, (1.0,)),
            (800, 600),
        ),
        capture_reason=CaptureReason.OPENED,
    )


@pytest.fixture()
def canvas() -> CanvasSpec:
    # 本文件断言 96DPI 物理尺寸；样式缩放另有 test_export_style_scale.py。
    return CanvasSpec(
        size=PPT_16_9_SIZE_MM,
        preset=CanvasPreset.PPT_16_9,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=contain_frame(PPT_16_9_SIZE_MM, 4.0 / 3.0, margin_mm=5.0),
        scale_styles=False,
        margin_mm=5.0,
        background=BackgroundMode.TRANSPARENT,
    )


@pytest.mark.parametrize("use_cache", [False, True])
def test_svg_uses_shared_painter_and_keeps_vector_symbols(
    snapshot, canvas, monkeypatch, use_cache
):
    plot = snapshot.plots[0]
    curve = replace(plot.curves[0], symbol="o", scatter_use_cache=use_cache)
    snapshot = replace(snapshot, plots=(replace(plot, curves=(curve,)),))
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        background=BackgroundMode.TRANSPARENT,
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    verifications = []
    rendered = []
    verify = scene.verify_style_parity
    render = scene.scene.render

    def record_render(*args, **kwargs):
        render(*args, **kwargs)
        rendered.append(True)

    def verified():
        if rendered:
            verifications.append(
                scene.curve_items[curve.curve_id].scatter.opts["useCache"]
            )
        verify()

    monkeypatch.setattr(scene.scene, "render", record_render)
    monkeypatch.setattr(scene, "verify_style_parity", verified)
    data = CanvasPainter(scene, canvas, output).render_svg_bytes()
    root = ET.fromstring(data)
    names = {element.tag.rsplit("}", 1)[-1] for element in root.iter()}
    assert {"path", "text"} <= names
    assert "image" not in names
    assert root.get("width") == "338.666667mm"
    assert root.get("height") == "190.5mm"
    assert scene.curve_items[curve.curve_id].scatter.opts["useCache"] is use_cache
    assert verifications == [use_cache]


@pytest.mark.parametrize(
    ("css_size", "expected_mm"),
    [("9.75pt", 9.75 * MM_PER_INCH / 72.0), ("13px", 13.0 * MM_PER_INCH / 96.0)],
)
def test_svg_preserves_physical_font_sizes(snapshot, canvas, css_size, expected_mm):
    plot = snapshot.plots[0]
    label = "物理字号图例"
    legend = replace(
        plot.legend,
        entries=(LegendEntrySnapshot("curve-a", label, "#1658DB"),),
        html=(
            '<html><body style="font-weight: 700; '
            f'font-size: {css_size};">{label}</body></html>'
        ),
    )
    snapshot = replace(snapshot, plots=(replace(plot, legend=legend),))
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        background=canvas.background,
        include_elements=frozenset({"legend", "title"}),
    )

    data = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    ).render_svg_bytes()
    texts = {
        element.text: element
        for element in ET.fromstring(data).iter()
        if element.tag.rsplit("}", 1)[-1] == "text"
    }

    assert float(texts[label].get("font-size")) == pytest.approx(expected_mm, abs=1e-4)
    title_size = float(texts[plot.title].get("font-size"))
    assert title_size == pytest.approx(
        plot.title_font_size_pt * MM_PER_INCH / 72.0, abs=1e-4
    )


def test_svg_bytes_do_not_depend_on_raster_dpi(snapshot, canvas):
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=72.0,
        background=canvas.background,
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)

    def render(dpi):
        return CanvasPainter(scene, canvas, replace(output, dpi=dpi)).render_svg_bytes()

    assert render(72.0) == render(300.0)


def test_svg_processes_queued_cancellation_after_drawing(snapshot, canvas):
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        background=canvas.background,
    )
    current = True

    def cancel():
        nonlocal current
        current = False

    painter = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )
    QTimer.singleShot(0, cancel)

    assert painter.render_svg_bytes(is_current=lambda: current) is None
    assert not current


def test_svg_preserves_chinese_title_and_long_legend_text(snapshot, canvas):
    plot = snapshot.plots[0]
    long_name = "车速传感器长图例名称，用于验证矢量文本完整保留"
    legend = replace(
        plot.legend,
        entries=(LegendEntrySnapshot("curve-a", long_name, "#1658DB"),),
    )
    snapshot = replace(
        snapshot,
        plots=(replace(plot, legend=legend, title="合成曲线"),),
    )
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        background=canvas.background,
    )

    data = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    ).render_svg_bytes()
    text = "".join(ET.fromstring(data).itertext())

    assert "合成曲线" in text
    assert long_name in text


def test_svg_symbol_without_curve_still_produces_vector_geometry(snapshot, canvas):
    plot = snapshot.plots[0]
    symbol_curve = replace(
        plot.curves[0], symbol="o", has_pen=False, scatter_use_cache=True
    )
    empty_curve = replace(symbol_curve, symbol=None)
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        background=canvas.background,
    )

    def render(curve):
        changed = replace(snapshot, plots=(replace(plot, curves=(curve,)),))
        scene = SnapshotScene(changed, canvas, include_elements=output.include_elements)
        return CanvasPainter(scene, canvas, output).render_svg_bytes()

    with_symbol = render(symbol_curve)
    without_symbol = render(empty_curve)
    symbol_paths = sum(
        element.tag.endswith("path") for element in ET.fromstring(with_symbol).iter()
    )
    empty_paths = sum(
        element.tag.endswith("path") for element in ET.fromstring(without_symbol).iter()
    )
    assert symbol_paths > empty_paths > 0


def test_svg_render_restores_cache_when_scene_drawing_fails(
    snapshot, canvas, monkeypatch
):
    plot = snapshot.plots[0]
    curve = replace(plot.curves[0], symbol="o", scatter_use_cache=True)
    snapshot = replace(snapshot, plots=(replace(plot, curves=(curve,)),))
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        background=canvas.background,
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    scatter = scene.curve_items[curve.curve_id].scatter
    drawing_failed = []

    def fail_render(*_args, **_kwargs):
        assert scatter.opts["useCache"] is False
        drawing_failed.append(True)
        raise RuntimeError("绘制失败")

    monkeypatch.setattr(scene.scene, "render", fail_render)

    def fail_verify():
        assert not drawing_failed, "绘制失败后不应执行样式复核"

    monkeypatch.setattr(scene, "verify_style_parity", fail_verify)
    with pytest.raises(RuntimeError, match="绘制失败"):
        CanvasPainter(scene, canvas, output).render_svg_bytes()
    assert scatter.opts["useCache"] is True


def test_svg_render_honors_cancellation(snapshot, canvas, monkeypatch):
    plot = snapshot.plots[0]
    curve = replace(plot.curves[0], symbol="o", scatter_use_cache=True)
    snapshot = replace(snapshot, plots=(replace(plot, curves=(curve,)),))
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=96.0,
        background=canvas.background,
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    painter = CanvasPainter(scene, canvas, output)
    scatter = scene.curve_items[curve.curve_id].scatter

    verifications = []
    verify = scene.verify_style_parity

    def verified():
        verifications.append(scatter.opts["useCache"])
        verify()

    monkeypatch.setattr(scene, "verify_style_parity", verified)
    assert painter.render_svg_bytes(is_current=lambda: False) is None
    assert scatter.opts["useCache"] is True
    assert verifications == []
    checks = iter((True, False))
    assert painter.render_svg_bytes(is_current=lambda: next(checks)) is None
    assert scatter.opts["useCache"] is True
    assert verifications and all(verifications)


@pytest.mark.parametrize("legend_overlaps_axis", [False, True])
def test_cooperative_tiles_match_full_render_without_seams(
    snapshot, canvas, monkeypatch, legend_overlaps_axis
) -> None:
    if legend_overlaps_axis:
        plot = snapshot.plots[0]
        legend = replace(plot.legend, rect_normalized=(0.08, 0.86, 0.45, 0.14))
        snapshot = replace(snapshot, plots=(replace(plot, legend=legend),))
        canvas = replace(canvas, background=BackgroundMode.WHITE)
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=96.0,
        background=canvas.background,
    )
    painter = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )
    full = painter.render_png_image()
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 128)
    tiled = painter.render_png_image(is_current=lambda: True)
    restored = painter.render_png_image()

    assert tiled is not None
    assert restored is not None
    full_rgba = full.convertToFormat(QImage.Format.Format_RGBA8888)
    tiled_rgba = tiled.convertToFormat(QImage.Format.Format_RGBA8888)
    restored_rgba = restored.convertToFormat(QImage.Format.Format_RGBA8888)
    assert full_rgba.size() == tiled_rgba.size() == restored_rgba.size()
    full_bytes = bytes(full_rgba.bits())
    assert bytes(tiled_rgba.bits()) == full_bytes
    assert bytes(restored_rgba.bits()) == full_bytes


@pytest.mark.parametrize("overlay_first", [False, True])
def test_cooperative_tiles_preserve_overlapping_plot_stacking(
    snapshot, canvas, monkeypatch, overlay_first
) -> None:
    plot = snapshot.plots[0]
    hidden_curve = replace(plot.curves[0], curve_id="curve-hidden", visible=False)
    overlay = replace(
        plot,
        plot_id="rpm",
        curves=(hidden_curve,),
        legend=replace(plot.legend, entries=()),
        title="",
        show_legend=False,
        show_grid=False,
        regions=(RegionSnapshot(10.0, 90.0, color="#00AA00", alpha=0.65),),
    )
    plots = (overlay, plot) if overlay_first else (plot, overlay)
    snapshot = replace(
        snapshot,
        plots=plots,
        layout=replace(
            snapshot.layout,
            cols=2,
            plot_ids=tuple(item.plot_id for item in plots),
        ),
    )
    include_elements = frozenset({"curves", "title", "regions"})
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=96.0,
        include_elements=include_elements,
    )
    scene = SnapshotScene(
        snapshot,
        canvas,
        plot_frames={item.plot_id: canvas.plot_frame for item in plots},
        include_elements=include_elements,
    )
    plot_units = tuple(
        unit for unit in scene.cooperative_units() if isinstance(unit, pg.PlotItem)
    )
    assert plot_units == tuple(scene.plot_items[item.plot_id] for item in plots)
    painter = CanvasPainter(scene, canvas, output)
    full = painter.render_png_image()
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 128)
    tiled = painter.render_png_image(is_current=lambda: True)
    restored = painter.render_png_image()

    assert tiled is not None
    assert restored is not None
    full_rgba = full.convertToFormat(QImage.Format.Format_RGBA8888)
    tiled_rgba = tiled.convertToFormat(QImage.Format.Format_RGBA8888)
    restored_rgba = restored.convertToFormat(QImage.Format.Format_RGBA8888)
    full_bytes = bytes(full_rgba.bits())
    assert bytes(tiled_rgba.bits()) == full_bytes
    assert bytes(restored_rgba.bits()) == full_bytes


def test_cooperative_render_reuses_one_band_image(
    snapshot, canvas, monkeypatch
) -> None:
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=96.0)
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    painter = CanvasPainter(scene, canvas, output)
    image = QImage(640, 480, QImage.Format.Format_ARGB32_Premultiplied)
    scale_x = image.width() / canvas.size.width_mm
    scale_y = image.height() / canvas.size.height_mm
    scene.prepare_device(scale_x, scale_y)
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 64)
    real_qimage = renderer_module.QImage
    allocated: list[weakref.ReferenceType[QImage]] = []
    peak_live = 0

    def tracked_qimage(*args, **kwargs):
        nonlocal peak_live
        created = real_qimage(*args, **kwargs)
        allocated.append(weakref.ref(created))
        peak_live = max(
            peak_live, sum(reference() is not None for reference in allocated)
        )
        return created

    tracked_qimage.Format = real_qimage.Format
    monkeypatch.setattr(renderer_module, "QImage", tracked_qimage)
    painter._paint_cooperative(image, scale_x, scale_y, lambda: True)

    assert len(allocated) == 1
    assert peak_live == 1


def test_cooperative_render_stops_between_bands(snapshot, canvas, monkeypatch) -> None:
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=96.0)
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    painter = CanvasPainter(scene, canvas, output)
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 128)
    checks = 0

    def is_current() -> bool:
        nonlocal checks
        checks += 1
        return checks == 1

    assert painter.render_png_image(is_current=is_current) is None
    assert checks == 3


def test_cooperative_render_restores_item_flags_after_exception(
    snapshot, canvas, monkeypatch
) -> None:
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=96.0)
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    painter = CanvasPainter(scene, canvas, output)
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 128)
    no_contents = QGraphicsItem.GraphicsItemFlag.ItemHasNoContents
    before = tuple(bool(item.flags() & no_contents) for item in scene.scene.items())
    original_render = scene.scene.render
    calls = 0

    def fail_lower_layer(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("draw failed")
        return original_render(*args, **kwargs)

    monkeypatch.setattr(scene.scene, "render", fail_lower_layer)
    with pytest.raises(RuntimeError, match="draw failed"):
        painter.render_png_image(is_current=lambda: True)

    after = tuple(bool(item.flags() & no_contents) for item in scene.scene.items())
    assert after == before


@pytest.mark.parametrize("dpi", [150.0, 300.0, 600.0])
def test_cooperative_tiles_match_full_render_at_high_dpi(
    snapshot, monkeypatch, dpi
) -> None:
    high_resolution_canvas = CanvasSpec(
        size=Size2D(96.0, 54.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 96.0, 54.0),
        margin_mm=0.0,
        background=BackgroundMode.TRANSPARENT,
    )
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=dpi,
        background=high_resolution_canvas.background,
    )
    painter = CanvasPainter(
        SnapshotScene(
            snapshot,
            high_resolution_canvas,
            include_elements=output.include_elements,
        ),
        high_resolution_canvas,
        output,
    )
    full = painter.render_png_image()
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 128)
    tiled = painter.render_png_image(is_current=lambda: True)
    restored = painter.render_png_image()

    assert tiled is not None
    assert restored is not None
    full_rgba = full.convertToFormat(QImage.Format.Format_RGBA8888)
    tiled_rgba = tiled.convertToFormat(QImage.Format.Format_RGBA8888)
    restored_rgba = restored.convertToFormat(QImage.Format.Format_RGBA8888)
    assert full_rgba.size() == tiled_rgba.size() == restored_rgba.size()
    full_bytes = bytes(full_rgba.bits())
    assert bytes(tiled_rgba.bits()) == full_bytes
    assert bytes(restored_rgba.bits()) == full_bytes


def test_cooperative_tiles_match_compact_axis_with_complex_glyphs(
    snapshot, monkeypatch
) -> None:
    dpi = 300.0
    canvas_height_mm = 25.4
    bottom_axis_ratio = 20.0 / dpi
    compact_canvas = CanvasSpec(
        size=Size2D(50.8, canvas_height_mm),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 50.8, canvas_height_mm),
        margin_mm=0.0,
        background=BackgroundMode.TRANSPARENT,
    )
    levels = (((0.0, "中文标注"), (50.0, "▔█▁"), (100.0, "中文标注")),)
    plot = replace(
        snapshot.plots[0],
        plot_rect_normalized=(0.08, 0.08, 0.84, 0.92 - bottom_axis_ratio),
        title="",
        show_legend=False,
        axis=replace(snapshot.plots[0].axis, x_tick_levels=levels),
    )
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=dpi)
    scene = SnapshotScene(
        changed, compact_canvas, include_elements=output.include_elements
    )
    painter = CanvasPainter(scene, compact_canvas, output)
    bottom_axis = scene.plot_items["speed"].getAxis("bottom")
    bottom_space_px = (
        (1.0 - plot.plot_rect_normalized[1] - plot.plot_rect_normalized[3])
        * canvas_height_mm
        * dpi
        / MM_PER_INCH
    )
    assert bottom_space_px == pytest.approx(20.0)
    assert bottom_axis.geometry().height() * dpi / MM_PER_INCH > bottom_space_px

    full = painter.render_png_image()
    monkeypatch.setattr("src.ui.export.renderer.PNG_RENDER_TILE_PX", 64)
    tiled = painter.render_png_image(is_current=lambda: True)
    restored = painter.render_png_image()

    assert tiled is not None
    assert restored is not None
    full_rgba = full.convertToFormat(QImage.Format.Format_RGBA8888)
    tiled_rgba = tiled.convertToFormat(QImage.Format.Format_RGBA8888)
    restored_rgba = restored.convertToFormat(QImage.Format.Format_RGBA8888)
    assert full_rgba.size() == tiled_rgba.size() == restored_rgba.size()
    full_bytes = bytes(full_rgba.bits())
    assert bytes(tiled_rgba.bits()) == full_bytes
    assert bytes(restored_rgba.bits()) == full_bytes


def _encoded_png(painter: CanvasPainter) -> bytes:
    image = painter.render_png_image()
    buffer = QBuffer()
    assert buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert image.save(buffer, "PNG")
    return canonicalize_png(
        bytes(buffer.data()),
        expected_width=image.width(),
        expected_height=image.height(),
        dpi=painter.output.dpi,
    )


def _decode_rgba_png(data: bytes) -> tuple[int, int, list[bytearray]]:
    """不依赖 Qt/Pillow 的 8-bit RGBA PNG 解码，用于核验最终文件像素。"""

    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    compressed = bytearray()
    width = height = 0
    while offset < len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        crc = struct.unpack_from(">I", data, offset + 8 + length)[0]
        assert crc == zlib.crc32(kind + payload) & 0xFFFFFFFF
        offset += length + 12
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = (
                struct.unpack(">IIBBBBB", payload)
            )
            assert (depth, color, compression, filtering, interlace) == (8, 6, 0, 0, 0)
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"IEND":
            break
    raw = zlib.decompress(compressed)
    stride = width * 4
    assert len(raw) == height * (stride + 1)
    rows: list[bytearray] = []
    previous = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        filter_type = raw[start]
        row = bytearray(raw[start + 1 : start + 1 + stride])
        for x in range(stride):
            left = row[x - 4] if x >= 4 else 0
            above = previous[x]
            upper_left = previous[x - 4] if x >= 4 else 0
            if filter_type == 1:
                row[x] = (row[x] + left) & 0xFF
            elif filter_type == 2:
                row[x] = (row[x] + above) & 0xFF
            elif filter_type == 3:
                row[x] = (row[x] + ((left + above) // 2)) & 0xFF
            elif filter_type == 4:
                estimate = left + above - upper_left
                distances = (
                    abs(estimate - left),
                    abs(estimate - above),
                    abs(estimate - upper_left),
                )
                predictor = (left, above, upper_left)[distances.index(min(distances))]
                row[x] = (row[x] + predictor) & 0xFF
            else:
                assert filter_type == 0
        rows.append(row)
        previous = row
    return width, height, rows


def _pixel(rows: list[bytearray], x: int, y: int) -> tuple[int, int, int, int]:
    return tuple(rows[y][x * 4 : x * 4 + 4])


def test_scene_rebuilds_independent_plot_and_visible_curves(snapshot, canvas) -> None:
    scene = SnapshotScene(snapshot, canvas)
    item = scene.plot_items["speed"]

    assert item.scene() is scene.scene
    assert item.getViewBox().state["logMode"] == [False, False]
    data_items = [
        child for child in scene.items() if isinstance(child, pg.PlotDataItem)
    ]
    assert len(data_items) == 2
    np.testing.assert_array_equal(
        data_items[0].getData()[0], snapshot.plots[0].curves[0].x_data
    )
    assert item.getViewBox().viewRange()[0] == [0.0, 100.0]


def test_scene_construction_failure_clears_populated_detached_scene(
    snapshot, canvas, monkeypatch
) -> None:
    cleared = []
    real_clear = QGraphicsScene.clear

    def record_clear(scene):
        cleared.append((scene, len(scene.items())))
        real_clear(scene)

    def fail_parity(_self):
        raise StyleParityError("注入的样式不一致")

    monkeypatch.setattr(QGraphicsScene, "clear", record_clear)
    monkeypatch.setattr(SnapshotScene, "verify_style_parity", fail_parity)
    with pytest.raises(StyleParityError, match="注入的样式不一致"):
        SnapshotScene(snapshot, canvas)

    assert len(cleared) == 1
    scene, item_count = cleared[0]
    assert item_count > 0
    assert scene.items() == []


def test_png_golden_has_physical_size_dpi_srgb_and_transparency(
    snapshot, canvas
) -> None:
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=150.0)
    painter = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )

    data = _encoded_png(painter)
    width, height, rows = _decode_rgba_png(data)
    info = parse_png(data)

    assert (info.width, info.height) == (2000, 1125)
    assert info.bit_depth == 8
    assert info.color_type == 6
    assert info.has_srgb is True
    assert info.phys_unit == 1
    assert pixels_per_meter_to_dpi(info.pixels_per_meter_x) == pytest.approx(
        150.0, abs=0.02
    )
    assert [chunk.kind for chunk in info.chunks] == [
        b"IHDR",
        b"sRGB",
        b"pHYs",
        b"IDAT",
        b"IEND",
    ]
    assert (width, height) == (info.width, info.height)
    assert _pixel(rows, 0, 0)[3] == 0
    assert _pixel(rows, width - 1, 0)[3] == 0
    assert _pixel(rows, 0, height - 1)[3] == 0
    assert _pixel(rows, width - 1, height - 1)[3] == 0
    visible = sum(
        _pixel(rows, x, y)[3] > 0
        for y in range(0, height, 4)
        for x in range(0, width, 4)
    )
    assert visible > 500


def test_white_background_and_element_switches_change_the_same_scene(
    snapshot, canvas
) -> None:
    white = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=72.0,
        background=BackgroundMode.WHITE,
        include_elements=frozenset({"curves"}),
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=white.include_elements)
    painter = CanvasPainter(scene, canvas, white)
    data = _encoded_png(painter)
    width, height, rows = _decode_rgba_png(data)

    assert _pixel(rows, 0, 0) == (255, 255, 255, 255)
    assert _pixel(rows, width - 1, 0) == (255, 255, 255, 255)
    assert _pixel(rows, 0, height - 1) == (255, 255, 255, 255)
    assert _pixel(rows, width - 1, height - 1) == (255, 255, 255, 255)
    assert _pixel(rows, width // 2, 0) == (255, 255, 255, 255)
    assert _pixel(rows, 0, height // 2) == (255, 255, 255, 255)
    assert _pixel(rows, width // 2, height - 1) == (255, 255, 255, 255)
    assert _pixel(rows, width - 1, height // 2) == (255, 255, 255, 255)
    data_items = [
        child for child in painter.scene.items() if isinstance(child, pg.PlotDataItem)
    ]
    assert len(data_items) == 2
    plot_item = painter.scene.plot_items["speed"]
    for name in ("bottom", "left"):
        axis = plot_item.getAxis(name)
        assert axis.style["showValues"] is False
        assert axis.label.isVisibleTo(plot_item) is False
        assert axis.pen().style() == Qt.PenStyle.NoPen
    assert plot_item.titleLabel.isVisibleTo(plot_item) is False


def test_hidden_curve_is_not_recreated_as_visible(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    hidden = replace(plot.curves[0], visible=False)
    changed = replace(
        snapshot,
        plots=(replace(plot, curves=(hidden, plot.curves[1])),),
    )
    scene = SnapshotScene(changed, canvas)

    data_items = [
        child for child in scene.items() if isinstance(child, pg.PlotDataItem)
    ]
    assert len(data_items) == 2
    assert sum(item.isVisible() for item in data_items) == 1
    hidden_items = [item for item in data_items if not item.isVisible()]
    np.testing.assert_array_equal(hidden_items[0].getData()[0], hidden.x_data)


def test_preview_fits_without_nonuniform_stretch(snapshot, canvas) -> None:
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    painter = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )
    image = painter.render_preview_image(100, 100)

    alpha_points = [
        (x, y)
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() > 0
    ]
    min_x = min(x for x, _y in alpha_points)
    max_x = max(x for x, _y in alpha_points)
    min_y = min(y for _x, y in alpha_points)
    max_y = max(y for _x, y in alpha_points)
    expected_width = canvas.plot_frame.width_mm / canvas.size.width_mm * 100.0
    assert max_x - min_x + 1 == pytest.approx(expected_width, abs=5.0)
    # 100px 预览下 1px 源轴线不足一个设备像素，允许少量抗锯齿边缘差。
    assert max_y - min_y + 1 == pytest.approx(56, abs=4)
    assert 22 <= min_y <= 25
    assert 73 <= max_y <= 80


def test_cover_frame_can_extend_beyond_canvas_without_model_rejection(
    snapshot, canvas
) -> None:
    frame = PlotFrame(
        -10.0, -10.0, canvas.size.width_mm + 20.0, canvas.size.height_mm + 20.0
    )
    covered = replace(canvas, plot_frame=frame)
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=36.0)
    painter = CanvasPainter(SnapshotScene(snapshot, covered), covered, output)

    data = _encoded_png(painter)
    width, _height, _rows = _decode_rgba_png(data)
    assert width == round_half_up_width(canvas.size.width_mm, 36.0)


def round_half_up_width(width_mm: float, dpi: float) -> int:
    return int(width_mm / MM_PER_INCH * dpi + 0.5)


@pytest.mark.parametrize("x_log,y_log", [(True, False), (False, True), (True, True)])
def test_rebuild_applies_log_exactly_once(snapshot, canvas, x_log, y_log) -> None:
    x = np.logspace(0.0, 2.0, 60) if x_log else np.linspace(0.0, 100.0, 60)
    y = np.logspace(1.0, 3.0, 60) if y_log else np.linspace(20.0, 130.0, 60)
    source_plot = snapshot.plots[0]
    curve = replace(source_plot.curves[0], x_data=x, y_data=y)
    # viewRange 与 getData() 一样使用 post-map 坐标；log 轴不能再次映射。
    expected_x_range = (
        (float(np.log10(x.min())), float(np.log10(x.max())))
        if x_log
        else (float(x.min()), float(x.max()))
    )
    expected_y_range = (
        (float(np.log10(y.min())), float(np.log10(y.max())))
        if y_log
        else (float(y.min()), float(y.max()))
    )
    plot = replace(
        source_plot,
        curves=(curve,),
        x_range=expected_x_range,
        y_range=expected_y_range,
        axis=replace(source_plot.axis, x_log=x_log, y_log=y_log),
        legend=replace(source_plot.legend, entries=source_plot.legend.entries[:1]),
    )
    changed = replace(snapshot, plots=(plot,))
    scene = SnapshotScene(changed, canvas)
    item = scene.plot_items[plot.plot_id]
    data_item = next(
        child for child in scene.items() if isinstance(child, pg.PlotDataItem)
    )

    assert item.getViewBox().state["logMode"] == [x_log, y_log]
    assert item.getAxis("bottom").logMode is x_log
    assert item.getAxis("left").logMode is y_log
    display_x, display_y = data_item.getData()
    np.testing.assert_allclose(display_x, x)
    np.testing.assert_allclose(display_y, y)
    np.testing.assert_allclose(item.getViewBox().viewRange()[0], plot.x_range)
    np.testing.assert_allclose(item.getViewBox().viewRange()[1], plot.y_range)


@pytest.mark.parametrize("step_mode", ["left", "right"])
def test_rebuild_preserves_step_and_nan_connection_contract(
    snapshot, canvas, step_mode
) -> None:
    source_plot = snapshot.plots[0]
    curve = replace(
        source_plot.curves[0],
        x_data=np.array([0.0, 10.0, 20.0, 30.0]),
        y_data=np.array([1.0, np.nan, 3.0, 4.0]),
        connect="finite",
        step_mode=step_mode,
    )
    plot = replace(source_plot, curves=(curve,))
    scene = SnapshotScene(replace(snapshot, plots=(plot,)), canvas)
    data_item = next(
        child for child in scene.items() if isinstance(child, pg.PlotDataItem)
    )

    assert data_item.opts["stepMode"] == step_mode
    assert data_item.opts["connect"] == "finite"
    np.testing.assert_array_equal(data_item.getData()[1], curve.y_data)


def test_rebuild_keeps_hidden_legend_entry_and_axis_format(snapshot, canvas) -> None:
    source_plot = snapshot.plots[0]
    hidden = replace(source_plot.curves[0], visible=False)
    entries = tuple(
        replace(entry, visible=entry.curve_id != hidden.curve_id)
        for entry in source_plot.legend.entries
    )
    plot = replace(
        source_plot,
        curves=(hidden, source_plot.curves[1]),
        legend=replace(
            source_plot.legend,
            entries=entries,
            wrap_width_px=120.0,
            text_alignment="center",
        ),
        axis=replace(
            source_plot.axis,
            x_auto_si_prefix=False,
            y_auto_si_prefix=False,
            x_tick_levels=(((0.0, "0"), (100.0, "100")),),
        ),
    )
    scene = SnapshotScene(replace(snapshot, plots=(plot,)), canvas)
    item = scene.plot_items[plot.plot_id]
    labels = [
        child
        for child in scene.items()
        if isinstance(child, QGraphicsTextItem)
        and child.toPlainText() == source_plot.legend.entries[0].label
    ]

    assert len(labels) == 1
    assert labels[0].defaultTextColor().name() == "#808080"
    assert item.getAxis("bottom").autoSIPrefix is False
    assert item.getAxis("left").autoSIPrefix is False
    assert item.getAxis("bottom")._tickLevels[0][0] == (0.0, "0")


@pytest.mark.parametrize(
    "alignment,flag",
    [
        ("left", Qt.AlignmentFlag.AlignLeft),
        ("center", Qt.AlignmentFlag.AlignHCenter),
        ("right", Qt.AlignmentFlag.AlignRight),
    ],
)
def test_html_legend_preserves_wrap_alignment_and_scroll(
    snapshot, canvas, alignment, flag
) -> None:
    legend = LegendSnapshot(
        entries=snapshot.plots[0].legend.entries,
        html="<p>speed alpha beta gamma</p>",
        wrap_width_px=120.0,
        scroll_value_px=6.0,
        text_alignment=alignment,
    )
    plot = replace(snapshot.plots[0], legend=legend)
    scene = SnapshotScene(replace(snapshot, plots=(plot,)), canvas)
    text = next(
        item
        for item in scene.items()
        if isinstance(item, QGraphicsTextItem) and "speed" in item.toPlainText()
    )

    assert text.textWidth() == pytest.approx(120.0 * MM_PER_INCH / 96.0)
    assert text.document().defaultTextOption().alignment() == flag
    assert text.pos().y() == pytest.approx(-6.0 * MM_PER_INCH / 96.0)


@pytest.mark.parametrize("alignment", ["left", "center", "right"])
def test_manual_legend_rows_apply_alignment(snapshot, canvas, alignment) -> None:
    legend = LegendSnapshot(
        entries=snapshot.plots[0].legend.entries,
        html="",
        line_height_px=12.0,
        text_alignment=alignment,
        rect_normalized=(0.0, 0.0, 0.5, 0.2),
    )
    plot = replace(snapshot.plots[0], legend=legend)
    scene = SnapshotScene(replace(snapshot, plots=(plot,)), canvas)
    label = next(
        item
        for item in scene.items()
        if isinstance(item, QGraphicsTextItem) and item.toPlainText() == "车速"
    )
    row_items = [
        item
        for item in scene.items()
        if isinstance(item, QGraphicsTextItem)
        and item.parentItem() is label.parentItem()
        and item.pos().y() == label.pos().y()
    ]
    row_left = min(item.pos().x() for item in row_items)
    row_width = (
        max(item.pos().x() + item.boundingRect().width() for item in row_items)
        - row_left
    )
    available = label.parentItem().geometry().width()
    expected_offset = {
        "left": 0.0,
        "center": max(0.0, (available - row_width) / 2.0),
        "right": max(0.0, available - row_width),
    }[alignment]

    assert label.pos().x() == pytest.approx(
        expected_offset + label.pos().x() - row_left
    )
    if alignment == "left":
        assert row_left == pytest.approx(0.0)


def test_renderer_rejects_output_scene_element_mismatch(snapshot, canvas) -> None:
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        include_elements=frozenset({"curves"}),
    )
    with pytest.raises(ValueError, match="包含元素"):
        CanvasPainter(SnapshotScene(snapshot, canvas), canvas, output)


def test_scene_hides_selected_cursor_and_region(snapshot, canvas) -> None:
    plot = replace(
        snapshot.plots[0],
        cursors=(
            CursorSnapshot("primary", 20.0),
            CursorSnapshot("secondary", 80.0),
        ),
        regions=(
            RegionSnapshot(10.0, 30.0),
            RegionSnapshot(60.0, 90.0),
        ),
    )
    changed = replace(snapshot, plots=(plot,))
    scene = SnapshotScene(
        changed,
        canvas,
        hidden_cursors=frozenset({("speed", "secondary")}),
        hidden_regions=frozenset({("speed", 1)}),
    )

    assert set(scene.cursor_items) == {("speed", "primary")}
    assert set(scene.cursor_x_items) <= {("speed", "primary")}
    assert sum(isinstance(item, pg.LinearRegionItem) for item in scene.items()) == 1


def _axis_draw_specs(axis):
    device = QImage(1, 1, QImage.Format.Format_ARGB32)
    painter = QPainter(device)
    try:
        return axis.generateDrawSpecs(painter)
    finally:
        painter.end()


def test_grid_alpha_is_applied_as_integer_per_axis(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    axis = replace(
        plot.axis,
        show_grid=True,
        x_show_grid=True,
        y_show_grid=True,
        grid_alpha=0.25,
        grid_alpha_x=25 / 255,
        grid_alpha_y=25 / 255,
    )
    scene = SnapshotScene(
        replace(snapshot, plots=(replace(plot, axis=axis),)),
        canvas,
        include_elements=frozenset({"axes", "grid"}),
    )
    item = scene.plot_items[plot.plot_id]

    assert item.getAxis("bottom").grid == 25
    assert item.getAxis("left").grid == 25
    assert item.getAxis("top").grid is False
    assert item.getAxis("right").grid is False
    # 网格线实际 alpha 不得落回 float 二次乘后的 255。
    for name in ("bottom", "left"):
        _axis_spec, tick_specs, _text_specs = _axis_draw_specs(item.getAxis(name))
        assert tick_specs
        assert max(pen.color().alpha() for pen, _p1, _p2 in tick_specs) <= 40


def test_grid_disabled_clears_all_four_axes(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    axis = replace(plot.axis, show_grid=False)
    scene = SnapshotScene(
        replace(snapshot, plots=(replace(plot, axis=axis),)),
        canvas,
        include_elements=frozenset({"axes", "grid"}),
    )
    item = scene.plot_items[plot.plot_id]
    for name in ("bottom", "left", "top", "right"):
        assert item.getAxis(name).grid is False


def test_top_right_axes_have_no_ticks_even_with_stop_axis_at_tick(
    snapshot, canvas
) -> None:
    plot = snapshot.plots[0]
    style = replace(
        plot.axis.top, label_style=(("stopAxisAtTick", "(True, True)"),)
    )
    axis = replace(plot.axis, top=style, right=style)
    scene = SnapshotScene(
        replace(snapshot, plots=(replace(plot, axis=axis),)),
        canvas,
        include_elements=frozenset({"axes", "grid"}),
    )
    item = scene.plot_items[plot.plot_id]
    for name in ("top", "right"):
        ax = item.getAxis(name)
        assert ax._tickLevels == []
        # 空刻度 + stopAxisAtTick=True 走 min() 会抛 ValueError，必须被镜像关闭。
        _axis_spec, tick_specs, _text_specs = _axis_draw_specs(ax)
        assert tick_specs == []


def test_frame_lines_exist_on_all_four_edges(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, canvas, include_elements=frozenset({"axes", "grid"})
    )
    expected = {(plot.plot_id, name) for name in ("bottom", "left", "top", "right")}
    assert set(scene.frame_lines) == expected
    for (_plot_id, name), line in scene.frame_lines.items():
        pen = line.pen()
        spec = getattr(plot.axis, name).pen
        assert pen.color().name() == QColor(spec.color).name()
        assert pen.widthF() == pytest.approx(spec.width_px * MM_PER_INCH / 96.0)
    # 框线不得超出 PlotItem：ViewBox.boundingRect 的 0.5 单位外扩不能带进 mm 场景。
    item_rect = scene.plot_items[plot.plot_id].sceneBoundingRect()
    for line in scene.frame_lines.values():
        geometry = line.line()
        for x in (geometry.x1(), geometry.x2()):
            assert item_rect.left() - 1e-6 <= x <= item_rect.right() + 1e-6
        for y in (geometry.y1(), geometry.y2()):
            assert item_rect.top() - 1e-6 <= y <= item_rect.bottom() + 1e-6


def test_legend_anchors_render_without_underline(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    legend = replace(
        plot.legend,
        html=(
            '<p><a href="curve:///speed">'
            '<span style="color:#1658DB;">speed (km/h)</span></a></p>'
        ),
        visible=True,
    )
    scene = SnapshotScene(
        replace(snapshot, plots=(replace(plot, legend=legend),)),
        canvas,
        include_elements=frozenset({"legend"}),
    )
    text = next(
        item
        for item in scene.items()
        if isinstance(item, QGraphicsTextItem) and "speed" in item.toPlainText()
    )
    document = text.document()
    block = document.firstBlock()
    while block.isValid():
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            if fragment.isValid():
                assert not fragment.charFormat().fontUnderline()
            iterator += 1
        block = block.next()


def test_render_draws_frame_on_four_edges(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, canvas, include_elements=frozenset({"axes", "grid"})
    )
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=150.0,
        background=BackgroundMode.WHITE,
        include_elements=frozenset({"axes", "grid"}),
    )
    image = CanvasPainter(scene, canvas, output).render_png_image()
    assert image is not None
    scale = image.width() / canvas.size.width_mm
    view = scene.plot_items[plot.plot_id].getViewBox()
    rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))

    def darkest(x_mm: float, y_mm: float) -> int:
        px, py = int(round(x_mm * scale)), int(round(y_mm * scale))
        return min(
            image.pixelColor(px + dx, py + dy).lightness()
            for dx in (-2, -1, 0, 1, 2)
            for dy in (-2, -1, 0, 1, 2)
        )

    assert darkest(rect.center().x(), rect.top()) <= 160
    assert darkest(rect.center().x(), rect.bottom()) <= 160
    assert darkest(rect.left(), rect.center().y()) <= 160
    assert darkest(rect.right(), rect.center().y()) <= 160


def test_frame_lines_keep_ticks_and_axis_labels(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    scene = SnapshotScene(
        snapshot, canvas, include_elements=frozenset({"axes", "grid"})
    )
    item = scene.plot_items[plot.plot_id]
    for name in ("bottom", "left"):
        axis = item.getAxis(name)
        _axis_spec, tick_specs, text_specs = _axis_draw_specs(axis)
        assert tick_specs
        assert text_specs
        assert axis.label.isVisibleTo(item)


def test_axes_disabled_draws_no_frame_lines(snapshot, canvas) -> None:
    scene = SnapshotScene(snapshot, canvas, include_elements=frozenset({"curves"}))
    assert scene.frame_lines == {}


def test_cursor_label_box_uses_physical_pixel_size(snapshot, canvas) -> None:
    """标签盒 = 文档盒(px) × px→mm；填充与边框要真正画出。"""

    plot = snapshot.plots[0]
    style = TextStyleSnapshot(
        font_size_pt=8.25,
        color="#FF000000",
        fill=BrushSnapshot(color="#FF00E000"),
        border=PenSnapshot(color="#FF1658DB", width_px=1.5),
        anchor=(0.0, 0.5),
        document_left_margin_px=4.0,
    )
    label = CursorLabelSnapshot(
        "curve-a", "-30.21", 40.0, 50.0, color="#1658DB", style=style
    )
    cursor = CursorSnapshot("vline", 40.0, labels=(label,), color="#FFC62828")
    changed = replace(
        snapshot,
        plots=(replace(plot, cursors=(cursor,), show_cursors=True),),
    )
    scene = SnapshotScene(
        changed, canvas, include_elements=frozenset({"cursors"})
    )
    text = scene.cursor_items[(plot.plot_id, "vline")]["label"][0]
    doc = text.textItem.boundingRect()
    rect = text.textItem.mapRectToParent(doc)
    px_to_mm = MM_PER_INCH / 96.0
    assert rect.width() == pytest.approx(doc.width() * px_to_mm, rel=0.02)
    assert rect.height() == pytest.approx(doc.height() * px_to_mm, rel=0.02)
    assert text.border.widthF() == pytest.approx(1.5 * px_to_mm)

    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=150.0,
        background=BackgroundMode.WHITE,
        include_elements=frozenset({"cursors"}),
    )
    image = CanvasPainter(scene, canvas, output).render_png_image()
    assert image is not None
    scale = image.width() / canvas.size.width_mm
    box = text.mapRectToScene(rect)
    fill_pixels = 0
    border_pixels = 0
    for py in range(int(box.top() * scale) - 1, int(box.bottom() * scale) + 2):
        for px in range(int(box.left() * scale) - 1, int(box.right() * scale) + 2):
            color = image.pixelColor(px, py)
            if color.green() > 200 and color.red() < 60 and color.blue() < 60:
                fill_pixels += 1
            elif color.blue() > 150 and color.red() < 80:
                border_pixels += 1
    assert fill_pixels > 20
    assert border_pixels > 20


def test_cursor_x_label_anchors_to_plot_scene_rect(snapshot, canvas) -> None:
    """X 值标签按 PlotItem 自身场景矩形定位；重复叠加自身 pos 会把它推离子图。"""

    plot = snapshot.plots[0]
    x_label = CursorTextSnapshot(
        text="228",
        x_value=0.5,
        y_value=0.9,
        space="plot",
        style=TextStyleSnapshot(
            color="#FFFFFFFF",
            fill=BrushSnapshot(color="#FF404040"),
            border=PenSnapshot(color="#FF808080", width_px=1.0),
            anchor=(0.5, 0.0),
        ),
    )
    cursor = CursorSnapshot("vline", 50.0, x_label="228", x_label_item=x_label)
    changed = replace(
        snapshot,
        plots=(replace(plot, cursors=(cursor,), show_cursors=True),),
    )
    scene = SnapshotScene(
        changed, canvas, include_elements=frozenset({"axes", "cursors"})
    )

    plot_item = scene.plot_items[plot.plot_id]
    rect = plot_item.sceneBoundingRect()
    text = scene.cursor_x_items[(plot.plot_id, "vline")]
    assert text.pos().x() == pytest.approx(rect.left() + 0.5 * rect.width())
    assert text.pos().y() == pytest.approx(rect.top() + 0.9 * rect.height())


@pytest.mark.parametrize("text_scale", [1.0, 1.3])
def test_cursor_x_label_viewbox_space_stays_aligned_when_text_scaled(
    snapshot, text_scale
) -> None:
    """字号倍率加宽轴带（含标题行）后，x 值标签仍与游标线共线并贴住 ViewBox 底边。"""

    plot = snapshot.plots[0]
    axis = replace(
        plot.axis,
        left=replace(plot.axis.left, width_ratio=0.055, fixed_width_px=None),
        right=replace(plot.axis.right, width_ratio=0.0, fixed_width_px=None),
        bottom=replace(
            plot.axis.bottom, height_ratio=0.06, fixed_height_px=None
        ),
        top=replace(plot.axis.top, height_ratio=0.0, fixed_height_px=None),
    )
    x_label = CursorTextSnapshot(
        text="60",
        x_value=0.6,
        y_value=1.0,
        space="viewbox",
        style=TextStyleSnapshot(
            color="#FFFFFFFF",
            fill=BrushSnapshot(color="#FF404040"),
            border=PenSnapshot(color="#FF808080", width_px=1.0),
            anchor=(0.5, 0.0),
        ),
    )
    cursor = CursorSnapshot("vline", 60.0, x_label="60", x_label_item=x_label)
    changed = replace(
        snapshot,
        plots=(replace(plot, axis=axis, cursors=(cursor,), show_cursors=True),),
    )
    canvas = CanvasSpec(
        size=Size2D(200.0, 150.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 200.0, 150.0),
        scale_styles=True,
        text_scale=text_scale,
    )
    # 带上标题：标题行高会改变最终 ViewBox 几何，标签必须在布局落定后定位。
    scene = SnapshotScene(
        changed, canvas, include_elements=frozenset({"axes", "cursors", "title"})
    )
    item = scene.plot_items[plot.plot_id]
    view = item.getViewBox()
    view_rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))
    line = scene.cursor_items[(plot.plot_id, "vline")]["line"][0]
    cursor_pt = view.mapViewToScene(QPointF(float(line.value()), 0.0))
    text = scene.cursor_x_items[(plot.plot_id, "vline")]

    assert text.pos().x() == pytest.approx(cursor_pt.x(), abs=1e-6)
    assert text.pos().y() == pytest.approx(view_rect.bottom(), abs=1e-6)


def test_renderer_rejects_cursor_visibility_mismatch(snapshot, canvas) -> None:
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        hidden_cursors=frozenset({("speed", "primary")}),
    )
    with pytest.raises(ValueError, match="游标显隐"):
        CanvasPainter(SnapshotScene(snapshot, canvas), canvas, output)


def test_renderer_rejects_region_visibility_mismatch(snapshot, canvas) -> None:
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        hidden_regions=frozenset({("speed", 0)}),
    )
    with pytest.raises(ValueError, match="区域显隐"):
        CanvasPainter(SnapshotScene(snapshot, canvas), canvas, output)


def test_rebuild_preserves_curve_px_mode_and_custom_dash(snapshot, canvas) -> None:
    curve = replace(
        snapshot.plots[0].curves[0],
        px_mode=False,
        dash_pattern=(1.0, 2.0, 3.0, 4.0),
        symbol="o",
    )
    plot = replace(snapshot.plots[0], curves=(curve,))
    scene = SnapshotScene(replace(snapshot, plots=(plot,)), canvas)
    item = next(child for child in scene.items() if isinstance(child, pg.PlotDataItem))

    assert item.opts["pxMode"] is False
    assert item.scatter.opts["pxMode"] is False
    # QPen dashPattern 是笔宽倍数；物理缩放线宽即可同步缩放虚线段。
    np.testing.assert_allclose(
        item.curve.opts["pen"].dashPattern(),
        np.array((1.0, 2.0, 3.0, 4.0)),
    )


@pytest.mark.parametrize("hide_overlapping", [False, 7])
def test_rebuild_restores_axis_layout_and_density_style(
    snapshot, canvas, hide_overlapping
) -> None:
    style = replace(
        snapshot.plots[0].axis.bottom,
        label_style=(
            ("autoExpandTextSpace", "False"),
            ("hideOverlappingLabels", str(hide_overlapping)),
            ("maxTickLevel", "3"),
            ("tickAlpha", "128"),
            ("stopAxisAtTick", "(True, False)"),
            ("textFillLimits", "[(2, 0.5)]"),
        ),
    )
    plot = replace(
        snapshot.plots[0], axis=replace(snapshot.plots[0].axis, bottom=style)
    )
    scene = SnapshotScene(replace(snapshot, plots=(plot,)), canvas)
    axis = scene.plot_items["speed"].getAxis("bottom")

    assert axis.style["autoExpandTextSpace"] is False
    expected_overlap = axis.style["hideOverlappingLabels"]
    if expected_overlap is not True:
        expected_overlap = (15 if expected_overlap is False else expected_overlap) * (
            MM_PER_INCH / 96.0
        )
    # 隔离标签外延容差；网格路径会额外并入 ViewBox 边界。
    axis.grid = False
    axis.setGeometry(QRectF(10.0, 20.0, 100.0, 30.0))
    clipped_rect = axis.mapRectFromParent(axis.geometry())
    expected_rect = clipped_rect.adjusted(
        -expected_overlap,
        min(0.0, axis.style["tickLength"]),
        expected_overlap,
        0.0,
    )
    assert axis.boundingRect() == expected_rect
    assert axis.style["maxTickLevel"] == 3
    assert axis.style["tickAlpha"] == 128
    assert axis.style["stopAxisAtTick"] == (True, False)
    assert axis.style["textFillLimits"] == [(2, 0.5)]


def test_renderer_rejects_worker_thread_scene_and_paint(
    snapshot, canvas, monkeypatch
) -> None:
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=72.0)
    with ThreadPoolExecutor(max_workers=1) as executor:
        scene_future = executor.submit(SnapshotScene, snapshot, canvas)
        with pytest.raises(RuntimeError, match="GUI 线程"):
            scene_future.result()

        scene = SnapshotScene(snapshot, canvas)
        painter = CanvasPainter(scene, canvas, output)
        image = QImage(320, 180, QImage.Format.Format_ARGB32)

        def paint_in_worker() -> None:
            device = QPainter(image)
            try:
                painter.paint(device, 1.0)
            finally:
                device.end()

        paint_future = executor.submit(paint_in_worker)
        with pytest.raises(RuntimeError, match="GUI 线程"):
            paint_future.result()

        def reject_worker_image(*_args, **_kwargs):
            raise AssertionError("公开图像入口在创建设备前必须拒绝 worker")

        monkeypatch.setattr("src.ui.export.renderer.QImage", reject_worker_image)
        for action in (
            scene.items,
            lambda: scene.prepare_device(1.0),
            lambda: scene.render(None, None, None),
            painter.render_png_image,
            lambda: painter.render_preview_image(320, 180),
        ):
            future = executor.submit(action)
            with pytest.raises(RuntimeError, match="GUI 线程"):
                future.result()


def test_axis_picture_is_rebuilt_when_device_dpi_changes(
    snapshot, canvas, monkeypatch
) -> None:
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=72.0,
        include_elements=frozenset({"axes"}),
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    painter = CanvasPainter(scene, canvas, output)
    calls = 0
    original = pg.AxisItem.generateDrawSpecs

    def counted_generate(axis, device):
        nonlocal calls
        calls += 1
        return original(axis, device)

    monkeypatch.setattr(pg.AxisItem, "generateDrawSpecs", counted_generate)
    painter.render_preview_image(400, 225)
    after_preview = calls
    assert after_preview > 0
    image = painter.render_png_image()
    assert image.width() == 960
    assert calls > after_preview


def test_axis_tick_text_selection_is_stable_across_actual_output_dpis(
    snapshot, monkeypatch
) -> None:
    simple_canvas = CanvasSpec(
        size=Size2D(96.0, 54.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 96.0, 54.0),
        scale_styles=False,
    )
    levels = (
        tuple((float(value), f"{value:.1f}") for value in range(11)),
        tuple((float(value) + 0.5, f"{value + 0.5:.2f}") for value in range(10)),
    )
    plot = replace(
        snapshot.plots[0],
        title="",
        show_grid=False,
        show_legend=False,
        axis=replace(snapshot.plots[0].axis, x_tick_levels=levels),
    )
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=24.0,
        include_elements=frozenset({"axes"}),
    )
    scene = SnapshotScene(
        changed, simple_canvas, include_elements=output.include_elements
    )
    painter = CanvasPainter(scene, simple_canvas, output)
    draws = []
    original = pg.AxisItem.generateDrawSpecs

    def recorded_generate(axis, device):
        specs = original(axis, device)
        if specs is not None:
            draws.append(
                (axis.orientation, tuple(text for _rect, _flags, text in specs[2]))
            )
        return specs

    monkeypatch.setattr(pg.AxisItem, "generateDrawSpecs", recorded_generate)
    selections = []
    image_sizes = []
    for dpi in (24.0, 72.0, 300.0):
        painter.output = replace(output, dpi=dpi)
        draws.clear()
        image = painter.render_png_image()
        image_sizes.append((image.width(), image.height()))
        assert any(
            image.pixelColor(x, y).alpha() > 0
            for y in range(image.height())
            for x in range(image.width())
        )
        selections.append(tuple(sorted(draws)))

    assert selections[0]
    assert selections[0] == selections[1] == selections[2]
    assert image_sizes == [(91, 51), (272, 153), (1134, 638)]


def test_curves_switch_removes_curves_and_all_drawing(snapshot, canvas) -> None:
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=72.0,
        include_elements=frozenset({"curves"}),
    )
    enabled = CanvasPainter(
        SnapshotScene(snapshot, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )
    _width, _height, enabled_rows = _decode_rgba_png(_encoded_png(enabled))
    assert any(row[3::4] for row in enabled_rows)

    disabled_output = replace(output, include_elements=frozenset())
    disabled = CanvasPainter(
        SnapshotScene(
            snapshot, canvas, include_elements=disabled_output.include_elements
        ),
        canvas,
        disabled_output,
    )
    _width, _height, disabled_rows = _decode_rgba_png(_encoded_png(disabled))
    assert not any(
        child for child in disabled.scene.items() if isinstance(child, pg.PlotDataItem)
    )
    nonzero = [
        (x, y, disabled_rows[y][x * 4 + 3])
        for y in range(len(disabled_rows))
        for x in range(len(disabled_rows[y]) // 4)
        if disabled_rows[y][x * 4 + 3]
    ]
    assert not nonzero, nonzero[:10]


def test_decoded_png_preserves_curve_color_and_geometry(snapshot) -> None:
    simple_canvas = CanvasSpec(
        size=Size2D(96.0, 54.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 96.0, 54.0),
        scale_styles=False,
    )
    curve = CurveSnapshot(
        "curve-a",
        "speed",
        np.array([0.0, 100.0]),
        np.array([0.0, 100.0]),
        color="#FF1658DB",
        line_width=4.0,
    )
    plot = PlotSnapshot(
        "speed",
        (curve,),
        (0.0, 100.0),
        (0.0, 100.0),
        title="",
        show_grid=False,
        show_legend=False,
        axis=replace(
            AxisSnapshot(),
            bottom=replace(AxisSnapshot().bottom, visible=False),
            left=replace(AxisSnapshot().left, visible=False),
            top=replace(AxisSnapshot().top, visible=False),
            right=replace(AxisSnapshot().right, visible=False),
        ),
    )
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=300.0,
        include_elements=frozenset({"curves"}),
    )
    painter = CanvasPainter(
        SnapshotScene(changed, simple_canvas, include_elements=output.include_elements),
        simple_canvas,
        output,
    )
    width, height, rows = _decode_rgba_png(_encoded_png(painter))

    curve_pixels = [
        (x, y)
        for y, row in enumerate(rows)
        for x in range(width)
        if _pixel(rows, x, y) == (22, 88, 219, 255)
    ]
    # 4px 源线宽在 300 DPI 下应为 12.5 设备像素。角色像素数量和横跨
    # 整个绘图区的几何范围共同证明线宽/位置，避免依赖对角线中心取整。
    assert len(curve_pixels) > width * 6
    min_x = min(x for x, _y in curve_pixels)
    max_x = max(x for x, _y in curve_pixels)
    min_y = min(y for _x, y in curve_pixels)
    max_y = max(y for _x, y in curve_pixels)
    assert min_x <= 1 and max_x >= width - 2
    assert min_y <= 1 and max_y >= height - 2
    assert _pixel(rows, 0, 0)[3] == 0
    assert _pixel(rows, width - 1, height - 1)[3] == 0


def _visible_height(rows: list[bytearray]) -> int:
    ys = [y for y, row in enumerate(rows) if any(row[3::4])]
    return max(ys) - min(ys) + 1


def _render_isolated_png(snapshot, plot, include_elements, dpi):
    simple_canvas = CanvasSpec(
        size=Size2D(96.0, 54.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 96.0, 54.0),
        scale_styles=False,
    )
    bare_axis = replace(
        AxisSnapshot(),
        bottom=replace(AxisSnapshot().bottom, visible=False),
        left=replace(AxisSnapshot().left, visible=False),
        top=replace(AxisSnapshot().top, visible=False),
        right=replace(AxisSnapshot().right, visible=False),
    )
    plot = replace(plot, title="", show_grid=False, show_legend=False, axis=bare_axis)
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=dpi,
        include_elements=frozenset(include_elements),
    )
    painter = CanvasPainter(
        SnapshotScene(changed, simple_canvas, include_elements=output.include_elements),
        simple_canvas,
        output,
    )
    return _decode_rgba_png(_encoded_png(painter))


def _solid_color_rows(rows, x, rgb):
    return [y for y, row in enumerate(rows) if _pixel(rows, x, y) == (*rgb, 255)]


def test_data_line_width_is_independent_of_view_range(snapshot) -> None:
    widths = []
    for y_range in ((0.0, 1.0), (0.0, 100.0), (0.0, 10000.0)):
        curve = CurveSnapshot(
            "curve-a",
            "speed",
            np.array([0.0, 100.0]),
            np.array([sum(y_range) / 2.0] * 2),
            color="#FF1658DB",
            line_width=4.0,
        )
        plot = replace(snapshot.plots[0], curves=(curve,), y_range=y_range)
        width, height, rows = _render_isolated_png(
            snapshot, plot, {"curves"}, dpi=144.0
        )
        solid_rows = _solid_color_rows(rows, width // 2, (22, 88, 219))
        # 4px 源线宽 × 144/96 = 6 设备像素；不能退化成 1px，也不能随
        # ViewBox 数据跨度按比例放大或缩小。
        assert len(solid_rows) == pytest.approx(6.0, abs=1.5)
        assert abs(sum(solid_rows) / len(solid_rows) - height / 2.0) < 2.0
        widths.append(len(solid_rows))
    assert max(widths) - min(widths) <= 1


@pytest.mark.parametrize("kind", ["curve", "cursor"])
@pytest.mark.parametrize("dpi", [72.0, 144.0, 300.0])
def test_pixel_mode_symbol_diameter_scales_with_dpi(snapshot, kind, dpi) -> None:
    color = "#FF1658DB"
    if kind == "curve":
        curve = CurveSnapshot(
            "curve-a",
            "speed",
            np.array([50.0]),
            np.array([50.0]),
            color=color,
            has_pen=False,
            symbol="o",
            symbol_size=12.0,
            symbol_pen=PenSnapshot(visible=False),
            symbol_brush=BrushSnapshot(color=color),
        )
        plot = replace(
            snapshot.plots[0],
            curves=(curve,),
            x_range=(0.0, 100.0),
            y_range=(0.0, 100.0),
        )
        elements = {"curves"}
    else:
        point = CursorPointSnapshot(
            "curve-a",
            50.0,
            50.0,
            symbol="o",
            size_px=12.0,
            px_mode=True,
            pen=PenSnapshot(visible=False),
            brush=BrushSnapshot(color=color),
        )
        cursor = CursorSnapshot("vline", 50.0, points=(point,), color="#FFC62828")
        plot = replace(
            snapshot.plots[0],
            curves=(replace(snapshot.plots[0].curves[0], visible=False),),
            x_range=(0.0, 100.0),
            y_range=(0.0, 100.0),
            show_cursors=True,
            cursors=(cursor,),
        )
        elements = {"cursors"}
    width, height, rows = _render_isolated_png(snapshot, plot, elements, dpi)
    center_x, center_y = width // 2, height // 2
    symbol_rows = [
        y
        for y, row in enumerate(rows)
        if (pixel := _pixel(rows, center_x, y))[3] > 0
        and pixel[2] > pixel[0]
        and pixel[2] > pixel[1]
    ]
    diameter = max(symbol_rows) - min(symbol_rows) + 1 if symbol_rows else 0
    expected = 12.0 * dpi / 96.0
    assert diameter == pytest.approx(expected, abs=2.5)
    assert abs(sum(symbol_rows) / len(symbol_rows) - center_y) < 2.0


@pytest.mark.parametrize("kind", ["curve", "cursor"])
@pytest.mark.parametrize("px_mode", [True, False])
@pytest.mark.parametrize("dpi", [72.0, 144.0, 300.0])
def test_symbol_gradient_uses_its_actual_coordinate_space(
    snapshot, canvas, kind, px_mode, dpi
) -> None:
    gradient = BrushSnapshot(
        style="gradient",
        gradient_start_px=(0.0, 0.0),
        gradient_end_px=(8.0, 0.0),
        gradient_stops=((0.0, "#280A141E"), (1.0, "#50323C46")),
    )
    if kind == "curve":
        curve = replace(
            snapshot.plots[0].curves[0],
            x_data=np.array([50.0]),
            y_data=np.array([50.0]),
            has_pen=False,
            symbol="o",
            symbol_size=12.0,
            symbol_pen=PenSnapshot(visible=False),
            symbol_brush=gradient,
            px_mode=px_mode,
        )
        plot = replace(
            snapshot.plots[0],
            curves=(curve,),
            x_range=(0.0, 100.0),
            y_range=(0.0, 100.0),
        )
        elements = {"curves"}
    else:
        point = CursorPointSnapshot(
            "curve-a",
            50.0,
            50.0,
            symbol="o",
            size_px=12.0,
            px_mode=px_mode,
            pen=PenSnapshot(visible=False),
            brush=gradient,
        )
        plot = replace(
            snapshot.plots[0],
            curves=(replace(snapshot.plots[0].curves[0], visible=False),),
            x_range=(0.0, 100.0),
            y_range=(0.0, 100.0),
            show_cursors=True,
            cursors=(CursorSnapshot("vline", 50.0, points=(point,)),),
        )
        elements = {"cursors"}
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=dpi,
        include_elements=frozenset(elements),
    )
    scene = SnapshotScene(changed, canvas, include_elements=output.include_elements)
    painter = CanvasPainter(scene, canvas, output)
    painter.scene.prepare_device(dpi / MM_PER_INCH)
    scatter = next(
        item for item in scene.items() if isinstance(item, pg.ScatterPlotItem)
    )
    rendered_gradient = scatter.opts["brush"].gradient()

    expected_end = 8.0 * dpi / 96.0 if px_mode else 8.0
    assert rendered_gradient.finalStop().x() == pytest.approx(expected_end)
    assert painter.render_png_image().isNull() is False


def test_px_mode_symbol_gradient_stays_logical_in_hi_dpi_preview(
    snapshot, canvas
) -> None:
    gradient = BrushSnapshot(
        style="gradient",
        gradient_start_px=(0.0, 0.0),
        gradient_end_px=(8.0, 0.0),
        gradient_stops=((0.0, "#280A141E"), (1.0, "#50323C46")),
    )
    point = CursorPointSnapshot(
        "curve-a",
        50.0,
        50.0,
        symbol="o",
        size_px=12.0,
        px_mode=True,
        pen=PenSnapshot(visible=False),
        brush=gradient,
    )
    plot = replace(
        snapshot.plots[0],
        curves=(replace(snapshot.plots[0].curves[0], visible=False),),
        x_range=(0.0, 100.0),
        y_range=(0.0, 100.0),
        show_cursors=True,
        cursors=(CursorSnapshot("vline", 50.0, points=(point,)),),
    )
    scene = SnapshotScene(
        replace(snapshot, plots=(plot,)),
        canvas,
        include_elements=frozenset({"cursors"}),
    )
    scale = 300.0 / MM_PER_INCH
    scene.prepare_preview_device(
        QTransform.fromScale(scale, scale), scale, pixel_dpr=2.0
    )
    scatter = next(
        item for item in scene.items() if isinstance(item, pg.ScatterPlotItem)
    )
    px_to_mm = MM_PER_INCH / 96.0
    # 渐变与尺寸同空间：DPR 只由显示器放大，预览不能乘两次。
    assert scatter.opts["brush"].gradient().finalStop().x() == pytest.approx(
        8.0 * px_to_mm * scale
    )
    assert scatter.opts["size"] == pytest.approx(12.0 * px_to_mm * scale)


@pytest.mark.parametrize("dpi", [72.0, 144.0, 300.0])
def test_title_physical_size_scales_linearly_with_dpi(snapshot, canvas, dpi) -> None:
    plot = replace(snapshot.plots[0], title="物理字号", title_font_size_pt=18.0)
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=dpi,
        include_elements=frozenset({"title"}),
    )
    painter = CanvasPainter(
        SnapshotScene(changed, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )
    _width, height, rows = _decode_rgba_png(_encoded_png(painter))
    assert height == round_half_up_width(canvas.size.height_mm, dpi)
    # 18pt = 6.35mm；允许字体 ascent/descent 与抗锯齿带来的少量偏差。
    expected = 18.0 / 72.0 * dpi
    assert _visible_height(rows) == pytest.approx(
        expected, abs=max(3.0, expected * 0.18)
    )


def test_decoded_png_preserves_region_alpha_and_cursor_position(snapshot) -> None:
    simple_canvas = CanvasSpec(
        size=Size2D(96.0, 54.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 96.0, 54.0),
        scale_styles=False,
    )
    plot = replace(
        snapshot.plots[0],
        title="",
        show_grid=False,
        show_legend=False,
        cursors=(
            CursorSnapshot(
                slot="vline",
                x_value=50.0,
                color="#FFC62828",
                line_width=4.0,
            ),
        ),
        regions=(RegionSnapshot(x_min=20.0, x_max=40.0, alpha=0.18),),
    )
    changed = replace(snapshot, plots=(plot,))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=300.0,
        include_elements=frozenset({"cursors", "regions"}),
    )
    painter = CanvasPainter(
        SnapshotScene(changed, simple_canvas, include_elements=output.include_elements),
        simple_canvas,
        output,
    )
    width, height, rows = _decode_rgba_png(_encoded_png(painter))

    region = _pixel(rows, round(width * 0.30), height // 2)
    assert region[:3] == pytest.approx((249, 168, 37), abs=3)
    assert region[3] == pytest.approx(0.18 * 255, abs=2)
    cursor = _pixel(rows, width // 2, height // 2)
    assert cursor[:3] == (198, 40, 40)
    assert cursor[3] == 255


def test_html_legend_keeps_visible_hidden_and_missing_colors(snapshot, canvas) -> None:
    plot = snapshot.plots[0]
    legend = replace(
        plot.legend,
        html=(
            "<span style='color:#1658DB'>■ 可见</span> | "
            "<span style='color:gray'>□ 隐藏</span> | "
            "<span style='color:gray'>✕ 缺失</span>"
        ),
        wrap_width_px=800.0,
    )
    changed = replace(
        snapshot,
        plots=(replace(plot, legend=legend, title="", show_grid=False),),
    )
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=150.0,
        include_elements=frozenset({"legend"}),
    )
    painter = CanvasPainter(
        SnapshotScene(changed, canvas, include_elements=output.include_elements),
        canvas,
        output,
    )
    _width, _height, rows = _decode_rgba_png(_encoded_png(painter))
    opaque_colors = {
        pixel[:3]
        for y, row in enumerate(rows)
        for x in range(len(row) // 4)
        if (pixel := _pixel(rows, x, y))[3] > 200
    }
    assert (22, 88, 219) in opaque_colors
    assert (128, 128, 128) in opaque_colors
