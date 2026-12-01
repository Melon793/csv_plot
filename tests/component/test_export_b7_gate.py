"""P0-B：七类标注跨预览/PNG/SVG/剪贴板的黄金回归门。"""

from __future__ import annotations

from dataclasses import replace
import threading
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PySide6.QtCore import QBuffer, QIODevice, QMimeData, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication, QWidget
from shiboken6 import isValid

from src.core.export_math import MM_PER_INCH, POINTS_PER_INCH
from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CanvasSpec,
    CommitStatus,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.core.export_png import canonicalize_png
from src.core.export_svg import parse_svg
from src.core.report_annotation import ReportAnnotation
from src.ui.export import export_worker
from src.ui.export.export_controller import ExportController
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")
_CONTROLLERS = []
_RELEASES = []


def _new_controller() -> ExportController:
    controller = ExportController()
    _CONTROLLERS.append(controller)
    return controller


@pytest.fixture(autouse=True)
def _cleanup_controllers(qapp):
    yield
    for release in _RELEASES:
        release.set()
    for controller in _CONTROLLERS:
        if isValid(controller):
            controller.shutdown()
    _CONTROLLERS.clear()
    _RELEASES.clear()


def _canvas() -> CanvasSpec:
    return CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(101.6, 57.15),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 101.6, 57.15),
        margin_mm=0.0,
    )


def _annotations() -> tuple[ReportAnnotation, ...]:
    return (
        ReportAnnotation.create(
            "text",
            [(0.08, 0.10)],
            plot_id="plot-demo",
            text="Demo note",
            font_size_pt=12.0,
        ),
        ReportAnnotation.create(
            "arrow",
            [(30.0, 48.0), (45.0, 59.0)],
            plot_id="plot-demo",
            stroke_color="#C62828",
            stroke_width_pt=1.5,
        ),
        ReportAnnotation.create(
            "rect",
            [(52.0, 44.0), (68.0, 58.0)],
            plot_id="plot-demo",
            stroke_color="#2E7D32",
            fill_color="#A5D6A7",
            fill_alpha=80,
        ),
        ReportAnnotation.create(
            "ellipse",
            [(72.0, 44.0), (90.0, 58.0)],
            plot_id="plot-demo",
            stroke_color="#6A1B9A",
            stroke_width_pt=1.25,
        ),
        ReportAnnotation.create(
            "line",
            [(8.0, 43.0), (25.0, 59.0)],
            plot_id="plot-demo",
            stroke_color="#EF6C00",
        ),
        ReportAnnotation.create(
            "polyline",
            [(32.0, 44.0), (42.0, 58.0), (54.0, 47.0)],
            plot_id="plot-demo",
            stroke_color="#00838F",
            stroke_width_pt=1.75,
        ),
        ReportAnnotation.create(
            "target",
            [(78.0, 50.0)],
            plot_id="plot-demo",
            stroke_color="#AD1457",
            marker_size_pt=10.0,
        ),
    )


def _painter(annotation: ReportAnnotation | None, *, dpi: float = 120.0):
    snapshot = make_export_snapshot()
    canvas = _canvas()
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=dpi,
        target_path=None,
        background=BackgroundMode.WHITE,
    )
    scene = SnapshotScene(
        snapshot,
        canvas,
        include_elements=output.include_elements,
        annotations=() if annotation is None else (annotation,),
    )
    return CanvasPainter(scene, canvas, output)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _assert_independent_svg(data: bytes, canvas: CanvasSpec) -> ET.Element:
    root = ET.fromstring(data)
    svg_namespace = "http://www.w3.org/2000/svg"
    assert root.tag == f"{{{svg_namespace}}}svg"
    allowed_tags = {
        "svg",
        "title",
        "desc",
        "defs",
        "g",
        "path",
        "rect",
        "circle",
        "ellipse",
        "line",
        "polyline",
        "polygon",
        "text",
        "tspan",
        "linearGradient",
        "radialGradient",
        "stop",
        "clipPath",
        "mask",
        "pattern",
        "marker",
        "use",
        "symbol",
    }
    allowed_attributes = {
        "id",
        "version",
        "baseProfile",
        "x",
        "y",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy",
        "r",
        "rx",
        "ry",
        "width",
        "height",
        "d",
        "points",
        "viewBox",
        "transform",
        "href",
        "opacity",
        "display",
        "visibility",
        "fill",
        "fill-opacity",
        "fill-rule",
        "stroke",
        "stroke-opacity",
        "stroke-width",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-miterlimit",
        "stroke-dasharray",
        "stroke-dashoffset",
        "color",
        "color-interpolation",
        "clip-path",
        "clip-rule",
        "mask",
        "filter",
        "marker-start",
        "marker-mid",
        "marker-end",
        "stop-color",
        "stop-opacity",
        "offset",
        "gradientTransform",
        "gradientUnits",
        "spreadMethod",
        "patternContentUnits",
        "patternTransform",
        "patternUnits",
        "font-family",
        "font-size",
        "font-style",
        "font-weight",
        "font-variant",
        "text-anchor",
        "text-decoration",
        "letter-spacing",
        "word-spacing",
        "dominant-baseline",
        "alignment-baseline",
        "baseline-shift",
        "writing-mode",
        "vector-effect",
        "shape-rendering",
        "text-rendering",
    }
    for element in root.iter():
        if element.tag.startswith("{"):
            assert element.tag.startswith(f"{{{svg_namespace}}}")
        assert _local_name(element.tag) in allowed_tags
        for name, value in element.attrib.items():
            if name.startswith("{"):
                namespace, _, local = name[1:].partition("}")
                assert (namespace, local) in {
                    ("http://www.w3.org/XML/1998/namespace", "space"),
                    ("http://www.w3.org/1999/xlink", "href"),
                }
                if local == "href":
                    assert value.startswith("#")
            else:
                assert name in allowed_attributes
    assert root.get("width", "").endswith("mm")
    assert root.get("height", "").endswith("mm")
    assert float(root.get("width")[:-2]) == pytest.approx(canvas.size.width_mm)
    assert float(root.get("height")[:-2]) == pytest.approx(canvas.size.height_mm)
    assert tuple(map(float, root.get("viewBox").replace(",", " ").split())) == (
        0.0,
        0.0,
        canvas.size.width_mm,
        canvas.size.height_mm,
    )
    return root


def _style_chain(root: ET.Element, element: ET.Element) -> dict[str, str]:
    parents = {child: parent for parent in root.iter() for child in parent}
    style = {}
    chain = []
    while element is not None:
        chain.append(element)
        element = parents.get(element)
    for item in reversed(chain):
        style.update(item.attrib)
    return style


def _assert_annotation_style(root: ET.Element, annotation: ReportAnnotation) -> None:
    color = annotation.stroke_color.lower()
    if annotation.kind == "text":
        candidates = [
            element
            for element in root.iter()
            if _local_name(element.tag) == "text"
            and _style_chain(root, element).get("fill", "").lower() == color
        ]
        assert candidates
        style = _style_chain(root, candidates[0])
        assert float(style["font-size"]) == pytest.approx(
            round(annotation.font_size_pt * 96.0 / 72.0) * MM_PER_INCH / 96.0,
            abs=0.25,
        )
        return
    expected_width = annotation.stroke_width_pt * MM_PER_INCH / POINTS_PER_INCH
    candidates = [
        element
        for element in root.iter()
        if _style_chain(root, element).get("stroke", "").lower() == color
        and _local_name(element.tag)
        in {"path", "rect", "ellipse", "line", "polyline", "text"}
        and abs(float(_style_chain(root, element)["stroke-width"]) - expected_width)
        < 0.002
    ]
    assert candidates, annotation.kind
    style = _style_chain(root, candidates[0])
    assert float(style["stroke-width"]) == pytest.approx(expected_width, abs=0.002)
    if annotation.fill_color:
        assert style["fill"].lower() == annotation.fill_color.lower()
        assert float(style["fill-opacity"]) == pytest.approx(
            annotation.fill_alpha / 255.0, abs=0.002
        )


def _svg_image(data: bytes, size) -> QImage:
    image = QImage(size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(data)
    assert renderer.isValid()
    painter = QPainter(image)
    try:
        renderer.render(painter)
    finally:
        painter.end()
    return image


def _pixels(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    return (
        np.frombuffer(image.bits(), dtype=np.uint8)
        .reshape(image.height(), image.width(), 4)
        .copy()
    )


def _pixel_difference(actual: QImage, expected: QImage) -> tuple[float, float, int]:
    assert actual.size() == expected.size()
    delta = np.abs(
        _pixels(actual).astype(np.int16) - _pixels(expected).astype(np.int16)
    ).max(axis=2)
    return float(delta.mean()), float(np.quantile(delta, 0.99)), int((delta > 8).sum())


def _changed_bbox(actual: QImage, baseline: QImage):
    delta = np.abs(
        _pixels(actual).astype(np.int16) - _pixels(baseline).astype(np.int16)
    ).max(axis=2)
    ys, xs = np.nonzero(delta > 8)
    assert len(xs)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _bbox_iou(left, right) -> float:
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]) + 1)
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]) + 1)
    intersection = width * height
    left_area = (left[2] - left[0] + 1) * (left[3] - left[1] + 1)
    right_area = (right[2] - right[0] + 1) * (right[3] - right[1] + 1)
    return intersection / (left_area + right_area - intersection)


@pytest.mark.parametrize("index", range(7))
def test_each_annotation_kind_has_preview_png_and_svg_ink(index: int, request) -> None:
    annotation = _annotations()[index]
    baseline_painter = _painter(None)
    request.addfinalizer(baseline_painter.scene.scene.clear)
    baseline = baseline_painter.render_preview_image(480, 270)
    painter = _painter(annotation)
    request.addfinalizer(painter.scene.scene.clear)
    output = replace(painter.output, format=OutputFormat.SVG, target_path=None)
    vector_painter = CanvasPainter(painter.scene, painter.canvas, output)
    preview = painter.render_preview_image(480, 270)
    svg = vector_painter.render_svg_bytes()
    assert svg is not None
    info = parse_svg(svg, painter.canvas)
    assert info.has_path
    root = _assert_independent_svg(svg, painter.canvas)
    _assert_annotation_style(root, annotation)
    raster = _svg_image(svg, preview.size())
    baseline_svg = CanvasPainter(
        baseline_painter.scene,
        baseline_painter.canvas,
        replace(baseline_painter.output, format=OutputFormat.SVG),
    ).render_svg_bytes()
    assert baseline_svg is not None
    baseline_raster = _svg_image(baseline_svg, preview.size())
    _mean, _p99, preview_changed = _pixel_difference(preview, baseline)
    _mean, _p99, svg_changed = _pixel_difference(raster, baseline_raster)
    assert preview_changed > 30, annotation.kind
    assert svg_changed > 30, annotation.kind
    assert (
        _bbox_iou(
            _changed_bbox(preview, baseline),
            _changed_bbox(raster, baseline_raster),
        )
        >= 0.65
    ), annotation.kind
    if annotation.kind == "text":
        assert info.has_text
        text = "".join(root.itertext())
        assert annotation.text in text
    else:
        assert annotation.stroke_color.upper() in svg.decode("utf-8").upper()


def test_annotation_dash_and_weight_in_svg(request) -> None:
    annotation = ReportAnnotation.create(
        "line",
        [(8.0, 43.0), (25.0, 59.0)],
        plot_id="plot-demo",
        stroke_color="#EF6C00",
        stroke_width_pt=1.25,
        stroke_dash="dash",
    )
    painter = _painter(annotation)
    request.addfinalizer(painter.scene.scene.clear)
    output = replace(painter.output, format=OutputFormat.SVG, target_path=None)
    svg = CanvasPainter(painter.scene, painter.canvas, output).render_svg_bytes()
    assert svg is not None
    assert b"stroke-dasharray" in svg
    root = _assert_independent_svg(svg, painter.canvas)
    candidates = [
        element
        for element in root.iter()
        if _style_chain(root, element).get("stroke", "").lower()
        == annotation.stroke_color.lower()
    ]
    assert candidates
    style = _style_chain(root, candidates[0])
    assert style.get("stroke-dasharray")
    dash_values = [float(value) for value in style["stroke-dasharray"].split(",")]
    expected_width_mm = 1.25 * MM_PER_INCH / POINTS_PER_INCH
    assert dash_values == pytest.approx(
        [5.0 * expected_width_mm, 3.0 * expected_width_mm], rel=1e-3
    )

    bold = ReportAnnotation.create(
        "text",
        [(0.1, 0.2)],
        plot_id="plot-demo",
        text="Bold",
        font_bold=True,
    )
    text_painter = _painter(bold)
    request.addfinalizer(text_painter.scene.scene.clear)
    text_svg = CanvasPainter(
        text_painter.scene,
        text_painter.canvas,
        replace(text_painter.output, format=OutputFormat.SVG, target_path=None),
    ).render_svg_bytes()
    assert text_svg is not None
    assert b'font-weight="700"' in text_svg
    text_root = _assert_independent_svg(text_svg, text_painter.canvas)
    text_elements = [
        element
        for element in text_root.iter()
        if _local_name(element.tag) == "text"
        and "".join(element.itertext()) == "Bold"
    ]
    assert text_elements
    assert _style_chain(text_root, text_elements[0])["font-weight"] == "700"


def test_dashed_line_png_has_gap_runs(request) -> None:
    annotation = ReportAnnotation.create(
        "line",
        [(10.0, 47.0), (90.0, 47.0)],
        plot_id="plot-demo",
        stroke_color="#000000",
        stroke_width_pt=1.25,
        stroke_dash="dash",
    )
    painter = _painter(annotation, dpi=120.0)
    request.addfinalizer(painter.scene.scene.clear)
    image = CanvasPainter(painter.scene, painter.canvas, painter.output).render_png_image()
    assert image is not None
    pixels = _pixels(image)
    best = None
    for y in range(image.height() // 5, image.height() * 4 // 5):
        row = pixels[y]
        mask = (row[:, :3].max(axis=1) < 60) & (row[:, 3] > 40)
        span = mask[image.width() // 10 : image.width() * 9 // 10]
        count = int(span.sum())
        if best is None or count > best[1]:
            best = (y, count, span)
    assert best is not None and best[1] > 0
    span = best[2]
    runs = int(np.sum(span & ~np.r_[False, span[:-1]]))
    assert 5 <= runs < 80, (best[0], runs, best[1])


def test_annotation_stroke_alpha_lands_in_svg(request) -> None:
    annotation = ReportAnnotation.create(
        "line",
        [(8.0, 43.0), (25.0, 59.0)],
        plot_id="plot-demo",
        stroke_color="#EF6C00",
        stroke_width_pt=1.25,
        stroke_alpha=128,
    )
    painter = _painter(annotation)
    request.addfinalizer(painter.scene.scene.clear)
    output = replace(painter.output, format=OutputFormat.SVG, target_path=None)
    svg = CanvasPainter(painter.scene, painter.canvas, output).render_svg_bytes()
    assert svg is not None
    root = _assert_independent_svg(svg, painter.canvas)
    candidates = [
        element
        for element in root.iter()
        if _style_chain(root, element).get("stroke", "").lower()
        == annotation.stroke_color.lower()
    ]
    assert candidates
    style = _style_chain(root, candidates[0])
    assert float(style["stroke-opacity"]) == pytest.approx(
        annotation.stroke_alpha / 255.0, abs=0.002
    )


def test_rect_without_fill_has_no_svg_fill(request) -> None:
    annotation = ReportAnnotation.create(
        "rect",
        [(52.0, 44.0), (68.0, 58.0)],
        plot_id="plot-demo",
        stroke_color="#2E7D32",
    )
    painter = _painter(annotation)
    request.addfinalizer(painter.scene.scene.clear)
    output = replace(painter.output, format=OutputFormat.SVG, target_path=None)
    svg = CanvasPainter(painter.scene, painter.canvas, output).render_svg_bytes()
    assert svg is not None
    root = _assert_independent_svg(svg, painter.canvas)
    candidates = [
        element
        for element in root.iter()
        if _local_name(element.tag) == "rect"
        and _style_chain(root, element).get("stroke", "").lower()
        == annotation.stroke_color.lower()
    ]
    assert candidates
    assert _style_chain(root, candidates[0]).get("fill", "").lower() == "none"


def test_seven_annotations_golden_outputs_agree_across_all_surfaces(
    qtbot, tmp_path, monkeypatch, request
) -> None:
    snapshot = make_export_snapshot()
    canvas = _canvas()
    annotations = _annotations()
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=120.0,
        target_path=tmp_path / "Demo.png",
        background=BackgroundMode.WHITE,
    )
    scene = SnapshotScene(
        snapshot,
        canvas,
        include_elements=output.include_elements,
        annotations=annotations,
    )
    request.addfinalizer(scene.scene.clear)
    painter = CanvasPainter(scene, canvas, output)
    png = painter.render_png_image()
    assert png is not None
    preview = painter.render_preview_image(png.width(), png.height())
    svg_output = replace(
        output, format=OutputFormat.SVG, target_path=tmp_path / "Demo.svg"
    )
    svg = CanvasPainter(scene, canvas, svg_output).render_svg_bytes()
    assert svg is not None
    root = _assert_independent_svg(svg, canvas)
    for annotation in annotations:
        _assert_annotation_style(root, annotation)
    svg_raster = _svg_image(svg, png.size())
    baseline_scene = SnapshotScene(
        snapshot,
        canvas,
        include_elements=output.include_elements,
        annotations=(),
    )
    request.addfinalizer(baseline_scene.scene.clear)
    baseline_painter = CanvasPainter(baseline_scene, canvas, output)
    baseline_png = baseline_painter.render_png_image()
    baseline_svg = CanvasPainter(baseline_scene, canvas, svg_output).render_svg_bytes()
    assert baseline_png is not None and baseline_svg is not None
    baseline_svg_raster = _svg_image(baseline_svg, png.size())
    assert (
        _bbox_iou(
            _changed_bbox(svg_raster, baseline_svg_raster),
            _changed_bbox(png, baseline_png),
        )
        >= 0.65
    )
    preview_mean, preview_p99, _ = _pixel_difference(preview, png)
    assert preview_mean == pytest.approx(0.0, abs=0.01)
    assert preview_p99 <= 1.0

    source = QWidget()
    controller = _new_controller()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(lambda _source, *, revision, capture_reason: snapshot),
    )
    controller.capture(source)
    finished = []
    controller.task_finished.connect(finished.append)
    png_target = tmp_path / "Demo.png"
    svg_target = tmp_path / "Demo.svg"
    controller.start_export(
        canvas,
        replace(output, target_path=png_target),
        annotations=annotations,
    )
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=5000)
    assert finished[-1][0].status == CommitStatus.COMMITTED
    file_png = png_target.read_bytes()

    clipboard = QMimeData()
    clipboard.setImageData(QImage(1, 1, QImage.Format.Format_ARGB32))

    # 用显式替身保留真实 QMimeData 的 image/png 与 QImage 双表示。
    class FakeClipboard:
        def setMimeData(self, mime: QMimeData) -> None:
            nonlocal clipboard
            clipboard = mime

    monkeypatch.setattr(QApplication.instance(), "clipboard", lambda: FakeClipboard())
    controller.start_export(
        canvas,
        OutputSpec(
            OutputFormat.PNG,
            ExportAction.CLIPBOARD,
            dpi=120.0,
            target_path=None,
            background=BackgroundMode.WHITE,
        ),
        annotations=annotations,
    )
    qtbot.waitUntil(lambda: len(finished) == 2, timeout=5000)
    assert finished[-1][0].status == CommitStatus.COMMITTED
    clipboard_png = bytes(clipboard.data("image/png"))
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    assert png.save(buffer, "PNG")
    direct_png = canonicalize_png(
        bytes(buffer.data()),
        expected_width=png.width(),
        expected_height=png.height(),
        dpi=120.0,
    )
    assert clipboard_png == file_png == direct_png
    assert not QImage.fromData(clipboard_png).isNull()

    controller.start_export(
        canvas,
        replace(svg_output, target_path=svg_target),
        annotations=annotations,
    )
    qtbot.waitUntil(lambda: len(finished) == 3, timeout=5000)
    assert finished[-1][0].status == CommitStatus.COMMITTED
    parse_svg(svg_target.read_bytes(), canvas)
    _assert_independent_svg(svg_target.read_bytes(), canvas)
    assert not list(tmp_path.glob(".*.tmp"))
    controller.shutdown()


@pytest.mark.parametrize("format", [OutputFormat.PNG, OutputFormat.SVG, "clipboard"])
@pytest.mark.parametrize("operation", ["cancel", "refresh", "close"])
def test_all_output_paths_reject_late_results_after_invalidation(
    qtbot, tmp_path, monkeypatch, format, operation
) -> None:
    snapshot = make_export_snapshot()
    refreshed = make_export_snapshot(revision=2)
    source = QWidget()
    controller = _new_controller()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(
            lambda _source, *, revision, capture_reason: (
                snapshot if revision == 1 else refreshed
            )
        ),
    )
    controller.capture(source)
    entered = threading.Event()
    release = threading.Event()
    _RELEASES.append(release)
    action = ExportAction.CLIPBOARD if format == "clipboard" else ExportAction.FILE
    output_format = OutputFormat.PNG if format == "clipboard" else format
    target = tmp_path / (
        "Demo.png" if output_format == OutputFormat.PNG else "Demo.svg"
    )
    target.write_bytes(b"old-target")
    output = OutputSpec(
        output_format,
        action,
        dpi=96.0,
        target_path=None if action == ExportAction.CLIPBOARD else target,
    )
    if action == ExportAction.CLIPBOARD:
        previous = QMimeData()
        previous.setData("image/png", b"previous-image")

        class FakeClipboard:
            def setMimeData(self, mime: QMimeData) -> None:
                nonlocal previous
                previous = mime

        monkeypatch.setattr(
            QApplication.instance(), "clipboard", lambda: FakeClipboard()
        )
        real_encode = export_worker.ExportWorker._encode_png

        def blocked_encode(worker, request):
            entered.set()
            assert release.wait(5.0)
            return real_encode(worker, request)

        monkeypatch.setattr(export_worker.ExportWorker, "_encode_png", blocked_encode)
    else:
        real_write = export_worker.write_temp_bytes

        def blocked_write(path, data):
            entered.set()
            assert release.wait(5.0)
            return real_write(path, data)

        monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)

    finished = []
    cleaned = []
    controller.task_finished.connect(finished.append)
    controller.task_cleaned.connect(cleaned.append)
    controller.start_export(_canvas(), output)
    assert entered.wait(2.0)
    if operation == "cancel":
        controller.cancel()
    elif operation == "refresh":
        assert controller.refresh().revision == 2
    else:
        controller.close()
    qtbot.waitUntil(lambda: bool(finished), timeout=1000)
    assert finished[-1][0].status == CommitStatus.CANCELLED
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    qtbot.waitUntil(lambda: not controller.busy, timeout=1000)
    assert target.read_bytes() == b"old-target"
    assert not list(tmp_path.glob(".*.tmp"))
    if action == ExportAction.CLIPBOARD:
        assert bytes(previous.data("image/png")) == b"previous-image"
    if isValid(controller):
        controller.shutdown()


@pytest.mark.parametrize("format", [OutputFormat.PNG, OutputFormat.SVG, "clipboard"])
@pytest.mark.parametrize("operation", ["cancel", "refresh", "close"])
def test_invalidation_after_worker_success_before_gui_commit_is_terminal_once(
    qtbot, tmp_path, monkeypatch, format, operation
) -> None:
    snapshot = make_export_snapshot()
    source = QWidget()
    controller = _new_controller()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(
            lambda _source, *, revision, capture_reason: (
                snapshot if revision == 1 else make_export_snapshot(revision=2)
            )
        ),
    )
    controller.capture(source)
    action = ExportAction.CLIPBOARD if format == "clipboard" else ExportAction.FILE
    output_format = OutputFormat.PNG if format == "clipboard" else format
    target = tmp_path / (
        "Demo.png" if output_format == OutputFormat.PNG else "Demo.svg"
    )
    target.write_bytes(b"old-target")
    output = OutputSpec(
        output_format,
        action,
        dpi=96.0,
        target_path=None if action == ExportAction.CLIPBOARD else target,
    )
    previous = QMimeData()
    previous.setData("image/png", b"previous-image")

    class FakeClipboard:
        def setMimeData(self, mime: QMimeData) -> None:
            nonlocal previous
            previous = mime

    monkeypatch.setattr(QApplication.instance(), "clipboard", lambda: FakeClipboard())
    prepared = threading.Event()
    real_run = export_worker.ExportWorker.run

    def completed_run(worker, request):
        real_run(worker, request)
        prepared.set()

    monkeypatch.setattr(export_worker.ExportWorker, "run", completed_run)
    finished = []
    cleaned = []
    controller.task_finished.connect(finished.append)
    controller.task_cleaned.connect(cleaned.append)
    controller.start_export(_canvas(), output)
    # 主线程不处理事件，确保成功结果只排在 GUI 队列中、尚未提交。
    assert prepared.wait(2.0)
    if operation == "cancel":
        controller.cancel()
    elif operation == "refresh":
        assert controller.refresh().revision == 2
    else:
        controller.close()
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=1000)
    qtbot.waitUntil(lambda: len(cleaned) == 1, timeout=1000)
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    assert bytes(previous.data("image/png")) == b"previous-image"
    assert not list(tmp_path.glob(".*.tmp"))
