"""导出预览曲线描边：档位选择、设备列再抽样与精确档回归。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QTransform

from src.core.export_math import MM_PER_INCH
from src.core.export_models import (
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import (
    _PREVIEW_FAST_STROKE_WORKLOAD,
    _PREVIEW_PRECISE_STROKE_WORKLOAD,
    _preview_pen,
    _SnapshotCurveItem,
    SnapshotScene,
)
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


def _make_item(
    x,
    y,
    *,
    width_px: float = 1.8,
    pen: QPen | None = None,
    connect: str = "all",
) -> _SnapshotCurveItem:
    item = _SnapshotCurveItem()
    base = (
        QPen(QColor("#1f77b4"), 1.0, Qt.PenStyle.SolidLine) if pen is None else pen
    )
    item.setData(x, y, pen=base, connect=connect)
    item.preview_width_px = width_px
    return item


def _dense_zigzag(n: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(n, dtype=np.float64)
    y = np.where(np.arange(n) % 2 == 0, 0.0, 100.0)
    return x, y


def _render(item, transform: QTransform, size=(240, 200)) -> QImage:
    image = QImage(size[0], size[1], QImage.Format.Format_ARGB32)
    image.fill(QColor("#ffffff"))
    painter = QPainter(image)
    try:
        painter.setTransform(transform)
        item.paint(painter, None)
    finally:
        painter.end()
    return image


def _legacy_precise_paint(item, painter: QPainter, transform: QTransform) -> None:
    """改动前的精确档实现，作为像素回归基线（改精确档逻辑时须同步修改）。"""

    pen = item.opts.get("pen")
    painter.save()
    try:
        painter.setTransform(QTransform())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(pen)
        pen.setCosmetic(False)
        pen.setWidthF(item.preview_width_px)
        if item.preview_dash_pattern:
            pen.setDashPattern(list(item.preview_dash_pattern))
        painter.setPen(pen)
        painter.drawPath(transform.map(item.getPath()))
    finally:
        painter.restore()


def _render_legacy(item, transform: QTransform, size=(240, 200)) -> QImage:
    image = QImage(size[0], size[1], QImage.Format.Format_ARGB32)
    image.fill(QColor("#ffffff"))
    painter = QPainter(image)
    try:
        painter.setTransform(transform)
        _legacy_precise_paint(item, painter, transform)
    finally:
        painter.end()
    return image


def _image_bytes(image: QImage) -> bytes:
    return image.convertToFormat(QImage.Format.Format_ARGB32).bits().tobytes()


def _ink_mask(image: QImage) -> np.ndarray:
    """白底图像上的非背景像素掩码（用于快速档/精确档形状对比）。"""

    rgb = image.convertToFormat(QImage.Format.Format_ARGB32)
    data = np.frombuffer(rgb.constBits(), dtype=np.uint8)
    data = data.reshape(rgb.height(), rgb.bytesPerLine() // 4, 4)
    return np.any(data[:, : rgb.width(), :3] != 255, axis=2)


# ---------------------------------------------------------------------------
# workload 档位
# ---------------------------------------------------------------------------


def test_workload_flags_dense_zigzag_as_fast() -> None:
    item = _make_item(*_dense_zigzag())
    workload = item._preview_workload(QTransform())
    assert workload > _PREVIEW_FAST_STROKE_WORKLOAD


def test_workload_keeps_sparse_smooth_curve_precise() -> None:
    x = np.linspace(0.0, 100.0, 60)
    y = 50.0 + np.sin(x) * 0.1
    item = _make_item(x, y)
    assert item._preview_workload(QTransform()) < _PREVIEW_PRECISE_STROKE_WORKLOAD


@pytest.mark.parametrize(
    "x, y",
    [
        (np.array([]), np.array([])),
        (np.array([1.0]), np.array([1.0])),
        (np.arange(10.0), np.full(10, np.nan)),
    ],
)
def test_workload_is_zero_for_empty_or_all_nan(x, y) -> None:
    assert _make_item(x, y)._preview_workload(QTransform()) == 0.0


def test_workload_uses_rotated_y_axis_scale() -> None:
    x, y = _dense_zigzag(200)
    item = _make_item(x, y)
    plain = item._preview_workload(QTransform())
    # 局部 y 轴行向量为 (m21, m22) = (3, 4)，长度 5。
    rotated = item._preview_workload(QTransform(0.0, 0.0, 3.0, 4.0, 0.0, 0.0))
    assert rotated == pytest.approx(plain * 5.0)


def test_workload_scales_with_pixel_dpr() -> None:
    x, y = _dense_zigzag(200)
    item = _make_item(x, y)
    plain = item._preview_workload(QTransform())
    item.preview_pixel_dpr = 2.0
    assert item._preview_workload(QTransform()) == pytest.approx(plain * 2.0)


# ---------------------------------------------------------------------------
# 设备列再抽样
# ---------------------------------------------------------------------------


def test_fast_segments_decimate_dense_noise() -> None:
    rng = np.random.default_rng(7)
    x = np.arange(4000, dtype=np.float64)
    y = rng.uniform(0.0, 100.0, 4000)
    item = _make_item(x, y)
    transform = QTransform.fromScale(0.2, 1.0)
    segments = item._fast_device_segments(transform)
    assert segments
    # 4000 点映射到约 800 个设备列，每列最多 2 个端点。
    assert len(segments) <= 2 * 801
    for segment in segments:
        assert -1.0 <= segment.x1() <= 802.0
        assert -1.0 <= segment.y1() <= 101.0


def test_fast_segments_accepts_descending_x() -> None:
    x = np.arange(4000, dtype=np.float64)[::-1]
    y = 50.0 + np.sin(x * 0.01) * 50.0
    item = _make_item(x, y)
    segments = item._fast_device_segments(QTransform.fromScale(0.2, 1.0))
    assert segments
    assert len(segments) <= 2 * 801
    for segment in segments:
        assert -1.0 <= segment.x1() <= 802.0
        assert -1.0 <= segment.y1() <= 101.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"connect": "pairs"},
        {"pen": QPen(QColor("#1f77b4"), 1.0, Qt.PenStyle.DashLine)},
        {"pen": QPen(QColor(31, 119, 180, 128))},
    ],
)
def test_fast_segments_rejects_ineligible_curves(overrides) -> None:
    x, y = _dense_zigzag(40)
    item = _make_item(x, y, **overrides)
    assert item._fast_device_segments(QTransform()) is None


def test_fast_segments_rejects_step_mode_and_custom_dash() -> None:
    x, y = _dense_zigzag(40)
    step = _make_item(x, y)
    step.opts["stepMode"] = "center"
    assert step._fast_device_segments(QTransform()) is None

    dashed = _make_item(x, y)
    dashed.preview_dash_pattern = (4.0, 2.0)
    assert dashed._fast_device_segments(QTransform()) is None


def test_fast_segments_rejects_non_monotonic_x() -> None:
    x = np.array([0.0, 2.0, 1.0, 3.0])
    y = np.array([0.0, 10.0, 20.0, 30.0])
    assert _make_item(x, y)._fast_device_segments(QTransform()) is None


def test_fast_segments_does_not_bridge_nan_gap() -> None:
    left = np.full(500, 5.0) + np.sin(np.arange(500) * 0.05)
    right = np.full(500, 95.0) + np.sin(np.arange(500) * 0.05)
    y = np.concatenate([left, [np.nan], right])
    x = np.arange(len(y), dtype=np.float64)
    item = _make_item(x, y)
    segments = item._fast_device_segments(QTransform())
    assert segments
    for segment in segments:
        low, high = sorted((segment.y1(), segment.y2()))
        # 缺口两侧的 y 区间相差 90，任何跨 gap 连线都会同时落在这两段之外。
        assert not (low < 50.0 < high)


def test_fast_segments_returns_none_when_all_points_are_nan() -> None:
    x = np.arange(20.0)
    y = np.full(20, np.nan)
    assert _make_item(x, y)._fast_device_segments(QTransform()) is None


# ---------------------------------------------------------------------------
# 画笔与渲染
# ---------------------------------------------------------------------------


def test_preview_pen_switches_cosmetic_width_and_dash() -> None:
    base = QPen(QColor("#1f77b4"))
    fast = _preview_pen(
        base, fast=True, width_px=12.5, pixel_dpr=2.0, dash_pattern=()
    )
    assert fast.isCosmetic()
    assert fast.widthF() == pytest.approx(25.0)

    precise = _preview_pen(
        base, fast=False, width_px=12.5, pixel_dpr=2.0, dash_pattern=(4.0, 2.0)
    )
    assert not precise.isCosmetic()
    assert precise.widthF() == pytest.approx(12.5)
    assert tuple(precise.dashPattern()) == pytest.approx((4.0, 2.0))


def test_dense_curve_renders_through_fast_segments() -> None:
    x, y = _dense_zigzag()
    item = _make_item(x, y)
    transform = QTransform.fromScale(0.1, 1.0)
    _render(item, transform)
    assert item._preview_fast is True
    assert item._fast_device_segments(transform)


def test_fast_rendering_matches_legacy_precise_shape() -> None:
    x, y = _dense_zigzag()
    item = _make_item(x, y)
    transform = QTransform.fromScale(0.1, 1.0)
    fast_mask = _ink_mask(_render(item, transform))
    assert item._preview_fast is True
    precise_mask = _ink_mask(_render_legacy(item, transform))
    union = np.logical_or(fast_mask, precise_mask).sum()
    assert union > 0
    iou = np.logical_and(fast_mask, precise_mask).sum() / union
    assert iou >= 0.8


def test_ineligible_dense_curve_falls_back_to_precise() -> None:
    x, y = _dense_zigzag()
    item = _make_item(x, y, pen=QPen(QColor(31, 119, 180, 128)))
    _render(item, QTransform.fromScale(0.1, 1.0))
    assert item._preview_fast is False


def test_sparse_curve_matches_legacy_precise_pixels() -> None:
    x = np.linspace(10.0, 230.0, 30)
    y = 100.0 + 40.0 * np.sin(x / 20.0)
    item = _make_item(x, y, width_px=2.0)
    transform = QTransform.fromScale(1.0, 1.0)
    rendered = _render(item, transform)
    assert item._preview_fast is False
    assert _image_bytes(rendered) == _image_bytes(
        _render_legacy(item, transform)
    )


# ---------------------------------------------------------------------------
# 导出隔离
# ---------------------------------------------------------------------------


def _dense_snapshot() -> tuple[object, CanvasSpec]:
    n = 4000
    x = np.arange(n, dtype=np.float64)
    y = np.where(np.arange(n) % 2 == 0, 40.0, 60.0)
    base = make_export_snapshot()
    plot = base.plots[0]
    curve = replace(plot.curves[0], x_data=x, y_data=y)
    snapshot = replace(
        base,
        plots=(
            replace(
                plot,
                curves=(curve,),
                x_range=(0.0, float(n - 1)),
                y_range=(40.0, 60.0),
            ),
        ),
    )
    canvas = CanvasSpec(
        size=Size2D(60.0, 40.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 60.0, 40.0),
        layout_mode=CanvasLayoutMode.STRETCH,
    )
    return snapshot, canvas


def test_fast_preview_does_not_change_export_output() -> None:
    snapshot, canvas = _dense_snapshot()
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=150.0)
    scale = 150.0 / MM_PER_INCH

    preview = SnapshotScene(snapshot, canvas)
    preview.prepare_preview_device(QTransform(), scale, pixel_dpr=1.0)
    item = preview.curve_items["curve-demo"].curve
    _render(item, QTransform.fromScale(0.1, 1.0))
    assert item._preview_fast is True
    preview.prepare_device(scale)
    preview_image = CanvasPainter(preview, canvas, output).render_png_image()
    assert preview_image is not None
    preview_png = _image_bytes(preview_image)

    fresh = SnapshotScene(snapshot, canvas)
    fresh.prepare_device(scale)
    fresh_image = CanvasPainter(fresh, canvas, output).render_png_image()
    assert fresh_image is not None
    fresh_png = _image_bytes(fresh_image)

    assert preview_png == fresh_png
    fresh_item = fresh.curve_items["curve-demo"].curve
    assert item.opts["pen"].widthF() == pytest.approx(
        fresh_item.opts["pen"].widthF()
    )
    assert np.array_equal(item.getData()[1], fresh_item.getData()[1])
