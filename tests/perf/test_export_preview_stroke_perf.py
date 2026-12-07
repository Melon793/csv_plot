"""导出预览快速描边的性能护栏（默认跳过，RUN_PERF=1 时执行）。"""

from __future__ import annotations

import os
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QTransform

from src.ui.export.snapshot_scene import _SnapshotCurveItem

pytestmark = [
    pytest.mark.usefixtures("qapp"),
    pytest.mark.skipif(
        os.environ.get("RUN_PERF") != "1",
        reason="性能护栏默认跳过；设置 RUN_PERF=1 后执行",
    ),
]

# 约 1.1 万点、竖向步长 28px：与全量视图快照的密集锯齿同量级。
_POINTS = 11_350
_IMAGE_SIZE = (1200, 700)
_TRANSFORM = QTransform.fromScale(_IMAGE_SIZE[0] / _POINTS, 1.0)


def _dense_item(*, offset: float = 0.0, width_px: float = 1.8) -> _SnapshotCurveItem:
    x = np.arange(_POINTS, dtype=np.float64)
    y = 50.0 + offset + np.where(np.arange(_POINTS) % 2 == 0, -14.0, 14.0)
    item = _SnapshotCurveItem()
    item.setData(
        x,
        y,
        pen=QPen(QColor("#1f77b4"), 1.0, Qt.PenStyle.SolidLine),
        connect="all",
    )
    item.preview_width_px = width_px
    return item


def _image() -> QImage:
    image = QImage(_IMAGE_SIZE[0], _IMAGE_SIZE[1], QImage.Format.Format_ARGB32)
    image.fill(QColor("#ffffff"))
    return image


def _legacy_precise_paint(item: _SnapshotCurveItem, painter: QPainter) -> None:
    """改动前的精确档实现，作为同一场景的性能基线。"""

    pen = item.opts.get("pen")
    transform = painter.worldTransform()
    painter.save()
    try:
        painter.setTransform(QTransform())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(pen)
        pen.setCosmetic(False)
        pen.setWidthF(item.preview_width_px)
        painter.setPen(pen)
        painter.drawPath(transform.map(item.getPath()))
    finally:
        painter.restore()


def _paint_fast(item: _SnapshotCurveItem, image: QImage) -> None:
    painter = QPainter(image)
    try:
        painter.setTransform(_TRANSFORM)
        item.paint(painter, None)
    finally:
        painter.end()


def _paint_precise(item: _SnapshotCurveItem, image: QImage) -> None:
    painter = QPainter(image)
    try:
        painter.setTransform(_TRANSFORM)
        _legacy_precise_paint(item, painter)
    finally:
        painter.end()


def _bench(paint, item: _SnapshotCurveItem, frames: int = 3) -> float:
    image = _image()
    paint(item, image)  # 预热：同时让首次绘制完成档位判定
    start = time.perf_counter()
    for _ in range(frames):
        paint(item, image)
    return (time.perf_counter() - start) / frames * 1000.0


@pytest.mark.parametrize(
    ("width_px", "pixel_dpr"),
    [(1.8, 1.0), (12.5, 2.0)],
)
def test_fast_stroke_beats_precise_baseline(width_px, pixel_dpr) -> None:
    item = _dense_item(width_px=width_px)
    item.preview_pixel_dpr = pixel_dpr
    fast_ms = _bench(_paint_fast, item)
    assert item._preview_fast is True
    precise_ms = _bench(_paint_precise, item)

    # 相对断言与机器速度无关；绝对护栏防止整体退化。
    assert fast_ms < precise_ms / 5.0
    assert fast_ms < 100.0


def test_four_dense_curves_stay_within_frame_budget() -> None:
    items = [_dense_item(offset=i * 6.0) for i in range(4)]
    image = _image()
    for item in items:
        _paint_fast(item, image)
        assert item._preview_fast is True

    start = time.perf_counter()
    for item in items:
        _paint_fast(item, image)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms < 300.0
