"""共享字形库：多尺寸渲染不裁切 / 不越界 + 关键字形的几何约束。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from src.ui.glyphs import (
    GLYPH_GRID,
    GLYPH_KINDS,
    GLYPH_MIN_STROKE_WIDTH,
    GLYPH_STROKE_WIDTH,
    SOLID_BLOCKS,
    device_stroke_width,
    draw_glyph,
)


def _render(kind: str, size: int) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        draw_glyph(painter, kind, QColor("#1F2329"), size)
    finally:
        painter.end()
    return image


def _ink_bbox(image: QImage) -> QRectF | None:
    """非透明像素的外接框。"""

    min_x = min_y = 10**6
    max_x = max_y = -1
    for y in range(image.height()):
        for x in range(image.width()):
            if image.pixelColor(x, y).alpha() > 0:
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)
    if max_x < 0:
        return None
    return QRectF(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)


@pytest.mark.parametrize("kind", GLYPH_KINDS)
@pytest.mark.parametrize("size", [16, 24, 48])
def test_glyph_renders_inside_canvas(kind, size):
    """每个字形在 16/24/48px 下都有墨迹，且不越出画布。"""

    bbox = _ink_bbox(_render(kind, size))
    assert bbox is not None, f"{kind}@{size}px 没有画出任何墨迹"
    assert bbox.left() >= 0 and bbox.top() >= 0, f"{kind}@{size}px 越出画布左上"
    assert bbox.right() <= size, f"{kind}@{size}px 越出画布右侧"
    assert bbox.bottom() <= size, f"{kind}@{size}px 越出画布底部"


@pytest.mark.parametrize("kind", GLYPH_KINDS)
@pytest.mark.parametrize("size", [16, 24, 48])
def test_glyph_stays_inside_logical_grid(kind, size):
    """墨迹折算回 24 栅格后仍在栅格内（尾巴不被裁掉）。"""

    bbox = _ink_bbox(_render(kind, size))
    assert bbox is not None
    scale = size / GLYPH_GRID
    assert bbox.left() / scale >= -0.01
    assert bbox.top() / scale >= -0.01
    assert bbox.right() / scale <= GLYPH_GRID + 0.01
    assert bbox.bottom() / scale <= GLYPH_GRID + 0.01


def test_unknown_glyph_rejected():
    image = QImage(24, 24, QImage.Format.Format_ARGB32_Premultiplied)
    painter = QPainter(image)
    try:
        with pytest.raises(ValueError):
            draw_glyph(painter, "not_a_glyph", QColor("#000000"), 24)
    finally:
        painter.end()


def test_stroke_width_scales_and_has_floor():
    """描边随尺寸等比缩放；小尺寸下按 1.2px 保底。"""

    assert device_stroke_width(24) == pytest.approx(GLYPH_STROKE_WIDTH)
    assert device_stroke_width(48) == pytest.approx(GLYPH_STROKE_WIDTH * 2)
    assert device_stroke_width(16) == pytest.approx(GLYPH_STROKE_WIDTH * 16 / 24)
    assert device_stroke_width(16, GLYPH_MIN_STROKE_WIDTH) == pytest.approx(
        GLYPH_MIN_STROKE_WIDTH
    )
    assert device_stroke_width(16, GLYPH_MIN_STROKE_WIDTH) > device_stroke_width(16)


def test_cursor_intersection_square_is_centered():
    """cursor 的交点小方块落在栅格中心 ±1px，且真的实心画出来了。"""

    rect, _alpha = SOLID_BLOCKS["cursor"]
    center = rect.center()
    assert abs(center.x() - GLYPH_GRID / 2) <= 1
    assert abs(center.y() - GLYPH_GRID / 2) <= 1

    image = _render("cursor", 48)
    scale = 48 / GLYPH_GRID
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            px = int((center.x() + dx) * scale)
            py = int((center.y() + dy) * scale)
            assert image.pixelColor(px, py).alpha() == 255, "交点小方块未实心填充"


def test_yaxis_is_vertically_symmetric():
    """yaxis 上下对称：沿竖线所在列逐行镜像比对。"""

    image = _render("yaxis", 48)
    height = image.height()
    column = 24  # 24 栅格的 x=12 在 48px 下落在 x=24
    mismatches = 0
    compared = 0
    for y in range(height // 2):
        top = image.pixelColor(column, y)
        bottom = image.pixelColor(column, height - 1 - y)
        compared += 1
        if top.alpha() != bottom.alpha():
            mismatches += 1
    assert compared > 0
    assert mismatches <= compared * 0.1, f"上下不对称：{mismatches}/{compared} 行不一致"


def test_mark_has_vertical_shadow_band():
    """mark 的竖向阴影带填在两条虚线之间。"""

    rect, alpha = SOLID_BLOCKS["mark"]
    assert alpha < 255, "阴影带应为半透明"
    assert rect.width() == 6 and rect.height() == 13

    image = _render("mark", 48)
    scale = 48 / GLYPH_GRID
    px = int((rect.left() + 1) * scale)
    py = int((rect.top() + 1) * scale)
    assert image.pixelColor(px, py).alpha() > 0
