"""共享字形库：多尺寸渲染不裁切 / 不越界 + 关键字形的几何约束。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter

from src.ui import glyphs
from src.ui.glyphs import (
    ARRANGE_ARROW_ALPHA,
    FIT_CORNER_BOLD,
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


def _solid_ink(kind: str, size: int) -> int:
    """近乎不透明的像素数（描边主干，不含抗锯齿边缘）。"""

    image = _render(kind, size)
    return sum(
        1
        for y in range(size)
        for x in range(size)
        if image.pixelColor(x, y).alpha() >= 200
    )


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


def test_yaxis_has_bounds_and_solid_arrowheads():
    """yaxis：上下两条界横条 + 左上/右下两个实心箭头。"""

    image = _render("yaxis", 48)
    scale = 48 / GLYPH_GRID

    def ink(x_grid: float, y_grid: float) -> int:
        return image.pixelColor(int(x_grid * scale), int(y_grid * scale)).alpha()

    assert ink(12.0, 3.2) > 0, "上界横条缺失"
    assert ink(12.0, 20.8) > 0, "下界横条缺失"
    assert ink(7.0, 8.0) == 255, "左上箭头未实心填充"
    assert ink(17.0, 16.0) == 255, "右下箭头未实心填充"


def test_yaxis_arrowheads_are_staggered():
    """左上重、右下重：两个箭头左右错开，而不是对称对置。"""

    image = _render("yaxis", 48)
    scale = 48 / GLYPH_GRID

    def region_ink(x0: float, x1: float, y0: float, y1: float) -> int:
        count = 0
        for y in range(int(y0 * scale), int(y1 * scale)):
            for x in range(int(x0 * scale), int(x1 * scale)):
                if image.pixelColor(x, y).alpha() > 0:
                    count += 1
        return count

    left_top = region_ink(3.0, 11.0, 4.0, 11.0)
    right_top = region_ink(13.0, 21.0, 4.0, 11.0)
    right_bottom = region_ink(13.0, 21.0, 13.0, 20.0)
    left_bottom = region_ink(3.0, 11.0, 13.0, 20.0)
    assert left_top > right_top, "上半区应以左上箭头为主"
    assert right_bottom > left_bottom, "下半区应以右下箭头为主"


def test_yaxis_is_rotationally_symmetric():
    """yaxis 绕栅格中心 180° 旋转对称（错开构图的对称形式）。"""

    image = _render("yaxis", 48)
    size = image.width()
    mismatches = 0
    compared = 0
    for y in range(size):
        for x in range(size):
            a = image.pixelColor(x, y).alpha()
            b = image.pixelColor(size - 1 - x, size - 1 - y).alpha()
            compared += 1
            if abs(a - b) > 24:
                mismatches += 1
    assert compared > 0
    assert mismatches <= compared * 0.02, f"旋转不对称：{mismatches}/{compared} 像素不一致"


def test_arrange_marks_are_solid_top_left_and_hollow_bottom_right():
    """arrange：左上标记实心、右下标记空心（描边不填）。"""

    image = _render("arrange", 48)
    scale = 48 / GLYPH_GRID

    def ink(x_grid: float, y_grid: float) -> int:
        return image.pixelColor(int(x_grid * scale), int(y_grid * scale)).alpha()

    assert ink(5.0, 5.0) == 255, "左上标记未实心填充"
    assert ink(19.0, 19.0) == 0, "右下标记应是空心（中心无墨迹）"
    assert ink(16.4, 19.0) > 0, "右下标记缺描边"


def test_arrange_arcs_are_centrally_symmetric():
    """arrange 的两条弧 180° 旋转对称（两个标记一实一空，单独断言）。"""

    image = _render("arrange", 48)
    size = image.width()
    # 两个方块标记各占一块，旋转后互为对方；它们一实一空，不参与比对。
    excluded = ((3, 17), (30, 46))
    mismatches = 0
    compared = 0
    for y in range(size):
        for x in range(size):
            if any(lo <= x <= hi and lo <= y <= hi for lo, hi in excluded):
                continue
            a = image.pixelColor(x, y).alpha()
            b = image.pixelColor(size - 1 - x, size - 1 - y).alpha()
            compared += 1
            if abs(a - b) > 24:
                mismatches += 1
    assert compared > 1000
    assert mismatches <= compared * 0.02, f"弧不中心对称：{mismatches}/{compared} 像素不一致"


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


def test_arrange_arrow_is_dimmed_but_not_invisible(monkeypatch):
    """arrange 的端点箭头是装饰：比实心方块淡，但不能淡到看不见。"""

    assert ARRANGE_ARROW_ALPHA < 255, "装饰箭头应减淡"
    assert ARRANGE_ARROW_ALPHA >= 100, "减淡过头箭头会看不清"

    dimmed = _solid_ink("arrange", 48)
    monkeypatch.setattr(glyphs, "ARRANGE_ARROW_ALPHA", 255)
    full = _solid_ink("arrange", 48)
    assert dimmed < full, "箭头减淡未落到像素上"


def test_fit_corners_are_bolded(monkeypatch):
    """fit 是纯细线字形：四角加粗一档，重量才追得上同栏的实心字形。"""

    assert FIT_CORNER_BOLD > 1.0, "fit 四角应比通用描边粗"

    bolded = _solid_ink("fit", 48)
    monkeypatch.setattr(glyphs, "FIT_CORNER_BOLD", 1.0)
    thin = _solid_ink("fit", 48)
    assert bolded > thin, "四角加粗未落到像素上"


def test_export_glyph_is_upward_share_arrow():
    """export：开口向上的托盘 + 竖杆 + 箭头两翼（分享式向上箭头）。"""

    assert "export" in GLYPH_KINDS
    image = _render("export", 48)
    bbox = _ink_bbox(image)
    assert bbox is not None, "export 字形渲染为空"
    scale = 48 / GLYPH_GRID

    def alpha(x_grid: float, y_grid: float) -> int:
        return image.pixelColor(int(x_grid * scale), int(y_grid * scale)).alpha()

    # 竖杆顶到箭头尖端（最高墨迹行 ≈ 栅格 y=4），托盘底边是整体最低点。
    assert bbox.top() / scale <= 4.5, "箭头尖端缺失"
    assert bbox.bottom() / scale >= 19.5, "托盘底边缺失"
    assert alpha(12.0, 6.0) > 0, "竖杆缺失"
    assert alpha(6.0, 16.0) > 0, "托盘左边缺失"
    assert alpha(18.0, 16.0) > 0, "托盘右边缺失"
    # 盒口敞开：托盘两侧顶端之间没有横梁（区别于向下箭头托盘字形）。
    assert alpha(9.0, 12.0) == 0, "托盘口应为开口"
    assert alpha(15.0, 12.0) == 0, "托盘口应为开口"


def test_export_ribbon_glyphs_registered_in_shared_table():
    """导出工作台使用的全部 12 种字形必须统一注册在 GLYPH_KINDS。"""

    export_kinds = {
        "refresh",
        "fit",
        "actual",
        "checker",
        "export",
        "copy",
        "canvas",
        "textsize",
        "chevron",
        "zoom",
        "minus",
        "plus",
    }
    missing = export_kinds - set(GLYPH_KINDS)
    assert not missing, f"导出栏字形未收拢进 GLYPH_KINDS：{sorted(missing)}"
