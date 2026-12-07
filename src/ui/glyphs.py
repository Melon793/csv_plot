"""共享字形库：24×24 逻辑栅格上的矢量字形。

描边统一 1.7 栅格单位（RoundCap / RoundJoin）；绘制时按目标尺寸等比缩放，
16px 下有效描边约 1.13px（偏细时可用 min_stroke 抬到 1.2px 保底）。

字形来源：
- fit / undo / redo：导出工作台 ribbon.py 的 _paint_icon（只搬不改）；
- template / grid / cursor / mark / yaxis：设计稿 GLYPHS 字典。

cursor 的交点小方块、mark 的竖向阴影带按设计稿自带实心填充。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen

#: 字形逻辑栅格边长（所有坐标都写在这个 24×24 空间里）
GLYPH_GRID = 24.0
#: 24 栅格下的描边宽
GLYPH_STROKE_WIDTH = 1.7
#: 小尺寸下的描边保底值（16px 时等比缩放只有 1.13px）
GLYPH_MIN_STROKE_WIDTH = 1.2

#: 各字形在 24 栅格里的实心块：(矩形, 不透明度 0-255)
SOLID_BLOCKS: dict[str, tuple[QRectF, int]] = {
    # cursor：曲线与竖线的交点小方块
    "cursor": (QRectF(10.5, 10.5, 3.0, 3.0), 255),
    # mark：两条虚线之间的竖向阴影带（设计稿 fill-opacity 0.2）
    "mark": (QRectF(9.0, 5.5, 6.0, 13.0), 51),
}

#: 本库提供的全部字形
GLYPH_KINDS = (
    "template",
    "grid",
    "cursor",
    "mark",
    "yaxis",
    "fit",
    "undo",
    "redo",
)


def device_stroke_width(size: float, min_stroke: float = 0.0) -> float:
    """目标尺寸下的有效描边宽（设备像素）。

    size=24 时为 1.7；size=16 时等比缩放到 1.13（偏细）；
    给 min_stroke>0 时以其为下限（如 16px 抬到 1.2px）。
    """
    scaled = GLYPH_STROKE_WIDTH * float(size) / GLYPH_GRID
    if min_stroke and min_stroke > scaled:
        return float(min_stroke)
    return scaled


def draw_glyph(
    painter: QPainter,
    kind: str,
    color: QColor,
    size: float = GLYPH_GRID,
    *,
    min_stroke: float = 0.0,
) -> None:
    """在 painter 当前原点处绘制 size×size 的字形。

    坐标全部写在 24×24 栅格里，绘制时整体等比缩放；不改动 painter 的笔刷设置
    以外的外部状态（save/restore 成对）。
    """
    if kind not in GLYPH_KINDS:
        raise ValueError(f"未知字形：{kind}")

    scale = float(size) / GLYPH_GRID
    painter.save()
    painter.scale(scale, scale)
    local_stroke = device_stroke_width(size, min_stroke) / scale
    pen = QPen(
        QColor(color),
        local_stroke,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "template":
        painter.drawRoundedRect(QRectF(3.5, 4.5, 17.0, 15.0), 1.0, 1.0)
        painter.drawLine(QPointF(3.5, 9.0), QPointF(20.5, 9.0))
        painter.drawLine(QPointF(7.5, 9.0), QPointF(7.5, 19.5))
    elif kind == "grid":
        painter.drawRoundedRect(QRectF(3.5, 5.5, 17.0, 13.0), 1.0, 1.0)
        painter.drawLine(QPointF(12.0, 5.5), QPointF(12.0, 18.5))
        painter.drawLine(QPointF(3.5, 12.0), QPointF(20.5, 12.0))
    elif kind == "cursor":
        path = QPainterPath(QPointF(3.0, 16.5))
        path.cubicTo(QPointF(7.0, 15.8), QPointF(9.6, 12.8), QPointF(12.0, 12.0))
        path.cubicTo(QPointF(14.4, 11.2), QPointF(17.2, 9.8), QPointF(21.0, 8.8))
        painter.drawPath(path)
        painter.drawLine(QPointF(12.0, 3.0), QPointF(12.0, 21.0))
    elif kind == "mark":
        painter.drawRoundedRect(QRectF(3.5, 5.5, 17.0, 13.0), 1.0, 1.0)
        dashed = QPen(pen)
        dashed.setDashPattern([2.6, 2.2])
        painter.setPen(dashed)
        painter.drawLine(QPointF(9.0, 5.5), QPointF(9.0, 18.5))
        painter.drawLine(QPointF(15.0, 5.5), QPointF(15.0, 18.5))
    elif kind == "yaxis":
        painter.drawLine(QPointF(12.0, 4.6), QPointF(12.0, 19.4))
        painter.drawPolyline(
            [QPointF(9.4, 9.4), QPointF(12.0, 6.4), QPointF(14.6, 9.4)]
        )
        painter.drawPolyline(
            [QPointF(9.4, 14.6), QPointF(12.0, 17.6), QPointF(14.6, 14.6)]
        )
        painter.drawLine(QPointF(8.0, 3.2), QPointF(16.0, 3.2))
        painter.drawLine(QPointF(8.0, 20.8), QPointF(16.0, 20.8))
    elif kind == "fit":
        for points in (
            [QPointF(3.0, 9.0), QPointF(3.0, 3.0), QPointF(9.0, 3.0)],
            [QPointF(15.0, 3.0), QPointF(21.0, 3.0), QPointF(21.0, 9.0)],
            [QPointF(21.0, 15.0), QPointF(21.0, 21.0), QPointF(15.0, 21.0)],
            [QPointF(9.0, 21.0), QPointF(3.0, 21.0), QPointF(3.0, 15.0)],
        ):
            painter.drawPolyline(points)
    elif kind == "undo":
        painter.drawPolyline(
            [QPointF(9.0, 14.0), QPointF(4.0, 9.0), QPointF(9.0, 4.0)]
        )
        path = QPainterPath(QPointF(4.0, 9.0))
        path.lineTo(14.0, 9.0)
        path.quadTo(20.0, 9.0, 20.0, 14.0)
        path.lineTo(20.0, 17.0)
        painter.drawPath(path)
    elif kind == "redo":
        painter.drawPolyline(
            [QPointF(15.0, 14.0), QPointF(20.0, 9.0), QPointF(15.0, 4.0)]
        )
        path = QPainterPath(QPointF(20.0, 9.0))
        path.lineTo(10.0, 9.0)
        path.quadTo(4.0, 9.0, 4.0, 14.0)
        path.lineTo(4.0, 17.0)
        painter.drawPath(path)

    block = SOLID_BLOCKS.get(kind)
    if block is not None:
        rect, alpha = block
        fill = QColor(color)
        fill.setAlpha(alpha)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 1.0, 1.0)

    painter.restore()
