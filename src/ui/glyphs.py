"""共享字形库：24×24 逻辑栅格上的矢量字形。

描边统一 1.55 栅格单位（RoundCap / RoundJoin）；绘制时按目标尺寸等比缩放，
20px 下有效描边约 1.29px（偏细时可用 min_stroke 抬到 1.3px 保底）。
重量口径：语义主体保持满不透明度，装饰件单独调重——yaxis 的箭头杆加粗、
arrange 的端点箭头减淡（ARRANGE_ARROW_ALPHA）、fit 的四角加粗
（FIT_CORNER_BOLD）。这样同一栏里 7 枚字形的黑度才拉得平。

字形来源：
- fit / undo / redo：导出工作台 ribbon.py 的 _paint_icon（只搬不改）；
- refresh / actual / checker / copy / canvas / textsize / chevron / zoom / minus / plus：
  自导出工作台 ribbon.py 收拢，全仓统一走本库（export 统一分享式向上箭头，
  fit 统一 DPR 保底加粗四角版）；
- template / grid / cursor / mark：设计稿 GLYPHS 字典；
- yaxis：上下界横条 + 左右错开的双向箭头（细横条托底，实心箭头为主）；
- arrange：左上实心方块 + 右下空心方块 + 一对 180° 对称的 S 弧箭头。

cursor 的交点小方块、mark 的竖向阴影带按设计稿自带实心填充。
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF

#: 字形逻辑栅格边长（所有坐标都写在这个 24×24 空间里）
GLYPH_GRID = 24.0
#: 24 栅格下的描边宽
#: 1.55（原 1.7）：顶栏图标原为 1.5px，而 13px 像素制汉字的笔画厚实测
#: 中位数为 1.0px（11 枚标签字形实测），图标比文字重 50%，整条顶栏读成「墨太重」。
#: 20px 下等比缩放为 1.2917px，与标签笔画齐平。
#: 实测覆盖：dpr=2 竖笔主干仍是满像素 255、两侧边缘由 218 降到 164（不虚）；
#: dpr=1 现场机（Windows 96 DPI）竖笔仍落 2 个物理像素、覆盖 168/255，不发虚。
#: 故 BAR_MIN_STROKE_WIDTH 同步下调到 1.3，避免 1x 屏笔画过淡。
GLYPH_STROKE_WIDTH = 1.55
#: 小尺寸下的描边保底值（16px 时等比缩放只有 1.13px）
GLYPH_MIN_STROKE_WIDTH = 1.2
#: yaxis 箭头杆的栅格宽度（比通用描边粗，实心箭头才是主体）
#: 2.0（原 2.4）：「调Y」箭头杆原为 2.118px，是同栏其余字形（1.5px）的 1.4 倍，
#: 粗细落差最扎眼；降到 2.0 后与「全览」四角同档，同栏粗细拉平。
YAXIS_SHAFT_WIDTH = 2.0

#: arrange 的 S 弧（贝塞尔四控制点，栅格坐标）：
#: 起点正好落在左上实心方块的下沿（不穿进方块，否则描边会在空心方块里鼓出
#: 一个凸角）→ 贴左边缘鼓出 → 转回右下 → 终点箭头顺着曲线朝右下。
#: 第二条弧由这条绕栅格中心 180° 旋转得到，中心对称由构造保证。
ARRANGE_ARC = (
    (4.8, 7.6),
    (2.4, 12.8),
    (5.2, 17.8),
    (11.0, 18.8),
)
#: arrange 两条弧的端点箭头（长、半宽，栅格单位）
ARRANGE_ARROW_LENGTH = 3.4
ARRANGE_ARROW_HALF = 2.0
#: arrange 两个方块标记的边长
ARRANGE_MARK_SIZE = 5.4
#: arrange 右下空心方块中心（= 左上实心方块绕中心旋转 180°）
ARRANGE_HOLLOW_CENTER = (19.0, 19.0)
#: arrange 装饰箭头的额外衰减（0-255）：箭头只是方向提示，实心方块才是
#: 语义主体；箭头不衰减时「重排」字形比同栏其它字形明显更黑。
ARRANGE_ARROW_ALPHA = 115
#: fit 四角（纯细线字形）相对通用描边的加粗倍率：四角不加粗时「缩放」
#: 比同栏的实心字形明显更淡。
#: 1.20（原 1.35）：通用描边整体下调后，四角 1.35 倍的加粗幅度相对过重，
#: 「全览」实测 2.025px；降到 1.20 后与其余字形同族。
FIT_CORNER_BOLD = 1.20
#: collapse / expand 双 chevron 的笔画倍率：chevron 是纯细线字形，
#: 不加粗时墨量 126，比同栏 undo/redo（178）明显淡；加粗后 178，与 undo/redo 同量。
CHEVRON_STROKE_BOLD = 1.30
#: help 问号的笔画倍率：问号笔画天然少，加粗到 1.35 后墨量 162，与 undo/redo 同族。
HELP_STROKE_BOLD = 1.35

#: 各字形在 24 栅格里的实心块：(矩形, 不透明度 0-255)
SOLID_BLOCKS: dict[str, tuple[QRectF, int]] = {
    # cursor：曲线与竖线的交点小方块
    "cursor": (QRectF(10.5, 10.5, 3.0, 3.0), 255),
    # mark：两条虚线之间的竖向阴影带（设计稿 fill-opacity 0.2）
    "mark": (QRectF(9.0, 5.5, 6.0, 13.0), 51),
    # arrange：左上实心方块（右下那个是空心描边，随字形本体画）
    "arrange": (QRectF(2.3, 2.3, 5.4, 5.4), 255),
    # help：问号下方的实心点（钩身是描边，点走实心才不显断）
    "help": (QRectF(10.2, 16.8, 3.6, 3.6), 255),
}

#: 本库提供的全部字形
GLYPH_KINDS = (
    "template",
    "grid",
    "cursor",
    "mark",
    "yaxis",
    "arrange",
    "fit",
    "undo",
    "redo",
    "export",
    "newwin",
    "help",
    "collapse",
    "expand",
    "refresh",
    "actual",
    "checker",
    "copy",
    "canvas",
    "textsize",
    "chevron",
    "zoom",
    "minus",
    "plus",
)


def _arrange_rot(point: QPointF) -> QPointF:
    """绕栅格中心（GLYPH_GRID / 2）180° 旋转。"""

    return QPointF(GLYPH_GRID - point.x(), GLYPH_GRID - point.y())


def _solid_arrow_head(
    painter: QPainter,
    color: QColor,
    tip: QPointF,
    dx: float,
    dy: float,
    alpha: int = 255,
) -> None:
    """实心三角箭头尖（沿给定方向）。

    ``alpha`` 小于 255 时按比例衰减不透明度：用于把装饰性箭头压到
    语义主体之下，避免同一字形里两种重量打架。
    """

    angle = math.atan2(dy, dx)
    base_x = tip.x() - ARRANGE_ARROW_LENGTH * math.cos(angle)
    base_y = tip.y() - ARRANGE_ARROW_LENGTH * math.sin(angle)
    nx = -math.sin(angle)
    ny = math.cos(angle)
    fill = QColor(color)
    if alpha < 255:
        fill.setAlpha(int(fill.alpha() * alpha / 255))
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(fill)
    painter.drawPolygon(
        QPolygonF(
            [
                tip,
                QPointF(
                    base_x + nx * ARRANGE_ARROW_HALF,
                    base_y + ny * ARRANGE_ARROW_HALF,
                ),
                QPointF(
                    base_x - nx * ARRANGE_ARROW_HALF,
                    base_y - ny * ARRANGE_ARROW_HALF,
                ),
            ]
        )
    )
    painter.restore()


def _draw_arrange(painter: QPainter, color: QColor, pen: QPen) -> None:
    """「重排」：一对 180° 对称的 S 弧箭头 + 右下空心方块。

    左上实心方块走 SOLID_BLOCKS（后画，正好盖住弧尾）。
    """

    points = [QPointF(x, y) for x, y in ARRANGE_ARC]
    for path_points in (points, [_arrange_rot(point) for point in points]):
        path = QPainterPath(path_points[0])
        path.cubicTo(path_points[1], path_points[2], path_points[3])
        painter.setPen(pen)
        painter.drawPath(path)
        dx = path_points[3].x() - path_points[2].x()
        dy = path_points[3].y() - path_points[2].y()
        norm = math.hypot(dx, dy)
        _solid_arrow_head(
            painter,
            color,
            path_points[3],
            dx / norm,
            dy / norm,
            alpha=ARRANGE_ARROW_ALPHA,
        )

    cx, cy = ARRANGE_HOLLOW_CENTER
    half = ARRANGE_MARK_SIZE / 2.0
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(
        QRectF(cx - half, cy - half, ARRANGE_MARK_SIZE, ARRANGE_MARK_SIZE),
        1.0,
        1.0,
    )


def device_stroke_width(size: float, min_stroke: float = 0.0) -> float:
    """目标尺寸下的有效描边宽（设备像素）。

    size=24 时为 1.55；size=16 时等比缩放到 1.03（偏细）；
    给 min_stroke>0 时以其为下限（如 16px 抬到 1.2px）。
    下限只往上抬：低于自然缩放值的 min_stroke 与不传等价。
    """
    scaled = GLYPH_STROKE_WIDTH * float(size) / GLYPH_GRID
    if min_stroke and min_stroke > scaled:
        return float(min_stroke)
    return scaled


def _draw_chevrons(
    painter: QPainter, pen: QPen, local_stroke: float, *, mirrored: bool
) -> None:
    """« / » 双 chevron：两枚镜像同形，组心落在栅格中心 (12, 12)。

    笔画倍率 CHEVRON_STROKE_BOLD=1.30：chevron 是纯细线字形，
    不加粗时墨量 126，比同栏 undo/redo（178）明显淡。
    实测加粗后墨量 178，与 undo/redo 同量；expand 与 collapse 逐像素镜像。
    """
    bold = QPen(pen)
    # 描边倍率直接相乘，**不除 GLYPH_STROKE_WIDTH**（同 FIT_CORNER_BOLD 先例；
    # 只有绝对栅格宽度的 YAXIS_SHAFT_WIDTH 才除）。
    bold.setWidthF(local_stroke * CHEVRON_STROKE_BOLD)
    painter.setPen(bold)
    cy = 12.0
    for dx in (-2.8, 2.8):
        cx = 12.0 + dx
        if mirrored:
            pts = [
                QPointF(cx - 1.7, cy - 5.0),
                QPointF(cx + 1.7, cy),
                QPointF(cx - 1.7, cy + 5.0),
            ]
        else:
            pts = [
                QPointF(cx + 1.7, cy - 5.0),
                QPointF(cx - 1.7, cy),
                QPointF(cx + 1.7, cy + 5.0),
            ]
        painter.drawPolyline(pts)
    painter.setPen(pen)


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
        # 上下界横条：细描边，只作语境，不与箭头抢重量。
        painter.drawLine(QPointF(3.0, 3.2), QPointF(21.0, 3.2))
        painter.drawLine(QPointF(3.0, 20.8), QPointF(21.0, 20.8))
        # 左右错开的双向箭头：左边朝上顶住上界，右边朝下顶住下界。
        shaft = QPen(pen)
        shaft.setWidthF(local_stroke * YAXIS_SHAFT_WIDTH / GLYPH_STROKE_WIDTH)
        painter.setPen(shaft)
        painter.drawLine(QPointF(7.0, 19.4), QPointF(7.0, 10.4))
        painter.drawLine(QPointF(17.0, 4.6), QPointF(17.0, 13.6))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(7.0, 4.6),
                    QPointF(10.6, 10.4),
                    QPointF(3.4, 10.4),
                ]
            )
        )
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(17.0, 19.4),
                    QPointF(20.6, 13.6),
                    QPointF(13.4, 13.6),
                ]
            )
        )
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
    elif kind == "arrange":
        _draw_arrange(painter, color, pen)
    elif kind == "fit":
        # 四角是纯细线字形：加粗一档才追得上同栏的实心字形。
        bold = QPen(pen)
        bold.setWidthF(local_stroke * FIT_CORNER_BOLD)
        painter.setPen(bold)
        for points in (
            [QPointF(3.0, 9.0), QPointF(3.0, 3.0), QPointF(9.0, 3.0)],
            [QPointF(15.0, 3.0), QPointF(21.0, 3.0), QPointF(21.0, 9.0)],
            [QPointF(21.0, 15.0), QPointF(21.0, 21.0), QPointF(15.0, 21.0)],
            [QPointF(9.0, 21.0), QPointF(3.0, 21.0), QPointF(3.0, 15.0)],
        ):
            painter.drawPolyline(points)
        painter.setPen(pen)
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
    elif kind == "export":
        # 分享式向上箭头：开口盒（产物离开应用）+ 竖杆 + 上指箭头两翼。
        painter.drawPolyline(
            [
                QPointF(6.0, 12.0),
                QPointF(6.0, 20.0),
                QPointF(18.0, 20.0),
                QPointF(18.0, 12.0),
            ]
        )
        painter.drawLine(QPointF(12.0, 16.0), QPointF(12.0, 4.0))
        painter.drawPolyline(
            [QPointF(7.5, 9.0), QPointF(12.0, 4.0), QPointF(16.5, 9.0)]
        )
    elif kind == "newwin":
        # B3（作者 2026-12-09 拍板）：单窗口框 + 右上外侧加号，**无标题栏**。
        # 加号在右上＝「向外指」＝再开一个实例；去掉标题栏后 20px 下轮廓最干净
        # （B2 的标题栏横线在 20px 会与框边粘连成「框上一道横杠」）。
        # 实测：20px 墨量 285，bbox (1.80,0.60)-(20.40,19.20)，全在 24 栅格内。
        painter.drawRoundedRect(QRectF(2.5, 7.0, 12.0, 12.0), 1.2, 1.2)
        painter.drawLine(QPointF(15.2, 4.0), QPointF(20.2, 4.0))
        painter.drawLine(QPointF(17.7, 1.5), QPointF(17.7, 6.5))
    elif kind == "help":
        # 问号：钩 + 竖钩；下方实心点走 SOLID_BLOCKS。
        # 满版几何（钩宽 6.6 / 顶 9.2 / 尾 14.6 / 钩高 4.4）+ 笔画 1.35。
        # 实测：20px 墨量 162；尾与实心点栅格净空 0.99 单位（≈0.82px），不粘连。
        bold = QPen(pen)
        # 描边倍率直接相乘，**不除 GLYPH_STROKE_WIDTH**：
        # 库内先例 FIT_CORNER_BOLD（fit 四角）就是这么写的；
        # 只有 YAXIS_SHAFT_WIDTH 才除，因为它存的是绝对栅格宽度而非倍率。
        bold.setWidthF(local_stroke * HELP_STROKE_BOLD)
        painter.setPen(bold)
        path = QPainterPath(QPointF(8.7, 9.2))
        path.cubicTo(QPointF(8.7, 4.8), QPointF(15.3, 4.8), QPointF(15.3, 9.2))
        path.cubicTo(QPointF(15.3, 12.2), QPointF(12.0, 12.0), QPointF(12.0, 14.6))
        painter.drawPath(path)
        painter.setPen(pen)
    elif kind == "collapse":
        _draw_chevrons(painter, pen, local_stroke, mirrored=False)   # «
    elif kind == "expand":
        _draw_chevrons(painter, pen, local_stroke, mirrored=True)    # »
    elif kind == "refresh":
        # 缺口留右上，箭头接在弧端甩出的短弯上。
        path = QPainterPath()
        path.arcMoveTo(QRectF(4.0, 4.0, 16.0, 16.0), 0.0)
        path.arcTo(QRectF(4.0, 4.0, 16.0, 16.0), 0.0, -270.0)
        path.cubicTo(16.4, 4.2, 18.0, 5.4, 20.0, 7.2)
        painter.drawPath(path)
        painter.drawPolyline(
            [QPointF(20.4, 3.6), QPointF(20.4, 7.2), QPointF(16.8, 7.2)]
        )
    elif kind == "actual":
        painter.drawEllipse(QRectF(3.0, 3.0, 13.0, 13.0))
        painter.drawLine(QPointF(14.0, 14.0), QPointF(21.0, 21.0))
        painter.drawLine(QPointF(8.0, 10.0), QPointF(11.0, 10.0))
    elif kind == "checker":
        painter.drawRect(QRectF(3.0, 3.0, 18.0, 18.0))
        fill_color = QColor(color)
        for row in range(3):
            for col in range(3):
                if (row + col) % 2 == 0:
                    painter.fillRect(
                        QRectF(4.0 + col * 5.2, 4.0 + row * 5.2, 5.2, 5.2),
                        fill_color,
                    )
    elif kind == "copy":
        painter.drawRect(QRectF(8.0, 8.0, 12.0, 12.0))
        path = QPainterPath(QPointF(4.0, 15.0))
        path.lineTo(4.0, 4.0)
        path.lineTo(15.0, 4.0)
        painter.drawPath(path)
    elif kind == "canvas":
        painter.drawRect(QRectF(4.0, 3.0, 16.0, 18.0))
        painter.drawLine(QPointF(4.0, 8.0), QPointF(20.0, 8.0))
        painter.drawLine(QPointF(8.0, 3.0), QPointF(8.0, 8.0))
    elif kind == "textsize":
        # 大 A + 小 A：表达「字号/线宽」整体缩放。
        painter.drawPolyline(
            [QPointF(2.5, 19.0), QPointF(8.0, 4.0), QPointF(13.5, 19.0)]
        )
        painter.drawLine(QPointF(4.6, 13.5), QPointF(11.4, 13.5))
        painter.drawPolyline(
            [QPointF(14.6, 19.0), QPointF(17.9, 9.6), QPointF(21.2, 19.0)]
        )
        painter.drawLine(QPointF(16.1, 15.8), QPointF(19.7, 15.8))
    elif kind == "chevron":
        painter.drawPolyline(
            [QPointF(8.0, 10.0), QPointF(12.0, 14.0), QPointF(16.0, 10.0)]
        )
    elif kind == "zoom":
        painter.drawEllipse(QRectF(4.0, 4.0, 12.5, 12.5))
        painter.drawLine(QPointF(15.0, 15.0), QPointF(20.5, 20.5))
        painter.drawLine(QPointF(7.5, 10.25), QPointF(13.0, 10.25))
        painter.drawLine(QPointF(10.25, 7.5), QPointF(10.25, 13.0))
    elif kind == "minus":
        painter.drawLine(QPointF(5.0, 12.0), QPointF(19.0, 12.0))
    elif kind == "plus":
        painter.drawLine(QPointF(5.0, 12.0), QPointF(19.0, 12.0))
        painter.drawLine(QPointF(12.0, 5.0), QPointF(12.0, 19.0))

    block = SOLID_BLOCKS.get(kind)
    if block is not None:
        rect, alpha = block
        fill = QColor(color)
        fill.setAlpha(alpha)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, 1.0, 1.0)

    painter.restore()
