"""导出工作台顶栏与工具条：原生按钮壳、DPR 无关的矢量图标。

顶栏（44pt）放一次性的预览/导出动作；工具条（48pt）放标注工具。
按钮壳默认交给平台 QStyle；只有「悬停灰底 / 选中蓝底」两种内容态自绘，
因为原生 checked 只能表达灰底。图标默认深灰，选中改品牌蓝。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QSizePolicy,
    QStyle,
    QStyleOptionToolButton,
    QToolButton,
    QWidget,
)

from src.core.export_models import TEXT_SCALE_STEP
from src.ui.export.swatch_paint import draw_no_fill
from src.ui.theme import (
    ACCENT,
    CHIP_OFF_BG,
    ON_ACCENT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TINT_SOFT,
)

TOOL_ICON_SIZE = 20
TOOL_BUTTON_SIZE = 42
BAR_ICON_SIZE = 16
BAR_BUTTON_HEIGHT = 30
STATUS_ICON_SIZE = 22
SWATCH_BUTTON_SIZE = 32
SWATCH_ICON_SIZE = 18
TOP_BAR_HEIGHT = 44
TOOL_STRIP_HEIGHT = 48
COMPACT_WIDTH = 860
GLYPH_COLOR = "#3C4043"


def _hairline(
    parent: QWidget, *, height: int = 18, color: str = "#D9DBE1"
) -> QWidget:
    line = QWidget(parent)
    line.setFixedSize(1, height)
    line.setAutoFillBackground(True)
    palette = line.palette()
    palette.setColor(line.backgroundRole(), QColor(color))
    line.setPalette(palette)
    return line


class RibbonButton(QToolButton):
    """图标与文字由矢量层绘制，按钮壳仍走当前平台 QStyle。

    variant:
    - ``tool``：工具条按钮，图标上、标签下；
    - ``bar``：顶栏按钮，图标左、文字右；
    - ``status``：状态栏紧凑按钮，只有图标；
    - ``swatch``：工具条样式控件，固定 32×32，右下角小 chevron。
    """

    double_clicked = Signal()

    def __init__(
        self,
        text: str,
        icon_kind: str,
        tooltip: str,
        *,
        variant: str = "tool",
        with_text: bool = True,
        indicator: bool = False,
        primary: bool = False,
        lockable: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.icon_kind = icon_kind
        self.variant = variant
        self.with_text = with_text
        self.indicator = indicator
        self.primary = primary
        self.lockable = lockable
        self.locked = False
        self._compact = False
        self.swatch_color: QColor | None = None
        self.swatch_line_px: float | None = None
        self.swatch_dash = "solid"
        if variant == "tool":
            self.icon_size = TOOL_ICON_SIZE
        elif variant == "bar":
            self.icon_size = BAR_ICON_SIZE
        elif variant == "swatch":
            self.icon_size = SWATCH_ICON_SIZE
        else:
            self.icon_size = STATUS_ICON_SIZE
        self.setText(text)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setAutoRaise(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if variant == "tool":
            self.setFixedSize(TOOL_BUTTON_SIZE, TOOL_BUTTON_SIZE)
        if variant == "bar":
            self.setFixedHeight(BAR_BUTTON_HEIGHT)
            self._apply_bar_width()
        elif variant == "status":
            self.setFixedSize(30, 30)
        elif variant == "swatch":
            self.setFixedSize(SWATCH_BUTTON_SIZE, SWATCH_BUTTON_SIZE)
        self.setToolTip(tooltip)
        self.base_tooltip = tooltip
        self.setAccessibleName(f"{text}。{tooltip}" if text else tooltip)

    def set_swatch(
        self,
        *,
        color: QColor | None = None,
        line_px: float | None = None,
        dash: str | None = None,
    ) -> None:
        """更新色块/线样的绘制参数；只重绘，不触发尺寸重算。"""

        self.swatch_color = QColor(color) if color is not None else None
        self.swatch_line_px = line_px
        self.swatch_dash = dash or "solid"
        self.update()

    # -- 尺寸与紧凑态 ---------------------------------------------------
    @property
    def is_compact(self) -> bool:
        return self._compact

    def set_compact(self, compact: bool) -> None:
        if self.variant != "bar" or not self.with_text or self._compact == compact:
            return
        self._compact = compact
        self._apply_bar_width()
        self.update()

    def set_label(self, text: str) -> None:
        """更新按钮文字；顶栏按钮同步重算宽度。"""

        self.setText(text)
        if self.variant == "bar":
            self._apply_bar_width()
        self.update()

    def set_entry_mode(self, *, with_text: bool, indicator: bool) -> None:
        """顶栏按钮在「图标态」与「文字态」之间切换（窄窗折叠用）。"""

        if self.variant != "bar":
            return
        if self.with_text == with_text and self.indicator == indicator:
            return
        self.with_text = with_text
        self.indicator = indicator
        self._apply_bar_width()
        self.update()

    def set_locked(self, locked: bool) -> None:
        """锁定连续绘制：角标 + tooltip 后缀；幂等，拖动每帧同步也不重排文本。"""

        locked = bool(locked)
        if self.locked == locked:
            return
        self.locked = locked
        tooltip = self.base_tooltip
        if locked:
            tooltip = f"{tooltip}；已锁定连续绘制，单击本按钮退出"
        self.setToolTip(tooltip)
        self.setAccessibleName(f"{self.text()}。{tooltip}" if self.text() else tooltip)
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        # 只有可锁定工具吞掉第二击，避免末尾 release 再发一次 clicked；
        # 其它按钮（撤销、文字、选择、顶栏）保持平台默认双击行为。
        if (
            self.lockable
            and self.isEnabled()
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self.double_clicked.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _apply_bar_width(self) -> None:
        if not self.with_text or self._compact:
            self.setFixedWidth(30)
            return
        metrics = QFontMetrics(self._label_font())
        width = 10 + self.icon_size + 6 + metrics.horizontalAdvance(self.text()) + 10
        if self.indicator:
            width += 12
        self.setFixedWidth(max(44, width))

    def _label_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(13.0)
        return font

    # -- 绘制 -----------------------------------------------------------
    def style_option(self) -> QStyleOptionToolButton:
        option = QStyleOptionToolButton()
        option.initFrom(self)
        option.toolButtonStyle = self.toolButtonStyle()
        option.arrowType = Qt.ArrowType.NoArrow
        option.features = QStyleOptionToolButton.ToolButtonFeature.None_
        if self.menu() is not None:
            option.features |= QStyleOptionToolButton.ToolButtonFeature.MenuButtonPopup
        if self.autoRaise():
            option.state |= QStyle.StateFlag.State_Raised
        return option

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            enabled = self.isEnabled()
            checked = enabled and self.isChecked()
            hovered = enabled and self.underMouse()
            if self.primary:
                base = QColor(ACCENT) if enabled else QColor("#C9CDD4")
                if hovered or self.isDown():
                    base = base.darker(112)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(base)
                painter.drawRoundedRect(
                    QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0
                )
            elif checked or hovered or self.isDown():
                if checked:
                    color = QColor(TINT_SOFT)
                elif self.isDown():
                    color = QColor("#E6E9ED")
                else:
                    color = QColor(CHIP_OFF_BG)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(color)
                painter.drawRoundedRect(
                    QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0
                )
            if self.hasFocus():
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(ACCENT), 1.5))
                painter.drawRoundedRect(
                    QRectF(self.rect()).adjusted(1.25, 1.25, -1.25, -1.25),
                    5.5,
                    5.5,
                )
            if self.primary:
                glyph = QColor(ON_ACCENT if enabled else "#F2F4F7")
            else:
                glyph = QColor(
                    ACCENT if checked else (GLYPH_COLOR if enabled else TEXT_MUTED)
                )
            if self.variant == "tool":
                self._paint_icon(
                    painter,
                    (self.width() - self.icon_size) / 2.0,
                    4.0,
                    glyph,
                )
                self._paint_tool_label(painter, enabled, checked)
                if self.lockable and self.locked and enabled:
                    self._paint_lock_badge(painter)
            elif self.variant == "bar":
                # 只有「图标 + 文字」态才左对齐 10pt；图标态（含无文字按钮）
                # 必须居中，否则字形相对 30pt 按钮与选中底/焦点环右偏 3pt。
                icon_x = (
                    10.0
                    if self.with_text and not self._compact
                    else (self.width() - self.icon_size) / 2.0
                )
                icon_y = (self.height() - self.icon_size) / 2.0
                self._paint_icon(painter, icon_x, icon_y, glyph)
                if self.with_text and not self._compact:
                    self._paint_bar_label(painter, icon_x + self.icon_size + 6.0, enabled)
                if self.indicator and not self._compact and enabled:
                    self._paint_chevron(painter, enabled)
            elif self.variant == "swatch":
                self._paint_swatch(painter, enabled)
            else:
                self._paint_icon(
                    painter,
                    (self.width() - self.icon_size) / 2.0,
                    (self.height() - self.icon_size) / 2.0,
                    glyph,
                )
        finally:
            painter.end()

    def _paint_lock_badge(self, painter: QPainter) -> None:
        """右上角 7×8 小锁：半圆锁梁 + 实心锁体，不与 20px 图标重叠。"""

        painter.save()
        accent = QColor(ACCENT)
        left = self.width() - 10.0
        top = 3.5
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(
            QPen(
                accent,
                1.2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawArc(QRectF(left + 1.2, top, 4.6, 4.6), 0, 180 * 16)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawRoundedRect(QRectF(left, top + 3.2, 7.0, 5.0), 1.2, 1.2)
        painter.restore()

    def _paint_tool_label(self, painter: QPainter, enabled: bool, checked: bool) -> None:
        painter.setFont(self._tool_font())
        color = QColor(ACCENT) if checked else QColor(
            TEXT_PRIMARY if enabled else TEXT_MUTED
        )
        painter.setPen(color)
        rect = QRectF(2.0, 26.0, self.width() - 4.0, 14.0)
        metrics = QFontMetrics(self._tool_font())
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignCenter,
            metrics.elidedText(
                self.text(), Qt.TextElideMode.ElideRight, int(rect.width())
            ),
        )

    def _paint_chevron(self, painter: QPainter, enabled: bool) -> None:
        painter.save()
        if self.primary:
            color = QColor(ON_ACCENT if enabled else "#F2F4F7")
        else:
            color = QColor(GLYPH_COLOR if enabled else TEXT_MUTED)
        painter.setPen(
            QPen(
                color,
                1.6,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        cx = self.width() - 11.0
        cy = self.height() / 2.0
        painter.drawPolyline(
            [QPointF(cx - 3.5, cy - 2.0), QPointF(cx, cy + 1.5), QPointF(cx + 3.5, cy - 2.0)]
        )
        painter.restore()

    def _paint_corner_chevron(self, painter: QPainter, enabled: bool) -> None:
        """右下角 4px chevron；与顶栏 _paint_chevron 分开，避免动既有权位。"""

        painter.save()
        painter.setPen(
            QPen(
                QColor(GLYPH_COLOR if enabled else TEXT_MUTED),
                1.2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        cx = self.width() - 6.0
        cy = self.height() - 6.0
        painter.drawPolyline(
            [QPointF(cx - 2.0, cy - 1.0), QPointF(cx, cy + 1.0), QPointF(cx + 2.0, cy - 1.0)]
        )
        painter.restore()

    def _paint_swatch(self, painter: QPainter, enabled: bool) -> None:
        """32×32 样式控件：18px 字形居中，右下角再画 chevron。"""

        size = float(self.icon_size)
        area = QRectF(
            (self.width() - size) / 2.0,
            (self.height() - size) / 2.0,
            size,
            size,
        )
        enabled_color = QColor(GLYPH_COLOR)
        color = self.swatch_color if self.swatch_color is not None else enabled_color
        if not enabled:
            color = QColor(TEXT_MUTED)
        kind = self.icon_kind
        if kind == "line_preview":
            width = self.swatch_line_px or 1.8
            pen = QPen(
                color,
                width,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            if self.swatch_dash == "dash":
                pen.setStyle(Qt.PenStyle.DashLine)
            elif self.swatch_dash == "dot":
                pen.setStyle(Qt.PenStyle.DotLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            center_y = area.center().y()
            painter.drawLine(
                QPointF(area.left(), center_y), QPointF(area.right(), center_y)
            )
        elif kind == "swatch_ring":
            width = self.swatch_line_px or 2.0
            inset = width / 2.0 + 0.5
            painter.setPen(QPen(color, width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(area.adjusted(inset, inset, -inset, -inset))
        elif kind == "swatch_fill":
            rect = area.adjusted(1.0, 1.0, -1.0, -1.0)
            if self.swatch_color is None:
                draw_no_fill(painter, rect, radius=2.5, border=1.0, slash=1.6)
            else:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#FFFFFF"))
                painter.drawRoundedRect(rect, 2.5, 2.5)
                painter.setBrush(color)
                painter.drawRoundedRect(rect, 2.5, 2.5)
                painter.setPen(QPen(QColor("#C4C8CE"), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(rect, 2.5, 2.5)
        elif kind == "glyph_text":
            font = self._label_font()
            font.setPixelSize(13)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "Aa")
        else:
            raise ValueError(f"未知样式控件字形：{kind}")
        if enabled:
            self._paint_corner_chevron(painter, enabled)

    def _paint_bar_label(self, painter: QPainter, x: float, enabled: bool) -> None:
        font = self._label_font()
        painter.setFont(font)
        if self.primary:
            painter.setPen(QColor(ON_ACCENT if enabled else "#F2F4F7"))
        else:
            painter.setPen(QColor(TEXT_PRIMARY if enabled else TEXT_MUTED))
        rect = QRectF(x, 0.0, self.width() - x - 5.0, float(self.height()))
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )

    def _tool_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(10.5)
        return font

    def _paint_icon(
        self,
        painter: QPainter,
        x: float,
        y: float,
        color: QColor,
    ) -> None:
        painter.save()
        painter.translate(x, y)
        painter.scale(self.icon_size / 24.0, self.icon_size / 24.0)
        pen = QPen(
            color,
            1.7,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        kind = self.icon_kind
        if kind == "select":
            path = QPainterPath(QPointF(5, 3))
            path.lineTo(19, 13)
            path.lineTo(13, 14)
            path.lineTo(10, 21)
            path.closeSubpath()
            painter.drawPath(path)
        elif kind == "text":
            painter.drawLine(QPointF(4, 5), QPointF(20, 5))
            painter.drawLine(QPointF(12, 5), QPointF(12, 20))
            painter.drawLine(QPointF(8, 20), QPointF(16, 20))
        elif kind == "arrow":
            painter.drawLine(QPointF(4, 20), QPointF(20, 4))
            painter.drawPolyline([QPointF(12, 4), QPointF(20, 4), QPointF(20, 12)])
        elif kind == "rectangle":
            painter.drawRect(QRectF(3.5, 5.5, 17, 13))
        elif kind == "ellipse":
            painter.drawEllipse(QRectF(3.5, 5.5, 17, 13))
        elif kind == "line":
            painter.drawLine(QPointF(4, 20), QPointF(20, 4))
        elif kind == "polyline":
            painter.drawPolyline(
                [QPointF(3, 18), QPointF(8, 8), QPointF(14, 15), QPointF(21, 4)]
            )
        elif kind == "target":
            painter.drawEllipse(QRectF(5, 5, 14, 14))
            painter.drawLine(QPointF(12, 2), QPointF(12, 22))
            painter.drawLine(QPointF(2, 12), QPointF(22, 12))
        elif kind == "sketch":
            # 一笔画出的松软方框：表达「手绘后自动校正成形状」。
            path = QPainterPath(QPointF(4.6, 7.2))
            path.cubicTo(7.0, 6.0, 9.4, 7.8, 12.0, 7.0)
            path.cubicTo(14.6, 6.2, 17.2, 6.6, 19.2, 6.4)
            path.cubicTo(19.8, 9.2, 19.4, 12.0, 19.6, 14.8)
            path.cubicTo(19.8, 17.0, 19.0, 18.8, 18.4, 19.2)
            path.cubicTo(15.4, 19.8, 12.2, 18.8, 9.0, 19.4)
            path.cubicTo(7.6, 19.6, 6.6, 18.2, 6.6, 16.6)
            path.cubicTo(6.6, 13.6, 5.6, 10.4, 4.6, 7.2)
            painter.drawPath(path)
        elif kind == "refresh":
            # 缺口留右上，箭头接在弧端甩出的短弯上；早先箭头三点落在弧线内侧，
            # 读起来像圆环上长了个小钩，与弧端不相接。
            path = QPainterPath()
            path.arcMoveTo(QRectF(4, 4, 16, 16), 0.0)
            path.arcTo(QRectF(4, 4, 16, 16), 0.0, -270.0)
            path.cubicTo(16.4, 4.2, 18.0, 5.4, 20.0, 7.2)
            painter.drawPath(path)
            painter.drawPolyline(
                [QPointF(20.4, 3.6), QPointF(20.4, 7.2), QPointF(16.8, 7.2)]
            )
        elif kind == "fit":
            for points in (
                [QPointF(3, 9), QPointF(3, 3), QPointF(9, 3)],
                [QPointF(15, 3), QPointF(21, 3), QPointF(21, 9)],
                [QPointF(21, 15), QPointF(21, 21), QPointF(15, 21)],
                [QPointF(9, 21), QPointF(3, 21), QPointF(3, 15)],
            ):
                painter.drawPolyline(points)
        elif kind == "actual":
            painter.drawEllipse(QRectF(3, 3, 13, 13))
            painter.drawLine(QPointF(14, 14), QPointF(21, 21))
            painter.drawLine(QPointF(8, 10), QPointF(11, 10))
        elif kind == "checker":
            painter.drawRect(QRectF(3, 3, 18, 18))
            for row in range(3):
                for col in range(3):
                    if (row + col) % 2 == 0:
                        painter.fillRect(
                            QRectF(4 + col * 5.2, 4 + row * 5.2, 5.2, 5.2),
                            color,
                        )
        elif kind == "export":
            painter.drawLine(QPointF(12, 3), QPointF(12, 14))
            painter.drawPolyline([QPointF(7, 10), QPointF(12, 15), QPointF(17, 10)])
            path = QPainterPath(QPointF(3, 15))
            path.lineTo(21, 15)
            path.lineTo(18, 21)
            path.lineTo(6, 21)
            path.closeSubpath()
            painter.drawPath(path)
        elif kind == "copy":
            painter.drawRect(QRectF(8, 8, 12, 12))
            path = QPainterPath(QPointF(4, 15))
            path.lineTo(4, 4)
            path.lineTo(15, 4)
            painter.drawPath(path)
        elif kind == "canvas":
            painter.drawRect(QRectF(4, 3, 16, 18))
            painter.drawLine(QPointF(4, 8), QPointF(20, 8))
            painter.drawLine(QPointF(8, 3), QPointF(8, 8))
        elif kind == "chevron":
            painter.drawPolyline(
                [QPointF(8, 10), QPointF(12, 14), QPointF(16, 10)]
            )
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
        elif kind == "trash":
            painter.drawLine(QPointF(4, 7), QPointF(20, 7))
            painter.drawLine(QPointF(9, 7), QPointF(9, 4))
            painter.drawLine(QPointF(9, 4), QPointF(15, 4))
            painter.drawLine(QPointF(15, 4), QPointF(15, 7))
            painter.drawPolyline(
                [QPointF(6, 7), QPointF(7, 20), QPointF(17, 20), QPointF(18, 7)]
            )
        elif kind == "zoom":
            painter.drawEllipse(QRectF(4.0, 4.0, 12.5, 12.5))
            painter.drawLine(QPointF(15.0, 15.0), QPointF(20.5, 20.5))
            painter.drawLine(QPointF(7.5, 10.25), QPointF(13.0, 10.25))
            painter.drawLine(QPointF(10.25, 7.5), QPointF(10.25, 13.0))
        elif kind == "minus":
            painter.drawLine(QPointF(5, 12), QPointF(19, 12))
        elif kind == "plus":
            painter.drawLine(QPointF(5, 12), QPointF(19, 12))
            painter.drawLine(QPointF(12, 5), QPointF(12, 19))
        elif kind == "style":
            painter.drawLine(QPointF(4, 7), QPointF(14, 7))
            painter.drawLine(QPointF(18, 7), QPointF(21, 7))
            painter.drawLine(QPointF(4, 17), QPointF(7, 17))
            painter.drawLine(QPointF(11, 17), QPointF(21, 17))
            painter.drawEllipse(QRectF(12.5, 4.5, 5, 5))
            painter.drawEllipse(QRectF(5.5, 14.5, 5, 5))
        else:
            raise ValueError(f"未知 Ribbon 图标：{kind}")
        painter.restore()


BAR_BACKGROUND = "#F5F5F7"
STRIP_BACKGROUND = "#FBFBFD"
ROW_SEPARATOR = "#E1E2E7"


class _RowChrome(QWidget):
    """顶栏/工具条共用的底与下缘发丝线（chrome 仍由平台绘制按钮）。"""

    def __init__(self, parent: QWidget, background: str) -> None:
        super().__init__(parent)
        self._background = QColor(background)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), self._background)
            painter.setPen(QColor(ROW_SEPARATOR))
            painter.drawLine(0, self.height() - 1, self.width(), self.height() - 1)
        finally:
            painter.end()


class _BarRow(_RowChrome):
    """顶栏外壳：左/右两簇，宽度不足时把带文字的按钮切到紧凑态。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, BAR_BACKGROUND)
        self.setFixedHeight(TOP_BAR_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAutoFillBackground(False)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(6)
        self.left_layout = QHBoxLayout()
        self.left_layout.setContentsMargins(0, 0, 0, 0)
        self.left_layout.setSpacing(6)
        self.right_layout = QHBoxLayout()
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.right_layout.setSpacing(6)
        layout.addLayout(self.left_layout)
        layout.addStretch(1)
        layout.addLayout(self.right_layout)
        self._compact_buttons: list[RibbonButton] = []
        self._compact = False

    def track_compact(self, *buttons: RibbonButton) -> None:
        self._compact_buttons.extend(buttons)
        self._apply_compact()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_compact()

    def _apply_compact(self) -> None:
        compact = self.width() < COMPACT_WIDTH
        if compact == self._compact:
            return
        self._compact = compact
        for button in self._compact_buttons:
            button.set_compact(compact)


class _ToolRow(_RowChrome):
    """工具条外壳：9 枚工具按钮分两簇（选择+手绘 │ 几何工具），组内 4pt。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, STRIP_BACKGROUND)
        self.setFixedHeight(TOOL_STRIP_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)
        layout.setSpacing(4)
        self.left_layout = QHBoxLayout()
        self.left_layout.setContentsMargins(0, 0, 0, 0)
        self.left_layout.setSpacing(4)
        self.right_layout = QHBoxLayout()
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.right_layout.setSpacing(4)
        layout.addLayout(self.left_layout)
        layout.addStretch(1)
        layout.addLayout(self.right_layout)
        self._style_bar: QWidget | None = None
        self._style_entry: RibbonButton | None = None
        self._style_separator: QWidget | None = None
        self._expanded_min: int | None = None
        self._compact = False

    def track_style_group(
        self,
        style_bar: QWidget,
        entry_button: RibbonButton,
        *,
        separator: QWidget | None = None,
    ) -> None:
        """登记样式组与「更多属性」入口，用于窄窗折叠。"""

        self._style_bar = style_bar
        self._style_entry = entry_button
        self._style_separator = separator
        self._apply_compact()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_compact()

    @staticmethod
    def _widget_width(widget: QWidget) -> int:
        # 固定尺寸控件（工具 42 / 样式 32 / 动作 30）的 sizeHint 常小于
        # 实际强制宽度，必须按 min==max 取真实值，不能只看 sizeHint。
        if widget.minimumWidth() > 0 and widget.minimumWidth() == widget.maximumWidth():
            return widget.minimumWidth()
        return max(widget.sizeHint().width(), widget.minimumWidth())

    @classmethod
    def _layout_min_width(cls, layout: QHBoxLayout) -> int:
        widgets = [
            widget
            for widget in (layout.itemAt(index).widget() for index in range(layout.count()))
            if widget is not None and not widget.isHidden()
        ]
        if not widgets:
            return 0
        return sum(cls._widget_width(widget) for widget in widgets) + layout.spacing() * (
            len(widgets) - 1
        )

    def _content_min_width(self) -> int:
        layout = self.layout()
        margins = layout.contentsMargins()
        return (
            margins.left()
            + margins.right()
            + self._layout_min_width(self.left_layout)
            + self._layout_min_width(self.right_layout)
            + layout.spacing() * 2
        )

    def _apply_compact(self) -> None:
        if self._style_bar is None:
            return
        if self._expanded_min is None:
            # 入口必须是图标态，否则量到的是文字态宽度，宽窗也会误折叠。
            self._style_bar.setVisible(True)
            if self._style_separator is not None:
                self._style_separator.setVisible(True)
            if self._style_entry is not None:
                self._style_entry.set_entry_mode(with_text=False, indicator=False)
            self._expanded_min = self._content_min_width()
        compact = self.width() < self._expanded_min
        # 间距必须在量完 _expanded_min 之后、提前返回之前收放，否则阈值会
        # 用收紧后的间距量出来，705–727 区间会「展开但裁切」。
        spacing = 2 if compact else 4
        self.left_layout.setSpacing(spacing)
        self.right_layout.setSpacing(spacing)
        if compact == self._compact:
            return
        self._compact = compact
        self._style_bar.setVisible(not compact)
        if self._style_separator is not None:
            self._style_separator.setVisible(not compact)
        if self._style_entry is not None:
            self._style_entry.set_entry_mode(with_text=compact, indicator=compact)


class ExportRibbon(QObject):
    """顶栏 + 工具条；按钮属性名保持与旧 ribbon 一致，便于渐进迁移。"""

    refresh_requested = Signal()
    text_scale_step_requested = Signal(float)
    text_scale_reset_requested = Signal()
    tool_requested = Signal(str)
    tool_lock_requested = Signal(str)

    def __init__(self, host: QWidget) -> None:
        super().__init__(host)
        self._host = host
        self.top_bar = _BarRow(host)
        self.tool_strip = _ToolRow(host)

        self.canvas_menu_button = self._bar(
            self.top_bar,
            self.top_bar.left_layout,
            "画布",
            "canvas",
            "画布参数：比例、尺寸、边距、背景与查看方式",
            indicator=True,
        )

        self.text_smaller_button = self.compact_button(
            host,
            "文字更小",
            "minus",
            "文字更小 10%",
        )
        self.text_larger_button = self.compact_button(
            host,
            "文字更大",
            "plus",
            "文字更大 10%",
        )
        self.text_reset_button = self.compact_button(
            host,
            "恢复标准文字",
            "undo",
            "恢复标准文字 100%",
        )
        self.text_smaller_button.clicked.connect(
            lambda: self.text_scale_step_requested.emit(-TEXT_SCALE_STEP)
        )
        self.text_larger_button.clicked.connect(
            lambda: self.text_scale_step_requested.emit(TEXT_SCALE_STEP)
        )
        self.text_reset_button.clicked.connect(self.text_scale_reset_requested.emit)
        for button in (
            self.text_smaller_button,
            self.text_larger_button,
            self.text_reset_button,
        ):
            button.setEnabled(False)

        tools_layout = self.tool_strip.left_layout
        self.select_button = self._tool(
            self.tool_strip,
            tools_layout,
            "选择",
            "select",
            "选择和移动标注（V）；拖动角点缩放，Delete 删除",
        )
        self.sketch_button = self._tool(
            self.tool_strip,
            tools_layout,
            "手绘",
            "sketch",
            "手绘识别：随手画直线/圆/方框/箭头，松手自动校正（K）；双击本按钮锁定连续绘制",
            lockable=True,
        )
        # 手绘是「智能」入口，与后面的几何工具之间用发丝线分组。
        self.tools_hairline = _hairline(self.tool_strip, height=26)
        tools_layout.addWidget(self.tools_hairline)
        self.line_button = self._tool(
            self.tool_strip,
            tools_layout,
            "直线",
            "line",
            "拖动绘制直线（L）；Shift 按 45° 增量吸附方向；双击本按钮锁定连续绘制；再点或 Esc 回选择",
            lockable=True,
        )
        self.arrow_button = self._tool(
            self.tool_strip,
            tools_layout,
            "箭头",
            "arrow",
            "拖动绘制箭头（A）；Shift 按 45° 增量吸附方向；箭头头保持固定物理尺寸；双击本按钮锁定连续绘制",
            lockable=True,
        )
        self.rectangle_button = self._tool(
            self.tool_strip,
            tools_layout,
            "矩形",
            "rectangle",
            "拖动绘制矩形（R）；Shift 约束正方形；取消拖动不生成标注；双击本按钮锁定连续绘制",
            lockable=True,
        )
        self.ellipse_button = self._tool(
            self.tool_strip,
            tools_layout,
            "椭圆",
            "ellipse",
            "拖动绘制椭圆（E）；Shift 约束等宽高；双击本按钮锁定连续绘制；再点或 Esc 回选择",
            lockable=True,
        )
        self.text_button = self._tool(
            self.tool_strip,
            tools_layout,
            "文字",
            "text",
            "点击画布就地输入文字（T）；Enter 提交，Esc 取消",
        )
        self.polyline_button = self._tool(
            self.tool_strip,
            tools_layout,
            "折线",
            "polyline",
            "逐点绘制折线（P）；双击或 Enter 完成；双击本按钮锁定连续绘制；选中后双击加点、Alt+点顶点删点",
            lockable=True,
        )
        self.target_button = self._tool(
            self.tool_strip,
            tools_layout,
            "标靶",
            "target",
            "点击放置固定尺寸标靶（G）；尺寸在属性面板调整，不随框选缩放；双击本按钮锁定连续绘制",
            lockable=True,
        )
        from src.ui.export.style_bar import StyleBar

        self.style_hairline = _hairline(self.tool_strip, height=26)
        tools_layout.addWidget(self.style_hairline)
        self.style_bar = StyleBar(self.tool_strip)
        tools_layout.addWidget(self.style_bar)
        for button, tool in (
            (self.select_button, "select"),
            (self.text_button, "text"),
            (self.arrow_button, "arrow"),
            (self.rectangle_button, "rect"),
            (self.ellipse_button, "ellipse"),
            (self.line_button, "line"),
            (self.polyline_button, "polyline"),
            (self.target_button, "target"),
            (self.sketch_button, "sketch"),
        ):
            button.setCheckable(True)
            button.clicked.connect(
                lambda _checked=False, value=tool: self.tool_requested.emit(value)
            )
            if button.lockable:
                button.double_clicked.connect(
                    lambda value=tool: self.tool_lock_requested.emit(value)
                )
        self.select_button.setChecked(True)

        actions = self.top_bar.right_layout
        self.zoom_out_button = self._bar(
            self.top_bar,
            actions,
            "",
            "minus",
            "缩小预览（⌘−），不改变成品尺寸",
            with_text=False,
        )
        self.zoom_percent_button = self._bar(
            self.top_bar,
            actions,
            "适应",
            "zoom",
            "缩放预设：适应 / 50% / 100% / 200% / 400%",
            indicator=True,
        )
        self.zoom_in_button = self._bar(
            self.top_bar,
            actions,
            "",
            "plus",
            "放大预览（⌘＋），不改变成品尺寸",
            with_text=False,
        )
        self.fit_button = self._bar(
            self.top_bar,
            actions,
            "适应",
            "fit",
            "预览适应窗口，不改变成品尺寸",
            with_text=False,
        )
        self.checker_button = self._bar(
            self.top_bar,
            actions,
            "棋盘格",
            "checker",
            "切换透明背景棋盘格；查看底不进入成品",
            with_text=False,
        )
        self.checker_button.setCheckable(True)
        self.checker_button.setChecked(True)
        actions.addWidget(_hairline(self.top_bar))
        self.refresh_button = self._bar(
            self.top_bar, actions, "刷新", "refresh", "重新捕获当前源子图"
        )
        self.refresh_button.clicked.connect(self.refresh_requested.emit)
        actions.addWidget(_hairline(self.top_bar))
        self.export_split = QWidget(self.top_bar)
        self.export_split.setFixedHeight(BAR_BUTTON_HEIGHT)
        split_layout = QHBoxLayout(self.export_split)
        split_layout.setContentsMargins(0, 0, 0, 0)
        split_layout.setSpacing(0)
        self.export_button = self._bar(
            self.export_split,
            split_layout,
            "导出",
            "export",
            "按当前画布导出 PNG 或 SVG 文件",
        )
        split_layout.addWidget(_hairline(self.export_split, height=16))
        self.export_menu_button = self._bar(
            self.export_split,
            split_layout,
            "",
            "chevron",
            "导出参数：格式、DPI、包含元素",
            with_text=False,
        )
        actions.addWidget(self.export_split)
        # 复制是高频动作：放到最右并承担主按钮视觉，导出退为次级分体按钮。
        self.copy_button = self._bar(
            self.top_bar,
            actions,
            "复制",
            "copy",
            "按当前画布复制高清 PNG 到剪贴板",
            primary=True,
        )

        strip_actions = self.tool_strip.right_layout
        self.style_button = self._bar(
            self.tool_strip,
            strip_actions,
            "样式",
            "style",
            "更多属性：预设、锚定、标靶尺寸与精确数值",
            with_text=False,
            indicator=False,
        )
        self.style_button.setEnabled(False)
        strip_actions.addWidget(_hairline(self.tool_strip, height=26))
        self.undo_button = self._bar(
            self.tool_strip, strip_actions, "", "undo", "撤销标注（⌘Z）", with_text=False
        )
        self.redo_button = self._bar(
            self.tool_strip,
            strip_actions,
            "",
            "redo",
            "重做标注（⇧⌘Z）",
            with_text=False,
        )
        self.delete_button = self._bar(
            self.tool_strip, strip_actions, "", "trash", "删除选中标注（⌫）", with_text=False
        )
        for button in (
            self.zoom_out_button,
            self.zoom_percent_button,
            self.zoom_in_button,
            self.fit_button,
            self.checker_button,
            self.export_button,
            self.copy_button,
        ):
            button.setEnabled(False)
        for button in (self.undo_button, self.redo_button, self.delete_button):
            button.setEnabled(False)

        self.top_bar.track_compact(
            self.canvas_menu_button,
            self.zoom_percent_button,
            self.refresh_button,
            self.fit_button,
            self.export_button,
            self.copy_button,
        )
        self.tool_strip.track_style_group(
            self.style_bar, self.style_button, separator=self.style_hairline
        )

    @staticmethod
    def compact_button(
        parent: QWidget,
        text: str,
        kind: str,
        tooltip: str,
    ) -> RibbonButton:
        """状态栏紧凑入口：复用 22pt 语义图标，不显示文字标签。"""

        return RibbonButton(text, kind, tooltip, variant="status", parent=parent)

    @staticmethod
    def _tool(
        parent: QWidget,
        layout: QHBoxLayout,
        text: str,
        kind: str,
        tooltip: str,
        *,
        lockable: bool = False,
    ) -> RibbonButton:
        button = RibbonButton(
            text,
            kind,
            tooltip,
            variant="tool",
            lockable=lockable,
            parent=parent,
        )
        layout.addWidget(button)
        return button

    @staticmethod
    def _bar(
        parent: QWidget,
        layout: QHBoxLayout,
        text: str,
        kind: str,
        tooltip: str,
        *,
        with_text: bool = True,
        indicator: bool = False,
        primary: bool = False,
    ) -> RibbonButton:
        button = RibbonButton(
            text,
            kind,
            tooltip,
            variant="bar",
            with_text=with_text,
            indicator=indicator,
            primary=primary,
            parent=parent,
        )
        layout.addWidget(button)
        return button
