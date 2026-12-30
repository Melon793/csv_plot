"""导出工作台顶栏：原生按钮壳、DPR 无关的矢量图标。

顶栏（44px）放一次性的预览/导出动作与文字大小入口。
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

from src.ui.theme import (
    ACCENT,
    CHIP_OFF_BG,
    ON_ACCENT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TINT_SOFT,
)

BAR_ICON_SIZE = 16
BAR_BUTTON_HEIGHT = 30
STATUS_ICON_SIZE = 22
TOP_BAR_HEIGHT = 44
TOP_BAR_COMPACT_THRESHOLD = 860
GLYPH_COLOR = "#3C4043"

#: 顶栏「复制」主按钮的常驻提示文案（忙碌超时时原位切成「取消复制」）。
COPY_TOOLTIP = "按当前画布复制高清 PNG 到剪贴板"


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


class ExportBarButton(QToolButton):
    """图标与文字由矢量层绘制，按钮壳仍走当前平台 QStyle。

    variant:
    - ``bar``：顶栏按钮，图标左、文字右；
    - ``status``：状态栏紧凑按钮，只有图标。
    """

    def __init__(
        self,
        text: str,
        icon_kind: str,
        tooltip: str,
        *,
        variant: str = "bar",
        with_text: bool = True,
        indicator: bool = False,
        primary: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.icon_kind = icon_kind
        self.variant = variant
        self.with_text = with_text
        self.indicator = indicator
        self.primary = primary
        self._compact = False
        self._reserved_text = ""
        self._bar_extra = 0.0
        if variant == "bar":
            self.icon_size = BAR_ICON_SIZE
        else:
            self.icon_size = STATUS_ICON_SIZE
        self.setText(text)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setAutoRaise(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if variant == "bar":
            self.setFixedHeight(BAR_BUTTON_HEIGHT)
            self._apply_bar_width()
        elif variant == "status":
            self.setFixedSize(30, 30)
        self.setToolTip(tooltip)
        self.base_tooltip = tooltip
        self.setAccessibleName(f"{text}。{tooltip}" if text else tooltip)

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

    def set_reserved_text(self, text: str) -> None:
        """预留最宽文案所需的宽度。

        主按钮会在「复制」与「取消复制/取消导出」之间切换文案；若按当前文案
        算宽度，切换瞬间按钮会变宽变窄，顶栏右簇整排控件跟着横移。预留宽度
        后按钮尺寸恒定，切换只换字。
        """

        if self._reserved_text == text:
            return
        self._reserved_text = text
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

    def _apply_bar_width(self) -> None:
        self._bar_extra = 0.0
        if not self.with_text or self._compact:
            self.setFixedWidth(30)
            return
        metrics = QFontMetrics(self._label_font())
        width = self._natural_bar_width(metrics, self.text())
        natural = width
        if self._reserved_text:
            width = max(width, self._natural_bar_width(metrics, self._reserved_text))
        # 多出来的宽度按左右均分留在两侧：图标与文字整体居中，
        # 不会出现「左边贴边、右边一大块空白」的偏心排版。
        self._bar_extra = float(width - natural)
        self.setFixedWidth(max(44, width))

    def _natural_bar_width(self, metrics: QFontMetrics, text: str) -> int:
        width = 10 + self.icon_size + 6 + metrics.horizontalAdvance(text) + 10
        if self.indicator:
            width += 12
        return width

    def _label_font(self) -> QFont:
        font = QFont(self.font())
        # 像素制：与图标 16px / 按钮 30px 同一坐标系；点制在 Windows 96 DPI
        # 下会被放大 4/3（13pt≈17.3px），字号与图标比例随平台漂移。
        font.setPixelSize(13)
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
            if self.variant == "bar":
                # 只有「图标 + 文字」态才左对齐 10px；图标态（含无文字按钮）
                # 必须居中，否则字形相对 30px 按钮与选中底/焦点环右偏 3px。
                # 预留宽度时把多出的空间均分到两侧，图标与文字整体居中。
                icon_x = (
                    10.0 + self._bar_extra / 2.0
                    if self.with_text and not self._compact
                    else (self.width() - self.icon_size) / 2.0
                )
                icon_y = (self.height() - self.icon_size) / 2.0
                self._paint_icon(painter, icon_x, icon_y, glyph)
                if self.with_text and not self._compact:
                    self._paint_bar_label(painter, icon_x + self.icon_size + 6.0, enabled)
                if self.indicator and not self._compact and enabled:
                    self._paint_chevron(painter, enabled)
            else:
                self._paint_icon(
                    painter,
                    (self.width() - self.icon_size) / 2.0,
                    (self.height() - self.icon_size) / 2.0,
                    glyph,
                )
        finally:
            painter.end()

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
        if kind == "refresh":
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
        elif kind == "textsize":
            # 大 A + 小 A：表达「字号/线宽」这一整体缩放。
            # 早先画的是「A + 底部粗横线」（想表示线宽），但 16px 下那根横线
            # 紧贴 A 的基线，读起来就是一个下划线，线宽语义反而丢失；
            # 改成大小两个 A 后，字号语义一眼可辨，线宽由按钮文案承担。
            painter.drawPolyline(
                [QPointF(2.5, 19), QPointF(8, 4), QPointF(13.5, 19)]
            )
            painter.drawLine(QPointF(4.6, 13.5), QPointF(11.4, 13.5))
            painter.drawPolyline(
                [QPointF(14.6, 19), QPointF(17.9, 9.6), QPointF(21.2, 19)]
            )
            painter.drawLine(QPointF(16.1, 15.8), QPointF(19.7, 15.8))
        elif kind == "chevron":
            painter.drawPolyline(
                [QPointF(8, 10), QPointF(12, 14), QPointF(16, 10)]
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
        else:
            raise ValueError(f"未知 Ribbon 图标：{kind}")
        painter.restore()


BAR_BACKGROUND = "#F5F5F7"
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
        self._compact_buttons: list[ExportBarButton] = []
        self._compact = False

    def track_compact(self, *buttons: ExportBarButton) -> None:
        self._compact_buttons.extend(buttons)
        self._apply_compact()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_compact()

    def _apply_compact(self) -> None:
        compact = self.width() < TOP_BAR_COMPACT_THRESHOLD
        if compact == self._compact:
            return
        self._compact = compact
        for button in self._compact_buttons:
            button.set_compact(compact)


class ExportRibbon(QObject):
    """工作台顶栏；按钮属性名保持与旧 ribbon 一致，便于渐进迁移。"""

    refresh_requested = Signal()

    def __init__(self, host: QWidget) -> None:
        super().__init__(host)
        self._host = host
        self.top_bar = _BarRow(host)

        self.canvas_menu_button = self._bar(
            self.top_bar,
            self.top_bar.left_layout,
            "画布",
            "canvas",
            "画布参数：比例、尺寸、边距、背景与查看方式",
            indicator=True,
        )

        # 字号/线宽：与「画布」「导出」并列的第三个参数入口，浮层内容是
        # TextScaleCard。按钮文案带当前倍率，随步进实时更新。
        self.text_scale_button = self._bar(
            self.top_bar,
            self.top_bar.left_layout,
            "字号/线宽",
            "textsize",
            "字号与线宽：随画布缩放的开关、字号倍率步进与线宽三档",
            indicator=True,
        )
        # 预留最宽文案（130% + 粗档），步进/切档时按钮宽度不变，左簇不横向抖动。
        self.text_scale_button.set_reserved_text("字号/线宽 · 130% · 粗")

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
            COPY_TOOLTIP,
            primary=True,
        )
        # 主按钮忙碌时原位切成「取消复制/取消导出」：预留最宽文案宽度，
        # 换字不换尺寸，顶栏右簇控件不横移。
        self.copy_button.set_reserved_text("取消复制")

        self.top_bar.track_compact(
            self.canvas_menu_button,
            self.text_scale_button,
            self.zoom_percent_button,
            self.refresh_button,
            self.fit_button,
            self.export_button,
            self.copy_button,
        )

    @staticmethod
    def compact_button(
        parent: QWidget,
        text: str,
        kind: str,
        tooltip: str,
    ) -> ExportBarButton:
        """状态栏紧凑入口：复用 22px 语义图标，不显示文字标签。"""

        return ExportBarButton(text, kind, tooltip, variant="status", parent=parent)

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
    ) -> ExportBarButton:
        button = ExportBarButton(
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
