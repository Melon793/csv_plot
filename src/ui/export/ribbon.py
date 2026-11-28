"""导出工作台两行 Ribbon：原生按钮壳、DPR 无关的矢量语义图标。"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QStyle,
    QStyleOptionToolButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.theme import ACCENT, TEXT_MUTED, TEXT_PRIMARY


LARGE_ICON_SIZE = 38
SMALL_ICON_SIZE = 22


class RibbonButton(QToolButton):
    """图标+文字由矢量层绘制，按钮壳仍交给当前平台 QStyle。"""

    def __init__(
        self,
        text: str,
        icon_kind: str,
        tooltip: str,
        *,
        large: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.icon_kind = icon_kind
        self.large = large
        self.icon_size = LARGE_ICON_SIZE if large else SMALL_ICON_SIZE
        self.setText(text)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setAutoRaise(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedSize(78, 68) if large else self.setFixedSize(68, 46)
        self.setToolTip(tooltip)
        self.setAccessibleName(f"{text}。{tooltip}")

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        option = QStyleOptionToolButton()
        option.initFrom(self)
        option.toolButtonStyle = self.toolButtonStyle()
        option.features = QStyleOptionToolButton.ToolButtonFeature.None_
        if self.menu() is not None:
            option.features |= QStyleOptionToolButton.ToolButtonFeature.MenuButtonPopup
        if self.autoRaise():
            option.state |= QStyle.StateFlag.State_Raised
        painter = QPainter(self)
        try:
            self.style().drawComplexControl(
                QStyle.ComplexControl.CC_ToolButton, option, painter, self
            )
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            enabled = self.isEnabled()
            color = QColor(ACCENT if enabled else TEXT_MUTED)
            if enabled and (self.underMouse() or self.isChecked()):
                color = QColor(TEXT_PRIMARY)
            icon_y = 6.0 if self.large else 5.0
            self._paint_icon(
                painter,
                (self.width() - self.icon_size) / 2.0,
                icon_y,
                color,
            )
            label_color = QColor(TEXT_PRIMARY if enabled else TEXT_MUTED)
            painter.setPen(label_color)
            font = QFont(self.font())
            font.setPointSizeF(10.5)
            painter.setFont(font)
            label_rect = QRectF(2.0, 47.0 if self.large else 30.0, self.width() - 4.0, 16.0)
            painter.drawText(
                label_rect,
                Qt.AlignmentFlag.AlignCenter,
                self.fontMetrics().elidedText(
                    self.text(), Qt.TextElideMode.ElideRight, int(label_rect.width())
                ),
            )
        finally:
            painter.end()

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
        pen = QPen(color, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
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
        elif kind == "refresh":
            path = QPainterPath()
            path.arcTo(QRectF(4, 4, 16, 16), 35.0, 275.0)
            painter.drawPath(path)
            painter.drawPolyline([QPointF(4, 8), QPointF(4, 3), QPointF(9, 4)])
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
        else:
            raise ValueError(f"未知 Ribbon 图标：{kind}")
        painter.restore()


class _Group(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 3, 8, 3)
        layout.setSpacing(1)
        caption = QLabel(title, self)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        caption.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(2)
        layout.addLayout(buttons)
        layout.addWidget(caption)
        self.buttons_layout = buttons


class ExportRibbon(QWidget):
    """两行工具区；尚未接入的工具保持禁用并写明适用阶段。"""

    refresh_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        annotation_group = _Group("标注工具（P0-B）")
        self.select_button = self._button(
            annotation_group, "选择", "select", "选择和移动标注；P0-B 接入", large=True
        )
        self.text_button = self._button(
            annotation_group, "文字", "text", "添加文字标注；P0-B 接入", large=True
        )
        self.arrow_button = self._button(
            annotation_group, "箭头", "arrow", "添加箭头标注；P0-B 接入", large=True
        )
        self.rectangle_button = self._button(
            annotation_group, "矩形", "rectangle", "添加矩形标注；P0-B 接入", large=True
        )
        for button in (
            self.select_button,
            self.text_button,
            self.arrow_button,
            self.rectangle_button,
        ):
            button.setEnabled(False)
        layout.addWidget(annotation_group)

        small_row = QHBoxLayout()
        small_row.setContentsMargins(0, 0, 0, 0)
        small_row.setSpacing(4)
        snapshot_group = _Group("快照")
        self.refresh_button = self._button(
            snapshot_group, "刷新", "refresh", "重新捕获当前源子图"
        )
        self.refresh_button.clicked.connect(self.refresh_requested.emit)
        preview_group = _Group("预览（A4）")
        self.fit_button = self._button(
            preview_group, "适应", "fit", "预览适应窗口，不改变成品尺寸"
        )
        self.actual_button = self._button(
            preview_group, "100%", "actual", "按 300 DPI 逻辑像素检查字体和线宽"
        )
        self.checker_button = self._button(
            preview_group, "明暗", "checker", "切换透明背景棋盘格；查看底不进入成品"
        )
        output_group = _Group("输出（A5）")
        self.export_button = self._button(
            output_group, "导出", "export", "导出 PNG 文件；A5 接入"
        )
        self.copy_button = self._button(
            output_group, "复制", "copy", "复制高清 PNG；A5 接入"
        )
        for button in (
            self.fit_button,
            self.actual_button,
            self.checker_button,
            self.export_button,
            self.copy_button,
        ):
            button.setEnabled(False)
        for group in (snapshot_group, preview_group, output_group):
            small_row.addWidget(group)
        small_row.addStretch(1)
        layout.addLayout(small_row)

    @staticmethod
    def _button(group: _Group, text: str, kind: str, tooltip: str, *, large=False):
        button = RibbonButton(text, kind, tooltip, large=large, parent=group)
        group.buttons_layout.addWidget(button)
        return button
