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
        self.base_tooltip = tooltip
        self.setAccessibleName(f"{text}。{tooltip}")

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
        option = self.style_option()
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
            label_rect = QRectF(
                2.0, 47.0 if self.large else 30.0, self.width() - 4.0, 16.0
            )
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
        elif kind in {"window_minus", "window_plus"}:
            painter.drawRect(QRectF(3.5, 5.5, 17, 13))
            sign_y = 12.0
            painter.drawLine(QPointF(7.5, sign_y), QPointF(16.5, sign_y))
            if kind == "window_plus":
                painter.drawLine(QPointF(12.0, 7.5), QPointF(12.0, 16.5))
        elif kind == "window_restore":
            painter.drawRect(QRectF(3.5, 5.5, 13, 12))
            painter.drawPolyline(
                [QPointF(8, 21), QPointF(21, 21), QPointF(21, 8), QPointF(8, 21)]
            )
        else:
            raise ValueError(f"未知 Ribbon 图标：{kind}")
        painter.restore()


class _Group(QFrame):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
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
    source_resize_requested = Signal(float)
    source_restore_requested = Signal()
    tool_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.source_minus_button = self.compact_button(
            self,
            "减小主窗口 10%",
            "window_minus",
            "主窗口每次减小 10%，保持中心并受屏幕与最小尺寸限制",
        )
        self.source_plus_button = self.compact_button(
            self,
            "增大主窗口 10%",
            "window_plus",
            "主窗口每次增大 10%，保持中心并受屏幕可用区域限制",
        )
        self.source_restore_button = self.compact_button(
            self,
            "恢复源窗口",
            "window_restore",
            "只恢复本次工作台会话打开时的主窗口尺寸",
        )
        self.source_minus_button.clicked.connect(
            lambda: self.source_resize_requested.emit(0.9)
        )
        self.source_plus_button.clicked.connect(
            lambda: self.source_resize_requested.emit(1.1)
        )
        self.source_restore_button.clicked.connect(self.source_restore_requested.emit)
        for button in (
            self.source_minus_button,
            self.source_plus_button,
            self.source_restore_button,
        ):
            button.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        annotation_group = _Group("标注工具")
        self.select_button = self._button(
            annotation_group,
            "选择",
            "select",
            "选择和移动标注（V）；拖动角点缩放，Delete 删除",
            large=True,
        )
        self.text_button = self._button(
            annotation_group,
            "文字",
            "text",
            "点击画布就地输入文字（T）；Enter 提交，Esc 取消",
            large=True,
        )
        self.arrow_button = self._button(
            annotation_group,
            "箭头",
            "arrow",
            "拖动绘制箭头（A）；Shift 按 45° 增量吸附方向；箭头头保持固定物理尺寸",
            large=True,
        )
        self.rectangle_button = self._button(
            annotation_group,
            "矩形",
            "rectangle",
            "拖动绘制矩形（R）；Shift 约束正方形；取消拖动不生成标注",
            large=True,
        )
        self.ellipse_button = self._button(
            annotation_group,
            "椭圆",
            "ellipse",
            "拖动绘制椭圆（E）；Shift 约束等宽高；默认单次，可开启连续绘制",
        )
        self.line_button = self._button(
            annotation_group,
            "直线",
            "line",
            "拖动绘制直线（L）；Shift 按 45° 增量吸附方向；默认单次绘制",
        )
        self.polyline_button = self._button(
            annotation_group,
            "折线",
            "polyline",
            "逐点绘制折线（P）；双击或 Enter 完成；选中后双击加点、Alt+点顶点删点",
        )
        self.target_button = self._button(
            annotation_group,
            "标靶",
            "target",
            "点击放置固定尺寸标靶（G）；尺寸在属性面板调整，不随框选缩放",
        )
        for button, tool in (
            (self.select_button, "select"),
            (self.text_button, "text"),
            (self.arrow_button, "arrow"),
            (self.rectangle_button, "rect"),
            (self.ellipse_button, "ellipse"),
            (self.line_button, "line"),
            (self.polyline_button, "polyline"),
            (self.target_button, "target"),
        ):
            button.setCheckable(True)
            button.clicked.connect(
                lambda _checked=False, value=tool: self.tool_requested.emit(value)
            )
        self.select_button.setChecked(True)
        annotation_group.setFixedWidth(annotation_group.sizeHint().width())
        layout.addWidget(annotation_group)
        layout.addStretch(1)

        small_row = QHBoxLayout()
        small_row.setContentsMargins(0, 0, 0, 0)
        small_row.setSpacing(4)
        snapshot_group = _Group("快照")
        self.refresh_button = self._button(
            snapshot_group, "刷新", "refresh", "重新捕获当前源子图"
        )
        self.refresh_button.clicked.connect(self.refresh_requested.emit)
        preview_group = _Group("预览")
        self.fit_button = self._button(
            preview_group, "适应", "fit", "预览适应窗口，不改变成品尺寸"
        )
        self.actual_button = self._button(
            preview_group, "100%", "actual", "按 300 DPI 逻辑像素检查字体和线宽"
        )
        self.checker_button = self._button(
            preview_group, "明暗", "checker", "切换透明背景棋盘格；查看底不进入成品"
        )
        output_group = _Group("输出")
        self.export_button = self._button(
            output_group, "导出", "export", "按当前画布、预览范围和 DPI 导出 PNG 文件"
        )
        self.copy_button = self._button(
            output_group, "复制", "copy", "复制高清 PNG 到剪贴板；P0-B 接入"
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
    def compact_button(
        parent: QWidget,
        text: str,
        kind: str,
        tooltip: str,
    ) -> RibbonButton:
        """状态栏紧凑入口：复用 22 px 语义图标，不显示文字标签。"""

        button = RibbonButton(text, kind, tooltip, parent=parent)
        button.setText("")
        button.setFixedSize(30, 30)
        return button

    @staticmethod
    def _button(group: _Group, text: str, kind: str, tooltip: str, *, large=False):
        button = RibbonButton(text, kind, tooltip, large=large, parent=group)
        group.buttons_layout.addWidget(button)
        return button
