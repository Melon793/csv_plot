"""
PlotContainerWidget —— 包装单个 Plot，负责显示拖拽提示

此组件从 csv_plot_pyqt6.py 中迁移而来，保持原有功能不变，
仅做位置调整以符合模块化结构。
"""

from __future__ import annotations
from typing import Any
from uuid import uuid4
from PySide6.QtWidgets import QWidget, QSizePolicy, QVBoxLayout
from PySide6.QtCore import QMargins, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen

from src.ui import theme
from src.ui.drag_visuals import DragIndicatorOverlay


class _EditorFocusOverlay(QWidget):
    """当前被变量编辑器瞄准的子图高亮外框（不拦鼠标、不改布局）。"""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.hide()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            pen = QPen(QColor(theme.ACCENT), 2)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            painter.drawRoundedRect(rect, 4.0, 4.0)
        finally:
            painter.end()


class PlotContainerWidget(QWidget):
    """包装单个 Plot, 负责显示拖拽提示"""

    def __init__(self, plot_widget: Any, parent=None):
        super().__init__(parent)
        self.plot_widget = plot_widget
        # 导出身份只跟容器生命周期绑定，不随页签索引或首曲线变化。
        self.export_plot_id = uuid4().hex
        # 设置容器的大小策略，允许拉伸
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        # 下边距 3px：压缩单元格底部留白；右侧保持 5px 不变
        layout.setContentsMargins(QMargins(0, 0, 5, 3))
        layout.setSpacing(0)
        layout.addWidget(plot_widget, 1)  # 拉伸因子1，让plot占用所有空间
        self._editor_focused = False
        self._editor_focus_overlay = _EditorFocusOverlay(self)
        self._init_indicator()

    def _init_indicator(self):
        self._indicator = DragIndicatorOverlay(self)
        self._indicator.hide()

    def set_editor_focused(self, active: bool) -> None:
        """设置/取消「当前变量编辑器正在编辑本子图」的视觉锚点框。"""
        active = bool(active)
        self._editor_focused = active
        if active:
            self._editor_focus_overlay.setGeometry(self.rect())
            self._editor_focus_overlay.show()
            self._editor_focus_overlay.raise_()
            if self._indicator.isVisible():
                self._indicator.raise_()
        else:
            self._editor_focus_overlay.hide()

    def is_editor_focused(self) -> bool:
        return self._editor_focused

    def _build_indicator_text(self, _var_names: list[str]) -> str:
        """构建拖拽指示文本。非 Shift 路径统一返回固定文本。"""
        return "释放以添加"

    def show_drag_indicator(
        self, var_names: list[str] | None = None, text_override: str | None = None
    ):
        text = text_override or self._build_indicator_text(var_names or [])
        self._indicator.set_content(text)
        self._indicator.setGeometry(self.rect())
        self._indicator.raise_()
        self._indicator.show()

    def hide_drag_indicator(self):
        self._indicator.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._editor_focus_overlay.isVisible():
            self._editor_focus_overlay.setGeometry(self.rect())
        if self._indicator.isVisible():
            self._indicator.setGeometry(self.rect())
