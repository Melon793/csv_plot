"""非模态、单实例导出工作台外壳；画布与标注能力按阶段接入。"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from src.ui.export.ribbon import ExportRibbon
from src.ui.theme import ACCENT, BG, SEP, TEXT_MUTED, TEXT_PRIMARY


RIGHT_PANEL_MIN_WIDTH = 1080


class StepBar(QWidget):
    """三步流程条；A3 只到达“选择范围”，后续步骤不伪装成可交互。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(38)
        self.setAccessibleName("导出步骤：选择范围、调整画布、导出成品；当前第 1 步")

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            centers = [self.width() * (index + 1) / 4.0 for index in range(3)]
            y = 11.0
            painter.setPen(QPen(QColor(SEP), 1.0))
            painter.drawLine(QPointF(centers[0] + 10, y), QPointF(centers[1] - 10, y))
            painter.drawLine(QPointF(centers[1] + 10, y), QPointF(centers[2] - 10, y))
            labels = ("选择范围", "调整画布", "导出成品")
            for index, (center, label) in enumerate(zip(centers, labels)):
                active = index == 0
                painter.setBrush(QColor(ACCENT if active else BG))
                painter.setPen(QPen(QColor(ACCENT if active else SEP), 1.2))
                painter.drawEllipse(QRectF(center - 7, y - 7, 14, 14))
                painter.setPen(QColor("#FFFFFF" if active else TEXT_MUTED))
                font = painter.font()
                font.setPointSizeF(9.0)
                painter.setFont(font)
                painter.drawText(
                    QRectF(center - 7, y - 7, 14, 14),
                    Qt.AlignmentFlag.AlignCenter,
                    str(index + 1),
                )
                painter.setPen(QColor(TEXT_PRIMARY if active else TEXT_MUTED))
                font.setPointSizeF(10.5)
                painter.setFont(font)
                painter.drawText(
                    QRectF(center - 60, 22, 120, 16),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )
        finally:
            painter.end()


def _panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.NoFrame)
    frame.setAutoFillBackground(True)
    palette = frame.palette()
    palette.setColor(frame.backgroundRole(), QColor(BG))
    palette.setColor(frame.foregroundRole(), QColor(TEXT_PRIMARY))
    frame.setPalette(palette)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(10)
    heading = QLabel(title, frame)
    font = heading.font()
    font.setBold(True)
    heading.setFont(font)
    layout.addWidget(heading)
    return frame, layout


def _value(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAccessibleName(text)
    return label


class ExportWorkbench(QWidget):
    """无 parent 的 Qt.Tool；关闭只结束会话并隐藏，不删除外壳。"""

    close_requested = Signal()
    refresh_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("导出工作台")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowMinMaxButtonsHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowModality(Qt.WindowModality.NonModal)
        available = self._available_geometry()
        self.setMinimumSize(
            min(640, max(1, int(available.width()))),
            min(480, max(1, int(available.height()))),
        )
        self.resize(*self._default_size())

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.step_bar = StepBar(self)
        root.addWidget(self.step_bar)

        self.ribbon = ExportRibbon(self)
        self.ribbon.refresh_requested.connect(self.refresh_requested.emit)
        root.addWidget(self.ribbon)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.canvas_placeholder = QFrame(self.splitter)
        self.canvas_placeholder.setAutoFillBackground(True)
        palette = self.canvas_placeholder.palette()
        palette.setColor(self.canvas_placeholder.backgroundRole(), QColor("#F7F8FA"))
        self.canvas_placeholder.setPalette(palette)
        placeholder_layout = QVBoxLayout(self.canvas_placeholder)
        placeholder_layout.setContentsMargins(28, 28, 28, 28)
        self.canvas_message = _value(
            "快照预览将在 A4 接入。\n当前外壳只负责捕获、刷新和关闭导出会话。"
        )
        self.canvas_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        placeholder_layout.addStretch(1)
        placeholder_layout.addWidget(self.canvas_message)
        placeholder_layout.addStretch(1)
        self.splitter.addWidget(self.canvas_placeholder)

        self.right_panel = QFrame(self.splitter)
        self.right_panel.setMinimumWidth(250)
        self.right_panel.setFrameShape(QFrame.Shape.NoFrame)
        panel_layout = QVBoxLayout(self.right_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(8)

        canvas_panel, canvas_layout = _panel("画布")
        self.scope_value = _value("当前子图")
        self.canvas_value = _value("PPT 16:9 默认画布将在 A4 接入")
        canvas_layout.addWidget(self.scope_value)
        canvas_layout.addWidget(self.canvas_value)
        canvas_layout.addStretch(1)
        panel_layout.addWidget(canvas_panel)

        annotation_panel, annotation_layout = _panel("标注")
        self.annotation_value = _value("七类报告标注将在 P0-B 接入")
        annotation_layout.addWidget(self.annotation_value)
        annotation_layout.addStretch(1)
        panel_layout.addWidget(annotation_panel)

        output_panel, output_layout = _panel("输出")
        self.snapshot_value = _value("尚未捕获快照")
        self.output_value = _value("PNG 文件导出将在 A5 接入")
        output_layout.addWidget(self.snapshot_value)
        output_layout.addWidget(self.output_value)
        output_layout.addStretch(1)
        panel_layout.addWidget(output_panel)
        self.splitter.addWidget(self.right_panel)
        self.splitter.setSizes((760, 280))
        root.addWidget(self.splitter, 1)

        self.status_bar = QStatusBar(self)
        self.status_bar.setSizeGripEnabled(False)
        root.addWidget(self.status_bar)
        self._update_panel_visibility()

    @staticmethod
    def _available_geometry() -> QRectF:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
        return QRectF(0, 0, 1200, 800)

    @staticmethod
    def _default_size() -> tuple[int, int]:
        available = ExportWorkbench._available_geometry()
        width = min(
            int(available.width()),
            max(min(640, int(available.width())), int(available.width() * 0.85)),
        )
        height = min(
            int(available.height()),
            max(min(480, int(available.height())), int(available.height() * 0.85)),
        )
        return max(1, width), max(1, height)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._update_panel_visibility()

    def _update_panel_visibility(self) -> None:
        self.right_panel.setVisible(self.width() >= RIGHT_PANEL_MIN_WIDTH)

    def set_snapshot_state(
        self,
        message: str,
        *,
        revision: int | None = None,
        refresh_enabled: bool = True,
    ) -> None:
        self.ribbon.refresh_button.setEnabled(refresh_enabled)
        if revision is None:
            self.snapshot_value.setText("尚未捕获可导出的快照")
            self.canvas_message.setText(
                f"{message}\n\n快照预览将在 A4 接入；刷新可重新尝试捕获。"
            )
        else:
            self.snapshot_value.setText(f"已捕获第 {revision} 版快照")
            self.canvas_message.setText(
                f"{message}\n\n快照预览将在 A4 接入。"
            )
        self.status_bar.showMessage(message)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self.close_requested.emit()
        event.accept()
        self.hide()
