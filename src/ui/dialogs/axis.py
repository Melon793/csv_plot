"""坐标轴设置对话框"""

from __future__ import annotations
import math

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QMessageBox,
    QLabel,
)
from src.core.config import DEFAULT_PADDING_VAL_X, DEFAULT_PADDING_VAL_Y
from src.ui import theme

# 坐标轴对话框一次最多接受的固定刻度数量（数量级检查与提示文案共用）。
AXIS_DIALOG_MAX_TICKS = 1000


class AxisDialog(QDialog):
    """
    坐标轴设置对话框类
    用于配置图表的坐标轴参数，包括范围、标签、刻度等
    提供直观的图形界面来调整轴属性
    """

    def __init__(self, axis, view_box, axis_type: str, plot_widget, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"调整 {axis_type} 轴")
        self.axis = axis
        self.view_box = view_box
        self.axis_type = axis_type
        self.plot_widget = plot_widget
        # D14：锁定时 X 档输入禁用+行内小注；入口保留（Y 档可用），
        # 不撤入口。标志读 plot 级广播位，getattr 防替身缺属性
        self._x_locked = axis_type == "X" and bool(
            getattr(plot_widget, "_x_mouse_locked", False)
        )

        # 创建输入字段
        self.min_input = QLineEdit(
            str(view_box.viewRange()[0 if axis_type == "X" else 1][0])
        )
        self.max_input = QLineEdit(
            str(view_box.viewRange()[0 if axis_type == "X" else 1][1])
        )
        self.tick_count_input = QLineEdit()
        self.tick_count_input.setPlaceholderText("留空自动计算")

        # 创建布局
        layout = QFormLayout()
        layout.addRow("最小值:", self.min_input)
        layout.addRow("最大值:", self.max_input)
        if self._x_locked:
            self.min_input.setEnabled(False)
            self.max_input.setEnabled(False)
            note = QLabel("X 轴可见范围已锁定")
            note.setStyleSheet(theme.muted_text())
            layout.addRow("", note)
        tick_label = QLabel("刻度数量:")
        layout.addRow(tick_label, self.tick_count_input)
        tick_label.setVisible(False)
        self.tick_count_input.setVisible(False)

        # 确定和取消按钮
        button_layout = QVBoxLayout()
        ok_button = QPushButton("确定")
        ok_button.clicked.connect(self.apply_changes)
        cancel_button = QPushButton("取消")
        cancel_button.clicked.connect(self.reject)
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)

        main_layout = QVBoxLayout()
        main_layout.addLayout(layout)
        main_layout.addLayout(button_layout)
        self.setLayout(main_layout)

        # 添加全选第一个文本框的功能
        QTimer.singleShot(0, lambda: self.min_input.selectAll())

    def apply_changes(self):
        if self._x_locked:
            # D14：锁定 X 档不写范围（输入已禁用，确定=关闭，不改 X）
            self.accept()
            return
        try:
            min_val = float(self.min_input.text().strip())
            max_val = float(self.max_input.text().strip())
        except ValueError:
            QMessageBox.warning(
                self, "错误", "请输入有效的数值（最小值、最大值、刻度数量）"
            )
            return

        if not (math.isfinite(min_val) and math.isfinite(max_val)):
            self._warn_invalid_numbers()
            return
        if min_val >= max_val:
            QMessageBox.warning(self, "错误", "最小值必须小于最大值")
            return
        delta = max_val - min_val
        if not (math.isfinite(delta) and delta > 0):
            self._warn_invalid_numbers()
            return

        # 处理刻度数量：先做上限比较，再预构造刻度列表
        tick_count_text = self.tick_count_input.text().strip()
        if tick_count_text:
            try:
                tick_count = int(tick_count_text)
            except ValueError:
                self._warn_invalid_numbers()
                return
            if tick_count < 2:
                QMessageBox.warning(self, "错误", "刻度数量必须大于等于 2")
                return
            if tick_count > AXIS_DIALOG_MAX_TICKS:
                QMessageBox.warning(
                    self,
                    "错误",
                    f"刻度数量不能超过 {AXIS_DIALOG_MAX_TICKS}",
                )
                return
        else:
            tick_count = None  # 自动

        # 先全验证并预构造刻度/标签，暂不写入视图和坐标轴
        ticks = None
        if tick_count is not None:
            step = delta / (tick_count - 1)
            if not (math.isfinite(step) and step > 0):
                self._warn_invalid_numbers()
                return
            ticks = [
                (min_val + i * step, str(round(min_val + i * step, 6)))
                for i in range(tick_count)
            ]
            for value, label in ticks:
                if not math.isfinite(value) or not self._is_finite_label(label):
                    self._warn_invalid_numbers()
                    return

        # 全部验证通过后才一次性写入：写入阶段的 Qt/pyqtgraph 异常不吞
        if self.axis_type == "X":
            self.view_box.setXRange(min_val, max_val, padding=DEFAULT_PADDING_VAL_X)
        else:
            self.view_box.setYRange(min_val, max_val, padding=DEFAULT_PADDING_VAL_Y)
        if ticks is not None:
            self.axis.setTicks([ticks])
        else:
            self.axis.setTicks(None)
        self.accept()

    def _warn_invalid_numbers(self):
        # 保留原有文案与标题
        QMessageBox.warning(
            self, "错误", "请输入有效的数值（最小值、最大值、刻度数量）"
        )

    @staticmethod
    def _is_finite_label(label: str) -> bool:
        try:
            return math.isfinite(float(label))
        except (ValueError, OverflowError):
            return False
