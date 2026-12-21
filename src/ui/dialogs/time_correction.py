"""时间修正对话框"""

from __future__ import annotations
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QPushButton,
    QHBoxLayout,
    QDoubleSpinBox,
)

from src.core.config import X_AXIS_FACTOR_MAX, X_AXIS_FACTOR_MIN
from src.ui import window_placement


class TimeCorrectionDialog(QDialog):
    """
    时间校正对话框类
    用于校正时间序列数据的时间偏移和漂移
    提供时间同步和数据对齐功能
    """

    def __init__(self, cur_factor=1.0, cur_offset=0.0, parent=None):
        super().__init__(parent)
        self.setWindowTitle("时间修正")

        form = QFormLayout(self)

        self.factor_spin = QDoubleSpinBox()
        # 范围与状态栏 x 轴抽屉同源，见 config.X_AXIS_FACTOR_MIN 的说明
        self.factor_spin.setRange(X_AXIS_FACTOR_MIN, X_AXIS_FACTOR_MAX)
        self.factor_spin.setValue(cur_factor)
        self.factor_spin.setDecimals(6)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-1e9, 1e9)
        self.offset_spin.setValue(cur_offset)
        self.offset_spin.setDecimals(6)

        form.addRow("比例因子:", self.factor_spin)
        form.addRow("偏移量:", self.offset_spin)

        btns = QHBoxLayout()
        ok_btn = QPushButton("确定")
        cancel_btn = QPushButton("取消")
        btns.addWidget(ok_btn)
        btns.addWidget(cancel_btn)
        form.addRow(btns)

        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)
        QTimer.singleShot(0, lambda: self.factor_spin.selectAll())

        # 布局尺寸落定后一次性恢复/居中，构造即定位（模态 exec 前完成）
        layout = self.layout()
        if layout is not None:
            layout.activate()
        self.adjustSize()
        parent = self.parent()
        geom = (
            getattr(parent, "time_correction_geometry", None)
            if parent is not None
            else None
        )
        if geom is not None and window_placement.restore_geometry_on_screen(
            self, geom, allow_maximized=False
        ):
            return
        # 离屏快照经 restoreGeometry 失败后可能残留异常尺寸，居中前重新按布局定尺。
        self.adjustSize()
        window_placement.center_window_on_parent(self, parent)

    def values(self):
        return self.factor_spin.value(), self.offset_spin.value()

    def _save_geometry(self) -> None:
        if self.isMinimized():
            return
        parent = self.parent()
        if parent is not None:
            parent.time_correction_geometry = self.saveGeometry()

    def done(self, result):
        # 确定/取消/Esc 走 done() → hide()，不触发 closeEvent。
        self._save_geometry()
        super().done(result)

    def closeEvent(self, event):
        self._save_geometry()
        super().closeEvent(event)
