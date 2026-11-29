"""导出输出参数、资源估算与最近成品入口。"""

from __future__ import annotations

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.core.export_math import estimate_raster
from src.core.export_models import CanvasSpec, OutputFormat
from src.ui.theme import TEXT_MUTED


DPI_PRESETS = (150.0, 220.0, 300.0, 600.0)


class OfficeNotice(QWidget):
    """复制或导出成功后的非阻塞 Office 使用说明。"""

    dismissed_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dismissed = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(5)
        self.header_button = QToolButton(self)
        self.header_button.setText("Office 清晰度提示")
        self.header_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.header_button.setCheckable(True)
        self.header_button.setAccessibleName("展开或收起 Office 清晰度提示")
        root.addWidget(self.header_button)

        self.content = QFrame(self)
        content_layout = QVBoxLayout(self.content)
        content_layout.setContentsMargins(8, 6, 8, 6)
        content_layout.setSpacing(5)
        text = QLabel(
            "• Word/Excel：在“图像大小和质量”中选择“高保真”或“不压缩图像”。\n"
            "• SVG 接收方不支持时，请改用 PNG。\n"
            "• 300 DPI 表示源图质量，不保证 Office 插入后的最终清晰度。\n"
            "• 透明背景在深色文稿上可能不易读，可在“画布”中切换白色背景。\n"
            "• 输出为静态图片，不随 CSV 更新。\n"
            "• Office 粘贴后的显示尺寸由目标文稿决定。",
            self.content,
        )
        text.setWordWrap(True)
        text.setStyleSheet(f"color: {TEXT_MUTED};")
        content_layout.addWidget(text)
        self.dismiss_check = QCheckBox("不再提示", self.content)
        self.dismiss_check.toggled.connect(self._on_dismiss_changed)
        content_layout.addWidget(self.dismiss_check)
        self.header_button.toggled.connect(self.content.setVisible)
        root.addWidget(self.content)
        self.content.hide()
        self.hide()

    @property
    def is_dismissed(self) -> bool:
        return self._dismissed

    def show_notice(self) -> None:
        if not self._dismissed:
            self.show()

    def set_dismissed(self, dismissed: bool) -> None:
        self._dismissed = dismissed
        self.dismiss_check.blockSignals(True)
        self.dismiss_check.setChecked(dismissed)
        self.dismiss_check.blockSignals(False)
        if dismissed:
            self.hide()

    def _on_dismiss_changed(self, checked: bool) -> None:
        self.set_dismissed(checked)
        if not checked:
            self.show_notice()
        self.dismissed_changed.emit(checked)


class OutputPanel(QWidget):
    """PNG/SVG 输出参数、资源估算与最近成品入口。"""

    dpi_changed = Signal(float)
    format_changed = Signal(object)
    open_requested = Signal(str)
    location_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._canvas: CanvasSpec | None = None
        self._busy = False
        self._last_path = ""
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(7)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(7)
        self.format_combo = QComboBox(self)
        self.format_combo.addItem("PNG 图像", OutputFormat.PNG.value)
        self.format_combo.addItem("SVG 矢量图", OutputFormat.SVG.value)
        self.format_combo.setAccessibleName("导出格式")
        form.addRow("格式", self.format_combo)
        self.dpi_combo = QComboBox(self)
        for dpi in DPI_PRESETS:
            self.dpi_combo.addItem(f"{dpi:g} DPI", dpi)
        self.dpi_combo.addItem("自定义", None)
        self.dpi_combo.setCurrentIndex(2)
        self.dpi_combo.setAccessibleName("导出分辨率")
        form.addRow("分辨率", self.dpi_combo)
        self.custom_dpi_spin = QDoubleSpinBox(self)
        self.custom_dpi_spin.setDecimals(1)
        self.custom_dpi_spin.setRange(1.0, 2400.0)
        self.custom_dpi_spin.setValue(300.0)
        self.custom_dpi_spin.setSuffix(" DPI")
        self.custom_dpi_spin.setLocale(
            QLocale(QLocale.Language.C, QLocale.Country.UnitedStates)
        )
        self.custom_dpi_spin.setKeyboardTracking(False)
        self.custom_dpi_spin.setAccessibleName("自定义导出分辨率")
        self.form = form
        form.addRow("自定义 DPI", self.custom_dpi_spin)
        root.addLayout(form)
        self.custom_dpi_spin.hide()
        self.form.labelForField(self.custom_dpi_spin).hide()

        self.estimate_value = QLabel("捕获快照后估算输出资源", self)
        self.estimate_value.setWordWrap(True)
        self.estimate_value.setStyleSheet(f"color: {TEXT_MUTED};")
        root.addWidget(self.estimate_value)
        self.office_notice = OfficeNotice(self)
        root.addWidget(self.office_notice)
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(5)
        self.open_button = QPushButton("打开文件", self)
        self.location_button = QPushButton("所在位置", self)
        for button in (self.open_button, self.location_button):
            actions.addWidget(button)
            button.hide()
        root.addLayout(actions)
        root.addStretch(1)

        self.dpi_combo.currentIndexChanged.connect(self._on_dpi_preset)
        self.format_combo.currentIndexChanged.connect(self._on_format_changed)
        self.custom_dpi_spin.valueChanged.connect(self._on_custom_dpi)
        self.open_button.clicked.connect(self.open_last)
        self.location_button.clicked.connect(self.open_last_location)
        self._update_dpi_visibility()

    @property
    def format(self) -> OutputFormat:
        return OutputFormat(self.format_combo.currentData())

    @property
    def dpi(self) -> float:
        preset = self.dpi_combo.currentData()
        return float(preset if preset is not None else self.custom_dpi_spin.value())

    @property
    def can_copy(self) -> bool:
        if self._canvas is None or self._busy:
            return False
        return estimate_raster(self._canvas.size, self.dpi).within_budget

    @property
    def can_export(self) -> bool:
        if self._canvas is None or self._busy:
            return False
        return (
            self.format == OutputFormat.SVG
            or estimate_raster(self._canvas.size, self.dpi).within_budget
        )

    def load_format(self, value: object) -> None:
        try:
            output_format = OutputFormat(value)
        except (TypeError, ValueError):
            output_format = OutputFormat.PNG
        self.format_combo.setCurrentIndex(
            self.format_combo.findData(output_format.value)
        )

    def load_dpi(self, value: object) -> None:
        """恢复单值 DPI；损坏或越界的设置回退到 300。"""

        try:
            dpi = float(value)
        except (TypeError, ValueError):
            dpi = 300.0
        if not 1.0 <= dpi <= 2400.0:
            dpi = 300.0
        preset = self.dpi_combo.findData(dpi)
        if preset >= 0:
            self.dpi_combo.setCurrentIndex(preset)
        else:
            self.dpi_combo.setCurrentIndex(self.dpi_combo.count() - 1)
            self.custom_dpi_spin.setValue(dpi)
        self._update_dpi_visibility()
        self._update_estimate()

    def set_canvas(self, canvas: CanvasSpec | None) -> None:
        self._canvas = canvas
        self._update_estimate()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.dpi_combo.setEnabled(not busy)
        self.custom_dpi_spin.setEnabled(not busy)
        self.format_combo.setEnabled(not busy)
        self._update_dpi_visibility()
        self._update_estimate()

    def set_last_result(self, path: str, *, visible: bool) -> None:
        self._last_path = path
        for button in (self.open_button, self.location_button):
            button.setVisible(visible and bool(path))

    def open_last(self) -> None:
        if self._last_path:
            self.open_requested.emit(self._last_path)

    def open_last_location(self) -> None:
        if self._last_path:
            self.location_requested.emit(self._last_path)

    def _on_dpi_preset(self, index: int) -> None:
        custom = self.dpi_combo.currentData() is None
        self.custom_dpi_spin.setVisible(custom)
        self.form.labelForField(self.custom_dpi_spin).setVisible(custom)
        self.dpi_changed.emit(self.dpi)
        self._update_estimate()

    def _on_format_changed(self, _index: int) -> None:
        self._update_dpi_visibility()
        self.format_changed.emit(self.format)
        self._update_estimate()

    def _update_dpi_visibility(self) -> None:
        is_svg = self.format == OutputFormat.SVG
        self.dpi_combo.setVisible(not is_svg)
        self.custom_dpi_spin.setVisible(
            not is_svg and self.dpi_combo.currentData() is None
        )
        label = self.form.labelForField(self.dpi_combo)
        label.setVisible(not is_svg)
        custom_label = self.form.labelForField(self.custom_dpi_spin)
        custom_label.setVisible(not is_svg and self.dpi_combo.currentData() is None)

    def _on_custom_dpi(self, value: float) -> None:
        self.dpi_changed.emit(value)
        self._update_estimate()

    def _update_estimate(self) -> None:
        if self._canvas is None:
            self.estimate_value.setText("捕获快照后估算输出资源")
        elif self.format == OutputFormat.SVG:
            estimate = estimate_raster(self._canvas.size, self.dpi)
            suffix = (
                "" if estimate.within_budget else "；当前 DPI 下复制 PNG 超出资源预算"
            )
            self.estimate_value.setText(
                f"{self._canvas.size.width_mm:g} × {self._canvas.size.height_mm:g} mm；"
                "矢量图元不适用 DPI 与光栅资源预算；"
                f"复制仍按 {self.dpi:g} DPI 的 PNG 预算估算{suffix}"
            )
        else:
            estimate = estimate_raster(self._canvas.size, self.dpi)
            planned_mib = estimate.planned_bytes / (1024 * 1024)
            suffix = "" if estimate.within_budget else "；超出资源预算，请降低 DPI"
            self.estimate_value.setText(
                f"{estimate.width_px} × {estimate.height_px} px；"
                f"绘制及处理预算约 {planned_mib:.1f} MiB{suffix}"
            )
