"""导出输出参数、资源估算与最近成品入口。"""

from __future__ import annotations

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.core.export_math import estimate_raster
from src.core.export_models import (
    CanvasSpec,
    ExportSnapshot,
    OutputFormat,
    RasterBudget,
)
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
    elements_changed = Signal(object, object, object)
    open_requested = Signal(str)
    location_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._canvas: CanvasSpec | None = None
        self._snapshot: ExportSnapshot | None = None
        self._busy = False
        self._last_path = ""
        self._budget = RasterBudget()
        self._element_checks: dict[str, QCheckBox] = {}
        self._cursor_checks: dict[tuple[str, str], QCheckBox] = {}
        self._region_checks: dict[tuple[str, int], QCheckBox] = {}
        self._hidden_cursors: set[tuple[str, str]] = set()
        self._hidden_regions: set[tuple[str, int]] = set()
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
        self.elements_button = QPushButton("元素…", self)
        # 浮层宿主是 QDialog：不关 autoDefault 会被 macOS 渲染成蓝色默认按钮
        self.elements_button.setAutoDefault(False)
        self.elements_button.setToolTip(
            "选择进入成品的曲线、图例、标题、轴、网格、游标和区域"
        )
        self.elements_button.setAccessibleName("设置导出包含元素")
        self.elements_button.setEnabled(False)
        self.format_row = QWidget(self)
        format_layout = QHBoxLayout(self.format_row)
        format_layout.setContentsMargins(0, 0, 0, 0)
        format_layout.setSpacing(5)
        format_layout.addWidget(self.format_combo, 1)
        format_layout.addWidget(self.elements_button)
        form.addRow("格式", self.format_row)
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

        self.elements_group = QFrame(self)
        elements_layout = QGridLayout(self.elements_group)
        elements_layout.setContentsMargins(0, 0, 0, 0)
        elements_layout.setSpacing(5)
        element_labels = (
            ("curves", "曲线"),
            ("legend", "图例"),
            ("title", "标题"),
            ("axes", "坐标轴"),
            ("grid", "网格"),
            ("cursors", "游标"),
            ("regions", "标记区域"),
        )
        for index, (element, label) in enumerate(element_labels):
            check = QCheckBox(label, self.elements_group)
            check.setObjectName(f"element-{element}")
            check.setChecked(True)
            check.toggled.connect(self._on_element_toggled)
            self._element_checks[element] = check
            elements_layout.addWidget(check, index // 2, index % 2)

        self.items_container = QWidget(self)
        self.items_layout = QVBoxLayout(self.items_container)
        self.items_layout.setContentsMargins(0, 0, 0, 0)
        self.items_layout.setSpacing(3)
        self.items_container.hide()
        self.elements_dialog = QDialog(self, Qt.WindowType.Tool)
        self.elements_dialog.setWindowTitle("包含元素")
        self.elements_dialog.setModal(False)
        dialog_layout = QVBoxLayout(self.elements_dialog)
        dialog_layout.setContentsMargins(10, 10, 10, 10)
        dialog_layout.setSpacing(7)
        hint = QLabel("取消勾选的元素不会进入预览和成品。", self.elements_dialog)
        hint.setWordWrap(True)
        dialog_layout.addWidget(hint)
        dialog_layout.addWidget(self.elements_group)
        dialog_layout.addWidget(self.items_container)
        dialog_layout.addStretch(1)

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
        self.elements_button.clicked.connect(self._show_elements_dialog)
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
    def budget(self) -> RasterBudget:
        return self._budget

    @property
    def include_elements(self) -> frozenset[str]:
        return frozenset(
            element
            for element, check in self._element_checks.items()
            if check.isChecked()
        )

    @property
    def hidden_cursors(self) -> frozenset[tuple[str, str]]:
        return frozenset(self._hidden_cursors)

    @property
    def hidden_regions(self) -> frozenset[tuple[str, int]]:
        return frozenset(self._hidden_regions)

    @property
    def can_copy(self) -> bool:
        if self._canvas is None or self._busy:
            return False
        return estimate_raster(self._canvas.size, self.dpi, self._budget).within_budget

    @property
    def can_export(self) -> bool:
        if self._canvas is None or self._busy:
            return False
        return (
            self.format == OutputFormat.SVG
            or estimate_raster(self._canvas.size, self.dpi, self._budget).within_budget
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

    def load_include_elements(self, elements: frozenset[str]) -> None:
        for element, check in self._element_checks.items():
            check.blockSignals(True)
            check.setChecked(element in elements)
            check.blockSignals(False)
        self._update_item_controls_enabled()

    def set_budget(self, budget: RasterBudget) -> None:
        self._budget = budget
        self._update_estimate()

    def set_canvas(self, canvas: CanvasSpec | None) -> None:
        self._canvas = canvas
        self._update_estimate()

    def set_snapshot(self, snapshot: ExportSnapshot | None) -> None:
        self._snapshot = snapshot
        cursor_keys: list[tuple[str, str]] = []
        region_keys: list[tuple[str, int]] = []
        if snapshot is not None:
            for plot in snapshot.plots:
                if plot.show_cursors:
                    cursor_keys.extend(
                        (plot.plot_id, cursor.slot)
                        for cursor in plot.cursors
                        if cursor.visible
                    )
                if plot.show_regions:
                    region_keys.extend(
                        (plot.plot_id, index)
                        for index, region in enumerate(plot.regions)
                        if region.visible
                    )
        self._hidden_cursors.intersection_update(cursor_keys)
        self._hidden_regions.intersection_update(region_keys)
        while self.items_layout.count():
            item = self.items_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._cursor_checks.clear()
        self._region_checks.clear()
        for key in cursor_keys:
            plot_id, slot = key
            check = QCheckBox(f"{plot_id} · 游标 {slot}", self.items_container)
            check.setObjectName(f"cursor-{plot_id}-{slot}")
            check.setChecked(key not in self._hidden_cursors)
            check.toggled.connect(
                lambda _checked, item_key=key: self._on_cursor_toggled(item_key)
            )
            self._cursor_checks[key] = check
            self.items_layout.addWidget(check)
        for key in region_keys:
            plot_id, index = key
            check = QCheckBox(f"{plot_id} · 区域 {index + 1}", self.items_container)
            check.setObjectName(f"region-{plot_id}-{index}")
            check.setChecked(key not in self._hidden_regions)
            check.toggled.connect(
                lambda _checked, item_key=key: self._on_region_toggled(item_key)
            )
            self._region_checks[key] = check
            self.items_layout.addWidget(check)
        self.items_container.setVisible(bool(cursor_keys or region_keys))
        self._update_item_controls_enabled()

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self.elements_dialog.close()
        self.dpi_combo.setEnabled(not busy)
        self.custom_dpi_spin.setEnabled(not busy)
        self.format_combo.setEnabled(not busy)
        self.elements_group.setEnabled(not busy)
        self._update_item_controls_enabled()
        self._update_dpi_visibility()
        self._update_estimate()

    def set_last_result(self, path: str, *, visible: bool) -> None:
        # 失败的导出不覆盖上一次成功路径：打开/所在位置仍应指向成功产物。
        if visible and path:
            self._last_path = path
        for button in (self.open_button, self.location_button):
            button.setVisible(visible and bool(path))

    def reset_session_state(self) -> None:
        """清空会话级结果（切源/关窗），避免旧路径与弹窗跟随新会话。"""

        self._last_path = ""
        self.open_button.setVisible(False)
        self.location_button.setVisible(False)
        self.elements_dialog.close()
        self.set_busy(False)

    def open_last(self) -> None:
        if self._last_path:
            self.open_requested.emit(self._last_path)

    def open_last_location(self) -> None:
        if self._last_path:
            self.location_requested.emit(self._last_path)

    def _show_elements_dialog(self) -> None:
        # Tool 层窗口：必须跟着工作台浮层抬升，否则会被浮层压在下面看不见
        self.elements_dialog.show()
        self.elements_dialog.raise_()
        self.elements_dialog.activateWindow()

    def _on_element_toggled(self) -> None:
        self._update_item_controls_enabled()
        self.elements_changed.emit(
            self.include_elements,
            self.hidden_cursors,
            self.hidden_regions,
        )

    def _on_cursor_toggled(self, key: tuple[str, str]) -> None:
        check = self._cursor_checks.get(key)
        if check is None:
            return
        if check.isChecked():
            self._hidden_cursors.discard(key)
        else:
            self._hidden_cursors.add(key)
        self.elements_changed.emit(
            self.include_elements,
            self.hidden_cursors,
            self.hidden_regions,
        )

    def _on_region_toggled(self, key: tuple[str, int]) -> None:
        check = self._region_checks.get(key)
        if check is None:
            return
        if check.isChecked():
            self._hidden_regions.discard(key)
        else:
            self._hidden_regions.add(key)
        self.elements_changed.emit(
            self.include_elements,
            self.hidden_cursors,
            self.hidden_regions,
        )

    def _update_item_controls_enabled(self) -> None:
        include_elements = self.include_elements
        self.elements_button.setEnabled(self._snapshot is not None and not self._busy)
        for check in self._cursor_checks.values():
            check.setEnabled(not self._busy and "cursors" in include_elements)
        for check in self._region_checks.values():
            check.setEnabled(not self._busy and "regions" in include_elements)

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
            estimate = estimate_raster(self._canvas.size, self.dpi, self._budget)
            suffix = (
                "" if estimate.within_budget else "；当前 DPI 下复制 PNG 超出资源预算"
            )
            self.estimate_value.setText(
                f"{self._canvas.size.width_mm:g} × {self._canvas.size.height_mm:g} mm；"
                "矢量图元不适用 DPI 与光栅资源预算；"
                f"复制仍按 {self.dpi:g} DPI 的 PNG 预算估算{suffix}"
            )
        else:
            estimate = estimate_raster(self._canvas.size, self.dpi, self._budget)
            planned_mib = estimate.planned_bytes / (1024 * 1024)
            suffix = "" if estimate.within_budget else "；超出资源预算，请降低 DPI"
            self.estimate_value.setText(
                f"{estimate.width_px} × {estimate.height_px} px；"
                f"绘制及处理预算约 {planned_mib:.1f} MiB{suffix}"
            )
