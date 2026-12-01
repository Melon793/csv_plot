"""B2 当前标注属性与固定预设；不暴露样式自由矩阵。"""

from __future__ import annotations

from PySide6.QtCore import QLocale, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.report_annotation import (
    DEFAULT_MARKER_SIZE_PT,
    MARKER_SIZE_RANGE_PT,
    ReportAnnotation,
)
from src.ui.export.annotation_controller import PRESETS, TOOL_LABELS
from src.ui.export.style_options import alpha_to_percent, percent_to_alpha
from src.ui.theme import TEXT_MUTED


class AnnotationPanel(QWidget):
    changed = Signal(dict)
    preset_requested = Signal(str)
    continuous_requested = Signal(bool)
    anchor_requested = Signal(str)
    delete_requested = Signal()
    undo_requested = Signal()
    redo_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._selected: ReportAnnotation | None = None
        self._updating = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(7)
        self.summary = QLabel("选择标注后编辑属性", self)
        self.summary.setStyleSheet(f"color: {TEXT_MUTED};")
        self.summary.setAccessibleName("当前标注")
        root.addWidget(self.summary)
        self.continuous_check = QCheckBox("连续绘制", self)
        self.continuous_check.setMinimumHeight(20)
        self.continuous_check.setToolTip("默认单次绘制；开启后保持当前几何工具")
        self.continuous_check.setAccessibleName("连续绘制模式")
        root.addWidget(self.continuous_check)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(7)
        self.preset_combo = QComboBox(self)
        self.preset_combo.addItem("无预设", "")
        for index, (label, _values) in enumerate(PRESETS, 1):
            self.preset_combo.addItem(label, f"preset-{index}")
        self.preset_combo.setAccessibleName("标注样式预设")
        form.addRow("预设", self.preset_combo)

        self.anchor_combo = QComboBox(self)
        self.anchor_combo.addItem("数据锚：跟随数据点", "data")
        self.anchor_combo.addItem("画布锚：固定在画布", "canvas")
        self.anchor_combo.setToolTip(
            "切换时保持当前画面位置；超出画布的数据点不能转为画布锚"
        )
        self.anchor_combo.setAccessibleName("标注锚定方式")
        form.addRow("锚定", self.anchor_combo)

        self.text_edit = QLineEdit(self)
        self.text_edit.setMaxLength(500)
        self.text_edit.setAccessibleName("标注文字内容")
        form.addRow("文字", self.text_edit)
        self.text_label = form.labelForField(self.text_edit)

        self.color_button = QPushButton("描边色", self)
        self.color_button.setAccessibleName("标注描边色")
        form.addRow("颜色", self.color_button)
        self.width_spin = QDoubleSpinBox(self)
        self.width_spin.setDecimals(1)
        self.width_spin.setRange(0.0, 8.0)
        self.width_spin.setSingleStep(0.1)
        self.width_spin.setSuffix(" pt")
        self.width_spin.setKeyboardTracking(False)
        self.width_spin.setLocale(
            QLocale(QLocale.Language.C, QLocale.Country.UnitedStates)
        )
        self.width_spin.setAccessibleName("标注线宽")
        form.addRow("线宽", self.width_spin)
        self.stroke_alpha_spin = QDoubleSpinBox(self)
        self.stroke_alpha_spin.setDecimals(0)
        self.stroke_alpha_spin.setRange(5.0, 100.0)
        self.stroke_alpha_spin.setSingleStep(5.0)
        self.stroke_alpha_spin.setSuffix(" %")
        self.stroke_alpha_spin.setKeyboardTracking(False)
        self.stroke_alpha_spin.setAccessibleName("标注描边不透明度")
        form.addRow("描边透明度", self.stroke_alpha_spin)
        self.font_spin = QDoubleSpinBox(self)
        self.font_spin.setDecimals(1)
        self.font_spin.setRange(8.0, 48.0)
        self.font_spin.setSingleStep(1.0)
        self.font_spin.setSuffix(" pt")
        self.font_spin.setKeyboardTracking(False)
        self.font_spin.setLocale(
            QLocale(QLocale.Language.C, QLocale.Country.UnitedStates)
        )
        self.font_spin.setAccessibleName("标注字号")
        form.addRow("字号", self.font_spin)
        self.font_label = form.labelForField(self.font_spin)

        self.fill_check = QCheckBox("允许填充", self)
        self.fill_check.setMinimumHeight(20)
        form.addRow("", self.fill_check)
        self.alpha_spin = QDoubleSpinBox(self)
        self.alpha_spin.setDecimals(0)
        self.alpha_spin.setRange(5.0, 100.0)
        self.alpha_spin.setSingleStep(5.0)
        self.alpha_spin.setSuffix(" %")
        self.alpha_spin.setKeyboardTracking(False)
        self.alpha_spin.setAccessibleName("标注填充不透明度")
        form.addRow("填充透明度", self.alpha_spin)
        self.alpha_label = form.labelForField(self.alpha_spin)
        self.marker_spin = QDoubleSpinBox(self)
        self.marker_spin.setDecimals(1)
        self.marker_spin.setRange(*MARKER_SIZE_RANGE_PT)
        self.marker_spin.setSingleStep(0.5)
        self.marker_spin.setSuffix(" pt")
        self.marker_spin.setKeyboardTracking(False)
        self.marker_spin.setLocale(
            QLocale(QLocale.Language.C, QLocale.Country.UnitedStates)
        )
        self.marker_spin.setAccessibleName("标靶固定直径")
        form.addRow("标靶", self.marker_spin)
        self.marker_label = form.labelForField(self.marker_spin)
        self.form = form
        root.addLayout(form)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(5)
        self.undo_button = QPushButton("撤销", self)
        self.redo_button = QPushButton("重做", self)
        self.delete_button = QPushButton("删除", self)
        for button in (self.undo_button, self.redo_button, self.delete_button):
            actions.addWidget(button)
        root.addLayout(actions)
        root.addStretch(1)

        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        self.anchor_combo.currentIndexChanged.connect(self._on_anchor)
        self.continuous_check.toggled.connect(self.continuous_requested.emit)
        self.text_edit.editingFinished.connect(
            lambda: self._emit({"text": self.text_edit.text()})
        )
        self.color_button.clicked.connect(self._choose_color)
        self.width_spin.valueChanged.connect(
            lambda value: self._emit({"stroke_width_pt": value})
        )
        self.stroke_alpha_spin.valueChanged.connect(
            lambda value: self._emit(
                {"stroke_alpha": percent_to_alpha(round(value))}
            )
        )
        self.font_spin.valueChanged.connect(
            lambda value: self._emit({"font_size_pt": value})
        )
        self.fill_check.toggled.connect(self._on_fill)
        self.alpha_spin.valueChanged.connect(
            lambda value: self._emit({"fill_alpha": percent_to_alpha(round(value))})
        )
        self.marker_spin.valueChanged.connect(
            lambda value: self._emit({"marker_size_pt": value})
        )
        self.undo_button.clicked.connect(self.undo_requested.emit)
        self.redo_button.clicked.connect(self.redo_requested.emit)
        self.delete_button.clicked.connect(self.delete_requested.emit)
        self.set_selection(None)

    def set_selection(self, item: ReportAnnotation | None) -> None:
        self._selected = item
        self._updating = True
        try:
            enabled = item is not None
            kind = TOOL_LABELS.get(item.kind, item.kind) if item is not None else ""
            anchor = (
                "数据锚"
                if item is not None and item.anchor.value == "data"
                else "画布锚"
            )
            hint = (
                "；双击线段加点，Alt+点顶点删点"
                if item is not None and item.kind == "polyline"
                else ""
            )
            self.summary.setText(
                f"{kind}；{anchor}{hint}" if item is not None else "选择标注后编辑属性"
            )
            for widget in (
                self.preset_combo,
                self.anchor_combo,
                self.text_edit,
                self.color_button,
                self.width_spin,
                self.stroke_alpha_spin,
                self.font_spin,
                self.fill_check,
                self.alpha_spin,
                self.marker_spin,
                self.delete_button,
            ):
                widget.setEnabled(enabled)
            is_text = item is not None and item.kind == "text"
            is_rect = item is not None and item.kind in {"rect", "ellipse"}
            is_target = item is not None and item.kind == "target"
            for widget in (
                self.text_edit,
                self.text_label,
                self.font_spin,
                self.font_label,
            ):
                widget.setVisible(is_text)
            for widget in (self.fill_check, self.alpha_spin, self.alpha_label):
                widget.setVisible(is_rect)
            for widget in (self.marker_spin, self.marker_label):
                widget.setVisible(is_target)
            self.preset_combo.setCurrentIndex(
                self.preset_combo.findData(item.preset_id) if item is not None else 0
            )
            self.anchor_combo.setCurrentIndex(
                self.anchor_combo.findData(item.anchor.value) if item is not None else 0
            )
            self.text_edit.setText(item.text if item is not None else "")
            self._set_color(item.stroke_color if item is not None else "#1658DB")
            self.width_spin.setValue(item.stroke_width_pt if item is not None else 1.0)
            self.stroke_alpha_spin.setValue(
                alpha_to_percent(item.stroke_alpha) if item is not None else 100
            )
            self.font_spin.setValue(item.font_size_pt if item is not None else 12.0)
            self.fill_check.setChecked(item is not None and item.fill_color is not None)
            self.alpha_spin.setValue(
                alpha_to_percent(item.fill_alpha) if item is not None else 25
            )
            self.marker_spin.setValue(
                item.marker_size_pt if item is not None else DEFAULT_MARKER_SIZE_PT
            )
        finally:
            self._updating = False
            self.form.invalidate()
            self.updateGeometry()

    def set_history_available(self, *, undo: bool, redo: bool) -> None:
        self.undo_button.setEnabled(undo)
        self.redo_button.setEnabled(redo)

    def _set_color(self, value: str) -> None:
        self.color_button.setText(QColor(value).name())

    def _choose_color(self) -> None:
        item = self._selected
        if item is None:
            return
        color = QColorDialog.getColor(QColor(item.stroke_color), self, "标注描边色")
        if color.isValid():
            self._set_color(color.name())
            self._emit({"stroke_color": color.name()})

    def _on_preset(self, index: int) -> None:
        if not self._updating and self._selected is not None:
            preset_id = self.preset_combo.currentData()
            if preset_id:
                self.preset_requested.emit(preset_id)

    def _on_anchor(self, index: int) -> None:
        if not self._updating and self._selected is not None:
            self.anchor_requested.emit(self.anchor_combo.itemData(index))

    def _on_fill(self, checked: bool) -> None:
        if not self._updating:
            self._emit(
                {
                    "fill_color": self._selected.stroke_color
                    if checked and self._selected
                    else None
                }
            )

    def _emit(self, values: dict) -> None:
        if not self._updating and self._selected is not None:
            self.changed.emit(values)
