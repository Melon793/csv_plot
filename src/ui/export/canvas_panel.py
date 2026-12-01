"""导出工作台的画布上下文面板；只维护纯 CanvasSpec 与操作意图。"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from src.core.export_math import (
    DEFAULT_DPI,
    MM_PER_INCH,
    contain_frame,
    cover_frame,
    from_mm,
    physical_to_pixels,
    pixels_to_physical,
    preset_size,
    resize_canvas_side,
    stretch_frame,
    to_mm,
)
from src.core.export_models import (
    TEXT_SCALE_DEFAULT,
    TEXT_SCALE_MAX,
    TEXT_SCALE_MIN,
    TEXT_SCALE_STEP,
    BackgroundMode,
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    ExportScope,
    ExportSnapshot,
    LengthUnit,
    PlotFrame,
    Size2D,
)
from src.ui.theme import TEXT_MUTED


PRESET_LABELS = {
    CanvasPreset.CURRENT: "当前图",
    CanvasPreset.PPT_16_9: "PPT 16:9",
    CanvasPreset.PPT_16_9_PLOT: "PPT 20:9",
    CanvasPreset.PPT_4_3: "PPT 4:3",
    CanvasPreset.DOC_3_2: "文稿 3:2",
    CanvasPreset.A4_LANDSCAPE: "A4 横向",
    CanvasPreset.CUSTOM: "自定义",
}
UNIT_LABELS = {
    LengthUnit.MM: "mm",
    LengthUnit.CM: "cm",
    LengthUnit.INCH: "inch",
    LengthUnit.PX: "px",
}
BACKGROUND_LABELS = {
    BackgroundMode.TRANSPARENT: "透明",
    BackgroundMode.WHITE: "白色",
    BackgroundMode.THEME: "主题背景",
}


class _SizeSpin(QDoubleSpinBox):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDecimals(3)
        self.setRange(0.001, 100_000.0)
        self.setSingleStep(1.0)
        self.setAccelerated(False)
        self.setKeyboardTracking(False)
        # 固定小数点语义，避免中文输入法把逗号解释为 1,5 → 15。
        self.setLocale(QLocale(QLocale.Language.C, QLocale.Country.UnitedStates))
        self.setFixedWidth(104)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)


class CanvasPanel(QWidget):
    """画布控件不持有快照场景；所有修改转换为不可变 CanvasSpec。"""

    spec_changed = Signal(object)
    preview_checker_changed = Signal(bool)
    preview_dark_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._snapshot: ExportSnapshot | None = None
        self._source_size = Size2D(800.0 * MM_PER_INCH / 96.0, 600.0 * MM_PER_INCH / 96.0)
        self._content_aspect = 4.0 / 3.0
        self._mode = "stretch"
        self._spec: CanvasSpec | None = None
        self._scope: ExportScope | None = None
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(7)

        self.scope_label = QLabel("尚未捕获", self)
        self.scope_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.scope_label.setAccessibleName("捕获范围")
        form.addRow("范围", self.scope_label)

        self.preset_combo = QComboBox(self)
        for preset in PRESET_LABELS:
            self.preset_combo.addItem(PRESET_LABELS[preset], preset)
        self.preset_combo.setCurrentIndex(1)
        self.preset_combo.setAccessibleName("画布比例预设")
        form.addRow("比例", self.preset_combo)

        self.unit_combo = QComboBox(self)
        for unit in UNIT_LABELS:
            self.unit_combo.addItem(UNIT_LABELS[unit], unit)
        self.unit_combo.setAccessibleName("画布尺寸单位")
        form.addRow("单位", self.unit_combo)

        self.width_spin = _SizeSpin(self)
        self.width_spin.setAccessibleName("画布宽度")
        self.height_spin = _SizeSpin(self)
        self.height_spin.setAccessibleName("画布高度")
        form.addRow("宽度", self.width_spin)
        form.addRow("高度", self.height_spin)

        self.ratio_check = QCheckBox("锁定宽高比例", self)
        self.ratio_check.setChecked(True)
        form.addRow("", self.ratio_check)

        self.margin_spin = _SizeSpin(self)
        self.margin_spin.setRange(0.0, 100_000.0)
        self.margin_spin.setValue(0.0)
        self.margin_spin.setAccessibleName("画布边距")
        form.addRow("边距", self.margin_spin)

        self.background_combo = QComboBox(self)
        for background in BACKGROUND_LABELS:
            self.background_combo.addItem(BACKGROUND_LABELS[background], background)
        self.background_combo.setAccessibleName("成品背景")
        form.addRow("背景", self.background_combo)

        self.scale_styles_check = QCheckBox("字号/线宽随画布缩放", self)
        self.scale_styles_check.setChecked(True)
        self.scale_styles_check.setAccessibleName(
            "字号与线宽随画布缩放；关闭时按 96DPI 物理尺寸出图"
        )
        self.scale_styles_check.setToolTip(
            "开启时字号、线宽、刻度与图例间距随版框一起缩放，预览与实机观感一致；"
            "关闭时一律按 96DPI 物理尺寸出图（打印尺寸精确）。"
        )
        form.addRow("", self.scale_styles_check)

        self.preview_checker = QCheckBox("透明背景棋盘格", self)
        self.preview_checker.setChecked(True)
        form.addRow("", self.preview_checker)
        self.preview_dark = QCheckBox("深色查看底", self)
        form.addRow("", self.preview_dark)

        for check in (
            self.ratio_check,
            self.scale_styles_check,
            self.preview_checker,
            self.preview_dark,
        ):
            check.setMinimumHeight(20)

        root.addLayout(form)

        mode_box = QVBoxLayout()
        mode_box.setContentsMargins(0, 0, 0, 0)
        mode_box.setSpacing(1)
        mode_title = QLabel("布局", self)
        mode_title.setStyleSheet(f"color: {TEXT_MUTED};")
        mode_box.addWidget(mode_title)
        self.keep_radio = QRadioButton("保持比例", self)
        self.keep_radio.setAccessibleName("布局：保持比例，完整显示，可能留白")
        self.keep_hint = QLabel("完整显示，可能留白", self)
        self.keep_hint.setStyleSheet(f"color: {TEXT_MUTED}; margin-left: 20px;")
        self.stretch_radio = QRadioButton("拉伸填满", self)
        self.stretch_radio.setAccessibleName("布局：拉伸填满，不留白，图形会变形")
        self.stretch_radio.setChecked(True)
        self.stretch_hint = QLabel("不留白，图形会变形", self)
        self.stretch_hint.setStyleSheet(f"color: {TEXT_MUTED}; margin-left: 20px;")
        for widget in (
            self.keep_radio,
            self.keep_hint,
            self.stretch_radio,
            self.stretch_hint,
        ):
            mode_box.addWidget(widget)
        root.addLayout(mode_box)

        self.mode_value = QLabel("拉伸填满", self)
        self.mode_value.setStyleSheet(f"color: {TEXT_MUTED};")
        self.mode_value.setWordWrap(True)
        root.addWidget(self.mode_value)
        self.output_value = QLabel(self)
        self.output_value.setWordWrap(True)
        self.output_value.setAccessibleName("输出物理尺寸与像素尺寸")
        root.addWidget(self.output_value)
        root.addStretch(1)

        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        self.unit_combo.currentIndexChanged.connect(self._on_unit)
        self.width_spin.valueChanged.connect(self._on_width)
        self.height_spin.valueChanged.connect(self._on_height)
        self.margin_spin.valueChanged.connect(self._on_margin)
        self.background_combo.currentIndexChanged.connect(self._on_background)
        self.ratio_check.toggled.connect(self._on_ratio_lock)
        self.scale_styles_check.toggled.connect(self._on_scale_styles)
        self.keep_radio.toggled.connect(
            lambda checked: checked and self._on_layout_action("contain")
        )
        self.stretch_radio.toggled.connect(
            lambda checked: checked and self._on_layout_action("stretch")
        )
        self.preview_checker.toggled.connect(self.preview_checker_changed.emit)
        self.preview_dark.toggled.connect(self.preview_dark_changed.emit)

        self._sync_controls()
        self._update_summary()
        self.setEnabled(False)

    @property
    def canvas_spec(self) -> CanvasSpec | None:
        return self._spec

    @property
    def content_aspect(self) -> float:
        return self._content_aspect

    @property
    def layout_mode(self) -> CanvasLayoutMode:
        return self._layout_mode()

    def sync_snapshot(self, snapshot: ExportSnapshot) -> CanvasSpec:
        """更新“当前图”尺寸；已有用户画布设置在刷新后继续保留。"""

        self._snapshot = snapshot
        self._scope = snapshot.scope
        self._source_size = pixels_to_physical(
            max(1, int(snapshot.layout.source_width_px)),
            max(1, int(snapshot.layout.source_height_px)),
            dpi=96.0,
        )
        self._content_aspect = self._source_size.aspect
        if self._spec is None:
            size = preset_size(CanvasPreset.PPT_16_9)
            self._spec = self._make_spec(size, CanvasPreset.PPT_16_9)
        elif self._spec.preset == CanvasPreset.CURRENT:
            margin = self._spec.margin_mm
            if margin * 2.0 >= min(
                self._source_size.width_mm, self._source_size.height_mm
            ):
                margin = 0.0
            self._spec = replace(
                self._spec,
                size=self._source_size,
                preset=CanvasPreset.CURRENT,
                margin_mm=margin,
            )
        self._spec = replace(
            self._spec,
            plot_frame=self._layout_frame(self._spec),
            layout_mode=self._layout_mode(),
        )
        self._sync_controls()
        self._update_summary()
        self._refresh_scope_label()
        self.setEnabled(True)
        return self._spec

    def clear_snapshot(self) -> None:
        self._snapshot = None
        self._scope = None
        self._refresh_scope_label()
        self.setEnabled(False)

    def set_scope(self, scope: ExportScope) -> None:
        """只读范围标签；以快照实际范围为准，避免标签与预览不一致。"""

        if self._snapshot is not None and self._snapshot.scope != scope:
            return
        self._scope = ExportScope(scope)
        self._refresh_scope_label()

    def _refresh_scope_label(self) -> None:
        if self._snapshot is None or self._scope is None:
            self.scope_label.setText("尚未捕获")
            return
        if self._scope == ExportScope.VISIBLE_PAGE:
            self.scope_label.setText(
                f"当前页可见子图 · {len(self._snapshot.plots)} 子图"
            )
        else:
            self.scope_label.setText("当前子图 · 1 子图")

    def apply_export_preferences(
        self,
        *,
        preset: CanvasPreset,
        background: BackgroundMode,
        canvas_size: Size2D | None = None,
        unit: LengthUnit = LengthUnit.MM,
        ratio_locked: bool = True,
        margin_mm: float = 0.0,
        layout_mode: CanvasLayoutMode = CanvasLayoutMode.STRETCH,
        scale_styles: bool = True,
        text_scale: float = TEXT_SCALE_DEFAULT,
    ) -> None:
        """首个快照应用已保存的初始画布偏好；后续刷新仍保留当前画布。"""

        if self._snapshot is None or self._spec is None:
            return
        size = (
            preset_size(preset, current=self._source_size)
            if preset != CanvasPreset.CUSTOM
            else (canvas_size or self._spec.size)
        )
        if margin_mm < 0.0 or margin_mm * 2.0 >= min(size.width_mm, size.height_mm):
            margin_mm = 0.0
        self._mode = (
            "stretch" if layout_mode == CanvasLayoutMode.STRETCH else "contain"
        )
        self._spec = replace(
            self._spec,
            size=size,
            preset=preset,
            unit=unit,
            ratio_locked=ratio_locked,
            margin_mm=margin_mm,
            background=background,
            scale_styles=bool(scale_styles),
            text_scale=self._quantize_text_scale(text_scale),
        )
        self._spec = replace(
            self._spec,
            plot_frame=self._layout_frame(self._spec),
            layout_mode=self._layout_mode(),
        )
        self._sync_controls()
        self._update_summary()

    def set_frame(self, frame: PlotFrame) -> None:
        """接收预览拖拽结果，不回发信号，避免重建场景形成环。"""

        if self._spec is None:
            return
        self._mode = "manual"
        self._spec = replace(
            self._spec, plot_frame=frame, layout_mode=CanvasLayoutMode.CONTAIN
        )
        self._update_summary()

    def set_snapshot_enabled(self, enabled: bool) -> None:
        self.setEnabled(enabled)

    def _layout_mode(self) -> CanvasLayoutMode:
        return (
            CanvasLayoutMode.STRETCH
            if self._mode == "stretch"
            else CanvasLayoutMode.CONTAIN
        )

    def _make_spec(self, size: Size2D, preset: CanvasPreset) -> CanvasSpec:
        frame = (
            stretch_frame(size)
            if self._mode == "stretch"
            else contain_frame(size, self._content_aspect)
        )
        return CanvasSpec(
            size=size,
            preset=preset,
            unit=self.unit_combo.currentData(),
            ratio_locked=self.ratio_check.isChecked(),
            plot_frame=frame,
            background=self.background_combo.currentData(),
            layout_mode=self._layout_mode(),
            scale_styles=self.scale_styles_check.isChecked(),
            text_scale=TEXT_SCALE_DEFAULT,
        )

    def _layout_frame(self, spec: CanvasSpec) -> PlotFrame:
        if self._mode == "stretch":
            return stretch_frame(spec.size, spec.margin_mm)
        if self._mode == "cover":
            return cover_frame(spec.size, self._content_aspect, spec.margin_mm)
        if self._mode in {"manual", "center"}:
            frame = spec.plot_frame
            if self._mode == "center":
                return PlotFrame(
                    (spec.size.width_mm - frame.width_mm) / 2.0,
                    (spec.size.height_mm - frame.height_mm) / 2.0,
                    frame.width_mm,
                    frame.height_mm,
                )
            return frame
        return contain_frame(spec.size, self._content_aspect, spec.margin_mm)

    @staticmethod
    def _quantize_text_scale(value: float) -> float:
        steps = round(float(value) / TEXT_SCALE_STEP)
        clamped = min(TEXT_SCALE_MAX, max(TEXT_SCALE_MIN, steps * TEXT_SCALE_STEP))
        return round(clamped, 2)

    def set_text_scale(self, value: float) -> None:
        if self._spec is None:
            return
        scale = self._quantize_text_scale(value)
        if abs(scale - self._spec.text_scale) < 1e-9:
            return
        self._spec = replace(self._spec, text_scale=scale)
        self._emit()

    def _emit(self) -> None:
        if self._updating or self._spec is None:
            return
        self._spec = replace(
            self._spec,
            plot_frame=self._layout_frame(self._spec),
            layout_mode=self._layout_mode(),
        )
        self._sync_controls()
        self._update_summary()
        self.spec_changed.emit(self._spec)

    def _on_layout_action(self, mode: str) -> None:
        if self._updating or self._spec is None:
            return
        self._mode = mode
        self._emit()

    def _on_preset(self, _index: int) -> None:
        if self._updating or self._spec is None:
            return
        preset = self.preset_combo.currentData()
        if preset == CanvasPreset.CUSTOM:
            self._spec = replace(self._spec, preset=preset)
        else:
            size = preset_size(preset, current=self._source_size)
            # 两档布局都由画布尺寸推导版框，换预设不应丢掉用户选的档位。
            if self._mode not in {"contain", "stretch"}:
                self._mode = "stretch"
            self._spec = replace(self._spec, size=size, preset=preset)
        self._emit()

    def _on_unit(self, _index: int) -> None:
        if self._updating or self._spec is None:
            return
        self._spec = replace(self._spec, unit=self.unit_combo.currentData())
        self._sync_controls()
        self._update_summary()
        self.spec_changed.emit(self._spec)

    def _on_width(self, value: float) -> None:
        if self._updating or self._spec is None or value <= 0.0:
            return
        size = resize_canvas_side(
            self._spec.size,
            width_mm=to_mm(value, self._spec.unit, dpi=DEFAULT_DPI),
            ratio_locked=self.ratio_check.isChecked(),
        )
        if self._mode not in {"contain", "stretch"}:
            self._mode = "stretch"
        self._spec = replace(self._spec, size=size, preset=CanvasPreset.CUSTOM)
        self._emit()

    def _on_height(self, value: float) -> None:
        if self._updating or self._spec is None or value <= 0.0:
            return
        size = resize_canvas_side(
            self._spec.size,
            height_mm=to_mm(value, self._spec.unit, dpi=DEFAULT_DPI),
            ratio_locked=self.ratio_check.isChecked(),
        )
        if self._mode not in {"contain", "stretch"}:
            self._mode = "stretch"
        self._spec = replace(self._spec, size=size, preset=CanvasPreset.CUSTOM)
        self._emit()

    def _on_margin(self, value: float) -> None:
        if self._updating or self._spec is None or value < 0.0:
            return
        if self._mode not in {"contain", "stretch"}:
            self._mode = "stretch"
        self._spec = replace(
            self._spec,
            margin_mm=to_mm(value, self._spec.unit, dpi=DEFAULT_DPI),
        )
        self._emit()

    def _on_background(self, _index: int) -> None:
        if self._updating or self._spec is None:
            return
        self._spec = replace(self._spec, background=self.background_combo.currentData())
        self._emit()

    def _on_scale_styles(self, checked: bool) -> None:
        if self._updating or self._spec is None:
            return
        self._spec = replace(self._spec, scale_styles=bool(checked))
        self._emit()

    def _on_ratio_lock(self, _checked: bool) -> None:
        if self._updating or self._spec is None:
            return
        self._spec = replace(self._spec, ratio_locked=self.ratio_check.isChecked())
        self._emit()

    def _sync_controls(self) -> None:
        spec = self._spec
        if spec is None:
            return
        self._updating = True
        try:
            self.preset_combo.setCurrentIndex(self.preset_combo.findData(spec.preset))
            self.unit_combo.setCurrentIndex(self.unit_combo.findData(spec.unit))
            self.width_spin.setSuffix(f" {UNIT_LABELS[spec.unit]}")
            self.height_spin.setSuffix(f" {UNIT_LABELS[spec.unit]}")
            self.margin_spin.setSuffix(f" {UNIT_LABELS[spec.unit]}")
            self.width_spin.setValue(from_mm(spec.size.width_mm, spec.unit, dpi=DEFAULT_DPI))
            self.height_spin.setValue(from_mm(spec.size.height_mm, spec.unit, dpi=DEFAULT_DPI))
            self.margin_spin.setValue(from_mm(spec.margin_mm, spec.unit, dpi=DEFAULT_DPI))
            self.ratio_check.setChecked(spec.ratio_locked)
            self.background_combo.setCurrentIndex(self.background_combo.findData(spec.background))
            self.keep_radio.setChecked(self._mode != "stretch")
            self.stretch_radio.setChecked(self._mode == "stretch")
            self.scale_styles_check.setChecked(bool(spec.scale_styles))
        finally:
            self._updating = False

    def _band_summary(self, spec: CanvasSpec) -> str:
        """保持比例时的留白读数；左右/上下各自成对（版框居中）。"""

        frame = spec.plot_frame
        left = frame.x_mm
        right = spec.size.width_mm - (frame.x_mm + frame.width_mm)
        top = frame.y_mm
        bottom = spec.size.height_mm - (frame.y_mm + frame.height_mm)
        parts: list[str] = []
        if left > 0.05 or right > 0.05:
            side = (left + right) / 2.0
            parts.append(
                f"左右各 {side:.1f} mm（{side / spec.size.width_mm * 100.0:.1f}%）"
            )
        if top > 0.05 or bottom > 0.05:
            side = (top + bottom) / 2.0
            parts.append(
                f"上下各 {side:.1f} mm（{side / spec.size.height_mm * 100.0:.1f}%）"
            )
        return "｜".join(parts) if parts else "无留白"

    def _stretch_factors(self, spec: CanvasSpec) -> tuple[float, float]:
        """拉伸倍率＝画布内缩矩形 ÷ 内容等比装入矩形。"""

        inset = stretch_frame(spec.size, spec.margin_mm)
        contain = contain_frame(spec.size, self._content_aspect, spec.margin_mm)
        return (
            inset.width_mm / contain.width_mm,
            inset.height_mm / contain.height_mm,
        )

    def _update_summary(self) -> None:
        spec = self._spec
        if spec is None:
            self.output_value.setText("捕获快照后调整画布")
            self.mode_value.setText("尚未捕获快照")
            return
        width_px, height_px = physical_to_pixels(spec.size, DEFAULT_DPI)
        labels = {
            "center": "居中版框",
            "cover": "铺满画布（超出部分会裁切）",
            "manual": "手动版框",
        }
        if self._mode == "stretch":
            factor_x, factor_y = self._stretch_factors(spec)
            self.mode_value.setText(
                f"拉伸填满 · X ×{factor_x:.2f}｜Y ×{factor_y:.2f}"
            )
        elif self._mode == "contain":
            self.mode_value.setText(f"保持比例 · {self._band_summary(spec)}")
        else:
            self.mode_value.setText(labels[self._mode])
        self.output_value.setText(
            f"{spec.size.width_mm:.2f} × {spec.size.height_mm:.2f} mm\n"
            f"{int(DEFAULT_DPI)} DPI 下为 {width_px} × {height_px} px"
        )
