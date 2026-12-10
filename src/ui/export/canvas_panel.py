"""导出工作台的画布上下文面板；只维护纯 CanvasSpec 与操作意图。"""

from __future__ import annotations

import logging
from dataclasses import replace

from PySide6.QtCore import QLocale, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QSizePolicy,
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
    LINE_WIDTH_SCALE_DEFAULT,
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
    quantize_line_width_scale,
)
from src.ui.export.text_scale_card import TextScaleCard
from src.ui.theme import ACCENT, TEXT_MUTED, TEXT_PRIMARY, TINT_SOFT

logger = logging.getLogger(__name__)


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

# 卡片/摘要的内容面与模式卡自绘色。集中在这里，避免同一块色值散落在
# 布局、自绘与 QSS 三处漂移。
_CARD_BORDER = "#EAECEF"
_SUMMARY_BG = "#F7F8FA"
_SUMMARY_BORDER = "#EDEFF2"
_TEXT_BODY = "#3C4043"
_TEXT_SECONDARY = "#6B7280"
_TEXT_DISABLED = "#B0B5BD"
_MODE_BORDER = "#DFE3E8"
_MODE_HOVER_BG = "#FAFBFD"
_MODE_HOVER_BORDER = "#B9C6D6"
_THUMB_BORDER = "#C9CDD4"
_THUMB_FILL = "#D6E4F4"
_THUMB_FILL_BORDER = "#8FB0D2"


def _set_text_color(widget: QWidget, color: str) -> None:
    """静态文字色走调色板而不是内联 QSS：内联 color 会压过父级 :disabled，
    导致面板禁用时这些标签仍是启用色，与原生控件的灰态不一致。"""

    palette = widget.palette()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        palette.setColor(group, QPalette.ColorRole.WindowText, QColor(color))
    palette.setColor(
        QPalette.ColorGroup.Disabled,
        QPalette.ColorRole.WindowText,
        QColor(_TEXT_DISABLED),
    )
    widget.setPalette(palette)


class _SizeSpin(QDoubleSpinBox):
    def __init__(
        self, parent: QWidget | None = None, *, stretchable: bool = False
    ) -> None:
        super().__init__(parent)
        self.setDecimals(3)
        self.setRange(0.001, 100_000.0)
        self.setSingleStep(1.0)
        self.setAccelerated(False)
        self.setKeyboardTracking(False)
        # 固定小数点语义，避免中文输入法把逗号解释为 1,5 → 15。
        self.setLocale(QLocale(QLocale.Language.C, QLocale.Country.UnitedStates))
        if stretchable:
            # 宽/高并排时由列宽决定宽度，边距等单值输入仍保持 104 定宽。
            self.setMinimumWidth(104)
            self.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
            )
        else:
            self.setFixedWidth(104)
        self.setAlignment(Qt.AlignmentFlag.AlignRight)


class _LayoutModeCard(QRadioButton):
    """排版模式卡：缩略图 + 标题 + 说明，保留 QRadioButton 的互斥与键盘语义。

    缩略图只表达「有留白 / 铺满」这一信息通道，原生 radio 画不出来，因此
    自绘卡片内容；按钮壳仍是 QRadioButton 本身（空格切换、方向键互斥、
    accessibleName 全部沿用原生行为）。
    """

    HEIGHT = 88

    def __init__(
        self,
        title: str,
        desc: str,
        *,
        stretched: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("", parent)
        self._title = title
        self._desc = desc
        self._stretched = stretched
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.setFixedHeight(self.HEIGHT)

    def sizeHint(self) -> QSize:
        return QSize(150, self.HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(120, self.HEIGHT)

    def enterEvent(self, event):  # noqa: N802 - Qt 命名
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):  # noqa: N802 - Qt 命名
        self.update()
        super().leaveEvent(event)

    def hitButton(self, pos) -> bool:  # noqa: N802 - Qt 命名
        # QRadioButton 默认只认 indicator+文字矩形；卡片内容全部自绘、文字为空，
        # 不重写时只有左侧十几像素可点（真机反馈「保持比例点不动」）。
        return self.rect().contains(pos)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            # 未捕获快照时整块面板禁用：卡片随之降透明度，与原生控件的灰态一致。
            if not self.isEnabled():
                painter.setOpacity(0.55)
            rect = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
            checked = self.isChecked()
            if checked:
                painter.setBrush(QColor(TINT_SOFT))
                border = QPen(QColor(ACCENT), 1.5)
            elif self.underMouse():
                painter.setBrush(QColor(_MODE_HOVER_BG))
                border = QPen(QColor(_MODE_HOVER_BORDER), 1.0)
            else:
                painter.setBrush(QColor("#FFFFFF"))
                border = QPen(QColor(_MODE_BORDER), 1.0)
            painter.setPen(border)
            painter.drawRoundedRect(rect, 7.0, 7.0)

            thumb = QRectF(
                rect.left() + 8.0, rect.top() + 8.0, rect.width() - 16.0, 34.0
            )
            painter.setPen(QPen(QColor(_THUMB_BORDER), 1.0))
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawRoundedRect(thumb, 3.0, 3.0)
            pad_x = 3.0 if self._stretched else 12.0
            painter.setPen(QPen(QColor(_THUMB_FILL_BORDER), 1.0))
            painter.setBrush(QColor(_THUMB_FILL))
            painter.drawRect(thumb.adjusted(pad_x, 3.0, -pad_x, -3.0))

            font = self.font()
            font.setPixelSize(12)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            painter.setPen(QColor(TEXT_PRIMARY))
            text_rect = QRectF(
                rect.left() + 8.0, thumb.bottom() + 5.0, rect.width() - 16.0, 16.0
            )
            painter.drawText(
                text_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._title,
            )

            font.setPixelSize(10)
            font.setWeight(QFont.Weight.Normal)
            painter.setFont(font)
            painter.setPen(QColor(TEXT_MUTED))
            desc_rect = QRectF(
                text_rect.left(), text_rect.bottom() + 1.0, text_rect.width(), 14.0
            )
            painter.drawText(
                desc_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._desc,
            )

            if self.hasFocus():
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(ACCENT), 1.0, Qt.PenStyle.DashLine))
                painter.drawRoundedRect(
                    rect.adjusted(2.0, 2.0, -2.0, -2.0), 5.0, 5.0
                )
        finally:
            painter.end()


class CanvasPanel(QWidget):
    """画布控件不持有快照场景；所有修改转换为不可变 CanvasSpec。"""

    spec_changed = Signal(object)
    preview_checker_changed = Signal(bool)
    preview_dark_changed = Signal(bool)
    text_scale_step_requested = Signal(float)
    text_scale_reset_requested = Signal()
    line_width_scale_requested = Signal(float)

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

        # 范围只读文案由浮层标题行承载（workbench 把它挂到 Popover 副标题），
        # 面板本体不再为它占一行表单位置。未挂进标题行前保持隐藏，避免以
        # 未布局子控件身份浮在 (0,0) 盖住「尺寸」卡。
        self.scope_label = QLabel("尚未捕获", self)
        _set_text_color(self.scope_label, TEXT_MUTED)
        font = self.scope_label.font()
        font.setPixelSize(11)
        self.scope_label.setFont(font)
        self.scope_label.setAccessibleName("捕获范围")
        self.scope_label.hide()

        self._build_size_card(root)
        self._build_layout_card(root)
        self._build_preview_card(root)
        root.addStretch(1)

        # 字号/线宽卡片归工作台浮层：面板只创建并持有控件（与 scope_label
        # 同口径，未挂进浮层前先隐藏，避免以未布局子控件浮在 (0,0)）。
        self.text_scale_card = TextScaleCard(self)
        self.text_scale_card.hide()
        self.scale_styles_check = self.text_scale_card.scale_styles_check
        self.text_scale_card.step_requested.connect(self.text_scale_step_requested.emit)
        self.text_scale_card.reset_requested.connect(self.text_scale_reset_requested.emit)
        self.text_scale_card.tier_requested.connect(
            self.line_width_scale_requested.emit
        )

        # 卡片/摘要只画容器面，复选框、下拉等仍走平台原生壳。
        self.setStyleSheet(
            f"QFrame#canvasCard {{"
            f" background: #FFFFFF; border: 1px solid {_CARD_BORDER}; border-radius: 8px; }}"
            f"QFrame#canvasSummary {{"
            f" background: {_SUMMARY_BG}; border: 1px solid {_SUMMARY_BORDER};"
            " border-radius: 7px; }"
        )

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

    # -- 三卡结构 -------------------------------------------------------
    def _new_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame(self)
        card.setObjectName("canvasCard")
        box = QVBoxLayout(card)
        box.setContentsMargins(10, 8, 10, 10)
        box.setSpacing(8)
        title_label = QLabel(title, card)
        font = title_label.font()
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        title_label.setFont(font)
        _set_text_color(title_label, _TEXT_SECONDARY)
        box.addWidget(title_label)
        return card, box

    @staticmethod
    def _field_label(
        text: str,
        *,
        above: bool = False,
        buddy: QWidget | None = None,
    ) -> QLabel:
        label = QLabel(text)
        font = label.font()
        font.setPixelSize(11 if above else 12)
        label.setFont(font)
        _set_text_color(label, _TEXT_SECONDARY if above else _TEXT_BODY)
        if buddy is not None:
            label.setBuddy(buddy)
        return label

    @staticmethod
    def _switch_row(
        text: str, check: QCheckBox, parent: QWidget
    ) -> QHBoxLayout:
        """标签在左、原生复选框靠右，与上方「标签 + 字段」形成不同节奏。"""

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        label = QLabel(text, parent)
        font = label.font()
        font.setPixelSize(12)
        label.setFont(font)
        _set_text_color(label, _TEXT_BODY)
        label.setBuddy(check)
        check.setCursor(Qt.CursorShape.PointingHandCursor)
        row.addWidget(label)
        row.addStretch(1)
        row.addWidget(check)
        return row

    def _build_size_card(self, root: QVBoxLayout) -> None:
        card, box = self._new_card("尺寸")

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(8)
        self.preset_combo = QComboBox(card)
        for preset in PRESET_LABELS:
            self.preset_combo.addItem(PRESET_LABELS[preset], preset)
        self.preset_combo.setCurrentIndex(1)
        self.preset_combo.setAccessibleName("画布比例预设")
        self.preset_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        preset_label = self._field_label("比例", buddy=self.preset_combo)
        preset_label.setFixedWidth(44)
        preset_row.addWidget(preset_label, 0)
        preset_row.addWidget(self.preset_combo, 1)
        self.unit_combo = QComboBox(card)
        for unit in UNIT_LABELS:
            self.unit_combo.addItem(UNIT_LABELS[unit], unit)
        self.unit_combo.setAccessibleName("画布尺寸单位")
        self.unit_combo.setFixedWidth(82)
        preset_row.addWidget(self.unit_combo, 0)
        box.addLayout(preset_row)

        # 宽 × 高并排：字段标签移到输入框上方，省掉两行标签列。
        size_grid = QGridLayout()
        size_grid.setContentsMargins(0, 0, 0, 0)
        size_grid.setHorizontalSpacing(8)
        size_grid.setVerticalSpacing(3)
        self.width_spin = _SizeSpin(card, stretchable=True)
        self.width_spin.setAccessibleName("画布宽度")
        self.height_spin = _SizeSpin(card, stretchable=True)
        self.height_spin.setAccessibleName("画布高度")
        size_grid.addWidget(
            self._field_label("宽度", above=True, buddy=self.width_spin), 0, 0
        )
        size_grid.addWidget(
            self._field_label("高度", above=True, buddy=self.height_spin), 0, 2
        )
        size_grid.addWidget(self.width_spin, 1, 0)
        size_grid.addWidget(self.height_spin, 1, 2)
        x_label = QLabel("×", card)
        _set_text_color(x_label, TEXT_MUTED)
        font = x_label.font()
        font.setPixelSize(11)
        x_label.setFont(font)
        x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        size_grid.addWidget(x_label, 1, 1)
        size_grid.setColumnStretch(0, 1)
        size_grid.setColumnStretch(2, 1)
        size_grid.setColumnMinimumWidth(1, 12)
        box.addLayout(size_grid)

        self.ratio_check = QCheckBox("锁定宽高比例", card)
        self.ratio_check.setChecked(True)
        box.addWidget(self.ratio_check)

        margin_row = QHBoxLayout()
        margin_row.setContentsMargins(0, 0, 0, 0)
        margin_row.setSpacing(8)
        self.margin_spin = _SizeSpin(card)
        self.margin_spin.setRange(0.0, 100_000.0)
        self.margin_spin.setValue(0.0)
        self.margin_spin.setAccessibleName("画布边距")
        margin_row.addWidget(
            self._field_label("边距", buddy=self.margin_spin), 0
        )
        margin_row.addWidget(self.margin_spin, 0)
        margin_row.addStretch(1)
        box.addLayout(margin_row)

        bg_row = QHBoxLayout()
        bg_row.setContentsMargins(0, 0, 0, 0)
        bg_row.setSpacing(8)
        self.background_combo = QComboBox(card)
        for background in BACKGROUND_LABELS:
            self.background_combo.addItem(
                BACKGROUND_LABELS[background], background
            )
        self.background_combo.setAccessibleName("成品背景")
        bg_row.addWidget(
            self._field_label("背景", buddy=self.background_combo), 0
        )
        bg_row.addWidget(self.background_combo, 1)
        box.addLayout(bg_row)

        root.addWidget(card)

    def _build_layout_card(self, root: QVBoxLayout) -> None:
        card, box = self._new_card("排版")
        modes = QHBoxLayout()
        modes.setContentsMargins(0, 0, 0, 0)
        modes.setSpacing(8)
        self.keep_radio = _LayoutModeCard(
            "保持比例", "完整显示，可能留白", stretched=False, parent=card
        )
        self.keep_radio.setAccessibleName("布局：保持比例，完整显示，可能留白")
        self.stretch_radio = _LayoutModeCard(
            "拉伸填满", "不留白，图形会变形", stretched=True, parent=card
        )
        self.stretch_radio.setAccessibleName(
            "布局：拉伸填满，不留白，图形会变形"
        )
        self.stretch_radio.setChecked(True)
        modes.addWidget(self.keep_radio, 1)
        modes.addWidget(self.stretch_radio, 1)
        box.addLayout(modes)

        self.mode_value = QLabel("拉伸填满", card)
        _set_text_color(self.mode_value, TEXT_MUTED)
        font = self.mode_value.font()
        font.setPixelSize(11)
        self.mode_value.setFont(font)
        self.mode_value.setWordWrap(True)
        box.addWidget(self.mode_value)
        root.addWidget(card)

    def _build_preview_card(self, root: QVBoxLayout) -> None:
        card, box = self._new_card("预览与输出")

        self.preview_checker = QCheckBox(card)
        self.preview_checker.setChecked(True)
        self.preview_checker.setAccessibleName("透明背景棋盘格")
        box.addLayout(
            self._switch_row("透明背景棋盘格", self.preview_checker, card)
        )

        self.preview_dark = QCheckBox(card)
        self.preview_dark.setAccessibleName("深色查看底")
        box.addLayout(self._switch_row("深色查看底", self.preview_dark, card))

        for check in (
            self.ratio_check,
            self.preview_checker,
            self.preview_dark,
        ):
            check.setMinimumHeight(20)

        summary = QFrame(card)
        summary.setObjectName("canvasSummary")
        summary_box = QVBoxLayout(summary)
        summary_box.setContentsMargins(9, 7, 9, 8)
        summary_box.setSpacing(2)
        self.output_size_value = QLabel("捕获快照后调整画布", summary)
        size_font = self.output_size_value.font()
        size_font.setPixelSize(13)
        size_font.setWeight(QFont.Weight.DemiBold)
        self.output_size_value.setFont(size_font)
        self.output_size_value.setAccessibleName("输出物理尺寸")
        summary_box.addWidget(self.output_size_value)
        self.output_value = QLabel("", summary)
        value_font = self.output_value.font()
        value_font.setPixelSize(11)
        self.output_value.setFont(value_font)
        _set_text_color(self.output_value, TEXT_MUTED)
        self.output_value.setWordWrap(True)
        self.output_value.setAccessibleName("输出像素尺寸")
        summary_box.addWidget(self.output_value)
        box.addWidget(summary)

        root.addWidget(card)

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
            margin = self._clamp_margin(self._source_size, self._spec.margin_mm)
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

    def reset_frame(self) -> None:
        """复位手工版框（换源时调用）。

        换源必须丢掉旧会话的手工版框：新页内容会被压进旧页的框里，导出版式
        与预期不符。画布预设与尺寸保留（用户选的预设是当前设置，不是旧会话
        的残留）。「同源刷新」不经过这里——用户手工调好的版框要保留。
        """
        self._mode = "stretch"
        # 控件与摘要要同步：否则「保持比例 / 拉伸填满」单选钮还停在旧档位，
        # 用户看到的是「换源前」的手工档位，直到下一次 sync_snapshot 才被纠正。
        # spec 里的 plot_frame / layout_mode 由 sync_snapshot 按新 _mode 重算，
        # 这里不动（避免在无快照时写出半成品 spec）。
        self._sync_controls()
        self._update_summary()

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
        line_width_scale: float = LINE_WIDTH_SCALE_DEFAULT,
    ) -> None:
        """首个快照应用已保存的初始画布偏好；后续刷新仍保留当前画布。"""

        if self._snapshot is None or self._spec is None:
            return
        size = (
            preset_size(preset, current=self._source_size)
            if preset != CanvasPreset.CUSTOM
            else (canvas_size or self._spec.size)
        )
        margin_mm = self._clamp_margin(size, margin_mm)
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
            line_width_scale=quantize_line_width_scale(line_width_scale),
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
        # 同步单选钮：拖出手工版框后档位已不是「拉伸填满」，控件还停在旧档位
        # 会让用户以为画布仍是拉伸填满（界面显示与实际版式对不上）。
        self._sync_controls()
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
            line_width_scale=LINE_WIDTH_SCALE_DEFAULT,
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
    def _clamp_margin(size: Size2D, margin_mm: float) -> float:
        """边距超过半幅（或无意义负值）时归零，避免版框退化抛 ValueError。"""

        if margin_mm < 0.0 or margin_mm * 2.0 >= min(size.width_mm, size.height_mm):
            return 0.0
        return margin_mm

    @staticmethod
    def _quantize_text_scale(value: float) -> float:
        steps = round(float(value) / TEXT_SCALE_STEP)
        clamped = min(TEXT_SCALE_MAX, max(TEXT_SCALE_MIN, steps * TEXT_SCALE_STEP))
        return round(clamped, 2)

    def set_line_width_scale(self, value: float) -> None:
        """切线宽档位；非档位值吸附到最近的一档。"""

        if self._spec is None:
            return
        scale = quantize_line_width_scale(value)
        if abs(scale - self._spec.line_width_scale) < 1e-9:
            return
        self._spec = replace(self._spec, line_width_scale=scale)
        self._emit()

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
        try:
            frame = self._layout_frame(self._spec)
        except ValueError:
            # 交互路径的边距可能来自单位换算或外部偏好；纯函数继续保留校验，
            # UI 槽必须兜底：先把 margin 写回 0 再重算一次。
            self._spec = replace(self._spec, margin_mm=0.0)
            try:
                frame = self._layout_frame(self._spec)
            except ValueError:
                logger.warning("画布版框计算失败，保留上一版框", exc_info=True)
                self._sync_controls()
                self.spec_changed.emit(self._spec)
                return
        self._spec = replace(
            self._spec,
            plot_frame=frame,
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
        margin = to_mm(value, self._spec.unit, dpi=DEFAULT_DPI)
        self._spec = replace(
            self._spec,
            margin_mm=self._clamp_margin(self._spec.size, margin),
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
            # 上限随单位换算：px 单位下 100000mm 约 377953px，若仍用
            # 100000 会在 setValue 时被静默钳制，控件与 spec 分叉。
            maximum = from_mm(100_000.0, spec.unit, dpi=DEFAULT_DPI)
            for spin in (self.width_spin, self.height_spin, self.margin_spin):
                spin.setMaximum(maximum)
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
            self.output_size_value.setText("捕获快照后调整画布")
            self.output_value.setText("")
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
        self.output_size_value.setText(
            f"{spec.size.width_mm:.2f} × {spec.size.height_mm:.2f} mm"
        )
        self.output_value.setText(
            f"{int(DEFAULT_DPI)} DPI 下为 {width_px} × {height_px} px"
        )
