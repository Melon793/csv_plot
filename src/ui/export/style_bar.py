"""工具条内联样式组：4 个 32×32 控件，只发信号与回显当前样式。"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QHBoxLayout, QWidget

from src.core.report_annotation import AnnotationStyle
from src.ui.export.ribbon import RibbonButton
from src.ui.export.style_options import (
    DASH_LABELS,
    alpha_to_percent,
    line_icon_px,
    match_line_style,
    palette_name,
    ring_icon_px,
)

_FILL_REASON = "该类型标注没有填充"
_FORMAT_REASON = "该类型标注没有文字格式"


class StyleBar(QWidget):
    """样式快捷组；可用性 = 总开关 AND 当前 kind 是否允许改该项。

    两个入参互不依赖调用顺序：``set_bar_enabled`` 管有没有画布/是否忙碌，
    ``set_style`` 管当前回显值与 kind 矩阵。
    """

    style_changed = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.line_button = self._swatch(layout, "线形", "line_preview", "线形：细 1.0pt 实线")
        self.stroke_button = self._swatch(
            layout, "描边色", "swatch_ring", "描边色：蓝 #1658DB"
        )
        self.fill_button = self._swatch(layout, "填充色", "swatch_fill", "填充：无填充")
        self.format_button = self._swatch(layout, "格式", "glyph_text", "格式：12 pt")
        self._bar_enabled = True
        self._kind: str | None = None
        self._tips: dict[RibbonButton, str] = {}
        self.set_style(AnnotationStyle(), None)

    def _swatch(
        self, layout: QHBoxLayout, text: str, kind: str, tooltip: str
    ) -> RibbonButton:
        button = RibbonButton(text, kind, tooltip, variant="swatch", parent=self)
        layout.addWidget(button)
        return button

    def set_style(self, style: AnnotationStyle, kind: str | None) -> None:
        """回显当前值。

        ``kind is None``（无选中）时 4 个控件全部可用——此时展示的是
        「当前样式」，改动只影响下一条新标注。
        """

        self._kind = kind
        dash = style.stroke_dash
        line_px = line_icon_px(style.stroke_width_pt)
        self.line_button.set_swatch(line_px=line_px, dash=dash)
        stroke_color = QColor(style.stroke_color)
        stroke_color.setAlpha(style.stroke_alpha)
        self.stroke_button.set_swatch(
            color=stroke_color,
            line_px=ring_icon_px(style.stroke_width_pt),
        )
        fill_color = None
        if style.fill_color is not None:
            fill_color = QColor(style.fill_color)
            fill_color.setAlpha(style.fill_alpha)
        self.fill_button.set_swatch(color=fill_color)
        self.format_button.set_swatch()

        matched = match_line_style(style.stroke_width_pt, dash)
        line_tip = (
            f"线形：{matched.label} {matched.width_pt:g}pt {DASH_LABELS[dash]}"
            if matched is not None
            else f"线形：{style.stroke_width_pt:g} pt（自定义）"
        )
        stroke_tip = (
            f"描边色：{palette_name(style.stroke_color)} "
            f"{style.stroke_color.upper()} · "
            f"{alpha_to_percent(style.stroke_alpha)}%"
        )
        fill_tip = (
            "填充：无填充"
            if style.fill_color is None
            else f"填充：{palette_name(style.fill_color)} "
            f"{style.fill_color.upper()} · "
            f"{alpha_to_percent(style.fill_alpha)}%"
        )
        format_tip = f"格式：{style.font_size_pt:g} pt" + (
            " 粗体" if style.font_bold else ""
        )
        self._set_tip(self.line_button, line_tip)
        self._set_tip(self.stroke_button, stroke_tip)
        self._set_tip(self.fill_button, fill_tip)
        self._set_tip(self.format_button, format_tip)
        self._apply_enabled()

    def set_bar_enabled(self, enabled: bool) -> None:
        """总开关：无快照 / 导出中 → False；不改 kind 矩阵的持久状态。"""

        self._bar_enabled = bool(enabled)
        self._apply_enabled()

    def _set_tip(self, button: RibbonButton, tip: str) -> None:
        self._tips[button] = tip
        button.setAccessibleName(tip)

    def _apply_enabled(self) -> None:
        kind = self._kind
        allowed = {
            self.line_button: (True, ""),
            self.stroke_button: (True, ""),
            self.fill_button: (
                kind is None or kind in {"rect", "ellipse"},
                _FILL_REASON,
            ),
            self.format_button: (kind is None or kind == "text", _FORMAT_REASON),
        }
        for button, (kind_ok, reason) in allowed.items():
            button.setEnabled(self._bar_enabled and kind_ok)
            tip = self._tips.get(button, button.base_tooltip)
            button.setToolTip(f"{tip}；{reason}" if not kind_ok else tip)