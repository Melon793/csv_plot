"""工作台常驻「文字大小」行：缩放开关 + 倍率步进器 + 行内说明。

创建方是 ``CanvasPanel``（它持有 ``scale_styles_check`` 与 ``set_text_scale``），
布局与可见/可用态由 ``ExportWorkbench._sync_text_scale_controls`` 接管。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QToolButton, QWidget

from src.core.export_models import (
    TEXT_SCALE_DEFAULT,
    TEXT_SCALE_MAX,
    TEXT_SCALE_MIN,
    TEXT_SCALE_STEP,
)
from src.ui.export.ribbon import ExportRibbon
from src.ui.theme import ACCENT, TEXT_MUTED

#: 行高（pt）：与被删掉的工具条行（48pt）相比净省 12pt
ROW_HEIGHT = 36

HINT_SCALING = "随画布缩放可调"
HINT_FIXED = "按 96DPI 物理尺寸出图，字号不随画布变"


class TextScaleRow(QWidget):
    """文字大小行；自身只负责控件与文案，判定与可见性由工作台驱动。"""

    step_requested = Signal(float)
    reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("textScaleRow")
        self.setFixedHeight(ROW_HEIGHT)
        self.setStyleSheet(
            "QWidget#textScaleRow {"
            " background: #FFFFFF; border-bottom: 1px solid #E3E5E8; }"
            f"QToolButton#textResetLink {{ color: {ACCENT};"
            " border: none; background: transparent; padding: 0 4px; }"
            f"QToolButton#textResetLink:disabled {{ color: {TEXT_MUTED}; }}"
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 0, 12, 0)
        row.setSpacing(10)

        self.scale_styles_check = QCheckBox("字号/线宽随画布缩放", self)
        self.scale_styles_check.setChecked(True)
        self.scale_styles_check.setAccessibleName(
            "字号与线宽随画布缩放；关闭时按 96DPI 物理尺寸出图"
        )
        self.scale_styles_check.setToolTip(
            "开启时字号、线宽、刻度与图例间距随版框一起缩放，预览与实机观感一致；"
            "关闭时一律按 96DPI 物理尺寸出图（打印尺寸精确）。"
        )
        self.scale_styles_check.setMinimumHeight(20)
        row.addWidget(self.scale_styles_check)
        row.addSpacing(14)

        self.title_label = QLabel("文字大小", self)
        self.title_label.setStyleSheet(f"color: {TEXT_MUTED};")
        row.addWidget(self.title_label)

        self.smaller_button = ExportRibbon.compact_button(
            self, "文字更小", "minus", "文字更小 10%"
        )
        row.addWidget(self.smaller_button)

        self.value_label = QLabel("100%", self)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setAccessibleName("导出文字大小")
        value_font = self.value_label.font()
        value_font.setPixelSize(13)
        self.value_label.setFont(value_font)
        self.value_label.setMinimumWidth(
            QFontMetrics(self.value_label.font()).horizontalAdvance("130%") + 12
        )
        row.addWidget(self.value_label)

        self.larger_button = ExportRibbon.compact_button(
            self, "文字更大", "plus", "文字更大 10%"
        )
        row.addWidget(self.larger_button)

        self.reset_button = QToolButton(self)
        self.reset_button.setObjectName("textResetLink")
        self.reset_button.setText("恢复 100%")
        self.reset_button.setAutoRaise(True)
        self.reset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_button.setAccessibleName("恢复标准文字 100%")
        self.reset_button.setToolTip("恢复标准文字 100%")
        row.addWidget(self.reset_button)

        row.addSpacing(6)
        self.hint_label = QLabel(HINT_SCALING, self)
        self.hint_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.hint_label.setAccessibleName("文字大小限制说明")
        row.addWidget(self.hint_label)
        row.addStretch(1)

        self.smaller_button.clicked.connect(
            lambda: self.step_requested.emit(-TEXT_SCALE_STEP)
        )
        self.larger_button.clicked.connect(
            lambda: self.step_requested.emit(TEXT_SCALE_STEP)
        )
        self.reset_button.clicked.connect(self.reset_requested.emit)
        # 「恢复 100%」是普通 QToolButton（无 base_tooltip 属性）：三键的
        # 基座文案统一在这里自存，sync_state 拼 tooltip 时不区分控件类型。
        self._base_tooltips = {
            self.smaller_button: self.smaller_button.toolTip(),
            self.larger_button: self.larger_button.toolTip(),
            self.reset_button: self.reset_button.toolTip(),
        }

    def sync_state(
        self,
        *,
        has_canvas: bool,
        scale_styles: bool,
        scale: float,
        busy: bool,
    ) -> None:
        """按工作台判定刷新控件态；判定本身不在这里做。"""

        if not has_canvas:
            value = "—"
            reason = "先捕获快照"
        elif not scale_styles:
            value = "固定"
            reason = "固定 96DPI 物理尺寸，文字大小不可调"
        else:
            value = f"{round(scale * 100)}%"
            reason = ""
        self.value_label.setText(value)
        self.value_label.setAccessibleName(f"导出文字大小：{value}")

        base_enabled = has_canvas and scale_styles and not busy
        self.scale_styles_check.setEnabled(has_canvas and not busy)
        smaller = base_enabled and scale > TEXT_SCALE_MIN + 1e-9
        larger = base_enabled and scale < TEXT_SCALE_MAX - 1e-9
        reset = base_enabled and abs(scale - TEXT_SCALE_DEFAULT) > 1e-9
        current = f"当前 {value}"
        hints = (
            (self.smaller_button, smaller, "已到最小 80%"),
            (self.larger_button, larger, "已到最大 130%"),
            (self.reset_button, reset, "当前已是标准 100%"),
        )
        for button, enabled, boundary in hints:
            button.setEnabled(enabled)
            if not base_enabled:
                suffix = reason
            else:
                suffix = boundary if not enabled else ""
            parts = [self._base_tooltips[button]]
            if base_enabled:
                parts.append(current)
            if suffix:
                parts.append(suffix)
            button.setToolTip("；".join(parts))
        self.hint_label.setText(HINT_SCALING if scale_styles else HINT_FIXED)
