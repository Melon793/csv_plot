"""工作台「字号/线宽」卡片：随画布缩放开关 + 字号步进器 + 线宽三档 + 说明。

宿主是导出工作台的「字号/线宽」浮层（Popover，宽 380pt），因此按竖排卡片
组织：开关一行、字号步进器一行、线宽三档一行、说明一行——原来的横向一行在
380pt 内放不下（复选框 + 步进器 + 复位 + 说明约 570pt）。

两个控件各管一件事、互不牵制：字号步进器只调字号（text_scale），线宽三档
只调描边宽度（line_width_scale）。早先两者共用一条倍率，步进字号会连带把
线宽一起拉粗，两个旋钮互相打架；现在字号归字号、线宽归线宽。

创建方是 ``CanvasPanel``（它持有 ``scale_styles_check``、``set_text_scale`` 与
``set_line_width_scale``），可见/可用态由
``ExportWorkbench._sync_text_scale_controls`` 接管。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.core.export_models import (
    LINE_WIDTH_SCALE_DEFAULT,
    TEXT_SCALE_DEFAULT,
    TEXT_SCALE_MAX,
    TEXT_SCALE_MIN,
    TEXT_SCALE_STEP,
    quantize_line_width_scale,
)
from src.ui.export.ribbon import ExportRibbon
from src.ui.theme import ACCENT, TINT_SOFT, TEXT_SECONDARY

#: 卡片高度（pt）：复选框行 + 字号步进器行 + 线宽三档行 + 说明行。
CARD_HEIGHT = 132

HINT_SCALING = "随画布缩放可调"
HINT_FIXED = "按 96DPI 物理尺寸出图，字号与线宽不随画布变"

#: 线宽三档的界面文案；倍率取自 ``src.core.export_models.LINE_WIDTH_TIERS``
#: （细 0.7 / 标准 1.0 / 粗 1.4，倍率来自真实 UI 实测：预览 2/3/5 px 肉眼可辨）。
LINE_WIDTH_TIER_LABELS: tuple[tuple[str, float], ...] = (
    ("细", 0.7),
    ("标准", 1.0),
    ("粗", 1.4),
)


def line_width_tier_label(value: float) -> str:
    """档位倍率的短标签（顶栏按钮用）；非档位值先吸附再取标签。"""

    tier = quantize_line_width_scale(value)
    for label, factor in LINE_WIDTH_TIER_LABELS:
        if abs(factor - tier) < 1e-9:
            return label
    return "标准"


class _TierRow(QWidget):
    """线宽三档分段控件：细 / 标准 / 粗，互斥单选。"""

    tier_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("lineWidthTierRow")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.buttons: dict[float, QPushButton] = {}
        for label, factor in LINE_WIDTH_TIER_LABELS:
            button = QPushButton(label, self)
            button.setObjectName("lineWidthTierButton")
            button.setCheckable(True)
            # 同父级的可检按钮自动互斥：空格/点击只切当前档。
            button.setAutoExclusive(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setMinimumHeight(24)
            button.setAccessibleName(f"线宽档位：{label}")
            button.setToolTip(f"线宽{label}档：源线宽 × {factor:g}")
            button.clicked.connect(
                lambda _checked=False, value=factor: self.tier_requested.emit(value)
            )
            row.addWidget(button)
            self.buttons[factor] = button
        row.addStretch(1)

    def set_tier(self, value: float) -> None:
        """按倍率选中对应档位；非档位值先吸附。"""

        tier = quantize_line_width_scale(value)
        for factor, button in self.buttons.items():
            button.setChecked(abs(factor - tier) < 1e-9)

    def set_tier_enabled(self, enabled: bool) -> None:
        for button in self.buttons.values():
            button.setEnabled(enabled)


class TextScaleCard(QWidget):
    """字号/线宽卡片；自身只负责控件与文案，判定与可见性由工作台驱动。"""

    step_requested = Signal(float)
    reset_requested = Signal()
    tier_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("textScaleCard")
        self.setFixedHeight(CARD_HEIGHT)
        self.setStyleSheet(
            "QWidget#textScaleCard { background: transparent; }"
            "QPushButton#textResetButton {"
            " border: 1px solid #D5D9DE; border-radius: 4px;"
            " padding: 2px 10px; background: #FFFFFF; color: #1F2329; }"
            "QPushButton#textResetButton:hover { background: #F2F4F7; }"
            "QPushButton#textResetButton:pressed { background: #E9EBEF; }"
            "QPushButton#textResetButton:disabled {"
            " color: #B0B5BD; border-color: #E3E5E8; }"
            "QPushButton#lineWidthTierButton {"
            " border: 1px solid #D5D9DE; border-radius: 4px;"
            " padding: 2px 14px; background: #FFFFFF; color: #1F2329; }"
            "QPushButton#lineWidthTierButton:hover { background: #F2F4F7; }"
            "QPushButton#lineWidthTierButton:checked {"
            f" background: {TINT_SOFT}; border-color: {ACCENT}; color: {ACCENT}; }}"
            "QPushButton#lineWidthTierButton:disabled {"
            " color: #B0B5BD; border-color: #E3E5E8; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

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
        root.addWidget(self.scale_styles_check)

        stepper = QHBoxLayout()
        stepper.setContentsMargins(0, 0, 0, 0)
        stepper.setSpacing(10)

        self.title_label = QLabel("字号", self)
        self.title_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.title_label.setFixedWidth(30)
        stepper.addWidget(self.title_label)

        self.smaller_button = ExportRibbon.compact_button(
            self, "字号更小", "minus", "字号更小 10%"
        )
        stepper.addWidget(self.smaller_button)

        self.value_label = QLabel("100%", self)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setAccessibleName("导出字号倍率")
        value_font = self.value_label.font()
        value_font.setPixelSize(13)
        self.value_label.setFont(value_font)
        self.value_label.setMinimumWidth(
            QFontMetrics(self.value_label.font()).horizontalAdvance("130%") + 12
        )
        stepper.addWidget(self.value_label)

        self.larger_button = ExportRibbon.compact_button(
            self, "字号更大", "plus", "字号更大 10%"
        )
        stepper.addWidget(self.larger_button)

        # 「恢复 100%」做成真正的次级按钮：早先用无边框蓝字链接，
        # 视觉上像超链接而不是可点操作，禁用态也几乎看不出区别。
        self.reset_button = QPushButton(self)
        self.reset_button.setObjectName("textResetButton")
        self.reset_button.setText("恢复 100%")
        self.reset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_button.setAccessibleName("恢复字号为 100%，不影响线宽档位")
        self.reset_button.setToolTip("恢复字号为 100%（不影响线宽档位）")
        stepper.addWidget(self.reset_button)
        stepper.addStretch(1)
        root.addLayout(stepper)

        # 线宽三档：与字号步进器并列的第二行，两个控件互不牵制。
        width_row = QHBoxLayout()
        width_row.setContentsMargins(0, 0, 0, 0)
        width_row.setSpacing(10)

        self.width_title_label = QLabel("线宽", self)
        self.width_title_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.width_title_label.setFixedWidth(30)
        width_row.addWidget(self.width_title_label)

        self.tier_row = _TierRow(self)
        width_row.addWidget(self.tier_row)
        width_row.addStretch(1)
        root.addLayout(width_row)

        self.hint_label = QLabel(HINT_SCALING, self)
        self.hint_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.hint_label.setAccessibleName("字号/线宽说明")
        root.addWidget(self.hint_label)

        self.smaller_button.clicked.connect(
            lambda: self.step_requested.emit(-TEXT_SCALE_STEP)
        )
        self.larger_button.clicked.connect(
            lambda: self.step_requested.emit(TEXT_SCALE_STEP)
        )
        self.reset_button.clicked.connect(self.reset_requested.emit)
        self.tier_row.tier_requested.connect(self.tier_requested.emit)
        # 三个控件的基座文案统一在这里自存：sync_state 拼 tooltip 时
        # 不区分控件类型（复位按钮是普通 QPushButton，没有 base_tooltip 属性）。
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
        line_width_scale: float = LINE_WIDTH_SCALE_DEFAULT,
        busy: bool,
    ) -> None:
        """按工作台判定刷新控件态；判定本身不在这里做。"""

        if not has_canvas:
            value = "—"
            reason = "先捕获快照"
        elif not scale_styles:
            value = "固定"
            reason = "固定 96DPI 物理尺寸，字号不可调"
        else:
            value = f"{round(scale * 100)}%"
            reason = ""
        self.value_label.setText(value)
        self.value_label.setAccessibleName(f"导出字号倍率：{value}")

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
        # 线宽档位独立于字号：固定 96DPI 模式下仍可调（只是不随画布缩放）。
        self.tier_row.set_tier(line_width_scale)
        self.tier_row.set_tier_enabled(has_canvas and not busy)
        self.hint_label.setText(HINT_SCALING if scale_styles else HINT_FIXED)
