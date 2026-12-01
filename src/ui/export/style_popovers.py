"""样式弹层内容件：统一色板、无填充样本、不透明度拉条与档位列表。"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QColorDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from src.ui.export.ribbon import CHIP_OFF_BG, GLYPH_COLOR
from src.ui.export.style_options import (
    DASH_LABELS,
    PALETTE,
    alpha_to_percent,
    line_icon_px,
    percent_to_alpha,
    snap_alpha_percent,
)
from src.ui.export.swatch_paint import draw_no_fill
from src.ui.theme import ACCENT, TEXT_MUTED, TEXT_PRIMARY

CELL_SIZE = 26
GRID_COLUMNS = 4
CELL_RADIUS = 5.0
ROW_HEIGHT = 30
ROW_LEFT = 28.0
ICON_SIZE = 20.0
HAIRLINE_COLOR = "#E1E2E7"
LIGHT_CELL_EDGE = "#D0D5DD"
_HOVER_RING = "#BDBDBD"
OPTION_ROW_HEIGHT = 30


class _ColorCell(QAbstractButton):
    """legend 同款色块：26pt、内缩 3、hover 细环、当前色 ACCENT 双环。"""

    def __init__(self, color: QColor, label: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._color = color
        self._current = False
        self._hover = False
        self.setFixedSize(CELL_SIZE, CELL_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(label)
        self.setToolTip(label)

    def is_current(self) -> bool:
        return self._current

    def set_current(self, current: bool) -> None:
        if self._current == current:
            return
        self._current = current
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            body = QRectF(self.rect()).adjusted(3.0, 3.0, -3.0, -3.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._color)
            painter.drawRoundedRect(body, CELL_RADIUS, CELL_RADIUS)
            if self._color.lightnessF() > 0.82:
                # 白/浅灰在白底上需要一条发丝边，否则看不见色块本体。
                painter.setPen(QPen(QColor(LIGHT_CELL_EDGE), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(body, CELL_RADIUS, CELL_RADIUS)
            active = self._current or self.hasFocus()
            if active or self._hover:
                painter.setPen(
                    QPen(
                        QColor(ACCENT) if active else QColor(_HOVER_RING),
                        2.0 if active else 1.0,
                    )
                )
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0), 7.0, 7.0
                )
        finally:
            painter.end()


class _NoFillRow(QAbstractButton):
    """「无填充」样本行：图标即色样，当前态用与色块一致的 ACCENT 双环。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._current = False
        self.setFixedHeight(32)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("无填充")
        self.setToolTip("无填充")

    def is_current(self) -> bool:
        return self._current

    def set_current(self, current: bool) -> None:
        if self._current == current:
            return
        self._current = current
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(self.rect())
            if self.underMouse() or self.isDown() or self.hasFocus():
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(CHIP_OFF_BG))
                painter.drawRoundedRect(
                    rect.adjusted(0.5, 0.5, -0.5, -0.5), 5.0, 5.0
                )
            body = QRectF(
                2.0, (self.height() - ICON_SIZE) / 2.0, ICON_SIZE, ICON_SIZE
            )
            draw_no_fill(painter, body)
            if self._current:
                painter.setPen(QPen(QColor(ACCENT), 2.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    body.adjusted(-1.0, -1.0, 1.0, 1.0), 7.0, 7.0
                )
            font = QFont(self.font())
            font.setPointSizeF(12.0)
            painter.setFont(font)
            painter.setPen(QColor(TEXT_PRIMARY))
            painter.drawText(
                QRectF(ROW_LEFT, 0.0, rect.width() - ROW_LEFT - 8.0, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "无填充",
            )
        finally:
            painter.end()


class _HLine(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(self.backgroundRole(), QColor(HAIRLINE_COLOR))
        self.setPalette(palette)


class _AlphaRow(QWidget):
    """不透明度拉条：5–100%，5% 步进，吸附 25/50/75/100。"""

    changed = Signal(int)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        head = QHBoxLayout()
        head.setContentsMargins(round(ROW_LEFT), 0, 0, 0)
        head.setSpacing(8)
        label = QLabel("不透明度", self)
        self.value = QLabel("", self)
        head.addWidget(label)
        head.addStretch(1)
        head.addWidget(self.value)
        root.addLayout(head)
        slider_row = QHBoxLayout()
        slider_row.setContentsMargins(round(ROW_LEFT), 0, 0, 0)
        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(5, 100)
        self.slider.setSingleStep(5)
        self.slider.setPageStep(25)
        self.slider.setAccessibleName("不透明度")
        slider_row.addWidget(self.slider)
        root.addLayout(slider_row)
        self.set_alpha(255)
        self.slider.valueChanged.connect(self._on_value)

    def _on_value(self, percent: int) -> None:
        snapped = snap_alpha_percent(percent)
        if snapped != percent:
            self.slider.blockSignals(True)
            self.slider.setValue(snapped)
            self.slider.blockSignals(False)
            percent = snapped
        self.value.setText(f"{percent}%")
        self.changed.emit(percent_to_alpha(percent))

    def set_alpha(self, alpha: int) -> None:
        percent = alpha_to_percent(alpha)
        self.slider.blockSignals(True)
        self.slider.setValue(percent)
        self.slider.blockSignals(False)
        self.value.setText(f"{percent}%")


class _MoreRow(QAbstractButton):
    """30pt 动作行「更多颜色…」。"""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setText("更多颜色…")
        self.setFixedHeight(ROW_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("更多颜色")

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(self.rect())
            if self.underMouse() or self.isDown() or self.hasFocus():
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(CHIP_OFF_BG))
                painter.drawRoundedRect(
                    rect.adjusted(0.5, 0.5, -0.5, -0.5), 5.0, 5.0
                )
            font = QFont(self.font())
            font.setPointSizeF(12.0)
            painter.setFont(font)
            painter.setPen(QColor(TEXT_PRIMARY))
            painter.drawText(
                QRectF(ROW_LEFT, 0.0, rect.width() - ROW_LEFT - 8.0, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.text(),
            )
        finally:
            painter.end()


class ColorPicker(QWidget):
    """4×4 统一色板 + 不透明度拉条 +「更多颜色…」。

    ``allow_none`` 为填充色面板：顶部「无填充」样本行与下方色板用发丝线区隔。
    颜色选择发 ``color_chosen``（调用方关闭弹层），透明度发 ``alpha_chosen``
    （保持弹层打开，便于连续调整）。
    """

    color_chosen = Signal(object)
    alpha_chosen = Signal(int)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        allow_none: bool = False,
    ) -> None:
        super().__init__(parent)
        self._allow_none = allow_none
        self._current_color: str | None = None
        self.color_buttons: dict[str | None, QAbstractButton] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        if allow_none:
            self.none_button = _NoFillRow(self)
            self.none_button.clicked.connect(lambda: self.color_chosen.emit(None))
            self.color_buttons[None] = self.none_button
            root.addWidget(self.none_button)
            root.addWidget(_HLine(self))
        grid_host = QWidget(self)
        grid_row = QHBoxLayout(grid_host)
        grid_row.setContentsMargins(0, 0, 0, 0)
        grid_row.setSpacing(0)
        grid_row.addStretch(1)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        for index, (name, value) in enumerate(PALETTE):
            key = value.upper()
            cell = _ColorCell(QColor(value), f"{name} {key}", self)
            cell.clicked.connect(
                lambda _checked=False, chosen=key: self.color_chosen.emit(chosen)
            )
            grid.addWidget(cell, index // GRID_COLUMNS, index % GRID_COLUMNS)
            self.color_buttons[key] = cell
        grid_row.addLayout(grid)
        grid_row.addStretch(1)
        root.addWidget(grid_host)
        self.alpha_row = _AlphaRow(self)
        self.alpha_row.changed.connect(self.alpha_chosen.emit)
        root.addWidget(self.alpha_row)
        self.more_button = _MoreRow(self)
        self.more_button.clicked.connect(self._choose_custom)
        root.addWidget(self.more_button)

    def set_state(self, color: str | None, alpha: int) -> None:
        """回显当前色与不透明度；不触发任何选择信号。"""

        key = color.upper() if isinstance(color, str) else None
        self._current_color = key
        for value, button in self.color_buttons.items():
            if value is None:
                continue
            button.set_current(value == key)
        if self._allow_none:
            self.none_button.set_current(key is None)
        self.alpha_row.set_alpha(alpha)

    def _choose_custom(self) -> None:
        current = QColor(self._current_color or "#1658DB")
        for index, (_name, value) in enumerate(PALETTE):
            QColorDialog.setCustomColor(index, QColor(value))
        chosen = QColorDialog.getColor(
            current,
            self.window(),
            "选择颜色",
            QColorDialog.ColorDialogOption.DontUseNativeDialog,
        )
        if chosen.isValid():
            self.color_chosen.emit(chosen.name().upper())


@dataclass(frozen=True)
class PickerOption:
    id: str
    label: str
    width_pt: float | None = None
    dash: str = "solid"
    toggle: bool = False


class _OptionRow(QAbstractButton):
    """一行档位：样线 + 名称 + 行尾对勾；``toggle`` 行复用同一外观。"""

    def __init__(self, option: PickerOption, parent: QWidget) -> None:
        super().__init__(parent)
        self.option = option
        self._marked = False
        self.setFixedHeight(OPTION_ROW_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(option.label)
        detail = (
            f"{option.label} {option.width_pt:g}pt "
            f"{DASH_LABELS.get(option.dash, option.dash)}"
            if option.width_pt is not None
            else option.label
        )
        self.setToolTip(detail)

    @property
    def is_marked(self) -> bool:
        return self._marked

    def set_marked(self, marked: bool) -> None:
        if self._marked == marked:
            return
        self._marked = marked
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(self.rect())
            if self.underMouse() or self.isDown() or self.hasFocus():
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(CHIP_OFF_BG))
                painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 5.0, 5.0)
            if self.option.width_pt is not None:
                pen = QPen(
                    QColor(GLYPH_COLOR),
                    max(1.0, line_icon_px(self.option.width_pt)),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
                if self.option.dash == "dash":
                    pen.setStyle(Qt.PenStyle.DashLine)
                elif self.option.dash == "dot":
                    pen.setStyle(Qt.PenStyle.DotLine)
                painter.setPen(pen)
                center_y = rect.center().y()
                painter.drawLine(QPointF(24.0, center_y), QPointF(48.0, center_y))
            painter.setFont(self._label_font())
            painter.setPen(QColor(TEXT_PRIMARY))
            text_left = 56.0 if self.option.width_pt is not None else 24.0
            painter.drawText(
                QRectF(text_left, 0.0, rect.width() - text_left - 8.0, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.option.label,
            )
            if self._marked:
                painter.setPen(
                    QPen(
                        QColor(ACCENT),
                        1.8,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                center_y = rect.center().y()
                painter.drawPolyline(
                    [
                        QPointF(7.0, center_y),
                        QPointF(11.0, center_y + 4.0),
                        QPointF(18.0, center_y - 5.0),
                    ]
                )
        finally:
            painter.end()

    def _label_font(self) -> QFont:
        font = QFont(self.font())
        font.setPointSizeF(12.0)
        return font


class OptionPicker(QWidget):
    """通用档位列表：单选行发 ``option_chosen``，开关行发 ``toggle_changed``。"""

    option_chosen = Signal(str)
    toggle_changed = Signal(str, bool)

    def __init__(
        self,
        options: list[PickerOption],
        parent: QWidget | None = None,
        *,
        custom_text: str = "",
    ) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)
        self.custom_label = QLabel(custom_text, self)
        self.custom_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.custom_label.setVisible(bool(custom_text))
        root.addWidget(self.custom_label)
        self.rows: dict[str, _OptionRow] = {}
        for option in options:
            row = _OptionRow(option, self)
            if option.toggle:
                row.clicked.connect(
                    lambda _checked=False, oid=option.id: self._toggle(oid)
                )
            else:
                row.clicked.connect(
                    lambda _checked=False, oid=option.id: self.option_chosen.emit(oid)
                )
            root.addWidget(row)
            self.rows[option.id] = row

    def _toggle(self, option_id: str) -> None:
        row = self.rows[option_id]
        row.set_marked(not row.is_marked)
        self.toggle_changed.emit(option_id, row.is_marked)

    def set_radio(self, option_id: str | None) -> None:
        for row_id, row in self.rows.items():
            if not row.option.toggle:
                row.set_marked(row_id == option_id)

    def set_toggle(self, option_id: str, marked: bool) -> None:
        row = self.rows.get(option_id)
        if row is not None:
            row.set_marked(marked)

    def set_custom_text(self, text: str) -> None:
        self.custom_label.setText(text)
        self.custom_label.setVisible(bool(text))