"""样式弹层内容件：语义色板、档位列表与可选的「显示颜色…」。"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QColorDialog,
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.export.ribbon import CHIP_OFF_BG, GLYPH_COLOR
from src.ui.export.style_options import (
    DASH_LABELS,
    PALETTE,
    line_icon_px,
)
from src.ui.theme import ACCENT, TEXT_MUTED, TEXT_PRIMARY

CELL_SIZE = 26
GRID_COLUMNS = 4
CELL_RADIUS = 4.0
OPTION_ROW_HEIGHT = 30
_EDGE_COLOR = "#C4C8CE"
_NO_FILL_COLOR = "#6B7280"


class _ColorCell(QAbstractButton):
    """语义色块；``color is None`` 表示无填充（白底 + 对角斜线）。"""

    def __init__(self, color: QColor | None, label: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._color = color
        self.setFixedSize(CELL_SIZE, CELL_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(label)
        self.setToolTip(label)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawRoundedRect(rect, CELL_RADIUS, CELL_RADIUS)
            if self._color is None:
                painter.setPen(
                    QPen(
                        QColor(_NO_FILL_COLOR),
                        1.2,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                painter.drawLine(rect.topLeft(), rect.bottomRight())
            else:
                painter.setBrush(self._color)
                painter.drawRoundedRect(rect, CELL_RADIUS, CELL_RADIUS)
            accent = self.isDown() or self.underMouse() or self.hasFocus()
            painter.setPen(QPen(QColor(ACCENT if accent else _EDGE_COLOR), 1.5 if accent else 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, CELL_RADIUS, CELL_RADIUS)
        finally:
            painter.end()


class ColorPicker(QWidget):
    """4×2 语义色 + 「显示颜色…」；``allow_none`` 时首格为「无填充」。"""

    color_chosen = Signal(object)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        allow_none: bool = False,
    ) -> None:
        super().__init__(parent)
        self._current_color: str | None = None
        self.color_buttons: dict[str | None, QAbstractButton] = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        entries: list[tuple[str, str | None]] = []
        if allow_none:
            entries.append(("无填充", None))
        entries.extend(PALETTE)
        for index, (name, value) in enumerate(entries):
            label = f"{name} {value.upper()}" if value else name
            color = QColor(value) if value is not None else None
            cell = _ColorCell(color, label, self)
            cell.clicked.connect(
                lambda _checked=False, chosen=value: self.color_chosen.emit(chosen)
            )
            grid.addWidget(cell, index // GRID_COLUMNS, index % GRID_COLUMNS)
            self.color_buttons[value] = cell
        root.addLayout(grid)
        self.custom_button = QPushButton("显示颜色…", self)
        self.custom_button.setAccessibleName("显示颜色")
        self.custom_button.clicked.connect(self._choose_custom)
        root.addWidget(self.custom_button)

    def set_current_color(self, color: str | None) -> None:
        self._current_color = color

    def _choose_custom(self) -> None:
        current = QColor(self._current_color or "#1658DB")
        chosen = QColorDialog.getColor(current, self.window(), "选择颜色")
        if chosen.isValid():
            self.color_chosen.emit(chosen.name())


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
                painter.drawLine(QPointF(10.0, center_y), QPointF(40.0, center_y))
            painter.setFont(self._label_font())
            painter.setPen(QColor(TEXT_PRIMARY))
            text_left = 48.0 if self.option.width_pt is not None else 12.0
            painter.drawText(
                QRectF(text_left, 0.0, rect.width() - text_left - 24.0, rect.height()),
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
                right = rect.width() - 12.0
                center_y = rect.center().y()
                painter.drawPolyline(
                    [
                        QPointF(right - 8.0, center_y),
                        QPointF(right - 4.0, center_y + 4.0),
                        QPointF(right + 3.0, center_y - 5.0),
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