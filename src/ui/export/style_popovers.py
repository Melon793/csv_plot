"""样式弹层内容件：语义色板与可选的「显示颜色…」。"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QColorDialog,
    QGridLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.ui.export.style_options import PALETTE
from src.ui.theme import ACCENT

CELL_SIZE = 26
GRID_COLUMNS = 4
CELL_RADIUS = 4.0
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