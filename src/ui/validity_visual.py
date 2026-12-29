"""变量有效性色块映射与列表项委托基类（R-1）。

集中维护绿/橙/红三档语义色与绘制骨架，供左侧变量表、变量搜索栏候选列表、
变量信息窗口共用，防止各处手写副本静默漂移。
"""

from __future__ import annotations

from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QStyle, QStyledItemDelegate

from src.data.var_info import CONST, INVALID, VALID

VALIDITY_SQUARE_MAX_PX = 12


def validity_color(validity: int | None) -> QColor | None:
    """返回有效性对应的语义色（有效=绿、常数=橙、无效=红、其余=None）。"""
    if validity == VALID:
        return QColor(0, 200, 0)
    if validity == CONST:
        return QColor(255, 140, 0)
    if validity == INVALID:
        return QColor(255, 0, 0)
    return None


class ValiditySquareDelegate(QStyledItemDelegate):
    """带有效性色块且抑制悬停/焦点反馈的列表委托基类。"""

    @staticmethod
    def _strip_hover_and_focus(option) -> None:
        option.state &= ~QStyle.StateFlag.State_MouseOver
        option.state &= ~QStyle.StateFlag.State_HasFocus

    @staticmethod
    def _draw_background(painter, option) -> None:
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, option.palette.highlight())
        else:
            painter.fillRect(option.rect, option.palette.base())
        painter.restore()

    @staticmethod
    def _draw_validity_square(
        painter, rect: QRect, color: QColor, *, left_margin: int
    ) -> int:
        square_size = min(rect.height() - 4, VALIDITY_SQUARE_MAX_PX)
        square_x = rect.left() + left_margin
        square_y = rect.top() + (rect.height() - square_size) // 2
        painter.save()
        painter.setPen(QPen(color, 1))
        painter.setBrush(color)
        painter.drawRect(square_x, square_y, square_size, square_size)
        painter.restore()
        return square_size

    @staticmethod
    def _get_validity_color(valid: int | None) -> QColor | None:
        return validity_color(valid)
