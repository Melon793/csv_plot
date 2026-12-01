"""共享色块笔触：无填充小样（与 macOS Preview 的「无填充」色块同形）。

ribbon 的填充色块与颜色弹层的「无填充」样本行共用这一处画笔，
避免两处各画一份对角线。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen

NO_FILL_RED = "#D62728"
NO_FILL_BORDER = "#8A8F98"


def draw_no_fill(
    painter: QPainter,
    body: QRectF,
    *,
    radius: float = 5.0,
    border: float = 1.5,
    slash: float = 2.0,
) -> None:
    """在 ``body`` 内画白底圆角框 + 红色左下→右上斜线。"""

    painter.setBrush(QColor("#FFFFFF"))
    painter.setPen(QPen(QColor(NO_FILL_BORDER), border))
    painter.drawRoundedRect(body, radius, radius)
    inset = max(2.0, body.width() * 0.16)
    painter.setPen(
        QPen(
            QColor(NO_FILL_RED),
            slash,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
        )
    )
    painter.drawLine(
        QPointF(body.left() + inset, body.bottom() - inset),
        QPointF(body.right() - inset, body.top() + inset),
    )