from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QLabel, QStyle, QStyleOption, QWidget


class ElidedLabel(QLabel):
    """单行省略标签：绘制时省略，完整文本保留在 tooltip。

    ``minimumSizeHint`` 必须压到有限值：QLabel 的默认最小宽是整段文字的
    宽度，长文件名会把所在布局的 minimumSize 顶到几百上千 px，布局进入溢出
    模式，右侧控件被挤出视口。但也不能压到 0 —— 那会让布局把这一格直接挤没，
    文字彻底看不见（应当是省略显示）。
    """

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        min_width: int = 160,
    ) -> None:
        self._full_text = text or ""
        self._min_width = min_width
        super().__init__(self._full_text, parent)
        self.setMinimumWidth(min_width)
        self.setToolTip(self._full_text)

    @property
    def full_text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:  # noqa: N802 - Qt 命名
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        super().setText(self._full_text)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        return QSize(self._min_width, super().minimumSizeHint().height())

    def _elided_text(self) -> str:
        return self.fontMetrics().elidedText(
            self._full_text,
            Qt.TextElideMode.ElideRight,
            max(0, self.contentsRect().width()),
        )

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        elided = self._elided_text()
        if elided == self._full_text:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            option = QStyleOption()
            option.initFrom(self)
            self.style().drawPrimitive(
                QStyle.PrimitiveElement.PE_Widget, option, painter, self
            )
            painter.setFont(self.font())
            painter.setPen(self.palette().color(self.foregroundRole()))
            painter.drawText(
                self.contentsRect(),
                int(self.alignment()),
                elided,
            )
        finally:
            painter.end()
