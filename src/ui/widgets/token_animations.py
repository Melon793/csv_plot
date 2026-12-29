"""Token 化控件位移动画管理器（从 plot_arrange_dialog 提取，R-6）。"""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QObject, QPoint, QPropertyAnimation
from PySide6.QtWidgets import QWidget


class TokenAnimations(QObject):
    """按 token 管理 QPropertyAnimation(pos) 生命周期。

    同一 token 新建动画前应先调用 :meth:`drop`，完成回调按对象身份校验，
    防止被覆盖的旧动画 finished 误删新条目。
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._anims: dict[str, QPropertyAnimation] = {}

    def run(
        self,
        token: str,
        widget: QWidget,
        start: QPoint,
        end: QPoint,
        duration: int,
    ) -> None:
        anim = QPropertyAnimation(widget, b"pos", self)
        anim.setDuration(duration)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(start)
        anim.setEndValue(end)
        anim.setProperty("token", token)
        anim.finished.connect(self._on_finished)
        anim.start()
        self._anims[token] = anim

    def drop(self, token: str) -> None:
        anim = self._anims.pop(token, None)
        if anim is not None:
            anim.stop()
            anim.deleteLater()

    def _on_finished(self) -> None:
        anim = self.sender()
        if anim is None:
            return
        token = anim.property("token")
        if self._anims.get(token) is not anim:
            return
        self._anims.pop(token, None)
        anim.deleteLater()
