"""撤销 / 重做命令与回放器。

命令负责「改回去」，栈（``src/core/undo_stack.py``）只管顺序；两者都不碰
UI 状态栏播报——播报出口在主窗口（需求 v0.7 §5.5）。

两条硬约束：

- **回放期抑制**：整段回放包在 :func:`undo_replay_guard` 里，期间所有
  push 入口直接 return。回放全在主线程，故用模块级计数判定，不看线程。
- **弱引用目标**：命令只弱引用它作用的页 / 子图；目标失效则整条命令作废，
  不得让已 dispose 的页被栈强引用住。
"""

from __future__ import annotations

import weakref
from contextlib import contextmanager

from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
)

from src.core.config import widget_alive

#: 回放深度计数（> 0 表示正在回放）
_REPLAY_DEPTH = 0


def focus_in_text_editor() -> bool:
    """当前焦点是否落在文本编辑控件上（撤销 / 重做快捷键的让位判据）。

    离屏 probe 实测 QLineEdit / QSpinBox / QTextEdit 聚焦时，
    ApplicationShortcut 的 Ctrl+Z 不触发——控件走自己的 StandardKey.Undo。
    但离屏结论不等于真机结论，且 probe 没覆盖可编辑 QComboBox、
    QPlainTextEdit 与表格内嵌编辑器，故 handler 里再兜一层白名单早退。
    """
    widget = QApplication.focusWidget()
    if widget is None:
        return False
    if isinstance(widget, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
        return True
    if isinstance(widget, QComboBox) and widget.isEditable():
        return True
    return False


@contextmanager
def undo_replay_guard():
    """回放期抑制守卫：期间所有 push 入口直接 return。

    回放全在主线程，故用模块级计数判定，不看线程——跨线程的 push 在本仓
    不存在（命令都只碰主线程上的页与子图）。
    """
    global _REPLAY_DEPTH
    _REPLAY_DEPTH += 1
    try:
        yield
    finally:
        _REPLAY_DEPTH -= 1


def in_undo_replay() -> bool:
    """当前是否处于回放期。"""
    return _REPLAY_DEPTH > 0


class CommandBase:
    """命令基类：弱引用持有目标页 / 子图，任一目标失效则整条命令作废。

    ``targets_alive()`` 由栈在执行前判定：目标没了（页被关、子图被销毁）
    就不该回放这条命令——回放会摸到死控件。
    """

    def __init__(self, label: str, *, pages=None, widgets=None) -> None:
        self.label = label
        self._page_refs = [weakref.ref(page) for page in (pages or ())]
        self._widget_refs = [weakref.ref(widget) for widget in (widgets or ())]

    def targets_alive(self) -> bool:
        """目标是否全部存活。"""
        for ref in self._page_refs:
            if ref() is None:
                return False
        for ref in self._widget_refs:
            widget = ref()
            if widget is None or not widget_alive(widget):
                return False
        return True

    def undo(self) -> bool:  # pragma: no cover - 基类不实现
        raise NotImplementedError

    def redo(self) -> bool:  # pragma: no cover - 基类不实现
        raise NotImplementedError
