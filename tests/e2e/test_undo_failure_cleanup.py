"""结构性动作失败时必须清撤销栈（需求 FR8：禁止「既不入栈也不清栈」）。

行高落地失败：行高已经改了，但命令没有入栈 —— 栈里旧快照与现场对不上，
后续撤销会把页面恢复到与实际状态不符的旧状态。失败路径必须清栈。
"""

from __future__ import annotations

import pytest


class _PlaceholderCommand:
    """占位命令：只用来给栈里塞一条历史。"""

    label = "占位命令"

    def undo(self) -> bool:
        return True

    def redo(self) -> bool:
        return True


def _row_height_command_owner():
    """找出持有 _push_row_height_command 的事件处理器类。"""
    from src.ui.widgets import event_handler

    return next(
        obj
        for obj in vars(event_handler).values()
        if isinstance(obj, type) and hasattr(obj, "_push_row_height_command")
    )


def test_failed_row_height_change_clears_the_undo_stack(loaded_window):
    """行高落地抛异常 → 撤销栈必须被清空。"""
    mw = loaded_window
    page = mw.current_page
    assert page is not None
    assert page.plot_widgets
    pw = page.plot_widgets[0].plot_widget

    mw.undo_stack.push(_PlaceholderCommand())
    assert mw.undo_stack.undo_depth() == 1

    def boom():
        raise RuntimeError("行高落地失败")

    handler_cls = _row_height_command_owner()
    with pytest.raises(RuntimeError):
        handler_cls._push_row_height_command(None, pw, boom)

    assert mw.undo_stack.undo_depth() == 0, "失败路径必须清栈"
