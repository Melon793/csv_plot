"""撤销栈的丢弃通道与通知口径回归。

覆盖本轮审查的 5 条缺失断言：

- T-1  被丢最旧的**具体身份**（只断言深度与栈顶抓不住「丢错了哪一条」）
- T-2  push 后 redo 链真的被清空（不只是 can_redo 误报 False）
- T-3  clear() 的通知次数（顶栏按钮态刷新依赖监听器）
- A-3  can_replay() 钩子：失效命令整条丢弃，撤销不再被死命令堵死
- A-P2-4 UndoStack.push 的回放期兜底守卫
"""

from __future__ import annotations

from src.core.undo_stack import UndoStack, in_undo_replay, undo_replay_guard


class FakeCommand:
    """记录调用序列的命令替身。"""

    def __init__(self, label: str, *, fail_undo: bool = False):
        self.label = label
        self.calls: list[str] = []
        self._fail_undo = fail_undo

    def undo(self) -> bool:
        self.calls.append("undo")
        return not self._fail_undo

    def redo(self) -> bool:
        self.calls.append("redo")
        return True


class StaleCommand(FakeCommand):
    """目标已失效的命令：回放前自检即可判定不可回放。"""

    def __init__(self, label: str, *, stale: bool = True):
        super().__init__(label)
        self._stale = stale

    def can_replay(self) -> bool:
        return not self._stale


def test_dropped_oldest_command_identity_is_pinned():
    """超限时丢的必须是最旧那一条（深度与栈顶断言抓不住丢错）。"""
    stack = UndoStack(limit=3)
    for index in range(5):
        stack.push(FakeCommand(f"cmd{index}"))

    assert [command.label for command in stack._undo] == ["cmd2", "cmd3", "cmd4"]
    assert stack.undo_depth() == 3
    assert stack.peek_undo_label() == "cmd4"


def test_push_clears_the_redo_stack_itself():
    """push 必须真清 redo 链，而不只是让 can_redo 误报 False。"""
    stack = UndoStack()
    stack.push(FakeCommand("cmd0"))
    stack.undo()
    assert stack.redo_depth() == 1

    stack.push(FakeCommand("cmd1"))

    assert stack.redo_depth() == 0
    assert stack.can_redo is False
    assert stack.redo() is None


def test_clear_notifies_listeners_once_per_call():
    """clear() 必须幂等地通知监听器（按钮态靠它刷新）。"""
    stack = UndoStack()
    notified: list[int] = []
    stack.add_listener(lambda: notified.append(stack.undo_depth()))

    stack.push(FakeCommand("cmd0"))
    stack.clear("测试")
    stack.clear("测试")

    assert notified == [1, 0, 0]


def test_stale_command_is_discarded_and_undo_continues():
    """自检失效的命令整条丢弃：撤销不再被死命令永久堵死。"""
    stack = UndoStack()
    good = FakeCommand("删除曲线 a")
    stale = StaleCommand("修改 b 样式")
    stack.push(good)
    stack.push(stale)

    assert stack.undo() is None
    assert stack.undo_depth() == 1, "失效命令应整条丢弃，不得继续堵在栈顶"
    assert stack.redo_depth() == 0, "丢弃的命令不得进 redo 栈"

    assert stack.undo() is good
    assert stack.undo_depth() == 0


def test_failing_command_still_stays_on_top():
    """执行失败仍按需求留在栈顶（与自检丢弃是两条不同通道）。"""
    stack = UndoStack()
    failing = FakeCommand("删除曲线 a", fail_undo=True)
    stack.push(failing)

    assert stack.undo() is None
    assert stack.undo_depth() == 1
    assert stack.peek_undo_label() == "删除曲线 a"


def test_push_during_replay_is_ignored():
    """回放期兜底守卫：绕过 push_undo_command 直接 push 也不得入栈。"""
    stack = UndoStack()
    command = FakeCommand("删除曲线 a")

    with undo_replay_guard():
        assert in_undo_replay() is True
        stack.push(command)

    assert stack.undo_depth() == 0
    assert stack.can_undo is False
