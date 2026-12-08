"""撤销栈语义：顺序 / 深度上限 / redo 清理 / 失败不入栈 / 幂等清栈。"""

from __future__ import annotations

from src.core.undo_stack import DEFAULT_UNDO_LIMIT, UndoStack


class FakeCommand:
    """记录调用序列的命令替身。"""

    def __init__(self, label: str, *, fail_undo: bool = False, fail_redo: bool = False):
        self.label = label
        self.calls: list[str] = []
        self._fail_undo = fail_undo
        self._fail_redo = fail_redo

    def undo(self) -> bool:
        self.calls.append("undo")
        return not self._fail_undo

    def redo(self) -> bool:
        self.calls.append("redo")
        return not self._fail_redo


def test_push_then_undo_then_redo_walks_the_stack():
    stack = UndoStack()
    first = FakeCommand("删除曲线 a")
    second = FakeCommand("新增曲线 b")
    stack.push(first)
    stack.push(second)

    assert stack.can_undo is True
    assert stack.can_redo is False
    assert stack.peek_undo_label() == "新增曲线 b"

    assert stack.undo() is second
    assert stack.can_redo is True
    assert stack.peek_redo_label() == "新增曲线 b"

    assert stack.redo() is second
    assert stack.can_redo is False
    assert stack.peek_undo_label() == "新增曲线 b"

    assert first.calls == []
    assert second.calls == ["undo", "redo"]


def test_push_clears_the_redo_chain():
    stack = UndoStack()
    stack.push(FakeCommand("删除曲线 a"))
    stack.undo()
    assert stack.can_redo is True

    stack.push(FakeCommand("新增曲线 b"))
    assert stack.can_redo is False
    assert stack.redo() is None


def test_limit_drops_the_oldest_command():
    stack = UndoStack(limit=3)
    commands = [FakeCommand(f"cmd{i}") for i in range(5)]
    for command in commands:
        stack.push(command)

    assert stack.undo_depth() == 3
    assert stack.peek_undo_label() == "cmd4"
    # 最旧的两条被丢掉
    stack.undo()
    stack.undo()
    stack.undo()
    assert stack.can_undo is False


def test_default_limit_is_fifty():
    assert DEFAULT_UNDO_LIMIT == 50
    assert UndoStack().limit == 50


def test_failed_undo_keeps_the_command_in_place():
    stack = UndoStack()
    failing = FakeCommand("删除曲线 a", fail_undo=True)
    stack.push(failing)

    assert stack.undo() is None
    assert stack.undo_depth() == 1, "失败时命令必须留在栈顶"
    assert stack.can_redo is False, "失败不得进 redo 栈"
    assert stack.peek_undo_label() == "删除曲线 a"


def test_failed_redo_keeps_the_command_in_the_redo_stack():
    stack = UndoStack()
    failing = FakeCommand("删除曲线 a", fail_redo=True)
    stack.push(failing)
    stack.undo()

    assert stack.redo() is None
    assert stack.redo_depth() == 1, "失败时命令必须留在 redo 栈顶"
    assert stack.can_undo is False


def test_clear_is_idempotent_and_notifies_listeners():
    stack = UndoStack()
    notified: list[int] = []
    stack.add_listener(lambda: notified.append(stack.undo_depth()))

    stack.push(FakeCommand("删除曲线 a"))
    stack.clear("测试")
    stack.clear("测试")

    assert stack.can_undo is False
    assert stack.can_redo is False
    assert stack.undo_depth() == 0 and stack.redo_depth() == 0


def test_listener_runs_after_the_command_replay_finished():
    """监听器在命令回放结束之后才被调用：回放中途不得刷 UI。"""
    stack = UndoStack()
    order: list[str] = []

    class OrderedCommand(FakeCommand):
        def undo(self) -> bool:
            order.append("replay")
            return super().undo()

    stack.add_listener(lambda: order.append("listener"))
    stack.push(OrderedCommand("删除曲线 a"))
    order.clear()

    stack.undo()
    assert order == ["replay", "listener"]


def test_undo_on_empty_stack_returns_none():
    stack = UndoStack()
    assert stack.undo() is None
    assert stack.redo() is None
    assert stack.peek_undo_label() is None
    assert stack.peek_redo_label() is None


def test_replay_guard_covers_the_whole_replay():
    """回放期抑制必须覆盖整段回放：命令执行期间 in_undo_replay() 为真。

    否则回放触发的副作用（如页签拖动引发 tabMoved → 同步 pages 顺序）
    会被当成用户操作再推一条命令。
    """
    from src.core.undo_stack import in_undo_replay

    stack = UndoStack()
    observed: list[bool] = []

    class GuardCommand(FakeCommand):
        def undo(self) -> bool:
            observed.append(in_undo_replay())
            return super().undo()

        def redo(self) -> bool:
            observed.append(in_undo_replay())
            return super().redo()

    stack.push(GuardCommand("受守卫的命令"))
    stack.undo()
    stack.redo()
    assert observed == [True, True]
    assert in_undo_replay() is False
