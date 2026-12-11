"""撤销 / 重做命令栈：纯逻辑，不依赖 Qt。

栈只存命令对象——命令自己知道怎么撤销、怎么重做。栈负责顺序、深度上限、
redo 链清理与变更通知，不碰任何绘图状态。

口径（需求 v0.7 §5.2 / §5.3）：

- 深度上限 50：超出丢最旧，不播报。
- ``push`` 一律清空 redo 链：撤销之后若又做了新操作，重做链即作废。
- ``undo()`` / ``redo()`` 失败（命令返回 False）时命令留在原位，
  栈深度与顺序都不动。
- 回放**抛异常**的坏命令整条丢弃（不留原位）：一条必然失败的命令留在
  栈顶，会让此后每次撤销都撞上它 —— 该会话的撤销功能彻底失效，下面的
  正常命令也永远够不着。丢弃后异常继续上抛，由调用方播报失败。
- 命令可实现可选钩子 ``can_replay()``：回放**之前**自检目标是否还有效。
  返回 False 时命令按「目标失效」整条丢弃（不进 redo 栈），栈深变小——
  否则一条已经失效的命令会永久堵在栈顶，撤销对该会话彻底失效。
- 监听器在命令回放**结束之后**才被调用（回放中途不刷按钮态）。
- ``clear()`` 幂等。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Protocol

#: 栈深度上限（需求 D2：50 步）
DEFAULT_UNDO_LIMIT = 50

#: 回放深度计数（> 0 表示正在回放）
_REPLAY_DEPTH = 0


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


class Command(Protocol):
    """一条可撤销的命令。

    ``label`` 是给人看的动作名（状态栏播报与按钮 tooltip 都用它）。
    ``undo`` / ``redo`` 返回 False 表示执行失败：栈不得改动。

    可选钩子 ``can_replay() -> bool`` 在回放**之前**自检目标是否还有效：
    返回 False 时命令被整条丢弃（见模块口径）。不实现该钩子时一律视为
    可回放（纯标量命令没有目标）。
    """

    label: str

    def undo(self) -> bool:  # pragma: no cover - 协议声明
        ...

    def redo(self) -> bool:  # pragma: no cover - 协议声明
        ...


def _targets_alive(command) -> bool:
    """命令的目标是否仍存活。

    命令可提供 ``targets_alive()``（弱引用持有页 / 子图）；不提供时
    一律视为存活（纯标量命令没有目标）。
    """
    check = getattr(command, "targets_alive", None)
    if callable(check):
        return bool(check())
    return True


def _can_replay(command) -> bool:
    """命令是否仍可回放（可选钩子 ``can_replay``）。

    与 ``_targets_alive`` 同款语义：钩子不存在时一律视为可回放。
    """
    check = getattr(command, "can_replay", None)
    if callable(check):
        return bool(check())
    return True


class UndoStack:
    """命令栈：顺序、深度上限、redo 清理、变更通知。"""
    def __init__(self, limit: int = DEFAULT_UNDO_LIMIT) -> None:
        self._limit = max(1, int(limit))
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._listeners: list[Callable[[], None]] = []

    # -- 读 ------------------------------------------------------------
    @property
    def limit(self) -> int:
        return self._limit

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo_depth(self) -> int:
        return len(self._undo)

    def redo_depth(self) -> int:
        return len(self._redo)

    def peek_undo_label(self) -> str | None:
        """栈顶待撤销命令的动作名；空栈返回 None。"""
        return self._undo[-1].label if self._undo else None

    def peek_redo_label(self) -> str | None:
        """栈顶待重做命令的动作名；空栈返回 None。"""
        return self._redo[-1].label if self._redo else None

    # -- 写 ------------------------------------------------------------
    def push(self, command: Command) -> None:
        """入栈：清空 redo 链，超限丢最旧。"""
        if in_undo_replay():
            # 兜底守卫：正常入口 push_undo_command 已挡过回放期，这里再挡
            # 一次，防止绕过它直接 push 的调用点在回放中把命令重新入栈。
            return
        self._redo.clear()
        self._undo.append(command)
        while len(self._undo) > self._limit:
            self._undo.pop(0)
        self._notify()

    def undo(self) -> Command | None:
        """撤销栈顶命令；成功返回该命令，失败或空栈返回 None。

        命令返回 False（执行失败）时它留在栈顶：栈深度与顺序都不变，
        用户可以再试一次或改用别的操作。

        目标已失效（页被关、子图被销毁）时整条命令丢弃：回放会摸到死控件。
        命令自检 ``can_replay()`` 为假（变量已被删、曲线已被换）时同样整条
        丢弃：否则它会永久堵在栈顶，撤销对该会话彻底失效。

        回放抛异常的坏命令也整条丢弃（异常继续上抛给调用方播报）：留在
        栈顶同样会让此后每次撤销都撞上它。
        """
        if not self._undo:
            return None
        command = self._undo[-1]
        if not _targets_alive(command):
            self._undo.pop()
            self._notify()
            return None
        if not _can_replay(command):
            self._undo.pop()
            self._notify()
            return None
        try:
            with undo_replay_guard():
                if not command.undo():
                    return None
        except Exception:
            # 抛异常的坏命令整条丢弃：留在栈顶会让此后每次撤销都撞上它
            # （一条必然失败的命令 → 该会话撤销彻底失效，下面的正常命令
            # 也永远够不着）。先弹出再上抛：调用方播报失败，栈已可继续
            # 撤销下一条命令。
            self._undo.pop()
            self._notify()
            raise
        self._undo.pop()
        self._redo.append(command)
        self._notify()
        return command

    def redo(self) -> Command | None:
        """重做栈顶命令；成功返回该命令，失败或空栈返回 None。

        失败语义与 :meth:`undo` 一致：命令留在 redo 栈顶。
        """
        if not self._redo:
            return None
        command = self._redo[-1]
        if not _targets_alive(command):
            self._redo.pop()
            self._notify()
            return None
        if not _can_replay(command):
            self._redo.pop()
            self._notify()
            return None
        try:
            with undo_replay_guard():
                if not command.redo():
                    return None
        except Exception:
            # 同 undo：坏命令整条丢弃，不得留在 redo 栈顶反复撞。
            self._redo.pop()
            self._notify()
            raise
        self._redo.pop()
        self._undo.append(command)
        self._notify()
        return command

    def clear(self, reason: str = "") -> None:
        """清空两栈（幂等）。

        ``reason`` 只用于调用方自述清栈原因（不落日志、不做分支），
        便于读代码时看清这次清栈是哪个入口触发的。
        """
        self._undo.clear()
        self._redo.clear()
        self._notify()

    def add_listener(self, callback: Callable[[], None]) -> None:
        """登记栈变更回调；回调在命令回放结束之后才被调用。"""
        self._listeners.append(callback)

    def _notify(self) -> None:
        for callback in tuple(self._listeners):
            callback()
