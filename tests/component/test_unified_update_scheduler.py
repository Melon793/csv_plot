"""UnifiedUpdateScheduler（core/scheduler.py）组件测试。

覆盖：
- 防抖合并（同 key 多次 schedule 到期只执行一次）；
- order 排序与未注册 key 忽略；
- key 隔离与 cancel（定向取消 / 全量取消停表）；
- run_immediately（定向立即执行并移出 pending / 无参按 order+剩余 pending 执行）；
- 回调异常隔离（前一个抛错不阻断同批后续回调）；
- 宿主销毁安全（parent 销毁后待触发定时器不回调）。
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QWidget

from src.core.scheduler import UnifiedUpdateScheduler
from tests.fixtures.waits import flush_deferred_deletes


def test_debounce_merges_repeated_schedule_calls(qtbot):
    calls: list[str] = []
    scheduler = UnifiedUpdateScheduler(delay_ms=25)
    scheduler.register("style", lambda: calls.append("style"))

    for _ in range(5):
        scheduler.schedule("style")

    assert scheduler._timer.isActive() is True
    qtbot.waitUntil(lambda: len(calls) == 1, timeout=1000)
    qtbot.wait(50)
    assert calls == ["style"]


def test_order_is_respected_and_unknown_keys_are_ignored(qtbot):
    calls: list[str] = []
    scheduler = UnifiedUpdateScheduler(
        delay_ms=20, order=("style", "cursor", "stats")
    )
    for key in ("style", "cursor", "stats", "extra"):
        scheduler.register(key, lambda k=key: calls.append(k))

    # 未注册 key 不启动定时器
    scheduler.schedule("unknown")
    assert scheduler._timer.isActive() is False
    assert scheduler._pending == []

    # 乱序调度仍按 order 优先，未列入 order 的 key 追加在末尾
    scheduler.schedule("extra", "stats", "unknown", "style", "cursor")
    qtbot.waitUntil(lambda: len(calls) == 4, timeout=1000)
    assert calls == ["style", "cursor", "stats", "extra"]


def test_cancel_is_isolated_per_key_and_empty_cancel_stops_timer(qtbot):
    calls: list[str] = []
    scheduler = UnifiedUpdateScheduler(delay_ms=25)
    scheduler.register("a", lambda: calls.append("a"))
    scheduler.register("b", lambda: calls.append("b"))

    scheduler.schedule("a", "b")
    scheduler.cancel("a")
    assert scheduler._pending == ["b"]
    assert scheduler._timer.isActive() is True

    qtbot.waitUntil(lambda: calls == ["b"], timeout=1000)
    qtbot.wait(50)
    assert calls == ["b"]

    calls.clear()
    scheduler.schedule("a", "b")
    scheduler.cancel()
    assert scheduler._pending == []
    assert scheduler._timer.isActive() is False
    qtbot.wait(60)
    assert calls == []


def test_run_immediately_targeted_and_full_order(qtbot):
    calls: list[str] = []
    scheduler = UnifiedUpdateScheduler(delay_ms=40, order=("first", "second"))
    for key in ("first", "second", "extra"):
        scheduler.register(key, lambda k=key: calls.append(k))

    # 定向立即执行应从 pending 中移出，到期后不得重复执行
    scheduler.schedule("first", "second")
    scheduler.run_immediately("first")
    assert calls == ["first"]
    assert scheduler._pending == ["second"]

    qtbot.waitUntil(lambda: calls == ["first", "second"], timeout=1000)
    qtbot.wait(60)
    assert calls == ["first", "second"]

    # 无参 run_immediately 按 order + 不在 order 中的 pending 执行
    calls.clear()
    scheduler.schedule("extra")
    scheduler.run_immediately()
    assert calls == ["first", "second", "extra"]
    assert scheduler._pending == []


def test_callback_exception_does_not_block_following_callbacks(qtbot):
    calls: list[str] = []
    scheduler = UnifiedUpdateScheduler(delay_ms=20, order=("boom", "after"))

    def fail():
        calls.append("boom")
        raise RuntimeError("boom")

    scheduler.register("boom", fail)
    scheduler.register("after", lambda: calls.append("after"))

    scheduler.schedule("boom", "after")
    qtbot.waitUntil(lambda: calls == ["boom", "after"], timeout=1000)


def test_destroying_parent_suppresses_pending_callback(qtbot):
    calls: list[str] = []
    host = QWidget()
    scheduler = UnifiedUpdateScheduler(delay_ms=35, parent=host)
    scheduler.register("style", lambda: calls.append("style"))

    scheduler.schedule("style")
    assert scheduler._timer.isActive() is True

    host.deleteLater()
    flush_deferred_deletes()
    qtbot.wait(90)

    assert calls == []
