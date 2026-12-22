"""QThread 安全关闭等待帮助（Phase 2 2A-2）。

背景：慢盘/网盘读取的不可中断 I/O（含统计分块）可能持续数秒。关闭窗口/
重载期间若直接阻塞 wait()，事件循环停摆、窗口假死；若 wait(timeout) 超时
就放弃，则运行中的 QThread 随宿主销毁会触发
"QThread: Destroyed while thread is still running" 并可能直接 abort。

约定（已拍板决策 6）：
- 循环 `wait(50) + processEvents(ExcludeUserInputEvents)` 直到线程真正结束；
- 3 s / 10 s 仅打 warning（含 label 与已等待时长，不含真实路径），不调用
  terminate()，不放弃等待，不提前析构运行中的 QThread；
- 泵事件排除用户输入，避免等待窗口里用户又点进新操作；调用方仍需先置
  stop/cancel 标志与（如适用）`_is_being_destroyed` 防重入标志。
"""

from __future__ import annotations

import time

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from src.core import config as config_module
from src.core.logger import get_logger

logger = get_logger("ui.thread_wait")


def wait_qthread_gracefully(
    thread,
    *,
    label: str,
    warn_after_s: float | None = None,
    second_warn_s: float | None = None,
    pump_events: bool = True,
    log=None,
) -> bool:
    """等待 QThread 结束并保持事件循环响应；超时只告警，从不终止线程。

    Args:
        thread: 具备 ``isRunning()`` / ``wait(ms)`` 的对象（QThread 或测试替身）。
        label: 日志中的匿名标签（如「变量信息统计线程」），不得含真实路径。
        warn_after_s: 首次告警阈值；None 时取 config.SHUTDOWN_WARN_AFTER_S。
        second_warn_s: 二次告警阈值；None 时取 config.SHUTDOWN_SECOND_WARN_AFTER_S。
        pump_events: 每次等待超时后放行 ExcludeUserInputEvents 事件。
        log: 可注入记录器（默认模块 logger）。

    Returns:
        bool: True 表示线程已停止（含对象已销毁/从未运行）；正常路径恒为 True。
    """
    if thread is None:
        return True
    try:
        if not thread.isRunning():
            return True
    except (RuntimeError, TypeError, AttributeError):
        return True

    warn_after = (
        config_module.SHUTDOWN_WARN_AFTER_S
        if warn_after_s is None
        else float(warn_after_s)
    )
    second_warn = (
        config_module.SHUTDOWN_SECOND_WARN_AFTER_S
        if second_warn_s is None
        else float(second_warn_s)
    )
    if second_warn < warn_after:
        second_warn = warn_after
    log_fn = log if log is not None else logger
    started = time.monotonic()
    warned_first = False
    warned_second = False

    while True:
        try:
            if thread.wait(50):
                return True
            running = thread.isRunning()
        except (RuntimeError, TypeError, AttributeError):
            # C++ 对象已销毁等场景：无需也无法再等
            return True
        if not running:
            return True
        if pump_events:
            app = QApplication.instance()
            if app is not None:
                app.processEvents(
                    QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                )
        elapsed = time.monotonic() - started
        if not warned_first and elapsed >= warn_after:
            log_fn.warning(
                "%s 已等待 %.1fs 仍未退出，继续等待并保持窗口响应",
                label,
                elapsed,
            )
            warned_first = True
        if (
            not warned_second
            and second_warn > warn_after
            and elapsed >= second_warn
        ):
            log_fn.warning(
                "%s 已等待 %.1fs 仍未退出，继续等待（不终止线程）",
                label,
                elapsed,
            )
            warned_second = True
