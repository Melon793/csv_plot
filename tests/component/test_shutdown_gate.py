"""QThread 安全关闭门控测试（Phase 2 2A-2 / 决策 6 慢读 3.5 s）。

覆盖：
- 共享 wait_qthread_gracefully：循环 wait(50)+processEvents(ExcludeUserInput
  Events)，慢读期间事件循环可跑 QTimer，3 s/10 s 只打 warning，不 terminate；
- VarInfoWorker.shutdown(timeout_ms) 不再超时弃等：默认 3 s 告警但继续等到
  线程真正停止；幂等/未启动快速返回；
- 慢读 3.5 s（不可中断 compute_stats 块）关闭变量信息窗口：事件循环泵保持
  响应、3 s warning 出现、线程停止后无运行中 QThread 可被销毁。
"""

from __future__ import annotations

import logging
import threading
import time

import pytest

from PySide6.QtCore import QEventLoop, QThread, QTimer

from src.core import config as config_module
from src.ui.qt_thread_wait import wait_qthread_gracefully
from tests.fixtures.waits import wait_until


class _RecordingLog:
    def __init__(self):
        self.warnings: list[str] = []

    def warning(self, msg, *args):
        self.warnings.append(msg % args if args else str(msg))

    def debug(self, *_a, **_k):
        pass

    def info(self, *_a, **_k):
        pass


class _GateThread(QThread):
    """真实 QThread：卡在 threading.Event 上模拟不可中断慢读。"""

    def __init__(self, gate: threading.Event):
        super().__init__()
        self._gate = gate

    def run(self):
        self._gate.wait(10.0)


class _FakeThreadNoTerminate:
    """替代对象：故意不提供 terminate，若循环误调用会立刻 AttributeError。"""

    def __init__(self, steps: int = 4):
        self.steps = steps
        self.waits: list[int] = []
        self.running = True

    def isRunning(self):
        return self.running

    def wait(self, ms):
        self.waits.append(ms)
        if len(self.waits) >= self.steps:
            self.running = False
            return True
        return False


def test_wait_helper_pumps_events_warns_and_never_terminates(qapp):
    gate = threading.Event()
    thread = _GateThread(gate)
    log = _RecordingLog()
    fired = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: (fired.append(True), gate.set()))
    thread.start()
    try:
        timer.start(150)
        t0 = time.monotonic()
        stopped = wait_qthread_gracefully(
            thread,
            label="慢读测试线程",
            warn_after_s=0.05,
            second_warn_s=0.12,
            pump_events=True,
            log=log,
        )
        elapsed = time.monotonic() - t0
    finally:
        gate.set()
        timer.stop()
    assert stopped is True
    assert thread.isRunning() is False
    assert thread.wait(1000) is True
    assert fired == [True], "等待期间必须泵事件，QTimer 才能触发"
    assert elapsed >= 0.12
    assert len(log.warnings) >= 2, f"3s/10s 阈值应各告警一次（测试缩短阈值）: {log.warnings}"
    assert any("慢读测试线程" in w for w in log.warnings)
    assert any("不终止线程" in w for w in log.warnings)
    thread.deleteLater()


def test_wait_helper_does_not_touch_terminate():
    fake = _FakeThreadNoTerminate(steps=3)
    log = _RecordingLog()
    assert wait_qthread_gracefully(
        fake, label="替身", warn_after_s=99, second_warn_s=99, pump_events=False, log=log
    ) is True
    assert fake.waits == [50, 50, 50]
    assert fake.running is False


def test_wait_helper_returns_fast_for_not_started_and_destroyed_guard():
    class _NotRunning:
        def __init__(self):
            self.waits = []

        def isRunning(self):
            return False

        def wait(self, ms):
            self.waits.append(ms)
            return True

    obj = _NotRunning()
    assert wait_qthread_gracefully(obj, label="x") is True
    assert obj.waits == []

    class _Broken:
        def isRunning(self):
            raise RuntimeError("Internal C++ object already deleted")

    assert wait_qthread_gracefully(_Broken(), label="x") is True
    assert wait_qthread_gracefully(None, label="x") is True


def test_var_info_worker_shutdown_fast_paths_and_idempotent(qapp):
    from src.ui.dialogs import variable_info_dialog as vid_mod

    worker = vid_mod.VarInfoWorker(None)
    # 从未启动：直接返回 True 且不挂起
    assert worker.shutdown() is True
    assert worker.isRunning() is False
    assert worker.shutdown(3000) is True
    worker.deleteLater()


@pytest.mark.slow_timing
def test_var_info_worker_slow_read_3_5s_warns_and_waits_to_real_stop(
    qapp, env, monkeypatch, caplog
):
    """慢读 3.5 s（不响应取消的块）关闭变量信息窗口：不弃等、不冻结、3 s 告警。"""
    from src.ui.dialogs import variable_info_dialog as vid_mod

    def slow_stats(_loader, _name, cancel_cb=None):
        time.sleep(3.5)
        return vid_mod.var_info.VarStats(computed=True)

    monkeypatch.setattr(vid_mod.var_info, "compute_stats", slow_stats)

    dlg = vid_mod.VariableInfoDialog.popup(["speed"], parent=env.mw)
    assert wait_until(lambda: dlg.worker._current == "speed", 5.0), "任务未进入运行态"
    assert dlg.worker.isRunning() is True

    timer_fired = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: timer_fired.append(True))
    timer.start(200)

    with caplog.at_level(logging.WARNING, logger=vid_mod.__name__):
        t0 = time.monotonic()
        dlg.shutdown_worker()
        elapsed = time.monotonic() - t0

    assert timer_fired == [True], "关闭等待期间事件循环必须保持响应（泵事件）"
    assert dlg.worker.isRunning() is False, "shutdown 必须等到线程真正停止，不能超时弃等"
    assert elapsed >= 3.4
    assert any(
        "变量信息统计线程" in rec.getMessage() and "继续等待" in rec.getMessage()
        for rec in caplog.records
    ), "默认 3 s 阈值应打出 warning"
    # 幂等 + 关后 submit 被忽略（不重新拉起）
    dlg.shutdown_worker()
    assert dlg.worker.isRunning() is False


def test_main_window_shutdown_var_info_worker_uses_safe_gate(qapp, env):
    """MainWindow._shutdown_var_info_worker 走修正后的等待门控并停掉线程。"""
    from src.ui.dialogs import variable_info_dialog as vid_mod
    from src.ui.main_window import MainWindow

    dlg = vid_mod.VariableInfoDialog.popup(["speed"], parent=env.mw)
    assert wait_until(lambda: dlg.worker.isRunning(), 5.0)

    class _Host:
        _logger = _RecordingLog()

    MainWindow._shutdown_var_info_worker(_Host())
    assert dlg.worker.isRunning() is False
