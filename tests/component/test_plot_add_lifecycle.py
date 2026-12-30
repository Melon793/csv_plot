"""Phase 2 2B-3：生命周期、reload、retire_loader 与关闭集成测试。

覆盖（对应计划 §8 与复审 N2/N3/N9）：
- retire_loader 四种场景：无 worker（懒启动）/worker idle/worker busy（取消
  旧 job 后关闭）/coordinator 不存在回退同步 close；旧 loader 强引用保持到
  worker 关闭完成（weakref/计数），此后释放；
- shutdown：置停止清队列/pending、泵事件等待 worker join（3 s/10 s 只告警）、
  慢读 3.5 s 不弃等/不出现 QThread Destroyed while running、关闭期间 QTimer
  可跑、pending 归零、loader_closed 槽回收 retire 强引用；
- 停止后才来的 retire_loader 留给 finish_retire_cleanup（N3 顺序：在 VarInfo/
  数据加载线程 join 之后由 UI 线程补关）；
- MainWindow.closeEvent 接入顺序（coordinator.shutdown → var_info →
  data_load → finish_retire_cleanup → layout → loader.close）；
- FileLoaderManager._begin_data_reload 先 invalidate 再采身份快照；
  _release_old_data 走 retire_loader（有 coordinator）或同步 close 回退；
- purge_page 清理页面/编辑器 pending 并静默丢弃迟到结果。
"""

from __future__ import annotations

import threading
import time
import types
import weakref
from collections import OrderedDict

import numpy as np
import pytest

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QMainWindow, QMessageBox, QWidget

from src.ui.file_loader_manager import FileLoaderManager
from src.ui.main_window import MainWindow
from src.ui.plot_add_coordinator import PlotAddCoordinator
from src.ui.main_window_state import MainWindowStateMixin
from tests.fixtures.waits import flush_deferred_deletes, wait_until


class _FakeLayoutManager:
    def __init__(self):
        self.refresh_calls = 0

    def request_mark_stats_refresh(self, *_a, **_k):
        self.refresh_calls += 1


class _FakeMainWindow(MainWindowStateMixin):
    def __init__(self, loader=None):
        self.loader = loader
        self._data_version = 0
        self._is_being_destroyed = False
        self.layout_manager = _FakeLayoutManager()
        self.pages = []


class _LifecycleLoader:
    LOADER_TYPE = "mdf"

    def __init__(self, gate=None, close_gate=None, name="a"):
        self.x = np.array([0.0, 1.0], dtype=np.float64)
        self.y_map = {name: np.array([1.0, 2.0])}
        self.name = name
        self.var_names = [name]
        self.df_validity = {name: 1}
        self.units = {name: ""}
        self.datalength = 2
        self.gate = gate
        self.close_gate = close_gate
        self.read_started = threading.Event()
        self.read_calls = []
        self.close_calls = 0
        self.release_calls = 0
        self._closed = False

    @property
    def global_time_range(self):
        return (0.0, 1.0)

    def get_metadata(self, name):
        return types.SimpleNamespace(
            group_index=0,
            sample_count=2,
            is_enum=False,
            is_time_channel=False,
            is_date=False,
            is_time_of_day=False,
            unit="",
        )

    def get_var_group_index(self, name):
        return 0

    def get_group_time_array(self, group_index):
        return self.x

    def get_xy_arrays(self, name):
        self.read_calls.append(name)
        self.read_started.set()
        if self.gate is not None:
            self.gate.wait(5.0)
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        return self.x, self.y_map[name], "", {}

    def get_series(self, name):
        import pandas as pd

        return pd.Series(self.y_map[name], name=name)

    def get_value_from_name(self, name):
        return self.x, self.y_map[name], "", {}

    def close(self):
        self.close_calls += 1
        if self.close_gate is not None:
            self.close_gate.wait(5.0)
        self._closed = True

    def release_memory(self):
        self.release_calls += 1


class _FakeSearchBar:
    def __init__(self):
        self.pending = set()
        self.cleared = []

    def clear_pending(self, name):
        self.pending.discard(name)
        self.cleared.append(name)

    def mark_added(self, name):
        self.pending.discard(name)


class _FakeEditor:
    def __init__(self):
        self.search_bar = _FakeSearchBar()


@pytest.fixture()
def silent_dialogs(monkeypatch):
    records = {"warning": [], "information": [], "critical": []}
    for kind in list(records):
        def make_recorder(k):
            def fake(parent, title, text, *a, **kw):
                records[k].append((title, text))
                return QMessageBox.StandardButton.Ok

            return fake

        monkeypatch.setattr(QMessageBox, kind, staticmethod(make_recorder(kind)))
    return records


@pytest.fixture()
def env(plot_factory):
    coordinators = []

    def build(loader, df=None):
        import pandas as pd

        if df is None:
            df = pd.DataFrame({"placeholder": [0.0]})
        pw = plot_factory(df)
        pw.plot_context.loader = loader
        pw.plot_context.value_cache.clear()
        pw.plot_context._enum_text_maps.clear()
        mw = _FakeMainWindow(loader)
        coordinator = PlotAddCoordinator(mw)
        mw.plot_add_coordinator = coordinator
        coordinators.append(coordinator)
        return mw, pw, coordinator

    yield build
    for c in coordinators:
        try:
            c.shutdown(timeout_ms=500)
            c.finish_retire_cleanup()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# retire_loader 场景
# ---------------------------------------------------------------------------


def test_retire_loader_idle_lazy_starts_worker_and_closes_background(env):
    loader = _LifecycleLoader()
    mw, pw, coordinator = env(loader)
    assert coordinator._worker is None, "worker 应懒启动"
    t0 = time.perf_counter()
    coordinator.retire_loader(loader)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, "retire_loader 不得阻塞 UI 等 close"
    assert coordinator._worker is not None
    assert loader.close_calls == 0, "retire 交给 worker 后台关闭"
    assert coordinator.wait_idle(5000)
    assert loader.close_calls == 1
    assert loader.release_calls == 1
    assert coordinator.has_retired() is False


def test_retire_loader_worker_busy_cancels_job_then_closes(env, silent_dialogs):
    gate = threading.Event()
    loader = _LifecycleLoader(gate=gate)
    mw, pw, coordinator = env(loader, df=None)
    assert coordinator.submit(pw, ["a"], loader=loader).accepted
    assert loader.read_started.wait(2.0)
    assert coordinator.pending_count() == 1
    coordinator.retire_loader(loader)
    assert coordinator.pending_count() == 0, "retire 同时失效关联请求并清 pending"
    assert coordinator.has_retired() is True, "协调器强持旧 loader 直到 close 完成"
    assert loader.close_calls == 0, "在途读盘未返回前 worker 不能关旧 handle"
    gate.set()
    assert coordinator.wait_idle(5000)
    assert loader.close_calls == 1
    assert loader.release_calls == 1
    assert coordinator.has_retired() is False
    assert "a" not in pw.curves, "旧 loader 的迟到结果必须静默丢弃"
    assert silent_dialogs["warning"] == []
    # weakref 验证：清掉测试自身（mw/plot_context）引用后，协调器与 worker
    # 都不再持有旧 loader 强引用
    ref = weakref.ref(loader)
    mw.loader = None
    pw.plot_context.loader = None
    del loader
    import gc

    gc.collect()
    assert ref() is None


def test_retire_loader_after_shutdown_deferred_to_finish_cleanup(env):
    loader = _LifecycleLoader()
    mw, pw, coordinator = env(loader)
    # 先提交一次让 worker 启动，再 shutdown（worker join）
    assert coordinator.submit(pw, ["a"], loader=loader).accepted
    assert coordinator.wait_idle(5000)
    coordinator.shutdown()
    assert coordinator._worker is None or not coordinator._worker.isRunning()
    loader2 = _LifecycleLoader(name="b")
    coordinator.retire_loader(loader2)
    assert loader2.close_calls == 0, "停止后到达的 retire 不阻塞在 shutdown 路径"
    assert coordinator.has_retired() is True
    assert coordinator.finish_retire_cleanup() == 1
    assert loader2.close_calls == 1 and loader2.release_calls == 1
    assert coordinator.has_retired() is False
    assert coordinator.finish_retire_cleanup() == 0


# ---------------------------------------------------------------------------
# shutdown / 慢读 / 泵事件
# ---------------------------------------------------------------------------


def test_shutdown_pumps_events_while_worker_drains_slow_retire_close(env):
    close_gate = threading.Event()
    loader = _LifecycleLoader(close_gate=close_gate)
    mw, pw, coordinator = env(loader)
    coordinator.retire_loader(loader)
    assert coordinator._worker is not None
    fired = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: (fired.append(1), close_gate.set()))
    timer.start(150)
    t0 = time.perf_counter()
    coordinator.shutdown()
    elapsed = time.perf_counter() - t0
    timer.stop()
    assert fired == [1], "shutdown 等待期间必须泵事件（QTimer 能触发）"
    assert elapsed >= 0.1
    assert coordinator._worker is None or coordinator._worker.isRunning() is False
    assert loader.close_calls == 1 and loader.release_calls == 1
    assert coordinator.has_retired() is False
    assert coordinator.pending_count() == 0
    assert coordinator.shutdown() is True, "shutdown 幂等"


def test_shutdown_slow_read_3_5s_waits_without_destroying_running_thread(env):
    gate = threading.Event()
    loader = _LifecycleLoader(gate=gate)
    mw, pw, coordinator = env(loader)
    assert coordinator.submit(pw, ["a"], loader=loader).accepted
    assert loader.read_started.wait(2.0)
    assert coordinator.pending_count() == 1
    fired = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.timeout.connect(lambda: (fired.append(1), gate.set()))
    timer.start(3500)
    t0 = time.perf_counter()
    coordinator.shutdown()
    elapsed = time.perf_counter() - t0
    timer.stop()
    assert fired == [1], "3.5 s 慢读期间事件循环必须保持响应"
    assert elapsed >= 3.4, f"shutdown 必须等到在途读盘结束（实际 {elapsed:.2f}s）"
    assert coordinator._worker is None or coordinator._worker.isRunning() is False
    assert coordinator.pending_count() == 0
    assert "a" not in pw.curves
    assert coordinator.submit(pw, ["a"], loader=loader).accepted is False


def test_shutdown_discards_queued_jobs_and_clears_editor_pending(env, silent_dialogs):
    gate = threading.Event()
    loader = _LifecycleLoader(gate=gate, name="a")
    loader.y_map["b"] = np.array([3.0, 4.0])
    loader.var_names.append("b")
    mw, pw, coordinator = env(loader)
    editor = _FakeEditor()
    editor.search_bar.pending.add("b")

    assert coordinator.submit(
        pw, ["a"], source="editor_search",
        options={"editor_ref": weakref.ref(editor)}, loader=loader,
    ).accepted
    assert coordinator.submit(
        pw, ["b"], source="editor_search",
        options={"editor_ref": weakref.ref(editor)}, loader=loader,
    ).accepted
    assert loader.read_started.wait(2.0)
    assert coordinator.pending_count() == 2
    assert loader.gate is gate
    gate.set()
    coordinator.shutdown()
    assert coordinator.pending_count() == 0
    assert "a" not in pw.curves and "b" not in pw.curves
    assert "b" not in editor.search_bar.pending
    assert silent_dialogs["warning"] == []


# ---------------------------------------------------------------------------
# purge_page / FileLoaderManager 接入
# ---------------------------------------------------------------------------


def test_purge_page_clears_pending_and_discards_late_result(
    env, silent_dialogs
):
    gate = threading.Event()
    loader = _LifecycleLoader(gate=gate, name="a")
    mw, pw, coordinator = env(loader)
    editor = _FakeEditor()
    editor.search_bar.pending.add("a")
    page = types.SimpleNamespace(
        widget=QWidget(),
        epoch=0,
        plot_widgets=[types.SimpleNamespace(plot_widget=pw)],
    )
    assert coordinator.submit(
        pw, ["a"], source="editor_search",
        options={"editor_ref": weakref.ref(editor)}, page=page, epoch=0,
        loader=loader,
    ).accepted
    assert loader.read_started.wait(2.0)
    coordinator.purge_page(page)
    assert coordinator.pending_count() == 0
    assert "a" not in editor.search_bar.pending
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" not in pw.curves
    assert silent_dialogs["warning"] == []
    page.widget.deleteLater()


def test_begin_data_reload_invalidates_before_identity_snapshot(qapp):
    class _ReloadHost(QWidget, MainWindowStateMixin):
        pass

    host = _ReloadHost()
    host._is_loading_new_data = False
    host._data_version = 0
    host.loader = None
    host._pending_crosshair_x = None
    host.pinned_x_values = []
    host.cursor_mode = "1 free cursor"
    host.cursor_sync_manager = types.SimpleNamespace(
        reset_all_pin_states=lambda: None
    )
    events = []
    coordinator = types.SimpleNamespace(
        invalidate_for_version=lambda version: events.append(
            ("invalidate", version, host._data_version)
        )
    )
    host.plot_add_coordinator = coordinator
    manager = FileLoaderManager(host)
    manager._iter_all_containers = lambda: []
    manager._stop_safety_timer = lambda: None
    manager._capture_identity_snapshot = lambda: events.append(
        ("capture", host._data_version)
    )
    try:
        manager._begin_data_reload()
        assert host._is_loading_new_data is True
        assert host._data_version == 1
        assert events == [("invalidate", 1, 1), ("capture", 1)], (
            "必须先 invalidate_for_version 再采集身份快照"
        )
    finally:
        host.deleteLater()
        flush_deferred_deletes()


def test_release_old_data_uses_retire_loader_or_sync_fallback(qapp, tmp_path):
    class _Host(QWidget, MainWindowStateMixin):
        def __init__(self):
            super().__init__()
            self._is_being_destroyed = False
            self.var_stats_cache = {"x": 1}
            self.data = object()
            self.var_names = ["a"]
            self.units = {}
            self.data_validity = {}
            self.value_cache = OrderedDict([("a", (1, "number"))])
            self._enum_text_maps = {"a": {0: "x"}}
            self.loader = None
            self.plot_add_coordinator = None

    # 有 coordinator：走 retire_loader 后台关闭（不阻塞 UI）
    host = _Host()
    close_gate = threading.Event()
    old_loader = _LifecycleLoader(close_gate=close_gate)
    host.loader = old_loader
    class _CoordHost(MainWindowStateMixin):
        def __init__(self, loader, layout_manager, pages):
            self.loader = loader
            self._data_version = 0
            self._is_being_destroyed = False
            self.layout_manager = layout_manager
            self.pages = pages

    coordinator = PlotAddCoordinator(
        _CoordHost(
            loader=old_loader,
            layout_manager=_FakeLayoutManager(),
            pages=[],
        )
    )
    host.plot_add_coordinator = coordinator
    manager = FileLoaderManager(host)
    manager._iter_all_containers = lambda: []
    try:
        t0 = time.perf_counter()
        manager._release_old_data()
        elapsed = time.perf_counter() - t0
        assert host.loader is None
        assert elapsed < 0.5, "旧 loader close 被慢盘卡住时 _release_old_data 也不得阻塞 UI"
        assert old_loader.release_calls == 0, "retire_loader 由 worker 后台 close/release"
        assert host.var_stats_cache == {}
        assert host.value_cache == OrderedDict()
        assert host._enum_text_maps == {}
        close_gate.set()
        assert coordinator.wait_idle(5000)
        assert old_loader.close_calls == 1
        assert old_loader.release_calls == 1
    finally:
        close_gate.set()
        coordinator.shutdown()
        coordinator.finish_retire_cleanup()
        host.deleteLater()
        flush_deferred_deletes()

    # 无 coordinator：完整回退同步 close/release_memory
    host2 = _Host()
    old_loader2 = _LifecycleLoader()
    host2.loader = old_loader2
    manager2 = FileLoaderManager(host2)
    manager2._iter_all_containers = lambda: []
    try:
        manager2._release_old_data()
        assert host2.loader is None
        assert old_loader2.close_calls == 1
        assert old_loader2.release_calls == 1
    finally:
        host2.deleteLater()
        flush_deferred_deletes()


# ---------------------------------------------------------------------------
# MainWindow.closeEvent 顺序（N2/N3）
# ---------------------------------------------------------------------------


def test_main_window_close_event_coordinator_shutdown_and_cleanup_order(
    qapp, monkeypatch
):
    class Host(MainWindow):
        def __init__(self):
            QMainWindow.__init__(self)

    calls = []

    class _Logger:
        def info(self, *_a, **_k):
            pass

        def debug(self, *_a, **_k):
            pass

        def warning(self, *_a, **_k):
            pass

    host = Host()
    host._logger = _Logger()
    host._is_being_destroyed = False
    host.loader = types.SimpleNamespace(
        close=lambda: calls.append("loader_close")
    )
    host.plot_tabs = types.SimpleNamespace(_dir_popup=None)
    host._close_status_drawers = lambda: calls.append("drawers")
    host.curve_shelf_if_open = lambda: None
    host.plot_config_manager = types.SimpleNamespace(
        save_auto_save=lambda _mw: calls.append("save")
    )
    host._set_plot_add_pending = lambda count, label="": calls.append(
        ("pending", count, label)
    )
    host.plot_add_coordinator = types.SimpleNamespace(
        shutdown=lambda: calls.append("coord_shutdown"),
        finish_retire_cleanup=lambda: calls.append("coord_finish_retire"),
    )
    host._shutdown_var_info_worker = lambda: calls.append("var_info")
    host._shutdown_data_load_thread = lambda: calls.append("data_load")
    host.layout_manager = types.SimpleNamespace(
        _handle_close=lambda: calls.append("layout")
    )
    event = QCloseEventFactory()
    try:
        MainWindow.closeEvent(host, event)
        assert event.isAccepted() is True
        assert calls == [
            "drawers",
            "save",
            ("pending", 0, ""),
            "coord_shutdown",
            "var_info",
            "data_load",
            "coord_finish_retire",
            "layout",
            "loader_close",
        ], calls
    finally:
        host.deleteLater()
        flush_deferred_deletes()


def QCloseEventFactory():
    from PySide6.QtGui import QCloseEvent

    return QCloseEvent()


# ---------------------------------------------------------------------------
# Pending 上限与队列深度已由 coordinator 测试覆盖；此处补慢统计线程与
# PlotAddWorker 同场竞争 io 锁（决策 6 / 复审 N9）：两者在独立线程读盘，
# 关闭顺序先 PlotAddWorker 后 VarInfo，均等待真实停止。
# ---------------------------------------------------------------------------


def test_slow_plot_add_worker_and_slow_var_info_chunk_no_deadlock(
    qapp, tmp_path, plot_factory, monkeypatch
):
    """N9：慢 PlotAddWorker 读盘与慢 VarInfoWorker 分块同场竞争 loader io 锁。

    顺序：PlotAddWorker 先持 loader._io_lock 慢读 → VarInfoWorker 分块调用
    get_samples_chunked 排队等 io 锁；关闭流程先 coordinator.shutdown（等
    worker 结束，泵事件），再 VarInfoWorker.shutdown（等当前不可中断块结束）。
    断言定时器在两次等待期间都能触发（UI 不冻结）、两线程都真正退出且无死锁。
    """
    import pandas as pd

    from src.data.mdf_lazy_loader import MDFLazyLoader
    from src.ui.dialogs import variable_info_dialog as vid_mod
    from tests.fixtures.data_factory import write_mdf_xy_variants

    path = write_mdf_xy_variants(tmp_path / "syn_contend.dat", version="4.10", n=8)
    loader = MDFLazyLoader(str(path))
    var_name = "FloatCh"

    class _GateProxy:
        def __init__(self, target, gate, started):
            self._target = target
            self._gate = gate
            self._started = started

        def __getattr__(self, name):
            return getattr(self._target, name)

        def get(self, *a, **k):
            if not self._started.is_set():
                self._started.set()
                self._gate.wait(5.0)
            return self._target.get(*a, **k)

        def close(self):
            return self._target.close()

    plot_gate = threading.Event()
    read_started = threading.Event()
    loader._mdf = _GateProxy(loader._mdf, plot_gate, read_started)
    pw = plot_factory(pd.DataFrame({"placeholder": [0.0]}))
    pw.plot_context.loader = loader
    mw = _FakeMainWindow(loader)
    coordinator = PlotAddCoordinator(mw)
    mw.plot_add_coordinator = coordinator

    vid_gate = threading.Event()
    vid_entered = threading.Event()

    def fake_stats(ld, vn, cancel_cb=None):
        vid_entered.set()
        # 等 PlotAddWorker 释放 io 锁后拿到锁，再模拟慢盘不可中断分块
        _ = ld.get_samples_chunked(vn, 0, 4)
        vid_gate.wait(5.0)
        return vid_mod.var_info.VarStats(computed=True)

    monkeypatch.setattr(vid_mod.var_info, "compute_stats", fake_stats)
    vworker = vid_mod.VarInfoWorker(None)
    fired = []
    timer1 = QTimer()
    timer1.setSingleShot(True)
    timer1.setTimerType(Qt.TimerType.PreciseTimer)
    timer1.timeout.connect(lambda: (fired.append("plot"), plot_gate.set()))
    timer2 = QTimer()
    timer2.setSingleShot(True)
    timer2.setTimerType(Qt.TimerType.PreciseTimer)
    timer2.timeout.connect(lambda: (fired.append("varinfo"), vid_gate.set()))
    try:
        assert coordinator.submit(pw, [var_name], loader=loader).accepted
        assert read_started.wait(2.0)
        assert coordinator.pending_count() == 1
        vworker.submit([(var_name, lambda: loader, 0)])
        assert vid_entered.wait(2.0), "统计线程未进入慢分块"
        t0 = time.perf_counter()
        timer1.start(150)
        timer2.start(550)
        coordinator.shutdown()  # 先等 PlotAddWorker（泵事件）
        assert "plot" in fired
        assert "varinfo" not in fired, "PlotAddWorker 应在统计块释放前结束（两锁独立）"
        assert vworker.isRunning() is True
        vworker.shutdown()  # 再等统计线程当前不可中断块结束（3s/10s 只告警）
        elapsed = time.perf_counter() - t0
        assert "varinfo" in fired, "统计线程等待期间事件循环必须保持响应"
        assert elapsed >= 0.45
        assert vworker.isRunning() is False
        assert coordinator._worker is None or not coordinator._worker.isRunning()
        assert coordinator.pending_count() == 0
        assert var_name not in pw.curves, "关闭后迟到结果不得写入曲线"
    finally:
        timer1.stop()
        timer2.stop()
        plot_gate.set()
        vid_gate.set()
        try:
            vworker.shutdown()
        except Exception:
            pass
        try:
            coordinator.shutdown()
            coordinator.finish_retire_cleanup()
        except Exception:
            pass
        try:
            loader.close()
        except Exception:
            pass



# ---------------------------------------------------------------------------
# R8F-P2-01 / I-1：retire 在启动失败/静默未启动/拒绝时滞留到 finish 关闭
# ---------------------------------------------------------------------------


def test_retire_loader_start_failure_keeps_loader_until_finish_cleanup(
    env, monkeypatch
):
    from src.ui import plot_add_coordinator as coord_mod

    loader = _LifecycleLoader()
    mw, pw, coordinator = env(loader)

    class _FailingStartWorker(coord_mod.PlotAddWorker):
        instances = []

        def __init__(self):
            super().__init__()
            self.start_calls = 0
            type(self).instances.append(self)

        def start(self):
            self.start_calls += 1
            if self.start_calls == 1:
                raise RuntimeError("模拟线程启动失败")
            super().start()

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _FailingStartWorker)
    coordinator.retire_loader(loader)
    assert coordinator._worker is None
    assert coordinator.has_retired() is True
    assert loader.close_calls == 0
    assert len(_FailingStartWorker.instances) == 1
    failed = _FailingStartWorker.instances[0]
    assert failed.isRunning() is False
    assert failed.pending_retire_count() == 0
    coordinator.retire_loader(loader)  # 幂等：同 loader 不重复强持/启动
    assert len(_FailingStartWorker.instances) == 1
    assert coordinator.finish_retire_cleanup() == 1
    assert loader.close_calls == 1 and loader.release_calls == 1
    assert coordinator.has_retired() is False
    assert coordinator.finish_retire_cleanup() == 0
    coordinator.shutdown(timeout_ms=1000)


def test_retire_loader_silent_start_lingers_until_finish_cleanup(
    env, monkeypatch, silent_dialogs
):
    """I-1 retire 残余：静默未启动 start() 不抛，submit_retire 也返回 True
    且任务永久滞留 worker._retire；loader 仍由协调器保留到 finish 同步关闭。
    """
    from src.ui import plot_add_coordinator as coord_mod

    loader = _LifecycleLoader()
    mw, pw, coordinator = env(loader)
    silent_workers = []
    real_worker_cls = coord_mod.PlotAddWorker

    class _SilentStartWorker(coord_mod.PlotAddWorker):
        def __init__(self):
            super().__init__()
            silent_workers.append(self)

        def start(self):
            return None

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _SilentStartWorker)
    coordinator.retire_loader(loader)
    assert len(silent_workers) == 1
    silent = silent_workers[0]
    assert silent.isRunning() is False
    assert coordinator._worker is None, "静默未启动的 worker 不赋 _worker"
    assert coordinator.has_retired() is True
    assert loader.close_calls == 0 and loader.release_calls == 0
    assert silent.pending_retire_count() == 0, "协调器预检失败不向未启动线程提交 retire"
    # I-1 残余本身：静默未启动线程上直接 submit_retire 仍返回 True 且任务滞留。
    from src.ui.plot_add_coordinator import _RetireTask

    stale_loader = _LifecycleLoader(name="stale")
    assert silent.submit_retire(
        _RetireTask(loader_id=id(stale_loader), loader=stale_loader)
    ) is True
    assert silent.pending_retire_count() == 1
    assert silent.isRunning() is False
    # live B/真实使用不受阻：后续正常提交仍能成功读入
    monkeypatch.setattr(coord_mod, "PlotAddWorker", real_worker_cls)
    assert coordinator.submit(pw, ["a"], loader=loader).accepted
    assert wait_until(
        lambda: "a" in pw.curves and coordinator.pending_count() == 0
        and coordinator._active_request is None and coordinator._inflight_job is None,
        5.0,
    )
    assert loader.gate is None
    assert coordinator.finish_retire_cleanup() == 1, "finish 关闭静默滞留的旧 loader"
    assert loader.close_calls == 1 and loader.release_calls == 1
    assert coordinator.has_retired() is False
    assert coordinator.finish_retire_cleanup() == 0
    assert coordinator.shutdown(timeout_ms=1000) is True
    assert silent_dialogs["warning"] == []


def test_retire_loader_submit_retire_false_retains_until_finish(env, monkeypatch):
    from src.ui import plot_add_coordinator as coord_mod

    loader = _LifecycleLoader()
    mw, pw, coordinator = env(loader)
    refused = []

    class _RefuseRetireWorker(coord_mod.PlotAddWorker):
        def __init__(self):
            super().__init__()
            refused.append(self)

        def submit_retire(self, task):
            return False  # 真正拒绝：任务不入 _retire，loader 交由 finish 兜底同步关闭

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _RefuseRetireWorker)
    coordinator.retire_loader(loader)
    assert len(refused) == 1 and refused[0].isRunning() is True
    assert coordinator.has_retired() is True, "False 不得误报已完成或丢弃 loader"
    assert loader.close_calls == 0 and loader.release_calls == 0
    assert refused[0].pending_retire_count() == 0
    assert coordinator.finish_retire_cleanup() == 1
    assert loader.close_calls == 1 and loader.release_calls == 1
    assert coordinator.has_retired() is False
    coordinator.shutdown(timeout_ms=1000)
