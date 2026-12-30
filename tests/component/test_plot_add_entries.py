"""Phase 2 2B-2：异步添加入口、加载态 UI（搜索栏读取中后缀）与编辑器联调测试。"""

from __future__ import annotations

import threading
import time
import types
from collections import deque

import numpy as np
import pandas as pd
import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox, QWidget

from src.core import config as config_module
from src.ui import variable_actions
from src.ui.plot_add_coordinator import PlotAddCoordinator, PlotAddWorker, SubmitResult
from src.ui.plot_variable_editor import PlotVariableEditorDialog
from src.ui.widgets.variable_search_bar import VariableSearchBar
from src.ui.main_window_state import MainWindowStateMixin
from tests.fixtures.waits import flush_deferred_deletes, wait_until


class _Loader:
    LOADER_TYPE = "mdf"

    def __init__(self, gate=None):
        self.x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
        self.y_map = {
            "alpha": np.array([1.0, 2.0, 3.0]),
            "beta": np.array([4.0, 5.0, 6.0]),
        }
        self.var_names = ["alpha", "beta"]
        self.units = {"alpha": "bar", "beta": "cnt"}
        self.df_validity = {"alpha": 1, "beta": 1}
        self.datalength = 3
        self.gate = gate
        self.read_calls = []
        self.read_started = threading.Event()
        self._closed = False
        self.close_calls = 0
        self.release_calls = 0

    @property
    def global_time_range(self):
        return (0.0, 0.2)

    def get_metadata(self, name):
        if name not in self.y_map:
            return None
        return types.SimpleNamespace(
            group_index=0, sample_count=3, is_enum=False,
            is_time_channel=False, is_date=False, is_time_of_day=False,
            unit=self.units.get(name, ""),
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
        return self.x, self.y_map[name], self.units.get(name, ""), {}

    def close(self):
        self.close_calls += 1
        self._closed = True

    def release_memory(self):
        self.release_calls += 1


class _LayoutManager:
    def __init__(self):
        self.refresh_calls = 0

    def request_mark_stats_refresh(self, *_a, **_k):
        self.refresh_calls += 1


class _Page:
    def __init__(self, pw):
        self.widget = QWidget()
        self.plot_widgets = [types.SimpleNamespace(plot_widget=pw)]
        self.epoch = 0

    def cell_visible(self, index):
        return True


class _MainWindow(MainWindowStateMixin):
    def __init__(self, loader, pw):
        self.loader = loader
        self._data_version = 0
        self._is_being_destroyed = False
        self._plot_area_visible = True
        self.layout_manager = _LayoutManager()
        self.page = _Page(pw)
        self.current_page = self.page
        self.pages = [self.page]
        self.broadcast_calls = []
        self.plot_add_coordinator = None

    def _broadcast(self, message, level="info"):
        self.broadcast_calls.append((message, level))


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
def async_env(plot_factory, qapp):
    holders = []

    def build(loader):
        pw = plot_factory(pd.DataFrame({"placeholder": [0.0]}))
        pw.plot_context.loader = loader
        pw.plot_context.value_cache.clear()
        pw.plot_context._enum_text_maps.clear()
        mw = _MainWindow(loader, pw)
        coordinator = PlotAddCoordinator(mw)
        mw.plot_add_coordinator = coordinator
        holders.append(coordinator)
        return mw, pw, coordinator

    yield build
    for c in holders:
        try:
            c.shutdown(timeout_ms=500)
            c.finish_retire_cleanup()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# variable_actions 入口
# ---------------------------------------------------------------------------


def test_blank_plot_entry_submits_async_status_and_commits(async_env, silent_dialogs):
    gate = threading.Event()
    loader = _Loader(gate=gate)
    mw, pw, coordinator = async_env(loader)
    states = []
    coordinator.pending_changed.connect(lambda count, label: states.append((count, label)))
    assert variable_actions.add_variables_to_blank_plot(["alpha"], mw) is True
    assert wait_until(lambda: loader.read_started.is_set(), 2.0), (
        "延迟回调后应已异步提交并开始读盘"
    )
    assert states[-1] == (1, "alpha")
    assert "alpha" not in pw.curves, "入口不得走同步 add_variables_to_plot"
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "alpha" in pw.curves
    assert states[-1] == (0, "")
    assert mw.layout_manager.refresh_calls == 1
    assert mw.broadcast_calls == []
    assert silent_dialogs["warning"] == []


def test_blank_plot_entry_disabled_falls_back_sync(monkeypatch, qapp):
    loader = _Loader()
    calls = []

    class _SyncOnlyPlot:
        def __init__(self):
            self.curves = {}
            self.plot_context = types.SimpleNamespace(loader=loader)

        def add_variables_to_plot(self, names):
            calls.append(("sync_add", list(names)))

    pw = _SyncOnlyPlot()
    mw = _MainWindow(loader, pw)
    coordinator = types.SimpleNamespace(
        submit=lambda *a, **k: (_ for _ in ()).throw(AssertionError("关闭回退时不得提交"))
    )
    mw.plot_add_coordinator = coordinator
    monkeypatch.setattr(config_module, "PLOT_ADD_ASYNC_ENABLED", False)
    try:
        assert variable_actions.add_variables_to_blank_plot(["alpha"], mw) is True
        assert wait_until(lambda: calls == [("sync_add", ["alpha"])], 2.0)
        assert mw.layout_manager.refresh_calls == 1
    finally:
        mw.page.widget.deleteLater()


def test_blank_plot_entry_drops_when_destroying_after_delay(qapp):
    loader = _Loader()
    calls = []

    class _SyncOnlyPlot:
        def __init__(self):
            self.curves = {}
            self.plot_context = types.SimpleNamespace(loader=loader)

        def add_variables_to_plot(self, names):
            calls.append(names)

    pw = _SyncOnlyPlot()
    mw = _MainWindow(loader, pw)
    try:
        assert variable_actions.add_variables_to_blank_plot(["alpha"], mw) is True
        mw._is_being_destroyed = True  # N2：关闭等待泵事件期间到期回调丢弃
        assert wait_until(lambda: False, 0.15) is False
        assert calls == []
    finally:
        mw.page.widget.deleteLater()


def test_blank_plot_entry_busy_reject_broadcasts(async_env, monkeypatch):
    loader = _Loader()
    mw, pw, coordinator = async_env(loader)
    calls = []

    class _FakeCoordinator:
        def submit(self, *a, **k):
            return SubmitResult(False, "rejected_busy", pending_count=16)

    mw.plot_add_coordinator = _FakeCoordinator()
    assert variable_actions.add_variables_to_blank_plot(["alpha"], mw) is True
    assert wait_until(lambda: len(mw.broadcast_calls) == 1, 2.0)
    assert mw.broadcast_calls[0][0] == config_module.PLOT_ADD_BUSY_MESSAGE
    assert "alpha" not in pw.curves and calls == []


# ---------------------------------------------------------------------------
# 搜索栏「读取中…」后缀
# ---------------------------------------------------------------------------


class _SignalPlot:
    def __init__(self):
        from PySide6.QtCore import QObject, Signal

        class _Plot(QObject):
            curves_changed = Signal()

        self._plot = _Plot()
        self.curves = {}
        self.units = {"alpha": "bar", "beta": "cnt"}
        self._plot.curves = self.curves
        self._plot.units = self.units

    def __getattr__(self, name):
        return getattr(self._plot, name)


def test_search_bar_pending_suffix_and_exit_cleanup(qapp):
    var_names = ["alpha", "beta"]
    units = {"alpha": "bar", "beta": "cnt"}
    validity = {"alpha": 1, "beta": 1}
    plot = _SignalPlot()
    bar = VariableSearchBar(var_names, units, validity, plot)
    try:
        bar.search_edit.setText("al")
        bar._refresh_list()
        assert bar.candidate_list.count() == 1
        item = bar.candidate_list.item(0)
        assert " (读取中…)" not in item.text()
        bar.mark_pending("alpha")
        assert bar.is_pending("alpha") is True
        assert item.text().endswith(" (读取中…)")
        assert bar.candidate_list.count() == 1, "mark_pending 不得重建列表/改排序"
        bar.clear_pending("alpha")
        assert not item.text().endswith(" (读取中…)")
        assert bar.is_pending("alpha") is False

        # 结果成功：mark_added 清理 pending 并显示已添加样式（优先级）
        bar.mark_pending("alpha")
        assert item.text().endswith(" (读取中…)")
        plot.curves["alpha"] = object()  # 真实时序：曲线已入图后 mark_added
        bar.mark_added("alpha")
        assert bar.is_pending("alpha") is False
        assert item.text().endswith(" (已添加)")
        assert "读取中" not in item.text()

        # update_data_source 清理所有 pending
        bar.mark_pending("beta")
        bar.update_data_source(var_names, units, validity)
        assert bar.is_pending("beta") is False
        bar.search_edit.setText("be")
        bar._refresh_list()
        item_b = bar.candidate_list.item(0)
        assert "读取中" not in item_b.text()

        # 预先 pending 再构建列表 → 直接带后缀与 UserRole+3 标记
        bar.mark_pending("beta")
        bar._refresh_list()
        item_b = bar.candidate_list.item(0)
        assert item_b.text().endswith(" (读取中…)")
        assert item_b.data(Qt.ItemDataRole.UserRole + 3) is True
    finally:
        bar.deleteLater()


# ---------------------------------------------------------------------------
# 编辑器搜索入口（真实对话框 + 搜索栏 + coordinator）
# ---------------------------------------------------------------------------


@pytest.fixture()
def editor_env(plot_factory, async_env, app_settings, qapp):
    from src.core.settings import ConfigKey

    keys = (
        ConfigKey.PLOT_VARIABLE_EDITOR_COLUMN_WIDTHS,
        ConfigKey.PLOT_VARIABLE_EDITOR_FIXED_COLS,
        ConfigKey.PLOT_VARIABLE_EDITOR_GEOMETRY,
    )
    for key in keys:
        app_settings.set_value(key, "")
    created = []

    def build(loader):
        mw, pw, coordinator = async_env(loader)
        host = pw.window()
        host.loader = loader
        host._data_version = 0
        host._is_being_destroyed = False
        host.data_validity = loader.df_validity
        host.plot_add_coordinator = coordinator
        host.pages = [mw.page]
        # 让 pw.window() 与 _MainWindow 的 loader 身份检查一致：coordinator 的 mw
        # 是 async_env 的 _MainWindow；把 host.loader 同步指向同一 loader 即可。
        dlg = PlotVariableEditorDialog(pw)
        dlg.show()
        qapp.processEvents()
        created.append(dlg)
        return mw, pw, coordinator, dlg

    yield build
    for dlg in created:
        try:
            dlg._width_save_timer.stop()
            if dlg.isVisible():
                dlg.close()
            dlg.deleteLater()
        except Exception:
            pass
    flush_deferred_deletes()
    for key in keys:
        app_settings.set_value(key, "")
    app_settings.sync()


def test_editor_entry_async_pending_suffix_dedupe_and_commit(
    editor_env, silent_dialogs
):
    gate = threading.Event()
    loader = _Loader(gate=gate)
    mw, pw, coordinator, dlg = editor_env(loader)
    bar = dlg.search_bar
    bar.search_edit.setText("al")
    bar._refresh_list()
    item = bar.candidate_list.item(0)
    undo_before = pw.window().undo_stack.undo_depth()

    t0 = time.perf_counter()
    dlg._on_variable_selected("alpha")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.05, f"搜索 Enter/单击入口应立即返回（{elapsed * 1000:.1f} ms）"
    assert bar.is_pending("alpha")
    assert item.text().endswith(" (读取中…)")
    assert pw.window().undo_stack.undo_depth() == undo_before
    assert "alpha" not in pw.curves

    # 同一变量 pending 期间再次 Enter/点击：忽略，不再排 job
    dlg._on_variable_selected("alpha")
    dlg._on_variable_selected("alpha")
    assert loader.read_started.wait(2.0)
    assert loader.read_calls == ["alpha"]
    assert coordinator.pending_count() == 1

    # 非恒等 factor/offset：提交必须复用 prepared.x_array，不得反算 original_index
    factor, offset = 3.7, 1.0e9
    pw.factor, pw.offset = factor, offset
    orig_add = pw.add_variable_to_plot
    captured = {}

    def add_spy(*a, **k):
        if k.get("original_index") is not None:
            captured["original_index"] = k["original_index"]
        return orig_add(*a, **k)

    pw.add_variable_to_plot = add_spy
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "alpha" in pw.curves
    assert bar.is_pending("alpha") is False
    assert "已添加" in item.text() and "读取中" not in item.text()
    assert pw.window().undo_stack.undo_depth() == undo_before + 1
    assert pw.window().undo_stack.peek_undo_label() == "新增曲线 alpha"
    assert silent_dialogs["warning"] == []
    assert loader.read_calls == ["alpha"]
    ci = pw.curves["alpha"]
    assert "original_index" in captured, "editor 提交必须显式传 prepared.x_array"
    assert captured["original_index"].tobytes() == loader.x.tobytes()
    assert ci.original_index.tobytes() == loader.x.tobytes()
    expected_x = offset + factor * loader.x
    inverse = (expected_x - offset) / factor
    assert inverse.tobytes() != loader.x.tobytes(), "前提：反算与原始 x 逐位不同"
    assert ci.x_data.tobytes() == expected_x.tobytes()
    assert ci.original_index.tobytes() != inverse.tobytes(), "不得走反算"


def test_editor_entry_async_stale_clears_pending_silently(
    editor_env, silent_dialogs
):
    gate = threading.Event()
    loader = _Loader(gate=gate)
    mw, pw, coordinator, dlg = editor_env(loader)
    bar = dlg.search_bar
    bar.search_edit.setText("al")
    bar._refresh_list()
    item = bar.candidate_list.item(0)
    dlg._on_variable_selected("alpha")
    assert bar.is_pending("alpha")
    assert loader.read_started.wait(2.0)
    # 数据版本变化 → invalidate → 结果静默丢弃、pending 清理
    mw._data_version += 1
    coordinator.invalidate_for_version(mw._data_version)
    assert coordinator.pending_count() == 0
    assert bar.is_pending("alpha") is False
    assert "读取中" not in item.text()
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "alpha" not in pw.curves
    assert silent_dialogs["warning"] == []
    assert pw.window().undo_stack.undo_depth() == 0


# ---------------------------------------------------------------------------
# R8F-P2-01：worker 起点失败时入口不 fallthrough 同步、不标 pending
# ---------------------------------------------------------------------------


def test_blank_plot_entry_rejected_worker_broadcasts_warns_once_no_sync(
    async_env, monkeypatch, silent_dialogs
):
    from src.ui import plot_add_coordinator as coord_mod

    loader = _Loader()
    mw, pw, coordinator = async_env(loader)

    class _SilentStartWorker(PlotAddWorker):
        def start(self):
            return None

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _SilentStartWorker)
    sync_calls = []
    orig_sync_add = pw.add_variables_to_plot
    pw.add_variables_to_plot = lambda *a, **k: sync_calls.append((a, k))

    assert variable_actions.add_variables_to_blank_plot(["alpha"], mw) is True
    assert wait_until(lambda: len(mw.broadcast_calls) == 1, 2.0), (
        "rejected_worker 必须经 _broadcast 告警一次"
    )
    assert mw.broadcast_calls == [(config_module.PLOT_ADD_WORKER_UNAVAILABLE_MESSAGE, "warn")]
    assert sync_calls == [], "rejected_worker 不得 fallthrough 到同步 add_variables_to_plot"
    assert coordinator.pending_count() == 0 and coordinator._worker is None
    assert coordinator._job_queue == deque() and coordinator._active_request is None
    assert coordinator._inflight_job is None
    assert loader.read_calls == []
    assert "alpha" not in pw.curves
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    # 回调只跑一次：不重复广播
    assert wait_until(lambda: False, 0.15) is False
    assert len(mw.broadcast_calls) == 1
    pw.add_variables_to_plot = orig_sync_add


def test_editor_entry_rejected_worker_drops_silently_without_pending(
    editor_env, monkeypatch, silent_dialogs
):
    from src.ui import plot_add_coordinator as coord_mod

    loader = _Loader()
    mw, pw, coordinator, dlg = editor_env(loader)
    # editor_env 中 pw.window() 为 FakeHost，挂接同一 _broadcast 以验证生产路径
    pw.window()._broadcast = mw._broadcast
    bar = dlg.search_bar
    bar.search_edit.setText("al")
    bar._refresh_list()
    item = bar.candidate_list.item(0)

    class _SilentStartWorker(PlotAddWorker):
        def start(self):
            return None

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _SilentStartWorker)
    sync_calls = []
    pw.add_variable_to_plot = lambda *a, **k: sync_calls.append((a, k)) or True
    undo_before = pw.window().undo_stack.undo_depth()

    dlg._on_variable_selected("alpha")
    assert bar.is_pending("alpha") is False, "未接受不得标本地 pending"
    assert "读取中" not in item.text()
    assert sync_calls == [], "rejected_worker 不得退回同步 add_variable_to_plot"
    assert coordinator.pending_count() == 0 and coordinator._worker is None
    assert coordinator._job_queue == deque() and coordinator._active_request is None
    assert "alpha" not in pw.curves
    assert loader.read_calls == []
    assert pw.window().undo_stack.undo_depth() == undo_before
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    assert mw.broadcast_calls == [], "editor 拒绝保持静默，不新增 busy 提示"


def test_editor_entry_rejected_busy_broadcasts_warn_without_pending(
    editor_env, monkeypatch, silent_dialogs
):
    """R8F-P2-08：编辑器搜索命中 rejected_busy 时播报忙提示，不标 pending、不回退同步。"""
    loader = _Loader()
    mw, pw, coordinator, dlg = editor_env(loader)
    # editor_env 中 pw.window() 为 FakeHost，挂接同一 _broadcast 以验证生产路径
    pw.window()._broadcast = mw._broadcast
    bar = dlg.search_bar
    bar.search_edit.setText("al")
    bar._refresh_list()
    item = bar.candidate_list.item(0)

    monkeypatch.setattr(
        coordinator,
        "submit",
        lambda *a, **k: SubmitResult(False, "rejected_busy", pending_count=16),
    )
    sync_calls = []
    pw.add_variable_to_plot = lambda *a, **k: sync_calls.append((a, k)) or True

    dlg._on_variable_selected("alpha")
    assert mw.broadcast_calls == [(config_module.PLOT_ADD_BUSY_MESSAGE, "warn")]
    assert bar.is_pending("alpha") is False
    assert "读取中" not in item.text()
    assert sync_calls == []
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
