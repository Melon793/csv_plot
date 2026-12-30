"""R8F-P2-07：同 plot 多编辑器同变量 pending 收口（真实 Qt 对话框 + 真实搜索栏）。

- 原请求者 A 仅具名 mark_added 一次并按其键盘规则推进；其它同 plot B 只清
  pending + 非导航 refresh_marks，绝不 mark_added、不移动 currentRow/滚动；
- editor_ref=None（variable_list）成功也刷新 B 样式但不标已添加、不导航；
- 失败/取消/过期/purge/版本失效/关闭收尾清所有同 plot 活编辑器 pending；
- 不同 plot 同名不广播；关闭/删除 A 或 B 后其余仍安全收口；新 C 不继承 pending。
"""

from __future__ import annotations

import threading
import types
import weakref

import numpy as np
import pandas as pd
import pytest

from PySide6.QtWidgets import QMessageBox, QWidget

from src.core.settings import ConfigKey
from src.ui import variable_actions
from src.ui.plot_add_coordinator import PlotAddCoordinator
from src.ui.plot_variable_editor import (
    PlotVariableEditorDialog,
    _OPEN_EDITORS,
    open_editors,
)
from src.ui.main_window_state import MainWindowStateMixin
from tests.fixtures.waits import flush_deferred_deletes, wait_until

_SETTINGS_KEYS = (
    ConfigKey.PLOT_VARIABLE_EDITOR_COLUMN_WIDTHS,
    ConfigKey.PLOT_VARIABLE_EDITOR_FIXED_COLS,
    ConfigKey.PLOT_VARIABLE_EDITOR_GEOMETRY,
)


class _DualLoader:
    LOADER_TYPE = "mdf"

    def __init__(self, gate=None, alpha=None):
        self.x = np.array([0.0, 0.1, 0.2], dtype=np.float64)
        alpha_values = (
            np.array(alpha, dtype=np.float64)
            if alpha is not None
            else np.array([1.0, 2.0, 3.0])
        )
        y_map = {
            "alpha": alpha_values,
            "beta": np.array([4.0, 5.0, 6.0]),
            "gamma": np.array([7.0, 8.0, 9.0]),
        }
        for i in range(30):
            y_map[f"alpha_extra_{i:02d}"] = np.array([1.0 + i, 2.0 + i, 3.0 + i])
        self.y_map = y_map
        self.var_names = list(y_map)
        self.units = {name: "unit" for name in y_map}
        self.df_validity = {name: 1 for name in y_map}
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
            group_index=0,
            sample_count=3,
            is_enum=False,
            is_time_channel=False,
            is_date=False,
            is_time_of_day=False,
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

    def get_series(self, name):
        return pd.Series(self.y_map[name], name=name)

    def get_value_from_name(self, name):
        return self.x, self.y_map[name], self.units.get(name, ""), {}

    def close(self):
        self.close_calls += 1
        self._closed = True

    def release_memory(self):
        self.release_calls += 1


class _Layout:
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
    def __init__(self, loader, page):
        self.loader = loader
        self._data_version = 0
        self._is_being_destroyed = False
        self._plot_area_visible = True
        self.layout_manager = _Layout()
        self.page = page
        self.current_page = page
        self.pages = [page]
        self.broadcast_calls = []
        self.plot_add_coordinator = None

    def _broadcast(self, message, level="info"):
        self.broadcast_calls.append((message, level))


@pytest.fixture()
def silent_dialogs(monkeypatch):
    records = {"warning": [], "information": [], "critical": []}
    for kind in list(records):
        def recorder(k):
            def fake(parent, title, text, *a, **kw):
                records[k].append((title, text))
                return QMessageBox.StandardButton.Ok

            return fake

        monkeypatch.setattr(QMessageBox, kind, staticmethod(recorder(kind)))
    return records


def _wire_plot(pw, loader, coordinator, mw):
    pw.plot_context.loader = loader
    pw.plot_context.value_cache.clear()
    pw.plot_context._enum_text_maps.clear()
    host = pw.window()
    host.loader = loader
    host._data_version = 0
    host._is_being_destroyed = False
    host.data_validity = loader.df_validity
    host.plot_add_coordinator = coordinator
    host.pages = [mw.page]
    host._plot_area_visible = True
    return host


@pytest.fixture()
def editor_kit(plot_factory, qapp, app_settings):
    for key in _SETTINGS_KEYS:
        app_settings.set_value(key, "")
    created_dialogs = []
    coordinators = []

    def open_dialog(pw):
        dlg = PlotVariableEditorDialog(pw)
        dlg.show()
        qapp.processEvents()
        created_dialogs.append(dlg)
        return dlg

    def build(loader, dialogs=2):
        pw = plot_factory(pd.DataFrame({"placeholder": [0.0]}))
        page = _Page(pw)
        mw = _MainWindow(loader, page)
        coordinator = PlotAddCoordinator(mw)
        mw.plot_add_coordinator = coordinator
        _wire_plot(pw, loader, coordinator, mw)
        coordinators.append(coordinator)
        dlg_a = open_dialog(pw)
        dlg_b = open_dialog(pw) if dialogs >= 2 else None
        return types.SimpleNamespace(
            mw=mw,
            pw=pw,
            coordinator=coordinator,
            page=page,
            loader=loader,
            a=dlg_a,
            b=dlg_b,
        )

    def add_second_plot(scene, loader):
        pw2 = plot_factory(pd.DataFrame({"placeholder": [0.0]}))
        # 不同 plot 用各自 page；mw.pages 供 _request_is_live 的 page 校验（本次请求无 page_ref）
        page2 = _Page(pw2)
        host = _wire_plot(pw2, loader, scene.coordinator, scene.mw)
        host.pages = [scene.page, page2]
        scene.mw.pages.append(page2)
        return pw2, host, page2

    yield types.SimpleNamespace(
        build=build,
        open_dialog=open_dialog,
        add_second_plot=add_second_plot,
        dialogs=created_dialogs,
        coordinators=coordinators,
        apps_settings=app_settings,
    )

    for c in coordinators:
        try:
            c.shutdown(timeout_ms=500)
            c.finish_retire_cleanup()
        except Exception:
            pass
    for dlg in created_dialogs:
        try:
            dlg._width_save_timer.stop()
            if dlg.search_bar is not None:
                dlg.search_bar._debounce_timer.stop()
            if dlg.isVisible():
                dlg.close()
            dlg.deleteLater()
        except Exception:
            pass
    flush_deferred_deletes()
    for key in _SETTINGS_KEYS:
        app_settings.set_value(key, "")
    app_settings.sync()


def _spy_bar(monkeypatch, bar):
    calls = {
        "mark_added": [],
        "clear_pending": [],
        "refresh_marks": 0,
        "mark_pending": [],
    }
    orig_mark_added = bar.mark_added
    orig_clear = bar.clear_pending
    orig_refresh = bar.refresh_marks
    orig_mark_pending = bar.mark_pending

    def mark_added(name):
        calls["mark_added"].append(name)
        return orig_mark_added(name)

    def clear_pending(name):
        calls["clear_pending"].append(name)
        return orig_clear(name)

    def refresh_marks():
        calls["refresh_marks"] += 1
        return orig_refresh()

    def mark_pending(name):
        calls["mark_pending"].append(name)
        return orig_mark_pending(name)

    monkeypatch.setattr(bar, "mark_added", mark_added)
    monkeypatch.setattr(bar, "clear_pending", clear_pending)
    monkeypatch.setattr(bar, "refresh_marks", refresh_marks)
    monkeypatch.setattr(bar, "mark_pending", mark_pending)
    return calls


def _prepare_ab(scene, qapp):
    """A/B 同 plot、候选非空、选中不同位置；B 明确键盘态以截住错用 mark_added。"""
    bar_a = scene.a.search_bar
    bar_b = scene.b.search_bar
    assert bar_a is not None and bar_b is not None and bar_a is not bar_b
    for bar in (bar_a, bar_b):
        bar.search_edit.setText("a")
        bar._refresh_list()
        assert bar.candidate_list.count() >= 2
        bar._last_input_was_mouse = False
    assert bar_a.candidate_list.item(0).data(0x0100) == "alpha"
    bar_b.candidate_list.setCurrentRow(30)
    bar_b.candidate_list.verticalScrollBar().setValue(
        bar_b.candidate_list.verticalScrollBar().maximum()
    )
    qapp.processEvents()
    return bar_a, bar_b


def _alpha_item(bar):
    for i in range(bar.candidate_list.count()):
        item = bar.candidate_list.item(i)
        if item.data(0x0100) == "alpha":
            return item
    raise AssertionError("alpha 候选必须存在")


def _wait_scene_idle(coordinator, timeout_s=5.0):
    assert wait_until(
        lambda: coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        timeout_s,
    )
    assert coordinator.wait_idle(3000)


def test_real_two_editors_single_read_original_only_advances(
    editor_kit, monkeypatch, silent_dialogs, qapp
):
    gate = threading.Event()
    loader = _DualLoader(gate=gate)
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    item_a = _alpha_item(bar_a)
    item_b = _alpha_item(bar_b)
    row_b_before = bar_b.candidate_list.currentRow()
    scroll_b_before = bar_b.candidate_list.verticalScrollBar().value()
    assert row_b_before == 30 and scroll_b_before > 0, "前提：B 位于非首项且滚动非零"
    assert scene.pw.window().undo_stack.undo_depth() == 0

    scene.a._on_variable_selected("alpha")
    assert bar_a.is_pending("alpha") is True
    assert spies_a["mark_pending"] == ["alpha"]
    assert scene.coordinator.pending_count() == 1
    scene.b._on_variable_selected("alpha")
    assert bar_b.is_pending("alpha") is True, "全局 pending 时 B 仅本地标读取中"
    assert spies_b["mark_pending"] == ["alpha"]
    assert loader.read_started.wait(2.0)
    assert loader.read_calls == ["alpha"], "A/B 同 plot 同变量只允许一次 I/O/一个请求"
    assert scene.coordinator.pending_count() == 1
    assert list(scene.pw.curves) == []
    assert scene.pw.window().undo_stack.undo_depth() == 0
    assert item_a.text().endswith(" (读取中…)") and item_b.text().endswith(" (读取中…)")
    assert spies_b["mark_added"] == [] and spies_b["refresh_marks"] == 0

    gate.set()
    _wait_scene_idle(scene.coordinator)
    assert list(scene.pw.curves).count("alpha") == 1, "alpha 恰入图一次，不双 add"
    assert list(scene.pw.curves) == ["alpha"]
    assert scene.pw.window().undo_stack.undo_depth() == 1, "undo 只有一条 CurveAddCommand"
    assert scene.pw.window().undo_stack.peek_undo_label() == "新增曲线 alpha"
    for bar in (bar_a, bar_b):
        assert bar.is_pending("alpha") is False
    assert "读取中" not in item_b.text()
    assert item_b.text().endswith(" (已添加)"), "B 必须经 refresh_marks 显示已添加"
    assert "已添加" in item_a.text()
    assert bar_b.candidate_list.currentRow() == row_b_before, "B 的 currentRow 不得被导航"
    assert bar_b.candidate_list.verticalScrollBar().value() == scroll_b_before
    assert spies_b["mark_added"] == [], "其它同 plot B 绝不调用 mark_added"
    assert spies_b["clear_pending"] == ["alpha"], "B 仅 clear_pending 自己的本地标记"
    assert spies_b["refresh_marks"] >= 1
    assert spies_a["mark_added"] == ["alpha"], "original A 仅具名单次 mark_added"
    assert spies_a["clear_pending"] == [], "A 不再额外 clear_pending（mark_added 已 discard）"
    assert bar_a.candidate_list.currentRow() == 1, "A 按键盘规则推进到下一个未添加项 beta"
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []

    # B 随后选 beta：新 I/O 一次并成功；alpha 不重复读/加曲线/undo
    scene.b._on_variable_selected("beta")
    assert _wait_scene_idle(scene.coordinator) or True
    assert wait_until(lambda: "beta" in scene.pw.curves, 3.0)
    _wait_scene_idle(scene.coordinator)
    assert loader.read_calls == ["alpha", "beta"]
    assert set(scene.pw.curves) == {"alpha", "beta"}
    assert scene.pw.window().undo_stack.undo_depth() == 2
    assert spies_b["mark_added"] == ["beta"], "B 自己提交 beta 成功后作为 original 只标一次"
    assert bar_b.is_pending("alpha") is False and bar_b.is_pending("beta") is False
    assert "alpha" not in [n for n in loader.read_calls if n == "alpha"][1:]
    assert silent_dialogs["warning"] == []


def test_variable_list_editor_ref_none_refreshes_but_never_marks_added(
    editor_kit, monkeypatch, silent_dialogs, qapp
):
    gate = threading.Event()
    loader = _DualLoader(gate=gate)
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    # A 本地残留同 plot 同名的 pending；B 不需要有本地 pending，也要经
    # 成功通知的 refresh_marks 显示「已添加」且不导航、不 mark_added。
    bar_a.mark_pending("alpha")
    spies_a["mark_pending"].clear()
    assert bar_b.is_pending("alpha") is False
    row_a_before = bar_a.candidate_list.currentRow()
    row_b_before = bar_b.candidate_list.currentRow()
    scroll_b_before = bar_b.candidate_list.verticalScrollBar().value()

    assert variable_actions.add_variables_to_blank_plot(["alpha"], scene.mw) is True
    assert wait_until(lambda: scene.coordinator.pending_count() == 1, 2.0)
    assert loader.read_started.wait(2.0)
    assert loader.read_calls == ["alpha"]
    assert list(scene.pw.curves) == []
    assert scene.pw.window().undo_stack.undo_depth() == 0
    assert scene.coordinator._pending_items[(id(scene.pw), "alpha")].editor_ref is None
    gate.set()
    _wait_scene_idle(scene.coordinator)
    assert list(scene.pw.curves) == ["alpha"]
    assert scene.pw.window().undo_stack.undo_depth() == 0, (
        "variable_list 入口不走 editor single 的 CurveAddCommand（未改动原行为）"
    )
    for bar, spies in ((bar_a, spies_a), (bar_b, spies_b)):
        assert bar.is_pending("alpha") is False
        assert "读取中" not in _alpha_item(bar).text()
        assert _alpha_item(bar).text().endswith(" (已添加)")
        assert spies["mark_added"] == [], "editor_ref=None 时任何存活编辑器都不得 mark_added"
        assert spies["refresh_marks"] >= 1, "成功样式刷新走 refresh_marks（B 无本地 pending 也刷）"
        assert spies["clear_pending"] == ["alpha"]
    assert bar_a.candidate_list.currentRow() == row_a_before
    assert bar_b.candidate_list.currentRow() == row_b_before
    assert bar_b.candidate_list.verticalScrollBar().value() == scroll_b_before
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []


def test_two_editors_gate_failure_all_nan_clears_and_b_can_resubmit(
    editor_kit, monkeypatch, silent_dialogs, qapp
):
    gate = threading.Event()
    loader = _DualLoader(gate=gate, alpha=[np.nan, np.nan, np.nan])
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    row_b_before = bar_b.candidate_list.currentRow()
    scene.a._on_variable_selected("alpha")
    scene.b._on_variable_selected("alpha")
    assert loader.read_started.wait(2.0)
    assert bar_a.is_pending("alpha") and bar_b.is_pending("alpha")
    gate.set()
    assert wait_until(lambda: scene.coordinator.pending_count() == 0, 5.0)
    _wait_scene_idle(scene.coordinator)
    assert list(scene.pw.curves) == []
    assert scene.pw.window().undo_stack.undo_depth() == 0
    for bar in (bar_a, bar_b):
        assert bar.is_pending("alpha") is False
        assert "读取中" not in _alpha_item(bar).text()
        assert "(已添加)" not in _alpha_item(bar).text(), "失败不得标假已添加"
    assert spies_a["mark_added"] == [] and spies_b["mark_added"] == []
    assert spies_b["refresh_marks"] == 0, "无成功不调用 refresh_marks（只 clear_pending）"
    assert bar_b.candidate_list.currentRow() == row_b_before
    assert len(silent_dialogs["warning"]) == 1
    assert silent_dialogs["warning"][0][0] == "错误"
    assert "全为无效值" in silent_dialogs["warning"][0][1]
    assert silent_dialogs["information"] == []

    # B 再选 beta：本地 pending 已清，能重新提交新 I/O 并成功（不会被 alpha 永驻挡住）
    scene.b._on_variable_selected("beta")
    assert bar_b.is_pending("beta") is True
    assert wait_until(lambda: "beta" in scene.pw.curves, 3.0)
    _wait_scene_idle(scene.coordinator)
    assert loader.read_calls == ["alpha", "beta"]
    assert list(scene.pw.curves) == ["beta"]
    assert scene.pw.window().undo_stack.undo_depth() == 1
    assert bar_b.is_pending("beta") is False and bar_b.is_pending("alpha") is False
    assert spies_b["mark_added"] == ["beta"]
    assert len(silent_dialogs["warning"]) == 1


@pytest.mark.parametrize(
    "interrupt", ["cancel_pending", "invalidate_for_version", "purge_plot", "purge_page"]
)
def test_two_editors_cleared_on_cancel_or_purge_or_version_stale_then_b_resubmits(
    editor_kit, interrupt, monkeypatch, silent_dialogs, qapp
):
    gate = threading.Event()
    loader = _DualLoader(gate=gate)
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    row_b_before = bar_b.candidate_list.currentRow()
    scene.a._on_variable_selected("alpha")
    scene.b._on_variable_selected("alpha")
    assert loader.read_started.wait(2.0)
    assert bar_a.is_pending("alpha") and bar_b.is_pending("alpha")
    assert scene.coordinator.pending_count() == 1

    if interrupt == "cancel_pending":
        scene.coordinator.cancel_pending(scene.pw)
    elif interrupt == "invalidate_for_version":
        scene.mw._data_version += 1
        scene.coordinator.invalidate_for_version(scene.mw._data_version)
    elif interrupt == "purge_plot":
        scene.coordinator.purge_plot(scene.pw)
    else:
        scene.coordinator.purge_page(scene.page)
    assert scene.coordinator.pending_count() == 0
    for bar in (bar_a, bar_b):
        assert bar.is_pending("alpha") is False, f"{interrupt} 必须清所有同 plot 活编辑器 pending"
        assert "读取中" not in _alpha_item(bar).text()
        assert "(已添加)" not in _alpha_item(bar).text()
    assert spies_a["mark_added"] == [] and spies_b["mark_added"] == []
    assert spies_b["refresh_marks"] == 0, "无成功不 refresh，只 clear_pending"
    assert bar_b.candidate_list.currentRow() == row_b_before
    gate.set()
    assert scene.coordinator.wait_idle(3000)
    assert list(scene.pw.curves) == []
    assert scene.pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []

    # B 再点 alpha：能重新提交并成功（新 I/O 一次；alpha 仍只进入一次）
    scene.b._on_variable_selected("alpha")
    assert bar_b.is_pending("alpha") is True
    _wait_scene_idle(scene.coordinator)
    assert loader.read_calls == ["alpha", "alpha"]
    assert list(scene.pw.curves) == ["alpha"]
    assert scene.pw.window().undo_stack.undo_depth() == 1
    assert spies_b["mark_added"] == ["alpha"]
    assert bar_b.is_pending("alpha") is False
    assert "读取中" not in _alpha_item(bar_b).text()
    assert _alpha_item(bar_b).text().endswith(" (已添加)")
    assert silent_dialogs["warning"] == []


@pytest.mark.parametrize("gone,how", [("a", "close"), ("a", "delete"), ("b", "close"), ("b", "delete")])
def test_other_editor_closed_or_deleted_does_not_break_cleanup(
    editor_kit, gone, how, monkeypatch, silent_dialogs, qapp
):
    gate = threading.Event()
    loader = _DualLoader(gate=gate)
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    row_b_before = bar_b.candidate_list.currentRow()
    scroll_b_before = bar_b.candidate_list.verticalScrollBar().value()

    scene.a._on_variable_selected("alpha")
    scene.b._on_variable_selected("alpha")
    assert loader.read_started.wait(2.0)
    assert bar_a.is_pending("alpha") and bar_b.is_pending("alpha")
    victim = scene.a if gone == "a" else scene.b
    if how == "close":
        victim.close()
        qapp.processEvents()
    else:
        victim.deleteLater()
        flush_deferred_deletes()
    assert open_editors() == [scene.b if gone == "a" else scene.a], (
        "WeakSet/open_editors 应只留存活未 teardown 的实例"
    )
    gate.set()
    _wait_scene_idle(scene.coordinator)
    assert list(scene.pw.curves) == ["alpha"], "双方任一方先关闭/删除，曲线仍按一次成功入图"
    assert scene.pw.window().undo_stack.undo_depth() == 1
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    assert spies_b["mark_added"] == [], "B 无论 A 是否存活都不 mark_added"
    if gone == "a":
        assert bar_b.is_pending("alpha") is False, "A 已关/删，B 仍受成功广播清 pending"
        assert "读取中" not in _alpha_item(bar_b).text()
        assert _alpha_item(bar_b).text().endswith(" (已添加)")
        assert bar_b.candidate_list.currentRow() == row_b_before
        assert bar_b.candidate_list.verticalScrollBar().value() == scroll_b_before
        assert spies_b["refresh_marks"] >= 1
        assert spies_a["mark_added"] == [], "死 original A 必须跳过，不标记/不导航/不抛"
    else:
        assert bar_a.is_pending("alpha") is False
        assert spies_a["mark_added"] == ["alpha"], "B 已关/删，:A 作为 original 仍只标一次"
        assert bar_a.candidate_list.currentRow() == 1

    # 新开 C 不继承旧 pending；alpha 样式按当前 curves 为已添加
    if gone == "a":
        new_dlg = editor_kit.open_dialog(scene.pw)
        bar_c = new_dlg.search_bar
        assert bar_c is not None
        bar_c.search_edit.setText("a")
        bar_c._refresh_list()
        assert bar_c.is_pending("alpha") is False
        assert _alpha_item(bar_c).text().endswith(" (已添加)")
        assert _alpha_item(bar_c).data(0x0102) is True


def test_different_plot_same_name_not_broadcast(editor_kit, monkeypatch, silent_dialogs, qapp):
    gate = threading.Event()
    loader = _DualLoader(gate=gate)
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    _spy_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    assert _spy_a["mark_added"] == []
    pw2, host2, page2 = editor_kit.add_second_plot(scene, loader)
    dlg_d = editor_kit.open_dialog(pw2)
    bar_d = dlg_d.search_bar
    assert bar_d is not None
    bar_d.search_edit.setText("a")
    bar_d._refresh_list()
    bar_d._last_input_was_mouse = False
    spies_d = _spy_bar(monkeypatch, bar_d)
    d_row_before = bar_d.candidate_list.currentRow()
    bar_d.mark_pending("alpha")
    spies_d["mark_pending"].clear()
    assert bar_d.is_pending("alpha") is True

    scene.a._on_variable_selected("alpha")
    scene.b._on_variable_selected("alpha")
    assert loader.read_started.wait(2.0)
    gate.set()
    _wait_scene_idle(scene.coordinator)
    assert list(scene.pw.curves) == ["alpha"]
    assert list(pw2.curves) == [], "不同 plot 不得被误加曲线"
    assert bar_a.is_pending("alpha") is False and bar_b.is_pending("alpha") is False
    assert spies_b["mark_added"] == []
    # 不同 plot 的 D：同名同 loader 也不得被清理/刷成已添加
    assert bar_d.is_pending("alpha") is True, "不同 plot 同名 pending 不得被广播清理"
    assert "读取中" in _alpha_item(bar_d).text()
    assert "已添加" not in _alpha_item(bar_d).text()
    assert spies_d["mark_added"] == []
    assert spies_d["clear_pending"] == [] and spies_d["refresh_marks"] == 0
    assert bar_d.candidate_list.currentRow() == d_row_before
    assert pw2.window().undo_stack.undo_depth() == 0
    assert scene.pw.window().undo_stack.undo_depth() == 1
    assert silent_dialogs["warning"] == []


def test_real_shutdown_clears_all_same_plot_editor_pending_without_marking(
    editor_kit, monkeypatch, silent_dialogs, qapp
):
    gate = threading.Event()
    loader = _DualLoader(gate=gate)
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    row_b_before = bar_b.candidate_list.currentRow()
    scene.a._on_variable_selected("alpha")
    scene.b._on_variable_selected("alpha")
    assert loader.read_started.wait(2.0)
    gate.set()
    assert scene.coordinator.shutdown(timeout_ms=2000) is True
    assert scene.coordinator.pending_count() == 0
    assert scene.coordinator._pending_items == {}
    for bar in (bar_a, bar_b):
        assert bar.is_pending("alpha") is False, "shutdown _clear_all_pending 必须清所有 live B"
        assert "读取中" not in _alpha_item(bar).text()
        assert "(已添加)" not in _alpha_item(bar).text()
    assert spies_a["mark_added"] == [] and spies_b["mark_added"] == []
    assert spies_b["refresh_marks"] == 0
    assert bar_b.candidate_list.currentRow() == row_b_before
    assert list(scene.pw.curves) == []
    assert scene.pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []


def test_purge_page_stale_fallback_clears_all_registered_open_editors(
    editor_kit, monkeypatch, silent_dialogs, qapp
):
    """既有 stale pending 无主请求：purge_page 兜底按 plot 广播给所有 live 编辑器。

    旧码只经 entry.editor_ref 清单一编辑器，另一个同 plot B 永驻 pending。
    """
    from src.ui.plot_add_coordinator import _PendingEntry

    loader = _DualLoader()
    scene = editor_kit.build(loader)
    bar_a, bar_b = _prepare_ab(scene, qapp)
    spies_a = _spy_bar(monkeypatch, bar_a)
    spies_b = _spy_bar(monkeypatch, bar_b)
    bar_a.mark_pending("alpha")
    bar_b.mark_pending("alpha")
    spies_a["mark_added"].clear()
    spies_b["mark_added"].clear()
    spies_a["mark_pending"].clear()
    spies_b["mark_pending"].clear()
    row_b_before = bar_b.candidate_list.currentRow()
    scene.coordinator._pending_items[(id(scene.pw), "alpha")] = _PendingEntry(
        request_id=999,
        batch_id=999,
        var_name="alpha",
        source="editor_search",
        pending_since=0.0,
        editor_ref=weakref.ref(scene.a),
    )
    assert scene.coordinator.pending_count() == 1
    scene.coordinator.purge_page(scene.page)
    assert scene.coordinator.pending_count() == 0
    assert scene.coordinator._pending_items == {}
    for bar in (bar_a, bar_b):
        assert bar.is_pending("alpha") is False, "stale 兜底清理必须覆盖同 plot 全部 live 编辑器"
        assert "已添加" not in _alpha_item(bar).text()
    assert spies_a["mark_added"] == [] and spies_b["mark_added"] == []
    assert spies_b["refresh_marks"] == 0
    assert bar_b.candidate_list.currentRow() == row_b_before
    assert list(scene.pw.curves) == []
    assert scene.pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []


def test_clear_all_pending_fake_editors_registered_open(editor_kit, monkeypatch):
    """_clear_all_pending 在 fake editor（注册于 open_editors WeakSet）上也只清 pending。"""

    class _FakeBar:
        def __init__(self):
            self.pending = set()
            self.cleared = []
            self.added = []
            self.refreshes = 0

        def is_pending(self, name):
            return name in self.pending

        def mark_pending(self, name):
            self.pending.add(name)

        def clear_pending(self, name):
            self.pending.discard(name)
            self.cleared.append(name)

        def mark_added(self, name):
            self.pending.discard(name)
            self.added.append(name)

        def refresh_marks(self):
            self.refreshes += 1

    class _FakeEditor:
        def __init__(self, pw):
            self.plot_widget = pw
            self.search_bar = _FakeBar()
            self._teardown_done = False

    loader = _DualLoader()
    scene = editor_kit.build(loader)
    fake_a = _FakeEditor(scene.pw)
    fake_b = _FakeEditor(scene.pw)
    fake_a.search_bar.mark_pending("alpha")
    fake_b.search_bar.mark_pending("alpha")
    from src.ui.plot_add_coordinator import _PendingEntry

    scene.coordinator._pending_items[(id(scene.pw), "alpha")] = _PendingEntry(
        request_id=997,
        batch_id=997,
        var_name="alpha",
        source="editor_search",
        pending_since=0.0,
        editor_ref=weakref.ref(fake_a),
    )
    _OPEN_EDITORS.add(fake_a)
    _OPEN_EDITORS.add(fake_b)
    try:
        scene.coordinator._clear_all_pending()
        for fake in (fake_a, fake_b):
            assert fake.search_bar.is_pending("alpha") is False, "_clear_all_pending fake 也须清 B"
            assert fake.search_bar.cleared == ["alpha"]
            assert fake.search_bar.added == []
            assert fake.search_bar.refreshes == 0
        assert scene.coordinator.pending_count() == 0
        assert scene.coordinator._job_queue == type(scene.coordinator._job_queue)()
        assert scene.coordinator._active_request is None
    finally:
        _OPEN_EDITORS.discard(fake_a)
        _OPEN_EDITORS.discard(fake_b)
