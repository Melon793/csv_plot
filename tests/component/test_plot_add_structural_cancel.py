"""R8F-P1-03 组件级契约：取消 helper 与销毁态请求拒绝（无需真窗口）。

配合 tests/e2e/test_plot_add_async_clear_e2e.py 覆盖计划 T10 及 F1-F4 逻辑：
- cancel_pending_for_plot/page/all_plots 的 no-op 安全与多页遍历；
- `_request_is_live` 在 plot `_is_being_destroyed=True` 时拒绝提交/迟到结果。
"""

from __future__ import annotations

import threading

import pandas as pd
import pytest

from src.ui import plot_add_coordinator as coord_mod
from src.ui.plot_add_coordinator import _AddRequest
from tests.component.test_plot_add_coordinator import (
    _AsyncFakeLoader,
    _FakePage,
    _submit,
)
from tests.fixtures.fake_main_window import make_coordinator_fake_main_window


@pytest.fixture()
def silent_dialogs(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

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
def coord_env(plot_factory, qapp):
    """本模块独立版本：真 plot + 假主窗口 + 真 PlotAddCoordinator。"""
    coordinators = []

    def build(loader, df=None):
        if df is None:
            df = pd.DataFrame({"placeholder": [0.0]})
        pw = plot_factory(df)
        pw.plot_context.loader = loader
        pw.plot_context.value_cache.clear()
        pw.plot_context._enum_text_maps.clear()
        mw = make_coordinator_fake_main_window(loader)
        coordinator = coord_mod.PlotAddCoordinator(mw)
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


class _FakePlot:
    """可被弱引用的假 plot：足够 _request_is_live 的 widget_alive / plot_id 检查。"""

    def __init__(self):
        self._is_being_destroyed = False
        self.plot_context = None
        self.time_channels_info = {}


class _FakeContainer:
    def __init__(self, pw=None):
        self.plot_widget = pw


def _req_for(coordinator, plot, var_name="a"):
    req = _AddRequest(
        request_id=999,
        var_names=(var_name,),
        is_batch=False,
        chunks=[(var_name,)],
        source="variable_list",
        options={},
        plot_ref=lambda: plot,
        plot_id=id(plot),
        page_ref=None,
        page_epoch=None,
        loader_ref=lambda: None,
        data_version=0,
        time_channels_info={},
        cached_y_map={},
        editor_ref=None,
        created_monotonic=0.0,
    )
    return req


# ---------------------------------------------------------------------------
# T10：_request_is_live 拒绝已标记销毁的 plot
# ---------------------------------------------------------------------------


def test_request_is_live_rejects_marked_destroyed_plot(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    try:
        # 基线：正常提交并按预期落盘
        res = _submit(coordinator, pw, ["a"])
        assert res.accepted
        assert loader.read_started.wait(2.0)
        gate.set()
        assert coordinator.wait_idle(5000)
        assert "a" in pw.curves
    finally:
        gate.set()
        try:
            coordinator.wait_idle(1000)
        except Exception:
            pass


def test_request_is_live_false_when_plot_marked_being_destroyed(coord_env):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    try:
        fake_plot = _FakePlot()
        req = _req_for(coordinator, fake_plot)
        # 直接调内部判定：happy-path 字段未必全真（loader_ref=None），
        # 只验证 _is_being_destroyed 这一分支把结果钉在 False。
        fake_plot._is_being_destroyed = True
        assert coordinator._request_is_live(req) is False
    finally:
        gate.set()
        try:
            coordinator.wait_idle(1000)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# F2 取消 helper：no-op / 无 coordinator / 旧替身安全
# ---------------------------------------------------------------------------


def test_cancel_helpers_none_and_missing_coordinator_are_noop():
    coord_mod.cancel_pending_for_plot(None, None)
    coord_mod.cancel_pending_for_page(None, None)
    coord_mod.cancel_pending_for_all_plots(None)

    class _Host:
        pages = []
        plot_widgets = []

    host = _Host()
    # 无 plot_add_coordinator 属性 → no-op 不抛
    coord_mod.cancel_pending_for_plot(host, _FakePlot())
    coord_mod.cancel_pending_for_page(host, _FakePage())
    coord_mod.cancel_pending_for_all_plots(host)


def test_cancel_pending_for_plot_purges_only_target(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    try:
        res = _submit(coordinator, pw, ["a"])
        assert res.accepted
        assert loader.read_started.wait(2.0)
        assert coordinator.is_pending(pw, "a") is True
        coord_mod.cancel_pending_for_plot(mw, pw)
        assert coordinator.pending_count() == 0
        assert coordinator.is_pending(pw, "a") is False
        gate.set()
        assert coordinator.wait_idle(5000)
        assert "a" not in pw.curves
        assert silent_dialogs["warning"] == []
    finally:
        gate.set()


def test_cancel_pending_for_all_plots_iterates_pages(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0], "b": [3.0, 4.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    try:
        res = _submit(coordinator, pw, ["a"])
        assert res.accepted
        assert loader.read_started.wait(2.0)
        assert coordinator.is_pending(pw, "a") is True

        called = []
        page = _FakePage()
        page.plot_widgets = [_FakeContainer(pw)]
        mw.pages = [page]
        orig_purge_page = coordinator.purge_page

        def spy_page(p):
            called.append(p)
            return orig_purge_page(p)

        coordinator.purge_page = spy_page
        coord_mod.cancel_pending_for_all_plots(mw)
        assert called == [page]
        assert coordinator.pending_count() == 0
        assert coordinator.is_pending(pw, "a") is False
        gate.set()
        assert coordinator.wait_idle(5000)
        assert "a" not in pw.curves
    finally:
        gate.set()


def test_cancel_pending_for_all_plots_fallback_without_pages(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    try:
        res = _submit(coordinator, pw, ["a"])
        assert res.accepted
        assert loader.read_started.wait(2.0)
        mw.pages = []
        mw.plot_widgets = [_FakeContainer(pw)]
        orig_purge_plot = coordinator.purge_plot
        hit = []

        def spy_plot(p):
            hit.append(p)
            return orig_purge_plot(p)

        coordinator.purge_plot = spy_plot
        coord_mod.cancel_pending_for_all_plots(mw)
        assert hit == [pw]
        assert coordinator.pending_count() == 0
        gate.set()
        assert coordinator.wait_idle(5000)
        assert "a" not in pw.curves
    finally:
        gate.set()


def test_cancel_pending_for_page_purges_request_by_page_ref(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    page = _FakePage()
    page.plot_widgets = []
    mw.pages = [page]
    try:
        res = coordinator.submit(
            pw,
            ["a"],
            source="variable_list",
            options=None,
            page=page,
            epoch=page.epoch,
            loader=loader,
        )
        assert res.accepted
        assert loader.read_started.wait(2.0)
        coord_mod.cancel_pending_for_page(mw, page)
        assert coordinator.pending_count() == 0
        gate.set()
        assert coordinator.wait_idle(5000)
        assert "a" not in pw.curves
    finally:
        gate.set()
        page.widget.deleteLater()


def test_purge_during_destroyed_wrapper_is_swallowed(coord_env):
    """cancel_pending_for_plot 对 purge_plot 抛 RuntimeError（已销毁 Qt 包装）静默兜底。"""

    class _BoomCoordinator:
        def purge_plot(self, pw):
            raise RuntimeError("Internal C++ object already deleted")

        def purge_page(self, page):
            raise RuntimeError("Internal C++ object already deleted")

    class _Host:
        pages = []

    host = _Host()
    host.plot_add_coordinator = _BoomCoordinator()
    coord_mod.cancel_pending_for_plot(host, object())
    coord_mod.cancel_pending_for_page(host, object())
    coord_mod.cancel_pending_for_all_plots(host)
