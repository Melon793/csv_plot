"""Phase 2 2B-2：PlotAddCoordinator / PlotAddWorker / 入口接入测试。

覆盖（对应计划 §11.1 2B-2 与复审 N2/N5/N6/N7/N8）：
- submit 立即返回、慢读期间事件循环 heartbeat/pending 文案信号可见与清理；
- 同 (plot,var) 去重、不同变量顺序与 pull/ack 时序（提交完成才派发下一 job）；
- 过期：data_version 变化/loader 替换/页面 epoch/plot purge/loader 关闭；
- 批量：顺序/颜色/占位/汇总反馈一次/curves_changed 一次/最终 finalize 一次/
  _batch_adding 仅回调内 True/256MB 预算分块（含边界、跨组共享 x、重复与失败）；
- 错误口径：单选 warning、编辑器失败 warning 与重复静默、loader closed/
  stale 静默；value_cache/enum 写入 UI 线程；提交时 factor/offset 投影；
- pending 上限（全局 job/item 作用域）、部分 pending 批次去重；
- 编辑器结果：before 快照在提交时抓、成功 mark_added + CurveAddCommand、
  失败/重复/过期不 push、编辑器关闭后结果仍应用到 plot；
- worker no_autogc 护栏与线程归属（不触碰 QWidget）。
"""

from __future__ import annotations

import inspect
import threading
import time
import weakref
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox, QWidget

from src.core import config as config_module
from src.core import variable_data as vd_module
from src.ui import plot_add_coordinator as coord_mod
from src.ui import undo_commands
from src.ui.plot_add_coordinator import PlotAddCoordinator, PlotAddWorker
from src.ui.main_window_state import MainWindowStateMixin
from tests.fixtures.waits import wait_until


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


class _AsyncFakeLoader:
    LOADER_TYPE = "mdf"

    def __init__(
        self,
        x,
        y_map,
        *,
        enum_maps=None,
        units=None,
        groups=None,
        sample_counts=None,
        gate=None,
    ):
        self.x = np.asarray(x, dtype=np.float64)
        self.y_map = {k: np.asarray(v) for k, v in y_map.items()}
        self.enum_maps = dict(enum_maps or {})
        self.units = dict(units or {})
        self.groups = dict(groups or {k: 0 for k in y_map})
        self.sample_counts = dict(sample_counts or {k: len(self.x) for k in y_map})
        self.var_names = list(y_map)
        self.df_validity = {k: 1 for k in y_map}
        self.datalength = len(self.x)
        self.gate = gate
        self.read_calls = []
        self.read_tids = []
        self.read_started = threading.Event()
        self.meta_calls = 0
        self.value_calls = []
        self.series_calls = []
        self._closed = False
        self.close_calls = 0
        self.release_calls = 0

    @property
    def global_time_range(self):
        return (float(self.x[0]), float(self.x[-1]))

    def get_metadata(self, name):
        self.meta_calls += 1
        if name not in self.y_map:
            return None
        return SimpleNamespace(
            group_index=self.groups[name],
            sample_count=self.sample_counts[name],
            is_enum=bool(self.enum_maps.get(name)),
            is_time_channel=False,
            is_date=False,
            is_time_of_day=False,
            unit=self.units.get(name, ""),
        )

    def get_var_group_index(self, name):
        if name not in self.y_map:
            raise KeyError(name)
        return self.groups[name]

    def get_group_time_array(self, group_index):
        return self.x

    def get_xy_arrays(self, name):
        self.read_calls.append(name)
        self.read_tids.append(threading.get_ident())
        self.read_started.set()
        if self.gate is not None:
            self.gate.wait(3.0)
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        if name not in self.y_map:
            raise KeyError(f"变量 '{name}' 不存在")
        return (
            self.x,
            self.y_map[name],
            self.units.get(name, ""),
            self.enum_maps.get(name, {}),
        )

    def get_series(self, name):
        self.series_calls.append(name)
        return pd.Series(self.y_map[name], name=name)

    def get_value_from_name(self, name):
        self.value_calls.append(name)
        return self.x, self.y_map[name], self.units.get(name, ""), self.enum_maps.get(name, {})

    def close(self):
        self.close_calls += 1
        self._closed = True

    def release_memory(self):
        self.release_calls += 1


class _NoCallLoader:
    LOADER_TYPE = "mdf"

    def __getattr__(self, name):
        def _boom(*_a, **_k):
            raise AssertionError(f"提交阶段不得调用 loader.{name}")

        return _boom


class _FakeSearchBar:
    def __init__(self):
        self.pending: set[str] = set()
        self.added: list[str] = []
        self.cleared: list[str] = []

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


class _FakeEditor:
    def __init__(self):
        self.search_bar = _FakeSearchBar()


class _FakePage:
    def __init__(self):
        self.widget = QWidget()
        self.epoch = 0


@pytest.fixture()
def silent_dialogs(monkeypatch):
    records = {"warning": [], "information": [], "critical": []}
    for kind in list(records):
        def make_recorder(k):
            def fake(parent, title, text, *a, **kw):
                records[k].append((title, text))
                return QMessageBox.StandardButton.Ok

            return fake

        monkeypatch.setattr(
            QMessageBox, kind, staticmethod(make_recorder(kind))
        )
    return records


@pytest.fixture()
def coord_env(plot_factory, qapp):
    coordinators = []

    def build(loader, df=None):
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


def _submit(coordinator, pw, names, *, source="variable_list", options=None, page=None, epoch=None, loader=None):
    return coordinator.submit(
        pw,
        names,
        source=source,
        options=options,
        page=page,
        epoch=epoch,
        loader=loader if loader is not None else pw.plot_context.loader,
    )


# ---------------------------------------------------------------------------
# 提交立即返回 / pending 加载态 / heartbeat
# ---------------------------------------------------------------------------


def test_submit_returns_fast_pending_and_cleanup(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 0.1, 0.2], {"a": [1.0, 2.0, 3.0]}, gate=gate
    )
    mw, pw, coordinator = coord_env(loader)
    states = []
    coordinator.pending_changed.connect(lambda c, label: states.append((c, label)))

    t0 = time.perf_counter()
    result = _submit(coordinator, pw, ["a"])
    elapsed = time.perf_counter() - t0
    assert result.accepted is True and result.status == "accepted"
    assert elapsed < 0.05, f"入口提交耗时 {elapsed * 1000:.1f} ms 应 <50 ms"
    assert states[-1] == (1, "a")
    assert coordinator.is_pending(pw, "a") is True
    assert coordinator.pending_count() == 1

    assert loader.read_started.wait(2.0), "worker 未开始读盘"
    fired = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: fired.append(1))
    timer.start(50)
    assert wait_until(lambda: fired == [1], 1.5), "慢读期间事件循环 heartbeat 应可跑 QTimer"
    assert coordinator.pending_count() == 1
    assert "a" not in pw.curves

    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert coordinator.pending_count() == 0
    assert states[-1] == (0, "")
    assert loader.read_calls == ["a"]
    assert mw.layout_manager.refresh_calls == 1
    assert silent_dialogs["warning"] == []


def test_dedup_same_plot_var_single_job_single_get_single_safety(
    coord_env, monkeypatch
):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    safety_calls = []
    original = vd_module._evaluate_float32_safety

    def spy(values):
        safety_calls.append(1)
        return original(values)

    monkeypatch.setattr(vd_module, "_evaluate_float32_safety", spy)
    results = [_submit(coordinator, pw, ["a"]) for _ in range(3)]
    assert results[0].accepted is True
    assert results[1].accepted is False and results[1].status == "already_pending"
    assert results[2].accepted is False and results[2].status == "already_pending"
    assert coordinator.pending_count() == 1
    assert loader.read_started.wait(2.0)
    gate.set()
    assert coordinator.wait_idle(5000)
    assert list(pw.curves) == ["a"]
    assert loader.read_calls == ["a"], "重复提交不得重复读盘"
    assert len(safety_calls) == 1, "重复提交不得额外评估 safety"
    assert pw.window().undo_stack.undo_depth() == 0
    assert coordinator.pending_count() == 0


def test_different_vars_order_and_pull_ack_dispatch(coord_env):
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"a": [1.0, 2.0], "b": [3.0, 4.0]},
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    events = []
    orig_read = loader.get_xy_arrays

    def read_spy(name):
        events.append(("read", name))
        return orig_read(name)

    loader.get_xy_arrays = read_spy
    orig_commit = pw.plot_variable_prepared

    def commit_spy(prepared, **kwargs):
        events.append(("commit", prepared.var_name))
        return orig_commit(prepared, **kwargs)

    pw.plot_variable_prepared = commit_spy
    assert _submit(coordinator, pw, ["a"]).accepted
    assert _submit(coordinator, pw, ["b"]).accepted
    assert loader.read_started.wait(2.0)
    time.sleep(0.05)
    assert events == [("read", "a")], "commit 完成前不得派发下一 job（pull/ack）"
    gate.set()
    assert coordinator.wait_idle(5000)
    assert events == [
        ("read", "a"),
        ("commit", "a"),
        ("read", "b"),
        ("commit", "b"),
    ]
    assert list(pw.curves) == ["a", "b"]
    palette = pw.curve_colors
    assert pw.curves["a"].color == palette[0]
    assert pw.curves["b"].color == palette[1]


# ---------------------------------------------------------------------------
# 过期丢弃与生命周期 token
# ---------------------------------------------------------------------------


def test_stale_on_version_loader_page_and_purge(coord_env, silent_dialogs):
    # 1) data_version 变化 + invalidate_for_version
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    assert _submit(coordinator, pw, ["a"]).accepted
    assert loader.read_started.wait(2.0)
    mw._data_version += 1
    coordinator.invalidate_for_version(mw._data_version)
    assert coordinator.pending_count() == 0
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" not in pw.curves
    assert silent_dialogs["warning"] == []
    assert pw.plot_context.value_cache == OrderedDict()

    # 2) loader 被替换（未显式 invalidate）→ token 失效
    gate2 = threading.Event()
    loader2 = _AsyncFakeLoader(
        [0.0, 1.0], {"b": [3.0, 4.0], "c": [5.0, 6.0]}, gate=gate2
    )
    mw2, pw2, coordinator2 = coord_env(loader2)
    assert _submit(coordinator2, pw2, ["b"]).accepted
    assert loader2.read_started.wait(2.0)
    mw2.loader = object()
    gate2.set()
    assert coordinator2.wait_idle(5000)
    assert "b" not in pw2.curves
    assert coordinator2.pending_count() == 0
    assert silent_dialogs["warning"] == []

    # 3) 页面 epoch 变化
    gate3 = threading.Event()
    loader3 = _AsyncFakeLoader([0.0, 1.0], {"d": [7.0, 8.0]}, gate=gate3)
    mw3, pw3, coordinator3 = coord_env(loader3)
    page = _FakePage()
    mw3.pages = [page]
    assert _submit(coordinator3, pw3, ["d"], page=page, epoch=0).accepted
    assert loader3.read_started.wait(2.0)
    page.epoch += 1
    gate3.set()
    assert coordinator3.wait_idle(5000)
    assert "d" not in pw3.curves
    assert coordinator3.pending_count() == 0
    page.widget.deleteLater()

    # 4) purge_plot：清 pending/队列，迟到结果不触碰 plot
    gate4 = threading.Event()
    loader4 = _AsyncFakeLoader([0.0, 1.0], {"e": [9.0, 10.0]}, gate=gate4)
    mw4, pw4, coordinator4 = coord_env(loader4)
    assert _submit(coordinator4, pw4, ["e"]).accepted
    assert loader4.read_started.wait(2.0)
    coordinator4.purge_plot(pw4)
    assert coordinator4.pending_count() == 0
    gate4.set()
    assert coordinator4.wait_idle(5000)
    assert "e" not in pw4.curves
    assert silent_dialogs["warning"] == []

    # 5) loader 关闭（读盘后返回 KeyError）→ 静默丢弃
    gate5 = threading.Event()
    loader5 = _AsyncFakeLoader([0.0, 1.0], {"f": [1.0, 2.0]}, gate=gate5)
    mw5, pw5, coordinator5 = coord_env(loader5)
    assert _submit(coordinator5, pw5, ["f"]).accepted
    assert loader5.read_started.wait(2.0)
    loader5._closed = True
    gate5.set()
    assert coordinator5.wait_idle(5000)
    assert "f" not in pw5.curves
    assert coordinator5.pending_count() == 0
    assert silent_dialogs["warning"] == []


# ---------------------------------------------------------------------------
# 错误口径 / 编辑器 / 撤销
# ---------------------------------------------------------------------------


def test_variable_list_single_invalid_and_validation_error(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 0.1], {"bad": [np.nan, np.nan], "ok": [1.0, 2.0]}, gate=gate
    )
    mw, pw, coordinator = coord_env(loader)
    assert _submit(coordinator, pw, ["bad"]).accepted
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "bad" not in pw.curves
    assert len(silent_dialogs["warning"]) == 1
    assert silent_dialogs["warning"][0][0] == "错误"
    assert "全为无效值" in silent_dialogs["warning"][0][1]
    # N4：all-NaN 在同步路径也会写 value_cache，异步提交需一致
    assert "bad" in pw.plot_context.value_cache

    # 校验失败（如非分组 loader 未知列）不写缓存
    gate2 = threading.Event()
    loader_ok = _AsyncFakeLoader([0.0, 1.0], {"ok": [1.0, 2.0]}, gate=gate2)
    mw2, pw2, coordinator2 = coord_env(loader_ok)
    def _invalid_validate(name):
        return (False, "变量 ok 不存在")

    pw2._validate_plot_data = _invalid_validate
    assert _submit(coordinator2, pw2, ["ok"]).accepted
    gate2.set()
    assert coordinator2.wait_idle(5000)
    assert "ok" not in pw2.curves
    assert "ok" not in pw2.plot_context.value_cache
    assert len(silent_dialogs["warning"]) == 2
    assert silent_dialogs["warning"][1] == ("错误", "变量 ok 不存在")


def test_editor_commit_success_mark_added_and_undo(coord_env, monkeypatch, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    editor = _FakeEditor()
    pushed = []

    def fake_push(mw_arg, pw_arg, before, command_cls, label):
        pushed.append((mw_arg, pw_arg, before, command_cls, label))
        return True

    monkeypatch.setattr(undo_commands, "push_asset_command", fake_push)
    result = coordinator.submit(
        pw,
        ["a"],
        source="editor_search",
        options={
            "show_duplicate_warning": False,
            "quiet": False,
            "editor_ref": weakref.ref(editor),
        },
        loader=loader,
    )
    assert result.accepted
    editor.search_bar.mark_pending("a")
    assert editor.search_bar.is_pending("a")
    assert loader.read_started.wait(2.0)
    assert pushed == []
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert len(pushed) == 1
    assert pushed[0][3] is undo_commands.CurveAddCommand
    assert pushed[0][4] == "新增曲线 a"
    assert editor.search_bar.added == ["a"]
    assert editor.search_bar.pending == set()
    assert silent_dialogs["warning"] == []
    assert coordinator.pending_count() == 0


def test_editor_failure_warning_and_duplicate_silent(coord_env, monkeypatch, silent_dialogs):
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"dup": [1.0, 2.0], "bad": [np.nan, np.nan], "new": [3.0, 4.0]},
    )
    mw, pw, coordinator = coord_env(loader)
    pushed = []
    monkeypatch.setattr(
        undo_commands,
        "push_asset_command",
        lambda *a, **k: pushed.append(a) or True,
    )
    # 先同步加入 dup 作为已有曲线
    assert pw.plot_variable("dup") is True
    editor = _FakeEditor()
    # 1) 重复项：静默、不 push、占位/曲线保持不变
    r1 = coordinator.submit(
        pw, ["dup"], source="editor_search",
        options={"show_duplicate_warning": False, "quiet": False, "editor_ref": weakref.ref(editor)},
        loader=loader,
    )
    assert r1.accepted
    editor.search_bar.mark_pending("dup")
    assert coordinator.wait_idle(5000)
    assert "dup" in pw.curves and len(pw.curves) == 1
    assert silent_dialogs["warning"] == []
    assert pushed == []
    assert editor.search_bar.pending == set()
    # 2) 失败项（all-NaN）：非 quiet 弹「错误」warning，不 push
    r2 = coordinator.submit(
        pw, ["bad"], source="editor_search",
        options={"show_duplicate_warning": False, "quiet": False, "editor_ref": weakref.ref(editor)},
        loader=loader,
    )
    assert r2.accepted
    editor.search_bar.mark_pending("bad")
    assert coordinator.wait_idle(5000)
    assert "bad" not in pw.curves
    assert len(silent_dialogs["warning"]) == 1
    assert silent_dialogs["warning"][0][0] == "错误"
    assert "全为无效值" in silent_dialogs["warning"][0][1]
    assert pushed == []
    assert editor.search_bar.pending == set()
    assert "bad" in pw.plot_context.value_cache


def test_editor_closed_result_still_applies(coord_env, monkeypatch, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    editor = _FakeEditor()
    pushed = []
    monkeypatch.setattr(
        undo_commands, "push_asset_command", lambda *a, **k: pushed.append(a) or True
    )
    result = coordinator.submit(
        pw, ["a"], source="editor_search",
        options={"show_duplicate_warning": False, "quiet": False, "editor_ref": weakref.ref(editor)},
        loader=loader,
    )
    assert result.accepted
    editor.search_bar.mark_pending("a")
    assert loader.read_started.wait(2.0)
    del editor  # 编辑器关闭/释放：结果仍应应用到 plot，不因编辑器消失回滚
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert len(pushed) == 1
    assert coordinator.pending_count() == 0
    assert silent_dialogs["warning"] == []


# ---------------------------------------------------------------------------
# 批量 / 分块 / 汇总反馈 / 信号时机
# ---------------------------------------------------------------------------


def test_batch_chunked_commit_matches_sync_and_pending_progress(
    coord_env, plot_factory, monkeypatch, silent_dialogs
):
    names = ["a", "b", "c", "dup", "bad", "good"]
    y_map = {
        "dup": [1.0, 2.0, 3.0],
        "a": [2.0, 3.0, 4.0],
        "b": [3.0, 4.0, 5.0],
        "c": [4.0, 5.0, 6.0],
        "bad": [np.nan, np.nan, np.nan],
        "good": [9.0, 10.0, 11.0],
    }
    x = [0.0, 0.1, 0.2]
    loader = _AsyncFakeLoader(
        x,
        y_map,
        sample_counts={n: 10 for n in names},
        groups={n: 0 for n in names},
    )
    monkeypatch.setattr(config_module, "MAX_BATCH_PREPARED_BYTES", 450)

    # 同步对照：同布局 widget + 同一 loader
    pw_sync = plot_factory(pd.DataFrame({"placeholder": [0.0]}))
    pw_sync.plot_context.loader = loader
    pw_sync.plot_context.value_cache.clear()
    pw_sync.plot_context._enum_text_maps.clear()
    assert pw_sync.plot_variable("dup") is True
    sync_emit = []
    pw_sync.curves_changed.connect(lambda: sync_emit.append(1))
    silent_dialogs["information"].clear()
    pw_sync.add_variables_to_plot(names)
    sync_feedback = list(silent_dialogs["information"])
    assert len(sync_feedback) == 1
    assert sync_emit == [1]

    mw, pw, coordinator = coord_env(loader)
    assert pw.plot_variable("dup") is True
    pointer = {"emit": []}
    pw.curves_changed.connect(lambda: pointer["emit"].append(1))
    silent_dialogs["information"].clear()
    states = []
    coordinator.pending_changed.connect(lambda count, label: states.append((count, label)))

    finalize_calls = {"n": 0}
    orig_finalize = pw._multi_curve_manager._finalize_batch_add

    def finalize_spy(*args, **kwargs):
        finalize_calls["n"] += 1
        return orig_finalize(*args, **kwargs)

    pw._multi_curve_manager._finalize_batch_add = finalize_spy
    chunk_calls = []
    orig_add = pw._multi_curve_manager._add_prepared_variables

    def add_spy(items, invalid, dup, **kwargs):
        out = orig_add(items, invalid, dup, **kwargs)
        chunk_calls.append(
            {
                "items": [
                    i.var_name if hasattr(i, "var_name") else i[0]
                    for i in items
                ],
                "invalid": list(invalid),
                "duplicate": list(dup),
                "batch_adding_after": pw._batch_adding,
                "finalize": kwargs.get("finalize"),
                "defer_feedback": kwargs.get("defer_feedback"),
            }
        )
        return out

    pw._multi_curve_manager._add_prepared_variables = add_spy
    finish_calls = {"n": 0}
    orig_finish = pw._multi_curve_manager._finish_prepared_batch

    def finish_spy(*args, **kwargs):
        finish_calls["n"] += 1
        return orig_finish(*args, **kwargs)

    pw._multi_curve_manager._finish_prepared_batch = finish_spy

    result = _submit(coordinator, pw, names)
    assert result.accepted
    assert "a" not in pw.curves, "submit 只排程，不重跑同步准备/提交"
    assert coordinator.wait_idle(8000)

    assert list(pw.curves) == list(pw_sync.curves)
    for key in pw.curves:
        assert pw.curves[key].color == pw_sync.curves[key].color, key
        assert pw.curves[key].draw_mode == pw_sync.curves[key].draw_mode
        assert np.array_equal(pw.curves[key].x_data, pw_sync.curves[key].x_data)
        assert np.array_equal(pw.curves[key].y_data, pw_sync.curves[key].y_data)
    assert silent_dialogs["information"] == sync_feedback
    assert pointer["emit"] == sync_emit == [1]
    assert finalize_calls["n"] == 1, "分块批量只允许最终 finalize 一次"
    assert finish_calls["n"] == 1
    assert len(chunk_calls) == 3, f"预算 450 应拆为 3 块: {chunk_calls}"
    assert all(call["batch_adding_after"] is False for call in chunk_calls)
    assert all(call["finalize"] is False for call in chunk_calls)
    assert all(call["defer_feedback"] is True for call in chunk_calls)
    assert [c["items"] for c in chunk_calls] == [["a", "b"], ["c"], ["good"]]
    assert chunk_calls[1]["duplicate"] == ["dup"]
    assert chunk_calls[2]["invalid"] == ["bad"]
    assert pw._batch_adding is False
    assert states[0][0] == 6
    assert [s[0] for s in states] == [6, 4, 2, 0]
    assert states[-1] == (0, "")
    assert mw.layout_manager.refresh_calls == 1


def test_batch_split_budget_boundaries_shared_group(coord_env):
    names = ["a", "b", "c"]
    x = [0.0, 1.0]
    loader = _AsyncFakeLoader(
        x,
        {n: [1.0, 2.0] for n in names},
        sample_counts={n: 10 for n in names},
        groups={n: 0 for n in names},
    )
    mw, pw, coordinator = coord_env(loader)
    # 同组 2 条：16*20 + 8*10 = 400；恰好 400 一块，399 拆两块
    assert coordinator._split_batch_into_chunks(loader, ["a", "b"], max_bytes=400) == [("a", "b")]
    assert coordinator._split_batch_into_chunks(loader, ["a", "b"], max_bytes=399) == [("a",), ("b",)]
    # 单条超预算：不拒绝、独占一块
    assert coordinator._split_batch_into_chunks(loader, ["a", "b"], max_bytes=100) == [("a",), ("b",)]
    # 跨组共享 x：每条各自一组 -> 16*20 + 8*10 + 8*10 = 480
    loader.groups["b"] = 1
    assert coordinator._split_batch_into_chunks(loader, ["a", "b"], max_bytes=480) == [("a", "b")]
    assert coordinator._split_batch_into_chunks(loader, ["a", "b"], max_bytes=479) == [("a",), ("b",)]
    # 三条同组：cost = 16*30 + 8*10 = 560 -> 预算 480 时 [a,b] + [c]
    loader.groups["b"] = 0
    assert coordinator._split_batch_into_chunks(loader, names, max_bytes=480) == [("a", "b"), ("c",)]


def test_pending_limits_global_scope_and_partial_batch_dedupe(
    coord_env, monkeypatch
):
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]},
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    monkeypatch.setattr(config_module, "MAX_PENDING_ADD_JOBS", 2)
    monkeypatch.setattr(config_module, "MAX_PENDING_ADD_ITEMS", 2)
    r1 = _submit(coordinator, pw, ["a"])
    r2 = _submit(coordinator, pw, ["b"])
    r3 = _submit(coordinator, pw, ["c"])
    assert r1.accepted and r2.accepted
    assert r3.accepted is False and r3.status == "rejected_busy"
    assert coordinator.pending_count() == 2
    assert "c" not in [e.var_name for e in coordinator._pending_items.values()]
    gate.set()
    assert coordinator.wait_idle(5000)
    assert list(pw.curves) == ["a", "b"]
    assert mw.layout_manager.refresh_calls == 2

    # 部分 pending 批次去重：a 在途 pending，批量 [a, b] 只排 b
    gate2 = threading.Event()
    loader2 = _AsyncFakeLoader(
        [0.0, 1.0], {"a": [1.0, 2.0], "b": [3.0, 4.0]}, gate=gate2
    )
    mw2, pw2, coordinator2 = coord_env(loader2)
    monkeypatch.setattr(config_module, "MAX_PENDING_ADD_JOBS", 16)
    monkeypatch.setattr(config_module, "MAX_PENDING_ADD_ITEMS", 64)
    assert _submit(coordinator2, pw2, ["a"]).accepted
    assert loader2.read_started.wait(2.0)
    rb = _submit(coordinator2, pw2, ["a", "b"])
    assert rb.accepted is True and rb.var_names == ("b",)
    assert coordinator2.pending_count() == 2
    gate2.set()
    assert coordinator2.wait_idle(8000)
    assert list(pw2.curves) == ["a", "b"]
    assert loader2.read_calls == ["a", "b"]
    assert coordinator2.pending_count() == 0
    # 两次用户提交（单条 a + 批量 b）各触发一次 mark stats 刷新
    assert mw2.layout_manager.refresh_calls == 2


# ---------------------------------------------------------------------------
# 提交时投影 / 枚举 / 缓存线程归属 / 占位
# ---------------------------------------------------------------------------


def test_commit_uses_current_factor_offset_enum_and_ui_thread_cache(
    coord_env, monkeypatch, silent_dialogs
):
    gate = threading.Event()
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    loader = _AsyncFakeLoader(
        x,
        {"mode": np.array([0, 1, 2], dtype=np.uint8)},
        enum_maps={"mode": {0: "off", 1: "on", 2: "err"}},
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    main_tid = threading.get_ident()
    cache_tids = []
    original_commit = pw._plot_data_manager._commit_formatted_cache

    def commit_spy(plot, prepared, **kwargs):
        cache_tids.append(threading.get_ident())
        return original_commit(plot, prepared, **kwargs)

    monkeypatch.setattr(
        pw._plot_data_manager, "_commit_formatted_cache", commit_spy
    )
    assert _submit(coordinator, pw, ["mode"]).accepted
    assert loader.read_started.wait(2.0)
    # pending 期间修改 factor/offset：提交时必须用当前值投影 x
    pw.factor = 2.0
    pw.offset = 5.0
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "mode" in pw.curves
    ci = pw.curves["mode"]
    assert ci.y_format == "enum"
    assert ci.draw_mode == "step-post"
    assert np.array_equal(ci.x_data, 5.0 + 2.0 * x)
    assert np.array_equal(ci.original_index, x)
    assert pw.plot_context._enum_text_maps["mode"] == {0: "off", 1: "on", 2: "err"}
    cached_y, cached_fmt = pw.plot_context.value_cache["mode"]
    assert cached_fmt == "enum"
    assert np.array_equal(np.asarray(cached_y), np.array([0, 1, 2]))
    assert cache_tids == [main_tid], "缓存写入必须在 UI 调用线程"
    assert loader.read_tids and all(tid != main_tid for tid in loader.read_tids)
    assert silent_dialogs["warning"] == []


def test_commit_purity_no_loader_calls_after_submit(coord_env, monkeypatch):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    assert _submit(coordinator, pw, ["a"]).accepted
    assert loader.read_started.wait(2.0)
    # 用禁止方法的替身替换 plot_context.loader；token 校验仍看 mw.loader 身份
    pw.plot_context.loader = _NoCallLoader()
    monkeypatch.setattr(
        pw._plot_data_manager,
        "decide_initial_draw_mode",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("不得调用")),
    )
    monkeypatch.setattr(
        pw._plot_data_manager,
        "_prepare_plot_data_ex",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("不得调用")),
    )
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert len(loader.read_calls) == 1


def test_placeholder_revive_at_commit(coord_env, silent_dialogs):
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    pw.demote_to_invalid(
        "a", "#123456", False, display_name="Demo", factor=2.0, offset=1.0
    )
    assert _submit(coordinator, pw, ["a"]).accepted
    assert loader.read_started.wait(2.0)
    gate.set()
    assert coordinator.wait_idle(5000)
    assert pw.invalid_curves == {}
    ci = pw.curves["a"]
    assert ci.color == "#123456"
    assert ci.visible is False
    assert ci.display_name == "Demo"
    assert ci.factor == 2.0 and ci.offset == 1.0
    assert silent_dialogs["warning"] == []


# ---------------------------------------------------------------------------
# worker 线程护栏 / 入口辅助
# ---------------------------------------------------------------------------


def test_worker_no_autogc_and_thread_affinity(coord_env, monkeypatch):
    import gc

    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    seen = {}
    original_core = coord_mod.prepare_xy_core

    def spy_core(loader_arg, var_name, **kwargs):
        seen["tid"] = threading.get_ident()
        seen["gc_enabled"] = gc.isenabled()
        # 制造只能靠分代收集释放的环垃圾，确保窗口内若开启 GC 会触发
        junk = []
        for i in range(5000):
            d = {"i": i}
            d["self"] = d
            junk.append(d)
        seen["junk"] = junk
        return original_core(loader_arg, var_name, **kwargs)

    monkeypatch.setattr(coord_mod, "prepare_xy_core", spy_core)
    # 记录收集线程
    collect_tids = []

    def cb(phase, _info):
        if phase == "start":
            collect_tids.append(threading.get_ident())

    gc.callbacks.append(cb)
    try:
        assert _submit(coordinator, pw, ["a"]).accepted
        assert loader.read_started.wait(2.0)
        gate.set()
        assert coordinator.wait_idle(5000)
    finally:
        gc.callbacks.remove(cb)
    assert seen["tid"] != threading.get_ident(), "核心准备必须在 worker 线程"
    assert seen["gc_enabled"] is False, "job 窗口内自动 GC 必须关闭"
    assert seen["tid"] not in collect_tids
    assert "a" in pw.curves


@pytest.mark.parametrize(
    "case",
    ["disabled", "no_coordinator", "no_xy", "loader_mismatch", "destroyed"],
)
def test_resolve_async_coordinator_conditions(case, monkeypatch, qapp):
    class _Loader:
        LOADER_TYPE = "mdf"

        def __init__(self, with_xy=True):
            if with_xy:
                self.get_xy_arrays = lambda name: None

    loader = _Loader(with_xy=(case != "no_xy"))
    mw = _FakeMainWindow(loader)
    coordinator = PlotAddCoordinator(mw)
    mw.plot_add_coordinator = coordinator
    pw = SimpleNamespace(plot_context=SimpleNamespace(loader=loader))
    if case == "disabled":
        monkeypatch.setattr(config_module, "PLOT_ADD_ASYNC_ENABLED", False)
    elif case == "no_coordinator":
        mw.plot_add_coordinator = None
    elif case == "loader_mismatch":
        mw.loader = object()
    elif case == "destroyed":
        mw._is_being_destroyed = True
    try:
        resolved = coord_mod.resolve_async_coordinator(mw, pw)
        if case in ("disabled", "no_coordinator", "no_xy", "loader_mismatch", "destroyed"):
            assert resolved is None
        else:  # pragma: no cover
            assert resolved is coordinator
    finally:
        coordinator.shutdown()
        coordinator.finish_retire_cleanup()


# ---------------------------------------------------------------------------
# value_cache 命中（cached_y）：from_value_cache / move_to_end / 逐出回填
# ---------------------------------------------------------------------------


def test_cached_y_async_commit_move_to_end_and_backfill_without_read(
    coord_env,
):
    loader = _AsyncFakeLoader(
        [0.0, 1.0, 2.0], {"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}
    )
    series_a = pd.Series([10.0, 20.0, 30.0], name="a")
    series_b = pd.Series([40.0, 50.0, 60.0], name="b")

    mw, pw, coordinator = coord_env(loader)
    vc = pw.plot_context.value_cache
    vc["a"] = (series_a, "number")
    vc["b"] = (series_b, "number")
    flags = []
    commit = pw._plot_data_manager._commit_formatted_cache

    def commit_spy(plot_arg, prepared, **kw):
        flags.append(bool(prepared.from_value_cache))
        return commit(plot_arg, prepared, **kw)

    pw._plot_data_manager._commit_formatted_cache = commit_spy
    gate = threading.Event()
    started = threading.Event()
    orig_time = loader.get_group_time_array

    def gated_time(gi):
        started.set()
        gate.wait(3.0)
        return orig_time(gi)

    loader.get_group_time_array = gated_time
    res = _submit(coordinator, pw, ["a"])
    assert res.accepted
    assert started.wait(2.0)
    assert coordinator.pending_count() == 1
    # pending 期间该项被其他操作逐出：提交时必须回填 (y_values, y_format)
    del vc["a"]
    assert "a" not in vc
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert flags == [True], "cached_y 命中必须设置 from_value_cache=True"
    assert loader.read_calls == [], "value_cache 命中不得调用 get_xy_arrays"
    assert list(vc) == ["b", "a"], "逐出后回填应追加到 LRU 末尾"
    entry = vc["a"]
    assert isinstance(entry, tuple) and len(entry) == 2
    assert entry[0] is series_a and entry[1] == "number"
    assert np.allclose(np.asarray(pw.curves["a"].y_raw), [10.0, 20.0, 30.0])
    assert pw.curves["a"].y_format == "number"

    # 第二场景：key 仍在且非末尾 → 提交时 move_to_end，不触发读取/不重写对象
    mw2, pw2, coordinator2 = coord_env(loader)
    vc2 = pw2.plot_context.value_cache
    vc2["a"] = (series_a, "number")
    vc2["b"] = (series_b, "number")
    flags2 = []
    commit2 = pw2._plot_data_manager._commit_formatted_cache

    def commit_spy2(plot_arg, prepared, **kw):
        flags2.append(bool(prepared.from_value_cache))
        return commit2(plot_arg, prepared, **kw)

    pw2._plot_data_manager._commit_formatted_cache = commit_spy2
    gate2 = threading.Event()
    started2 = threading.Event()

    def gated_time2(gi):
        started2.set()
        gate2.wait(3.0)
        return orig_time(gi)

    loader.get_group_time_array = gated_time2
    res2 = _submit(coordinator2, pw2, ["a"])
    assert res2.accepted
    assert started2.wait(2.0)
    assert list(vc2) == ["a", "b"]
    gate2.set()
    assert coordinator2.wait_idle(5000)
    assert "a" in pw2.curves
    assert flags2 == [True]
    assert loader.read_calls == []
    assert list(vc2) == ["b", "a"], "缓存命中提交后必须 move_to_end"
    assert vc2["a"][0] is series_a and vc2["a"][1] == "number"


def test_cached_y_invalid_item_cache_side_effect_matches_sync(
    coord_env, monkeypatch, silent_dialogs
):
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]})
    nan_series = pd.Series([np.nan, np.nan], name="a")
    other = pd.Series([1.0, 2.0], name="b")
    mw, pw, coordinator = coord_env(loader)
    vc = pw.plot_context.value_cache
    vc["a"] = (nan_series, "number")
    vc["other"] = (other, "number")
    flags = []
    commit = pw._plot_data_manager._commit_formatted_cache

    def commit_spy(plot_arg, prepared, **kw):
        flags.append(bool(prepared.from_value_cache))
        return commit(plot_arg, prepared, **kw)

    pw._plot_data_manager._commit_formatted_cache = commit_spy
    gate = threading.Event()
    started = threading.Event()
    orig_prepare = coord_mod.prepare_xy_core

    def gated_prepare(*a, **k):
        started.set()
        gate.wait(3.0)
        return orig_prepare(*a, **k)

    monkeypatch.setattr(coord_mod, "prepare_xy_core", gated_prepare)
    res = _submit(coordinator, pw, ["a"])
    assert res.accepted
    assert started.wait(2.0)
    del vc["a"]
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" not in pw.curves
    assert len(silent_dialogs["warning"]) == 1
    assert "全为无效值" in silent_dialogs["warning"][0][1]
    assert flags == [True]
    assert list(vc) == ["other", "a"]
    entry = vc["a"]
    assert isinstance(entry, tuple) and len(entry) == 2
    assert entry[0] is nan_series and entry[1] == "number"

    # 同步路径（同一缓存入口）最终缓存状态一致
    monkeypatch.setattr(coord_mod, "prepare_xy_core", orig_prepare)
    mw_s, pw_s, _coord_s = coord_env(loader)
    vc_s = pw_s.plot_context.value_cache
    vc_s["a"] = (nan_series, "number")
    vc_s["other"] = (other, "number")
    prepared_sync = pw_s._plot_data_manager._prepare_plot_data_for_commit("a")
    assert prepared_sync.ok is False
    assert prepared_sync.from_value_cache is True
    assert prepared_sync.y_format == "number"
    assert list(vc_s) == ["other", "a"]
    assert vc_s["a"][0] is nan_series and vc_s["a"][1] == "number"


# ---------------------------------------------------------------------------
# R8F-P2-01：worker 启动失败不登记半提交 / 派发失败只清被拒请求并继续排空
# ---------------------------------------------------------------------------


def test_worker_start_exception_rejected_without_pending_then_retry(
    coord_env, monkeypatch, silent_dialogs
):
    """FailingStartWorker：首次 start 抛 RuntimeError（后续 super().start）。

    旧码：异常从 submit 外抛且 _worker 已赋值、pending 已写入。
    新码：零残留 rejected_worker，同协调器下一次真实 start 能读入 a。
    """
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)

    class _FailingStartWorker(PlotAddWorker):
        instances: list = []
        total_start_calls = 0

        def __init__(self):
            super().__init__()
            self.start_calls = 0
            type(self).instances.append(self)

        def start(self):
            self.start_calls += 1
            type(self).total_start_calls += 1
            if type(self).total_start_calls == 1:
                raise RuntimeError("模拟线程启动失败")
            super().start()

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _FailingStartWorker)
    states = []
    coordinator.pending_changed.connect(lambda c, label: states.append((c, label)))
    emit_calls = []
    orig_emit = coordinator._emit_pending_changed

    def emit_spy():
        emit_calls.append(len(coordinator._pending_items))
        return orig_emit()

    monkeypatch.setattr(coordinator, "_emit_pending_changed", emit_spy)

    out = coordinator.submit(pw, ["a"], loader=loader)
    assert out.accepted is False
    assert out.status == "rejected_worker"
    assert out.pending_count == coordinator.pending_count() == 0
    assert out.var_names == ("a",)
    assert coordinator._worker is None
    assert coordinator._inflight_job is None
    assert coordinator._active_request is None
    assert not coordinator._job_queue
    assert coordinator._pending_items == {}
    assert states == [] and emit_calls == [], "启动失败不得发布/撤销 pending 信号"
    assert loader.read_calls == []
    assert not loader.read_started.is_set()
    assert "a" not in pw.curves
    assert pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    assert len(_FailingStartWorker.instances) == 1
    bad = _FailingStartWorker.instances[0]
    assert bad.isRunning() is False
    assert bad.pending_job_count() == 0, "未启动 worker 不得收到 job"

    # 同 coordinator 再 submit：新 worker 真实 start；不消耗/复用坏对象
    out2 = coordinator.submit(pw, ["a"], loader=loader)
    assert out2.accepted is True and out2.status == "accepted"
    assert out2.var_names == ("a",)
    assert loader.read_started.wait(2.0)
    assert coordinator.pending_count() == 1
    assert "a" not in pw.curves
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert loader.read_calls == ["a"]
    assert coordinator.pending_count() == 0
    assert states == [(1, "a"), (0, "")]
    assert emit_calls == [1, 0], "预检失败零写入零信号，成功提交各一次"
    assert silent_dialogs["warning"] == []
    assert len(_FailingStartWorker.instances) == 2
    good = _FailingStartWorker.instances[1]
    assert coordinator._worker is good
    assert bad.start_calls == 1 and good.start_calls == 1
    assert _FailingStartWorker.total_start_calls == 2, "仅第一次 start 抛异常，之后真实启动"
    assert good.isRunning() is True
    assert bad.pending_job_count() == 0


def test_silent_start_worker_not_running_rejected_then_healthy_retry(
    coord_env, monkeypatch, silent_dialogs
):
    """I-1 主线：start() 不抛但线程静默未进入运行态（isRunning False）。

    旧码：submit accepted True、pending=1、worker._jobs 留 1 个 job、永不完成。
    新码：显式 isRunning() 判活，rejected_worker 零残留；换正常 worker 后成功。
    """
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)

    class _SilentStartWorker(PlotAddWorker):
        instances: list = []

        def __init__(self):
            super().__init__()
            type(self).instances.append(self)

        def start(self):  # 模拟线程未进入运行态：不抛异常也不运行
            return None

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _SilentStartWorker)
    states = []
    coordinator.pending_changed.connect(lambda c, label: states.append((c, label)))

    out = coordinator.submit(pw, ["a"], loader=loader)
    silent = _SilentStartWorker.instances[0]
    assert silent.isRunning() is False
    assert out.accepted is False, "start 不抛不等于启动成功"
    assert out.status == "rejected_worker"
    assert out.pending_count == coordinator.pending_count() == 0
    assert out.var_names == ("a",)
    assert coordinator._worker is None
    assert coordinator._inflight_job is None
    assert coordinator._active_request is None
    assert not coordinator._job_queue
    assert coordinator._pending_items == {}
    assert silent.pending_job_count() == 0
    assert loader.read_calls == []
    assert not loader.read_started.is_set()
    assert states == [], "未发布 pending，无 loading 0→1 假记录"
    assert "a" not in pw.curves
    assert pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []

    # 换成正常 worker 再提交：读盘一次且仅一次
    monkeypatch.setattr(coord_mod, "PlotAddWorker", PlotAddWorker)
    out2 = coordinator.submit(pw, ["a"], loader=loader)
    assert out2.accepted is True and out2.status == "accepted"
    assert loader.read_started.wait(2.0)
    assert coordinator.pending_count() == 1
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert loader.read_calls == ["a"]
    assert coordinator.pending_count() == 0
    assert states == [(1, "a"), (0, "")]
    assert silent_dialogs["warning"] == []


def test_start_raises_but_thread_running_quarantined_and_cleaned_on_shutdown(
    coord_env, monkeypatch, silent_dialogs
):
    """异态：super().start() 成功（isRunning 真）后 start 才抛异常。

    start 抛但线程确实在跑：request_stop，保留给生命周期清理，绝不赋 _worker
    也不投向队列；shutdown 必须把它 request_stop + join。
    """
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)
    abnormal_workers = []

    class _StartThenRaiseWorker(PlotAddWorker):
        def __init__(self):
            super().__init__()
            abnormal_workers.append(self)

        def start(self):
            super().start()
            raise RuntimeError("启动抛异常但线程在跑")

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _StartThenRaiseWorker)
    out = coordinator.submit(pw, ["a"], loader=loader)
    assert len(abnormal_workers) == 1
    abnormal = abnormal_workers[0]
    assert out.accepted is False and out.status == "rejected_worker"
    assert out.pending_count == coordinator.pending_count() == 0
    assert coordinator._worker is None
    assert coordinator._inflight_job is None
    assert coordinator._active_request is None
    assert not coordinator._job_queue
    assert coordinator._pending_items == {}
    assert abnormal.is_stop_requested() is True
    assert abnormal.pending_job_count() == 0
    assert loader.read_calls == []
    assert "a" not in pw.curves
    assert pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []

    # 异常 worker 不会被复用作请求 worker：恢复 normal 后新提交走新线程
    monkeypatch.setattr(coord_mod, "PlotAddWorker", PlotAddWorker)
    out2 = coordinator.submit(pw, ["a"], loader=loader)
    assert out2.accepted is True
    assert loader.read_started.wait(2.0)
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert len(abnormal_workers) == 1

    assert coordinator.shutdown(timeout_ms=1000) is True
    assert abnormal.isRunning() is False, "生命周期清理必须停掉并等待异常启动线程"


def test_active_kept_and_queued_job_submit_false_drains_queue(
    coord_env, monkeypatch, silent_dialogs
):
    """健康 worker：a 读盘 gate 住时 b/c 正常排队 accepted；释放 a 后 b 拒绝
    只取消 b 并清 pending，继续排空 c 成功；a 不被取消、不误删。
    旧码：b submit_job False 后 dispatch=False 留队，c pending 永驻且不读。
    """
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]},
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    submitted_jobs = []

    class _RejectBWorker(PlotAddWorker):
        def submit_job(self, job):
            submitted_jobs.append(tuple(job.var_names))
            if "b" in job.var_names:
                return False
            return super().submit_job(job)

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _RejectBWorker)
    end_calls = []
    orig_end = coordinator._end_active_request

    def end_spy(req, *, dispatch=True):
        end_calls.append((req.request_id, tuple(req.var_names), bool(dispatch)))
        return orig_end(req, dispatch=dispatch)

    monkeypatch.setattr(coordinator, "_end_active_request", end_spy)

    r_a = _submit(coordinator, pw, ["a"])
    assert r_a.accepted
    assert loader.read_started.wait(2.0)
    r_b = _submit(coordinator, pw, ["b"])
    r_c = _submit(coordinator, pw, ["c"])
    assert r_b.accepted is True and r_b.status == "accepted"
    assert r_b.var_names == ("b",)
    assert r_c.accepted is True and r_c.status == "accepted"
    assert r_c.var_names == ("c",)
    assert submitted_jobs == [("a",)], "a 在途时 b 只能已登记排队，不能提前派发"
    assert coordinator.pending_count() == 3
    assert coordinator.is_pending(pw, "b") and coordinator.is_pending(pw, "c")
    assert list(pw.curves) == []

    gate.set()
    assert wait_until(
        lambda: coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        3.0,
    ), "b 被拒后 c 必须被继续派发并完成"
    assert coordinator.wait_idle(1000)
    assert "a" in pw.curves
    assert "b" not in pw.curves
    assert "c" in pw.curves
    assert loader.read_calls == ["a", "c"]
    assert submitted_jobs == [("a",), ("b",), ("c",)]
    assert coordinator.pending_count() == 0
    assert coordinator._pending_items == {}
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    # 失败请求 b 的 _end_active_request 必须 dispatch=True（继续排空）
    b_end = [c for c in end_calls if c[1] == ("b",)]
    assert b_end == [(r_b.request_id, ("b",), True)]
    assert all(c[2] is True for c in end_calls), f"不得以 dispatch=False 留队: {end_calls}"


def test_synchronous_submit_job_false_returns_rejected_and_can_retry(
    coord_env, monkeypatch, silent_dialogs
):
    """无 active 时首次 submit_job False：本次 submit 同步返回 rejected_worker，
    pending/queue/active/inflight 零残留；worker 健康仍保留，恢复后重试成功。
    旧码：无条件 accepted True。
    """
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]})
    mw, pw, coordinator = coord_env(loader)
    reject = {"on": True}
    jobs = []
    end_calls = []
    orig_end = coordinator._end_active_request

    def end_spy(req, *, dispatch=True):
        end_calls.append((req.request_id, tuple(req.var_names), bool(dispatch)))
        return orig_end(req, dispatch=dispatch)

    monkeypatch.setattr(coordinator, "_end_active_request", end_spy)

    class _ToggleRejectWorker(PlotAddWorker):
        def submit_job(self, job):
            jobs.append(tuple(job.var_names))
            if reject["on"]:
                return False
            return super().submit_job(job)

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _ToggleRejectWorker)
    states = []
    coordinator.pending_changed.connect(lambda c, label: states.append((c, label)))

    out = coordinator.submit(pw, ["a"], loader=loader)
    assert out.accepted is False, "同步提交失败不得回报 accepted"
    assert out.status == "rejected_worker"
    assert out.pending_count == coordinator.pending_count() == 0
    assert out.var_names == ("a",)
    assert coordinator._pending_items == {}
    assert not coordinator._job_queue
    assert coordinator._active_request is None
    assert coordinator._inflight_job is None
    assert states == [(1, "a"), (0, "")], "曾登记后同步派发失败应清 pending 并发 0"
    assert jobs == [("a",)]
    assert loader.read_calls == []
    assert list(pw.curves) == []
    assert pw.window().undo_stack.undo_depth() == 0
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    worker = coordinator._worker
    assert worker is not None and worker.isRunning() is True
    assert worker.pending_job_count() == 0
    assert end_calls == [(out.request_id, ("a",), True)], (
        "同步 submit_job 失败收口后必须 dispatch=True（继续排空），不得留队/悬空"
    )

    reject["on"] = False
    out2 = coordinator.submit(pw, ["a"], loader=loader)
    assert out2.accepted is True and out2.status == "accepted"
    assert out2.var_names == ("a",)
    assert wait_until(lambda: "a" in pw.curves and coordinator.pending_count() == 0, 3.0)
    assert coordinator.wait_idle(1000)
    assert loader.read_calls == ["a"]
    assert jobs == [("a",), ("a",)], "不重投旧失败 job；重试是本次新提交"
    assert coordinator._worker is worker, "已有健康 worker 原样复用不重启"
    assert silent_dialogs["warning"] == []


def test_dispatch_worker_unavailable_cancels_active_and_all_queued_once(
    coord_env, monkeypatch, silent_dialogs
):
    """dispatch 预检 _ensure_worker 返回 None：当前 active 与所有已入队请求
    全部取消并各清一次 pending，队列清空、inflight None、不递归重试、不标 added。
    """
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]},
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    r_a = _submit(coordinator, pw, ["a"])
    assert r_a.accepted
    assert loader.read_started.wait(2.0)
    r_b = _submit(coordinator, pw, ["b"])
    r_c = _submit(coordinator, pw, ["c"])
    assert r_b.accepted and r_c.accepted
    queued = list(coordinator._job_queue)
    assert [tuple(r.var_names) for r in queued] == [("b",), ("c",)]
    assert coordinator.pending_count() == 3
    emit_states = []
    coordinator.pending_changed.connect(lambda c, label: emit_states.append((c, label)))
    ensure_calls = []

    def fail_ensure():
        ensure_calls.append(1)
        return None

    monkeypatch.setattr(coordinator, "_ensure_worker", fail_ensure)
    gate.set()
    assert wait_until(
        lambda: coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        3.0,
    )
    assert coordinator.wait_idle(1000)
    assert ensure_calls == [1], "一次失败只尝试一次，不递归重试启动"
    assert "a" in pw.curves
    assert "b" not in pw.curves and "c" not in pw.curves
    assert loader.read_calls == ["a"], "被取消的 b/c 不得读盘"
    assert coordinator._pending_items == {}
    assert coordinator._worker is not None and coordinator._worker.isRunning() is True
    assert all(r.cancelled and r.cancel_event.is_set() for r in queued)
    assert all(r.cached_y_map == {} for r in queued)
    assert emit_states == [(2, "b"), (1, "c"), (0, "")], "每个被取消请求各清一次"
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    assert pw.window().undo_stack.undo_depth() == 0


# ---------------------------------------------------------------------------
# R8F-P2-02：按实际成功发增量事件，量词按真实新增数
# ---------------------------------------------------------------------------


def test_partial_dedupe_new_success_emits_curves_changed_after_finalize(
    coord_env, silent_dialogs
):
    """预占一条曲线，a gate 在途后批量 [a,b] 只新排 b：
    旧码 len(req.var_names)==1 不进 emit 判据 → b 真入 curves 却零事件；
    新码在 finish 之后 emit 一次，事件时刻快照已完整含 a/b。
    """
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 0.1],
        {
            "dup": [9.0, 10.0],
            "a": [1.0, 2.0],
            "b": [3.0, 4.0],
        },
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    assert pw.plot_variable("dup") is True
    assert list(pw.curves) == ["dup"]
    loader.read_calls.clear()
    events = []
    pw.curves_changed.connect(
        lambda: events.append((frozenset(pw.curves), pw._batch_adding))
    )

    r1 = _submit(coordinator, pw, ["a"])
    assert r1.accepted is True
    assert loader.read_started.wait(2.0)
    r2 = _submit(coordinator, pw, ["a", "b"])
    assert r2.accepted is True and r2.status == "accepted"
    assert r2.var_names == ("b",), "a 已 pending，本次只新登记 b"
    assert r2.pending_count == 2
    assert events == [], "未释放 gate 前无成功事件"
    assert "b" not in pw.curves and "a" not in pw.curves

    gate.set()
    assert wait_until(
        lambda: "b" in pw.curves
        and coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        5.0,
    )
    assert coordinator.wait_idle(3000)
    assert set(pw.curves) == {"dup", "a", "b"}
    assert loader.read_calls == ["a", "b"]
    assert coordinator.pending_count() == 0
    b_events = [(snap, adding) for snap, adding in events if "b" in snap]
    assert len(b_events) == 1, (
        "本次请求真实新增 b 必须恰伴随一次完整 curves_changed；"
        f"实际 events={[sorted(s) for s, _ in events]}"
    )
    assert b_events[0][0] == frozenset({"dup", "a", "b"}), "事件快照应已含 a/b 与既有曲线"
    assert b_events[0][1] is False, "emit 在 finish 之后、_batch_adding 已恢复"
    assert silent_dialogs["warning"] == [] and silent_dialogs["information"] == []
    assert mw.layout_manager.refresh_calls == 2


def test_partial_dedupe_failed_or_duplicate_b_emits_no_new_success_event(
    coord_env, silent_dialogs
):
    """b 为全 NaN 失败 / 已存在重复：不得为其新增成功 emit，也不得误判已添加。"""
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 0.1],
        {
            "dup": [9.0, 10.0],
            "a": [1.0, 2.0],
            "bad": [np.nan, np.nan],
            "b": [3.0, 4.0],
        },
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)
    assert pw.plot_variable("dup") is True
    events = []
    pw.curves_changed.connect(lambda: events.append(frozenset(pw.curves)))
    silent_dialogs["information"].clear()

    # 场景 1：a 在途，批量 [a,bad] 只新排 bad（失败）；a 原请求成功
    assert _submit(coordinator, pw, ["a"]).accepted is True
    assert loader.read_started.wait(2.0)
    r_bad = _submit(coordinator, pw, ["a", "bad"])
    assert r_bad.accepted is True and r_bad.var_names == ("bad",)
    gate.set()
    assert wait_until(
        lambda: "a" in pw.curves
        and coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        5.0,
    )
    assert coordinator.wait_idle(3000)
    assert set(pw.curves) == {"dup", "a"}
    bad_events = [snap for snap in events if "bad" in snap or "b" in snap]
    assert bad_events == [], "失败项不得触发新增成功事件"
    assert all("a" in snap for snap in events if snap != frozenset({"dup"}))
    assert silent_dialogs["info" + "rmation"] == [
        ("提示", "以下变量没有有效数据:\nbad")
    ]

    # 场景 2：全新协调器/plot，重复项 dup + b? 用已完成 a 的图再批量 [b,dup]，
    # dup 已存在 → 仅 b 成功，正常一次事件；反过来 [dup,bad] 无成功 → 零事件。
    loader2 = _AsyncFakeLoader(
        [0.0, 0.1],
        {"dup": [9.0, 10.0], "bad": [np.nan, np.nan], "bad2": [np.nan, np.nan]},
    )
    mw2, pw2, coordinator2 = coord_env(loader2)
    assert pw2.plot_variable("dup") is True
    loader2.read_calls.clear()
    events2 = []
    pw2.curves_changed.connect(lambda: events2.append(frozenset(pw2.curves)))
    silent_dialogs["information"].clear()
    r = _submit(coordinator2, pw2, ["dup", "bad", "bad2"])
    assert r.accepted is True
    assert wait_until(
        lambda: coordinator2.pending_count() == 0
        and coordinator2._active_request is None
        and not coordinator2._job_queue,
        5.0,
    )
    assert coordinator2.wait_idle(3000)
    assert set(pw2.curves) == {"dup"}
    assert events2 == [], "全部失败/重复、零真实新增不得 emit"
    assert len(silent_dialogs["information"]) == 1
    title, text = silent_dialogs["information"][0]
    assert title == "提示"
    assert "以下变量没有有效数据:\nbad\nbad2" in text
    assert "以下变量已在绘图中:\ndup" in text
    assert loader2.read_calls == ["bad", "bad2"]
    assert pw2.curves["dup"].curve is not None
    assert pw2.window().undo_stack.undo_depth() == 0


def test_multi_success_batch_emits_and_finalizes_once_at_last_chunk(
    coord_env, monkeypatch, silent_dialogs
):
    """预算拆两块全成功：只在末块一次 emit、一次 finalize，announce batch=True，
    两个枚举通道用复数汇总文案；无 invalid/duplicate 不弹反馈、签名不变。
    """
    x = [0.0, 0.1, 0.2]
    loader = _AsyncFakeLoader(
        x,
        {
            "e1": np.array([0, 1, 0], dtype=np.uint8),
            "e2": np.array([1, 0, 1], dtype=np.uint8),
        },
        enum_maps={"e1": {0: "关", 1: "开"}, "e2": {0: "关", 1: "开"}},
        sample_counts={"e1": 10, "e2": 10},
        groups={"e1": 0, "e2": 0},
    )
    assert loader.get_metadata("e1").is_enum is True
    monkeypatch.setattr(config_module, "MAX_BATCH_PREPARED_BYTES", 250)
    mw, pw, coordinator = coord_env(loader)
    assert coordinator._split_batch_into_chunks(loader, ["e1", "e2"]) == [
        ("e1",),
        ("e2",),
    ], "前提：预算 250 必须拆两块（同组成本 240→320）"
    statuses = []
    host = pw.window()
    host._show_status_message = statuses.append
    mcm = pw._multi_curve_manager
    announce_calls = []
    orig_announce = mcm._announce_auto_step

    def announce_spy(var_names, *, batch=False):
        announce_calls.append((list(var_names), batch))
        return orig_announce(var_names, batch=batch)

    mcm._announce_auto_step = announce_spy
    feedback_calls = []
    orig_feedback = mcm._show_batch_feedback
    feedback_sig = inspect.signature(orig_feedback)
    assert list(feedback_sig.parameters) == [
        "invalid_vars",
        "duplicate_vars",
        "replacement",
        "success_count",
    ], "_show_batch_feedback 不得新增 batch 参数"

    def feedback_spy(invalid_vars, duplicate_vars, *, replacement=False, success_count=0):
        feedback_calls.append(
            (list(invalid_vars), list(duplicate_vars), replacement, success_count)
        )
        return orig_feedback(
            invalid_vars,
            duplicate_vars,
            replacement=replacement,
            success_count=success_count,
        )

    mcm._show_batch_feedback = feedback_spy
    finalize_calls = []
    orig_finalize = mcm._finalize_batch_add

    def finalize_spy(*args, **kwargs):
        finalize_calls.append((len(pw.curves), args, kwargs))
        return orig_finalize(*args, **kwargs)

    mcm._finalize_batch_add = finalize_spy
    finish_calls = []
    orig_finish = mcm._finish_prepared_batch

    def finish_spy(*args, **kwargs):
        finish_calls.append((list(args[0]), list(args[1]), list(args[2]), dict(kwargs)))
        return orig_finish(*args, **kwargs)

    mcm._finish_prepared_batch = finish_spy
    add_calls = []
    orig_add = mcm._add_prepared_variables

    def add_spy(items, invalid, dup, **kwargs):
        out = orig_add(items, invalid, dup, **kwargs)
        add_calls.append(
            (
                [i.var_name for i in items],
                [i.var_name for i in items if i.var_name in pw.curves],
                bool(out),
                kwargs.get("finalize"),
                len(events),
            )
        )
        return out

    mcm._add_prepared_variables = add_spy
    events = []
    pw.curves_changed.connect(
        lambda: events.append((frozenset(pw.curves), pw._batch_adding))
    )

    out = _submit(coordinator, pw, ["e1", "e2"])
    assert out.accepted is True and out.var_names == ("e1", "e2")
    # loader 无 gate，两块按 pull/ack 依次完成，用事件泵等待
    assert wait_until(
        lambda: set(pw.curves) == {"e1", "e2"}
        and coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        5.0,
    )
    assert coordinator.wait_idle(3000)
    assert len(add_calls) == 2, f"应拆两块，实际 {add_calls}"
    assert [c[0] for c in add_calls] == [["e1"], ["e2"]]
    assert all(c[3] is False for c in add_calls), "分块提交 finalize=False"
    assert [c[4] for c in add_calls] == [0, 0], "前块/末块 _add_prepared_variables 都不 emit"
    assert len(events) == 1, f"多块全成功只允许末块后一次 emit: {events}"
    assert events[0][0] == frozenset({"e1", "e2"})
    assert events[0][1] is False
    assert len(finalize_calls) == 1, f"只允许一次 finalize: {finalize_calls}"
    assert finalize_calls[0][0] == 2, "finalize 在两条新曲线都已应用后执行"
    assert len(finish_calls) == 1
    assert finish_calls[0][0] == ["e1", "e2"]
    assert finish_calls[0][1] == [] and finish_calls[0][2] == []
    assert finish_calls[0][3] == {"batch": True}
    assert announce_calls == [(["e1", "e2"], True)], "两条实际成功用批量汇总"
    assert statuses == ["2 个枚举通道已用阶梯显示（枚举无中间态）"]
    assert feedback_calls == [([], [], False, 2)], "无 invalid/duplicate 不弹反馈"
    assert silent_dialogs["information"] == []
    assert pw._batch_adding is False
    assert loader.read_calls == ["e1", "e2"]
    assert mw.layout_manager.refresh_calls == 1


def test_single_actual_success_in_batch_announces_single_with_feedback(
    coord_env, silent_dialogs
):
    """原始多项批（is_batch 路由保持）但实际仅 1 条成功（另 1 重复 + 1 无效）：
    announce 用单条“通道 e1 为枚举量…”文案（batch=False）；反馈措辞/计数按
    真实 invalid/duplicate/成功数；emit 一次且事件在 finish 后。
    """
    loader = _AsyncFakeLoader(
        [0.0, 0.1],
        {
            "dup": np.array([1, 0], dtype=np.uint8),
            "e1": np.array([0, 1], dtype=np.uint8),
            "bad": [np.nan, np.nan],
        },
        enum_maps={"dup": {0: "关", 1: "开"}, "e1": {0: "关", 1: "开"}},
    )
    mw, pw, coordinator = coord_env(loader)
    assert pw.plot_variable("dup") is True
    assert pw.curves["dup"].draw_mode == "step-post"
    host = pw.window()
    statuses = []
    host._show_status_message = statuses.append
    mcm = pw._multi_curve_manager
    announce_calls = []
    orig_announce = mcm._announce_auto_step

    def announce_spy(var_names, *, batch=False):
        announce_calls.append((list(var_names), batch))
        return orig_announce(var_names, batch=batch)

    mcm._announce_auto_step = announce_spy
    feedback_calls = []
    orig_feedback = mcm._show_batch_feedback

    def feedback_spy(invalid_vars, duplicate_vars, **kwargs):
        assert set(kwargs) <= {"replacement", "success_count"}, kwargs
        feedback_calls.append(
            (
                list(invalid_vars),
                list(duplicate_vars),
                kwargs.get("replacement", False),
                kwargs.get("success_count"),
            )
        )
        return orig_feedback(invalid_vars, duplicate_vars, **kwargs)

    mcm._show_batch_feedback = feedback_spy
    finish_calls = []
    orig_finish = mcm._finish_prepared_batch

    def finish_spy(*args, **kwargs):
        finish_calls.append((list(args[0]), list(args[1]), list(args[2]), dict(kwargs)))
        return orig_finish(*args, **kwargs)

    mcm._finish_prepared_batch = finish_spy
    events = []
    pw.curves_changed.connect(
        lambda: events.append((frozenset(pw.curves), pw._batch_adding))
    )
    statuses.clear()
    silent_dialogs["information"].clear()

    out = _submit(coordinator, pw, ["e1", "dup", "bad"])
    assert out.accepted is True and out.var_names == ("e1", "dup", "bad")
    assert wait_until(
        lambda: coordinator.pending_count() == 0
        and coordinator._active_request is None
        and coordinator._inflight_job is None
        and not coordinator._job_queue,
        5.0,
    )
    assert coordinator.wait_idle(3000)
    assert set(pw.curves) == {"dup", "e1"}
    assert len(events) == 1
    assert events[0][0] == frozenset({"dup", "e1"}) and events[0][1] is False
    assert len(finish_calls) == 1
    assert finish_calls[0][0] == ["e1"], "success_vars 仅真实新增，不含重复/无效"
    assert finish_calls[0][1] == ["bad"] and finish_calls[0][2] == ["dup"]
    assert finish_calls[0][3] == {"batch": False}, "仅 1 条实际成功应为单条量词"
    assert announce_calls == [(["e1"], False)]
    assert statuses == ["通道 e1 为枚举量，已用阶梯显示（枚举无中间态）"]
    assert len(silent_dialogs["information"]) == 1
    title, text = silent_dialogs["information"][0]
    assert title == "提示"
    assert text == (
        "以下变量没有有效数据:\nbad\n\n以下变量已在绘图中:\ndup"
    ), f"反馈措辞必须保留且不含成功公告文：{text!r}"
    assert feedback_calls == [(["bad"], ["dup"], False, 1)]
    assert silent_dialogs["warning"] == []
    assert mw.layout_manager.refresh_calls == 1
    assert pw.window().undo_stack.undo_depth() == 0


# ---------------------------------------------------------------------------
# 批次二异步管线加固：B-6（worker 运行期死亡）/ B-5（提交重入）/ R8F-P2-05（reload 闸门）
# ---------------------------------------------------------------------------


def test_worker_runtime_death_clears_pending_and_allows_recovery(
    coord_env, monkeypatch, silent_dialogs
):
    """B-6：worker 在执行 job 时不发射结果直接退出，pending/inflight 清空且可恢复。"""
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0], "b": [3.0, 4.0]})
    mw, pw, coordinator = coord_env(loader)
    real_worker_cls = coord_mod.PlotAddWorker

    class _DyingWorker(real_worker_cls):
        def _run_job(self, _job):
            self.request_stop()

    monkeypatch.setattr(coord_mod, "PlotAddWorker", _DyingWorker)
    out_a = _submit(coordinator, pw, ["a"])
    assert out_a.accepted is True
    assert wait_until(
        lambda: coordinator._worker is None
        and coordinator.pending_count() == 0
        and coordinator._inflight_job is None
        and coordinator._active_request is None,
        3.0,
    )
    assert "a" not in pw.curves

    monkeypatch.setattr(coord_mod, "PlotAddWorker", real_worker_cls)
    out_b = _submit(coordinator, pw, ["b"])
    assert out_b.accepted is True
    assert coordinator.wait_idle(5000)
    assert "b" in pw.curves
    assert silent_dialogs["warning"] == []


def test_dead_cached_worker_rebuilt_before_finished_signal_arrives(
    coord_env, silent_dialogs
):
    """B-6：缓存 worker 已退出但 queued finished 尚未送达时，submit 立即重建新线程。"""
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]})
    mw, pw, coordinator = coord_env(loader)
    dead_worker = coordinator._ensure_worker()
    assert dead_worker is not None and dead_worker.isRunning()
    dead_worker.request_stop()
    assert dead_worker.wait(2000)
    assert not dead_worker.isRunning()
    assert coordinator._worker is dead_worker

    out = _submit(coordinator, pw, ["a"])
    assert out.accepted is True
    assert coordinator._worker is not None and coordinator._worker is not dead_worker
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves
    assert silent_dialogs["warning"] == []


def test_commit_reentrancy_does_not_redispatch_same_chunk(
    coord_env, monkeypatch, silent_dialogs
):
    """B-5：提交期间（如模态框嵌套事件循环）重入 submit 不得重复派发同一 chunk。"""
    monkeypatch.setattr(config_module, "MAX_BATCH_PREPARED_BYTES", 1)
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]},
    )
    mw, pw, coordinator = coord_env(loader)
    orig_commit_chunk = coordinator._commit_chunk
    reentered = False

    def spy_commit_chunk(req, plot, result, chunk_names, is_last):
        nonlocal reentered
        if not reentered and chunk_names == ("a",):
            reentered = True
            assert coordinator._committing is True
            re_out = _submit(coordinator, pw, ["c"])
            assert re_out.accepted is True
            assert coordinator._inflight_job is None, "提交重入期间不得立即派发新 job"
        return orig_commit_chunk(req, plot, result, chunk_names, is_last)

    monkeypatch.setattr(coordinator, "_commit_chunk", spy_commit_chunk)
    out = _submit(coordinator, pw, ["a", "b"])
    assert out.accepted is True
    assert coordinator.wait_idle(5000)
    assert reentered is True
    assert loader.read_calls == ["a", "b", "c"], "不得重复读取 chunk 0"
    assert set(pw.curves) == {"a", "b", "c"}
    assert coordinator._committing is False


def test_submit_and_commit_gated_while_loading_new_data(coord_env, silent_dialogs):
    """R8F-P2-05：reload 期间 submit 拒绝且不回退同步；在途结果到期被视为过期丢弃。"""
    gate = threading.Event()
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0], "b": [3.0, 4.0]}, gate=gate)
    mw, pw, coordinator = coord_env(loader)

    # 1. submit 闸门
    mw._is_loading_new_data = True
    rejected = _submit(coordinator, pw, ["a"])
    assert rejected.accepted is False and rejected.status == "rejected_stale"
    assert coordinator.pending_count() == 0
    assert loader.read_calls == []

    # 2. 在途结果到达时进入 reload：必须丢弃且清 pending
    mw._is_loading_new_data = False
    out = _submit(coordinator, pw, ["b"])
    assert out.accepted is True
    assert loader.read_started.wait(2.0)
    mw._is_loading_new_data = True
    gate.set()
    assert coordinator.wait_idle(5000)
    assert "b" not in pw.curves
    assert coordinator.pending_count() == 0
    assert silent_dialogs["warning"] == []


# ---------------------------------------------------------------------------
# 批次二异步管线加固：R8F-P2-10 / R8F-P2-03 / R8F-P2-04
# ---------------------------------------------------------------------------


def test_add_and_finish_prepared_batch_preserves_outer_batch_adding(
    coord_env, monkeypatch
):
    """R8F-P2-10：嵌套调用 _add_prepared_variables / _finish_prepared_batch 保留外层 _batch_adding。"""
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0]})
    _mw, pw, _coordinator = coord_env(loader)
    mcm = pw._multi_curve_manager

    # 外层为 True：正常路径与异常路径均必须保留为 True
    pw._batch_adding = True
    mcm._add_prepared_variables([], [], [], finalize=False)
    assert pw._batch_adding is True
    mcm._finish_prepared_batch(["a"], [], [])
    assert pw._batch_adding is True

    def _boom(**_kwargs):
        raise RuntimeError("finalize boom")

    monkeypatch.setattr(mcm, "_finalize_batch_add", _boom)
    with pytest.raises(RuntimeError, match="finalize boom"):
        mcm._finish_prepared_batch(["a"], [], [])
    assert pw._batch_adding is True

    # 外层为 False：异常后仍恢复为 False
    pw._batch_adding = False
    with pytest.raises(RuntimeError, match="finalize boom"):
        mcm._finish_prepared_batch(["a"], [], [])
    assert pw._batch_adding is False


def test_async_commit_passes_scene_false_when_page_switched_away(
    coord_env, monkeypatch, silent_dialogs
):
    """R8F-P2-03：提交时已切到其它页 → 单条与批量收尾均传 scene=False；同页传 True。"""
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0],
        {"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]},
        gate=gate,
    )
    mw, pw, coordinator = coord_env(loader)

    class _FakePage:
        def __init__(self, plot_widgets):
            self.widget = QWidget()
            self.plot_widgets = plot_widgets
            self.epoch = 0

    page1 = _FakePage([SimpleNamespace(plot_widget=pw)])
    page2 = _FakePage([])
    mw.pages.extend([page1, page2])
    mw.current_page = page1

    single_scenes = []
    orig_single = pw.plot_variable_prepared

    def single_spy(prepared, **kwargs):
        single_scenes.append(kwargs.get("scene"))
        return orig_single(prepared, **kwargs)

    monkeypatch.setattr(pw, "plot_variable_prepared", single_spy)

    batch_scenes = []
    orig_finalize = pw._multi_curve_manager._finalize_batch_add

    def finalize_spy(**kwargs):
        batch_scenes.append(kwargs.get("scene", True))
        return orig_finalize(**kwargs)

    monkeypatch.setattr(pw._multi_curve_manager, "_finalize_batch_add", finalize_spy)

    # 1. 单条提交期间切页
    assert _submit(coordinator, pw, ["a"], page=page1, epoch=0).accepted is True
    assert loader.read_started.wait(2.0)
    mw.current_page = page2
    gate.set()
    assert coordinator.wait_idle(5000)
    assert single_scenes == [False]

    # 2. 批量提交期间仍在 page2（隐藏页）
    gate.clear()
    loader.read_started.clear()
    assert _submit(coordinator, pw, ["b", "c"], page=page1, epoch=0).accepted is True
    assert loader.read_started.wait(2.0)
    gate.set()
    assert coordinator.wait_idle(5000)
    assert batch_scenes == [False]

    # 3. 回到 active page：单条与批量均传 True
    mw.current_page = page1
    pw.curves.clear()
    assert _submit(coordinator, pw, ["a"], page=page1, epoch=0).accepted is True
    assert coordinator.wait_idle(5000)
    assert single_scenes[-1] is True
    assert _submit(coordinator, pw, ["b", "c"], page=page1, epoch=0).accepted is True
    assert coordinator.wait_idle(5000)
    assert batch_scenes[-1] is True
    page1.widget.deleteLater()
    page2.widget.deleteLater()


def test_chunked_batch_mid_failure_finalizes_prior_chunks_and_broadcasts(
    coord_env, monkeypatch, silent_dialogs
):
    """R8F-P2-04：分块批量中途异常时，已入图的前序块补收尾、发 curves_changed 并播报 warn。"""
    monkeypatch.setattr(config_module, "MAX_BATCH_PREPARED_BYTES", 1)
    loader = _AsyncFakeLoader([0.0, 1.0], {"a": [1.0, 2.0], "b": [3.0, 4.0]})
    mw, pw, coordinator = coord_env(loader)
    broadcasts = []
    mw._broadcast = lambda msg, level="info": broadcasts.append((msg, level))
    mcm = pw._multi_curve_manager

    orig_add = mcm._add_prepared_variables
    calls = {"n": 0}

    def flaky_add(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("chunk 2 failure")
        return orig_add(*args, **kwargs)

    monkeypatch.setattr(mcm, "_add_prepared_variables", flaky_add)

    finish_calls = []
    orig_finish = mcm._finish_prepared_batch

    def finish_spy(*args, **kwargs):
        finish_calls.append(list(args[0]))
        return orig_finish(*args, **kwargs)

    monkeypatch.setattr(mcm, "_finish_prepared_batch", finish_spy)

    emits = []
    pw.curves_changed.connect(lambda: emits.append(1))

    out = _submit(coordinator, pw, ["a", "b"])
    assert out.accepted is True
    assert coordinator.wait_idle(5000)
    assert "a" in pw.curves and "b" not in pw.curves
    assert finish_calls == [["a"]]
    assert emits == [1]
    assert len(broadcasts) == 1 and broadcasts[0][1] == "warn"
    assert coordinator.pending_count() == 0
