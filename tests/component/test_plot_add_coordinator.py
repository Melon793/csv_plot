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

import threading
import time
import weakref
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QMessageBox, QWidget

from src.core import config as config_module
from src.ui import plot_add_coordinator as coord_mod
from src.ui import undo_commands
from src.ui.plot_add_coordinator import PlotAddCoordinator
from src.ui.widgets import plot_data_manager as pdm_module
from tests.fixtures.waits import wait_until


class _FakeLayoutManager:
    def __init__(self):
        self.refresh_calls = 0

    def request_mark_stats_refresh(self, *_a, **_k):
        self.refresh_calls += 1


class _FakeMainWindow:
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
    original = pdm_module._evaluate_float32_safety

    def spy(values):
        safety_calls.append(1)
        return original(values)

    monkeypatch.setattr(pdm_module, "_evaluate_float32_safety", spy)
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
    monkeypatch_valid = lambda name: (False, "变量 ok 不存在")
    pw2._validate_plot_data = monkeypatch_valid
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
    real_push = undo_commands.push_asset_command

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
    coordinator.pending_changed.connect(lambda c, l: states.append((c, l)))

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
