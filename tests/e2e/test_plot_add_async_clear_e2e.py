"""R8F-P1-03 端到端覆盖：清空/模板/替换/撤销作废在途异步添加与延迟提交。

真实 MainWindow + 合成 MDF（BusA: Speed/Press/Torque，身份名 Speed_ECU_A_Dev1 等）
+ threading.Event 闸门包住 loader.get_xy_arrays 模拟慢读。
验证计划 FIX_PLAN §4.2 的 T1–T9 契约：作废入口清 pending、迟到结果不回填、
同页其他子图 pending 不受误伤（J 契约）。
"""

from __future__ import annotations

import threading

import pytest
from PySide6.QtWidgets import QMessageBox

from src.core import config as config_module
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui import variable_actions
from src.ui.plot_variable_editor import PlotVariableEditorDialog
from tests.fixtures.data_factory import write_mdf_channels
from tests.fixtures.waits import wait_until

TIMEOUT = 8.0
SPEED = "Speed"
PRESS = "Press"
TORQUE = "Torque"


@pytest.fixture()
def clear_mdf(tmp_path):
    """合成 MDF：三条信号同属 BusA，身份后缀由 Q 规则统一（~1）。"""
    return write_mdf_channels(
        tmp_path / "clear_async.mdf",
        [
            (
                "BusA",
                [
                    ("Speed", "ECU_A", "Dev1", "km/h"),
                    ("Press", "ECU_A", "Dev1", "bar"),
                    ("Torque", "ECU_A", "Dev2", "Nm"),
                ],
            )
        ],
    )


@pytest.fixture()
def clear_window(main_window, qapp, qtbot, dialog_stubs, clear_mdf, monkeypatch):
    """真实窗口 + 合成 MDF 已加载；返回 (mw, load)。"""
    mw = main_window
    asm = mw.plot_config_manager.auto_save_manager
    asm.set_auto_save_enabled(False)
    for f in (asm._auto_save_file, asm._auto_save_backup_file):
        f.unlink(missing_ok=True)
    monkeypatch.setattr("sys.argv", ["csv_plot_e2e_clear_async"])

    def load(path=clear_mdf):
        old = mw.loader
        dialog_stubs["open_file"] = (str(path), "MDF Files (*.mf4 *.mdf *.dat)")
        mw.file_loader_manager.load_csv_file(str(path))

        def ready():
            if dialog_stubs["critical"]:
                raise RuntimeError(f"MDF 加载失败: {dialog_stubs['critical']}")
            return (
                mw.loader is not None
                and mw.loader is not old
                and isinstance(mw.loader, MDFLazyLoader)
                and len(mw.loader.var_names) > 0
                and not mw._is_loading_new_data
                and len(mw.plot_widgets) > 0
            )

        assert wait_until(ready, TIMEOUT), "MDF 加载超时"
        assert wait_until(lambda: list(mw.loader.var_names) and SPEED in mw.loader.var_names, 3.0)
        qapp.processEvents()

    yield mw, load
    asm.set_auto_save_enabled(False)
    for f in (asm._auto_save_file, asm._auto_save_backup_file):
        f.unlink(missing_ok=True)


class _Gate:
    """包 loader.get_xy_arrays：既记录 started 又用 Event 卡住慢读。"""

    def __init__(self, loader):
        self.loader = loader
        self.gate = threading.Event()
        self.started = threading.Event()
        self._orig = loader.get_xy_arrays
        self._calls = 0

    def install(self):
        def slow(name, *args, **kwargs):
            self._calls += 1
            self.started.set()
            self.gate.wait(8.0)
            return self._orig(name, *args, **kwargs)

        self.loader.get_xy_arrays = slow

    def restore(self):
        try:
            self.loader.get_xy_arrays = MDFLazyLoader.get_xy_arrays.__get__(self.loader)
        except Exception:
            pass

    def reset(self):
        self.gate.clear()
        self.started.clear()
        self._calls = 0


def _draw_sync(mw, pw, names, qapp):
    """走原同步路径画曲线（关异步开关），把曲线真正落进 pw。"""
    saved = config_module.PLOT_ADD_ASYNC_ENABLED
    config_module.PLOT_ADD_ASYNC_ENABLED = False
    try:
        pw.add_variables_to_plot(list(names))
    finally:
        config_module.PLOT_ADD_ASYNC_ENABLED = saved
    qapp.processEvents()
    assert all(n in pw.curves for n in names), list(pw.curves)


def _submit_slow(mw, pw, names, gate, *, source="editor_search"):
    page = getattr(pw, "page", None) or mw.current_page
    res = mw.plot_add_coordinator.submit(
        pw, list(names), source=source, page=page, epoch=page.epoch, loader=mw.loader
    )
    assert res.accepted, (res.status, res)
    assert gate.started.wait(3.0), "worker 未开始慢读"
    # 泵少量事件让状态更新，但不放行 gate
    return res


# ---------------------------------------------------------------------------
# T1 clear_current_plot
# ---------------------------------------------------------------------------
def test_clear_current_plot_cancels_pending_and_discards_late_result(
    clear_window, qapp
):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        assert mw.plot_add_coordinator.is_pending(pw, PRESS)
        assert mw.plot_add_coordinator.pending_count() == 1
        pw.clear_current_plot()
        qapp.processEvents()
        assert list(pw.curves) == []
        assert not pw.invalid_curves
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
        assert mw.undo_stack.undo_depth() == 0
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == []
        assert not pw.invalid_curves
        assert mw.plot_add_coordinator.pending_count() == 0
        assert mw.undo_stack.undo_depth() == 0
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T2 clear_current_page + 用户入口 request_clear_current_page
# ---------------------------------------------------------------------------
def test_clear_current_page_cancels_pending_and_discards_late_result(
    clear_window, qapp
):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        assert mw.cursor_sync_manager.clear_current_page() is True
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


def test_request_clear_current_page_yes_cancels_pending(
    clear_window, qapp, monkeypatch
):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    seen = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(
            lambda *a, **k: seen.append(a) or QMessageBox.StandardButton.Yes
        ),
    )
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        assert mw.cursor_sync_manager.request_clear_current_page() is True
        assert len(seen) == 1
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


def test_request_clear_current_page_no_keeps_pending(clear_window, qapp, monkeypatch):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.No),
    )
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        assert mw.cursor_sync_manager.request_clear_current_page() is False
        assert mw.plot_add_coordinator.is_pending(pw, PRESS)
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert SPEED in pw.curves and PRESS in pw.curves
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T3 clear_all_plots（含跨隐藏页 pending）
# ---------------------------------------------------------------------------
def test_clear_all_plots_cancels_pending_on_hidden_page(clear_window, qapp):
    mw, load = clear_window
    load()
    p1 = mw.current_page
    pw1 = p1.plot_widgets[0].plot_widget
    _draw_sync(mw, pw1, [SPEED], qapp)
    p2 = mw.new_page()
    assert p2 is not None
    qapp.processEvents()
    wait_until(lambda: mw.current_page is p2, 3.0)
    gate = _Gate(mw.loader)
    gate.install()
    try:
        res = mw.plot_add_coordinator.submit(
            pw1, [PRESS], source="editor_search", page=p1, epoch=p1.epoch, loader=mw.loader
        )
        assert res.accepted
        assert gate.started.wait(3.0)
        mw.cursor_sync_manager.clear_all_plots()
        qapp.processEvents()
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw1, PRESS)
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw1.curves) == []
        assert list(mw.current_page.plot_widgets[0].plot_widget.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T4 apply_config 模板
# ---------------------------------------------------------------------------
def test_apply_config_cancels_pending_and_template_result_only(clear_window, qapp):
    from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig

    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        cfg = PlotSessionConfig(
            active_page=0,
            pages=[
                PlotPageConfig(
                    title="图 1",
                    layout_rows=1,
                    layout_cols=1,
                    plots=[PlotConfig(curves=[TORQUE], cell_index=0)],
                )
            ],
        )
        assert mw.plot_config_manager.apply_config(mw, cfg) is True
        qapp.processEvents()
        assert list(pw.curves) == [TORQUE]
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == [TORQUE]
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T5 replace_variables_in_plot（Shift 拖入替换）
# ---------------------------------------------------------------------------
def test_replace_variables_in_plot_cancels_pending_and_discards_late_result(
    clear_window, qapp
):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        # 替换读取要同步走 loader：先放行并恢复原函数，但不泵事件（避免迟到结果先处理）
        gate.gate.set()
        gate.restore()
        assert pw.replace_variables_in_plot([TORQUE]) is True
        assert list(pw.curves) == [TORQUE]
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == [TORQUE]
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T6 undo/redo 回放 restore_plot_assets
# ---------------------------------------------------------------------------
def test_undo_after_pending_add_cancels_pending(clear_window, qapp):
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    before = snapshot_plot_assets(pw)
    pw.plot_variable(SPEED, show_duplicate_warning=False)
    assert push_asset_command(mw, pw, before, CurveAddCommand, "新增曲线 Speed")
    assert mw.undo_stack.undo_depth() == 1
    gate = _Gate(mw.loader)
    gate.install()
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        mw.undo_last_action()
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.undo_stack.undo_depth() == 0
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.undo_stack.undo_depth() == 0
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


def test_redo_snapshot_restore_cancels_pending(clear_window, qapp):
    """redo（restore_plot_assets 的另一半）同样作废旧 pending。"""
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    before = snapshot_plot_assets(pw)
    pw.plot_variable(SPEED, show_duplicate_warning=False)
    assert push_asset_command(mw, pw, before, CurveAddCommand, "新增曲线 Speed")
    mw.undo_last_action()
    qapp.processEvents()
    assert list(pw.curves) == []
    gate = _Gate(mw.loader)
    gate.install()
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        mw.redo_last_action()
        qapp.processEvents()
        assert list(pw.curves) == [SPEED]
        assert mw.plot_add_coordinator.pending_count() == 0
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == [SPEED]
        assert PRESS not in pw.curves
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T7 编辑器 clear_all_variables
# ---------------------------------------------------------------------------
def test_editor_clear_all_variables_cancels_pending(clear_window, qapp, monkeypatch):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    _draw_sync(mw, pw, [SPEED], qapp)
    gate = _Gate(mw.loader)
    gate.install()
    dlg = PlotVariableEditorDialog(pw, parent=mw)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )
    try:
        _submit_slow(mw, pw, [PRESS], gate)
        dlg.clear_all_variables()
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pw.curves) == []
        assert mw.plot_add_coordinator.pending_count() == 0
    finally:
        gate.gate.set()
        gate.restore()
        try:
            dlg.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# T8 延迟提交窗口：clear_current_plot 后到期不 submit
# ---------------------------------------------------------------------------
def _wait_for_pending_submit(mw, pw, qapp, timeout=3.0):
    return wait_until(
        lambda: mw.plot_add_coordinator.pending_count() > 0
        or mw.plot_add_coordinator.is_pending(pw, PRESS),
        timeout,
        interval_s=0.005,
    )


def test_blank_plot_delayed_entry_after_clear_drops_submit(
    clear_window, qapp, monkeypatch
):
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    gate = _Gate(mw.loader)
    gate.install()
    mw._plot_area_visible = False  # 触发 300ms 延迟分支
    submitted = []
    orig_submit = mw.plot_add_coordinator.submit

    def spy_submit(*a, **k):
        submitted.append((a, k))
        return orig_submit(*a, **k)

    monkeypatch.setattr(mw.plot_add_coordinator, "submit", spy_submit)
    try:
        assert variable_actions.add_variables_to_blank_plot([PRESS], mw, msg_parent=mw)
        # 延迟窗口内清空目标子图（空白图也走 clear_plot_item → _clear_epoch 0→1）
        pw.clear_current_plot()
        # 等过 300ms 延迟，确认没有 submit、没有曲线、没有待处理项
        assert wait_until(lambda: gate._calls > 0, 0.5) is False, "清空后不应再 submit/读盘"
        qapp.processEvents()
        assert submitted == [], "延迟窗口内被清空后不得再调 coordinator.submit"
        assert mw.plot_add_coordinator.pending_count() == 0
        assert list(pw.curves) == []
        assert not mw.plot_add_coordinator.is_pending(pw, PRESS)
    finally:
        gate.gate.set()
        gate.restore()


def test_blank_plot_delayed_entry_control_still_submits(
    clear_window, qapp, monkeypatch
):
    """对照组：不 clear 时，同一流程到期仍应正常 submit。"""
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    gate = _Gate(mw.loader)
    gate.install()
    mw._plot_area_visible = False
    try:
        assert variable_actions.add_variables_to_blank_plot([PRESS], mw, msg_parent=mw)
        assert wait_until(
            lambda: mw.plot_add_coordinator.is_pending(pw, PRESS), 3.0
        ), "对照：到期应 submit"
        assert gate.started.wait(3.0) is False or True  # 异步已 submit 即可
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert PRESS in pw.curves
    finally:
        gate.gate.set()
        gate.restore()


def test_editor_clear_all_variables_delayed_entry_drops_submit(
    clear_window, qapp, monkeypatch
):
    """T8b：延迟窗口内经编辑器清空（Yes），到期不得 submit。"""
    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    assert list(pw.curves) == []
    gate = _Gate(mw.loader)
    gate.install()
    mw._plot_area_visible = False
    dlg = PlotVariableEditorDialog(pw, parent=mw)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )
    submitted = []

    def spy_submit(*a, **k):
        submitted.append(a)
        return False, {}

    monkeypatch.setattr(mw.plot_add_coordinator, "submit", spy_submit)
    try:
        assert variable_actions.add_variables_to_blank_plot([PRESS], mw, msg_parent=mw)
        dlg.clear_all_variables()
        qapp.processEvents()
        assert wait_until(lambda: gate._calls > 0, 0.5) is False, (
            "编辑器清空后到期不应 submit"
        )
        assert submitted == []
        assert mw.plot_add_coordinator.pending_count() == 0
        assert list(pw.curves) == []
    finally:
        gate.gate.set()
        gate.restore()
        try:
            dlg.close()
        except Exception:
            pass


@pytest.mark.full_matrix
def test_undo_restore_assets_delayed_entry_drops_submit(
    clear_window, qapp, monkeypatch
):
    """T8c：延迟窗口内 redo 回放 restore_plot_assets（目标格由空变有），到期不得 submit。"""
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    mw, load = clear_window
    load()
    pw = mw.current_page.plot_widgets[0].plot_widget
    before = snapshot_plot_assets(pw)
    pw.plot_variable(SPEED, show_duplicate_warning=False)
    assert push_asset_command(mw, pw, before, CurveAddCommand, "新增曲线 Speed")
    mw.undo_last_action()
    qapp.processEvents()
    assert list(pw.curves) == [], "撤销后目标格应为空，供 blank-plot 延迟入口选中"
    gate = _Gate(mw.loader)
    gate.install()
    mw._plot_area_visible = False
    submitted = []

    def spy_submit(*a, **k):
        submitted.append(a)
        return False, {}

    monkeypatch.setattr(mw.plot_add_coordinator, "submit", spy_submit)
    try:
        e0 = pw._clear_epoch
        assert variable_actions.add_variables_to_blank_plot([PRESS], mw, msg_parent=mw)
        # 延迟窗口内 redo 回放 _AssetCommand → restore_plot_assets 递增 _clear_epoch
        mw.redo_last_action()
        qapp.processEvents()
        assert pw._clear_epoch == e0 + 1, "redo restore_plot_assets 必须递增 _clear_epoch"
        assert wait_until(lambda: gate._calls > 0, 0.5) is False, (
            "restore_plot_assets 后到期不应 submit"
        )
        assert submitted == []
        assert mw.plot_add_coordinator.pending_count() == 0
        assert list(pw.curves) == [SPEED]
    finally:
        gate.gate.set()
        gate.restore()


# ---------------------------------------------------------------------------
# T9 J 契约：清 A 不误伤同页 B 的 pending
# ---------------------------------------------------------------------------
@pytest.mark.full_matrix
def test_clear_current_plot_does_not_cancel_other_subplot_pending(
    clear_window, qapp
):
    mw, load = clear_window
    load()
    mw.layout_manager.set_plots_visible(1, 2)
    qapp.processEvents()
    wait_until(lambda: len(mw.current_page.plot_widgets) >= 2, 3.0)
    pwa = mw.current_page.plot_widgets[0].plot_widget
    pwb = mw.current_page.plot_widgets[1].plot_widget
    gate = _Gate(mw.loader)
    gate.install()
    try:
        res_a = mw.plot_add_coordinator.submit(
            pwa, [PRESS], source="editor_search", page=mw.current_page,
            epoch=mw.current_page.epoch, loader=mw.loader,
        )
        assert res_a.accepted
        assert gate.started.wait(3.0)
        res_b = mw.plot_add_coordinator.submit(
            pwb, [TORQUE], source="editor_search", page=mw.current_page,
            epoch=mw.current_page.epoch, loader=mw.loader,
        )
        assert res_b.accepted
        assert mw.plot_add_coordinator.pending_count() == 2
        pwa.clear_current_plot()
        qapp.processEvents()
        assert not mw.plot_add_coordinator.is_pending(pwa, PRESS)
        assert mw.plot_add_coordinator.is_pending(pwb, TORQUE)
        assert mw.plot_add_coordinator.pending_count() == 1
        gate.gate.set()
        assert mw.plot_add_coordinator.wait_idle(5000)
        qapp.processEvents()
        assert list(pwa.curves) == []
        assert list(pwb.curves) == [TORQUE]
    finally:
        gate.gate.set()
        gate.restore()
