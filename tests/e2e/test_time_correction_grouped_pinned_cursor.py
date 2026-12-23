"""R8F-P1-02 端到端：时间修正后 pinned 游标在 MDF/BLF（秒制 original_index）下的重映射。

真实 MainWindow + 真实 loader + 合成夹具：
- MDF（write_mdf_channels，t = 0..0.1*(n-1) 秒，datalength=n 是采样点数而非秒）；
- BLF（write_blf_pair，buses=(0,)，走 CAN 数据库选择/未匹配对话框替身）；
- CSV / Excel（1 基行号索引，保留 [1, datalength] 钳制语义）。

修复前的错误：_realign_pinned_cursor_after_time_correction 把 index_pos
一律当 1 基行号钳到 [1, datalength]，对秒制 index 会把 x 钳到 1000 再被
vline bounds 钳到 0.7*n 等错误位置。契约见 FIX_PLAN.md §4.2（T1–T14）。
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QDialog

from src.core.config import is_grouped_loader
from src.ui.dialogs.can_db_selector import CanDatabaseSelectorDialog
from src.ui.dialogs.can_unmatched_dialog import CanUnmatchedDialog
from src.ui.drag_drop import build_var_mimedata
from tests.fixtures.data_factory import (
    write_blf_pair,
    write_csv,
    write_mdf_channels,
    write_xlsx,
)

TIMEOUT = 30_000
_BLF_LOAD_TIMEOUT = 30_000

# QDropEvent 不持有 mimeData 所有权：模块级保活（tests/README 陷阱 #2）
_KEEP = []


def _view_x(pw):
    return tuple(float(v) for v in pw.view_box.viewRange()[0])


def _load_sync(mw, qapp, path):
    """真实 load 路径：load_csv_file → 等 loader 就绪与 UI 解锁。"""
    mw.file_loader_manager.load_csv_file(str(path))
    from tests.fixtures.waits import wait_until

    assert wait_until(
        lambda: mw.loader is not None
        and not mw._is_loading_new_data
        and len(mw.plot_widgets) > 0,
        10.0,
    ), "数据加载超时"
    qapp.processEvents()


def _draw(mw, qapp, name):
    """把变量拖进当前空的第一个子图，走真正 DnD 入口（同步 plot_variable）。"""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QDropEvent

    pw = mw.current_page.plot_widgets[0].plot_widget
    mime = build_var_mimedata([name])
    _KEEP.append(mime)
    pw.dropEvent(
        QDropEvent(
            QPointF(50.0, 50.0),
            Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    qapp.processEvents()
    assert name in pw.curves, (name, list(pw.curves))
    return pw


def _pin(mw, qapp, pw, points, mode=None):
    """设置固定游标（1 或 2 anchored）；2 anchored 时第二个点用 vline2.setPos。"""
    if mode is None:
        mode = "1 anchored cursor" if len(points) == 1 else "2 anchored cursor"
    mw.cursor_btn.setChecked(True)
    mw.cursor_sync_manager.set_cursor_mode(mode, source_plot=pw, context_x=points[0])
    qapp.processEvents()
    if len(points) == 2:
        pw.vline2.setPos(points[1])
        qapp.processEvents()
    assert list(mw.pinned_x_values) == pytest.approx(list(points)), list(
        mw.pinned_x_values
    )
    return pw


@pytest.fixture()
def _no_blf_memory(app_settings):
    """BLF 数据库路径是跨用例的文件级 QSettings 记忆，逐例清空。"""
    app_settings.set_blf_last_db_paths([])
    yield
    app_settings.set_blf_last_db_paths([])


@pytest.fixture()
def p102_window(main_window, qapp, monkeypatch):
    """真实主窗口；关闭自动保存/备份并清理档案，避免跨例串档。"""
    mw = main_window
    asm = mw.plot_config_manager.auto_save_manager
    asm.set_auto_save_enabled(False)
    for f in (asm._auto_save_file, asm._auto_save_backup_file):
        f.unlink(missing_ok=True)
    yield mw
    asm.set_auto_save_enabled(False)
    for f in (asm._auto_save_file, asm._auto_save_backup_file):
        f.unlink(missing_ok=True)


def _assert_cursor(mw, pw, *, x=None, idx=None, vline=None, vline2=None, in_view=None):
    if x is not None:
        assert list(mw.pinned_x_values) == pytest.approx(list(x), abs=1e-6)
    if idx is not None:
        assert list(mw.pinned_index_values) == pytest.approx(list(idx), abs=1e-6)
    if vline is not None:
        assert pw.vline.value() == pytest.approx(vline, abs=1e-6)
    if vline2 is not None:
        assert pw.vline2.value() == pytest.approx(vline2, abs=1e-6)
    if in_view is not None:
        lo, hi = _view_x(pw)
        for val in in_view:
            assert lo <= val <= hi, (val, lo, hi)


# ---------------------------------------------------------------------------
# MDF：秒制 original_index 的线性重映射 + 全局裸域收敛
# ---------------------------------------------------------------------------
def test_t1_mdf_single_anchored_scaled(p102_window, qapp, tmp_path):
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_n8.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    assert is_grouped_loader(mw.loader) is True
    assert mw.loader.datalength == 8
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(
        mw,
        pw,
        x=[250.0],
        vline=250.0,
        in_view=[250.0],
    )
    assert list(pw.pinned_index_values) == pytest.approx([0.25], abs=1e-9)
    assert list(mw.pinned_index_values) == pytest.approx([0.25], abs=1e-9)


def test_t2_mdf_two_anchored_scaled(p102_window, qapp, tmp_path):
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_two.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25, 0.5])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[250.0, 500.0], vline=250.0, vline2=500.0)
    lo, hi = _view_x(pw)
    assert lo <= 250.0 and 500.0 <= hi, (lo, hi)


def test_t3_mdf_n5_pin_beyond_datalength_not_clamped(p102_window, qapp, tmp_path):
    """n=5、t=0..0.4s、datalength=5；旧错误把 0.3 钳成 1→...→vline 400；正确=300。"""
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_n5.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=5,
    )
    _load_sync(mw, qapp, path)
    assert mw.loader.datalength == 5
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.3])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[300.0], vline=300.0)


def test_t4_mdf_offsets_chain(p102_window, qapp, tmp_path):
    """offset=10 链：(1000,10)→260；(1,-5)→-4.75；(1000,2)→252。"""
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_off.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25])

    assert mw.layout_manager.apply_time_correction(1000.0, 10.0) is True
    qapp.processEvents()
    _assert_cursor(mw, pw, x=[260.0], vline=260.0, in_view=[260.0])

    assert mw.layout_manager.apply_time_correction(1.0, -5.0) is True
    qapp.processEvents()
    _assert_cursor(mw, pw, x=[-4.75], vline=-4.75)

    assert mw.layout_manager.apply_time_correction(1000.0, 2.0) is True
    qapp.processEvents()
    _assert_cursor(mw, pw, x=[252.0], vline=252.0)


def test_t5_mdf_idempotent_and_reversible(p102_window, qapp, tmp_path):
    """(1000,0)→250；同值再→250；回 (1,0)→0.25；再 (1000,0)→250。"""
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_chain.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25])

    for factor, offset, expect in (
        (1000.0, 0.0, 250.0),
        (1000.0, 0.0, 250.0),
        (1.0, 0.0, 0.25),
        (1000.0, 0.0, 250.0),
    ):
        assert mw.layout_manager.apply_time_correction(factor, offset) is True
        qapp.processEvents()
        _assert_cursor(mw, pw, x=[expect], vline=expect)


# ---------------------------------------------------------------------------
# BLF：CAN 帧的秒制 original_index 同样不能按行号钳制
# ---------------------------------------------------------------------------
def _load_blf(mw, qapp, dialog_stubs, blf, dbc):
    """真 BLF 导入：CAN 数据库选择框注入真实配对 dbc，未匹配框接受。"""
    sel_state = {"paths": [str(dbc)]}

    def fake_sel(self, *a, **k):
        self.add_paths(list(sel_state["paths"]))
        return QDialog.DialogCode.Accepted

    def fake_unm(self, *a, **k):
        return QDialog.DialogCode.Accepted

    dialog_stubs["open_file"] = (str(blf), "BLF Files (*.blf)")
    orig_sel = CanDatabaseSelectorDialog.exec
    orig_unm = CanUnmatchedDialog.exec
    CanDatabaseSelectorDialog.exec = fake_sel
    CanUnmatchedDialog.exec = fake_unm
    try:
        mw.load_btn.click()
        from tests.fixtures.waits import wait_until

        def ready():
            if dialog_stubs["critical"]:
                raise AssertionError(f"BLF 加载错误: {dialog_stubs['critical']}")
            return (
                mw.loader is not None
                and getattr(mw.loader, "LOADER_TYPE", None) == "blf"
                and not mw._is_loading_new_data
                and len(mw.plot_widgets) > 0
            )

        assert wait_until(ready, _BLF_LOAD_TIMEOUT / 1000.0), "BLF 加载超时"
        qapp.processEvents()
    finally:
        CanDatabaseSelectorDialog.exec = orig_sel
        CanUnmatchedDialog.exec = orig_unm
    assert is_grouped_loader(mw.loader) is True
    return max(
        mw.loader.var_names, key=lambda n: mw.loader.get_series(n).size
    )


def test_t6_blf_single_anchored_scaled(
    p102_window, qapp, tmp_path, dialog_stubs
):
    mw = p102_window
    blf, dbc = write_blf_pair(
        tmp_path, n=30, buses=(0,), basename="syn_p102_r8f"
    )
    name = _load_blf(mw, qapp, dialog_stubs, blf, dbc)
    pw = _draw(mw, qapp, name)
    _pin(mw, qapp, pw, [0.1])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[100.0], vline=100.0, in_view=[100.0])


def test_t7_blf_two_anchored_scaled(
    p102_window, qapp, tmp_path, dialog_stubs
):
    mw = p102_window
    blf, dbc = write_blf_pair(
        tmp_path, n=30, buses=(0,), basename="syn_p102_r8f2"
    )
    name = _load_blf(mw, qapp, dialog_stubs, blf, dbc)
    pw = _draw(mw, qapp, name)
    _pin(mw, qapp, pw, [0.1, 0.2])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[100.0, 200.0], vline=100.0, vline2=200.0)


# ---------------------------------------------------------------------------
# 多页：隐藏页只标脏，激活后按新基准补建
# ---------------------------------------------------------------------------
def test_t8_mdf_multipage_hidden_then_activate(
    p102_window, qapp, tmp_path, qtbot
):
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_multi.dat",
        [
            (
                "BusA",
                [
                    ("Speed", "ECU_A", "Dev1", "km/h"),
                    ("Press", "ECU_A", "Dev1", "bar"),
                ],
            )
        ],
        n=8,
    )
    _load_sync(mw, qapp, path)
    first = mw.current_page
    first_pw = _draw(mw, qapp, "Speed")
    qapp.processEvents()

    second = mw.new_page()
    assert second is not None
    qtbot.waitUntil(lambda: mw.current_page is second, timeout=5000)
    qtbot.waitUntil(lambda: len(second.plot_widgets) > 0, timeout=5000)
    second_pw = second.plot_widgets[0].plot_widget
    assert second_pw.plot_variable("Press")
    qapp.processEvents()

    mw.activate_page(first)
    qtbot.waitUntil(lambda: mw.current_page is first, timeout=5000)
    qapp.processEvents()

    _pin(mw, qapp, first_pw, [0.25])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    assert second._scene_dirty is True, "隐藏页应只标脏，不立即写场景"
    assert list(mw.pinned_x_values) == pytest.approx([250.0], abs=1e-6)
    _assert_cursor(mw, first_pw, x=[250.0], vline=250.0)

    mw.activate_page(second)
    qtbot.waitUntil(lambda: mw.current_page is second, timeout=5000)
    qtbot.waitUntil(
        lambda: second_pw.vline.value() == pytest.approx(250.0, abs=1e-6),
        timeout=5000,
    )
    _assert_cursor(mw, second_pw, x=[250.0], vline=250.0, in_view=[250.0])
    assert len(mw.pinned_x_values) == 1

    mw.activate_page(first)
    qtbot.waitUntil(lambda: mw.current_page is first, timeout=5000)
    qapp.processEvents()
    _assert_cursor(mw, first_pw, x=[250.0], vline=250.0)


# ---------------------------------------------------------------------------
# CSV / Excel：非分组 loader 的 1 基行号钳制语义保持不变
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "ctx, expect_x, expect_idx",
    [(25.0, 25000.0, 25.0), (0.25, 1000.0, 1.0), (100.0, 50000.0, 50.0)],
)
def test_t9_t10_csv_row_index_semantics(
    p102_window, qapp, tmp_path, ctx, expect_x, expect_idx
):
    mw = p102_window
    path = write_csv(
        tmp_path / "syn_p102_50.csv",
        header=["time", "speed"],
        units=["s", "km/h"],
        rows=[[i * 0.1, float(i)] for i in range(1, 51)],
    )
    _load_sync(mw, qapp, path)
    assert is_grouped_loader(mw.loader) is False
    pw = _draw(mw, qapp, "speed")
    _pin(mw, qapp, pw, [ctx])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[expect_x], vline=expect_x)
    # I6 有意变化：mw.pinned_index_values 与 pw 同口径（按新基准反算、行号钳制后）
    assert list(mw.pinned_index_values) == pytest.approx([expect_idx], abs=1e-6)
    assert list(pw.pinned_index_values) == pytest.approx([expect_idx], abs=1e-6)


@pytest.mark.parametrize(
    "ctx, expect_x, expect_idx",
    [(25.0, 25000.0, 25.0), (0.25, 1000.0, 1.0), (100.0, 50000.0, 50.0)],
)
def test_t11_excel_row_index_semantics(
    p102_window, qapp, tmp_path, ctx, expect_x, expect_idx
):
    mw = p102_window
    path = write_xlsx(
        tmp_path / "syn_p102_50.xlsx",
        header=["time", "speed"],
        rows=[[i * 0.1, float(i)] for i in range(1, 51)],
    )
    _load_sync(mw, qapp, path)
    assert is_grouped_loader(mw.loader) is False
    pw = _draw(mw, qapp, "speed")
    _pin(mw, qapp, pw, [ctx])

    assert mw.layout_manager.apply_time_correction(1000.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[expect_x], vline=expect_x)
    assert list(mw.pinned_index_values) == pytest.approx([expect_idx], abs=1e-6)
    assert list(pw.pinned_index_values) == pytest.approx([expect_idx], abs=1e-6)


# ---------------------------------------------------------------------------
# 边界守门与越界旧 pin 收敛到新裸域
# ---------------------------------------------------------------------------
def test_t12_apply_time_correction_rejects_bad_factor(
    p102_window, qapp, tmp_path
):
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_guard.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25])
    factor0, offset0 = mw.factor, mw.offset
    pinned0 = list(mw.pinned_x_values)

    for bad_factor, bad_offset in ((0.0, 0.0), (-1.0, 0.0), (float("nan"), 0.0), (float("inf"), 0.0)):
        assert mw.layout_manager.apply_time_correction(bad_factor, bad_offset) is False
        qapp.processEvents()
        assert mw.factor == factor0 and mw.offset == offset0
        assert list(mw.pinned_x_values) == pinned0
        assert pw.vline.value() == pytest.approx(0.25, abs=1e-6)


def test_t13_realign_direct_guard_rejects_bad_inputs(
    p102_window, qapp, tmp_path
):
    """直调 _realign：bad factor/offset 早退，不改 pinned（If-3.1 guard）。"""
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_direct.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25])
    cs = mw.cursor_sync_manager

    for nf, no in (
        (0.0, 0.0),
        (-1.0, 0.0),
        (float("nan"), 0.0),
        (float("inf"), 0.0),
        (1000.0, float("nan")),
        (1000.0, float("inf")),
    ):
        cs._realign_pinned_cursor_after_time_correction(1.0, 0.0, nf, no)
        qapp.processEvents()
        assert list(mw.pinned_x_values) == pytest.approx([0.25], abs=1e-9), (nf, no)
        assert pw.vline.value() == pytest.approx(0.25, abs=1e-6)


def test_t14_mdf_out_of_domain_old_pin_clamps_to_new_bare_domain(
    p102_window, qapp, tmp_path
):
    """旧 pin 1.0 越旧域 0..0.7；apply(10,0) → 10.0 收敛新裸域 0..7 的 max=7.0（不是 datalength=8/带 padding 7.35）。"""
    mw = p102_window
    path = write_mdf_channels(
        tmp_path / "syn_p102_oob.dat",
        [("BusA", [("Speed", "ECU_A", "Dev1", "km/h")])],
        n=8,
    )
    _load_sync(mw, qapp, path)
    pw = _draw(mw, qapp, "Speed")
    _pin(mw, qapp, pw, [0.25])
    mw.pinned_x_values = [1.0]
    qapp.processEvents()

    assert mw.layout_manager.apply_time_correction(10.0, 0.0) is True
    qapp.processEvents()

    _assert_cursor(mw, pw, x=[7.0], vline=7.0, in_view=[7.0])
    assert list(mw.pinned_index_values) == pytest.approx([0.7], abs=1e-9)
    assert list(pw.pinned_index_values) == pytest.approx([0.7], abs=1e-9)

    # 再 (1,0)：7.0/10=0.7 已是新域 max（旧 1.0 被 clamp 不可恢复）
    assert mw.layout_manager.apply_time_correction(1.0, 0.0) is True
    qapp.processEvents()
    _assert_cursor(mw, pw, x=[0.7], vline=0.7)
