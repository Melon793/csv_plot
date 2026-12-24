"""P2-20：坐标轴范围对话框先全验证、再写入（真实 AxisDialog + plot_factory）。

取值分层（见 tmp r8f-p2-batch1-fix-plan-v4.md §3.1）：
- 旧码真红：非有限 min/max 的“不触发旧 >= 拦截”的一半取值、delta 上溢、有限
  极端导致 tick 溢出、tick 数量 1001 / 100_000（可承受数量级；绝不在旧码上
  跑 10**9 级大数）。
- 防回归（旧码本来就绿）：相等/反序（旧码已有 `min_val >= max_val` 告警）、
  0/1/-1/1.5、合法小/中范围、tick 2/上限、空=自动、非法改合法再确认、X 锁 /
  Y 可写 / X 解锁（同条件另见 test_x_lock_entries）。
- “数量级拒绝”由 1001 / 100_000 用例证明；“内存保护”（先 int() 后立刻上限
  比较再构造列表）由源码不变量保证，不做 OOM 动态测试。
"""

from __future__ import annotations

import math

import pandas as pd
import pytest
from PySide6.QtWidgets import QDialog, QMessageBox

from src.ui.dialogs.axis import AxisDialog


@pytest.fixture()
def axis_plot(plot_factory, qapp):
    pw = plot_factory(pd.DataFrame({"a": [float(i) for i in range(10)]}))
    pw.resize(600, 400)
    pw.window().show()
    pw.show()
    assert pw.plot_variable("a")
    pw.view_box.setXRange(1, 9, padding=0)
    pw.view_box.setYRange(2, 10, padding=0)
    qapp.processEvents()
    yield pw
    # 红测阶段旧码会把 NaN/Inf 写进真实控件；恢复本 fixture 的安全范围与
    # 刻度，避免失败后的 Qt teardown 事件异常污染后续用例（不改业务路径）。
    pw.axis_x.setTicks(None)
    pw.axis_y.setTicks(None)
    pw.view_box.setXRange(1, 9, padding=0)
    pw.view_box.setYRange(2, 10, padding=0)
    qapp.processEvents()


@pytest.fixture()
def warnings(monkeypatch):
    calls = []

    def fake_warning(parent, title, text, *args, **kwargs):
        calls.append((title, text))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(fake_warning))
    return calls


def _open_dialog(pw, axis_type="X"):
    axis = pw.axis_x if axis_type == "X" else pw.axis_y
    dialog = AxisDialog(axis, pw.view_box, axis_type, pw)
    dialog.show()
    return dialog


def _axis_range(pw, axis_type):
    return list(pw.view_box.viewRange()[0 if axis_type == "X" else 1])


def _tick_snapshot(pw, axis_type):
    axis = pw.axis_x if axis_type == "X" else pw.axis_y
    levels = getattr(axis, "_tickLevels", None)
    if levels is None:
        return None
    return [list(level) for level in levels]


def _snap(pw, axis_type, dialog):
    """对话框仍未 Accepted、仍打开、范围与旧刻度原样。"""
    return {
        "range": _axis_range(pw, axis_type),
        "ticks": _tick_snapshot(pw, axis_type),
        "accepted": dialog.result() == QDialog.DialogCode.Accepted,
        "visible": dialog.isVisible(),
    }


def _apply(dialog, lo, hi, ticks=None):
    dialog.min_input.setText(lo)
    dialog.max_input.setText(hi)
    dialog.tick_count_input.setText("" if ticks is None else str(ticks))
    dialog.apply_changes()


# ---------------- 真红：非有限 min/max（旧码不触发 >= 拦截的取值） ---------------- #

@pytest.mark.parametrize(
    "lo, hi",
    [
        ("nan", "3"),
        ("1", "nan"),
        ("-inf", "3"),
        ("1", "inf"),
        ("1", "1e309"),
        ("-1e309", "3"),
    ],
)
@pytest.mark.parametrize("axis_type", ["X", "Y"])
def test_nonfinite_min_or_max_is_rejected_without_writing(
    axis_plot, warnings, axis_type, lo, hi
):
    pw = axis_plot
    dialog = _open_dialog(pw, axis_type)
    try:
        before = _snap(pw, axis_type, dialog)
        _apply(dialog, lo, hi)
        assert _snap(pw, axis_type, dialog) == before, (
            "非法非有限输入不得写范围/刻度/接受"
        )
        assert warnings, "非有限输入应给出警告"
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize(
    "lo, hi",
    [
        ("inf", "3"),
        ("1e309", "3"),
        ("1", "-inf"),
        ("1", "-1e309"),
    ],
)
@pytest.mark.parametrize("axis_type", ["X", "Y"])
def test_nonfinite_overflow_text_rejected_by_ordering_regression(
    axis_plot, warnings, axis_type, lo, hi
):
    """inf / 1e309 / -inf / -1e309 中旧码 `min_val >= max_val` 已顺带拒绝的取值
    （防回归）。旧码未拦住的那部分（含 "-1e309" 作 min、1e309 作 max、nan
    等）在真红用例里。"""
    pw = axis_plot
    dialog = _open_dialog(pw, axis_type)
    try:
        before = _snap(pw, axis_type, dialog)
        _apply(dialog, lo, hi)
        assert _snap(pw, axis_type, dialog) == before
        assert warnings, "非有限输入应给出警告"
    finally:
        dialog.deleteLater()


# ---------------- 防回归：相等/反序（旧码已有 >= 告警） ---------------- #

@pytest.mark.parametrize(
    "lo, hi",
    [
        ("3", "3"),
        ("4", "3"),
        ("-2", "-3"),
    ],
)
def test_equal_or_reversed_range_is_rejected_regression(
    axis_plot, warnings, lo, hi
):
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        before = _snap(pw, "X", dialog)
        _apply(dialog, lo, hi)
        assert _snap(pw, "X", dialog) == before
        assert warnings, "相等/反序范围应警告且不写"
    finally:
        dialog.deleteLater()


# ---------------- 真红：delta 上溢 / 预生成 tick 非有限 ---------------- #

def test_delta_overflow_is_rejected_before_writing(axis_plot, warnings):
    """[-1e308, 1e308] 的 delta 上溢为 inf；旧码 setXRange 接受并落 NaN 范围后 accept。"""
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        before = _snap(pw, "X", dialog)
        _apply(dialog, "-1e308", "1e308")
        assert _snap(pw, "X", dialog) == before
        assert warnings, "delta 上溢应作为输入无效拒绝"
    finally:
        dialog.deleteLater()


def test_finite_extremes_with_nonfinite_ticks_rejected_not_written(
    axis_plot, warnings
):
    """有限 min/max（delta=maxf 有限）与有限 step，但第 1000 个 tick 坐标溢出为 inf。
    旧码在 X 档 setXRange 不抛异常（这里只以真实控件确认旧行为是红；新校验在
    预构造 tick 时发现非有限并拒绝）。不把这类极端有限范围当作必过正例。"""
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        before = _snap(pw, "X", dialog)
        _apply(dialog, "-1.7976931348623157e308", "0", 1000)
        assert _snap(pw, "X", dialog) == before
        assert warnings, "预生成 tick 非有限应输入无效拒绝"
    finally:
        dialog.deleteLater()


# ---------------- 真红：tick 数量级拒绝（内存保护与数量级分开） ---------------- #

@pytest.mark.parametrize("tick_count", ["1001", "100000"])
@pytest.mark.parametrize("axis_type", ["X", "Y"])
def test_tick_count_above_named_cap_is_rejected(
    axis_plot, warnings, axis_type, tick_count
):
    """只取 1001 与可承受的 10**5；断言数量级拒绝（不改状态/不写/警告）。"""
    pw = axis_plot
    dialog = _open_dialog(pw, axis_type)
    try:
        before = _snap(pw, axis_type, dialog)
        _apply(dialog, "1.5", "8.5", tick_count)
        assert _snap(pw, axis_type, dialog) == before
        assert warnings, "超过刻度上限应拒绝"
    finally:
        dialog.deleteLater()


# ---------------- 防回归：旧码本来就绿 ---------------- #

@pytest.mark.parametrize("tick_count", ["0", "1", "-1", "1.5"])
def test_tick_count_below_two_or_fraction_rejected_regression(
    axis_plot, warnings, tick_count
):
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        before = _snap(pw, "X", dialog)
        _apply(dialog, "1.5", "8.5", tick_count)
        assert _snap(pw, "X", dialog) == before
        assert warnings
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("tick_count", ["2", "1000"])
def test_valid_small_and_cap_tick_counts_accepted_with_tick_values(
    axis_plot, warnings, qapp, tick_count
):
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        _apply(dialog, "1.5", "8.5", tick_count)
        qapp.processEvents()
        assert not warnings
        assert dialog.result() == QDialog.DialogCode.Accepted
        levels = pw.axis_x._tickLevels
        assert levels and len(levels) == 1
        ticks = levels[0]
        n = int(tick_count)
        assert len(ticks) == n
        assert ticks[0][0] == pytest.approx(1.5)
        assert ticks[-1][0] == pytest.approx(8.5)
        assert all(math.isfinite(v) for v, _ in ticks)
        lo, hi = _axis_range(pw, "X")
        assert lo <= 1.5 and hi >= 8.5
    finally:
        dialog.deleteLater()


def test_valid_range_without_tick_count_uses_auto_ticks_and_accepts(
    axis_plot, warnings, qapp
):
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        _apply(dialog, "-3.25", "7.75", None)
        qapp.processEvents()
        assert not warnings
        assert dialog.result() == QDialog.DialogCode.Accepted
        lo, hi = _axis_range(pw, "X")
        assert lo <= -3.25 and hi >= 7.75
        assert pw.axis_x._tickLevels is None
    finally:
        dialog.deleteLater()


def test_y_valid_range_writes_y_and_accepts(axis_plot, warnings, qapp):
    pw = axis_plot
    before_x = _axis_range(pw, "X")
    dialog = _open_dialog(pw, "Y")
    try:
        _apply(dialog, "-2.5", "12.5", None)
        qapp.processEvents()
        assert not warnings
        assert dialog.result() == QDialog.DialogCode.Accepted
        lo, hi = _axis_range(pw, "Y")
        assert lo <= -2.5 and hi >= 12.5
        assert _axis_range(pw, "X") == before_x
    finally:
        dialog.deleteLater()


def test_invalid_then_fixed_input_can_apply(axis_plot, warnings, qapp):
    pw = axis_plot
    dialog = _open_dialog(pw, "X")
    try:
        before = _snap(pw, "X", dialog)
        _apply(dialog, "nan", "3")
        assert _snap(pw, "X", dialog) == before
        assert warnings
        _apply(dialog, "2", "4", "")
        qapp.processEvents()
        assert dialog.result() == QDialog.DialogCode.Accepted
        lo, hi = _axis_range(pw, "X")
        assert lo <= 2 and hi >= 4
    finally:
        dialog.deleteLater()


def test_x_locked_accepts_without_reading_or_writing(axis_plot, warnings, qapp):
    pw = axis_plot
    pw._x_mouse_locked = True
    dialog = _open_dialog(pw, "X")
    try:
        before = _snap(pw, "X", dialog)
        dialog.min_input.setText("nan")
        dialog.max_input.setText("nan")
        dialog.apply_changes()
        qapp.processEvents()
        assert not warnings, "X 锁分支不读输入也不警告"
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert _axis_range(pw, "X") == before["range"]
        assert _tick_snapshot(pw, "X") == before["ticks"]
    finally:
        dialog.deleteLater()
