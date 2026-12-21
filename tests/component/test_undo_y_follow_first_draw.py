"""空子图首绘不得废除用户显式开启的「Y 跟随可见段」（Ctrl+Y）。

e2daeeb 闭合了「删空 / 回放回空废除跟随标记」，但**空子图首绘**路径没有
y_autorange_preserved 守卫：setYRange 按 pyqtgraph 默认语义会关掉
autoRange[1]，用户按过 Ctrl+Y 的跟随被静默废除，撤销也救不回来。

pyqtgraph 建图默认 autoRange[1] 就是「开」，与用户按 Ctrl+Y 打开的状态
无法从标志本身区分；故 Ctrl+Y 的唯一开启入口 set_y_autorange 会打「显式
意图」标记，首绘守卫据此判断。
"""

from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from src.ui.widgets.axis_manager import set_y_autorange

from tests.fixtures.waits import settle


@pytest.fixture()
def empty_plot(plot_factory, qapp):
    """一台还没有任何曲线的子图。"""
    df = pd.DataFrame({"speed": np.linspace(0.0, 10.0, 21)})
    pw = plot_factory(df)
    host = pw.window()
    host.loader = types.SimpleNamespace(var_names=["speed"], units={})
    pw.resize(800, 600)
    pw.show()
    settle()
    return pw, host


def _follow_on(pw) -> bool:
    return bool(pw.view_box.state["autoRange"][1])


def test_first_draw_keeps_the_explicit_y_follow(empty_plot):
    """用户按过 Ctrl+Y 后新增首条曲线：跟随必须还在。"""
    pw, _host = empty_plot

    set_y_autorange(pw.view_box)
    assert _follow_on(pw) is True, "前置条件：跟随已开启"

    assert pw.add_variable_to_plot("speed")
    settle()

    assert _follow_on(pw) is True, "空子图首绘不得废除用户显式开启的 Y 跟随"


def test_first_draw_without_explicit_follow_keeps_default_behaviour(empty_plot):
    """没有显式意图时维持既有行为：首绘后不滞留 autoRange。"""
    pw, _host = empty_plot

    assert pw.add_variable_to_plot("speed")
    settle()

    assert _follow_on(pw) is False


def test_undo_restores_the_explicit_y_follow(empty_plot):
    """撤销「新增首条曲线」后，用户显式开启的 Y 跟随必须回来。"""
    pw, host = empty_plot
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    set_y_autorange(pw.view_box)
    before = snapshot_plot_assets(pw)
    assert before.y_follow is True, "快照必须记录用户显式开启的 Y 跟随"

    assert pw.add_variable_to_plot("speed")
    push_asset_command(host, pw, before, CurveAddCommand, "新增曲线 speed")
    settle()

    assert host.undo_stack.undo() is not None
    settle()

    assert _follow_on(pw) is True, "撤销后 Y 跟随必须恢复"

def test_undo_does_not_reopen_y_follow_closed_before_command(empty_plot):
    """命令之前就已关掉的跟随，撤销不得重新打开。

    ``y_follow`` 是“曾经按过 Ctrl+Y”的意图标记，只置 True 从不清 False；
    ``y_follow_active`` 才是快照时刻跟随是否真的开着。旧实现只看前者，
    于是“Ctrl+Y → 手动缩放关掉 → 新增曲线 → 撤销”会把跟随重新打开。
    """
    pw, host = empty_plot
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    set_y_autorange(pw.view_box)
    pw.view_box.setYRange(0.0, 1.0)
    settle()
    assert _follow_on(pw) is False, "前置条件：用户在命令前已关掉跟随"

    before = snapshot_plot_assets(pw)
    assert before.y_follow is True, "意图标记仍在"
    assert before.y_follow_active is False, "快照实际状态必须是关"

    assert pw.add_variable_to_plot("speed")
    push_asset_command(host, pw, before, CurveAddCommand, "新增曲线 speed")
    settle()

    assert host.undo_stack.undo() is not None
    settle()

    assert _follow_on(pw) is False, "撤销不得重开命令前已关掉的 Y 跟随"


def test_undo_does_not_reopen_the_y_follow_the_user_closed(empty_plot):
    """用户在命令之后自己关掉 Y 跟随：撤销不得把跟随重开。

    同 A-1（X 轴锁态）：撤销只还原「本命令造成的变化」，不得回改用户自己
    改过的状态。首绘路径已用 y_autorange_preserved 保住跟随，但用户手动缩放
    Y（autoRange[1] 被关）之后再撤销，跟随必须保持关闭。
    """
    pw, host = empty_plot
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    set_y_autorange(pw.view_box)
    before = snapshot_plot_assets(pw)

    assert pw.add_variable_to_plot("speed")
    push_asset_command(host, pw, before, CurveAddCommand, "新增曲线 speed")
    settle()

    # 用户自己手动缩放 Y：pyqtgraph 的 setYRange 会关掉 autoRange[1]
    pw.view_box.setYRange(0.0, 1.0)
    settle()
    assert _follow_on(pw) is False, "前置条件：用户已手动关掉跟随"

    assert host.undo_stack.undo() is not None
    settle()

    assert _follow_on(pw) is False, "撤销不得把用户自己关掉的 Y 跟随重开"


def test_plot_variable_first_draw_keeps_explicit_y_follow(empty_plot):
    """N-P1-05：空子图单变量拖入路径（plot_variable）也须保住显式 Y 跟随。"""
    pw, _host = empty_plot

    set_y_autorange(pw.view_box)
    assert _follow_on(pw) is True

    assert pw.plot_variable("speed")
    settle()

    assert _follow_on(pw) is True


def test_plot_variable_first_draw_without_explicit_follow_defaults_off(empty_plot):
    """N-P1-05：未显式按 Ctrl+Y 时，plot_variable 首绘仍维持默认关闭。"""
    pw, _host = empty_plot

    assert pw.plot_variable("speed")
    settle()

    assert _follow_on(pw) is False


def test_undo_redo_y_follow_symmetry(empty_plot):
    """N-P1-05：before=True / after=False 时，undo 恢复开启、redo 对称关闭。"""
    pw, host = empty_plot
    from src.ui.undo_commands import (
        CurveAddCommand,
        snapshot_plot_assets,
    )

    set_y_autorange(pw.view_box)
    before = snapshot_plot_assets(pw)
    assert before.y_follow_active is True

    assert pw.plot_variable("speed")
    pw.view_box.enableAutoRange(axis=pw.view_box.YAxis, enable=False)
    after = snapshot_plot_assets(pw)
    assert after.y_follow_active is False

    cmd = CurveAddCommand("新增曲线 speed", before, after, pw)
    assert cmd.undo() is True
    assert _follow_on(pw) is True

    assert cmd.redo() is True
    assert _follow_on(pw) is False
