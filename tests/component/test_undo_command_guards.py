"""资产命令的失败语义与 X 轴锁态守卫回归。

覆盖本轮审查的 5 条缺失断言：

- A-1    命令与撤销之间用户自己改过 X 轴锁态 → 撤销不得回改用户的锁态
- A-2    批量样式命令里一条变量失效 → 失败必须零改动
- A-P2-2 颜色命令的曲线全被删 → 不得「假装成功」
- T-4    样式命令的 redo 侧断言（只断言 undo 抓不住 redo 写反）
- T-5    色索引进退（重做后取色游标必须继续前进）
"""

from __future__ import annotations

import types

import pandas as pd
import pytest

NAMES = ["speed", "load", "rpm"]
#: 数据里有、但初始未画进图的变量（用于「新增」用例）
EXTRA = "extra"


@pytest.fixture()
def curve_env(plot_factory):
    """一台已画好 3 条曲线的子图 + 撤销栈。"""
    all_names = NAMES + [EXTRA]
    df = pd.DataFrame(
        {name: [float(i), float(i + 1)] for i, name in enumerate(all_names)}
    )
    pw = plot_factory(df)
    host = pw.window()
    host.loader = types.SimpleNamespace(var_names=list(all_names), units={})
    host.data_validity = {}
    for name in NAMES:
        assert pw.add_variable_to_plot(name)
    return pw


def test_undo_does_not_overwrite_the_user_x_axis_lock(curve_env):
    """命令之后用户自己按了 Ctrl+Shift+X：撤销不得把用户的锁态改回去。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    before = snapshot_plot_assets(pw)
    assert pw.add_variable_to_plot(EXTRA)
    push_asset_command(host, pw, before, CurveAddCommand, f"新增曲线 {EXTRA}")

    host.set_x_axis_locked(True)
    assert host._x_axis_locked is True

    assert host.undo_stack.undo() is not None

    assert host._x_axis_locked is True, "撤销不得回改用户自己改的锁态"


def test_remove_still_restores_the_x_axis_lock(curve_env):
    """删空子图会自动解锁：撤销仍要把锁态还原（正向路径不得回归）。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import (
        CurveRemoveCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    host.set_x_axis_locked(True)
    before = snapshot_plot_assets(pw)
    assert before.x_axis_locked is True

    for name in list(pw.curves):
        del pw.curves[name]
    host.set_x_axis_locked(False)
    push_asset_command(host, pw, before, CurveRemoveCommand, "删除曲线")

    assert host.undo_stack.undo() is not None
    assert host._x_axis_locked is True, "删空撤销后必须还原锁态"


def test_batch_style_command_failure_leaves_no_partial_change(curve_env):
    """批量样式命令里一条变量失效：失败必须零改动（不得改了一半）。"""
    pw = curve_env
    from src.ui.undo_commands import CurveStyleCommand

    first, second = NAMES[0], NAMES[1]
    before = {first: {"color": "#1658DB"}, second: {"color": "#1658DB"}}
    after = {first: {"color": "#C62828"}, second: {"color": "#C62828"}}
    command = CurveStyleCommand("修改 2 个变量样式", pw, before, after)

    assert command.redo() is True
    assert pw.curves[first].color == "#C62828"
    assert pw.curves[second].color == "#C62828"

    # 第二条变量在命令与撤销之间消失 → 整条命令失效
    del pw.curves[second]

    assert command.undo() is False
    assert pw.curves[first].color == "#C62828", "失败必须零改动"


def test_batch_style_failure_rolls_back_the_applied_entry(curve_env, monkeypatch):
    """批量样式第 2 条失败时，第 1 条必须被回滚（零改动）。

    与上一条用例互补：上一条是「整条命令失效」（前置校验拦下，一条都没写），
    本条走的是**已经写了一半**的路径——第 1 条已生效，第 2 条中途失败，
    必须由 _rollback 把第 1 条按旧值写回。
    """
    pw = curve_env
    from src.ui.undo_commands import CurveStyleCommand

    first, second = NAMES[0], NAMES[1]
    # 旧值必须取曲线的**真实**初始色（自动配色），不能编一个期望值。
    orig_first = pw.curves[first].color
    orig_second = pw.curves[second].color
    before = {first: {"color": orig_first}, second: {"color": orig_second}}
    after = {first: {"color": "#C62828"}, second: {"color": "#C62828"}}
    command = CurveStyleCommand("修改 2 个变量样式", pw, before, after)

    def boom(*args, **kwargs):
        raise RuntimeError("setData 失败")

    monkeypatch.setattr(
        pw.curves[second].curve, "setData", boom, raising=False
    )

    assert command.redo() is False, "第 2 条失败 → 整条命令必须失败"
    assert pw.curves[first].color == orig_first, "第 1 条已生效，必须被回滚"
    assert pw.curves[second].color == orig_second, "第 2 条自身也必须零改动"


def test_color_reset_command_fails_when_all_curves_are_gone(curve_env):
    """曲线全被删时颜色命令不得「假装成功」。"""
    pw = curve_env
    from src.ui.undo_commands import CurveColorResetCommand

    command = CurveColorResetCommand(
        "重排 1 条曲线颜色", pw, {NAMES[0]: "#1658DB"}, {NAMES[0]: "#C62828"}
    )
    for name in list(pw.curves):
        del pw.curves[name]

    assert command.undo() is False


def test_visibility_command_fails_when_target_is_gone(curve_env):
    """显隐命令的目标消失后不得「假装成功」（与颜色命令同口径）。

    否则栈会播报「已撤销：批量显隐」，画面却一行没变。
    """
    pw = curve_env
    from src.ui.undo_commands import CurveVisibleCommand

    name = NAMES[0]
    command = CurveVisibleCommand("隐藏 " + name, pw, name, True, False)
    del pw.curves[name]

    assert command.undo() is False


def test_visibility_batch_command_fails_when_all_targets_are_gone(curve_env):
    """批量显隐：目标全消失后 undo 不得假装成功。"""
    pw = curve_env
    from src.ui.undo_commands import CurveVisibleBatchCommand

    before = {n: ci.visible for n, ci in pw.curves.items()}
    after = {n: False for n in before}
    command = CurveVisibleBatchCommand("隐藏全部", pw, before, after)
    for name in list(pw.curves):
        del pw.curves[name]

    assert command.undo() is False


def test_visibility_commands_declare_can_replay(curve_env):
    """显隐命令必须自检目标是否还在：目标消失后整条命令失效。

    缺这个钩子时栈找不到自检就一律视为可回放，命令被回放成
    「什么都没发生」，栈却播报「已撤销」。
    """
    pw = curve_env
    from src.ui.undo_commands import CurveVisibleBatchCommand, CurveVisibleCommand

    name = NAMES[0]
    single = CurveVisibleCommand("隐藏 " + name, pw, name, True, False)
    assert single.can_replay() is True
    del pw.curves[name]
    assert single.can_replay() is False

    batch = CurveVisibleBatchCommand("隐藏全部", pw, {name: True}, {name: False})
    assert batch.can_replay() is False


def test_visibility_undo_with_matching_state_does_not_refresh_ui(curve_env):
    """状态已吻合时撤销：不得多余地刷 UI（不重复 emit、不重算视野）。

    目标还在、显隐已经等于目标态时，回放无需重写也不必发信号。
    """
    pw = curve_env
    from src.ui.undo_commands import CurveVisibleCommand

    name = NAMES[0]
    same = pw.curves[name].visible
    command = CurveVisibleCommand("隐藏 " + name, pw, name, same, False)
    emitted: list[int] = []
    pw.curves_changed.connect(lambda: emitted.append(1))

    assert command.undo() is True
    assert emitted == [], "状态已一致时不得重复发 curves_changed"


def test_visibility_batch_command_in_stack_is_discarded_when_targets_gone(curve_env):
    """栈上的批量显隐命令：目标消失后撤销不得当成成功。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import CurveVisibleBatchCommand, push_undo_command

    before = {n: ci.visible for n, ci in pw.curves.items()}
    after = {n: False for n in before}
    push_undo_command(
        host, CurveVisibleBatchCommand("隐藏全部", pw, before, after)
    )
    for name in list(pw.curves):
        del pw.curves[name]

    assert host.undo_stack.undo() is None, "空操作不得当成撤销成功"
    assert host.undo_stack.redo_depth() == 0, "空操作不得进 redo 链"


def test_empty_visibility_batch_is_noop_success(curve_env):
    """空批量显隐是合法 no-op：不得恒失败并把栈顶堵死。"""
    pw = curve_env
    from src.ui.undo_commands import CurveVisibleBatchCommand

    command = CurveVisibleBatchCommand("空批量", pw, {}, {})
    assert command.can_replay() is True
    assert command.undo() is True
    assert command.redo() is True


def test_empty_visibility_batch_pops_from_stack(curve_env):
    """空批量命令撤销后必须弹出，下面的正常命令仍够得着。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import CurveVisibleBatchCommand, push_undo_command

    command = CurveVisibleBatchCommand("空批量", pw, {}, {})
    push_undo_command(host, command)

    assert host.undo_stack.undo() is command
    assert host.undo_stack.undo_depth() == 0
    assert host.undo_stack.redo_depth() == 1


def test_empty_color_reset_is_noop_success(curve_env):
    """空批量颜色命令同样按 no-op 成功处理。"""
    pw = curve_env
    from src.ui.undo_commands import CurveColorResetCommand

    command = CurveColorResetCommand("空颜色", pw, {}, {})
    assert command.can_replay() is True
    assert command.undo() is True
    assert command.redo() is True


def test_style_command_redo_restores_the_after_state(curve_env):
    """redo 必须回到 after 态（只断言 undo 抓不住 redo 写反）。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import CurveStyleCommand, push_undo_command

    name = NAMES[0]
    before = {name: {"color": "#1658DB"}}
    after = {name: {"color": "#C62828"}}
    command = CurveStyleCommand("修改 1 个变量样式", pw, before, after)
    push_undo_command(host, command)

    assert command.redo() is True
    assert pw.curves[name].color == "#C62828"

    assert host.undo_stack.undo() is not None
    assert pw.curves[name].color == "#1658DB"

    assert host.undo_stack.redo() is not None
    assert pw.curves[name].color == "#C62828"


def test_redo_advances_the_color_index_again(curve_env):
    """重做后取色游标必须继续前进（after 快照要带 color_index）。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    before = snapshot_plot_assets(pw)
    color_before = pw.current_color_index
    assert pw.add_variable_to_plot(EXTRA)
    push_asset_command(host, pw, before, CurveAddCommand, f"新增曲线 {EXTRA}")
    assert pw.current_color_index != color_before

    assert host.undo_stack.undo() is not None
    assert pw.current_color_index == color_before

    assert host.undo_stack.redo() is not None
    assert pw.current_color_index != color_before, "重做后取色游标必须继续前进"


def test_push_visibility_command_rejects_empty_and_noop(curve_env):
    """N-P2-03：无目标或 before == after 不压栈，避免谎报已撤销。"""
    pw = curve_env
    host = pw.window()
    from src.ui.undo_commands import push_visibility_command

    assert push_visibility_command(host, pw, "空批量", {}, {}) is False
    same = {n: ci.visible for n, ci in pw.curves.items()}
    assert push_visibility_command(host, pw, "无变化", same, dict(same)) is False
    assert host.undo_stack.undo_depth() == 0


def test_batch_commands_can_replay_checks_after_keys(curve_env):
    """N-P2-03：仅 _after 含已删除变量时，批量命令 can_replay() 必须返回 False。"""
    pw = curve_env
    from src.ui.undo_commands import (
        CurveColorResetCommand,
        CurveStyleCommand,
        CurveVisibleBatchCommand,
    )

    alive = NAMES[0]
    gone = "__deleted_curve__"
    assert (
        CurveVisibleBatchCommand(
            "显隐", pw, {alive: True}, {alive: False, gone: True}
        ).can_replay()
        is False
    )
    assert (
        CurveStyleCommand(
            "样式", pw, {alive: {"color": "#1658DB"}}, {gone: {"color": "#C62828"}}
        ).can_replay()
        is False
    )
    assert (
        CurveColorResetCommand(
            "颜色", pw, {alive: "#1658DB"}, {alive: "#1658DB", gone: "#C62828"}
        ).can_replay()
        is False
    )


def test_invalid_remove_command_guards_against_live_curve_collision(curve_env):
    """N-P2-04：同名真曲线存在时 InvalidRemoveCommand 不得回放或破坏互斥不变量。"""
    from src.core.data_types import InvalidCurveRef
    from src.ui.undo_commands import InvalidRemoveCommand

    pw = curve_env
    live = NAMES[0]
    ref = InvalidCurveRef(var_name=live, color="#888888", visible_preference=True)
    cmd = InvalidRemoveCommand("删占位", pw, live, ref, 0)
    assert cmd.can_replay() is False
    assert cmd.undo() is False
    assert live in pw.curves
    assert live not in pw.invalid_curves


def test_visibility_batch_partial_missing_leaves_zero_mutation(curve_env):
    """B-2：批量显隐部分目标失效时必须前置拒绝，真曲线与占位均零改动。"""
    from src.core.data_types import InvalidCurveRef
    from src.ui.undo_commands import CurveVisibleBatchCommand

    pw = curve_env
    live = NAMES[0]
    orig_visible = pw.curves[live].visible
    ghost_name = "__invalid_placeholder__"
    ref = InvalidCurveRef(var_name=ghost_name, color="#888888", visible_preference=True)
    pw.invalid_curves[ghost_name] = ref

    cmd = CurveVisibleBatchCommand(
        "批量显隐",
        pw,
        {live: not orig_visible, ghost_name: False, "__deleted__": True},
        {live: orig_visible, ghost_name: True, "__deleted__": False},
    )
    assert cmd.undo() is False
    assert pw.curves[live].visible is orig_visible
    assert ref.visible_preference is True


def test_color_reset_partial_missing_leaves_zero_mutation(curve_env):
    """B-2：批量重排颜色部分目标失效时必须前置拒绝，真曲线零改动。"""
    from src.ui.undo_commands import CurveColorResetCommand

    pw = curve_env
    live = NAMES[0]
    orig_color = pw.curves[live].color

    cmd = CurveColorResetCommand(
        "重排颜色",
        pw,
        {live: "#C62828", "__deleted__": "#1658DB"},
        {live: orig_color, "__deleted__": "#1658DB"},
    )
    assert cmd.undo() is False
    assert pw.curves[live].color == orig_color


def test_asset_command_exception_is_discarded_and_does_not_wedge_stack(
    curve_env, monkeypatch
):
    """B-3：restore_plot_assets 刷新链抛异常必须上抛，由栈弹出坏命令不堵栈。"""
    from src.ui.undo_commands import (
        CurveAddCommand,
        CurveVisibleCommand,
        push_asset_command,
        push_undo_command,
        snapshot_plot_assets,
    )

    pw = curve_env
    host = pw.window()
    target = NAMES[0]
    orig_visible = pw.curves[target].visible
    pw.curves[target].visible = not orig_visible
    push_undo_command(
        host,
        CurveVisibleCommand("切换显隐", pw, target, orig_visible, not orig_visible),
    )

    before = snapshot_plot_assets(pw)
    assert pw.add_variable_to_plot(EXTRA)
    push_asset_command(host, pw, before, CurveAddCommand, f"新增曲线 {EXTRA}")
    assert host.undo_stack.undo_depth() == 2

    def boom(*args, **kwargs):
        raise RuntimeError("refresh boom")

    monkeypatch.setattr(pw, "_finalize_batch_add", boom)

    with pytest.raises(RuntimeError, match="refresh boom"):
        host.undo_stack.undo()

    assert host.undo_stack.undo_depth() == 1, "坏命令必须被弹出，不得堵死栈顶"
    assert host.undo_stack.redo_depth() == 0, "坏命令不得进入 redo 栈"

    assert host.undo_stack.undo() is not None
    assert host.undo_stack.undo_depth() == 0
    assert pw.curves[target].visible is orig_visible


def test_page_visibility_command_exception_is_discarded_and_does_not_wedge_stack():
    """B-3：restore_page_layout 抛异常必须上抛，由栈弹出坏命令不堵栈。"""
    from src.core.undo_stack import UndoStack
    from src.ui.undo_commands import PageLayoutState, PageVisibilityCommand

    class _GoodCommand:
        label = "正常命令"

        def undo(self) -> bool:
            return True

        def redo(self) -> bool:
            return True

    class _BrokenPage:
        def __init__(self):
            self.row_height_factors = {0: 100}

        def set_row_height(self, row, height):
            self.row_height_factors[row] = height

        def apply_visibility(self, rows, cols):
            raise RuntimeError("layout boom")

    stack = UndoStack()
    good = _GoodCommand()
    page = _BrokenPage()
    stack.push(good)
    stack.push(
        PageVisibilityCommand(
            "修改布局",
            page,
            PageLayoutState(rows_current=1, cols_current=1, row_height_factors={0: 100}),
            PageLayoutState(rows_current=2, cols_current=2, row_height_factors={0: 100}),
        )
    )
    assert stack.undo_depth() == 2

    with pytest.raises(RuntimeError, match="layout boom"):
        stack.undo()

    assert stack.undo_depth() == 1
    assert stack.redo_depth() == 0
    assert stack.undo() is good
    assert stack.undo_depth() == 0
