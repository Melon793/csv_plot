"""曲线增 / 删 / 显隐 / 行序的撤销 / 重做：before/after 一致性与失败语义。

覆盖需求 v0.7 §7 的必测项：色索引、图例选中、X 轴锁态、占位两条删除路径、
程序化触发不入栈、撤销不扩张 Y 视野。
"""

import types

import pandas as pd
import pytest

from src.ui.plot_variable_editor import PlotVariableEditorDialog

NAMES = ["speed", "load", "rpm"]
#: 数据里有、但初始未画进图的变量（用于「新增」用例）
EXTRA = "extra"


@pytest.fixture()
def curve_env(plot_factory, qtbot):
    """一台已画好 3 条曲线的子图 + 打开的编辑器 + 撤销栈。"""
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
    dlg = PlotVariableEditorDialog(pw)
    qtbot.addWidget(dlg)
    qtbot.wait(0)
    return dlg, pw


def _stack(pw):
    return pw.window().undo_stack


# ---------------------------------------------------------------------------
# 新增
# ---------------------------------------------------------------------------


def test_add_curve_then_undo_removes_it(curve_env):
    dlg, pw = curve_env
    stack = _stack(pw)
    # 直接走共享新增入口（编辑器搜索栏的内部实现）
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    before = snapshot_plot_assets(pw)
    assert pw.add_variable_to_plot(EXTRA)
    push_asset_command(pw.window(), pw, before, CurveAddCommand, f"新增曲线 {EXTRA}")

    assert EXTRA in pw.curves
    assert stack.undo_depth() == 1
    assert stack.undo() is not None
    assert EXTRA not in pw.curves
    assert stack.can_redo is True
    assert stack.redo() is not None
    assert EXTRA in pw.curves


def test_add_command_records_color_index(curve_env):
    """新增曲线后色索引前进；撤销要回到新增前的取值（后续取色一致）。"""
    _, pw = curve_env
    from src.ui.undo_commands import (
        CurveAddCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    before = snapshot_plot_assets(pw)
    color_before = pw.current_color_index
    assert pw.add_variable_to_plot(EXTRA)
    push_asset_command(pw.window(), pw, before, CurveAddCommand, f"新增曲线 {EXTRA}")
    assert pw.current_color_index != color_before

    _stack(pw).undo()
    assert pw.current_color_index == color_before


# ---------------------------------------------------------------------------
# 删除
# ---------------------------------------------------------------------------


def test_remove_curve_then_undo_brings_it_back(curve_env):
    dlg, pw = curve_env
    stack = _stack(pw)
    dlg.var_table.selectRow(0)
    dlg.remove_selected_variable()

    removed_name = list(NAMES)[0]
    assert removed_name not in pw.curves
    assert stack.undo_depth() == 1

    assert stack.undo() is not None
    assert removed_name in pw.curves
    assert list(pw.curves.keys()) == list(NAMES)
    assert stack.redo() is not None
    assert removed_name not in pw.curves


def test_remove_restores_legend_selection_and_anchor(curve_env):
    """删除会清图例选中；撤销要还原选中集合与锚点。"""
    dlg, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    pw._legend_selection = {name}
    pw._legend_sel_anchor = name

    dlg.var_table.selectRow(0)
    dlg.remove_selected_variable()
    assert name not in (pw._legend_selection or set())

    stack.undo()
    assert name in (pw._legend_selection or set())
    assert pw._legend_sel_anchor == name


def test_remove_restores_x_axis_lock(curve_env):
    """删空子图会自动解锁 X 轴；撤销要还原锁态。"""
    dlg, pw = curve_env
    stack = _stack(pw)
    pw.window().set_x_axis_locked(True)
    assert pw.window()._x_axis_locked is True

    for row in range(dlg.var_table.rowCount()):
        dlg.var_table.selectRow(row)
        dlg.remove_selected_variable()
    assert pw.window()._x_axis_locked is False

    stack.undo()
    assert pw.window()._x_axis_locked is True


def test_editor_delete_pushes_one_command(curve_env):
    dlg, pw = curve_env
    stack = _stack(pw)
    dlg.var_table.selectRow(0)
    dlg.remove_selected_variable()
    assert stack.undo_depth() == 1
    assert "删除曲线" in (stack.peek_undo_label() or "")


# ---------------------------------------------------------------------------
# 显隐
# ---------------------------------------------------------------------------


def test_visibility_toggle_then_undo_restores(curve_env):
    dlg, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    assert pw.curves[name].visible is True

    dlg._on_checkbox_changed(name, 0)  # Qt.CheckState.Unchecked.value == 0
    assert pw.curves[name].visible is False
    assert stack.undo_depth() == 1

    stack.undo()
    assert pw.curves[name].visible is True
    stack.redo()
    assert pw.curves[name].visible is False


def test_visibility_undo_does_not_expand_y_view(curve_env):
    """撤销显隐不得扩张 Y 视野（回放只还原状态）。"""
    dlg, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    dlg._on_checkbox_changed(name, 0)
    before_range = tuple(pw.view_box.viewRange()[1])

    stack.undo()
    after_range = tuple(pw.view_box.viewRange()[1])
    assert after_range == pytest.approx(before_range, abs=1e-9)


# ---------------------------------------------------------------------------
# 行序
# ---------------------------------------------------------------------------


def test_order_command_undo_restores_key_order(curve_env):
    from src.ui.undo_commands import (
        CurveOrderCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    _, pw = curve_env
    stack = _stack(pw)
    original = list(pw.curves.keys())

    before = snapshot_plot_assets(pw)
    reordered = {name: pw.curves[name] for name in reversed(original)}
    pw.curves.clear()
    pw.curves.update(reordered)
    push_asset_command(pw.window(), pw, before, CurveOrderCommand, "调整行序")

    assert list(pw.curves.keys()) == list(reversed(original))
    stack.undo()
    assert list(pw.curves.keys()) == original


# ---------------------------------------------------------------------------
# 占位删除（F34 两条路径）
# ---------------------------------------------------------------------------


def test_invalid_placeholder_delete_then_undo(curve_env):
    """占位菜单删除路径：撤销把占位放回字典原位。"""
    from src.core.data_types import InvalidCurveRef

    _, pw = curve_env
    stack = _stack(pw)
    pw.invalid_curves["ghost"] = InvalidCurveRef(var_name="ghost", color="gray")

    from src.ui.undo_commands import (
        InvalidRemoveCommand,
        push_undo_command,
    )

    position = list(pw.invalid_curves).index("ghost")
    push_undo_command(
        pw.window(),
        InvalidRemoveCommand(
            "删除占位 ghost", pw, "ghost", pw.invalid_curves["ghost"], position
        ),
    )
    del pw.invalid_curves["ghost"]
    pw._update_header_for_curves()
    pw.curves_changed.emit()

    assert "ghost" not in pw.invalid_curves
    assert stack.undo() is not None
    assert "ghost" in pw.invalid_curves
    assert pw.invalid_curves["ghost"].var_name == "ghost"


# ---------------------------------------------------------------------------
# 程序化触发不入栈
# ---------------------------------------------------------------------------


def test_programmatic_visibility_toggle_does_not_push(curve_env):
    """图例拖拽落位后的显隐恢复是程序化路径：不得入栈。"""
    _, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    pw._multi_curve_manager.toggle_curve_visibility_by_name(name, is_user=False)
    assert pw.curves[name].visible is False
    assert stack.undo_depth() == 0


def test_undo_stack_cleared_on_structural_action(curve_env):
    """结构性动作（清页）执行后栈清空。"""
    _, pw = curve_env
    stack = _stack(pw)
    from src.ui.undo_commands import (
        CurveRemoveCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    before = snapshot_plot_assets(pw)
    pw.remove_variables_from_plot([NAMES[0]])
    push_asset_command(pw.window(), pw, before, CurveRemoveCommand, "删除曲线")
    assert stack.undo_depth() == 1

    pw.window()._clear_undo_stack("清空当前页")
    assert stack.undo_depth() == 0
    assert stack.can_undo is False


# ---------------------------------------------------------------------------
# 样式 / 显示名 / 换算
# ---------------------------------------------------------------------------


def test_style_change_then_undo_restores(curve_env):
    """改色后撤销：颜色回到原值，pen 同步刷回。"""
    from src.ui.undo_commands import CurveStyleCommand, push_undo_command, style_state

    _, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    original = pw.curves[name].color

    before = {name: style_state(pw.curves[name])}
    assert pw._multi_curve_manager.apply_curve_color(name, "red")
    after = {name: style_state(pw.curves[name])}
    assert after != before
    push_undo_command(
        pw.window(), CurveStyleCommand(f"修改 {name} 颜色", pw, before, after)
    )

    assert stack.undo() is not None
    assert pw.curves[name].color == original


def test_display_name_change_then_undo_restores(curve_env):
    """改显示名后撤销：图例文字回到原值。"""
    dlg, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    before = {"display_name": pw.curves[name].display_name}

    edit = dlg.var_table.cellWidget(dlg._row_of_var(name), 2)
    edit.setText("自定义名")
    dlg._on_legend_name_changed(name, edit)
    assert pw.curves[name].display_name == "自定义名"
    assert stack.undo_depth() == 1

    stack.undo()
    assert pw.curves[name].display_name == before["display_name"]


def test_transform_change_then_undo_restores(curve_env):
    """改换算后撤销：factor / offset 回到原值，曲线数据重投影回原值。"""
    from src.ui.undo_commands import CurveDisplayCommand, push_undo_command

    dlg, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]
    before = {
        "factor": pw.curves[name].factor,
        "offset": pw.curves[name].offset,
    }
    y_before = pw.curves[name].y_data.copy()

    assert pw._multi_curve_manager.apply_curve_transform(name, 2.0, 1.0)
    after = {
        "factor": pw.curves[name].factor,
        "offset": pw.curves[name].offset,
    }
    push_undo_command(
        pw.window(), CurveDisplayCommand(f"修改 {name} 换算", pw, name, before, after)
    )
    assert stack.undo_depth() == 1

    stack.undo()
    assert pw.curves[name].factor == before["factor"]
    assert pw.curves[name].offset == before["offset"]
    assert pw.curves[name].y_data == pytest.approx(y_before)


def test_batch_color_reset_then_undo_restores(curve_env):
    """批量重排颜色后撤销：每条曲线颜色回到原值。"""
    from src.ui.undo_commands import (
        CurveColorResetCommand,
        push_undo_command,
    )

    dlg, pw = curve_env
    stack = _stack(pw)

    # 先统一改成红色，让「重排默认色」真的产生改动
    for name in list(pw.curves):
        pw._multi_curve_manager.apply_curve_color(name, "red")
    before = {name: ci.color for name, ci in pw.curves.items()}

    dlg.reset_curve_colors()
    after = {name: ci.color for name, ci in pw.curves.items()}
    assert after != before
    push_undo_command(
        pw.window(),
        CurveColorResetCommand("重排曲线颜色", pw, before, after),
    )

    stack.undo()
    assert {name: ci.color for name, ci in pw.curves.items()} == before


def test_style_and_display_commands_do_not_clobber_each_other(curve_env):
    """样式命令与显示命令各写各的字段：撤销顺序交错也不互相覆盖。"""
    from src.ui.undo_commands import (
        CurveDisplayCommand,
        CurveStyleCommand,
        push_undo_command,
        style_state,
    )

    _, pw = curve_env
    stack = _stack(pw)
    name = NAMES[0]

    # 先改样式，再改显示名
    style_before = {name: style_state(pw.curves[name])}
    pw._multi_curve_manager.apply_curve_color(name, "red")
    style_after = {name: style_state(pw.curves[name])}
    push_undo_command(
        pw.window(), CurveStyleCommand("改色", pw, style_before, style_after)
    )
    display_before = {"display_name": pw.curves[name].display_name}
    pw._multi_curve_manager.apply_curve_display_name(name, "新名")
    display_after = {"display_name": pw.curves[name].display_name}
    push_undo_command(
        pw.window(),
        CurveDisplayCommand("改名", pw, name, display_before, display_after),
    )

    stack.undo()  # 撤销改名
    assert pw.curves[name].display_name == display_before["display_name"]
    assert pw.curves[name].color == style_after[name]["color"], "撤销改名不得回退颜色"

    stack.undo()  # 撤销改色
    assert pw.curves[name].color == style_before[name]["color"]
    assert pw.curves[name].display_name == display_before["display_name"], (
        "撤销改色不得回退显示名"
    )
