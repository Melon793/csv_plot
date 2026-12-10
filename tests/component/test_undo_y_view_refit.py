"""撤销 / 重做回放后的 Y 视野兜底（offscreen）。

回放按 FR3 不还原 Y 视野，但回放前后的数据范围可能量级错位：删空后
limits 被重置成 (0, 1)、换算撤销后投影变回原始量纲。此时「还原用户视野」
物理上做不到，pyqtgraph 会按新 limits 把请求压宽并平移贴边，恢复出来的
曲线完全不可见（约 1.2 宽的窄条）。

``_refit_y_if_view_blind`` 只在视野与全量可见数据**毫无交集**时按数据重新
贴合；相交（哪怕只重叠一部分）一律不动 —— 恢复的曲线落在视野外属预期
（需求 B8）。删除 / 显隐 / demote 等非回放路径行为不变。

数据为合成数据（非真实采集文件）。
"""

import types

import numpy as np
import pandas as pd
import pytest

from tests.fixtures.waits import settle

X_MIN, X_MAX, N = 0.0, 200.0, 201


def _x():
    return np.linspace(X_MIN, X_MAX, N)


def _y_high():
    """100~140：与删空后的 reset 视野 (-0.1, 1.1) 毫无交集。"""
    return np.linspace(100.0, 140.0, N)


def _y_a():
    return np.linspace(35.0, 36.2, N)


def _y_b():
    return np.linspace(0.0, 130.0, N)


_SERIES = {"high": _y_high, "a": _y_a, "b": _y_b}


@pytest.fixture()
def make_plot(plot_factory, qapp):
    def _make(curves):
        df = pd.DataFrame({"high": _y_high(), "a": _y_a(), "b": _y_b()})
        pw = plot_factory(df)
        host = pw.window()
        host.loader = types.SimpleNamespace(var_names=["high", "a", "b"], units={})
        pw.resize(800, 600)
        pw.show()
        for name in curves:
            assert pw.add_variable_to_plot(
                name, x_values=_x(), y_values=_SERIES[name]()
            )
        settle()
        return pw, host

    return _make


def _view_y(pw):
    return tuple(float(v) for v in pw.view_box.viewRange()[1])


def _push_transform(pw, host, name, factor, offset):
    from src.ui.undo_commands import CurveDisplayCommand, push_undo_command

    ci = pw.curves[name]
    before = {"factor": ci.factor, "offset": ci.offset}
    assert pw._multi_curve_manager.apply_curve_transform(name, factor, offset)
    after = {"factor": ci.factor, "offset": ci.offset}
    push_undo_command(
        host, CurveDisplayCommand(f"修改 {name} 换算", pw, name, before, after)
    )


# ---------------------------------------------------------------------------
# 回放兜底：视野与恢复后数据毫无交集 → 贴合数据
# ---------------------------------------------------------------------------


def test_undo_after_emptying_refits_to_restored_data(make_plot):
    """删空 → undo：视野贴合恢复的数据，而非贴边窄条。"""
    from src.ui.undo_commands import (
        CurveRemoveCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    pw, host = make_plot(["high"])
    before = snapshot_plot_assets(pw)
    pw.remove_variable_from_plot("high")
    push_asset_command(host, pw, before, CurveRemoveCommand, "删除曲线 high")
    settle()
    assert _view_y(pw)[1] < 2.0, "删空后视野应回到 reset 的 (0, 1) 量级"

    assert host.undo_stack.undo() is not None
    settle()

    assert _view_y(pw) == pytest.approx([96.0, 144.0], abs=1e-6)
    assert bool(pw.view_box.state["autoRange"][1]) is False, "未开跟随场景不得被打开"


def test_undo_transform_refits_to_restored_data(make_plot):
    """换算撤销：投影回到原始量纲后视野贴合数据，而非贴边窄条。"""
    pw, host = make_plot(["high"])
    pw.view_box.setYRange(100.0, 110.0, padding=0)
    settle()
    _push_transform(pw, host, "high", 0.01, 0.0)
    settle()
    assert _view_y(pw)[1] < 2.0, "应用换算后视野应落在新投影量纲"

    assert host.undo_stack.undo() is not None
    settle()

    assert _view_y(pw) == pytest.approx([96.0, 144.0], abs=1e-6)


def test_invalid_replace_redo_refits_to_restored_data(make_plot):
    """占位替换 redo：undo 把曲线撤空后 redo 回来，视野贴合数据。"""
    from src.core.data_types import InvalidCurveRef
    from src.ui.undo_commands import (
        InvalidReplaceCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    pw, host = make_plot([])
    pw.invalid_curves["high"] = InvalidCurveRef(var_name="high", color="gray")
    pw._update_header_for_curves()
    before = snapshot_plot_assets(pw)
    assert pw.add_variable_to_plot("high", x_values=_x(), y_values=_y_high())
    pw.invalid_curves.pop("high", None)
    pw._update_header_for_curves()
    push_asset_command(host, pw, before, InvalidReplaceCommand, "替换变量 high")
    settle()

    assert host.undo_stack.undo() is not None
    settle()
    assert _view_y(pw)[1] < 2.0, "undo 撤空曲线后视野应回到 reset 量级"

    assert host.undo_stack.redo() is not None
    settle()

    assert _view_y(pw) == pytest.approx([96.0, 144.0], abs=1e-6)


# ---------------------------------------------------------------------------
# 不动手的场景
# ---------------------------------------------------------------------------


def test_undo_keeps_view_when_it_overlaps_restored_data(make_plot):
    """B8：视野与恢复后的数据有交集 → 视野原样保留（恢复的曲线在视野外属预期）。"""
    from src.ui.undo_commands import (
        CurveRemoveCommand,
        push_asset_command,
        snapshot_plot_assets,
    )

    pw, host = make_plot(["a", "b"])
    before = snapshot_plot_assets(pw)
    pw.remove_variable_from_plot("b")
    push_asset_command(host, pw, before, CurveRemoveCommand, "删除曲线 b")
    settle()
    view_before_undo = _view_y(pw)

    assert host.undo_stack.undo() is not None
    settle()

    assert _view_y(pw) == pytest.approx(view_before_undo, abs=1e-6)


def test_auto_range_follow_survives_transform_undo(make_plot):
    """Y 跟随开着时兜底必须让路：setYRange 会静默关掉跟随（P1-N）。"""
    pw, host = make_plot(["high"])
    vb = pw.view_box
    vb.enableAutoRange(axis=vb.YAxis)
    vb.updateAutoRange()
    settle()
    assert vb.state["autoRange"][1]

    _push_transform(pw, host, "high", 0.01, 0.0)
    settle()

    assert host.undo_stack.undo() is not None
    settle()

    assert vb.state["autoRange"][1], "回放兜底把用户显式开启的 Y 跟随关掉了"


def test_auto_range_follow_survives_delete_empty_undo(make_plot):
    """删空 → undo：删空阶段的 _reset_plot_limits 不得废除 Ctrl+Y 跟随标记。"""
    from src.ui.undo_commands import (
        CurveRemoveCommand,
        push_asset_command,
        snapshot_plot_assets,
    )
    from src.ui.widgets.axis_manager import set_y_autorange

    pw, host = make_plot(["high"])
    vb = pw.view_box
    set_y_autorange(vb)
    settle()
    assert bool(vb.state["autoRange"][1]) is True

    before = snapshot_plot_assets(pw)
    pw.remove_variable_from_plot("high")
    push_asset_command(host, pw, before, CurveRemoveCommand, "删除曲线 high")
    settle()
    assert bool(vb.state["autoRange"][1]) is True, "删空阶段把 Y 跟随标记关掉了"

    assert host.undo_stack.undo() is not None
    settle()

    assert bool(vb.state["autoRange"][1]) is True, "撤销后 Y 跟随标记未恢复"
    vb.updateAutoRange()  # 离屏无真实 paint：手动消费排队的 auto-range
    y0, y1 = _view_y(pw)
    assert y0 < 100.0 and y1 > 140.0, f"Y 跟随未贴合恢复的数据: {y0}~{y1}"


def test_auto_range_follow_survives_delete_undo_redo_undo(make_plot):
    """回放回空（redo）同样经 _reset_plot_limits，标记不得在循环中丢失。"""
    from src.ui.undo_commands import (
        CurveRemoveCommand,
        push_asset_command,
        snapshot_plot_assets,
    )
    from src.ui.widgets.axis_manager import set_y_autorange

    pw, host = make_plot(["high"])
    vb = pw.view_box
    set_y_autorange(vb)
    settle()

    before = snapshot_plot_assets(pw)
    pw.remove_variable_from_plot("high")
    push_asset_command(host, pw, before, CurveRemoveCommand, "删除曲线 high")
    settle()

    assert host.undo_stack.undo() is not None
    settle()
    assert host.undo_stack.redo() is not None
    settle()
    assert bool(vb.state["autoRange"][1]) is True, "redo 回空把 Y 跟随标记关掉了"

    assert host.undo_stack.undo() is not None
    settle()
    assert bool(vb.state["autoRange"][1]) is True
    vb.updateAutoRange()
    y0, y1 = _view_y(pw)
    assert y0 < 100.0 and y1 > 140.0, f"Y 跟随未贴合恢复的数据: {y0}~{y1}"


def test_remove_path_still_clamps_to_remaining_limits(make_plot):
    """非回放路径不受影响：删除后视野仍按 pyqtgraph 钳制回剩余 limits。"""
    pw, _ = make_plot(["a", "b"])
    pw.view_box.setYRange(60.0, 70.0, padding=0)
    settle()

    pw.remove_variable_from_plot("b")
    settle()

    assert _view_y(pw) == pytest.approx([34.4, 36.8], abs=1e-3)
