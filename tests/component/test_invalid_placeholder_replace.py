"""P2-09：异名占位替换保留线型/符号策略与失败局部回滚（offscreen）。

真实 plot_widget / plot_factory + 真实右键菜单分发（QMenu 替身同
test_invalid_curve_ui._fake_menu_env），pick 对话框用 monkeypatch 替身。

钉住：
- 异名替换后公开 apply 真执行、字段 + 真实 pen width/style + marker opts
  与 resolve_line_pen/resolve_symbol_show 一致；高亮条件一致；
- 颜色/显示名/换算/隐藏偏好保留；一次成功命令 + 一次回执，undo/redo 往返；
- None/AUTO 不调用公开 apply，仅一个非默认只调用对应入口；
- add False、apply False/抛异常、内部吞异常（公开 apply 仍 True）均不删占位
  且完整恢复旧资产；restore False 明确 warn；
- 失败局部回滚不取消同 plot 无关 pending、不递增 _clear_epoch；
- 默认 True 的撤销仍按旧契约取消 pending 并递增 _clear_epoch。
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QDialog, QMessageBox

from src.core.data_types import (
    InvalidCurveRef,
    LINE_PRESET_AUTO,
    LINE_PRESET_BOLD,
    LINE_PRESET_DASH,
    LINE_PRESET_DOT,
    SYMBOL_POLICY_AUTO,
    SYMBOL_POLICY_OFF,
    SYMBOL_POLICY_ON,
    resolve_line_pen,
    resolve_symbol_show,
)
from src.ui import undo_commands as undo_commands_module
from src.ui.dialogs.variable_picker import VariablePickerDialog
from src.ui.plot_add_coordinator import PlotAddCoordinator
from tests.component.test_plot_add_coordinator import _AsyncFakeLoader

_PEN_STYLE = {
    "solid": Qt.PenStyle.SolidLine,
    "dash": Qt.PenStyle.DashLine,
    "dot": Qt.PenStyle.DotLine,
}


# ---------------------------------------------------------------------------
# 替身 / 通用夹具
# ---------------------------------------------------------------------------


def _fake_menu_env(monkeypatch, choose_text=None):
    """QMenu 替身本体同 test_invalid_curve_ui._fake_menu_env。"""
    menus = []

    class _FakeAction:
        def __init__(self, text):
            self.text = text
            self.enabled = True

        def setEnabled(self, enabled):
            self.enabled = bool(enabled)

    class _FakeMenu:
        def __init__(self, parent=None):
            self._acts = []
            menus.append(self)

        def addAction(self, text):
            act = _FakeAction(text)
            self._acts.append(act)
            return act

        def addSeparator(self):
            self._acts.append(_FakeAction(""))

        def actions(self):
            return list(self._acts)

        def exec(self, pos=None):
            if choose_text is None:
                return None
            for act in self._acts:
                if act.text == choose_text and act.enabled:
                    return act
            return None

        def deleteLater(self):
            pass

    import src.ui.widgets.plot_ui_manager as pum

    monkeypatch.setattr(pum, "QMenu", _FakeMenu)
    return menus


@pytest.fixture()
def modal_spy(monkeypatch):
    """任何 QMessageBox 静态框 / QDialog.exec 都只记录，绝不进模态事件循环。"""
    calls = []

    for kind in ("information", "warning", "critical", "question"):
        def make_recorder(k):
            def recorder(parent, title, text, *args, **kwargs):
                calls.append((k, title, text))
                if k == "question":
                    return QMessageBox.StandardButton.No
                return QMessageBox.StandardButton.Ok

            return recorder

        monkeypatch.setattr(QMessageBox, kind, staticmethod(make_recorder(kind)))
    monkeypatch.setattr(
        QDialog,
        "exec",
        lambda self: calls.append(("dialog", "", str(type(self)))) or QDialog.DialogCode.Rejected,
    )
    return calls


@pytest.fixture()
def async_coordinator():
    """真实 PlotAddCoordinator + 线程收尾（先放 gate 再 shutdown）。"""
    created = []
    gates = []

    def _make(host, loader, gate):
        host.loader = loader
        host._data_version = 0
        coordinator = PlotAddCoordinator(host)
        host.plot_add_coordinator = coordinator
        created.append(coordinator)
        gates.append(gate)
        return coordinator

    yield _make

    for gate in gates:
        gate.set()
    for coordinator in created:
        try:
            coordinator.shutdown(timeout_ms=1000)
        finally:
            coordinator.finish_retire_cleanup()


def _df(with_text: bool = False) -> pd.DataFrame:
    data = {
        "a": [1.0, 2.0, 3.0, 4.0, 5.0],
        "b": [5.0, 4.5, 3.5, 2.5, 1.0],
        "c": [2.0, 4.0, 6.0, 8.0, 10.0],
    }
    if with_text:
        data["txt"] = ["x", "y", "z", "w", "v"]
    return pd.DataFrame(data)


def _ref(**overrides) -> InvalidCurveRef:
    """非默认旧占位：颜色/显示名/换算/隐藏与样式策略都可被替换覆盖。"""
    fields = dict(
        var_name="ghost",
        color="red",
        visible_preference=False,
        display_name="自定义占位",
        factor=2.0,
        offset=-1.0,
        line_preset=LINE_PRESET_AUTO,
        symbol_policy=SYMBOL_POLICY_AUTO,
    )
    fields.update(overrides)
    return InvalidCurveRef(**fields)


def _prepare_plot(
    plot_factory,
    monkeypatch,
    chosen,
    *,
    df=None,
    ref=None,
    existing_a=True,
):
    pw = plot_factory(df if df is not None else _df())
    host = pw.window()
    host.loader = SimpleNamespace(var_names=list(pw.data.columns), units={})
    if existing_a:
        assert pw.add_variable_to_plot("a", quiet=True, announce_step=False)
        mcm = pw._multi_curve_manager
        assert mcm.apply_curve_line_preset("a", LINE_PRESET_DOT)
        assert mcm.apply_curve_symbol_policy("a", SYMBOL_POLICY_OFF)
    if ref is not None:
        pw.invalid_curves[ref.var_name] = ref
        pw._update_header_for_curves()
    broadcasts: list[tuple[str, str]] = []
    host._broadcast = lambda text, level="info": broadcasts.append((text, level))
    monkeypatch.setattr(
        VariablePickerDialog,
        "pick",
        classmethod(lambda cls, names, parent=None, **kw: chosen),
    )
    _fake_menu_env(monkeypatch, choose_text="替换变量…")
    return pw, host, broadcasts


def _trigger(pw, var_name="ghost"):
    pw.legend_label._exec_invalid_menu(var_name, QPoint(0, 0))


def _spy_public_applies(pw, monkeypatch):
    """包住公开 apply 入口：记录参数与真实返回值，同时保留原行为。"""
    mcm = pw._multi_curve_manager
    line_calls: list[tuple] = []
    symbol_calls: list[tuple] = []
    orig_line = mcm.apply_curve_line_preset
    orig_symbol = mcm.apply_curve_symbol_policy

    def line_spy(var_name, preset):
        result = orig_line(var_name, preset)
        line_calls.append((var_name, preset, result))
        return result

    def symbol_spy(var_name, policy):
        result = orig_symbol(var_name, policy)
        symbol_calls.append((var_name, policy, result))
        return result

    monkeypatch.setattr(mcm, "apply_curve_line_preset", line_spy)
    monkeypatch.setattr(mcm, "apply_curve_symbol_policy", symbol_spy)
    return line_calls, symbol_calls


def _capture_new_curve(pw, monkeypatch, var_name):
    """add 成功瞬间抓住新 CurveInfo，供失败后断言它已离开 models/scene。"""
    added = []
    orig_add = pw.add_variable_to_plot

    def spy(*args, **kwargs):
        result = orig_add(*args, **kwargs)
        if result and var_name in pw.curves:
            added.append(pw.curves[var_name])
        return result

    monkeypatch.setattr(pw, "add_variable_to_plot", spy)
    return added


def _inject_curve_method_fault(pw, monkeypatch, var_name, method_name):
    """add 成功后给新曲线的某个落笔方法装炸弹（原 _apply_curve_style 会吞掉）。"""
    installed = []
    orig_add = pw.add_variable_to_plot

    def spy(*args, **kwargs):
        result = orig_add(*args, **kwargs)
        if result and var_name in pw.curves:
            curve = pw.curves[var_name].curve
            installed.append(curve)

            def boom(*_a, **_k):
                raise RuntimeError(f"injected {method_name} failure")

            monkeypatch.setattr(curve, method_name, boom)
        return result

    monkeypatch.setattr(pw, "add_variable_to_plot", spy)
    return installed


def _assert_effective_style(
    pw, name, *, preset=LINE_PRESET_AUTO, policy=SYMBOL_POLICY_AUTO
) -> None:
    """字段与真实绘制状态都从实际 ci / 当前 view_range / resolve 核对。"""
    ci = pw.curves[name]
    assert ci.line_preset == preset
    assert ci.symbol_policy == policy
    x_min, x_max = pw.view_box.viewRange()[0]
    show = resolve_symbol_show(ci, x_max - x_min)
    highlighted = bool(ci.visible) and name in (getattr(pw, "_legend_selection", ()) or ())
    width, style = resolve_line_pen(ci, show, highlighted)

    curve = ci.curve
    pen = curve.opts["pen"]
    assert pen.widthF() == pytest.approx(float(width))
    assert pen.style() == _PEN_STYLE[style]
    expected_color = QColor(ci.color)
    assert pen.color().name() == expected_color.name()
    assert bool(curve.isVisible()) is bool(ci.visible)

    if show:
        assert getattr(curve, "_has_symbols", None) is True, (
            f"应显示 marker 但 _has_symbols={getattr(curve, '_has_symbols', None)!r}"
        )
        assert curve.opts.get("symbol") == "s"
        assert float(curve.opts.get("symbolSize")) == pytest.approx(float(width + 2))
        assert curve.opts["symbolPen"].color().name() == expected_color.name()
        assert curve.opts["symbolBrush"].color().name() == expected_color.name()
    else:
        assert getattr(curve, "_has_symbols", None) is False
        assert curve.opts.get("symbol") is None


def _assert_non_style_prefs(ci: InvalidCurveRef | object) -> None:
    assert ci.color == "red"
    assert ci.display_name == "自定义占位"
    assert ci.factor == 2.0
    assert ci.offset == -1.0
    assert ci.visible is False
    assert np.allclose(ci.y_data, ci.y_raw * ci.factor + ci.offset)
    assert bool(ci.curve.isVisible()) is False


def _assert_old_curve_intact(pw, old_a) -> None:
    assert pw.curves["a"] is old_a
    assert list(pw.curves) == ["a"]
    _assert_effective_style(pw, "a", preset=LINE_PRESET_DOT, policy=SYMBOL_POLICY_OFF)


# ---------------------------------------------------------------------------
# 成功路径：样式、偏好、一次命令、undo/redo
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy", [SYMBOL_POLICY_ON, SYMBOL_POLICY_OFF], ids=["symbol-on", "symbol-off"]
)
@pytest.mark.parametrize(
    "preset",
    [LINE_PRESET_BOLD, LINE_PRESET_DASH, LINE_PRESET_DOT],
    ids=["bold", "dash", "dot"],
)
def test_replace_carries_placeholder_styles_and_undo_redo(
    plot_factory, monkeypatch, preset, policy
):
    ref = _ref(line_preset=preset, symbol_policy=policy)
    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    stack = host.undo_stack
    old_a = pw.curves["a"]
    old_keys = list(pw.curves)

    line_calls, symbol_calls = _spy_public_applies(pw, monkeypatch)
    _trigger(pw)

    # 字段 + 真实 pen width/style + marker opts 与 resolve 一致
    assert "ghost" not in pw.invalid_curves
    assert "b" not in pw.invalid_curves
    assert "b" in pw.curves
    new_b = pw.curves["b"]
    assert new_b is not old_a
    assert new_b.curve.scene() is not None
    _assert_effective_style(pw, "b", preset=preset, policy=policy)
    _assert_non_style_prefs(new_b)

    # 键集合只多本次新增；其它曲线原对象未换
    assert list(pw.curves) == old_keys + ["b"]
    assert pw.curves["a"] is old_a
    _assert_effective_style(pw, "a", preset=LINE_PRESET_DOT, policy=SYMBOL_POLICY_OFF)

    # 两个公开入口各一次且成功；没有把 AUTO/未请求的入口也调一遍
    assert line_calls == [("b", preset, True)]
    assert symbol_calls == [("b", policy, True)]
    assert broadcasts == [("已替换占位 ghost → b", "info")]
    assert stack.undo_depth() == 1
    assert stack.peek_undo_label() == "替换占位 ghost → b"

    # undo：回旧占位/旧样式/显隐；b 及场景项退出，不产生新命令
    assert stack.undo() is not None
    assert stack.undo_depth() == 0 and stack.redo_depth() == 1
    assert "b" not in pw.curves
    assert "ghost" in pw.invalid_curves
    assert pw.invalid_curves["ghost"] is ref
    assert ref.line_preset == preset and ref.symbol_policy == policy
    assert pw.curves["a"] is old_a
    _assert_effective_style(pw, "a", preset=LINE_PRESET_DOT, policy=SYMBOL_POLICY_OFF)
    assert new_b.curve.scene() is None
    assert new_b.curve not in pw.plot_item.items

    # redo：同样恢复 b 的字段/真实样式/隐藏显示，且旧占位仍不在
    assert stack.redo() is not None
    assert stack.undo_depth() == 1 and stack.redo_depth() == 0
    assert "b" in pw.curves and pw.curves["b"] is new_b
    assert "ghost" not in pw.invalid_curves
    _assert_effective_style(pw, "b", preset=preset, policy=policy)
    _assert_non_style_prefs(pw.curves["b"])
    assert pw.curves["a"] is old_a
    _assert_effective_style(pw, "a", preset=LINE_PRESET_DOT, policy=SYMBOL_POLICY_OFF)
    # 无重复命令/双调用/重复回执
    assert line_calls == [("b", preset, True)]
    assert symbol_calls == [("b", policy, True)]
    assert broadcasts == [("已替换占位 ghost → b", "info")]
    assert stack.undo_depth() == 1


@pytest.mark.parametrize(
    ("visible", "selected", "highlighted"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
    ids=["visible-selected", "visible-unselected", "hidden-selected"],
)
def test_effect_check_uses_same_highlight_condition(
    plot_factory, monkeypatch, visible, selected, highlighted
):
    ref = _ref(
        line_preset=LINE_PRESET_DASH,
        symbol_policy=SYMBOL_POLICY_OFF,
        visible_preference=visible,
    )
    pw, _host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    if selected:
        pw._legend_selection = {"b"}
    _trigger(pw)

    ci = pw.curves["b"]
    assert "ghost" not in pw.invalid_curves
    x_min, x_max = pw.view_box.viewRange()[0]
    show = resolve_symbol_show(ci, x_max - x_min)
    actual_hl = bool(ci.visible) and "b" in pw._legend_selection
    width, style = resolve_line_pen(ci, show, actual_hl)
    assert actual_hl is highlighted
    expected_width = 4 if highlighted else 2
    assert width == expected_width
    assert style == "dash"
    _assert_effective_style(pw, "b", preset=LINE_PRESET_DASH, policy=SYMBOL_POLICY_OFF)
    assert ci.curve.opts["pen"].widthF() == expected_width
    assert broadcasts == [("已替换占位 ghost → b", "info")]


@pytest.mark.parametrize(
    ("preset", "policy"),
    [(None, None), (LINE_PRESET_AUTO, SYMBOL_POLICY_AUTO)],
    ids=["none", "auto"],
)
def test_auto_or_none_styles_do_not_call_apply(plot_factory, monkeypatch, preset, policy):
    ref = _ref(line_preset=preset, symbol_policy=policy)
    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    line_calls, symbol_calls = _spy_public_applies(pw, monkeypatch)
    _trigger(pw)

    assert "ghost" not in pw.invalid_curves and "b" in pw.curves
    assert pw.curves["b"].line_preset == LINE_PRESET_AUTO
    assert pw.curves["b"].symbol_policy == SYMBOL_POLICY_AUTO
    assert line_calls == [] and symbol_calls == []
    assert broadcasts == [("已替换占位 ghost → b", "info")]
    assert host.undo_stack.undo_depth() == 1


@pytest.mark.parametrize(
    ("preset", "policy", "want_line", "want_symbol"),
    [
        (LINE_PRESET_BOLD, SYMBOL_POLICY_AUTO, True, False),
        (None, SYMBOL_POLICY_OFF, False, True),
    ],
    ids=["only-line-bold", "only-symbol-off"],
)
def test_only_non_default_style_entry_is_called(
    plot_factory, monkeypatch, preset, policy, want_line, want_symbol
):
    ref = _ref(line_preset=preset, symbol_policy=policy)
    pw, _host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    line_calls, symbol_calls = _spy_public_applies(pw, monkeypatch)
    _trigger(pw)

    norm_preset = preset or LINE_PRESET_AUTO
    assert line_calls == ([("b", preset, True)] if want_line else [])
    assert symbol_calls == ([("b", policy, True)] if want_symbol else [])
    assert "ghost" not in pw.invalid_curves
    _assert_effective_style(pw, "b", preset=norm_preset, policy=policy)
    assert broadcasts == [("已替换占位 ghost → b", "info")]


def test_same_name_revival_does_not_double_apply(plot_factory, monkeypatch):
    """同名复活仍走 add 内部原子恢复，不重复调公开 apply / 不多推命令。"""
    ref = _ref(
        var_name="a",
        color="green",
        visible_preference=False,
        display_name="复活名",
        factor=3.0,
        offset=2.0,
        line_preset=LINE_PRESET_DASH,
        symbol_policy=SYMBOL_POLICY_ON,
    )
    pw, host, broadcasts = _prepare_plot(
        plot_factory, monkeypatch, "a", ref=ref, existing_a=False
    )
    line_calls, symbol_calls = _spy_public_applies(pw, monkeypatch)
    _trigger(pw, "a")

    assert "a" not in pw.invalid_curves and "a" in pw.curves
    ci = pw.curves["a"]
    assert ci.color == "green"
    assert ci.visible is False
    assert ci.display_name == "复活名"
    assert ci.factor == 3.0 and ci.offset == 2.0
    assert ci.line_preset == LINE_PRESET_DASH
    assert ci.symbol_policy == SYMBOL_POLICY_ON
    _assert_effective_style(
        pw, "a", preset=LINE_PRESET_DASH, policy=SYMBOL_POLICY_ON
    )
    assert ci.curve.isVisible() is False
    # add 内部只委托 _apply_curve_style；不重复调本次新增的两个公开 apply
    assert line_calls == [] and symbol_calls == []
    assert broadcasts == [("已替换占位 a → a", "info")]
    assert host.undo_stack.undo_depth() == 1

    assert host.undo_stack.undo() is not None
    assert "a" not in pw.curves and pw.invalid_curves["a"] is ref
    assert host.undo_stack.redo() is not None
    assert "a" in pw.curves and "a" not in pw.invalid_curves
    _assert_effective_style(
        pw, "a", preset=LINE_PRESET_DASH, policy=SYMBOL_POLICY_ON
    )
    assert line_calls == [] and symbol_calls == []
    assert broadcasts == [("已替换占位 a → a", "info")]
    assert host.undo_stack.undo_depth() == 1


# ---------------------------------------------------------------------------
# 失败路径：add 失败、公开 apply 失败/抛、内部吞异常、restore False
# ---------------------------------------------------------------------------


def test_add_failure_keeps_placeholder_without_modal(
    plot_factory, monkeypatch, modal_spy
):
    ref = _ref(line_preset=LINE_PRESET_BOLD, symbol_policy=SYMBOL_POLICY_ON)
    pw, host, broadcasts = _prepare_plot(
        plot_factory, monkeypatch, "txt", df=_df(with_text=True), ref=ref
    )
    line_calls, symbol_calls = _spy_public_applies(pw, monkeypatch)
    old_a = pw.curves["a"]
    _trigger(pw)

    assert "ghost" in pw.invalid_curves and pw.invalid_curves["ghost"] is ref
    assert "txt" not in pw.curves
    _assert_old_curve_intact(pw, old_a)
    assert line_calls == [] and symbol_calls == []
    assert host.undo_stack.undo_depth() == 0
    assert broadcasts[-1][1] == "warn"
    assert "替换失败" in broadcasts[-1][0]
    assert not any("已替换占位" in text for text, _level in broadcasts)
    # quiet 下 add 失败不弹模态
    assert modal_spy == []
    assert getattr(pw, "_batch_adding", False) is False


@pytest.mark.parametrize("original_batch", [False, True], ids=["batch-off", "batch-on"])
@pytest.mark.parametrize(
    "fault",
    ["line_false", "line_raise", "symbol_false", "symbol_raise"],
)
def test_public_apply_failure_rolls_back_whole_plot_assets(
    plot_factory, monkeypatch, original_batch, fault
):
    ref = _ref(line_preset=LINE_PRESET_BOLD, symbol_policy=SYMBOL_POLICY_ON)
    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    captures = _capture_new_curve(pw, monkeypatch, "b")
    mcm = pw._multi_curve_manager

    if fault == "line_false":
        monkeypatch.setattr(mcm, "apply_curve_line_preset", lambda *_a, **_k: False)
    elif fault == "line_raise":
        def line_boom(*_a, **_k):
            raise RuntimeError("injected line apply")

        monkeypatch.setattr(mcm, "apply_curve_line_preset", line_boom)
    elif fault == "symbol_false":
        monkeypatch.setattr(mcm, "apply_curve_symbol_policy", lambda *_a, **_k: False)
    else:
        def symbol_boom(*_a, **_k):
            raise RuntimeError("injected symbol apply")

        monkeypatch.setattr(mcm, "apply_curve_symbol_policy", symbol_boom)

    old_a = pw.curves["a"]
    old_keys = list(pw.curves)
    old_epoch = pw._clear_epoch
    pw._batch_adding = original_batch
    _trigger(pw)

    # 旧占位原对象保留，新曲线/场景项已消失，旧曲线对象与样式仍在
    assert "ghost" in pw.invalid_curves and pw.invalid_curves["ghost"] is ref
    assert ref.line_preset == LINE_PRESET_BOLD and ref.symbol_policy == SYMBOL_POLICY_ON
    assert "b" not in pw.curves
    assert list(pw.curves) == old_keys
    _assert_old_curve_intact(pw, old_a)
    assert len(captures) == 1
    assert captures[0].curve.scene() is None
    assert captures[0].curve not in pw.plot_item.items
    assert captures[0] is not old_a

    # 批窗口原值恢复、epoch 不增；无成功命令/成功回执
    assert pw._batch_adding is original_batch
    assert pw._clear_epoch == old_epoch
    assert host.undo_stack.undo_depth() == 0
    assert broadcasts == [
        ("替换失败：b 样式未能应用，已恢复占位 ghost", "warn")
    ]
    assert not any("已替换占位" in text for text, _level in broadcasts)


@pytest.mark.parametrize("original_batch", [False, True], ids=["batch-off", "batch-on"])
@pytest.mark.parametrize("fault", ["setPen", "setSymbol"])
def test_swallowed_style_exception_public_true_is_detected_and_rolled_back(
    plot_factory, monkeypatch, original_batch, fault
):
    """公开 apply 返回 True，但 _apply_curve_style 内部吞异常真实样式未变。"""
    if fault == "setPen":
        # 纯 pen 失效：期望 bold 宽 4，实际仍是默认 auto 细 1
        ref = _ref(line_preset=LINE_PRESET_BOLD, symbol_policy=SYMBOL_POLICY_AUTO)
        want_line = [("b", LINE_PRESET_BOLD, True)]
        want_symbol = []
    else:
        # 纯 marker 失效：pen 经第二次 apply 已对，但 _has_symbols/opts 仍带点
        ref = _ref(line_preset=LINE_PRESET_DASH, symbol_policy=SYMBOL_POLICY_OFF)
        want_line = [("b", LINE_PRESET_DASH, True)]
        want_symbol = [("b", SYMBOL_POLICY_OFF, True)]

    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    line_calls, symbol_calls = _spy_public_applies(pw, monkeypatch)
    curves = _inject_curve_method_fault(pw, monkeypatch, "b", fault)
    old_a = pw.curves["a"]
    old_keys = list(pw.curves)
    old_epoch = pw._clear_epoch
    pw._batch_adding = original_batch
    _trigger(pw)

    # 公开 apply 都报告成功（证明仅靠 bool 会漏检）
    assert line_calls == want_line
    assert symbol_calls == want_symbol
    # 实效核对识别失败 → 没删占位、没入栈、没有成功 say，全部回滚
    assert "ghost" in pw.invalid_curves and pw.invalid_curves["ghost"] is ref
    assert "b" not in pw.curves
    assert list(pw.curves) == old_keys
    _assert_old_curve_intact(pw, old_a)
    assert len(curves) == 1
    assert curves[0].scene() is None
    assert curves[0] not in pw.plot_item.items
    assert pw._batch_adding is original_batch
    assert pw._clear_epoch == old_epoch
    assert host.undo_stack.undo_depth() == 0
    assert broadcasts == [
        ("替换失败：b 样式未能应用，已恢复占位 ghost", "warn")
    ]
    assert not any("已替换占位" in text for text, _level in broadcasts)


def test_restore_false_is_reported_as_incomplete_rollback(plot_factory, monkeypatch):
    ref = _ref(line_preset=LINE_PRESET_BOLD, symbol_policy=SYMBOL_POLICY_AUTO)
    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    mcm = pw._multi_curve_manager
    monkeypatch.setattr(mcm, "apply_curve_line_preset", lambda *_a, **_k: False)
    restore_calls = []

    def fake_restore(pw_arg, assets, **kwargs):
        restore_calls.append((pw_arg, assets, kwargs))
        return False

    monkeypatch.setattr(
        undo_commands_module, "restore_plot_assets", fake_restore
    )
    old_a = pw.curves["a"]
    old_epoch = pw._clear_epoch
    _trigger(pw)

    assert len(restore_calls) == 1
    called_pw, assets, kwargs = restore_calls[0]
    assert called_pw is pw
    assert kwargs.get("cancel_pending") is False
    assert assets.curves["a"] is old_a
    assert "ghost" in assets.invalid
    assert host.undo_stack.undo_depth() == 0
    assert pw._clear_epoch == old_epoch
    assert getattr(pw, "_batch_adding", False) is False
    assert broadcasts[-1][1] == "warn"
    text = broadcasts[-1][0]
    assert "回滚刷新未完成" in text
    assert "部分状态可能未恢复" in text
    assert "已替换占位" not in text
    assert not any("已替换占位" in msg for msg, _level in broadcasts)


# ---------------------------------------------------------------------------
# 异步 pending 契约：局部回滚不取消；默认 True 撤销仍然取消
# ---------------------------------------------------------------------------


def test_failed_replace_rollback_keeps_same_plot_pending_alive(
    plot_factory, monkeypatch, async_coordinator
):
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0, 2.0],
        {"later": [3.0, 4.0, 5.0], "b": [2.0, 1.0, 0.0]},
        gate=gate,
    )
    ref = _ref(line_preset=LINE_PRESET_BOLD, symbol_policy=SYMBOL_POLICY_ON)
    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    pw.plot_context.loader = loader
    coordinator = async_coordinator(host, loader, gate)
    old_a = pw.curves["a"]
    old_keys = list(pw.curves)
    old_epoch = pw._clear_epoch
    old_color_index = pw.current_color_index
    mcm = pw._multi_curve_manager
    style_attempts = []

    def deny_symbol(name, policy):
        style_attempts.append((name, policy))
        return False

    monkeypatch.setattr(mcm, "apply_curve_symbol_policy", deny_symbol)

    # 同 plot 的无关异步读取被 gate 卡在途
    result = coordinator.submit(pw, ["later"], loader=loader)
    assert result.accepted is True
    assert loader.read_started.wait(2.0)
    assert coordinator.is_pending(pw, "later") is True
    assert coordinator.pending_count() == 1

    _trigger(pw)

    # b 风格失败，局部回滚不碰同 plot 无关 pending / 清空代次
    assert "ghost" in pw.invalid_curves and pw.invalid_curves["ghost"] is ref
    assert "b" not in pw.curves
    assert list(pw.curves) == old_keys
    _assert_old_curve_intact(pw, old_a)
    assert coordinator.is_pending(pw, "later") is True
    assert coordinator.pending_count() == 1
    assert pw._clear_epoch == old_epoch
    assert pw.current_color_index == old_color_index
    assert host.undo_stack.undo_depth() == 0
    # 确实是样式 apply False 触发回滚，而非 add 失败
    assert style_attempts == [("b", SYMBOL_POLICY_ON)]
    assert broadcasts == [("替换失败：b 样式未能应用，已恢复占位 ghost", "warn")]

    # gate 放开后原来的 pending 仍能正常完成、写入同一 plot
    gate.set()
    assert coordinator.wait_idle(5000)
    assert coordinator.pending_count() == 0
    assert "later" in pw.curves
    assert "b" not in pw.curves
    assert "ghost" in pw.invalid_curves and pw.invalid_curves["ghost"] is ref
    assert pw.curves["a"] is old_a


def test_default_true_undo_still_cancels_pending_and_increments_epoch(
    plot_factory, monkeypatch, async_coordinator
):
    gate = threading.Event()
    loader = _AsyncFakeLoader(
        [0.0, 1.0, 2.0],
        {"later": [3.0, 4.0, 5.0], "b": [2.0, 1.0, 0.0]},
        gate=gate,
    )
    ref = _ref(line_preset=LINE_PRESET_BOLD, symbol_policy=SYMBOL_POLICY_ON)
    pw, host, broadcasts = _prepare_plot(plot_factory, monkeypatch, "b", ref=ref)
    pw.plot_context.loader = loader
    _trigger(pw)
    assert "b" in pw.curves and host.undo_stack.undo_depth() == 1
    assert broadcasts == [("已替换占位 ghost → b", "info")]
    coordinator = async_coordinator(host, loader, gate)
    epoch = pw._clear_epoch
    result = coordinator.submit(pw, ["later"], loader=loader)
    assert result.accepted is True and loader.read_started.wait(2.0)
    assert coordinator.is_pending(pw, "later") is True

    # 默认 restore_plot_assets(cancel_pending=True)：撤销仍取消 pending + epoch+1
    assert host.undo_stack.undo() is not None
    assert coordinator.is_pending(pw, "later") is False
    assert coordinator.pending_count() == 0
    assert pw._clear_epoch == epoch + 1
    assert "ghost" in pw.invalid_curves
    assert "b" not in pw.curves

    gate.set()
    assert coordinator.wait_idle(5000)
    # 被取消的在途结果迟到后不落图
    assert "later" not in pw.curves
    assert "b" not in pw.curves
