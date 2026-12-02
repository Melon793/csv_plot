"""曲线选中联动：选择集 → 曲线加粗投影 / plot 命中入口 / 手势播报（offscreen）。

对应施工计划 tmp/2026-11-13/curve-selection-plan.md：
- P0（§3.1/§3.2）：pen 缓存 _hl 维度、加粗 2→4 / 1→3、提 Z=10、隐藏曲线
  只 tint 不加粗、热路径重刷高亮存活、两投影收口、curves_changed 零触发；
- P1（§3.3）：命中纯函数容差/step 拐角/NaN、press-release 手势分派、
  跨区误触与陈旧记录防护；
- P2（§3.4）：文案函数与 announce_selection（component 层只断言文案与
  调用，真实状态栏通道断言在 tests/e2e/test_curve_selection_flow.py）。

纪律：component 层宿主为 FakeHost（无状态栏通道，conftest.py:59-69），
不得断言 _message_label/toolTip/timer；夹具一律 data_factory / plot_factory。
"""

import math

import numpy as np
import pandas as pd
import pytest

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtTest import QTest

from src.core.config import (
    CURVE_HIT_TOLERANCE_PX,
    HIGHLIGHT_CURVE_Z,
    HIGHLIGHT_LINE_WIDTH,
    HIGHLIGHT_THIN_LINE_WIDTH,
    THICK_LINE_WIDTH,
    THIN_LINE_WIDTH,
)
from src.core.data_types import (
    DRAW_MODE_AUTO,
    DRAW_MODE_STEP_POST,
    DRAW_MODE_STEP_PRE,
    SYMBOL_POLICY_OFF,
    SYMBOL_POLICY_ON,
)
from src.ui.transfer_broadcast import announce_selection, build_selection_message
from src.ui.widgets.multi_curve_manager import (
    _min_segment_distance_px,
    _view_scene_affine,
    hit_test_curve,
)
from tests.component.test_legend_context_menu import _fake_menu_env
from tests.component.test_legend_selection import (
    _anchor_pos as _legend_anchor_pos,
    _attach_shelf_host,
    _blank_pos as _legend_blank_pos,
    _click as _legend_click,
)
from tests.fixtures.data_factory import make_timeseries
from tests.fixtures.waits import settle


@pytest.fixture()
def three_curves(plot_factory):
    pw = plot_factory()
    for name in ("a", "b", "c"):
        assert pw.plot_variable(name)
    return pw


def _pin_symbol_state(pw, policy):
    """钉住 symbol 策略，让加粗断言不受可见点数阈值影响。"""
    for ci in pw.curves.values():
        ci.symbol_policy = policy
    pw._refresh_selection_projections()


def _width(pw, name):
    return pw.curves[name].curve.opts["pen"].widthF()


def _z(pw, name):
    return pw.curves[name].curve.zValue()


# ---------------------------------------------------------------------------
# P0 · 加粗投影（验收 §6.1 / §6.2 / §6.3）
# ---------------------------------------------------------------------------


def test_select_thickens_pen_and_raises_z(three_curves):
    """粗线态：选中 2→4px + z=10，未选中曲线不动。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    assert _width(pw, "a") == THICK_LINE_WIDTH
    assert _z(pw, "a") == 0

    pw.legend_label._toggle_legend_selection("a")

    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH
    assert _z(pw, "a") == HIGHLIGHT_CURVE_Z
    assert pw.curves["a"].curve._cached_pen_key.endswith("_hl")
    assert _width(pw, "b") == THICK_LINE_WIDTH
    assert _z(pw, "b") == 0


def test_deselect_restores_pen_and_z(three_curves):
    """取消选中恢复原线宽与 z=0（Ctrl 减选路径）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    label = pw.legend_label
    label._toggle_legend_selection("a")
    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH

    label._toggle_legend_selection("a")

    assert pw._legend_selection == set()
    assert _width(pw, "a") == THICK_LINE_WIDTH
    assert _z(pw, "a") == 0
    assert not pw.curves["a"].curve._cached_pen_key.endswith("_hl")


def test_symbol_state_thin_pen_highlight(three_curves):
    """symbol 态：细线 1→3px（验收 §6.1 的 symbol 分支）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_ON)
    assert _width(pw, "a") == THIN_LINE_WIDTH

    pw.legend_label._toggle_legend_selection("a")

    assert _width(pw, "a") == HIGHLIGHT_THIN_LINE_WIDTH
    assert pw.curves["a"].curve._has_symbols is True
    assert _z(pw, "a") == HIGHLIGHT_CURVE_Z


def test_hidden_curve_selected_keeps_pen(three_curves):
    """隐藏曲线被选中：pen/z 不变（显隐正交，R5），tint 仍在。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    pw.curves["a"].visible = False
    pw.curves["a"].curve.hide()

    pw.legend_label._toggle_legend_selection("a")

    assert "a" in pw._legend_selection
    assert _width(pw, "a") == THICK_LINE_WIDTH
    assert _z(pw, "a") == 0
    assert pw.legend_label.extraSelections(), "隐藏曲线仍应有 legend tint"


def test_multi_select_all_highlighted(three_curves):
    """Ctrl 多选：三条同时加粗；减选一条后剩两条（验收 §6.2）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    label = pw.legend_label
    for name in ("a", "b", "c"):
        label._toggle_legend_selection(name)

    assert len(pw._legend_selection) == 3
    assert all(_width(pw, n) == HIGHLIGHT_LINE_WIDTH for n in ("a", "b", "c"))

    label._toggle_legend_selection("b")

    assert len(pw._legend_selection) == 2
    assert _width(pw, "b") == THICK_LINE_WIDTH
    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH
    assert _width(pw, "c") == HIGHLIGHT_LINE_WIDTH


def test_highlight_survives_hot_path_restyle(three_curves):
    """缩放热路径 update_plot_style 重刷后高亮存活（D3 / 风险 #2）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    pw.legend_label._toggle_legend_selection("a")
    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH

    x_min, x_max = pw.view_box.viewRange()[0]
    pw.update_plot_style(pw.view_box, [[x_min, x_max], [0.0, 10.0]])

    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH
    assert _z(pw, "a") == HIGHLIGHT_CURVE_Z
    assert _width(pw, "b") == THICK_LINE_WIDTH


def test_pen_cache_key_carries_hl_dimension(three_curves):
    """pen 缓存 key 含 _hl 维度：同色同 symbol 态下选中/未选中不互相吞刷新。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    # 两条曲线同色，排除颜色差异造成的 key 变化
    pw.curves["b"].color = pw.curves["a"].color
    pw._refresh_selection_projections()
    key_plain = pw.curves["a"].curve._cached_pen_key

    pw.legend_label._toggle_legend_selection("a")

    key_hl = pw.curves["a"].curve._cached_pen_key
    assert key_hl != key_plain
    assert key_hl == f"{key_plain}_hl"
    assert pw.curves["b"].curve._cached_pen_key == key_plain


def test_range_select_refreshes_emphasis(three_curves):
    """Shift 范围选经收口函数：范围内全部加粗（反向联动，验收 §6.3）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    label = pw.legend_label
    label._toggle_legend_selection("a")  # 立锚点
    label._range_select_legend("c")

    assert pw._legend_selection == {"a", "b", "c"}
    assert all(_width(pw, n) == HIGHLIGHT_LINE_WIDTH for n in ("a", "b", "c"))


def test_clear_selection_restores_all(three_curves):
    """clear_legend_selection 两投影同步恢复（批量菜单「清除选择」同路径）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    label = pw.legend_label
    for name in ("a", "b"):
        label._toggle_legend_selection(name)

    label.clear_legend_selection()

    assert pw._legend_selection == set()
    assert pw._legend_sel_anchor is None
    assert label.extraSelections() == []
    assert all(_width(pw, n) == THICK_LINE_WIDTH for n in ("a", "b", "c"))
    assert all(_z(pw, n) == 0 for n in ("a", "b", "c"))


def test_clear_legend_selection_tolerates_stub_pw(three_curves):
    """替身 pw 缺 _refresh_selection_projections 时 clear 不炸（评审 NB-4/D13）。

    同函数内 selection / highlight 都走 getattr 守卫，收口调用也须同风格，
    否则后续轻量替身（工具/测试）调 clear 会 AttributeError。
    """
    label = three_curves.legend_label

    class _StubPW:
        def __init__(self):
            self._legend_selection = {"a"}
            self._legend_sel_anchor = "a"

    stub = _StubPW()
    original = label._pw
    label._pw = stub
    try:
        label.clear_legend_selection()
    finally:
        label._pw = original
    assert stub._legend_selection == set()
    assert stub._legend_sel_anchor is None
    assert label.extraSelections() == []


def test_sethtml_replay_syncs_emphasis_and_prunes(three_curves):
    """图例重建重放：加粗同步，且已删除曲线被 prune 后不再残留高亮。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    label = pw.legend_label
    label._toggle_legend_selection("a")
    label._toggle_legend_selection("b")

    # 模拟删除 a 后图例重建（系统路径）
    del pw.curves["a"]
    pw.update_legend_label('<a href="curve:///b">b</a>')

    assert pw._legend_selection == {"b"}
    assert _width(pw, "b") == HIGHLIGHT_LINE_WIDTH
    assert _width(pw, "c") == THICK_LINE_WIDTH


def test_placeholder_clear_restores_emphasis(three_curves):
    """图例回归占位态：选择集清空 + 加粗全部恢复（系统路径）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    pw.legend_label._toggle_legend_selection("a")

    pw.update_legend_label("绘图区为空")

    assert pw._legend_selection == set()
    assert all(_width(pw, n) == THICK_LINE_WIDTH for n in ("a", "b", "c"))


def test_selection_change_does_not_emit_curves_changed(three_curves):
    """选择变化不得 emit curves_changed（R8 / 风险 #10）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    calls = []
    pw.curves_changed.connect(lambda: calls.append(1))
    label = pw.legend_label

    label._toggle_legend_selection("a")
    label._range_select_legend("c")
    label.clear_legend_selection()
    pw._refresh_selection_projections()

    assert calls == []


def test_emphasis_skips_during_data_update(three_curves):
    """数据更新/销毁中间态跳过加粗刷新（守卫对齐热路径，风险 #11）。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    pw.legend_label._toggle_legend_selection("a")
    pw.curves["a"].curve.setPen(width=THICK_LINE_WIDTH)
    pw.curves["a"].curve._cached_pen_key = "stale"

    pw._is_updating_data = True
    try:
        pw._multi_curve_manager.refresh_selection_emphasis()
        assert pw.curves["a"].curve._cached_pen_key == "stale"
    finally:
        pw._is_updating_data = False

    pw._multi_curve_manager.refresh_selection_emphasis()
    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH


def test_emphasis_not_gated_by_host_loading_lock(three_curves):
    """加载锁刻意不门控加粗（评审 r3 A5：两投影必须同进同退）。

    锁的真实归属是宿主窗口（``pw.window()``，生产里是 MainWindow），
    pw 上没有这个属性——原用例往 pw 上写标志，与当时读 pw 的死守卫
    互相圆场，是假绿。本例写到真实归属处，钉住"加载期点击仍两投影同步"：
    legend tint 不受该锁门控，加粗若受门控就会出现图例染色而曲线不加粗
    的脱节。危险的重建窗口由 ``_is_updating_data`` 单独兜住（下一例）。
    """
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    pw.legend_label._toggle_legend_selection("a")

    host = pw.window()
    assert host is not None and host is not pw, "加载锁在宿主窗口上，不在 pw 上"
    host._is_loading_new_data = True
    try:
        pw._multi_curve_manager.refresh_selection_emphasis()
        assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH
        assert pw.legend_label.extraSelections(), "tint 与加粗须同时在位"
    finally:
        host._is_loading_new_data = False


def test_emphasis_tolerates_missing_selection_attr(three_curves):
    """替身/早期初始化无 _legend_selection 时不抛异常，按未选中处理。"""
    pw = three_curves
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    saved = pw._legend_selection
    del pw._legend_selection
    try:
        pw._multi_curve_manager.refresh_selection_emphasis()
        assert all(_width(pw, n) == THICK_LINE_WIDTH for n in ("a", "b", "c"))
    finally:
        pw._legend_selection = saved


# ---------------------------------------------------------------------------
# P1 · 命中纯函数（计划 §3.3 / 风险 #6 #13）
# ---------------------------------------------------------------------------


def _shown_plot(plot_factory, df):
    """show 宿主后再量测：未 show 时 vb 仅 ~21px 高，像素容差断言会失真。

    先例 test_curve_draw_mode.py:40-41 / test_cursor_label_edge.py:36-37。
    """
    pw = plot_factory(df)
    pw.window().resize(900, 620)
    pw.resize(880, 600)
    pw.window().show()
    pw.show()
    settle()
    return pw


@pytest.fixture()
def hit_plot(plot_factory, qapp):
    """三条分离带的真实几何 plot：a/b 正弦（相差 20），c 水平线 y=30。

    数据源自 data_factory.make_timeseries；c 取常量，使"垂直像素偏移"
    等于"点到线段距离"，容差边界断言才成立。
    """
    _, y = make_timeseries(n=60)
    df = pd.DataFrame({"a": y, "b": y + 20.0, "c": np.full_like(y, 30.0)})
    pw = _shown_plot(plot_factory, df)
    for name in ("a", "b", "c"):
        assert pw.plot_variable(name)
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    assert pw.view_box.sceneBoundingRect().height() > 100, "几何失真，容差断言不可信"
    return pw


@pytest.fixture()
def step_plot(plot_factory, qapp):
    """枚举阶梯小数据（合成 5 点）：y = 1,1,9,9,3，跳变在 idx1→idx2。

    x_data 为 1 基行号 [1..5]（diag_step_hit.py 实测）：step-post 的竖直
    riser 落在 x_data[2]，step-pre 提前到 x_data[1]。断言一律取 x_data
    实值，不硬编码行号基准。
    """
    df = pd.DataFrame({"s": [1.0, 1.0, 9.0, 9.0, 3.0]})
    pw = _shown_plot(plot_factory, df)
    assert pw.plot_variable("s")
    pw.curves["s"].symbol_policy = SYMBOL_POLICY_OFF
    pw._refresh_selection_projections()
    settle()
    return pw


def _scene_at(pw, name, frac=0.5):
    """曲线上某个数据点的 scene 坐标（按索引比例取，不假设 x 基准）。"""
    ci = pw.curves[name]
    i = min(len(ci.x_data) - 1, int(len(ci.x_data) * frac))
    return pw.view_box.mapViewToScene(
        QPointF(float(ci.x_data[i]), float(ci.y_data[i]))
    )


def _vp(pw, scene_pt):
    return pw.mapFromScene(scene_pt)


def _mouse(kind, pos, button, mods=Qt.KeyboardModifier.NoModifier):
    p = QPointF(pos)
    return QMouseEvent(kind, p, p, QPointF(0.0, 0.0), button, button, mods)


def _press(pw, pos, button=Qt.MouseButton.LeftButton,
           mods=Qt.KeyboardModifier.NoModifier):
    pw.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, pos, button, mods))


def _release(pw, pos, button=Qt.MouseButton.LeftButton,
             mods=Qt.KeyboardModifier.NoModifier):
    pw.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, pos, button, mods))


def _click(pw, pos, mods=Qt.KeyboardModifier.NoModifier):
    _press(pw, pos, mods=mods)
    _release(pw, pos, mods=mods)


def _blank_scene(pw):
    """a(40~60) 与 c(30) 之间的空带中央：离两侧都远超容差。"""
    ci = pw.curves["c"]
    x_mid = float(ci.x_data[len(ci.x_data) // 2])
    p = pw.view_box.mapViewToScene(QPointF(x_mid, 35.0))
    assert hit_test_curve(pw, p) is None, "空白点前提不成立"
    return p


def test_hit_tolerance_boundary(hit_plot):
    """8px 容差：7px 命中 / 9px 不中（水平线，垂直偏移即最短距离）。"""
    pw = hit_plot
    base = _scene_at(pw, "c")
    inside = QPointF(base.x(), base.y() + CURVE_HIT_TOLERANCE_PX - 1)
    outside = QPointF(base.x(), base.y() + CURVE_HIT_TOLERANCE_PX + 1)
    assert hit_test_curve(pw, inside) == "c"
    assert hit_test_curve(pw, outside) is None


def test_hit_prefers_nearest_over_insertion_order(plot_factory, qapp):
    """两条都在容差内时取像素距离更近者，而非插入序在前者。"""
    _, y = make_timeseries(n=20)
    df = pd.DataFrame({
        "far": np.full_like(y, 30.0),
        "near": np.full_like(y, 30.4),
        "wide": np.full_like(y, 100.0),  # 撑开 y 轴，使 0.4 数据单位 < 8px
    })
    pw = _shown_plot(plot_factory, df)
    for name in ("far", "near", "wide"):
        assert pw.plot_variable(name)
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    sf = _scene_at(pw, "far")
    sn = _scene_at(pw, "near")
    gap = abs(sn.y() - sf.y())
    assert 0 < gap < CURVE_HIT_TOLERANCE_PX, f"两条线须同在容差内，实测 {gap:.2f}px"
    # 落在两线之间、偏向 near（3:1）→ 最近者胜
    p = QPointF(sf.x(), sf.y() + (sn.y() - sf.y()) * 0.75)
    assert hit_test_curve(pw, p) == "near"


def test_hit_tie_takes_insertion_order(plot_factory, qapp):
    """完全重合（距离相等）→ 取 curves 插入序在前者（严格小于比较）。"""
    _, y = make_timeseries(n=20)
    flat = np.full_like(y, 30.0)
    df = pd.DataFrame({"first": flat, "second": flat.copy()})
    pw = _shown_plot(plot_factory, df)
    for name in ("first", "second"):
        assert pw.plot_variable(name)
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    assert hit_test_curve(pw, _scene_at(pw, "first")) == "first"


def test_hit_exact_tolerance_is_not_hit(plot_factory, qapp):
    """恰好 8.000px 不中：仿射噪声由 _HIT_DISTANCE_EPS_PX 吸收（评审 NB-12/B7）。

    无护栏时仿射距离落到 8.0-2.3e-13 → 严格小于误判为命中；7.99/8.01
    两侧对照确保护栏没有把容差整体挪走。
    """
    n = 60
    df = pd.DataFrame({
        "flat": np.full(n, 50.0),
        "wide": np.full(n, 500.0),
    })
    pw = _shown_plot(plot_factory, df)
    for name in ("flat", "wide"):
        assert pw.plot_variable(name)
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    ci = pw.curves["flat"]
    base = pw.view_box.mapViewToScene(QPointF(float(ci.x_data[30]), 50.0))
    for off, expect in ((7.99, "flat"), (8.0, None), (8.01, None)):
        p = QPointF(base.x(), base.y() + off)
        assert hit_test_curve(pw, p) == expect, f"偏移 {off}px"


def test_hit_exact_tie_stable_across_zoom(plot_factory, qapp):
    """精确等距 → 恒取插入序在前者，不随视图量级翻转（评审 NB-12）。"""
    _, y = make_timeseries(n=20)
    flat = np.full_like(y, 30.0)
    df = pd.DataFrame({"first": flat, "second": flat.copy()})
    pw = _shown_plot(plot_factory, df)
    for name in ("first", "second"):
        assert pw.plot_variable(name)
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    for x_range in (None, (5.0, 12.0), (2.0, 19.0)):
        if x_range is not None:
            pw.view_box.setXRange(*x_range, padding=0)
            settle()
        p = _scene_at(pw, "first")
        d_first = _scalar_seg_dist(
            p.x(), p.y(), *_segment_at(pw, "first", p)
        )
        d_second = _scalar_seg_dist(
            p.x(), p.y(), *_segment_at(pw, "second", p)
        )
        assert d_first == pytest.approx(d_second, abs=1e-6), "并列前提不成立"
        assert hit_test_curve(pw, p) == "first", f"x_range={x_range}"


def _segment_at(pw, name, scene_pt):
    """取点击点所在段的两个端点（scene 像素），供并列前提量测。"""
    ci = pw.curves[name]
    vx = pw.view_box.mapSceneToView(scene_pt).x()
    idx = int(np.searchsorted(ci.x_data, vx))
    i = max(0, min(len(ci.x_data) - 2, idx - 1))
    a = pw.view_box.mapViewToScene(
        QPointF(float(ci.x_data[i]), float(ci.y_data[i]))
    )
    b = pw.view_box.mapViewToScene(
        QPointF(float(ci.x_data[i + 1]), float(ci.y_data[i + 1]))
    )
    return a.x(), a.y(), b.x(), b.y()


def test_hit_step_post_riser_and_platform(step_plot):
    """step-post：竖直 riser 中点/两端 + 平台段都命中；直线模式对照不中。"""
    pw = step_plot
    assert pw._multi_curve_manager.apply_curve_draw_mode("s", DRAW_MODE_STEP_POST)
    assert pw.curves["s"].curve.opts["stepMode"] == "right"
    settle()
    vb = pw.view_box
    x_post = float(pw.curves["s"].x_data[2])
    x_prev = float(pw.curves["s"].x_data[1])
    for y in (1.0, 5.0, 9.0):  # riser 下端 / 中点 / 上端
        assert hit_test_curve(pw, vb.mapViewToScene(QPointF(x_post, y))) == "s"
    # 平台段：旧值保持到跳变点
    assert hit_test_curve(
        pw, vb.mapViewToScene(QPointF((x_prev + x_post) / 2, 1.0))
    ) == "s"
    # 对照：同一点在直线模式下是空中点 → 证明 L 形拐角分支确实生效
    assert pw._multi_curve_manager.apply_curve_draw_mode("s", DRAW_MODE_AUTO)
    settle()
    assert hit_test_curve(pw, vb.mapViewToScene(QPointF(x_post, 5.0))) is None


def test_hit_step_pre_riser_shifts_left(step_plot):
    """step-pre：跳变提前一个采样间隔，riser 落在 x_data[1]。"""
    pw = step_plot
    assert pw._multi_curve_manager.apply_curve_draw_mode("s", DRAW_MODE_STEP_PRE)
    assert pw.curves["s"].curve.opts["stepMode"] == "left"
    settle()
    vb = pw.view_box
    x_pre = float(pw.curves["s"].x_data[1])
    x_post = float(pw.curves["s"].x_data[2])
    assert hit_test_curve(pw, vb.mapViewToScene(QPointF(x_pre, 5.0))) == "s"
    assert hit_test_curve(pw, vb.mapViewToScene(QPointF(x_post, 5.0))) is None


def test_hit_skips_nan_segments(plot_factory, qapp):
    """NaN 空洞：非有限端点跳过，不崩也不误命中；有限段照常命中。"""
    df = pd.DataFrame({"n": [0.0, 1.0, np.nan, np.nan, 4.0, 5.0]})
    pw = _shown_plot(plot_factory, df)
    assert pw.plot_variable("n")
    settle()
    ci = pw.curves["n"]
    vb = pw.view_box
    x_mid = (float(ci.x_data[2]) + float(ci.x_data[3])) / 2
    assert hit_test_curve(pw, vb.mapViewToScene(QPointF(x_mid, 2.5))) is None
    assert hit_test_curve(
        pw, vb.mapViewToScene(QPointF(float(ci.x_data[0]), float(ci.y_data[0])))
    ) == "n"


def test_hit_skips_hidden_curve(hit_plot):
    """隐藏曲线不参与命中（点不到的东西不该被选中）。"""
    pw = hit_plot
    p = _scene_at(pw, "c")
    assert hit_test_curve(pw, p) == "c"
    pw.curves["c"].visible = False
    assert hit_test_curve(pw, p) is None


def test_hit_skips_missing_curve_object(hit_plot):
    """失效占位无曲线对象（R9）：跳过而非抛异常。"""
    pw = hit_plot
    p = _scene_at(pw, "c")
    pw.curves["c"].curve = None
    assert hit_test_curve(pw, p) is None


def test_hit_skips_single_point_curve(plot_factory, qapp):
    """单点曲线无线段可测（len < 2 守卫）。"""
    df = pd.DataFrame({"one": [5.0]})
    pw = _shown_plot(plot_factory, df)
    assert pw.plot_variable("one")
    settle()
    assert hit_test_curve(pw, _scene_at(pw, "one")) is None


def test_hit_outside_data_x_range(hit_plot):
    """halo 粗筛：x 远超 [x_min-dx_tol, x_max+dx_tol] 直接不中。

    rev3 起粗筛是**容差 halo**而非严格闭区间（见下方 rev3 护栏段），
    本例取 +1e3 数据单位，远在 halo 之外，断言口径不变。
    """
    pw = hit_plot
    ci = pw.curves["c"]
    p = pw.view_box.mapViewToScene(
        QPointF(float(ci.x_max) + 1e3, float(ci.y_data[0]))
    )
    assert hit_test_curve(pw, p) is None


def test_hit_tolerates_missing_view_box():
    """纯函数防御：无 view_box 的替身返回 None，不抛异常。"""
    class Stub:
        curves = {}

    assert hit_test_curve(Stub(), QPointF(0.0, 0.0)) is None


# ---------------------------------------------------------------------------
# P1 · rev3 命中几何护栏（容差带窗口 / halo / 仿射向量化）
#
# 评审第 1 轮实证原设计（计划 §3.3 严格 x 域粗筛 + (idx-1,idx) 两线段邻域）
# 有两处必然漏命中，用户授权设计变更后落地：
#   RC1 固定 ±2 采样邻域与像素容差不同量纲（24.7 行/px 时 8px ≈ 198 行）；
#   RC2 严格闭区间吃掉 halo，且 float32 往返误差拒绝精确端点点击。
# 证据：tmp/2026-11-13/r1_out_hit_quantify.txt（C2 漏 13/56、C3 halo 全漏）、
#       r1_out_hit_edges.txt（B2 网格漏 66/126）、r1_out_dup_x.txt（E2 漏 2/4）。
# 本段每条都先钉住"旧口径必漏"的前提，避免断言空转。
# ---------------------------------------------------------------------------


def _px_per_unit(pw):
    """x 方向每数据单位对应的 scene 像素（仿射系数 sx）。"""
    return _view_scene_affine(pw.view_box)[2]


def _scalar_seg_dist(px, py, ax, ay, bx, by):
    """标量点到线段距离（参照实现，供凹口/边界断言钉前提用）。"""
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def test_view_scene_affine_matches_per_point_mapping(hit_plot):
    """向量化映射的前提：仿射系数与逐点 mapViewToScene 一致（3 档缩放）。"""
    pw = hit_plot
    vb = pw.view_box
    worst = 0.0
    for xr in (None, (25.0, 31.0), (-300.0, 360.0)):
        if xr is not None:
            vb.setXRange(*xr, padding=0)
            settle()
        ox, oy, sx, sy = _view_scene_affine(vb)
        for vx in np.linspace(-40.0, 110.0, 25):
            for vy in np.linspace(-30.0, 90.0, 15):
                truth = vb.mapViewToScene(QPointF(float(vx), float(vy)))
                worst = max(
                    worst,
                    abs(truth.x() - (ox + sx * vx)),
                    abs(truth.y() - (oy + sy * vy)),
                )
    assert worst < 1e-6, f"仿射假设不成立，向量化映射不可信：偏差 {worst:.3e}px"


def test_min_segment_distance_matches_scalar_reference():
    """向量化距离与标量参照逐段一致，退化段（a==b）不产生 NaN。"""
    def scalar(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        len_sq = dx * dx + dy * dy
        if len_sq <= 0.0:
            return math.hypot(px - ax, py - ay)
        t = ((px - ax) * dx + (py - ay) * dy) / len_sq
        t = max(0.0, min(1.0, t))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    rng = np.random.default_rng(11)
    n = 500
    ax = rng.uniform(-100, 100, n)
    ay = rng.uniform(-100, 100, n)
    bx = ax + rng.uniform(-20, 20, n)
    by = ay + rng.uniform(-20, 20, n)
    bx[:50] = ax[:50]          # 退化段：重复 x 的竖直 riser 会出现
    by[:50] = ay[:50]
    px, py = 3.0, -7.0
    ref = np.array([scalar(px, py, ax[i], ay[i], bx[i], by[i]) for i in range(n)])
    assert np.all(np.isfinite(ref)), "退化段产生 NaN"
    got = _min_segment_distance_px(px, py, ax, ay, bx, by)
    assert got == pytest.approx(float(ref.min()), abs=1e-9)
    empty = np.array([], dtype=float)
    assert _min_segment_distance_px(px, py, empty, empty, empty, empty) == math.inf


def _endpoint_round_trip(pw):
    ci = pw.curves["c"]
    vb = pw.view_box
    pairs = []
    err = 0.0
    for i in (0, len(ci.x_data) - 1):
        vx, vy = float(ci.x_data[i]), float(ci.y_data[i])
        p = vb.mapViewToScene(QPointF(vx, vy))
        back = vb.mapSceneToView(p).x()
        err = max(err, abs(back - vx))
        pairs.append((p, back, vx))
    return pairs, err


def test_hit_exact_endpoints_both_ends(hit_plot):
    """RC2：精确点击首/尾数据点必须命中（float32 往返误差不得拒绝）。"""
    pw = hit_plot
    vb = pw.view_box
    pairs, round_trip_err = _endpoint_round_trip(pw)
    if round_trip_err == 0.0:
        # 映射是否精确可逆取决于视图刻度的舍入（整除时恰好无损）。
        # 扫描几个非整除跨度，取第一个能复现 float32 往返误差的视图；
        # 先清 limits：auto_range 留下的 xLimits 会把 setXRange 钳回原跨度。
        xmin, xmax = vb.viewRange()[0]
        vb.setLimits(xMin=None, xMax=None)
        for delta in (0.35, 0.05, 0.11, 0.23, 0.41, 0.67, 0.97):
            vb.setXRange(xmin, xmax + delta, padding=0)
            pairs, round_trip_err = _endpoint_round_trip(pw)
            if round_trip_err > 0.0:
                break
    for i, (p, back, vx) in enumerate(pairs):
        assert hit_test_curve(pw, p) == "c", f"端点 i={i} 反解 vx={back!r}"
    # 钉住前提：scene→view 往返确有误差，严格闭区间会因此拒绝端点点击
    assert round_trip_err > 0.0, "往返无误差，本例检不出 RC2 的浮点边界分支"


def test_hit_halo_beyond_last_point(hit_plot):
    """RC2：尾点外侧 1/4/7px 的墨水仍在容差内 → 命中；20px 外不中。"""
    pw = hit_plot
    ci = pw.curves["c"]
    vb = pw.view_box
    sx = _px_per_unit(pw)
    y_last = float(ci.y_data[-1])
    for dx_px, expect in ((1.0, "c"), (4.0, "c"), (7.0, "c"), (20.0, None)):
        vx = float(ci.x_max) + dx_px / sx
        p = vb.mapViewToScene(QPointF(vx, y_last))
        assert vb.mapSceneToView(p).x() > ci.x_max, "halo 前提不成立：须落在域外"
        assert hit_test_curve(pw, p) == expect, f"域外 {dx_px}px"


@pytest.fixture()
def dense_step_plot(plot_factory, qapp):
    """RC1 场景：n=20000 高密度 + 一个阶跃（后半段抬升 40）。

    密度 ≈ 24.7 行/px → 8px 容差带 ≈ 198 行，远超旧 ±2 采样邻域。
    """
    _, y = make_timeseries(n=20000)
    y = y.copy()
    y[12000:] += 40.0
    df = pd.DataFrame({"sig": y})
    pw = _shown_plot(plot_factory, df)
    assert pw.plot_variable("sig")
    assert pw._multi_curve_manager.apply_curve_draw_mode("sig", DRAW_MODE_STEP_POST)
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    return pw


def test_hit_dense_data_side_of_riser(dense_step_plot):
    """RC1：高密度阶跃侧面 1/3/6px（半高）必须命中，20px 外不中。

    先钉住"最近段在旧 ±2 邻域之外"，证明本例确实检出 RC1 而非空转。
    """
    pw = dense_step_plot
    ci = pw.curves["sig"]
    vb = pw.view_box
    rect = vb.sceneBoundingRect()
    density = len(ci.x_data) / rect.width()
    assert density > 10.0, f"密度不足，检不出 RC1：{density:.1f} 行/px"

    i = 12000                       # 阶跃索引：riser 落在 x_data[12000]
    x_riser = float(ci.x_data[i])
    y_half = (float(ci.y_data[i - 1]) + float(ci.y_data[i])) / 2
    sx = _px_per_unit(pw)
    for dx_px, expect in ((1.0, "sig"), (3.0, "sig"), (6.0, "sig"), (20.0, None)):
        vx = x_riser - dx_px / sx
        p = vb.mapViewToScene(QPointF(vx, y_half))
        idx = int(np.searchsorted(ci.x_data, vb.mapSceneToView(p).x()))
        if expect is not None:
            # 旧口径邻域 [idx-2, idx+1] 不含最近段 i-1 → 必漏
            assert not (idx - 2 <= i - 1 <= idx + 1), (
                f"前提不成立：最近段 {i - 1} 落在旧邻域内（idx={idx}）"
            )
        assert hit_test_curve(pw, p) == expect, f"阶跃左侧 {dx_px}px（idx={idx}）"


def test_hit_duplicate_x_vertical_riser(plot_factory, qapp):
    """重复 x 的竖直段中点必须命中（float32 量化 / 同 tick 多帧真实存在）。

    证据 r1_out_dup_x.txt E1：t0=3600s、dt=1e-4s 经 float32 后 59% 相邻重复；
    E2 旧口径漏 2/4。此处直接置 x_data 并同步 curve.setData，使渲染与命中
    同源；断言前先钉住渲染路径确实含该竖直段。
    """
    df = pd.DataFrame({"dup": [1.0, 2.0, 6.0, 10.0, 3.0, 4.0]})
    pw = _shown_plot(plot_factory, df)
    assert pw.plot_variable("dup")
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    ci = pw.curves["dup"]
    xs = np.array([1.0, 2.0, 2.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ci.x_data = xs
    ci.update_x_range()
    ci.curve.setData(xs, ci.y_data)
    settle()
    vb = pw.view_box
    # 渲染路径须含 x=2 的竖直段（2→6→10 三个同 x 采样）
    rx, _ = ci.curve.getData()
    assert list(rx).count(2.0) == 3, "重复 x 前提不成立"
    for y in (4.0, 8.0):
        assert hit_test_curve(pw, vb.mapViewToScene(QPointF(2.0, y))) == "dup", y


def test_hit_step_notch_is_not_hit(step_plot):
    """阶梯 L 形凹口里的空中点不得命中（只测两段，不含对角线）。

    回归检出器：向量化时若把对角线 (x0,y0)→(x1,y1) 也算进距离，凹口点
    会被误判命中——评审复跑实测误命中 255/4800。本例先钉住"该点确实在
    对角线的容差内"，证明断言有检出力而非空转。
    """
    pw = step_plot
    ci = pw.curves["s"]
    vb = pw.view_box
    x0, x1 = float(ci.x_data[1]), float(ci.x_data[2])
    y0, y1 = float(ci.y_data[1]), float(ci.y_data[2])
    notch = QPointF((x0 + x1) / 2, (y0 + y1) / 2)   # 恰在对角线中点
    p = vb.mapViewToScene(notch)
    a = vb.mapViewToScene(QPointF(x0, y0))
    b = vb.mapViewToScene(QPointF(x1, y1))
    diag_d = _scalar_seg_dist(p.x(), p.y(), a.x(), a.y(), b.x(), b.y())
    assert diag_d < CURVE_HIT_TOLERANCE_PX, (
        f"前提不成立：凹口点须在对角线容差内，实测 {diag_d:.2f}px"
    )
    for mode in (DRAW_MODE_STEP_POST, DRAW_MODE_STEP_PRE):
        assert pw._multi_curve_manager.apply_curve_draw_mode("s", mode)
        settle()
        assert hit_test_curve(pw, p) is None, f"{mode} 凹口误命中"
    # 对照：同一 x 移到 riser 上就命中（证明不是整条曲线都点不中）
    assert pw._multi_curve_manager.apply_curve_draw_mode("s", DRAW_MODE_STEP_POST)
    settle()
    assert hit_test_curve(pw, vb.mapViewToScene(QPointF(x1, (y0 + y1) / 2))) == "s"


def test_hit_two_point_curve_endpoints(plot_factory, qapp):
    """n=2 曲线：首/尾点都要命中（旧口径 hi<=lo 时整条被跳过）。"""
    df = pd.DataFrame({"two": [10.0, 20.0]})
    pw = _shown_plot(plot_factory, df)
    assert pw.plot_variable("two")
    _pin_symbol_state(pw, SYMBOL_POLICY_OFF)
    settle()
    ci = pw.curves["two"]
    assert len(ci.x_data) == 2
    for i in (0, 1):
        p = pw.view_box.mapViewToScene(
            QPointF(float(ci.x_data[i]), float(ci.y_data[i]))
        )
        assert hit_test_curve(pw, p) == "two", f"n=2 端点 i={i}"


# ---------------------------------------------------------------------------
# P1 · press/release 手势分派（计划 §3.3 / 评审 B3、N2）
# ---------------------------------------------------------------------------


def test_qtest_click_selects_thickens_and_tints(hit_plot, qapp):
    """真实点击链路（QTest 打 viewport）：选择集 + 加粗 + z + tint 四断言。"""
    pw = hit_plot
    pos = _vp(pw, _scene_at(pw, "b"))
    QTest.mouseClick(pw.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ControlModifier, pos)
    qapp.processEvents()

    assert pw._legend_selection == {"b"}
    assert _width(pw, "b") == HIGHLIGHT_LINE_WIDTH
    assert _z(pw, "b") == HIGHLIGHT_CURVE_Z
    # tint 按 fragment 计（色块 + 名字各一段），故断言"被 tint 的文本"
    # 而非段数：b 的名字在 tint 内，未选中的 a/c 不在。
    tinted = [es.cursor.selectedText() for es in pw.legend_label.extraSelections()]
    assert "b" in tinted, tinted
    assert "a" not in tinted and "c" not in tinted, tinted
    assert pw._curve_click_press_pos is None, "记录须被消费，不留陈旧值"


def test_ctrl_click_adds_then_toggles(hit_plot, qapp):
    """Ctrl 加选第二条 → 两条都加粗；Ctrl 再击同一条 → 减选并恢复线宽。"""
    pw = hit_plot
    pa = _vp(pw, _scene_at(pw, "a"))
    pb = _vp(pw, _scene_at(pw, "b"))
    QTest.mouseClick(pw.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ControlModifier, pb)
    QTest.mouseClick(pw.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ControlModifier, pa)
    qapp.processEvents()
    assert pw._legend_selection == {"a", "b"}
    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH
    assert _width(pw, "b") == HIGHLIGHT_LINE_WIDTH

    QTest.mouseClick(pw.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ControlModifier, pa)
    qapp.processEvents()
    assert pw._legend_selection == {"b"}
    assert _width(pw, "a") == THICK_LINE_WIDTH
    assert _z(pw, "a") == 0


def test_bare_click_does_not_change_selection_or_anchor(hit_plot):
    """裸单击曲线 = 无操作（选择只由 ⌘/Ctrl 触发），anchor 同步不变。"""
    pw = hit_plot
    pw.legend_label._toggle_legend_selection("a")
    pw.legend_label._toggle_legend_selection("c")
    assert pw._legend_selection == {"a", "c"}
    anchor = pw._legend_sel_anchor

    _click(pw, _vp(pw, _scene_at(pw, "b")))

    assert pw._legend_selection == {"a", "c"}
    assert pw._legend_sel_anchor == anchor
    assert _width(pw, "a") == HIGHLIGHT_LINE_WIDTH
    assert _width(pw, "b") == THICK_LINE_WIDTH


def test_bare_click_blank_clears(hit_plot):
    """裸单击空白 → 清选 + 全部恢复原线宽。"""
    pw = hit_plot
    pw.legend_label._toggle_legend_selection("a")
    _click(pw, _vp(pw, _blank_scene(pw)))
    assert pw._legend_selection == set()
    assert _width(pw, "a") == THICK_LINE_WIDTH
    assert pw.legend_label.extraSelections() == []


def test_ctrl_click_blank_keeps_selection(hit_plot):
    """Ctrl+空白 → 选择保持（与 legend 口径一致）。"""
    pw = hit_plot
    pw.legend_label._toggle_legend_selection("c")
    _click(pw, _vp(pw, _blank_scene(pw)), Qt.KeyboardModifier.ControlModifier)
    assert pw._legend_selection == {"c"}
    assert _width(pw, "c") == HIGHLIGHT_LINE_WIDTH


def test_drag_displacement_does_not_change_selection(hit_plot):
    """位移 ≥ startDragDistance 的 press/release 是拖拽不是点击（N1）。"""
    pw = hit_plot
    pw.legend_label._toggle_legend_selection("a")
    before = set(pw._legend_selection)
    pos = _vp(pw, _scene_at(pw, "b"))
    assert 25 >= QApplication.startDragDistance()

    _press(pw, pos)
    _release(pw, QPoint(pos.x() + 25, pos.y() + 25))

    assert pw._legend_selection == before
    assert pw._curve_click_press_pos is None


def test_small_jitter_still_counts_as_click(hit_plot):
    """位移 < startDragDistance 且 release 仍命中 → 照常选中（手抖容忍）。"""
    pw = hit_plot
    pos = _vp(pw, _scene_at(pw, "b"))
    jitter = QPoint(pos.x() + 4, pos.y())
    assert (jitter - pos).manhattanLength() < QApplication.startDragDistance()
    assert hit_test_curve(pw, pw.mapToScene(jitter)) == "b"

    _press(pw, pos, mods=Qt.KeyboardModifier.ControlModifier)
    _release(pw, jitter, mods=Qt.KeyboardModifier.ControlModifier)

    assert pw._legend_selection == {"b"}


def test_shift_press_not_recorded_and_rubber_band(hit_plot, qapp):
    """Shift 留给框选缩放（R4）：不记录起点、起 rubber band、选择集不动。"""
    pw = hit_plot
    pos = _vp(pw, _scene_at(pw, "b"))
    _press(pw, pos, mods=Qt.KeyboardModifier.ShiftModifier)
    assert pw._curve_click_press_pos is None
    assert pw.rubberBand.isVisible()

    _release(pw, pos, mods=Qt.KeyboardModifier.ShiftModifier)
    qapp.processEvents()
    assert pw._legend_selection == set()
    assert not pw.rubberBand.isVisible()


def test_press_on_legend_release_in_vb_not_triggered(hit_plot):
    """B3：press 落图例、release 移 ≤10px 进绘图区 → 不触发选择。"""
    pw = hit_plot
    proxy = pw.legend_label.graphicsProxyWidget()
    assert proxy is not None
    lg = proxy.sceneBoundingRect()
    vb_rect = pw.view_box.sceneBoundingRect()
    press_scene = QPointF(vb_rect.center().x(), lg.bottom() - 2)
    release_scene = QPointF(vb_rect.center().x(), lg.bottom() + 4)
    p_vp, r_vp = _vp(pw, press_scene), _vp(pw, release_scene)
    assert (r_vp - p_vp).manhattanLength() < QApplication.startDragDistance()
    assert vb_rect.contains(release_scene), "release 须真的落在绘图区内"

    pw.legend_label._toggle_legend_selection("a")
    before = set(pw._legend_selection)
    _press(pw, p_vp)
    assert pw._curve_click_press_pos is None, "图例上的 press 不得记录"
    _release(pw, r_vp)
    assert pw._legend_selection == before


def test_release_outside_vb_not_triggered(hit_plot):
    """press 在绘图区内、release 移出 vb（位移 <10px）→ 区域校验拦下。"""
    pw = hit_plot
    vb_rect = pw.view_box.sceneBoundingRect()
    press_scene = QPointF(vb_rect.center().x(), vb_rect.top() + 3)
    release_scene = QPointF(vb_rect.center().x(), vb_rect.top() - 3)
    p_vp, r_vp = _vp(pw, press_scene), _vp(pw, release_scene)
    assert (r_vp - p_vp).manhattanLength() < QApplication.startDragDistance()
    assert not vb_rect.contains(release_scene)

    pw.legend_label._toggle_legend_selection("a")
    before = set(pw._legend_selection)
    _press(pw, p_vp)
    assert pw._curve_click_press_pos is not None
    _release(pw, r_vp)
    assert pw._legend_selection == before


def test_middle_press_clears_stale_record(hit_plot):
    """N2：中键 press 早退分支也必须清记录，中键 release 不触发选择。"""
    pw = hit_plot
    pos = _vp(pw, _scene_at(pw, "b"))
    _press(pw, pos)
    assert pw._curve_click_press_pos is not None

    _press(pw, pos, button=Qt.MouseButton.MiddleButton)
    assert pw._curve_click_press_pos is None
    _release(pw, pos, button=Qt.MouseButton.MiddleButton)
    assert pw._legend_selection == set()


def test_non_left_release_does_not_trigger(hit_plot):
    """N2：左键 press 后跟右键 release → 不触发，且记录被清空。"""
    pw = hit_plot
    pos = _vp(pw, _scene_at(pw, "b"))
    _press(pw, pos)
    _release(pw, pos, button=Qt.MouseButton.RightButton)
    assert pw._legend_selection == set()
    assert pw._curve_click_press_pos is None


def test_click_does_not_emit_curves_changed(hit_plot, qapp):
    """硬护栏：plot 点击选择不得刷新变量编辑器/搜索栏。"""
    pw = hit_plot
    calls = []
    pw.curves_changed.connect(lambda: calls.append(1))

    _click(pw, _vp(pw, _scene_at(pw, "b")))
    _click(pw, _vp(pw, _scene_at(pw, "a")), Qt.KeyboardModifier.ControlModifier)
    _click(pw, _vp(pw, _blank_scene(pw)))
    qapp.processEvents()

    assert calls == []


def test_click_adds_no_scene_items(hit_plot, qapp):
    """D2 rev2：无徽章/无覆盖物，选择前后 scene item 计数不变。"""
    pw = hit_plot
    n0 = len(pw.scene().items())
    _click(pw, _vp(pw, _scene_at(pw, "b")))
    _click(pw, _vp(pw, _scene_at(pw, "a")), Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert len(pw.scene().items()) == n0


def test_ctrl_click_tolerates_legend_stand_in(hit_plot, qapp, monkeypatch):
    """替身 label 缺 toggle 方法：不抛异常（getattr 防御分支）。"""
    pw = hit_plot
    monkeypatch.setattr(
        type(pw.legend_label), "_toggle_legend_selection", None, raising=False
    )
    _click(pw, _vp(pw, _scene_at(pw, "b")), Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert pw._legend_selection == set()


def test_bare_click_tolerates_missing_selection_attr(hit_plot):
    """早期初始化/替身无 _legend_selection：裸单击不抛异常。"""
    pw = hit_plot
    saved = pw._legend_selection
    del pw._legend_selection
    try:
        _click(pw, _vp(pw, _scene_at(pw, "b")))
    finally:
        pw._legend_selection = saved


# ---------------------------------------------------------------------------
# P2 · 状态栏播报（计划 §3.4 / D2 D9）
#
# 纪律（rev2 复核 BL-2）：component 层宿主 FakeHost 无状态栏通道
# （conftest.py:59-69）→ 只断言**文案字符串与调用次数**；_message_label /
# toolTip / info 定时回收属 e2e（tests/e2e/test_curve_selection_flow.py）。
# ---------------------------------------------------------------------------


def _status_recorder(pw):
    """给宿主挂 ``_show_status_message`` recorder（先例 test_legend_selection
    的 _attach_shelf_host）。返回按调用顺序累积的文案列表。"""
    messages = []
    pw.window()._show_status_message = messages.append
    return messages


def test_selection_message_wording():
    """D9 文案唯一来源：三动作 + 未知动作空串（= 不播报）。"""
    assert build_selection_message("select", "speed") == "已选中：speed"
    assert build_selection_message("deselect", "speed") == "已取消选中：speed"
    assert build_selection_message("clear") == "已清除选择"
    assert build_selection_message("unknown", "speed") == ""
    assert build_selection_message("") == ""


def test_announce_selection_calls_host_and_returns_text(three_curves):
    """薄封装：文案 → host 通道 → 返回实际文案（供调用点/测试复用）。"""
    pw = three_curves
    messages = _status_recorder(pw)

    assert announce_selection(pw, "select", "a") == "已选中：a"
    assert announce_selection(pw, "deselect", "a") == "已取消选中：a"
    assert announce_selection(pw, "clear") == "已清除选择"
    assert messages == ["已选中：a", "已取消选中：a", "已清除选择"]

    assert announce_selection(pw, "bogus", "a") == ""
    assert len(messages) == 3, "未知动作不得触发播报"


def test_announce_selection_without_channel_still_returns_text(three_curves):
    """NB-1 口径：host 无通道时静默跳过但**仍返回原文案**；无 window 不抛。"""
    pw = three_curves  # FakeHost 默认无 _show_status_message
    assert announce_selection(pw, "select", "a") == "已选中：a"
    assert announce_selection(object(), "clear") == "已清除选择"


def test_plot_bare_click_is_silent(hit_plot):
    """裸单击曲线不再选中：零播报、选择集不变。"""
    pw = hit_plot
    messages = _status_recorder(pw)

    _click(pw, _vp(pw, _scene_at(pw, "b")))

    assert messages == []
    assert pw._legend_selection == set()


def test_plot_ctrl_click_broadcasts_select_then_deselect(hit_plot):
    """Ctrl 加选/减选：toggle 无返回值 → 按事后成员判定文案（NB-3）。"""
    pw = hit_plot
    messages = _status_recorder(pw)
    ctrl = Qt.KeyboardModifier.ControlModifier

    _click(pw, _vp(pw, _scene_at(pw, "b")), ctrl)
    _click(pw, _vp(pw, _scene_at(pw, "a")), ctrl)
    _click(pw, _vp(pw, _scene_at(pw, "a")), ctrl)

    assert messages == ["已选中：b", "已选中：a", "已取消选中：a"]
    assert pw._legend_selection == {"b"}


def test_plot_ctrl_click_broadcasts_each_new_name(hit_plot):
    """Ctrl 逐个加选：每次只播当前新名字的 select。"""
    pw = hit_plot
    messages = _status_recorder(pw)
    ctrl = Qt.KeyboardModifier.ControlModifier

    _click(pw, _vp(pw, _scene_at(pw, "b")), ctrl)
    _click(pw, _vp(pw, _scene_at(pw, "a")), ctrl)

    assert messages == ["已选中：b", "已选中：a"]
    assert pw._legend_selection == {"a", "b"}


def test_plot_blank_click_clear_snapshot(hit_plot):
    """BL-1：clear 前取 had_selection 快照——空选择清选静默，非空才播。

    反向注入意义：若把判定放在 clear 之后读集合，第 3 步恒空 →
    「已清除选择」永不出现，本例立即失败。
    """
    pw = hit_plot
    messages = _status_recorder(pw)
    blank = _vp(pw, _blank_scene(pw))

    _click(pw, blank)  # 本就为空 → 静默
    assert messages == []
    _click(pw, _vp(pw, _scene_at(pw, "b")), Qt.KeyboardModifier.ControlModifier)
    _click(pw, blank)  # 非空 → clear 播报
    _click(pw, blank)  # 又为空 → 静默

    assert messages == ["已选中：b", "已清除选择"]
    assert pw._legend_selection == set()


def test_plot_ctrl_blank_is_silent(hit_plot):
    """Ctrl+空白：选择保持，且不播报（与 legend 口径一致）。"""
    pw = hit_plot
    messages = _status_recorder(pw)

    _click(pw, _vp(pw, _scene_at(pw, "b")), Qt.KeyboardModifier.ControlModifier)
    _click(pw, _vp(pw, _blank_scene(pw)), Qt.KeyboardModifier.ControlModifier)

    assert messages == ["已选中：b"]
    assert pw._legend_selection == {"b"}


def test_plot_non_click_gestures_are_silent(hit_plot):
    """拖拽位移 / 非左键 release 不是选择手势 → 零播报。"""
    pw = hit_plot
    messages = _status_recorder(pw)
    pos = _vp(pw, _scene_at(pw, "b"))
    far = QPoint(pos.x() + 40, pos.y() + 30)

    _press(pw, pos)
    _release(pw, far)
    _press(pw, pos)
    _release(pw, pos, button=Qt.MouseButton.RightButton)

    assert messages == []
    assert pw._legend_selection == set()


def test_plot_ctrl_click_without_selection_attr_is_silent(hit_plot):
    """NB-3：无 _legend_selection 时 toggle 早退（@1088-1090）→ 跳过播报。"""
    pw = hit_plot
    messages = _status_recorder(pw)
    saved = pw._legend_selection
    del pw._legend_selection
    try:
        _click(pw, _vp(pw, _scene_at(pw, "b")), Qt.KeyboardModifier.ControlModifier)
    finally:
        pw._legend_selection = saved

    assert messages == []


def test_legend_ctrl_click_broadcasts_same_wording(three_curves):
    pw = three_curves
    browser = pw.legend_label
    messages = _status_recorder(pw)
    ctrl = Qt.KeyboardModifier.ControlModifier

    _legend_click(browser, _legend_anchor_pos(browser, "a"), ctrl)
    _legend_click(browser, _legend_anchor_pos(browser, "a"), ctrl)

    assert messages == ["已选中：a", "已取消选中：a"]


def test_legend_shift_range_broadcasts_endpoint(three_curves):
    """Shift 范围选：播当前点击名（范围端点），选择集为整段。"""
    pw = three_curves
    browser = pw.legend_label
    messages = _status_recorder(pw)

    _legend_click(
        browser, _legend_anchor_pos(browser, "a"), Qt.KeyboardModifier.ControlModifier
    )
    _legend_click(
        browser, _legend_anchor_pos(browser, "c"), Qt.KeyboardModifier.ShiftModifier
    )

    assert pw._legend_selection == {"a", "b", "c"}
    assert messages == ["已选中：a", "已选中：c"]


def test_legend_blank_click_clear_snapshot(three_curves):
    """legend 空白裸单击：与 plot 同一快照口径（BL-1）。"""
    pw = three_curves
    browser = pw.legend_label
    messages = _status_recorder(pw)
    blank = _legend_blank_pos(browser)

    _legend_click(browser, blank)
    assert messages == []
    _legend_click(
        browser, _legend_anchor_pos(browser, "b"), Qt.KeyboardModifier.ControlModifier
    )
    _legend_click(browser, blank)
    _legend_click(browser, blank)

    assert messages == ["已选中：b", "已清除选择"]


def test_legend_bare_click_on_entry_is_silent(three_curves):
    """裸单击条目 = 显隐切换（D4 正交）：不进选择集、不播报。

    该路径还会经 anchorClicked → 图例重建（setHtml 重放），顺带钉死
    系统路径静默。
    """
    pw = three_curves
    browser = pw.legend_label
    messages = _status_recorder(pw)

    _legend_click(browser, _legend_anchor_pos(browser, "a"))

    assert messages == []
    assert pw._legend_selection == set()


def test_plot_and_legend_broadcast_identical_text(hit_plot):
    """D6 两入口同规格：同一曲线同一动作，文案逐字相同。"""
    pw = hit_plot
    browser = pw.legend_label
    messages = _status_recorder(pw)

    _click(pw, _vp(pw, _scene_at(pw, "b")), Qt.KeyboardModifier.ControlModifier)
    plot_message = messages[-1]
    browser.clear_legend_selection()
    _legend_click(
        browser, _legend_anchor_pos(browser, "b"), Qt.KeyboardModifier.ControlModifier
    )

    assert plot_message == messages[-1] == "已选中：b"


def test_batch_menu_clear_broadcasts_clear(three_curves, monkeypatch):
    pw = three_curves
    browser = pw.legend_label
    browser._toggle_legend_selection("a")
    browser._toggle_legend_selection("b")
    messages = _status_recorder(pw)

    _fake_menu_env(monkeypatch, choose_text="清除选择")
    browser._exec_batch_var_menu(QPoint(0, 0))

    assert messages == ["已清除选择"]
    assert pw._legend_selection == set()


def test_batch_menu_delete_keeps_only_action_broadcast(three_curves, monkeypatch):
    """NB-2：批量删除虽经 clear，只播「已删除 N 个变量」，不叠加 clear。"""
    pw = three_curves
    browser = pw.legend_label
    browser._toggle_legend_selection("a")
    browser._toggle_legend_selection("b")
    messages = _status_recorder(pw)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes),
    )

    _fake_menu_env(monkeypatch, choose_text="删除变量（2）")
    browser._exec_batch_var_menu(QPoint(0, 0))

    assert messages == ["已删除 2 个变量"]
    assert pw._legend_selection == set()


def test_batch_menu_cut_keeps_only_transfer_broadcast(three_curves, monkeypatch, qapp):
    """NB-2：剪切入区只播搬运结果，不叠加「已清除选择」。"""
    pw = three_curves
    browser = pw.legend_label
    browser._toggle_legend_selection("a")
    browser._toggle_legend_selection("b")
    _host, _dialog, messages = _attach_shelf_host(pw)

    _fake_menu_env(monkeypatch, choose_text="剪切到暂存区")
    browser._exec_batch_var_menu(QPoint(0, 0))
    qapp.processEvents()  # 源端删除 singleShot(0)

    assert pw._legend_selection == set()
    assert any("已剪切 a、b" in message for message in messages)
    assert not any("已清除选择" in message for message in messages)


def test_sethtml_replay_and_prune_are_silent(three_curves):
    """风险 #17：图例重建重放 + prune 属系统路径，零播报。"""
    pw = three_curves
    label = pw.legend_label
    label._toggle_legend_selection("a")
    label._toggle_legend_selection("b")
    messages = _status_recorder(pw)

    del pw.curves["a"]
    pw.update_legend_label('<a href="curve:///b">b</a>')

    assert pw._legend_selection == {"b"}
    assert messages == []


def test_placeholder_clear_is_silent(three_curves):
    """占位态回归清选（系统路径）：选择集清空但不播报。"""
    pw = three_curves
    pw.legend_label._toggle_legend_selection("a")
    messages = _status_recorder(pw)

    pw.update_legend_label("绘图区为空")

    assert pw._legend_selection == set()
    assert messages == []


def test_selection_primitives_and_projections_are_silent(three_curves):
    """播报不得内置于 toggle / range / clear / 收口函数（手势层专属）。"""
    pw = three_curves
    label = pw.legend_label
    label._toggle_legend_selection("a")
    messages = _status_recorder(pw)

    label.clear_legend_selection()
    label._toggle_legend_selection("b")
    label._range_select_legend("c")
    pw._refresh_selection_projections()

    assert pw._legend_selection == {"b", "c"}
    assert messages == []


# ---------------------------------------------------------------------------
# P2 · 评审第 2 轮守卫转正（r2 NB-A3 / NB-B1 / NB-C1）
#
# 三例原为 tmp/2026-11-14/probe_r2_component_edges.py 的 A3/B1/C1，
# 修复前 failed、修复后 passed；转正为常驻护栏，防止守卫被后续改动抹掉。
# 共同口径：**动作没真正发生就不得播报**（no-op 静默），与投影侧防御一致。
# ---------------------------------------------------------------------------


def test_legend_shift_without_selection_attr_is_silent(three_curves):
    """NB-A3：Shift 分支与 Ctrl 分支同口径——选择集缺失时范围选早退
    （no-op），此时不得播「已选中」。生产恒为 set，本例守替身/未来路径。"""
    pw = three_curves
    browser = pw.legend_label
    messages = _status_recorder(pw)
    saved = pw._legend_selection
    del pw._legend_selection
    try:
        _legend_click(
            browser,
            _legend_anchor_pos(browser, "b"),
            Qt.KeyboardModifier.ShiftModifier,
        )
    finally:
        pw._legend_selection = saved

    assert messages == [], f"no-op 仍播报：{messages}"


def test_plot_blank_clear_with_unavailable_clear_is_silent(hit_plot, monkeypatch):
    """NB-B1：空白清选的播报须受「clear 真的可执行」约束，不能只看
    had_selection 快照——替身 label 缺 clear 方法时集合并未清，不得误播。"""
    pw = hit_plot
    messages = _status_recorder(pw)
    _click(pw, _vp(pw, _scene_at(pw, "b")), Qt.KeyboardModifier.ControlModifier)
    assert pw._legend_selection == {"b"}
    messages.clear()

    monkeypatch.setattr(
        pw.legend_label, "clear_legend_selection", None, raising=False
    )
    _click(pw, _vp(pw, _blank_scene(pw)))

    assert pw._legend_selection == {"b"}, "前提：clear 不可用，集合应保持不变"
    assert messages == [], f"未清选却播报：{messages}"


def test_batch_menu_clear_after_collection_emptied_is_silent(
    three_curves, monkeypatch
):
    """NB-C1：批量菜单清选须取**实时集合**快照，不复用「selection 列表非空」。
    列表只核对 pw.curves；菜单模态循环期间集合被清而 curves 保留时，
    clear 是 no-op，不得播「已清除选择」（与 plot/legend 两 clear 点同口径）。"""
    pw = three_curves
    browser = pw.legend_label
    browser._toggle_legend_selection("a")
    browser._toggle_legend_selection("b")
    messages = _status_recorder(pw)

    _fake_menu_env(
        monkeypatch,
        choose_text="清除选择",
        before_return=lambda: browser.clear_legend_selection(),
    )
    browser._exec_batch_var_menu(QPoint(0, 0))

    assert pw._legend_selection == set()
    assert messages == [], f"集合已空仍播报：{messages}"


# ---------------------------------------------------------------------------
# 双击 × Ctrl/⌘ 守卫：选择手势不得被合成双击劫持成编辑器
# ---------------------------------------------------------------------------


def _dblclick(pw, pos, mods=Qt.KeyboardModifier.NoModifier):
    p = QPointF(pos)
    ev = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        p,
        p,
        QPointF(0.0, 0.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        mods,
    )
    pw.mouseDoubleClickEvent(ev)


def test_ctrl_click_miss_then_retry_dblclick_does_not_open_editor(
    hit_plot, monkeypatch
):
    """Ctrl+空白未命中（零反馈）后原地补点被 Qt 合成双击：不得弹
    变量编辑器，选择集保持（用户意图是选曲线，不是开编辑器）。"""
    pw = hit_plot
    pw.legend_label._toggle_legend_selection("b")
    opened = []
    monkeypatch.setattr(pw, "open_variable_editor", lambda: opened.append(1))

    blank = _vp(pw, _blank_scene(pw))
    _click(pw, blank, mods=Qt.KeyboardModifier.ControlModifier)
    _dblclick(pw, blank, Qt.KeyboardModifier.ControlModifier)

    assert opened == [], "Ctrl/⌘ 双击不得打开变量编辑器"
    assert pw._legend_selection == {"b"}, "Ctrl+空白保持选择"


def test_qtest_ctrl_click_then_dblclick_keeps_selection_no_editor(
    hit_plot, qapp, monkeypatch
):
    """真实派发链路：Ctrl 单击命中选中后，原地补点被合成双击
    （offscreen 下 QTest.mouseDClick 只派发 dblclick 一个事件，
    前序 click 由 mouseClick 补上）：选择保持且不弹编辑器。"""
    pw = hit_plot
    opened = []
    monkeypatch.setattr(pw, "open_variable_editor", lambda: opened.append(1))
    pos = _vp(pw, _scene_at(pw, "a"))

    QTest.mouseClick(
        pw.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        pos,
    )
    assert pw._legend_selection == {"a"}, "前提：首击应命中选中"
    QTest.mouseDClick(
        pw.viewport(),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
        pos,
    )
    qapp.processEvents()

    assert opened == [], "Ctrl+双击曲线不得打开变量编辑器"
    assert pw._legend_selection == {"a"}
    assert pw._curve_click_press_pos is None, "合成双击不得留下陈旧 press 记录"


def test_bare_dblclick_in_viewbox_still_opens_editor(hit_plot, monkeypatch):
    """守卫不过度扩张：裸双击绘图区仍走编辑器入口（回归护栏）。"""
    pw = hit_plot
    opened = []
    monkeypatch.setattr(pw, "open_variable_editor", lambda: opened.append(1))

    _dblclick(pw, _vp(pw, _scene_at(pw, "a")))

    assert opened == [1]


def _x_axis_label_pos(pw):
    """X 轴标签区（底 30px）中心，与 mouseDoubleClickEvent 的检测几何同源。"""
    scene = pw.axis_x.mapToScene(pw.axis_x.boundingRect()).boundingRect()
    label_rect = QRectF(
        scene.left(), scene.bottom() - 30.0, scene.width(), 30.0
    )
    return pw.mapFromScene(label_rect.center())


def test_ctrl_dblclick_on_axis_label_does_not_open_axis_dialog(
    hit_plot, monkeypatch
):
    """守卫覆盖轴标签区：Ctrl+双击不弹 AxisDialog（裸双击仍弹，证明
    注入点确实落在轴标签分支而非绘图区）。"""
    import src.ui.dialogs.axis as axis_mod

    pw = hit_plot
    created = []

    class _FakeAxisDialog:
        def __init__(self, axis, view_box, axis_type, plot_widget, parent=None):
            created.append(axis_type)

        def exec(self):
            return False

        def deleteLater(self):
            pass

    monkeypatch.setattr(axis_mod, "AxisDialog", _FakeAxisDialog)

    pos = _x_axis_label_pos(pw)
    _dblclick(pw, pos)
    assert created == ["X"], "前提：注入点应进入 X 轴对话框分支"

    created.clear()
    _dblclick(pw, pos, Qt.KeyboardModifier.ControlModifier)
    assert created == [], "Ctrl/⌘ 双击轴标签区不得弹 AxisDialog"