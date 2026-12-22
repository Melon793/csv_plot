"""多页模板首次切页 X 跟随与目标页对齐回归（方案 A′）。

根因：`apply_config` 给所有页（含隐藏页）置 `_range_dirty`，隐藏页该标志
保留到首次激活才消费；旧 `_post_activation` 先应用切页跟随 `saved_x_range`，
随后 `_align_restored_page_range` 的 `auto_range_page` 又把视图拉回数据域，
覆盖了用户在模板恢复之后的手动缩放。

修复（A′）：
- `apply_config` 在 `activate_page(target)` 后同步清空目标页
  `saved_x_range` / `_follow_x_range_usable`（依赖既有 0ms 异步激活契约），
  模板目标页保持数据域对齐优先；
- 其他隐藏页首次激活时先执行原有完整对齐（X/Y 范围、limits、vline bounds），
  若本次跟随来自 `has_visible_curve_data()` 的有效源页且未锁定，再重放跟随 X
  （只改 X，Y/limits 保持对齐）；
- 跟随关闭、空源页、invalid-only 占位源页、`apply_x_range` 返回 False 时
  回退到数据域对齐；X 锁定最后应用 `_locked_x_range`。
"""

from __future__ import annotations

import pytest

from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.ui.mark_stats import MarkStatsWindow


# ----------------------------------------------------------------------
# 通用 helper
# ----------------------------------------------------------------------

def _wait_loaded(mw, qtbot, timeout=5000):
    qtbot.waitUntil(
        lambda: not getattr(mw, "_is_loading_new_data", False),
        timeout=timeout,
    )


def _wait_idle(mw, qtbot, timeout=4000):
    qtbot.waitUntil(
        lambda: mw._pending_activation is None
        and not mw._page_activation_timer.isActive(),
        timeout=timeout,
    )


def _wait_activation(mw, page, qtbot, timeout=4000):
    qtbot.waitUntil(
        lambda: mw.current_page is page
        and mw._pending_activation is None
        and not mw._page_activation_timer.isActive(),
        timeout=timeout,
    )


def _xrange(page):
    return tuple(float(v) for v in page.master_viewbox().viewRange()[0])


def _yrange(page):
    return tuple(float(v) for v in page.master_viewbox().viewRange()[1])


def _widget_span(plot_widget):
    xs0 = [float(ci.x_data.min()) for ci in plot_widget.curves.values()]
    xs1 = [float(ci.x_data.max()) for ci in plot_widget.curves.values()]
    ys0 = [float(ci.y_data.min()) for ci in plot_widget.curves.values()]
    ys1 = [float(ci.y_data.max()) for ci in plot_widget.curves.values()]
    return min(xs0), max(xs1), min(ys0), max(ys1)


def _data_span(page):
    return _widget_span(page.master_container().plot_widget)


def _set_x(qtbot, page, target, *, timeout=3000):
    vb = page.master_viewbox()
    vb.enableAutoRange(x=False)
    vb.setXRange(target[0], target[1], padding=0)
    qtbot.waitUntil(
        lambda: _xrange(page) == pytest.approx(target, abs=1e-3),
        timeout=timeout,
    )


def _ensure_curve(qtbot, page, name):
    pw = page.master_container().plot_widget
    if name not in pw.curves:
        assert pw.plot_variable(name)
        qtbot.waitUntil(lambda: name in pw.curves, timeout=3000)


def _page_config(title, curves=("speed",), *, rows=1, cols=1):
    return PlotPageConfig(
        title=title,
        layout_rows=rows,
        layout_cols=cols,
        plots=[PlotConfig(curves=[name]) for name in curves],
    )


def _template(pages, active_page=0, **kwargs):
    return PlotSessionConfig(
        pages=list(pages), active_page=active_page, **kwargs
    )


def _assert_y_aligned(page):
    """Y 轴仍覆盖该页数据域且不超宽（模板对齐契约，X 被重放后不能丢）。"""
    _, _, y0, y1 = _data_span(page)
    vy0, vy1 = _yrange(page)
    assert vy0 <= y0 and vy1 >= y1, (
        f"Y 视窗 ({vy0:.3f}, {vy1:.3f}) 未覆盖数据域 ({y0:.3f}, {y1:.3f})"
    )
    assert (vy1 - vy0) <= (y1 - y0) * 1.6, (
        f"Y 视窗宽度 {(vy1 - vy0):.3f} 超过数据宽度 {(y1 - y0):.3f} 的 1.6 倍"
    )


def _assert_x_aligned(page, x_tol=1.2):
    """模板目标页/对齐兜底：X 视窗覆盖数据域且宽度不超过约定倍数。"""
    x0, x1, _, _ = _data_span(page)
    vx0, vx1 = _xrange(page)
    assert vx0 <= x0 and vx1 >= x1, (
        f"X 视窗 ({vx0:.3f}, {vx1:.3f}) 未覆盖数据域 ({x0:.3f}, {x1:.3f})"
    )
    assert (vx1 - vx0) <= (x1 - x0) * x_tol, (
        f"X 视窗宽度 {(vx1 - vx0):.3f} 超过数据宽度 {(x1 - x0):.3f} 的 {x_tol} 倍"
    )


def _assert_clean_state(page):
    assert page._range_dirty is False
    assert page.saved_x_range is None
    assert getattr(page, "_follow_x_range_usable", False) is False


@pytest.fixture()
def mark_stats_cleanup(qapp):
    """清理 MarkStatsWindow 类级单例，避免污染同进程后续用例。"""
    yield
    window = MarkStatsWindow._instance
    MarkStatsWindow._instance = None
    if window is None:
        return
    try:
        window.hide()
        window.deleteLater()
    except RuntimeError:
        pass
    qapp.processEvents()


# ----------------------------------------------------------------------
# 1. 核心三页模板回归
# ----------------------------------------------------------------------

def test_first_activation_of_hidden_template_pages_follows_x_and_aligns_y(
    loaded_window, qtbot
):
    """模板套用后手动缩放当前页，首次切到隐藏页应跟随 X 且保留 Y 对齐。"""
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
            _page_config("P3", ("speed",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 3, timeout=4000)
    p1, p2, p3 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    assert mw._x_range_follow_enabled is True
    # 模板目标页初始对齐数据域（X/Y）
    _assert_x_aligned(p1)
    _assert_y_aligned(p1)
    _assert_clean_state(p1)
    assert p2._range_dirty is True and p3._range_dirty is True

    # P1 手动缩放窗口 A
    d1 = _data_span(p1)
    full1 = _xrange(p1)
    w1 = d1[1] - d1[0]
    target1 = (d1[0] + 0.25 * w1, d1[0] + 0.45 * w1)
    _set_x(qtbot, p1, target1)

    # 首次切到 P2：X 跟随 A，Y 对齐 P2 数据域，标志一次性清理
    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    assert _xrange(p2) == pytest.approx(target1, abs=1e-3)
    assert _xrange(p2) != pytest.approx(full1, abs=1e-3)
    _assert_y_aligned(p2)
    _assert_clean_state(p2)

    # P2 手动缩放窗口 B，首次切到 P3
    d2 = _data_span(p2)
    w2 = d2[1] - d2[0]
    target2 = (d2[0] + 0.55 * w2, d2[0] + 0.75 * w2)
    _set_x(qtbot, p2, target2)
    mw.activate_page(p3)
    qtbot.waitUntil(lambda: not p3._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    assert _xrange(p3) == pytest.approx(target2, abs=1e-3)
    assert _xrange(p3) != pytest.approx(full1, abs=1e-3)
    _assert_y_aligned(p3)
    _assert_clean_state(p3)

    # 对照组：P3 手动缩放窗口 C，回切已消费 _range_dirty 的 P2 正常跟随
    d3 = _data_span(p3)
    w3 = d3[1] - d3[0]
    target3 = (d3[0] + 0.20 * w3, d3[0] + 0.35 * w3)
    _set_x(qtbot, p3, target3)
    mw.activate_page(p2)
    _wait_activation(mw, p2, qtbot)
    assert _xrange(p2) == pytest.approx(target3, abs=1e-3)
    _assert_y_aligned(p2)
    _assert_clean_state(p2)


# ----------------------------------------------------------------------
# 2. 模板 active_page 目标页保护
# ----------------------------------------------------------------------

def test_template_active_page_protects_hidden_target_from_old_page_zoom(
    loaded_window, qtbot
):
    """active_page 指向隐藏页时，旧页局部缩放不得覆盖目标页数据域对齐。"""
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    current = mw.current_page
    _ensure_curve(qtbot, current, "speed")
    target_old = (13.25, 23.05)
    _set_x(qtbot, current, target_old)

    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=1,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    assert mw.current_page is p2
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    _assert_x_aligned(p2)
    _assert_y_aligned(p2)
    assert _xrange(p2) != pytest.approx(target_old, abs=1e-3)
    assert p2.saved_x_range is None
    _assert_clean_state(p2)


def test_template_active_page_current_keeps_alignment_after_old_page_zoom(
    loaded_window, qtbot
):
    """active_page 指向当前页时，套用前的局部缩放同样被数据域对齐覆盖。"""
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    current = mw.current_page
    _ensure_curve(qtbot, current, "speed")
    target_old = (13.25, 23.05)
    _set_x(qtbot, current, target_old)

    config = _template([_page_config("恢复页", ("speed",))], active_page=0)
    assert mw.plot_config_manager.apply_config(mw, config)
    page = mw.pages[0]
    qtbot.waitUntil(lambda: not page._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    _assert_x_aligned(page)
    _assert_y_aligned(page)
    assert _xrange(page) != pytest.approx(target_old, abs=1e-3)
    assert page.saved_x_range is None
    _assert_clean_state(page)


# ----------------------------------------------------------------------
# 3. 目标页 pending 激活取消（快速切页）
# ----------------------------------------------------------------------

def test_cancelled_target_pending_activation_degrades_to_lazy_alignment(
    loaded_window, qtbot
):
    """0ms 待办激活被快速切页取消后，目标页降级为懒对齐页（I1 限定）。"""
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
            _page_config("P3", ("speed",)),
        ],
        active_page=1,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    # 注意：此处不得先 waitUntil/processEvents，否则 0ms 待办激活已落地
    assert len(mw.pages) == 3
    _, p2, p3 = mw.pages
    assert mw.current_page is p2
    assert p2._range_dirty is True
    assert p2.saved_x_range is None
    assert p2._follow_x_range_usable is False
    assert mw._pending_activation is not None
    assert mw._pending_activation[0] is p2

    # 在 0ms 定时器触发前立即切走：取消 P2 的待办激活
    mw.activate_page(p3)
    assert mw.current_page is p3
    assert p2._range_dirty is True, "取消待办后目标页应保留懒对齐标志"
    qtbot.waitUntil(lambda: not p3._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    assert p2._range_dirty is True

    # 之后首次进入 P2：按当时有效跟随源（P3 有可见曲线）先对齐、再重放 X
    follow_target = (20.0, 30.0)
    _set_x(qtbot, p3, follow_target)
    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    assert _xrange(p2) == pytest.approx(follow_target, abs=1e-3)
    _assert_y_aligned(p2)
    _assert_clean_state(p2)


# ----------------------------------------------------------------------
# 4. 跟随关闭兜底
# ----------------------------------------------------------------------

def test_follow_disabled_first_hidden_activation_falls_back_to_data_domain(
    loaded_window, qtbot, monkeypatch
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    monkeypatch.setattr(mw, "_x_range_follow_enabled", False)
    target = (13.25, 23.05)
    _set_x(qtbot, p1, target)
    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    _assert_x_aligned(p2)
    _assert_y_aligned(p2)
    assert _xrange(p2) != pytest.approx(target, abs=1e-3)
    assert p2._range_dirty is False
    assert p2._follow_x_range_usable is False


# ----------------------------------------------------------------------
# 5. X 锁定路径（只断言锁定 X，不断言锁定态 Y 对齐）
# ----------------------------------------------------------------------

def test_locked_x_first_hidden_activation_uses_locked_range(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    full_x = _xrange(p1)
    locked_target = (12.0, 24.0)
    _set_x(qtbot, p1, locked_target)
    mw.set_x_axis_locked(True)
    locked_range = tuple(mw._locked_x_range)
    assert locked_range == pytest.approx(locked_target, abs=1e-3)
    assert locked_range != pytest.approx(full_x, abs=1e-3)

    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    assert p2.saved_x_range is None
    assert p2._range_dirty is False
    assert p2._follow_x_range_usable is False
    assert _xrange(p2) == pytest.approx(locked_range, abs=1e-3)
    mw.set_x_axis_locked(False)


# ----------------------------------------------------------------------
# 6. 空源页保护
# ----------------------------------------------------------------------

def test_empty_source_page_does_not_overwrite_hidden_template_domain(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    blank = mw.new_page()
    assert blank is not None
    qtbot.waitUntil(lambda: len(blank.plot_widgets) > 0, timeout=4000)
    _wait_activation(mw, blank, qtbot)
    assert blank.has_visible_curve_data() is False
    assert blank.has_plot_content() is False
    blank_target = (20.0, 30.0)
    _set_x(qtbot, blank, blank_target)

    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    _assert_x_aligned(p2)
    _assert_y_aligned(p2)
    assert _xrange(p2) != pytest.approx(blank_target, abs=1e-3)
    _assert_clean_state(p2)


# ----------------------------------------------------------------------
# 7. invalid-only 占位源页
# ----------------------------------------------------------------------

def test_invalid_only_source_page_does_not_overwrite_hidden_template_domain(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    placeholder = mw.new_page()
    assert placeholder is not None
    qtbot.waitUntil(lambda: len(placeholder.plot_widgets) > 0, timeout=4000)
    _wait_activation(mw, placeholder, qtbot)
    pw = placeholder.master_container().plot_widget
    pw.demote_to_invalid("ghost", "gray")
    assert not pw.curves
    assert "ghost" in pw.invalid_curves
    assert placeholder.has_visible_curve_data() is False
    assert placeholder.has_plot_content() is True

    placeholder_target = (20.0, 30.0)
    _set_x(qtbot, placeholder, placeholder_target)

    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    _assert_x_aligned(p2)
    _assert_y_aligned(p2)
    assert _xrange(p2) != pytest.approx(placeholder_target, abs=1e-3)
    _assert_clean_state(p2)


# ----------------------------------------------------------------------
# 8. 多子图隐藏页：两子图 X 跟随、XLink 一致、各自 Y 对齐
# ----------------------------------------------------------------------

@pytest.mark.full_matrix
def test_hidden_multi_plot_page_follows_x_with_xlink_and_per_plot_y(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("speed", "rpm"), cols=2),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    assert p2._range_dirty is True

    follow_target = (13.25, 23.05)
    _set_x(qtbot, p1, follow_target)
    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    visible = p2.visible_containers()
    assert len(visible) == 2
    left_pw = visible[0].plot_widget
    right_pw = visible[1].plot_widget
    assert set(left_pw.curves) == {"speed"}
    assert set(right_pw.curves) == {"rpm"}
    for pw in (left_pw, right_pw):
        vx0, vx1 = (float(v) for v in pw.view_box.viewRange()[0])
        assert (vx0, vx1) == pytest.approx(follow_target, abs=1e-3)
        _, _, y0, y1 = _widget_span(pw)
        vy0, vy1 = (float(v) for v in pw.view_box.viewRange()[1])
        assert vy0 <= y0 and vy1 >= y1, "子图 Y 未覆盖自身数据域"
        assert (vy1 - vy0) <= (y1 - y0) * 1.6, "子图 Y 视窗超宽"
    assert right_pw.view_box.linkedView(0) is left_pw.view_box
    _assert_clean_state(p2)


# ----------------------------------------------------------------------
# 9. apply_x_range 返回 False 兜底
# ----------------------------------------------------------------------

def test_apply_x_range_false_falls_back_to_aligned_domain(
    loaded_window, qtbot, monkeypatch
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    follow_target = (13.25, 23.05)
    _set_x(qtbot, p1, follow_target)
    monkeypatch.setattr(p2, "apply_x_range", lambda *a, **k: False)
    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    _assert_x_aligned(p2)
    _assert_y_aligned(p2)
    assert _xrange(p2) != pytest.approx(follow_target, abs=1e-3)
    _assert_clean_state(p2)


# ----------------------------------------------------------------------
# 10. 同页重激活不丢跟随状态、也不把视图拉回旧范围
# ----------------------------------------------------------------------

def test_same_page_reactivation_preserves_follow_state_and_view(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    follow_target = (13.25, 23.05)
    _set_x(qtbot, p1, follow_target)

    # 切页写入 saved_x_range 后、0ms 激活前立即同页重激活
    mw.activate_page(p2)
    assert p2.saved_x_range == pytest.approx(follow_target, abs=1e-3)
    assert p2._follow_x_range_usable is True
    mw.activate_page(p2)
    assert p2.saved_x_range == pytest.approx(follow_target, abs=1e-3)
    assert p2._follow_x_range_usable is True
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_activation(mw, p2, qtbot)
    assert _xrange(p2) == pytest.approx(follow_target, abs=1e-3)
    _assert_y_aligned(p2)
    _assert_clean_state(p2)

    # 已激活页再次同页重激活：不得把视图拉回旧范围
    manual = (28.0, 38.0)
    _set_x(qtbot, p2, manual)
    mw.activate_page(p2)
    _wait_activation(mw, p2, qtbot)
    assert _xrange(p2) == pytest.approx(manual, abs=1e-3)


# ----------------------------------------------------------------------
# 11. 非脏页普通切页语义不变（空源页也仍跟随，不受懒对齐门槛影响）
# ----------------------------------------------------------------------

def test_non_dirty_page_follow_not_gated_by_source_visible_curves(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    empty_source = mw.new_page()
    assert empty_source is not None
    qtbot.waitUntil(lambda: len(empty_source.plot_widgets) > 0, timeout=4000)
    _wait_activation(mw, empty_source, qtbot)
    assert empty_source.has_visible_curve_data() is False
    source_target = (20.0, 30.0)
    _set_x(qtbot, empty_source, source_target)

    dest = mw.new_page()
    assert dest is not None
    qtbot.waitUntil(lambda: len(dest.plot_widgets) > 0, timeout=4000)
    _wait_activation(mw, dest, qtbot)
    assert _xrange(dest) == pytest.approx(source_target, abs=1e-3)
    assert dest._follow_x_range_usable is False


# ----------------------------------------------------------------------
# 12. auto-save 恢复经 apply_config 共享路径
# ----------------------------------------------------------------------

def test_auto_save_restore_uses_shared_apply_config_semantics(
    loaded_window, qtbot
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    config = _template(
        [
            _page_config("自动恢复1", ("speed",)),
            _page_config("自动恢复2", ("rpm",)),
        ],
        active_page=0,
    )
    asm = mw.plot_config_manager.auto_save_manager
    asm.set_auto_save_enabled(True)
    try:
        assert asm.auto_save(config) is True
        restored = asm.load_auto_save()
        assert restored is not None
        assert mw.plot_config_manager.apply_config(mw, restored)
        qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
        p1, p2 = mw.pages
        qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
        _wait_idle(mw, qtbot)
        _assert_x_aligned(p1)
        _assert_y_aligned(p1)
        _assert_clean_state(p1)
        assert p2._range_dirty is True

        follow_target = (13.25, 23.05)
        _set_x(qtbot, p1, follow_target)
        mw.activate_page(p2)
        qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
        _wait_idle(mw, qtbot)
        assert _xrange(p2) == pytest.approx(follow_target, abs=1e-3)
        _assert_y_aligned(p2)
        _assert_clean_state(p2)
    finally:
        asm.set_auto_save_enabled(False)
        for path in (asm._auto_save_file, asm._auto_save_backup_file):
            path.unlink(missing_ok=True)


# ----------------------------------------------------------------------
# 13. mark region / cursor 交叉（保护 P1-J 时序）
# ----------------------------------------------------------------------

def test_mark_region_and_cursor_survive_hidden_page_first_follow(
    loaded_window, qtbot, mark_stats_cleanup
):
    mw = loaded_window
    _wait_loaded(mw, qtbot)
    mark_range = (20.0, 30.0)
    config = _template(
        [
            _page_config("P1", ("speed",)),
            _page_config("P2", ("rpm",)),
        ],
        active_page=0,
        saved_mark_range=list(mark_range),
    )
    assert mw.plot_config_manager.apply_config(mw, config)
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=4000)
    p1, p2 = mw.pages
    qtbot.waitUntil(lambda: not p1._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)
    assert mw.mark_region_btn.isChecked() is True
    assert tuple(mw.saved_mark_range) == pytest.approx(mark_range, abs=1e-3)
    p1_pw = p1.master_container().plot_widget
    qtbot.waitUntil(lambda: p1_pw.mark_region is not None, timeout=3000)
    assert tuple(p1_pw.mark_region.getRegion()) == pytest.approx(
        mark_range, abs=1e-3
    )

    mw.cursor_sync_manager.set_cursor_mode(
        "1 anchored cursor", source_plot=p1_pw, context_x=25.0
    )
    assert mw.pinned_x_values == pytest.approx([25.0])

    follow_target = (15.0, 35.0)  # 覆盖模板标记区间
    _set_x(qtbot, p1, follow_target)
    mw.activate_page(p2)
    qtbot.waitUntil(lambda: not p2._range_dirty, timeout=4000)
    _wait_idle(mw, qtbot)

    assert _xrange(p2) == pytest.approx(follow_target, abs=1e-3)
    _assert_y_aligned(p2)
    assert tuple(mw.saved_mark_range) == pytest.approx(mark_range, abs=1e-3)
    p2_pw = p2.master_container().plot_widget
    qtbot.waitUntil(lambda: p2_pw.mark_region is not None, timeout=3000)
    assert tuple(p2_pw.mark_region.getRegion()) == pytest.approx(
        mark_range, abs=1e-3
    )
    assert mw.pinned_x_values == pytest.approx([25.0])
    qtbot.waitUntil(lambda: p2_pw.vline.value() == pytest.approx(25.0), timeout=3000)
    _assert_clean_state(p2)
