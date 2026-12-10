"""Y 轴左边缘宽度自适应：求解规则、页级列同步边界与触发/收敛接口。

测量源是 ``AxisItem.textWidth``（pyqtgraph 每帧回写），测试用替身验证：
同列取 max、隐藏行/无可见曲线排除、隐藏页置脏不写、epoch 作废、
flush 同步收敛、update_legend 收尾调度。
"""

import types

from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QWidget

from src.core.config import (
    Y_AXIS_WIDTH_MAX_PX,
    Y_AXIS_WIDTH_MIN_PX,
)
from src.ui.widgets.axis_width_solver import measure_y_axis_width, solve_width
from src.ui.widgets.multi_curve_manager import MultiCurveManager
from src.ui.widgets.plot_page import PlotPage
from tests.fixtures.waits import wait_until


class FakeLabel:
    def __init__(self, height, visible=True):
        self._height = height
        self._visible = visible

    def isVisible(self):
        return self._visible

    def boundingRect(self):
        return QRectF(0, 0, 10, self._height)


class FakeAxis:
    def __init__(
        self,
        text_width,
        visible=True,
        fixed_width=Y_AXIS_WIDTH_MIN_PX,
        label_height=None,
        label_visible=True,
    ):
        self.textWidth = text_width
        self.fixedWidth = fixed_width
        self._visible = visible
        self.style = {"tickTextOffset": [5, 2], "tickLength": -5}
        self.widths = []
        self.label = (
            FakeLabel(label_height, label_visible)
            if label_height is not None
            else None
        )

    def isVisible(self):
        return self._visible

    def setWidth(self, width):
        self.fixedWidth = int(width)
        self.widths.append(int(width))


class FakePW:
    def __init__(self, text_width, visible_curves=1):
        self.axis_y = FakeAxis(text_width)
        self.curves = {
            f"v{i}": types.SimpleNamespace(visible=True) for i in range(visible_curves)
        }
        self._is_being_destroyed = False

    def width(self):
        return 640


class FakeContainer(QWidget):
    def __init__(self, pw):
        super().__init__()
        self.plot_widget = pw


def _page(qapp, containers, rows=2, cols=2):
    parent = QWidget()
    page = PlotPage(
        parent=parent,
        title="t",
        rows_max=rows,
        cols_max=cols,
        rows_current=rows,
        cols_current=cols,
        plot_widgets=containers,
    )
    page._test_parent = parent  # 防临时 parent 被 GC 连带销毁 page.widget
    page._built_rows = rows
    page._built_cols = cols
    page.widget.show()
    return page


def test_measure_adds_offset_and_clamps_negative_tick_length():
    # textWidth 只含文本宽；extra = tickTextOffset(5) + max(0, tickLength=-5)
    assert measure_y_axis_width(FakeAxis(20)) == 25


def test_measure_adds_visible_label_thickness():
    # 与 pyqtgraph 对齐：可见标题再补 unrotated 行高 * 0.8（50 → 40）
    assert measure_y_axis_width(FakeAxis(20, label_height=50)) == 65


def test_measure_ignores_hidden_label():
    assert measure_y_axis_width(FakeAxis(20, label_height=50, label_visible=False)) == 25


def test_measure_returns_zero_when_hidden_unpainted_or_missing():
    assert measure_y_axis_width(None) == 0
    assert measure_y_axis_width(FakeAxis(20, visible=False)) == 0
    assert measure_y_axis_width(FakeAxis(0)) == 0


def test_solve_falls_back_to_min_when_no_candidates():
    assert solve_width([], None, 640) == Y_AXIS_WIDTH_MIN_PX
    assert solve_width([20], None, 640) == Y_AXIS_WIDTH_MIN_PX


def test_solve_quantizes_growth_to_grid():
    # 55 + PAD(2) = 57 → 吸附到 64（向上一格）
    assert solve_width([55], None, 640) == 64


def test_solve_clamps_to_absolute_and_ratio_upper_bounds():
    assert solve_width([200], None, 640) == Y_AXIS_WIDTH_MAX_PX
    # 列宽 200 → 比例上限 70 向下吸附网格为 64，量化后不得越界
    assert solve_width([100], None, 200) == 64


def test_solve_shrink_deadband_keeps_current_within_two_digits():
    assert solve_width([20], 48, 640) == 48  # 48→48 无变化
    assert solve_width([20], 56, 640) == 56  # 56→48 差 8 < 死区 16
    assert solve_width([20], 64, 640) == 48  # 差 16 达阈值，允许收缩


def test_solve_no_shrink_keeps_current_but_allows_growth():
    # 交互期策略：只增不减
    assert solve_width([20], 64, 640, allow_shrink=False) == 64
    assert solve_width([100], 48, 640, allow_shrink=False) == 104
    # 比例上限优先于"不收缩"：列宽缩小时允许被动收窄（上限向下吸附网格）
    assert solve_width([20], 160, 200, allow_shrink=False) == 64


def test_solve_growth_is_immediate():
    assert solve_width([100], 40, 640) == 104


def test_column_unifies_visible_plots_to_same_max(qapp):
    left, right = FakeContainer(FakePW(20)), FakeContainer(FakePW(100))
    page = _page(qapp, [left, right], rows=2, cols=1)
    page._run_axis_width_sync(page.epoch)
    width = left.plot_widget.axis_y.fixedWidth
    assert width == right.plot_widget.axis_y.fixedWidth == 112  # 105+2 → 112


def test_plot_without_visible_curve_does_not_pollute_column(qapp):
    normal = FakeContainer(FakePW(20))
    empty = FakeContainer(FakePW(100, visible_curves=0))
    page = _page(qapp, [normal, empty], rows=2, cols=1)
    page._run_axis_width_sync(page.epoch)
    assert normal.plot_widget.axis_y.fixedWidth == Y_AXIS_WIDTH_MIN_PX
    assert empty.plot_widget.axis_y.fixedWidth == Y_AXIS_WIDTH_MIN_PX


def test_hidden_row_container_is_excluded(qapp):
    visible_row = FakeContainer(FakePW(20))
    hidden_row = FakeContainer(FakePW(100))
    page = _page(qapp, [visible_row, hidden_row], rows=2, cols=1)
    page.rows_current = 1
    page._run_axis_width_sync(page.epoch)
    assert visible_row.plot_widget.axis_y.fixedWidth == Y_AXIS_WIDTH_MIN_PX
    assert hidden_row.plot_widget.axis_y.widths == []


def test_hidden_page_marks_dirty_without_write(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.widget.hide()
    page._run_axis_width_sync(page.epoch)
    assert container.plot_widget.axis_y.widths == []
    assert page._axis_width_dirty is True


def test_interaction_policy_does_not_shrink_column(qapp):
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page._axis_width_allow_shrink = False
    page._run_axis_width_sync(page.epoch)
    assert container.plot_widget.axis_y.fixedWidth == 64


def test_context_policy_shrinks_column(qapp):
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page._axis_width_allow_shrink = True
    page._run_axis_width_sync(page.epoch)
    assert container.plot_widget.axis_y.fixedWidth == 48


def test_pending_merge_false_then_geometry_true_keeps_no_shrink(qapp):
    """交互 False 后到达的几何 True（默认 context=False）不能登记补算。"""
    container = FakeContainer(FakePW(20))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True)
    assert page._axis_width_allow_shrink is False
    assert page._axis_width_shrink_deferred is False


def test_pending_merge_false_then_context_true_defers_shrink(qapp):
    """上下文 True 在交互 False 窗口内到达，登记为跨轮补算。"""
    container = FakeContainer(FakePW(20))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True, context=True)
    assert page._axis_width_allow_shrink is False
    assert page._axis_width_shrink_deferred is True


def test_geometry_true_does_not_shrink_at_interaction_tail(qapp):
    """几何 True 合并后当轮及下一轮都不收缩（旧 OR 语义会缩回 48）。"""
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True)  # 默认 context=False
    page._run_axis_width_sync(page.epoch, page._axis_width_sync_token)
    assert container.plot_widget.axis_y.fixedWidth == 64
    qapp.processEvents()
    assert container.plot_widget.axis_y.fixedWidth == 64


def test_context_true_shrinks_in_deferred_round(qapp):
    """上下文 True：当轮严格 no-shrink，下一事件循环补算收缩到 48。"""
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True, context=True)
    page._run_axis_width_sync(page.epoch, page._axis_width_sync_token)
    # 当轮不收缩（交互尾沿只增不减）
    assert container.plot_widget.axis_y.fixedWidth == 64
    assert wait_until(
        lambda: container.plot_widget.axis_y.fixedWidth == 48, timeout_s=2.0
    ), f"width={container.plot_widget.axis_y.fixedWidth}"


def test_interaction_guard_drops_geometry_true(qapp, monkeypatch):
    """交互守卫重排时只保留上下文请求；几何 True 不得登记补算。"""
    monkeypatch.setattr("src.ui.widgets.plot_page.Y_AXIS_WIDTH_SETTLE_MS", 0)
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page._has_active_interaction = lambda: True
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True)  # 默认 context=False
    page._run_axis_width_sync(page.epoch, page._axis_width_sync_token)
    assert page._axis_width_shrink_deferred is False

    # 交互结束后守卫排下的那一轮真正落地（settle=0），宽度不被收缩
    page._has_active_interaction = lambda: False
    assert wait_until(lambda: not page._pending_axis_width_sync, timeout_s=2.0)
    assert container.plot_widget.axis_y.fixedWidth == 64


def test_interaction_guard_keeps_context_deferred(qapp, monkeypatch):
    """交互守卫保留 context=True 的收缩请求，结束后补算落地。"""
    monkeypatch.setattr("src.ui.widgets.plot_page.Y_AXIS_WIDTH_SETTLE_MS", 0)
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page._has_active_interaction = lambda: True
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True, context=True)
    page._run_axis_width_sync(page.epoch, page._axis_width_sync_token)
    assert page._axis_width_shrink_deferred is True

    page._has_active_interaction = lambda: False
    assert wait_until(
        lambda: container.plot_widget.axis_y.fixedWidth == 48, timeout_s=2.0
    ), f"width={container.plot_widget.axis_y.fixedWidth}"


def test_pure_interaction_never_shrinks(qapp):
    """纯交互（仅 False）不变量：当轮与后续都保持当前宽度。"""
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page._run_axis_width_sync(page.epoch, page._axis_width_sync_token)
    assert container.plot_widget.axis_y.fixedWidth == 64
    qapp.processEvents()
    assert container.plot_widget.axis_y.fixedWidth == 64


def test_flush_drains_deferred_shrink_in_one_call(qapp):
    """捕获前 flush 同步排空 deferred，且旧定时器被 token 作废。"""
    container = FakeContainer(FakePW(20))
    container.plot_widget.axis_y.fixedWidth = 64
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page.schedule_axis_width_sync(60000, allow_shrink=True, context=True)

    assert page.flush_axis_width_sync(force=True) is True
    assert container.plot_widget.axis_y.fixedWidth == 48
    assert page._pending_axis_width_sync is False
    # 旧的 60s 定时器已被作废：再泵事件也不会改宽
    qapp.processEvents()
    assert container.plot_widget.axis_y.fixedWidth == 48


def test_stale_epoch_releases_pending(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000)
    page.epoch += 1
    page._run_axis_width_sync(page.epoch - 1, page._axis_width_sync_token)
    assert container.plot_widget.axis_y.widths == []
    assert page._pending_axis_width_sync is False
    assert page._axis_width_dirty is True


def test_superseded_token_is_ignored(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000)
    stale = page._axis_width_sync_token
    page.schedule_axis_width_sync(60000, allow_shrink=False)
    page._run_axis_width_sync(page.epoch, stale)
    assert container.plot_widget.axis_y.widths == []
    assert page._pending_axis_width_sync is True


def test_cancel_pending_marks_axis_width_dirty(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000)
    page.cancel_pending()
    assert page._pending_axis_width_sync is False
    assert page._axis_width_dirty is True


def test_discard_invalidates_queued_timer(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(0)
    page.discard_pending_axis_width()
    qapp.processEvents()
    assert container.plot_widget.axis_y.widths == []


def test_flush_invalidates_queued_timer(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(0)
    page.flush_axis_width_sync()
    assert container.plot_widget.axis_y.widths == [112]
    # 若旧定时器仍执行，会把新测量的 208 写进去
    container.plot_widget.axis_y.textWidth = 200
    qapp.processEvents()
    assert container.plot_widget.axis_y.widths == [112]


def test_switch_activation_chain_rearms_after_discard(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.schedule_axis_width_sync(60000)
    page.epoch += 1
    page.discard_pending_axis_width()  # 切页时对新页的作废
    assert page._pending_axis_width_sync is False
    assert page._axis_width_dirty is True
    # 模拟 _post_activation 消费脏标记后重新调度
    page._axis_width_dirty = False
    page.schedule_axis_width_sync(0)
    qapp.processEvents()
    assert container.plot_widget.axis_y.fixedWidth == 112


def test_width_change_schedules_xlink_self_heal(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    calls = []
    page.schedule_xlink_sync = lambda delay_ms=50: calls.append(delay_ms)
    page._run_axis_width_sync(page.epoch)
    assert calls == [50]
    # 第二轮同值：不重复写、不重复自愈
    page._run_axis_width_sync(page.epoch)
    assert calls == [50]


def test_width_change_notifies_source_candidates(qapp):
    container = FakeContainer(FakePW(100))
    reasons = []
    container.plot_widget.notify_source_candidate = reasons.append
    page = _page(qapp, [container])
    page._run_axis_width_sync(page.epoch)
    assert reasons == ["轴宽"]
    # 第二轮同值：不写宽度也就不重复通知
    page._run_axis_width_sync(page.epoch)
    assert reasons == ["轴宽"]


def test_flush_suppresses_source_candidate_notification(qapp):
    container = FakeContainer(FakePW(100))
    reasons = []
    container.plot_widget.notify_source_candidate = reasons.append
    page = _page(qapp, [container])
    page._pending_axis_width_sync = True
    page.flush_axis_width_sync()
    assert container.plot_widget.axis_y.fixedWidth == 112
    assert reasons == []


def test_set_all_row_height_notifies_layout(qapp):
    container = FakeContainer(FakePW(20))
    reasons = []
    container.plot_widget.notify_source_candidate = reasons.append
    page = _page(qapp, [container])
    page.set_all_row_height(150)
    assert reasons == ["页面布局"]


def test_flush_executes_pending_sync(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page._pending_axis_width_sync = True
    page.flush_axis_width_sync()
    assert container.plot_widget.axis_y.fixedWidth == 112
    assert page._pending_axis_width_sync is False


def test_flush_force_skips_interaction_but_respects_hidden(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page._has_active_interaction = lambda: True
    page._pending_axis_width_sync = True

    assert page.flush_axis_width_sync() is False
    assert container.plot_widget.axis_y.widths == []
    # 交互中 flush 会重排下一轮；force 则允许当轮落定。
    assert page.flush_axis_width_sync(force=True) is True
    assert container.plot_widget.axis_y.fixedWidth == 112

    hidden_container = FakeContainer(FakePW(100))
    hidden_page = _page(qapp, [hidden_container])
    hidden_page._has_active_interaction = lambda: True
    hidden_page._pending_axis_width_sync = True
    hidden_page.widget.hide()

    assert hidden_page.flush_axis_width_sync(force=True) is False
    assert hidden_container.plot_widget.axis_y.widths == []
    assert hidden_page._axis_width_dirty is True


def test_run_axis_width_sync_returns_false_for_late_token(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])

    assert (
        page._run_axis_width_sync(
            page.epoch, token=page._axis_width_sync_token + 1
        )
        is False
    )
    assert container.plot_widget.axis_y.widths == []


def test_flush_without_pending_is_noop(qapp):
    container = FakeContainer(FakePW(100))
    page = _page(qapp, [container])
    page.flush_axis_width_sync()
    assert container.plot_widget.axis_y.widths == []


def test_update_legend_schedules_axis_width_sync():
    calls = []

    class Page:
        def schedule_axis_width_sync(self, *args, context=False, **kwargs):
            calls.append(context)

    class PlotStub:
        page = Page()

        def update_legend_label(self, _html):
            pass

    class DataManagerStub:
        pw = PlotStub()

    manager = MultiCurveManager.__new__(MultiCurveManager)
    manager._data_manager = DataManagerStub()
    manager._build_legend_html = lambda: ""
    manager.update_legend()
    assert calls == [True]
