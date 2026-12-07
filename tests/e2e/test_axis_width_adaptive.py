"""Y 轴左边缘宽度自适应 e2e：真实 AxisItem.textWidth 驱动列级等宽。

``textWidth`` 由 pyqtgraph 在绘制时回写；offscreen 下用 ``scene().render()``
强制一次真实渲染，再触发页级同步。setYRange 会进入交互态，需等 50ms
交互防抖落地后再同步（与真实用户松手后的时序一致）。
"""

import pytest

from PySide6.QtGui import QImage, QPainter

from src.core.config import Y_AXIS_WIDTH_MAX_PX, Y_AXIS_WIDTH_MIN_PX
from tests.fixtures.waits import settle


def _render_scene(widget) -> None:
    image = QImage(400, 400, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        widget.scene().render(painter)
    finally:
        painter.end()


def _settle_axis_width(page, qtbot, timeout=4000):
    """等交互收尾且挂起的轴宽同步真正落地，避免采到初始 48px。"""
    qtbot.waitUntil(
        lambda: not page._has_active_interaction()
        and not page._pending_axis_width_sync,
        timeout=timeout,
    )


@pytest.fixture()
def two_rows(loaded_window, qapp, qtbot):
    """同页 2 行 × 1 列：上图画 speed，下图画 rpm（同一列才共享宽度）。"""
    mw = loaded_window
    page = mw.current_page
    for container in page.plot_widgets:
        container.plot_widget.clear_plot_item()
    mw.layout_manager.set_plots_visible(2, 1)
    qtbot.waitUntil(lambda: len(page.visible_containers()) == 2, timeout=5000)
    top, bottom = (c.plot_widget for c in page.visible_containers())
    assert top.plot_variable("speed")
    assert bottom.plot_variable("rpm")
    for pw in (top, bottom):
        qapp.processEvents()
        qtbot.waitUntil(
            lambda pw=pw: pw.view_box.sceneBoundingRect().height() > 100,
            timeout=5000,
        )
    settle()
    _settle_axis_width(page, qtbot)
    return mw, page, top, bottom


@pytest.mark.full_matrix
def test_column_width_equal_and_quantized(two_rows, qapp):
    _mw, page, top, bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)

    width = top.axis_y.fixedWidth
    assert width == bottom.axis_y.fixedWidth
    assert Y_AXIS_WIDTH_MIN_PX <= width <= Y_AXIS_WIDTH_MAX_PX
    assert width % 8 == 0


@pytest.mark.full_matrix
def test_large_tick_text_grows_column_width(two_rows, qapp, qtbot):
    _mw, page, top, bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)
    base = top.axis_y.fixedWidth

    top.view_box.setLimits(yMin=None, yMax=None)
    top.view_box.enableAutoRange(y=False)
    top.view_box.setYRange(-1234567.0, 0.0, padding=0.0)
    assert top.axis_y.range[0] < -1e6
    _settle_axis_width(page, qtbot)
    qapp.processEvents()
    _render_scene(top)
    page._run_axis_width_sync(page.epoch)

    grown = top.axis_y.fixedWidth
    assert grown > base
    assert grown == bottom.axis_y.fixedWidth
    assert grown % 8 == 0


@pytest.mark.full_matrix
def test_hiding_curve_triggers_shrink_after_settle(two_rows, qapp, qtbot):
    """update_legend 收尾调度：最后一条可见曲线隐藏后，列宽回落基础值。"""
    _mw, page, top, bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)
    base = top.axis_y.fixedWidth

    top.view_box.setLimits(yMin=None, yMax=None)
    top.view_box.enableAutoRange(y=False)
    top.view_box.setYRange(-1234567.0, 0.0, padding=0.0)
    _settle_axis_width(page, qtbot)
    qapp.processEvents()
    _render_scene(top)
    page._run_axis_width_sync(page.epoch)
    assert top.axis_y.fixedWidth > base

    top._multi_curve_manager.toggle_curve_visibility_by_name("speed")
    qtbot.waitUntil(lambda: top.axis_y.fixedWidth == base, timeout=3000)
    assert bottom.axis_y.fixedWidth == base


@pytest.mark.full_matrix
def test_reload_settles_width_without_interaction(two_rows, qapp, qtbot):
    """reload 收尾兜底通道：无用户交互，宽度经数据重建钩子静默回落。"""
    mw, page, top, _bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)
    base = top.axis_y.fixedWidth

    top.view_box.setLimits(yMin=None, yMax=None)
    top.view_box.enableAutoRange(y=False)
    top.view_box.setYRange(-1234567.0, 0.0, padding=0.0)
    _settle_axis_width(page, qtbot)
    qapp.processEvents()
    _render_scene(top)
    page._run_axis_width_sync(page.epoch)
    assert top.axis_y.fixedWidth > base

    # 初始加载可能仍在收尾；reload 期间被互斥挡住会直接 no-op（既有 reload e2e 同款前置）
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    version = mw._data_version
    mw.file_loader_manager.reload_data()
    qtbot.waitUntil(lambda: mw._data_version > version, timeout=5000)
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    qtbot.waitUntil(lambda: top.axis_y.fixedWidth == base, timeout=5000)


@pytest.mark.full_matrix
def test_interaction_grow_does_not_shrink_back(two_rows, qapp, qtbot):
    """消极回缩：放大变宽后缩回小范围，宽度保持；上下文变化才允许收缩。"""
    _mw, page, top, _bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)
    base = top.axis_y.fixedWidth

    top.view_box.setLimits(yMin=None, yMax=None)
    top.view_box.enableAutoRange(y=False)
    top.view_box.setYRange(-1234567.0, 0.0, padding=0.0)
    _settle_axis_width(page, qtbot)
    qapp.processEvents()
    _render_scene(top)
    page._run_axis_width_sync(page.epoch)
    grown = top.axis_y.fixedWidth
    assert grown > base

    # 缩回小范围并走一次交互收尾：宽度不回缩
    top.view_box.setYRange(0.0, 50.0, padding=0.0)
    _settle_axis_width(page, qtbot)
    qapp.processEvents()
    _render_scene(top)
    page._run_axis_width_sync(page.epoch)
    assert top.axis_y.fixedWidth == grown

    # 上下文变化（显隐）允许收缩回基础值
    top._multi_curve_manager.toggle_curve_visibility_by_name("speed")
    qtbot.waitUntil(lambda: top.axis_y.fixedWidth == base, timeout=3000)
