"""Y 轴左边缘宽度自适应 e2e：真实 AxisItem.textWidth 驱动列级等宽。

``textWidth`` 由 pyqtgraph 在绘制时回写；offscreen 下用 ``scene().render()``
强制一次真实渲染，再触发页级同步。setYRange 会进入交互态，需等 50ms
交互防抖落地后再同步（与真实用户松手后的时序一致）。
"""

import pytest

from PySide6.QtGui import QImage, QPainter

from tests.fixtures.waits import settle


def _render_scene(widget) -> None:
    image = QImage(400, 400, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        widget.scene().render(painter)
    finally:
        painter.end()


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
    return page, top, bottom


@pytest.mark.full_matrix
def test_column_width_equal_and_quantized(two_rows, qapp):
    page, top, bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)

    width = top.axis_y.fixedWidth
    assert width == bottom.axis_y.fixedWidth
    assert 40 <= width <= 160
    assert width % 8 == 0


@pytest.mark.full_matrix
def test_large_tick_text_grows_column_width(two_rows, qapp, qtbot):
    page, top, bottom = two_rows
    qapp.processEvents()
    page._run_axis_width_sync(page.epoch)
    base = top.axis_y.fixedWidth

    top.view_box.setLimits(yMin=None, yMax=None)
    top.view_box.enableAutoRange(y=False)
    top.view_box.setYRange(-1234567.0, 0.0, padding=0.0)
    assert top.axis_y.range[0] < -1e6
    qtbot.wait(120)
    qapp.processEvents()
    _render_scene(top)
    page._run_axis_width_sync(page.epoch)

    grown = top.axis_y.fixedWidth
    assert grown > base
    assert grown == bottom.axis_y.fixedWidth
    assert grown % 8 == 0
