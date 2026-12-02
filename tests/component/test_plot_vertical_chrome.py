"""Plot 纵向 chrome 回归测试（offscreen component）。

契约：
- 单行/空图 header = legend 高 + LEGEND_TOP_PAD，不再强制 2 行高；
- 2+ 行 header 仍为 legend 高 + LEGEND_TOP_PAD；
- plot ``ci`` 下边距 3、右 10；PlotContainer 下边距 3、右 5；
- 光标 X 徽标文档边距 3，盒底余量 >=1px（不写死字体绝对像素）。
"""

from __future__ import annotations

import pandas as pd

from PySide6.QtWidgets import QWidget

from src.ui.widgets.plot_container import PlotContainerWidget
from src.ui.widgets.plot_ui_manager import LEGEND_TOP_PAD
from tests.fixtures.waits import flush_deferred_deletes, settle, wait_until


_SIZE_900 = (900, 460)


def _show_plot(plot_factory, df=None, size=_SIZE_900):
    """构造并显示 plot；几何断言前必须让宿主与 pw 都可见。"""
    pw = plot_factory(df)
    pw.resize(*size)
    pw.window().show()
    pw.show()
    settle()
    return pw


def _plot_all(pw, names) -> None:
    for name in names:
        assert pw.plot_variable(
            name, show_duplicate_warning=False, quiet=True
        )
    settle()


def _legend_line_count(pw) -> int:
    block = pw.legend_label.document().firstBlock()
    layout = block.layout() if block.isValid() else None
    return layout.lineCount() if layout is not None else 0


def _header_h(pw) -> float:
    # QGraphicsWidget 没有 height()，几何尺寸必须走 geometry()
    return pw._header_widget.geometry().height()


def _expected_header(pw) -> float:
    return pw.legend_label.height() + LEGEND_TOP_PAD


def _assert_top_pad(pw) -> None:
    assert _header_h(pw) - pw.legend_label.height() == LEGEND_TOP_PAD
    # 4px 必须在 label 上方：proxy 底贴 header 底，顶偏移 == LEGEND_TOP_PAD
    header = pw._header_widget.sceneBoundingRect()
    proxy = pw._legend_proxy.sceneBoundingRect()
    assert abs((proxy.top() - header.top()) - LEGEND_TOP_PAD) <= 0.5
    assert abs(proxy.bottom() - header.bottom()) <= 0.5


def test_single_line_header_has_top_pad(plot_factory):
    """单行图例：header = legend 高 + 顶部留白，不再保留 2 行下限。"""
    pw = _show_plot(plot_factory)
    _plot_all(pw, ["a"])

    assert wait_until(
        lambda: _header_h(pw) == _expected_header(pw)
    ), f"header={_header_h(pw)} legend={pw.legend_label.height()}"
    assert _legend_line_count(pw) == 1
    _assert_top_pad(pw)


def test_empty_plot_header_has_top_pad(plot_factory):
    """空图 placeholder 状态：header = legend 高 + 顶部留白，占位文字仍可显示。"""
    pw = _show_plot(plot_factory)
    pw._plot_ui_manager.update_legend_height()

    assert wait_until(
        lambda: _header_h(pw) == _expected_header(pw)
    ), f"header={_header_h(pw)} legend={pw.legend_label.height()}"
    _assert_top_pad(pw)
    assert pw.legend_label.placeholderText() == "channel name"


def test_multi_line_header_has_top_pad(plot_factory):
    """2+ 行图例：header = legend 高 + 顶部留白，多行行为不被带偏。"""
    names = [
        f"very_long_variable_name_number_{i}_with_more_suffix"
        for i in range(3)
    ]
    df = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in names})
    pw = _show_plot(plot_factory, df, size=(420, 460))
    _plot_all(pw, names)

    assert wait_until(lambda: _legend_line_count(pw) >= 2), (
        f"legend lines={_legend_line_count(pw)}"
    )
    assert wait_until(
        lambda: _header_h(pw) == _expected_header(pw)
    ), f"header={_header_h(pw)} legend={pw.legend_label.height()}"
    _assert_top_pad(pw)


def test_compact_bottom_insets(plot_factory):
    """底部内边距压缩：plot ci 与容器边距只动下边，右/左/上不锁死。"""
    pw = _show_plot(plot_factory)
    margins = pw.ci.layout.getContentsMargins()
    assert margins[3] == 3, f"plot ci bottom={margins[3]}"
    assert margins[2] == 10, f"plot ci right={margins[2]}"

    plot_stub = QWidget()  # addWidget 后 reparent 到 container，随其销毁
    container = PlotContainerWidget(plot_stub)
    cm = container.layout().contentsMargins()
    assert cm.bottom() == 3, f"container bottom={cm.bottom()}"
    assert cm.right() == 5, f"container right={cm.right()}"
    container.deleteLater()
    flush_deferred_deletes()


def test_cursor_x_label_fits_above_widget_bottom(plot_factory):
    """光标 X 徽标：文档边距压缩后，盒底到控件底边仍有 >=1px 余量。"""
    pw = _show_plot(plot_factory)
    _plot_all(pw, ["a"])

    label = pw._cursor_manager._get_x_label_from_pool(0)
    label.setText("12345.67")
    assert label.textItem.document().documentMargin() == 3

    badge_h = label.boundingRect().height()
    clear = pw.height() - pw.view_box.sceneBoundingRect().bottom() - badge_h
    assert clear >= 1, (
        f"badge_h={badge_h} clear={clear:.1f} "
        f"pw_h={pw.height()} vb_bottom="
        f"{pw.view_box.sceneBoundingRect().bottom():.1f}"
    )
