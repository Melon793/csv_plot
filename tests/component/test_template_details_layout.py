"""模板管理器：详情区可拖动、首选高度确定与滚动可达性。

选中不同模板或搜索过滤时详情区与表格高度必须稳定，不因内容变化跳动；
常规长文靠纵向滚动，无断点长 ASCII 文本靠横向滚动保证全文可达，切换模板后
滚动条复位到顶部。详情区与表格之间由垂直 QSplitter 分隔，用户可自由拖动，
但受最小高度约束且窗口缩放/隐藏再显示不得重置用户设定。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFrame, QSplitter

from src.core.plot_config import (
    PlotConfig,
    PlotPageConfig,
    PlotSessionConfig,
)
from src.core.template_manager import TemplateManager
from src.ui.dialogs.template_manager_dialog import TemplateManagerDialog
from tests.fixtures.waits import settle

_TABLE_MIN_HEIGHT = 120
_DETAILS_MIN_HEIGHT = 80


class _TemplateStore:
    """先集中写盘，再新建管理器交给对话框。

    QFileSystemWatcher 的目录变更事件经事件循环延迟送达；若在对话框已显示、
    详情已滚动之后触发 template_list_changed，会重建列表并把滚动条复位。
    测试里在全部写盘完成后再创建读侧管理器，避免这层异步干扰。
    """

    def __init__(self, path: Path):
        self._path = path
        self._writer = TemplateManager(storage_path=path)

    def save(self, name: str, *, page_count: int = 1, description: str = ""):
        config = PlotSessionConfig(
            pages=[
                _page(f"页面 {index}", 4, 4)
                for index in range(1, page_count + 1)
            ]
        )
        return self._writer.save_template(config, name, description)

    def save_template(self, config: PlotSessionConfig, name: str):
        return self._writer.save_template(config, name)

    def open_dialog(self):
        return TemplateManagerDialog(
            TemplateManager(storage_path=self._path)
        )


@pytest.fixture()
def store(qapp, tmp_path):
    return _TemplateStore(tmp_path / "templates")


def _settle(qapp, rounds: int = 3):
    """多轮处理事件，让布局与滚动区域尺寸收敛。"""
    settle(rounds)


def _page(title: str, rows: int = 1, cols: int = 1) -> PlotPageConfig:
    return PlotPageConfig(
        title=title,
        layout_rows=rows,
        layout_cols=cols,
        plots=[PlotConfig(curves=["v1"])],
    )


def _row_named(dlg: TemplateManagerDialog, name: str) -> int:
    for row in range(dlg._table.rowCount()):
        item = dlg._table.item(row, 0)
        if item is not None and item.text() == name:
            return row
    raise AssertionError(f"模板 {name!r} 不在列表里")


def _select_named(dlg: TemplateManagerDialog, qapp, name: str):
    dlg._table.selectRow(_row_named(dlg, name))
    _settle(qapp)


def _usable_splitter_height(dlg: TemplateManagerDialog) -> int:
    splitter = dlg._splitter
    return (
        splitter.height()
        - splitter.handleWidth() * (splitter.count() - 1)
    )


def _assert_splitter_geometry(dlg: TemplateManagerDialog):
    splitter = dlg._splitter
    assert abs(
        sum(splitter.sizes()) - _usable_splitter_height(dlg)
    ) <= 1


def _drag_details_handle(dlg: TemplateManagerDialog, qapp, dy: int):
    handle = dlg._splitter.handle(1)
    start = handle.rect().center()
    end = start + QPoint(0, dy)
    QTest.mousePress(
        handle,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        start,
    )
    QTest.mouseMove(handle, end, delay=1)
    QTest.mouseRelease(
        handle,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        end,
    )
    _settle(qapp)


def test_details_initial_height_matches_preferred_and_stable_on_selection(
    store, qapp
):
    store.save("one-page", page_count=1)
    store.save("six-page", page_count=6)
    store.save("seven-page", page_count=7)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        preferred = dlg._details_scroll.sizeHint().height()
        usable = _usable_splitter_height(dlg)
        assert preferred > 0
        assert usable >= _TABLE_MIN_HEIGHT + _DETAILS_MIN_HEIGHT
        expected = max(
            _DETAILS_MIN_HEIGHT,
            min(preferred, usable - _TABLE_MIN_HEIGHT),
        )
        initial_detail = dlg._details_scroll.height()
        initial_table = dlg._table.height()
        initial_hint = dlg._details_scroll.sizeHint()
        assert abs(initial_detail - expected) <= 1
        assert initial_detail >= _DETAILS_MIN_HEIGHT
        assert initial_table >= _TABLE_MIN_HEIGHT
        assert dlg._details_label.text().startswith("选中: -")
        _assert_splitter_geometry(dlg)

        for name in ("one-page", "six-page", "seven-page"):
            _select_named(dlg, qapp, name)
            assert dlg._details_scroll.height() == initial_detail, name
            assert dlg._table.height() == initial_table, name
            assert name in dlg._details_label.text()
            assert dlg._details_scroll.sizeHint() == initial_hint
            _assert_splitter_geometry(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_initial_split_respects_constrained_height(store, qapp):
    store.save("one-page", page_count=1)
    dlg = store.open_dialog()
    try:
        dlg.resize(800, 420)
        dlg.show()
        _settle(qapp)
        preferred = dlg._details_scroll.sizeHint().height()
        usable = _usable_splitter_height(dlg)
        assert usable >= _TABLE_MIN_HEIGHT + _DETAILS_MIN_HEIGHT
        assert usable - _TABLE_MIN_HEIGHT < preferred, "前提：初始高度确实受限"
        expected = max(
            _DETAILS_MIN_HEIGHT,
            min(preferred, usable - _TABLE_MIN_HEIGHT),
        )
        assert abs(dlg._details_scroll.height() - expected) <= 1
        assert dlg._details_scroll.height() >= _DETAILS_MIN_HEIGHT
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
        _assert_splitter_geometry(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_window_resize_grows_table_and_keeps_minimums(store, qapp):
    store.save("one-page", page_count=1)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        initial_detail = dlg._details_scroll.height()
        initial_table = dlg._table.height()
        _assert_splitter_geometry(dlg)

        dlg.resize(800, 900)
        _settle(qapp)
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() > initial_table
        _assert_splitter_geometry(dlg)

        dlg.resize(800, dlg.minimumHeight())
        _settle(qapp)
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
        assert dlg._details_scroll.height() >= _DETAILS_MIN_HEIGHT
        _assert_splitter_geometry(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_long_prose_description_scrolls_and_resets_scroll_on_selection(
    store, qapp
):
    long_desc = "模板描述内容。" * 200
    store.save("long-prose", description=long_desc)
    store.save("short-prose", description="短描述")
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        initial_detail = dlg._details_scroll.height()
        initial_hint = dlg._details_scroll.sizeHint()

        _select_named(dlg, qapp, "long-prose")
        scroll = dlg._details_scroll
        label = dlg._details_label
        viewport = scroll.viewport()
        vbar = scroll.verticalScrollBar()
        assert scroll.height() == initial_detail
        assert scroll.sizeHint() == initial_hint
        assert long_desc in label.text()
        assert vbar.maximum() > 0
        assert label.height() > viewport.height()

        vbar.setValue(vbar.maximum())
        _settle(qapp)
        bottom_y = label.mapTo(
            viewport, QPoint(0, label.height() - 1)
        ).y()
        assert bottom_y < viewport.height()
        max_800 = vbar.maximum()

        narrow_w = dlg.minimumWidth()
        dlg.resize(narrow_w, 600)
        _settle(qapp)
        assert dlg.width() == narrow_w
        assert scroll.height() == initial_detail
        assert vbar.maximum() >= max_800
        if narrow_w < 800:
            assert vbar.maximum() > max_800
        _assert_splitter_geometry(dlg)

        vbar.setValue(vbar.maximum())
        _settle(qapp)
        assert vbar.value() > 0, "前提：切换前详情已滚到非零位置"

        _select_named(dlg, qapp, "short-prose")
        assert scroll.verticalScrollBar().value() == 0
        assert scroll.horizontalScrollBar().value() == 0
        assert scroll.height() == initial_detail
        assert scroll.sizeHint() == initial_hint
        assert "short-prose" in label.text()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_long_unbreakable_ascii_text_reachable_by_horizontal_scroll(
    store, qapp
):
    store.save("long-ascii-desc", description="A" * 500)
    long_name = "template_" + "x" * 160
    long_title = "segment_" * 50
    store.save_template(
        PlotSessionConfig(pages=[_page(long_title)]), long_name
    )
    store.save("ordinary-template", description="普通描述")

    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        initial_detail = dlg._details_scroll.height()
        initial_hint = dlg._details_scroll.sizeHint()
        initial_width = dlg.width()
        initial_scroll_width = dlg._details_scroll.width()
        scroll = dlg._details_scroll
        label = dlg._details_label

        for name in ("long-ascii-desc", long_name):
            _select_named(dlg, qapp, name)
            viewport = scroll.viewport()
            hbar = scroll.horizontalScrollBar()
            assert scroll.height() == initial_detail, name
            assert scroll.sizeHint() == initial_hint, name
            assert dlg.width() == initial_width, name
            assert scroll.width() == initial_scroll_width, name
            assert hbar.maximum() > 0, name
            assert (
                label.width() > viewport.width()
                or scroll.widget().width() > viewport.width()
            ), name

            hbar.setValue(hbar.maximum())
            _settle(qapp)
            right_x = label.mapTo(
                viewport, QPoint(label.width() - 1, 0)
            ).x()
            assert 0 <= right_x < viewport.width(), name
            _assert_splitter_geometry(dlg)

        _select_named(dlg, qapp, "ordinary-template")
        assert scroll.horizontalScrollBar().value() == 0
        assert scroll.verticalScrollBar().value() == 0
        assert scroll.height() == initial_detail
        assert scroll.sizeHint() == initial_hint
        assert dlg.width() == initial_width
        assert scroll.width() == initial_scroll_width
    finally:
        dlg.close()
        dlg.deleteLater()


def test_search_filter_clears_details_without_height_change(store, qapp):
    store.save("filter-target", page_count=2)
    store.save("other-template", page_count=1)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        initial_detail = dlg._details_scroll.height()
        initial_table = dlg._table.height()
        _select_named(dlg, qapp, "filter-target")
        selected_table = dlg._table.height()
        assert selected_table == initial_table
        assert dlg._details_scroll.height() == initial_detail
        assert "filter-target" in dlg._details_label.text()

        # 选中模板仍匹配搜索词：列表重建后选中与详情保留，高度稳定
        dlg._search_edit.setText("filter")
        _settle(qapp)
        assert dlg._table.rowCount() == 1
        assert "filter-target" in dlg._details_label.text()
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() == selected_table

        dlg._search_edit.setText("no-such-template")
        _settle(qapp)
        assert dlg._details_label.text().startswith("选中: -")
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() == selected_table
        assert not any(b.isEnabled() for b in dlg._selection_buttons())
        _assert_splitter_geometry(dlg)

        dlg._search_edit.setText("")
        _settle(qapp)
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() == selected_table
        _assert_splitter_geometry(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_details_splitter_is_draggable_and_keeps_user_height(store, qapp):
    store.save("one-page", page_count=1)
    store.save("six-page", page_count=6)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        splitter = dlg._splitter
        assert isinstance(splitter, QSplitter)
        assert splitter.orientation() == Qt.Orientation.Vertical
        assert splitter.count() == 2
        assert splitter.childrenCollapsible() is False
        assert splitter.handleWidth() == 5
        assert splitter.widget(0) is dlg._table
        assert splitter.widget(1) is dlg._details_scroll
        assert dlg._table.parentWidget() is splitter
        assert dlg._details_scroll.parentWidget() is splitter
        _assert_splitter_geometry(dlg)

        initial_detail = dlg._details_scroll.height()
        initial_table = dlg._table.height()
        assert initial_table - _TABLE_MIN_HEIGHT >= 20
        drag_up = max(
            10, min(60, (initial_table - _TABLE_MIN_HEIGHT) // 2)
        )
        _drag_details_handle(dlg, qapp, -drag_up)
        dragged_detail = dlg._details_scroll.height()
        dragged_table = dlg._table.height()
        assert abs((dragged_detail - initial_detail) - drag_up) <= 2
        assert abs((initial_table - dragged_table) - drag_up) <= 2
        assert abs(
            (dragged_detail + dragged_table)
            - (initial_detail + initial_table)
        ) <= 1
        _assert_splitter_geometry(dlg)

        # 内容变化不重置用户拖动高度：切换模板、重建列表、过滤/清空搜索
        _select_named(dlg, qapp, "six-page")
        assert dlg._details_scroll.height() == dragged_detail
        assert dlg._table.height() == dragged_table
        dlg._refresh_template_list()
        _settle(qapp)
        assert dlg._details_scroll.height() == dragged_detail
        assert dlg._table.height() == dragged_table

        dlg._search_edit.setText("six")
        _settle(qapp)
        assert "six-page" in dlg._details_label.text()
        assert dlg._details_scroll.height() == dragged_detail
        assert dlg._table.height() == dragged_table
        dlg._search_edit.setText("")
        _settle(qapp)
        assert dlg._details_scroll.height() == dragged_detail
        assert dlg._table.height() == dragged_table

        # 窗口放大仍由表格吸收新增高度，保持用户拖动高度
        dlg.resize(800, 900)
        _settle(qapp)
        assert dlg._details_scroll.height() == dragged_detail
        assert dlg._table.height() > dragged_table
        table_after_grow = dlg._table.height()
        _assert_splitter_geometry(dlg)

        # 隐藏后再次显示不重复应用首显尺寸，保持用户高度
        dlg.hide()
        _settle(qapp)
        dlg.show()
        _settle(qapp)
        assert dlg._details_scroll.height() == dragged_detail
        assert dlg._table.height() == table_after_grow
        _assert_splitter_geometry(dlg)

        # 交互式越界拖动与极限 setSizes：两侧都不低于最小高度且不折叠
        _drag_details_handle(dlg, qapp, -2000)
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
        assert dlg._details_scroll.height() >= _DETAILS_MIN_HEIGHT
        assert dlg._details_scroll.height() > dragged_detail
        _assert_splitter_geometry(dlg)

        _drag_details_handle(dlg, qapp, 3000)
        assert dlg._details_scroll.height() >= _DETAILS_MIN_HEIGHT
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
        assert dlg._details_scroll.height() <= dragged_detail
        _assert_splitter_geometry(dlg)

        splitter.setSizes([1, 9999])
        _settle(qapp)
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
        assert dlg._details_scroll.height() >= _DETAILS_MIN_HEIGHT
        splitter.setSizes([9999, 1])
        _settle(qapp)
        assert dlg._details_scroll.height() >= _DETAILS_MIN_HEIGHT
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
        _assert_splitter_geometry(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_details_scroll_style_preserves_transparency(store, qapp):
    store.save("one-page", page_count=1)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        scroll = dlg._details_scroll
        assert dlg.styleSheet() == ""
        assert scroll.styleSheet() == ""
        assert scroll.frameShape() == QFrame.Shape.NoFrame
        assert scroll.autoFillBackground() is False
        assert scroll.viewport().autoFillBackground() is False
        assert scroll.widget().autoFillBackground() is False
        assert scroll.widget().layout().contentsMargins().right() >= 16
    finally:
        dlg.close()
        dlg.deleteLater()


def test_details_scrollbar_has_no_classic_black_outline(store, qapp):
    """溢出态顶层截图采样滚动条区域：确保不再退化为 QCommonStyle 纯黑框线。

    显式固定浅色 palette 避免系统深色模式下深灰滑块触发误报；像素采样主要
    在 macOS ``cocoa`` 生效（``offscreen``/Fusion 不复现 QMacStyle 退化）。
    """
    from PySide6.QtGui import QColor, QPalette

    store.save("many-pages", page_count=30, description="多行详情\n" * 20)
    dlg = store.open_dialog()
    light = QPalette()
    light.setColor(QPalette.ColorRole.Window, QColor("#ECECEC"))
    light.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
    light.setColor(QPalette.ColorRole.WindowText, QColor("#1F2329"))
    light.setColor(QPalette.ColorRole.Text, QColor("#1F2329"))
    dlg.setPalette(light)
    try:
        dlg.resize(800, 420)
        dlg.show()
        dlg._table.selectRow(0)
        _settle(qapp)
        assert dlg.styleSheet() == ""
        assert dlg._details_scroll.styleSheet() == ""
        bar = dlg._details_scroll.verticalScrollBar()
        assert bar.maximum() > 0
        img = dlg.grab().toImage()
        dpr = img.devicePixelRatio()
        tl = bar.mapTo(dlg, QPoint(0, 0))
        dark = 0
        for y in range(int(tl.y() * dpr), int((tl.y() + bar.height()) * dpr)):
            for x in range(int(tl.x() * dpr), int((tl.x() + bar.width()) * dpr)):
                if 0 <= x < img.width() and 0 <= y < img.height():
                    if img.pixelColor(x, y).lightness() < 15:
                        dark += 1
        assert dark == 0, f"滚动条区域出现纯黑框线像素（{dark} px）"
    finally:
        dlg.close()
        dlg.deleteLater()


def test_details_scroll_keeps_dark_palette(store, qapp):
    """TemplateManagerDialog 是原生对话框，light_surface=False 不得把深色 Base 改白。"""
    from PySide6.QtGui import QColor, QPalette

    store.save("one-page", page_count=1)
    orig_pal = QPalette(qapp.palette())
    dark = QPalette(orig_pal)
    dark.setColor(QPalette.ColorRole.Base, QColor("#1E1E1E"))
    dark.setColor(QPalette.ColorRole.Window, QColor("#2B2B2B"))
    qapp.setPalette(dark)
    dlg = store.open_dialog()
    try:
        assert dlg._details_scroll.palette().color(QPalette.ColorRole.Base) == QColor("#1E1E1E")
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.setPalette(orig_pal)


def test_initial_split_sizes_skips_retry_while_hidden(store, monkeypatch):
    from src.ui.dialogs import template_manager_dialog as tmd

    store.save("one-page", page_count=1)
    dlg = store.open_dialog()
    calls = []
    monkeypatch.setattr(tmd.QTimer, "singleShot", lambda *a, **k: calls.append(a))
    try:
        assert dlg.isVisible() is False
        dlg._apply_initial_split_sizes()
        assert calls == []
        assert dlg._initial_split_retry_count == 0
        assert dlg._initial_split_sizes_applied is False
    finally:
        dlg.close()
        dlg.deleteLater()


def test_initial_split_sizes_retry_stops_at_cap(store, qapp, monkeypatch):
    from src.ui.dialogs import template_manager_dialog as tmd

    store.save("one-page", page_count=1)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        monkeypatch.setattr(dlg._splitter, "height", lambda: 0)
        dlg._initial_split_sizes_applied = False
        dlg._initial_split_retry_count = 0

        dlg._apply_initial_split_sizes()
        _settle(qapp, rounds=10)

        assert dlg._initial_split_retry_count == tmd._INITIAL_SPLIT_MAX_RETRIES
        assert dlg._initial_split_sizes_applied is True
    finally:
        dlg.close()
        dlg.deleteLater()
