"""模板管理器：详情区固定高度与滚动可达性。

选中不同模板或搜索过滤时详情区高度必须恒定，不挤压表格；常规长文靠纵向滚动，
无断点长 ASCII 文本靠横向滚动保证全文可达，切换模板后滚动条复位到顶部。
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint

from src.core.plot_config import (
    PlotConfig,
    PlotPageConfig,
    PlotSessionConfig,
)
from src.core.template_manager import TemplateManager
from src.ui.dialogs.template_manager_dialog import TemplateManagerDialog

_TABLE_MIN_HEIGHT = 120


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
    for _ in range(rounds):
        qapp.processEvents()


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


def test_details_panel_height_constant_across_selection_and_resize(
    store, qapp
):
    store.save("one-page", page_count=1)
    store.save("six-page", page_count=6)
    store.save("seven-page", page_count=7)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        initial_detail = dlg._details_scroll.height()
        initial_table = dlg._table.height()
        assert dlg._details_label.text().startswith("选中: -")
        assert initial_detail > 0

        for name in ("one-page", "six-page", "seven-page"):
            _select_named(dlg, qapp, name)
            assert dlg._details_scroll.height() == initial_detail, name
            assert dlg._table.height() == initial_table, name
            assert name in dlg._details_label.text()

        dlg.resize(800, 900)
        _settle(qapp)
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() > initial_table

        dlg.resize(800, dlg.minimumHeight())
        _settle(qapp)
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() >= _TABLE_MIN_HEIGHT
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

        _select_named(dlg, qapp, "long-prose")
        scroll = dlg._details_scroll
        label = dlg._details_label
        viewport = scroll.viewport()
        vbar = scroll.verticalScrollBar()
        assert scroll.height() == initial_detail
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

        vbar.setValue(vbar.maximum())
        _settle(qapp)
        assert vbar.value() > 0, "前提：切换前详情已滚到非零位置"

        _select_named(dlg, qapp, "short-prose")
        assert scroll.verticalScrollBar().value() == 0
        assert scroll.horizontalScrollBar().value() == 0
        assert scroll.height() == initial_detail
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
        scroll = dlg._details_scroll
        label = dlg._details_label

        for name in ("long-ascii-desc", long_name):
            _select_named(dlg, qapp, name)
            viewport = scroll.viewport()
            hbar = scroll.horizontalScrollBar()
            assert scroll.height() == initial_detail, name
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

        _select_named(dlg, qapp, "ordinary-template")
        assert scroll.horizontalScrollBar().value() == 0
        assert scroll.verticalScrollBar().value() == 0
        assert scroll.height() == initial_detail
    finally:
        dlg.close()
        dlg.deleteLater()


def test_search_filter_clears_details_without_height_change(store, qapp):
    store.save("filter-target", page_count=2)
    dlg = store.open_dialog()
    try:
        dlg.show()
        _settle(qapp)
        initial_detail = dlg._details_scroll.height()
        _select_named(dlg, qapp, "filter-target")
        selected_table = dlg._table.height()
        assert "filter-target" in dlg._details_label.text()

        dlg._search_edit.setText("no-such-template")
        _settle(qapp)
        assert dlg._details_label.text().startswith("选中: -")
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() == selected_table
        assert not any(b.isEnabled() for b in dlg._selection_buttons())

        dlg._search_edit.setText("")
        _settle(qapp)
        assert dlg._details_scroll.height() == initial_detail
        assert dlg._table.height() == selected_table
    finally:
        dlg.close()
        dlg.deleteLater()
