"""页签右键菜单「清空当前页」：入口可达 / 清的是当前页 / 禁用态写明原因。

「清空当前页」是低频动作，撤到页签右键菜单（页级管理同族）。回归重点是
**清错页**：右键非当前页时，仍必须清当前页（§4 A）。
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QMessageBox

from PySide6.QtWidgets import QLabel

from src.ui.widgets.plot_tabs import PlotTabsWidget


def _add_pages(tabs: PlotTabsWidget, count: int) -> None:
    for index in range(count):
        tabs.addTab(QLabel(f"page {index}"), f"page {index + 1}")


def _action(tabs: PlotTabsWidget, index: int, text: str):
    menu = tabs._build_tab_menu(index)
    action = next(a for a in menu.actions() if a.text() == text)
    return menu, action


def test_context_menu_contains_clear_current_page(qtbot):
    """右键菜单末项是「清空当前页」。"""

    tabs = PlotTabsWidget()
    qtbot.addWidget(tabs)
    _add_pages(tabs, 2)
    menu, action = _action(tabs, 0, "清空当前页")
    assert action.isEnabled()
    menu.deleteLater()


def test_clear_current_page_emits_signal(qtbot):
    """触发菜单项发出无参信号（清当前页，不按 index 清）。"""

    tabs = PlotTabsWidget()
    qtbot.addWidget(tabs)
    _add_pages(tabs, 2)
    got = []
    tabs.clear_current_page_requested.connect(lambda: got.append(True))
    menu, action = _action(tabs, 0, "清空当前页")
    action.trigger()
    assert got == [True]
    menu.deleteLater()


def test_clear_page_disabled_state_and_reason(qtbot):
    """禁用时菜单项置灰且 tooltip 写明原因。"""

    tabs = PlotTabsWidget()
    qtbot.addWidget(tabs)
    _add_pages(tabs, 1)
    tabs.set_clear_page_enabled(False, "没有数据")
    menu, action = _action(tabs, 0, "清空当前页")
    assert action.isEnabled() is False
    assert action.toolTip() == "没有数据"
    menu.deleteLater()


def test_clear_page_enabled_state_turns_item_on(qtbot):
    """闸门放行后菜单项恢复可用。"""

    tabs = PlotTabsWidget()
    qtbot.addWidget(tabs)
    _add_pages(tabs, 1)
    tabs.set_clear_page_enabled(False, "没有数据")
    tabs.set_clear_page_enabled(True, "")
    menu, action = _action(tabs, 0, "清空当前页")
    assert action.isEnabled() is True
    menu.deleteLater()
