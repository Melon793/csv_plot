"""主窗口导出入口：顶栏 RibbonButton、动作闸门、折叠与快捷键。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.ui.widgets.ribbon_button import COMPACT_WIDTH, RibbonButton


@pytest.fixture()
def entry_window(qapp, app_settings, monkeypatch, qtbot):
    """真实 MainWindow（离屏）：顶栏导出入口需要真窗口才量得到。"""

    from tests.e2e.conftest import _build_main_window, _teardown_main_window

    mw = _build_main_window(monkeypatch, qtbot, ["csv_plot_export_entry"])
    mw.resize(1200, 800)
    qapp.processEvents()
    # 无数据时启动页不建矩阵；入口测试显式建 1×1，模拟已有绘图区。
    mw.current_page.ensure_matrix(1, 1)
    mw.sync_action_buttons()
    QApplication.processEvents()
    yield mw
    _teardown_main_window(mw, qapp, qtbot, monkeypatch)


def _enable(mw):
    mw.set_action_availability(True)
    QApplication.processEvents()
    assert mw.current_page.visible_containers()


def test_export_button_is_ribbon_button_with_label(entry_window):
    mw = entry_window
    assert isinstance(mw.export_btn, RibbonButton)
    assert mw.export_btn.text() == "导出"


def test_export_button_is_rightmost_after_separator(entry_window):
    """导出独立成第三簇：顶栏最右端，与预留槽之间用 1px 发丝线隔开。"""

    mw = entry_window
    layout = mw._top_bar_layout
    assert layout.itemAt(layout.count() - 1).widget() is mw.export_btn
    separator = layout.itemAt(layout.count() - 2).widget()
    assert separator is not None and separator.width() == 1, "导出前应是 1px 发丝线"


def test_export_button_disabled_without_data(entry_window):
    """无数据时禁用，tooltip 直接给中文原因。"""

    mw = entry_window
    mw.set_action_availability(False)
    assert mw.export_btn.isEnabled() is False
    assert mw.export_btn.toolTip() == "没有数据"


def test_export_button_enabled_after_action_availability(entry_window):
    mw = entry_window
    _enable(mw)
    assert mw.export_btn.isEnabled() is True
    tooltip = mw.export_btn.toolTip()
    assert "打开导出工作台" in tooltip
    assert mw._shortcut_text("Ctrl+Shift+E") in tooltip


def test_export_button_disabled_when_no_visible_page(entry_window, monkeypatch):
    mw = entry_window
    _enable(mw)
    monkeypatch.setattr(mw.current_page, "visible_containers", lambda: [])
    mw.sync_action_buttons()
    assert mw.export_btn.isEnabled() is False
    assert mw._action_block_reason("export") == "no_visible_plot"
    assert mw.export_btn.toolTip() == "当前页没有可导出的可见子图"


def test_export_button_loading_reason_overrides_tooltip(entry_window):
    mw = entry_window
    _enable(mw)
    mw._status_busy = True
    try:
        mw.sync_action_buttons()
        assert mw.export_btn.isEnabled() is False
        assert mw.export_btn.toolTip() == "正在加载数据，请稍候"
    finally:
        mw._status_busy = False
    mw.sync_action_buttons()
    assert mw.export_btn.isEnabled() is True


def test_export_click_opens_workbench(entry_window, monkeypatch):
    mw = entry_window
    _enable(mw)
    calls = []
    monkeypatch.setattr(mw, "open_export_workbench", lambda *a, **k: calls.append((a, k)))
    mw.export_btn.click()
    assert calls == [((), {})], "点击应无参调用 open_export_workbench"


def test_export_shortcut_opens_workbench(entry_window, monkeypatch):
    mw = entry_window
    _enable(mw)
    calls = []
    monkeypatch.setattr(mw, "open_export_workbench", lambda *a, **k: calls.append(True))
    mw._export_workbench_shortcut.activated.emit()
    assert calls == [True]


def test_export_shortcut_respects_disabled_gate(entry_window, monkeypatch):
    """无数据时快捷键与按钮同闸门：静默不放行。"""

    mw = entry_window
    mw.set_action_availability(False)
    calls = []
    monkeypatch.setattr(mw, "open_export_workbench", lambda *a, **k: calls.append(True))
    mw._export_workbench_shortcut.activated.emit()
    assert calls == []


def test_export_shortcut_keypress(entry_window, monkeypatch):
    mw = entry_window
    _enable(mw)
    mw.activateWindow()
    QApplication.processEvents()
    calls = []
    monkeypatch.setattr(mw, "open_export_workbench", lambda *a, **k: calls.append(True))
    QTest.keyClick(
        mw,
        Qt.Key.Key_E,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    QApplication.processEvents()
    assert calls == [True]


def test_export_open_without_visible_source_reports_status(entry_window, monkeypatch):
    """无可见子图时打开入口：不抛错，状态区给中文原因。"""

    mw = entry_window
    _enable(mw)
    monkeypatch.setattr(mw.current_page, "visible_containers", lambda: [])
    messages = []
    monkeypatch.setattr(mw, "_show_status_message", messages.append)
    assert mw.open_export_workbench() is None
    assert len(messages) == 1
    assert "没有可导出的可见子图" in messages[0]


def test_export_button_participates_in_compact_fold(entry_window):
    """窄窗折叠：导出与另 7 枚同口径收成 30px 图标态。"""

    mw = entry_window
    _enable(mw)
    mw.plot_widget.resize(1400, 800)
    mw._sync_top_bar_compact()
    assert not mw.export_btn.is_compact()
    expanded = mw.export_btn.width()
    assert expanded > COMPACT_WIDTH

    mw.plot_widget.resize(360, 800)
    mw._sync_top_bar_compact()
    assert mw.export_btn.is_compact()
    assert mw.export_btn.width() == COMPACT_WIDTH
    # 折叠只收标签：tooltip 仍完整
    assert "打开导出工作台" in mw.export_btn.toolTip()

    mw.plot_widget.resize(1400, 800)
    mw._sync_top_bar_compact()
    assert not mw.export_btn.is_compact()
    assert mw.export_btn.width() == expanded


def test_export_button_matches_neighbor_height(entry_window):
    mw = entry_window
    QApplication.processEvents()
    assert mw.export_btn.height() == mw.auto_range_btn.height() == 28


def test_export_fold_threshold_includes_export_width(entry_window):
    """回归护栏：折叠阈值必须把导出按钮的展开宽算进去。"""

    mw = entry_window
    threshold = mw._top_bar_expanded_width()
    others = sum(
        button.expanded_width()
        for button in mw._top_bar_buttons
        if button is not mw.export_btn
    )
    assert (
        threshold >= others + mw.export_btn.expanded_width() + 32
    ), "导出按钮未计入折叠阈值"
