"""主窗口导出入口：按钮、菜单、快捷键与状态栏反馈。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from src.ui.widgets.chrome_button import native_push_height
from tests.fixtures.waits import flush_deferred_deletes


@pytest.fixture()
def isolated_settings(qapp, app_settings, monkeypatch, tmp_path):
    monkeypatch.setenv("CSV_PLOT_CONFIG_DIR", str(tmp_path / "config"))
    from src.core.settings import AppSettings

    AppSettings._reset_for_tests()
    yield AppSettings()
    AppSettings._reset_for_tests()


def _build_window(monkeypatch, qtbot):
    import src.ui.main_window as main_window_mod

    for name in (
        "PLOT_ROW_MAX_DEFAULT",
        "PLOT_COL_MAX_DEFAULT",
        "PLOT_ROW_CURRENT_DEFAULT",
        "PLOT_COL_CURRENT_DEFAULT",
    ):
        monkeypatch.setattr(main_window_mod, name, 1)
    monkeypatch.setattr("sys.argv", ["csv_plot_export_entry_test"])
    mw = main_window_mod.MainWindow()
    mw.resize(1200, 800)
    mw.show()
    QApplication.processEvents()
    # 无数据时启动页不建矩阵；入口测试显式建 1×1，模拟已有绘图区。
    mw.current_page.ensure_matrix(1, 1)
    mw.sync_action_buttons()
    QApplication.processEvents()
    return mw


def _close_window(mw, qapp):
    try:
        mw.close()
    except RuntimeError:
        pass
    QApplication.processEvents()
    flush_deferred_deletes()


@pytest.fixture()
def export_env(isolated_settings, monkeypatch, qtbot, qapp):
    mw = _build_window(monkeypatch, qtbot)
    yield mw
    _close_window(mw, qapp)


def test_export_button_disabled_without_data(export_env):
    mw = export_env
    mw.set_action_availability(False)
    assert mw.export_btn.isEnabled() is False


def test_export_button_enabled_after_action_availability(export_env):
    mw = export_env
    mw.set_action_availability(True)
    assert mw.current_page.visible_containers()
    assert mw.export_btn.isEnabled() is True


def test_export_button_disabled_when_no_visible_page(export_env, monkeypatch):
    mw = export_env
    mw.set_action_availability(True)
    monkeypatch.setattr(
        mw.current_page, "visible_containers", lambda: []
    )
    mw.sync_action_buttons()
    assert mw.export_btn.isEnabled() is False
    assert mw._action_block_reason("export") == "no_visible_plot"


def test_export_main_action_opens_workbench(export_env, monkeypatch):
    mw = export_env
    mw.set_action_availability(True)
    calls = []
    monkeypatch.setattr(
        mw, "open_export_workbench", lambda *a, **k: calls.append((a, k))
    )
    mw.export_btn.workbench_requested.emit()
    assert calls


def test_export_menu_contains_three_actions(export_env):
    mw = export_env
    mw.set_action_availability(True)
    mw._refresh_export_menu()
    actions = [act for act in mw._export_menu.actions() if not act.isSeparator()]
    assert len(actions) == 3
    assert "导出工作台" in actions[0].text()
    assert "复制当前页为图片" in actions[1].text()
    assert "打开上次导出位置" in actions[2].text()
    assert actions[2].isEnabled() is False
    sections = [
        act.text()
        for act in mw._export_menu.actions()
        if act.isSeparator() and act.text()
    ]
    assert sections == ["输出"]


def test_export_button_matches_neighbor_height(export_env):
    mw = export_env
    QApplication.processEvents()
    assert mw.export_btn.height() == mw.auto_range_btn.height()


def test_export_cluster_is_qpushbutton_container(export_env):
    """QWidget 容器 hint 32、QPushButton hint 20；后者才能与邻钮同 y。"""
    mw = export_env
    assert isinstance(mw._export_cluster, QPushButton)


def test_export_button_vertically_aligned_with_neighbor(export_env):
    mw = export_env
    QApplication.processEvents()
    export_y = mw.export_btn.mapTo(mw.plot_widget, QPoint(0, 0)).y()
    neighbor_y = mw.auto_range_btn.mapTo(mw.plot_widget, QPoint(0, 0)).y()
    assert export_y == neighbor_y


def test_export_cluster_fits_button(export_env):
    mw = export_env
    QApplication.processEvents()
    assert mw._export_cluster.height() == mw.export_btn.height()
    assert mw._export_cluster.width() == mw._export_cluster.sizeHint().width()
    export_right = (
        mw.export_btn.mapTo(mw._export_cluster, QPoint(0, 0)).x()
        + mw.export_btn.width()
    )
    assert export_right <= mw._export_cluster.width()


def test_top_bar_has_height_strut(export_env):
    """撑杆被删会让顶栏整行上移 12px；结构断言锁住它。"""
    mw = export_env
    top_bar = mw.plot_widget.layout().itemAt(0).layout()
    struts = [
        top_bar.itemAt(i).spacerItem()
        for i in range(top_bar.count())
        if top_bar.itemAt(i).spacerItem() is not None
    ]
    assert any(
        spacer.sizeHint().height() == native_push_height()
        and spacer.sizeHint().width() == 0
        for spacer in struts
    )


def test_export_button_tooltip_has_shortcuts(export_env):
    mw = export_env
    tooltip = mw.export_btn.toolTip()
    assert "打开导出工作台" in tooltip
    assert mw._shortcut_text("Ctrl+Shift+E") in tooltip
    assert mw._shortcut_text("Ctrl+Shift+C") in tooltip


def test_export_cluster_does_not_raise_min_width(export_env):
    mw = export_env
    assert mw._export_cluster.minimumSizeHint().width() == 0
    visible = mw.minimumWidth()
    mw._export_cluster.setVisible(False)
    QApplication.processEvents()
    assert mw.minimumWidth() == visible


def test_export_menu_copy_action_starts_quick_copy(export_env, monkeypatch):
    mw = export_env
    mw.set_action_availability(True)
    calls = []
    monkeypatch.setattr(mw, "_start_copy_page", lambda: calls.append(True))
    mw._refresh_export_menu()
    actions = [act for act in mw._export_menu.actions() if not act.isSeparator()]
    actions[1].trigger()
    assert calls == [True]


def test_copy_shortcut_triggers_quick_copy(export_env, monkeypatch):
    mw = export_env
    mw.set_action_availability(True)
    calls = []
    monkeypatch.setattr(mw, "_start_copy_page", lambda: calls.append(True))
    mw._copy_page_shortcut.activated.emit()
    assert calls == [True]


def test_copy_shortcut_keypress(export_env, monkeypatch):
    mw = export_env
    mw.set_action_availability(True)
    mw.activateWindow()
    QApplication.processEvents()
    calls = []
    monkeypatch.setattr(mw, "_start_copy_page", lambda: calls.append(True))
    QTest.keyClick(
        mw,
        Qt.Key.Key_C,
        Qt.KeyboardModifier.ControlModifier
        | Qt.KeyboardModifier.ShiftModifier,
    )
    QApplication.processEvents()
    assert calls == [True]


def test_copy_shortcut_respects_disabled_gate(export_env):
    mw = export_env
    mw.set_action_availability(False)
    mw._copy_page_shortcut.activated.emit()
    assert mw._quick_copy is None


def test_quick_copy_started_shows_cancel_and_finished_hides_it(export_env):
    mw = export_env
    mw._on_quick_copy_started("正在生成…")
    assert mw._quick_cancel_btn is not None
    assert mw.statusBar().isAncestorOf(mw._quick_cancel_btn)
    assert mw._quick_cancel_btn.isVisibleTo(mw.statusBar())

    mw._on_quick_copy_finished(True, "已复制当前页 PNG", False)
    assert mw._quick_cancel_btn is None
    assert mw._quick_cancel_segment.isVisible() is False


def test_quick_copy_cancel_keeps_status_bar_height(export_env):
    """取消段是 QLabel（约 17px），不得把 21px 状态栏撑高。"""
    mw = export_env
    mw.show()
    QApplication.processEvents()
    before = mw.statusBar().height()

    mw._on_quick_copy_started("正在生成…")
    QApplication.processEvents()
    assert mw.statusBar().height() == before
    assert mw._quick_cancel_segment.height() <= before

    mw._on_quick_copy_finished(True, "已复制", False)
    QApplication.processEvents()
    assert mw.statusBar().height() == before


def test_quick_copy_finished_uses_error_level_for_failure(
    export_env, monkeypatch
):
    mw = export_env
    seen = []
    monkeypatch.setattr(
        mw, "_broadcast", lambda message, level="info": seen.append((message, level))
    )
    mw._on_quick_copy_finished(False, "复制失败：预算不足", False)
    mw._on_quick_copy_finished(False, "复制已取消", True)
    assert seen == [
        ("复制失败：预算不足", "error"),
        ("复制已取消", "warn"),
    ]


def test_shutdown_quick_export_calls_component(export_env):
    mw = export_env
    calls = []
    mw._quick_copy = SimpleNamespace(shutdown=lambda: calls.append(True))
    mw._shutdown_quick_export()
    assert calls == [True]
    assert mw._quick_copy is None


def test_close_event_shuts_down_quick_copy(export_env):
    mw = export_env
    calls = []
    mw._quick_copy = SimpleNamespace(shutdown=lambda: calls.append(True))
    mw.close()
    QApplication.processEvents()
    assert calls == [True]


def test_sync_action_buttons_follows_current_page(export_env):
    mw = export_env
    mw.set_action_availability(True)
    page = mw.current_page

    mw._current_page = None
    mw.sync_action_buttons()
    assert mw.export_btn.isEnabled() is False

    mw._current_page = page
    mw.sync_action_buttons()
    assert mw.export_btn.isEnabled() is True


def test_service_last_export_path_tracks_success(qapp, monkeypatch, tmp_path):
    from src.ui.export.export_workbench_service import ExportWorkbenchService

    service = ExportWorkbenchService.get_instance()
    try:
        assert service.last_export_path is None
        seen: list[str] = []
        monkeypatch.setattr(
            service, "open_export_location", lambda path: seen.append(path)
        )
        target = tmp_path / "Demo.png"
        service._last_export_path = target
        service.open_last_export_location()
        assert seen == [str(target)]
    finally:
        service._last_export_path = None
        ExportWorkbenchService._reset_for_tests()
