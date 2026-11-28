"""A3 工作台外壳、单例会话与非模态入口行为。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtWidgets import QApplication, QWidget
from shiboken6 import delete, isValid

from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.ribbon import LARGE_ICON_SIZE, SMALL_ICON_SIZE
from src.ui.export.snapshot_service import SnapshotCaptureError
from tests.fixtures.data_factory import make_export_snapshot
from tests.fixtures.waits import flush_deferred_deletes


@pytest.fixture(autouse=True)
def reset_service(qapp):
    ExportWorkbenchService._reset_for_tests()
    yield
    ExportWorkbenchService._reset_for_tests()
    flush_deferred_deletes()


@pytest.fixture
def capture_spy(monkeypatch):
    state = SimpleNamespace(revision=0, error=None, calls=0)

    def capture(_source, *, revision, capture_reason):
        state.calls += 1
        if state.error is not None:
            raise state.error
        state.revision += 1
        return make_export_snapshot(
            revision=revision,
            snapshot_id=f"snapshot-{revision}",
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    return state


def test_workbench_is_tool_nonmodal_and_reuses_same_source(qapp, qtbot, capture_spy):
    source = QWidget()
    qtbot.addWidget(source)
    host = QWidget()
    qtbot.addWidget(host)
    original = QRect(40, 50, 900, 700)
    host.setGeometry(original)

    service = ExportWorkbenchService.get_instance()
    wb = service.open(source, main_window=host)
    first_controller = service.controller
    assert wb.parent() is None
    assert wb.windowType() == Qt.WindowType.Tool
    assert wb.windowModality() == Qt.WindowModality.NonModal
    assert not wb.isModal()
    assert host.geometry() == original
    assert host.isEnabled()
    assert capture_spy.calls == 1
    assert first_controller.snapshot.revision == 1

    assert service.open(source, main_window=host) is wb
    assert service.controller is first_controller
    assert capture_spy.calls == 1, "同一源重复打开不得重新捕获"


def test_refresh_updates_snapshot_and_capture_failure_keeps_old_state(
    qapp, qtbot, capture_spy
):
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.ribbon.refresh_button.click()
    assert capture_spy.calls == 2
    assert service.controller.snapshot.revision == 2
    assert "第 2 版" in wb.snapshot_value.text()

    capture_spy.error = SnapshotCaptureError("测试捕获失败")
    wb.ribbon.refresh_button.click()
    assert service.controller.snapshot.revision == 2
    assert "测试捕获失败" in wb.status_bar.currentMessage()
    assert wb.ribbon.refresh_button.isEnabled()


def test_close_ends_session_without_resize_and_reopen_recaptures(
    qapp, qtbot, capture_spy
):
    source = QWidget()
    qtbot.addWidget(source)
    host = QWidget()
    qtbot.addWidget(host)
    host.setGeometry(QRect(20, 30, 800, 600))
    original = host.geometry()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source, main_window=host)
    first = service.controller

    wb.close()
    assert first.closed
    assert first.snapshot is not None, "close 不主动清空快照"
    assert service.controller is None
    assert not service.is_open
    assert host.geometry() == original

    service.open(source, main_window=host)
    assert service.controller is not first
    assert capture_spy.calls == 2
    assert service.controller.snapshot.revision == 1, "新会话版本从 1 开始"


def test_deleted_source_disables_refresh_and_preserves_old_snapshot(
    qapp, qtbot, capture_spy
):
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    controller = service.controller
    delete(source)

    qtbot.waitUntil(lambda: not wb.ribbon.refresh_button.isEnabled())
    assert controller.snapshot.revision == 1
    assert "旧快照保留" in wb.status_bar.currentMessage()


def test_capture_failure_is_reported_in_workbench_not_modal(qapp, qtbot, capture_spy):
    capture_spy.error = SnapshotCaptureError("测试打开失败")
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    assert "测试打开失败" in wb.status_bar.currentMessage()
    assert service.controller.snapshot is None
    assert not wb.isModal()
    assert wb.ribbon.refresh_button.isEnabled()


def test_ribbon_sizes_and_stage_gates(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    ribbon = wb.ribbon
    for button in (
        ribbon.select_button,
        ribbon.text_button,
        ribbon.arrow_button,
        ribbon.rectangle_button,
    ):
        assert button.icon_size == LARGE_ICON_SIZE == 38
        assert not button.isEnabled()
        assert "P0-B" in button.toolTip()
    for button in (
        ribbon.refresh_button,
        ribbon.fit_button,
        ribbon.actual_button,
        ribbon.checker_button,
        ribbon.export_button,
        ribbon.copy_button,
    ):
        assert button.icon_size == SMALL_ICON_SIZE == 22
    assert ribbon.refresh_button.isEnabled()
    assert all(
        not button.isEnabled()
        for button in (
            ribbon.fit_button,
            ribbon.actual_button,
            ribbon.checker_button,
            ribbon.export_button,
            ribbon.copy_button,
        )
    )
    wb.show()
    qapp.processEvents()


def test_narrow_workbench_hides_right_panel(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    wb.show()
    wb.resize(900, 600)
    qapp.processEvents()
    assert not wb.right_panel.isVisible()
    wb.resize(1200, 700)
    qapp.processEvents()
    assert wb.right_panel.isVisible()


def test_reset_deletes_service_and_top_level_workbench(qapp, capture_spy):
    source = QWidget()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    assert wb in QApplication.topLevelWidgets()

    ExportWorkbenchService._reset_for_tests()
    assert ExportWorkbenchService._instance is None
    assert not isValid(service)
    assert not isValid(wb)
    assert wb not in QApplication.topLevelWidgets()
    source.deleteLater()
    flush_deferred_deletes()


def test_old_source_destroyed_does_not_change_new_session(qapp, qtbot, capture_spy):
    old_source = QWidget()
    qtbot.addWidget(old_source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(old_source)
    service.open(None)
    assert service.controller.snapshot is None
    delete(old_source)
    qapp.processEvents()
    assert "旧快照保留" not in wb.status_bar.currentMessage()
    assert "没有可捕获" in wb.status_bar.currentMessage()


def test_open_uses_first_visible_container(qapp, monkeypatch):
    from src.ui.main_window import MainWindow

    expected = QWidget()
    hidden = QWidget()
    page = SimpleNamespace(
        visible_containers=lambda: [SimpleNamespace(plot_widget=expected)]
    )
    fake_window = SimpleNamespace(current_page=page)
    opened = []
    service = SimpleNamespace(
        open=lambda source, *, main_window: opened.append((source, main_window))
    )
    monkeypatch.setattr(
        ExportWorkbenchService, "get_instance", classmethod(lambda cls: service)
    )

    MainWindow.open_export_workbench(fake_window)
    assert opened == [(expected, fake_window)]
    assert hidden is not expected
    fake_window.current_page = SimpleNamespace(visible_containers=lambda: [])
    messages = []
    fake_window._show_status_message = messages.append
    MainWindow.open_export_workbench(fake_window)
    assert len(messages) == 1
    assert "没有可导出" in messages[0]
