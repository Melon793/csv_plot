"""主窗口尺寸会话控制、边界状态与自动刷新。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QWidget
from shiboken6 import delete

from src.ui.export.export_workbench_service import ExportWorkbenchService
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture(autouse=True)
def reset_service(qapp):
    ExportWorkbenchService._reset_for_tests()
    yield
    ExportWorkbenchService._reset_for_tests()
    qapp.processEvents()


@pytest.fixture
def capture_spy(monkeypatch):
    state = SimpleNamespace(calls=0)

    def capture(_source, *, revision, capture_reason):
        state.calls += 1
        return make_export_snapshot(revision=revision, snapshot_id=f"snapshot-{revision}")

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    return state


@pytest.fixture
def host(qtbot):
    widget = QWidget()
    widget.setMinimumSize(400, 300)
    widget.setGeometry(100, 100, 600, 450)
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _fixed_limits(monkeypatch, service, *, available=(2000, 1500)):
    monkeypatch.setattr(
        service,
        "_source_limits",
        lambda _host: (QSize(*available), QSize(400, 300), QSize(0, 0)),
    )


def test_resize_keeps_center_steps_from_current_and_restore_refreshes(
    qapp, qtbot, host, capture_spy, monkeypatch
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    _fixed_limits(monkeypatch, service)
    wb = service.open(source, main_window=host)
    baseline = QSize(host.size())
    center = host.frameGeometry().center()
    assert wb.ribbon.source_plus_button.isEnabled()
    assert not wb.ribbon.source_restore_button.isEnabled()

    wb.ribbon.source_plus_button.click()
    qtbot.waitUntil(
        lambda: abs(host.frameGeometry().center().x() - center.x()) <= 1
        and abs(host.frameGeometry().center().y() - center.y()) <= 1
    )
    assert host.size() == QSize(660, 495)
    assert abs(host.frameGeometry().center().x() - center.x()) <= 1
    assert abs(host.frameGeometry().center().y() - center.y()) <= 1
    assert service.controller.snapshot.revision == 2

    wb.ribbon.source_minus_button.click()
    assert host.size() == QSize(594, 446), "第二次步进必须基于当前尺寸，而不是基线"
    assert service.controller.snapshot.revision == 3

    wb.ribbon.source_restore_button.click()
    qtbot.waitUntil(
        lambda: abs(host.frameGeometry().center().x() - center.x()) <= 1
        and abs(host.frameGeometry().center().y() - center.y()) <= 1
    )
    assert host.size() == baseline
    assert abs(host.frameGeometry().center().x() - center.x()) <= 1
    assert abs(host.frameGeometry().center().y() - center.y()) <= 1
    assert service.controller.snapshot.revision == 4
    assert not wb.ribbon.source_restore_button.isEnabled()
    assert capture_spy.calls == 4


def test_boundary_buttons_explain_screen_and_minimum_limits(
    qapp, qtbot, host, capture_spy, monkeypatch
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source, main_window=host)
    host.resize(400, 300)
    qapp.processEvents()

    assert not wb.ribbon.source_minus_button.isEnabled()
    assert "应用最小尺寸" in wb.ribbon.source_minus_button.toolTip()

    host.resize(800, 600)
    _fixed_limits(monkeypatch, service, available=(800, 600))
    service._update_source_controls()
    assert not wb.ribbon.source_plus_button.isEnabled()
    assert "屏幕边界" in wb.ribbon.source_plus_button.toolTip()


def test_maximized_and_fullscreen_disable_source_resize(
    qapp, qtbot, host, capture_spy
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source, main_window=host)
    host.showMaximized()
    qapp.processEvents()
    assert host.isMaximized()
    assert not wb.ribbon.source_plus_button.isEnabled()
    assert not wb.ribbon.source_minus_button.isEnabled()
    assert not wb.ribbon.source_restore_button.isEnabled()
    assert "退出最大化" in wb.ribbon.source_plus_button.toolTip()

    host.showNormal()
    host.showFullScreen()
    qapp.processEvents()
    assert host.isFullScreen()
    assert not wb.ribbon.source_plus_button.isEnabled()
    assert "退出最大化或全屏" in wb.ribbon.source_plus_button.toolTip()
    host.showNormal()
    qapp.processEvents()


def test_restore_clamps_baseline_to_current_screen_limits(
    qapp, qtbot, host, capture_spy, monkeypatch
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    _fixed_limits(monkeypatch, service)
    wb = service.open(source, main_window=host)
    baseline = QSize(host.size())

    host.resize(500, 380)
    qapp.processEvents()
    assert wb.ribbon.source_restore_button.isEnabled()

    _fixed_limits(monkeypatch, service, available=(500, 400))
    service._update_source_controls()
    wb.ribbon.source_restore_button.click()

    assert host.size() == QSize(500, 400), "恢复目标必须钳制到当前屏幕可用客户端尺寸"
    assert baseline == QSize(600, 450)
    assert service.controller.snapshot.revision == 2
    assert not wb.ribbon.source_restore_button.isEnabled()


def test_close_keeps_adjusted_size_and_reopen_uses_it_as_new_baseline(
    qapp, qtbot, host, capture_spy, monkeypatch
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    _fixed_limits(monkeypatch, service)
    wb = service.open(source, main_window=host)
    wb.ribbon.source_plus_button.click()
    adjusted = QSize(host.size())

    wb.close()
    assert host.size() == adjusted
    assert not wb.ribbon.source_plus_button.isEnabled()

    service.open(source, main_window=host)
    assert host.size() == adjusted
    assert not wb.ribbon.source_restore_button.isEnabled()
    wb.ribbon.source_minus_button.click()
    assert host.size() == QSize(594, 446)
    wb.ribbon.source_restore_button.click()
    assert host.size() == adjusted


def test_missing_or_deleted_source_disables_source_controls(
    qapp, qtbot, host, capture_spy
) -> None:
    service = ExportWorkbenchService.get_instance()
    wb = service.open(None, main_window=host)
    assert not wb.ribbon.source_plus_button.isEnabled()
    assert "源子图不可用" in wb.ribbon.source_plus_button.toolTip()

    source = QWidget()
    qtbot.addWidget(source)
    service.open(source, main_window=host)
    assert wb.ribbon.source_plus_button.isEnabled()
    delete(source)
    qapp.processEvents()
    assert not wb.ribbon.source_plus_button.isEnabled()
    assert "源子图不可用" in wb.ribbon.source_plus_button.toolTip()
