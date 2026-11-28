"""真实 MainWindow → 子图 → 导出工作台的非模态链路。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QSize
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QGraphicsSceneMouseEvent

from src.core.export_math import pixels_per_meter_to_dpi
from src.core.export_models import ExportScope, CommitStatus
from src.core.export_png import parse_png
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.widgets.custom_viewbox import ZH_EXPORT


@pytest.fixture(autouse=True)
def reset_workbench_service(qapp):
    ExportWorkbenchService._reset_for_tests()
    yield
    ExportWorkbenchService._reset_for_tests()


@pytest.fixture
def plotted_window(loaded_window, qapp, qtbot):
    qtbot.waitUntil(lambda: not loaded_window._is_loading_new_data, timeout=5000)
    pw = loaded_window.current_page.visible_containers()[0].plot_widget
    assert pw.plot_variable("speed")
    qapp.processEvents()
    return loaded_window


def test_shortcut_opens_real_nonmodal_workbench(plotted_window, qapp, qtbot):
    mw = plotted_window
    source = mw.current_page.visible_containers()[0]
    original = mw.geometry()
    mw.activateWindow()
    qapp.processEvents()
    QTest.keyClick(
        mw,
        Qt.Key.Key_E,
        Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier,
    )
    service = ExportWorkbenchService.get_instance()
    wb = service.workbench
    qtbot.waitUntil(lambda: wb.isVisible())
    assert service.controller is not None
    assert service.controller.snapshot is not None, service.workbench.status_bar.currentMessage()
    assert service.controller.snapshot.scope == ExportScope.CURRENT_PLOT
    assert service._source_ref() is source
    assert wb.windowModality() == Qt.WindowModality.NonModal
    assert mw.isEnabled()
    assert mw.geometry() == original
    assert wb.ribbon.refresh_button.isEnabled()

    wb.close()
    assert not wb.isVisible()
    assert mw.geometry() == original
    assert mw.isEnabled()


def test_export_button_writes_independently_validated_png(
    plotted_window, qapp, qtbot, tmp_path, monkeypatch
) -> None:
    service = ExportWorkbenchService.get_instance()
    plotted_window._on_export_workbench_shortcut()
    wb = service.workbench
    qtbot.waitUntil(lambda: wb.isVisible())
    wb.canvas_panel.ratio_check.setChecked(False)
    wb.canvas_panel.width_spin.setValue(25.4)
    wb.canvas_panel.height_spin.setValue(25.4)
    wb.output_panel.dpi_combo.setCurrentIndex(
        wb.output_panel.dpi_combo.findData(150.0)
    )
    target = tmp_path / "Demo.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), "PNG 图像 (*.png)")),
    )
    finished = []
    service.controller.task_finished.connect(finished.append)
    assert wb.ribbon.export_button.isEnabled()
    QTest.mouseClick(wb.ribbon.export_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)

    assert finished[0][0].status == CommitStatus.COMMITTED, finished[0][0].error
    parsed = parse_png(target.read_bytes())
    assert (parsed.width, parsed.height) == (150, 150)
    assert parsed.has_srgb and parsed.phys_unit == 1
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_x) == pytest.approx(
        150.0, abs=0.02
    )
    assert not list(tmp_path.glob(".Demo.*.tmp"))
    assert not service.controller.busy
    assert wb.ribbon.export_button.isEnabled()


def test_source_resize_controls_refresh_real_snapshot_and_keep_close_size(
    plotted_window, qapp, qtbot
):
    mw = plotted_window
    mw.showNormal()
    mw.resize(780, 600)
    qapp.processEvents()
    service = ExportWorkbenchService.get_instance()
    mw._on_export_workbench_shortcut()
    wb = service.workbench
    qtbot.waitUntil(lambda: wb.isVisible())
    first = service.controller.snapshot
    assert first is not None
    baseline = QSize(mw.size())
    center = mw.frameGeometry().center()
    assert wb.ribbon.source_minus_button.isEnabled()

    wb.ribbon.source_minus_button.click()
    qtbot.waitUntil(lambda: service.controller.snapshot.revision == 2)
    assert mw.width() < baseline.width()
    assert mw.height() < baseline.height()
    assert abs(mw.frameGeometry().center().x() - center.x()) <= 2
    assert abs(mw.frameGeometry().center().y() - center.y()) <= 2

    wb.ribbon.source_restore_button.click()
    qtbot.waitUntil(lambda: service.controller.snapshot.revision == 3)
    assert mw.size() == baseline
    adjusted = QSize(mw.size())
    wb.ribbon.source_minus_button.click()
    qtbot.waitUntil(lambda: mw.size() != adjusted)
    kept = QSize(mw.size())
    wb.close()
    assert mw.size() == kept


def test_context_menu_request_reaches_real_host(plotted_window, qapp, qtbot):
    mw = plotted_window
    source = mw.current_page.visible_containers()[0]
    service = ExportWorkbenchService.get_instance()
    mw._on_export_workbench_shortcut()
    qtbot.waitUntil(lambda: service.workbench.isVisible())
    first_controller = service.controller
    first_snapshot = first_controller.snapshot
    assert first_snapshot is not None, service.workbench.status_bar.currentMessage()

    event = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
    event.setScenePos(QPointF(1, 1))
    event.setButton(Qt.MouseButton.RightButton)
    menu = source.plot_widget.view_box.getMenu(event)
    action = next(a for a in menu.actions() if a.text() == ZH_EXPORT)
    action.trigger()

    qtbot.waitUntil(lambda: service.workbench.isVisible())
    assert service._source_ref() is source
    assert service.controller is first_controller
    assert service.controller.snapshot is first_snapshot
    assert service.controller.snapshot is not None, service.workbench.status_bar.currentMessage()
