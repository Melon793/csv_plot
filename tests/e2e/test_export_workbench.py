"""真实 MainWindow → 子图 → 导出工作台的非模态链路。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, QSize
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QGraphicsSceneMouseEvent

from src.core.export_math import PPT_16_9_SIZE_MM, pixels_per_meter_to_dpi
from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CommitStatus,
    ExportScope,
)
from src.core.export_png import parse_png
from src.core.settings import ConfigKey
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


def test_real_context_menu_golden_path_exports_default_ppt_png(
    plotted_window, qapp, qtbot, app_settings, tmp_path, monkeypatch
) -> None:
    """真实入口 → 默认 PPT 画布 → 预览改范围 → 独立校验 300 DPI PNG。"""

    mw = plotted_window
    source = mw.current_page.visible_containers()[0]
    pw = source.plot_widget
    # 不依赖同 worker 前序用例写下的偏好；从真正的出厂默认开始。
    app_settings.set_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, "")
    assert app_settings.sync()

    pw.plot_item.setTitle("合成曲线黄金样例")
    pw.legend_label.setHtml(
        "<b>车速与转速</b><br>长图例用于验证换行、样式与独立快照几何保持一致"
    )
    pw.update_legend_label()
    pw.view_box.setXRange(1.0, 3.0, padding=0.0)
    mw.cursor_sync_manager.set_cursor_mode("2 anchored cursor", source_plot=pw)
    pw.vline.setValue(1.7)
    pw.vline2.setValue(2.4)
    cursor_manager = pw._cursor_manager
    cursor_manager._is_interacting = False
    cursor_manager.show_values_only = False
    pw._last_cursor_update_time = 0.0
    cursor_manager._update_multi_curve_cursor_label()
    pw._mark_region_manager.add_mark_region(1.5, 2.5)
    pw.mark_region.show()
    qapp.processEvents()

    original = mw.geometry()
    source_view_before_open = pw.view_box.viewRange()
    event = QGraphicsSceneMouseEvent(QEvent.Type.GraphicsSceneMousePress)
    event.setScenePos(QPointF(1, 1))
    event.setButton(Qt.MouseButton.RightButton)
    menu = pw.view_box.getMenu(event)
    next(action for action in menu.actions() if action.text() == ZH_EXPORT).trigger()

    service = ExportWorkbenchService.get_instance()
    wb = service.workbench
    qtbot.waitUntil(lambda: wb.isVisible() and service.controller.snapshot is not None)
    snapshot = service.controller.snapshot
    plot = snapshot.plots[0]
    assert wb.windowModality() == Qt.WindowModality.NonModal
    assert mw.isEnabled() and mw.geometry() == original
    assert service._source_ref() is source
    assert wb.canvas_panel.canvas_spec.preset == CanvasPreset.PPT_16_9
    assert wb.canvas_panel.canvas_spec.size == PPT_16_9_SIZE_MM
    assert wb.canvas_panel.canvas_spec.background == BackgroundMode.TRANSPARENT
    assert wb.canvas_view.fixed_x and wb.canvas_panel.fixed_x_check.isChecked()
    assert wb.output_panel.dpi == 300.0
    assert wb.output_panel.estimate_value.text().startswith("4000 × 2250 px")

    assert plot.title == "合成曲线黄金样例" and plot.show_title
    assert plot.axis.show_grid and plot.axis.grid_alpha > 0.0
    assert plot.legend.html == pw.legend_label.toHtml()
    assert any(entry.label == "speed (km/h)" for entry in plot.legend.entries)
    assert [cursor.x_value for cursor in plot.cursors] == [1.7, 2.4]
    assert all(cursor.x_label for cursor in plot.cursors)
    assert [(region.x_min, region.x_max) for region in plot.regions] == [(1.5, 2.5)]

    # 固定 X 默认开启：程序化改预览范围后，任务必须冻结这组范围而非回到源范围。
    plot_id = plot.plot_id
    source_view = pw.view_box.viewRange()
    preview_range = (1.2, 2.6, *source_view[1])
    preview_item = wb.canvas_view.scene_model.plot_items[plot_id]
    preview_view = preview_item.getViewBox()
    preview_view.blockSignals(True)
    try:
        preview_view.setXRange(1.2, 2.6, padding=0.0)
        preview_view.setYRange(source_view[1][0], source_view[1][1], padding=0.0)
    finally:
        preview_view.blockSignals(False)
    qapp.processEvents()
    expected_range = (
        plot_id,
        *preview_range[:2],
        *sorted(preview_view.viewRange()[1]),
    )

    target = tmp_path / "Demo.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), "PNG 图像 (*.png)")),
    )
    started = []
    finished = []
    service.controller.task_started.connect(started.append)
    service.controller.task_finished.connect(finished.append)
    QTest.mouseClick(wb.ribbon.export_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: bool(finished), timeout=10000)

    assert len(started) == 1 and started[0].view_ranges == (expected_range,)
    assert finished[0][0].status == CommitStatus.COMMITTED, finished[0][0].error
    parsed = parse_png(target.read_bytes())
    assert (parsed.width, parsed.height) == (4000, 2250)
    assert (parsed.bit_depth, parsed.color_type) == (8, 6)
    assert parsed.has_srgb and parsed.phys_unit == 1
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_x) == pytest.approx(
        300.0, abs=0.02
    )
    image = QImage.fromData(target.read_bytes())
    assert not image.isNull() and image.size() == QSize(4000, 2250)
    for x, y in ((0, 0), (3999, 0), (0, 2249), (3999, 2249)):
        assert image.pixelColor(x, y).alpha() == 0
    assert image.pixelColor(2000, 1125).alpha() > 0
    assert not list(tmp_path.glob(".Demo.*.tmp"))
    assert not service.controller.busy
    assert wb.ribbon.export_button.isEnabled()
    assert pw.view_box.viewRange() == source_view_before_open
