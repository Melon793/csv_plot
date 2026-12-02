"""A3 工作台外壳、单例会话与非模态入口行为。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QStandardPaths, Qt, QTimer
from PySide6.QtGui import QColor, QDesktopServices, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QWidget,
)
from shiboken6 import delete, isValid

from src.core.export_math import pixels_per_meter_to_dpi
from src.core.export_models import (
    BackgroundMode,
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    CommitStatus,
    CursorSnapshot,
    LengthUnit,
    OutputFormat,
    PlotFrame,
    RegionSnapshot,
    RasterBudget,
    Size2D,
)
from src.core.export_png import parse_png
from src.core.export_settings import parse_export_preferences
from src.core.export_svg import parse_svg
from src.core.report_annotation import ReportAnnotation
from src.core.settings import ConfigKey
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.output_panel import OutputPanel
from src.ui.export.ribbon import (
    BAR_BUTTON_HEIGHT,
    BAR_ICON_SIZE,
    RibbonButton,
    TOOL_BUTTON_SIZE,
    TOOL_ICON_SIZE,
    TOOL_STRIP_HEIGHT,
    TOP_BAR_HEIGHT,
)
from src.ui.export.snapshot_service import SnapshotCaptureError
from src.ui.export.style_options import line_icon_px
from src.ui.export.workbench import ExportWorkbench
from tests.fixtures.data_factory import make_export_snapshot
from tests.fixtures.waits import flush_deferred_deletes


@pytest.fixture(autouse=True)
def reset_service(qapp, monkeypatch):
    preferences = {"raw": "", "sync_ok": True}
    settings = SimpleNamespace(
        get_value=lambda _key, default=None: preferences["raw"] or default,
        set_value=lambda _key, value: preferences.__setitem__("raw", value),
        sync=lambda: preferences["sync_ok"],
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: settings)
    ExportWorkbenchService._reset_for_tests()
    yield
    ExportWorkbenchService._reset_for_tests()
    flush_deferred_deletes()


@pytest.fixture
def capture_spy(monkeypatch):
    state = SimpleNamespace(revision=0, error=None, calls=0)

    def capture(_source, *, revision, capture_reason, include_data=True):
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


def _open_workbench(qapp, size=(1200, 760)):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(*size)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    return wb


def _viewport_point(view, x: float, y: float) -> QPoint:
    box = view.scene_model.plot_items["plot-demo"].getViewBox()
    mapped = view.mapFromScene(box.mapViewToScene(QPointF(x, y)))
    return QPoint(round(mapped.x()), round(mapped.y()))


def _drag(view, start: QPoint, end: QPoint) -> None:
    QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(view.viewport(), end)
    QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)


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
    assert "已捕获第 1 版独立快照" in wb.status_bar.currentMessage()
    assert not [
        label
        for label in wb.status_bar.findChildren(QLabel)
        if label.isVisible()
        and label.text() == "样式与当前视图一致，版式按导出画布重新排版"
    ], "静态提示不得与临时消息同时绘制"

    assert service.open(source, main_window=host) is wb
    assert service.controller is first_controller
    assert capture_spy.calls == 1, "同一源重复打开不得重新捕获"


def test_status_message_set_before_show_does_not_overlap_hint(qapp, qtbot, capture_spy):
    """回归：隐藏期间设置状态消息，显示后不得与静态提示叠画。

    QStatusBar 的普通控件只有当前可见时才会被临时消息隐藏；style_notice
    曾用 addWidget 承载，窗口隐藏时 showMessage 无法隐藏它，show 后两层
    文字叠在同一区域。
    """
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)  # 内部先 set_snapshot_state 再 show
    for _ in range(4):
        qapp.processEvents()

    def _visible_hint_labels():
        return [
            label
            for label in wb.status_bar.findChildren(QLabel)
            if label.isVisible()
            and label.text() == "样式与当前视图一致，版式按导出画布重新排版"
        ]

    assert "已捕获第 1 版独立快照" in wb.status_bar.currentMessage()
    assert not _visible_hint_labels()

    wb.close()
    service.open(source)  # 关闭后重开：同样先设消息再 show
    for _ in range(4):
        qapp.processEvents()
    assert "已捕获第 1 版独立快照" in wb.status_bar.currentMessage()
    assert not _visible_hint_labels()


def test_early_change_event_before_panel_setup_is_ignored(qapp, qtbot, monkeypatch):
    class EarlyChangeWorkbench(ExportWorkbench):
        def setWindowFlags(self, flags):
            self.changeEvent(QEvent(QEvent.Type.FontChange))
            super().setWindowFlags(flags)

    monkeypatch.setattr(
        "src.ui.export.export_workbench_service.ExportWorkbench",
        EarlyChangeWorkbench,
    )
    source = QWidget()
    qtbot.addWidget(source)
    wb = ExportWorkbenchService.get_instance().open(source)
    wb.resize(1400, 900)
    wb.show()
    qapp.processEvents()
    assert wb.ribbon.top_bar.isVisible()
    assert wb.canvas_host.isVisible()
    assert not hasattr(wb, "right_panel")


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


def test_refresh_keeps_unbound_canvas_annotations(qapp, qtbot, capture_spy):
    from src.core.report_annotation import ReportAnnotation

    source = QWidget()
    host = QWidget()
    qtbot.addWidget(source)
    qtbot.addWidget(host)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source, main_window=host)
    controller = wb.canvas_view.annotation_controller
    canvas = ReportAnnotation.create(
        "line", ((0.1, 0.2), (0.9, 0.9)), coordinate_space="canvas"
    )
    stale = ReportAnnotation.create("line", ((1, 2), (3, 4)), plot_id="plot-gone")
    controller.history = controller.history.add(canvas)
    controller.history = controller.history.add(stale)
    controller._sync_items()

    service.refresh()

    assert controller.history.items == (canvas,), "无法匹配的旧子图标注才丢弃"
    assert canvas.id in controller.items


def test_ribbon_sizes_and_stage_gates(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    ribbon = wb.ribbon
    for button in (
        ribbon.select_button,
        ribbon.text_button,
        ribbon.arrow_button,
        ribbon.rectangle_button,
        ribbon.ellipse_button,
        ribbon.line_button,
        ribbon.polyline_button,
        ribbon.target_button,
        ribbon.sketch_button,
    ):
        assert button.icon_size == TOOL_ICON_SIZE == 20
        assert button.size().toTuple() == (TOOL_BUTTON_SIZE, TOOL_BUTTON_SIZE)
        assert not button.isEnabled()
        assert button.toolTip()
        assert button.style_option().arrowType == Qt.ArrowType.NoArrow
    for button in (
        ribbon.refresh_button,
        ribbon.zoom_out_button,
        ribbon.zoom_percent_button,
        ribbon.zoom_in_button,
        ribbon.fit_button,
        ribbon.checker_button,
        ribbon.export_button,
        ribbon.export_menu_button,
        ribbon.copy_button,
        ribbon.undo_button,
        ribbon.redo_button,
        ribbon.delete_button,
    ):
        assert button.icon_size == BAR_ICON_SIZE == 16
        assert button.height() == BAR_BUTTON_HEIGHT == 30
    assert ribbon.zoom_percent_button.text() == "适应"
    assert ribbon.refresh_button.isEnabled()
    assert ribbon.export_menu_button.isEnabled()
    assert all(
        not button.isEnabled()
        for button in (
            ribbon.zoom_out_button,
            ribbon.zoom_percent_button,
            ribbon.zoom_in_button,
            ribbon.fit_button,
            ribbon.checker_button,
            ribbon.copy_button,
            ribbon.undo_button,
            ribbon.redo_button,
            ribbon.delete_button,
        )
    )
    wb.show()
    qapp.processEvents()


def test_icon_only_bar_buttons_center_their_glyph(qapp):
    # 图标态曾按「图标 + 文字」的左内边距 10pt 绘制，30pt 按钮里右偏 3pt；
    # 这里用字形墨迹质心守住「按钮中心 = 字形中心」。
    for kind in ("fit", "checker"):
        button = RibbonButton("", kind, "居中检查", variant="bar", with_text=False)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.show()
        qapp.processEvents()
        image = button.grab().toImage()
        xs: list[int] = []
        ys: list[int] = []
        for y in range(image.height()):
            for x in range(image.width()):
                if QColor(image.pixel(x, y)).lightness() < 160:
                    xs.append(x)
                    ys.append(y)
        assert xs, kind
        assert sum(xs) / len(xs) == pytest.approx(
            (image.width() - 1) / 2, abs=0.6
        )
        assert sum(ys) / len(ys) == pytest.approx(
            (image.height() - 1) / 2, abs=0.6
        )
        button.deleteLater()


def test_tool_strip_puts_sketch_beside_select(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    strip = wb.ribbon.tool_strip
    order = [
        strip.left_layout.itemAt(index).widget()
        for index in range(strip.left_layout.count())
    ]
    assert order == [
        wb.ribbon.select_button,
        wb.ribbon.sketch_button,
        wb.ribbon.tools_hairline,
        wb.ribbon.line_button,
        wb.ribbon.arrow_button,
        wb.ribbon.rectangle_button,
        wb.ribbon.ellipse_button,
        wb.ribbon.text_button,
        wb.ribbon.polyline_button,
        wb.ribbon.target_button,
        wb.ribbon.style_hairline,
        wb.ribbon.style_bar,
    ]


def test_zoom_controls_update_the_percent_label(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    assert wb.ribbon.zoom_percent_button.text() == "适应"
    fit_percent = wb.canvas_view.current_percent()

    wb.ribbon.zoom_in_button.click()
    assert wb.ribbon.zoom_percent_button.text().endswith("%")
    zoomed = wb.canvas_view.current_percent()
    assert zoomed == pytest.approx(fit_percent * 1.25, rel=0.01)

    wb._set_zoom_percent(100.0)
    assert wb.ribbon.zoom_percent_button.text() == "100%"
    assert wb.canvas_view.current_percent() == pytest.approx(100.0, abs=0.01)

    wb.ribbon.fit_button.click()
    assert wb.ribbon.zoom_percent_button.text() == "适应"

    wb.ribbon.zoom_out_button.click()
    assert wb.ribbon.zoom_percent_button.text().endswith("%")
    assert wb.canvas_view.current_percent() == pytest.approx(
        fit_percent / 1.25, rel=0.01
    )


def test_keyboard_shortcuts_and_escape(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    wb.activateWindow()
    wb.setFocus()
    for _ in range(4):
        qapp.processEvents()
    view = wb.canvas_view
    view.fit_canvas()
    before = view.current_percent()

    QTest.keyClick(wb, Qt.Key.Key_Plus, Qt.KeyboardModifier.ControlModifier)
    assert view.current_percent() == pytest.approx(before * 1.25, rel=0.01)

    QTest.keyClick(wb, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert wb.ribbon.zoom_percent_button.text() == "适应"

    QTest.keyClick(wb, Qt.Key.Key_I, Qt.KeyboardModifier.ControlModifier)
    assert wb.canvas_popover.isVisible()
    QTest.keyClick(wb, Qt.Key.Key_Escape)
    assert not wb.canvas_popover.isVisible()


def test_zoom_shortcut_is_ignored_while_editing_text(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    controller = wb.canvas_view.annotation_controller
    text = ReportAnnotation.create(
        "text", ((20, 40),), plot_id="plot-demo", coordinate_space="data", text="A"
    )
    controller.history = controller.history.add(text)
    controller._sync_items()
    controller.selected_id = text.id
    controller.selection_changed.emit(controller.selected)
    wb.ribbon.style_button.click()
    for _ in range(4):
        qapp.processEvents()
    wb.canvas_view.fit_canvas()
    before = wb.canvas_view.current_percent()

    assert wb.annotation_panel.text_edit.isVisible()
    wb.annotation_panel.text_edit.setFocus()
    qapp.processEvents()
    assert wb.annotation_panel.text_edit.hasFocus()

    QTest.keyClick(
        wb.annotation_panel.text_edit,
        Qt.Key.Key_Plus,
        Qt.KeyboardModifier.ControlModifier,
    )

    assert wb.canvas_view.current_percent() == pytest.approx(before)
    wb.popovers.close_all()


def test_checker_entries_share_one_state(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    assert wb.ribbon.checker_button.isChecked()
    assert wb.canvas_view.checker_enabled

    wb.ribbon.checker_button.click()
    assert not wb.ribbon.checker_button.isChecked()
    assert not wb.canvas_panel.preview_checker.isChecked()
    assert not wb.canvas_view.checker_enabled

    wb.canvas_panel.preview_checker.setChecked(True)
    assert wb.ribbon.checker_button.isChecked()
    assert wb.canvas_view.checker_enabled


def test_export_button_label_follows_format_and_dpi(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    assert wb.ribbon.export_button.text() == "导出 PNG · 300 DPI"
    wb.output_panel.load_dpi(220.0)
    assert wb.ribbon.export_button.text() == "导出 PNG · 220 DPI"
    wb.output_panel.load_format(OutputFormat.SVG.value)
    assert wb.ribbon.export_button.text() == "导出 SVG"
    wb.output_panel.load_format(OutputFormat.PNG.value)
    assert "PNG" in wb.ribbon.export_button.text()


def test_tool_strip_undo_redo_delete_follow_annotation_state(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    assert not wb.ribbon.undo_button.isEnabled()
    assert not wb.ribbon.redo_button.isEnabled()
    assert not wb.ribbon.delete_button.isEnabled()

    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect", ((20, 40), (45, 55)), plot_id="plot-demo", coordinate_space="data"
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selection_changed.emit(controller.selected)
    controller.changed.emit()
    for _ in range(4):
        qapp.processEvents()

    assert wb.ribbon.undo_button.isEnabled()
    assert not wb.ribbon.redo_button.isEnabled()

    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    assert wb.ribbon.delete_button.isEnabled()

    wb.ribbon.undo_button.click()
    assert wb.canvas_view.annotation_controller.history.items == ()
    assert wb.ribbon.redo_button.isEnabled()

    wb.ribbon.redo_button.click()
    assert len(wb.canvas_view.annotation_controller.history.items) == 1


def test_top_bar_and_tool_strip_heights_and_compact_fold(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    assert wb.ribbon.top_bar.height() == TOP_BAR_HEIGHT == 44
    assert wb.ribbon.tool_strip.height() == TOOL_STRIP_HEIGHT == 48
    assert not wb.ribbon.refresh_button.is_compact

    wb.resize(820, 700)
    for _ in range(4):
        qapp.processEvents()
    assert wb.ribbon.refresh_button.is_compact
    assert wb.ribbon.export_button.is_compact

    wb.resize(1200, 760)
    for _ in range(4):
        qapp.processEvents()
    assert not wb.ribbon.refresh_button.is_compact


def test_copy_is_primary_action_right_of_export(qapp):
    """高频动作「复制」在最右并承担主按钮视觉，导出在其左侧。"""

    wb = ExportWorkbenchService.get_instance().workbench
    layout = wb.ribbon.top_bar.right_layout
    widgets = [layout.itemAt(index).widget() for index in range(layout.count())]

    assert wb.ribbon.copy_button.primary
    assert not wb.ribbon.export_button.primary
    assert widgets.index(wb.ribbon.export_split) < widgets.index(
        wb.ribbon.copy_button
    )


def test_default_export_name_caps_multi_plot_suffix(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    ranges = {
        f"{index:032x}": (0.0, 100.0, 0.0, 50.0) for index in range(5)
    }

    name = wb.default_export_name(ranges)

    assert name.startswith("CSVPlot_")
    assert name.endswith("_+4.png")
    assert len(name) <= 140


def test_open_without_page_falls_back_to_current_plot(qapp, capture_spy):
    source = QWidget()
    wb = ExportWorkbenchService.get_instance().open(source)

    assert wb.canvas_panel.scope_label.text() == "当前子图 · 1 子图"
    assert wb.snapshot_value.text() == "当前子图 · 第 1 版"
    assert "不属于页面" in wb.status_bar.currentMessage()


def test_stale_badge_turns_amber(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.set_stale(("X 范围",))

    assert wb.snapshot_value.text().endswith("已过期")
    assert "#B7791F" in wb.snapshot_value.styleSheet()


@pytest.mark.parametrize("size", [(1579, 896), (1200, 760), (900, 620), (640, 480)])
def test_canvas_fills_width_and_three_popovers_open(qapp, capture_spy, size):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(*size)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    assert not hasattr(wb, "right_panel")
    assert wb.canvas_host.width() == wb.width()
    assert wb.canvas_view is not None
    assert wb.canvas_view.width() > 0
    narrow = size[0] < 720
    assert wb.snapshot_value.isVisible() is not narrow
    assert wb.text_scale_label.isVisible() is not narrow
    assert wb.ribbon.top_bar.width() == wb.width()

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    wb.ribbon.export_menu_button.click()
    assert wb.export_popover.isVisible()
    assert not wb.canvas_popover.isVisible()
    wb.popovers.toggle(wb.style_popover, wb.ribbon.style_button)
    assert wb.style_popover.isVisible()
    assert not wb.export_popover.isVisible()
    wb.popovers.close_all()
    assert not wb.style_popover.isVisible()


def test_canvas_popover_keeps_controls_inside_its_width(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    wb.ribbon.canvas_menu_button.click()
    popover = wb.canvas_popover
    assert popover.isVisible()
    assert popover.width() == 380

    widget_types = (QCheckBox, QComboBox, QDoubleSpinBox, QPushButton, QRadioButton)
    controls = [
        control
        for control in wb.canvas_popover.findChildren(QWidget)
        if isinstance(control, widget_types)
    ]
    checked = 0
    for control in dict.fromkeys(controls):
        if not control.isVisible():
            continue
        origin = control.mapTo(popover, QPoint(0, 0))
        assert origin.x() >= 0
        assert origin.x() + control.width() <= popover.width()
        checked += 1
    assert checked >= 10
    wb.popovers.close_all()


def test_layout_mode_preference_survives_reopen(qapp, capture_spy):
    import src.ui.export.workbench as workbench_module

    wb = _open_workbench(qapp)
    assert wb.canvas_panel.layout_mode is CanvasLayoutMode.STRETCH

    wb.canvas_panel.keep_radio.setChecked(True)
    raw = workbench_module.AppSettings().get_value(
        ConfigKey.EXPORT_WORKBENCH_PREFERENCES, ""
    )
    assert parse_export_preferences(raw).layout_mode is CanvasLayoutMode.CONTAIN

    wb.close()
    flush_deferred_deletes()
    ExportWorkbenchService._reset_for_tests()

    reopened = _open_workbench(qapp)
    assert reopened.canvas_panel.keep_radio.isChecked()
    assert reopened.canvas_panel.layout_mode is CanvasLayoutMode.CONTAIN


def test_style_popover_follows_selection_and_kind(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    assert not wb.ribbon.style_button.isEnabled()
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect", ((20, 40), (45, 55)), plot_id="plot-demo", coordinate_space="data"
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    for _ in range(4):
        qapp.processEvents()

    assert wb.ribbon.style_button.isEnabled()
    assert wb.ribbon.style_button.text().startswith("样式")
    wb.ribbon.style_button.click()
    assert wb.style_popover.isVisible()
    assert wb.annotation_panel.fill_check.isVisible()

    text = ReportAnnotation.create(
        "text", ((20, 40),), plot_id="plot-demo", coordinate_space="data", text="A"
    )
    controller.history = controller.history.add(text)
    controller._sync_items()
    controller.selected_id = text.id
    controller.selection_changed.emit(controller.selected)
    for _ in range(4):
        qapp.processEvents()
    assert wb.annotation_panel.text_edit.isVisible()
    assert not wb.annotation_panel.fill_check.isVisible()
    wb.popovers.close_all()


def test_style_group_stays_enabled_without_selection(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    controller = wb.canvas_view.annotation_controller
    controller.selected_id = ""
    controller.selection_changed.emit(None)
    for _ in range(4):
        qapp.processEvents()

    style_bar = wb.ribbon.style_bar
    assert all(
        button.isEnabled()
        for button in (
            style_bar.line_button,
            style_bar.stroke_button,
            style_bar.fill_button,
            style_bar.format_button,
        )
    )
    assert not wb.ribbon.style_button.isEnabled()


def test_style_group_disabled_when_busy_or_empty(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    style_bar = wb.ribbon.style_bar
    buttons = (
        style_bar.line_button,
        style_bar.stroke_button,
        style_bar.fill_button,
        style_bar.format_button,
    )
    assert all(button.isEnabled() for button in buttons)

    wb.set_export_busy(True)
    assert all(not button.isEnabled() for button in buttons)
    wb.set_export_busy(False)
    assert all(button.isEnabled() for button in buttons)

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    wb.set_snapshot_state("快照不可用", revision=None)
    assert wb.canvas_view is None
    assert all(not button.isEnabled() for button in buttons)
    assert not wb.canvas_popover.isVisible()


def test_style_bar_kind_matrix(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    controller = wb.canvas_view.annotation_controller
    style_bar = wb.ribbon.style_bar

    def select(kind: str, points) -> None:
        item = ReportAnnotation.create(
            kind, points, plot_id="plot-demo", coordinate_space="data", text="A"
        )
        controller.history = controller.history.add(item)
        controller._sync_items()
        controller.selected_id = item.id
        controller.selection_changed.emit(controller.selected)
        for _ in range(2):
            qapp.processEvents()

    select("line", ((20, 40), (45, 55)))
    assert style_bar.line_button.isEnabled()
    assert style_bar.stroke_button.isEnabled()
    assert not style_bar.fill_button.isEnabled()
    assert not style_bar.format_button.isEnabled()

    select("rect", ((20, 40), (45, 55)))
    assert style_bar.fill_button.isEnabled()
    assert not style_bar.format_button.isEnabled()

    select("text", ((20, 40),))
    assert not style_bar.fill_button.isEnabled()
    assert style_bar.format_button.isEnabled()


def test_style_group_compact_fold_keeps_tools_unclipped(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    assert wb.ribbon.style_bar.isVisible()
    assert wb.ribbon.style_hairline.isVisible()
    assert wb.ribbon.style_button.with_text is False

    wb.resize(640, 480)
    for _ in range(6):
        qapp.processEvents()
    assert wb.ribbon.style_bar.isVisible() is False
    assert wb.ribbon.style_hairline.isVisible() is False
    assert wb.ribbon.style_button.with_text is True
    assert wb.ribbon.style_button.width() > 30

    strip = wb.ribbon.tool_strip
    left = [
        strip.left_layout.itemAt(index).widget()
        for index in range(strip.left_layout.count())
    ]
    right = [
        strip.right_layout.itemAt(index).widget()
        for index in range(strip.right_layout.count())
    ]
    left_visible = [widget for widget in left if not widget.isHidden()]
    right_visible = [widget for widget in right if not widget.isHidden()]
    last_left = left_visible[-1]
    first_right = right_visible[0]
    last_right = right_visible[-1]
    left_edge = last_left.mapTo(strip, QPoint(last_left.width(), 0)).x()
    right_edge = first_right.mapTo(strip, QPoint(0, 0)).x()
    assert left_edge < right_edge
    assert last_right.mapTo(strip, QPoint(last_right.width(), 0)).x() <= (
        strip.width() - 12
    )
    # 9 枚按钮 + 折叠后仍要给 Windows 字体度量留余量（640 - 8px 门禁）。
    assert strip._content_min_width() <= 632

    wb.resize(1200, 760)
    for _ in range(6):
        qapp.processEvents()
    assert wb.ribbon.style_bar.isVisible()
    assert wb.ribbon.style_hairline.isVisible()


def test_current_style_applies_to_new_annotation(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    before = controller.history.undo_steps
    wb.ribbon.style_bar.style_changed.emit({"stroke_color": "#B42318"})
    assert controller.history.undo_steps == before, "无选中改样式不得写入历史"

    controller.set_tool("rect")
    _drag(view, _viewport_point(view, 20, 40), _viewport_point(view, 45, 55))

    assert len(controller.history.items) == 1
    assert controller.history.items[0].stroke_color == "#B42318"
    assert wb.ribbon.style_bar.line_button.isEnabled()


def test_current_style_font_applies_to_new_text(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    wb.ribbon.style_bar.style_changed.emit(
        {"font_size_pt": 18.0, "font_bold": True}
    )

    controller.set_tool("text")
    QTest.mouseClick(
        view.viewport(),
        Qt.MouseButton.LeftButton,
        pos=_viewport_point(view, 30, 45),
    )
    editor = controller._editor
    assert editor is not None
    QTest.keyClicks(editor, "Demo")
    QTest.keyClick(editor, Qt.Key.Key_Return)

    assert len(controller.history.items) == 1
    item = controller.history.items[0]
    assert item.kind == "text"
    assert item.font_size_pt == 18.0
    assert item.font_bold is True


def test_style_edit_is_single_undo_step(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        stroke_color="#1658DB",
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    before = controller.history.undo_steps

    wb.ribbon.style_bar.style_changed.emit({"stroke_color": "#B42318"})

    assert controller.selected is not None
    assert controller.selected.stroke_color == "#B42318"
    assert controller.history.undo_steps == before + 1
    controller.undo()
    assert controller.selected is not None
    assert controller.selected.stroke_color == "#1658DB"


def test_current_style_field_scoped_sync(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    wb.ribbon.style_bar.style_changed.emit({"stroke_color": "#B42318"})
    rect = ReportAnnotation.create(
        "rect",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        stroke_color="#1658DB",
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)

    wb.annotation_panel.width_spin.setValue(2.0)

    assert controller.selected is not None
    assert controller.selected.stroke_width_pt == 2.0
    assert controller.selected.stroke_color == "#1658DB"
    assert controller.selected.preset_id == ""
    assert wb._annotation_style.stroke_color == "#B42318"
    assert wb._annotation_style.stroke_width_pt == 2.0


def test_current_style_survives_canvas_rebuild(qapp, capture_spy):
    wb = _open_workbench(qapp)
    wb.ribbon.style_bar.style_changed.emit(
        {"stroke_color": "#B42318", "stroke_width_pt": 2.0}
    )
    snapshot = wb.canvas_view.snapshot

    wb.set_snapshot_state("快照不可用", revision=None)
    assert wb.canvas_view is None
    wb.set_snapshot_state(
        "已刷新", revision=snapshot.revision, snapshot=snapshot
    )

    assert wb.canvas_view is not None
    controller = wb.canvas_view.annotation_controller
    assert controller.style == wb._annotation_style
    assert controller.style.stroke_color == "#B42318"
    assert controller.style.stroke_width_pt == 2.0


def test_swatch_click_sets_stroke_color(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        stroke_color="#1658DB",
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    before = controller.history.undo_steps

    wb.ribbon.style_bar.stroke_button.click()
    assert wb.stroke_popover.isVisible()
    wb.stroke_picker.color_buttons["#D62728"].click()

    assert controller.selected is not None
    assert controller.selected.stroke_color == "#D62728"
    assert controller.history.undo_steps == before + 1
    assert not wb.stroke_popover.isVisible()
    assert wb._annotation_style.stroke_color == "#D62728"
    assert wb.ribbon.style_bar.stroke_button.swatch_color.name().upper() == "#D62728"


def test_style_popovers_registered_and_mutually_exclusive(qapp, capture_spy):
    wb = _open_workbench(qapp)
    style_popovers = (
        wb.line_popover,
        wb.stroke_popover,
        wb.fill_popover,
        wb.format_popover,
    )
    assert all(popover in wb.popovers.popovers for popover in style_popovers)

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    for button, popover in (
        (wb.ribbon.style_bar.stroke_button, wb.stroke_popover),
        (wb.ribbon.style_bar.fill_button, wb.fill_popover),
        (wb.ribbon.style_bar.line_button, wb.line_popover),
        (wb.ribbon.style_bar.format_button, wb.format_popover),
    ):
        button.click()
        assert popover.isVisible()
        assert not wb.canvas_popover.isVisible()
        assert sum(item.isVisible() for item in style_popovers) == 1

    QTest.keyClick(wb.format_popover, Qt.Key.Key_Escape)
    assert not wb.format_popover.isVisible()


def test_format_picker_applies_size_and_bold(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    text = ReportAnnotation.create(
        "text", ((0.2, 0.2),), plot_id="plot-demo", text="Demo"
    )
    controller.history = controller.history.add(text)
    controller._sync_items()
    controller.selected_id = text.id
    controller.selection_changed.emit(controller.selected)
    before = controller.history.undo_steps

    wb.ribbon.style_bar.format_button.click()
    assert wb.format_popover.isVisible()
    wb.format_picker.rows["size-18"].click()

    assert controller.selected is not None
    assert controller.selected.font_size_pt == 18.0
    assert controller.history.undo_steps == before + 1
    assert not wb.format_popover.isVisible()

    wb.ribbon.style_bar.format_button.click()
    assert wb.format_popover.isVisible()
    wb.format_picker.rows["bold"].click()

    assert controller.selected.font_bold is True
    assert wb.format_popover.isVisible()
    assert controller.history.undo_steps == before + 2
    assert wb._annotation_style.font_bold is True
    assert "粗体" in wb.ribbon.style_bar.format_button.toolTip()

    wb.format_picker.rows["bold"].click()
    assert controller.selected.font_bold is False
    assert controller.history.undo_steps == before + 3


def test_panel_and_style_bar_stay_in_sync(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect", ((20, 40), (45, 55)), plot_id="plot-demo"
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    line_button = wb.ribbon.style_bar.line_button

    wb.annotation_panel.width_spin.setValue(2.0)

    assert line_button.swatch_line_px == pytest.approx(line_icon_px(2.0))
    assert "自定义" in line_button.toolTip()

    line_button.click()
    wb.line_picker.rows["medium"].click()

    assert wb.annotation_panel.width_spin.value() == pytest.approx(1.5)
    assert line_button.swatch_line_px == pytest.approx(line_icon_px(1.5))


def test_style_bar_reads_back_selection(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    blue = ReportAnnotation.create(
        "rect",
        ((20, 40), (35, 50)),
        plot_id="plot-demo",
        stroke_color="#1658DB",
        stroke_width_pt=1.0,
    )
    red = ReportAnnotation.create(
        "rect",
        ((40, 40), (55, 50)),
        plot_id="plot-demo",
        stroke_color="#B42318",
        stroke_width_pt=2.5,
    )
    controller.history = controller.history.add(blue)
    controller.history = controller.history.add(red)
    controller._sync_items()
    stroke_button = wb.ribbon.style_bar.stroke_button
    line_button = wb.ribbon.style_bar.line_button

    controller.selected_id = blue.id
    controller.selection_changed.emit(controller.selected)
    assert stroke_button.swatch_color.name().upper() == "#1658DB"
    assert line_button.swatch_line_px == pytest.approx(line_icon_px(1.0))

    controller.selected_id = red.id
    controller.selection_changed.emit(controller.selected)
    assert stroke_button.swatch_color.name().upper() == "#B42318"
    assert line_button.swatch_line_px == pytest.approx(line_icon_px(2.5))


def test_fold_closes_style_popovers(qapp, capture_spy):
    wb = _open_workbench(qapp)
    wb.ribbon.style_bar.line_button.click()
    assert wb.line_popover.isVisible()

    wb.resize(640, 480)
    for _ in range(6):
        qapp.processEvents()

    assert not any(
        popover.isVisible()
        for popover in (
            wb.line_popover,
            wb.stroke_popover,
            wb.fill_popover,
            wb.format_popover,
        )
    )


def test_fill_not_applied_to_line_kinds(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    wb.ribbon.style_bar.style_changed.emit(
        {"fill_color": "#18864B", "fill_alpha": 96}
    )

    controller.set_tool("line")
    _drag(view, _viewport_point(view, 20, 40), _viewport_point(view, 45, 55))

    assert len(controller.history.items) == 1
    item = controller.history.items[0]
    assert item.kind == "line"
    assert item.fill_color is None
    assert wb._annotation_style.fill_color == "#18864B"


def test_fill_picker_sets_and_clears_fill(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        fill_color="#18864B",
        fill_alpha=96,
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    before = controller.history.undo_steps

    wb.ribbon.style_bar.fill_button.click()
    assert wb.fill_popover.isVisible()
    wb.fill_picker.color_buttons[None].click()

    assert controller.selected is not None
    assert controller.selected.fill_color is None
    assert controller.history.undo_steps == before + 1
    assert not wb.fill_popover.isVisible()
    assert wb._annotation_style.fill_color is None


def test_color_pickers_share_the_curve_palette(qapp, capture_spy):
    wb = _open_workbench(qapp)
    for value in (
        "#1658DB",
        "#D62728",
        "#009E73",
        "#E69F00",
        "#FFFFFF",
        "#1F2329",
    ):
        assert value in wb.stroke_picker.color_buttons
        assert value in wb.fill_picker.color_buttons
    assert len(wb.stroke_picker.color_buttons) == 16
    assert len(wb.fill_picker.color_buttons) == 17, "填充色多一个「无填充」"
    assert None in wb.fill_picker.color_buttons


def test_color_popover_content_is_transparent_over_white_shell(qapp, capture_spy):
    wb = _open_workbench(qapp)
    assert wb.stroke_popover.content is not None
    assert wb.stroke_popover.content.autoFillBackground() is False
    assert wb.fill_popover.content is not None
    assert wb.fill_popover.content.autoFillBackground() is False


def test_no_fill_row_sits_above_grid_and_marks_current(qapp, capture_spy):
    wb = _open_workbench(qapp)
    layout = wb.fill_picker.layout()
    assert layout is not None
    assert layout.itemAt(0).widget() is wb.fill_picker.none_button
    wb.fill_picker.set_state(None, 64)
    assert wb.fill_picker.none_button.is_current()
    assert not any(
        button.is_current()
        for value, button in wb.fill_picker.color_buttons.items()
        if value is not None
    )


def test_alpha_slider_updates_style_and_selection_without_closing(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        fill_color="#18864B",
        fill_alpha=64,
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    before = controller.history.undo_steps

    wb.ribbon.style_bar.stroke_button.click()
    assert wb.stroke_popover.isVisible()
    wb.stroke_picker.alpha_row.slider.setValue(50)
    assert wb._annotation_style.stroke_alpha == 128
    assert controller.selected is not None
    assert controller.selected.stroke_alpha == 128
    assert controller.history.undo_steps == before + 1
    assert wb.stroke_popover.isVisible(), "透明度是连续调节，不得关闭弹层"
    wb.popovers.close_all()

    wb.ribbon.style_bar.fill_button.click()
    assert wb.fill_popover.isVisible()
    wb.fill_picker.alpha_row.slider.setValue(50)
    assert wb._annotation_style.fill_alpha == 128
    assert controller.selected.fill_alpha == 128
    assert wb.fill_popover.isVisible()
    wb.popovers.close_all()


def test_annotation_panel_alpha_entries_use_percent(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect", ((20, 40), (45, 55)), plot_id="plot-demo", fill_color="#18864B"
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    panel = wb.annotation_panel
    assert panel.stroke_alpha_spin.value() == 100
    assert panel.alpha_spin.value() == 25
    panel.stroke_alpha_spin.setValue(50)
    panel.alpha_spin.setValue(50)
    assert controller.selected.stroke_alpha == 128
    assert controller.selected.fill_alpha == 128


def test_line_picker_applies_dash_and_new_annotations(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    line = ReportAnnotation.create(
        "line",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        stroke_width_pt=1.0,
    )
    controller.history = controller.history.add(line)
    controller._sync_items()
    controller.selected_id = line.id
    controller.selection_changed.emit(controller.selected)
    before = controller.history.undo_steps

    wb.ribbon.style_bar.line_button.click()
    assert wb.line_popover.isVisible()
    wb.line_picker.rows["dash"].click()

    assert controller.selected is not None
    assert controller.selected.stroke_dash == "dash"
    assert controller.selected.stroke_width_pt == 1.25
    assert controller.history.undo_steps == before + 1
    assert not wb.line_popover.isVisible()
    assert wb._annotation_style.stroke_dash == "dash"
    assert wb.ribbon.style_bar.line_button.swatch_dash == "dash"

    controller.set_tool("line")
    _drag(view, _viewport_point(view, 10, 40), _viewport_point(view, 30, 55))
    assert controller.history.items[-1].stroke_dash == "dash"


def test_line_picker_shows_custom_width(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    line = ReportAnnotation.create(
        "line",
        ((20, 40), (45, 55)),
        plot_id="plot-demo",
        stroke_width_pt=1.2,
    )
    controller.history = controller.history.add(line)
    controller._sync_items()
    controller.selected_id = line.id
    controller.selection_changed.emit(controller.selected)

    wb.ribbon.style_bar.line_button.click()

    assert wb.line_picker.custom_label.isVisible()
    assert "1.2" in wb.line_picker.custom_label.text()
    assert not any(row.is_marked for row in wb.line_picker.rows.values())
    assert wb.ribbon.style_bar.line_button.swatch_line_px == line_icon_px(1.2)


def test_elements_dialog_stays_a_top_level_window(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    dialog = wb.output_panel.elements_dialog
    assert dialog.isWindow()
    assert dialog.windowType() & Qt.WindowType.Dialog

    wb.ribbon.export_menu_button.click()
    wb.output_panel.elements_button.click()
    for _ in range(4):
        qapp.processEvents()
    assert dialog.isVisible()
    dialog.close()
    wb.popovers.close_all()


def test_elements_dialog_floats_with_workbench_and_closes_with_it(qapp, capture_spy):
    """对话框须与 Qt.Tool 工作台同层，且随工作台关闭，避免藏到浮层背后或残留。"""

    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    dialog = wb.output_panel.elements_dialog
    assert dialog.windowType() & Qt.WindowType.Tool
    assert not wb.output_panel.elements_button.autoDefault()

    wb.ribbon.export_menu_button.click()
    wb.output_panel.elements_button.click()
    for _ in range(4):
        qapp.processEvents()
    assert dialog.isVisible()

    wb.close()
    for _ in range(4):
        qapp.processEvents()
    assert not dialog.isVisible()


def test_export_busy_closes_and_disables_param_entries(qapp, qtbot, capture_spy):
    source = QWidget()
    qtbot.addWidget(source)
    wb = ExportWorkbenchService.get_instance().open(source)
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()

    assert wb.ribbon.text_smaller_button.isEnabled()
    assert wb.ribbon.text_larger_button.isEnabled()
    assert not wb.ribbon.text_reset_button.isEnabled()
    assert wb.text_scale_label.text() == "文字 100%"

    wb.set_export_busy(True)
    assert not wb.canvas_popover.isVisible()
    assert not wb.ribbon.canvas_menu_button.isEnabled()
    assert not wb.ribbon.export_menu_button.isEnabled()
    assert not wb.ribbon.undo_button.isEnabled()
    assert not wb.ribbon.redo_button.isEnabled()
    assert not wb.ribbon.delete_button.isEnabled()
    assert not wb.ribbon.refresh_button.isEnabled()
    assert not wb.ribbon.text_smaller_button.isEnabled()
    assert not wb.ribbon.text_larger_button.isEnabled()

    wb.set_export_busy(False)
    assert wb.ribbon.canvas_menu_button.isEnabled()
    assert wb.ribbon.export_menu_button.isEnabled()
    assert wb.ribbon.refresh_button.isEnabled()
    assert wb.ribbon.text_smaller_button.isEnabled()
    assert wb.ribbon.text_larger_button.isEnabled()
    assert not wb.ribbon.text_reset_button.isEnabled()


def test_clear_canvas_closes_style_popover_and_resets_selection(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    controller = wb.canvas_view.annotation_controller
    rect = ReportAnnotation.create(
        "rect", ((20, 40), (45, 55)), plot_id="plot-demo", coordinate_space="data"
    )
    controller.history = controller.history.add(rect)
    controller._sync_items()
    controller.selected_id = rect.id
    controller.selection_changed.emit(controller.selected)
    wb.ribbon.style_button.click()
    assert wb.style_popover.isVisible()

    wb.set_snapshot_state("快照不可用", revision=None)

    assert not wb.style_popover.isVisible()
    assert wb.annotation_panel.summary.text() == "选择标注后编辑属性"
    assert not wb.ribbon.style_button.isEnabled()


def test_ribbon_tool_click_toggles_back_to_select(qapp, capture_spy):
    source = QWidget()
    wb = ExportWorkbenchService.get_instance().open(source)
    wb.show()
    qapp.processEvents()
    controller = wb.canvas_view.annotation_controller
    assert controller.continuous is False
    wb.ribbon.ellipse_button.click()
    assert controller.tool == "ellipse"
    assert wb.ribbon.ellipse_button.isChecked()
    assert not wb.ribbon.select_button.isChecked()
    wb.ribbon.ellipse_button.click()
    assert controller.tool == "select"
    assert wb.ribbon.select_button.isChecked()
    assert not wb.ribbon.ellipse_button.isChecked()
    wb.ribbon.target_button.click()
    assert controller.tool == "target"
    assert wb.ribbon.target_button.isChecked()
    assert not wb.ribbon.select_button.isChecked()
    wb.ribbon.target_button.click()
    assert controller.tool == "select"
    assert wb.ribbon.select_button.isChecked()


def test_polyline_button_click_finishes_or_cancels_pending(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    wb.ribbon.polyline_button.click()
    assert controller.tool == "polyline"
    for x, y in ((20, 40), (35, 50)):
        QTest.mouseClick(
            view.viewport(), Qt.MouseButton.LeftButton, pos=_viewport_point(view, x, y)
        )
    wb.ribbon.polyline_button.click()
    assert controller.tool == "select"
    assert len(controller.history.items) == 1

    wb.ribbon.polyline_button.click()
    assert controller.tool == "polyline"
    QTest.mouseClick(
        view.viewport(), Qt.MouseButton.LeftButton, pos=_viewport_point(view, 25, 45)
    )
    wb.ribbon.polyline_button.click()
    assert any("折线至少需要两个顶点" in message for message in messages)
    assert controller.tool == "select"
    assert controller._polyline_points == ()


def _real_double_click(button: RibbonButton) -> None:
    """真实双击序列：click + DblClick + 末尾 release。"""

    pos = button.rect().center()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton, pos=pos)
    QTest.mouseDClick(button, Qt.MouseButton.LeftButton, pos=pos)
    QTest.mouseRelease(button, Qt.MouseButton.LeftButton, pos=pos)


def _accent_pixels(image: QImage, rect: QRect) -> int:
    count = 0
    for y in range(rect.top(), rect.bottom() + 1):
        for x in range(rect.left(), rect.right() + 1):
            color = image.pixelColor(x, y)
            if color.blue() - color.red() >= 60 and color.blue() - color.green() >= 40:
                count += 1
    return count


def test_double_click_tool_locks_continuous(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    _real_double_click(wb.ribbon.line_button)
    assert controller.tool == "line"
    assert controller.continuous is True
    assert wb.ribbon.line_button.locked is True
    assert wb.ribbon.line_button.isChecked()
    assert "已锁定连续绘制" in wb.ribbon.line_button.toolTip()

    _drag(view, _viewport_point(view, 20, 40), _viewport_point(view, 40, 50))
    assert controller.tool == "line"
    assert len(controller.history.items) == 1


def test_bare_double_click_signal_locks_from_select(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    button = wb.ribbon.polyline_button
    QTest.mouseDClick(
        button, Qt.MouseButton.LeftButton, pos=button.rect().center()
    )
    assert controller.tool == "polyline"
    assert controller.continuous is True
    assert button.locked is True


def test_single_click_locked_tool_returns_to_select(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    _real_double_click(wb.ribbon.arrow_button)
    assert controller.continuous is True

    wb.ribbon.arrow_button.click()
    assert controller.tool == "select"
    assert controller.continuous is False
    assert wb.ribbon.arrow_button.locked is False
    assert "已锁定连续绘制" not in wb.ribbon.arrow_button.toolTip()


def test_escape_clears_lock_and_announces(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view
    controller = view.annotation_controller
    messages: list[str] = []
    controller.message.connect(messages.append)
    _real_double_click(wb.ribbon.rectangle_button)
    assert controller.continuous is True

    QTest.keyClick(view, Qt.Key.Key_Escape)
    assert controller.tool == "select"
    assert controller.continuous is False
    assert wb.ribbon.rectangle_button.locked is False
    assert "连续绘制已解除" in messages


def test_switch_tool_clears_lock(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    _real_double_click(wb.ribbon.line_button)
    assert controller.continuous is True

    wb.ribbon.rectangle_button.click()
    assert controller.tool == "rect"
    assert controller.continuous is False
    assert wb.ribbon.line_button.locked is False


def test_text_tool_cannot_lock(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    _real_double_click(wb.ribbon.text_button)
    assert controller.tool == "select"
    assert controller.continuous is False
    assert wb.ribbon.text_button.locked is False


def test_disabled_tool_does_not_lock(qapp, capture_spy):
    wb = _open_workbench(qapp)
    controller = wb.canvas_view.annotation_controller
    wb.set_export_busy(True)
    assert not wb.ribbon.sketch_button.isEnabled()
    QTest.mouseDClick(
        wb.ribbon.sketch_button,
        Qt.MouseButton.LeftButton,
        pos=wb.ribbon.sketch_button.rect().center(),
    )
    assert controller.tool == "select"
    assert controller.continuous is False
    wb.set_export_busy(False)


def test_ribbon_lockable_flags(qapp, capture_spy):
    wb = _open_workbench(qapp)
    for button in (
        wb.ribbon.line_button,
        wb.ribbon.arrow_button,
        wb.ribbon.rectangle_button,
        wb.ribbon.ellipse_button,
        wb.ribbon.polyline_button,
        wb.ribbon.target_button,
        wb.ribbon.sketch_button,
    ):
        assert button.lockable is True
    assert wb.ribbon.text_button.lockable is False
    assert wb.ribbon.select_button.lockable is False


def test_only_lockable_tools_swallow_second_click(qapp, qtbot):
    lockable = RibbonButton("直线", "line", "tip", variant="tool", lockable=True)
    plain = RibbonButton("文字", "text", "tip", variant="tool")
    for button in (lockable, plain):
        qtbot.addWidget(button)
        button.setCheckable(True)
        button.show()
    clicks = {"lockable": 0, "plain": 0}
    doubles = {"lockable": 0, "plain": 0}
    lockable.clicked.connect(
        lambda: clicks.__setitem__("lockable", clicks["lockable"] + 1)
    )
    plain.clicked.connect(lambda: clicks.__setitem__("plain", clicks["plain"] + 1))
    lockable.double_clicked.connect(
        lambda: doubles.__setitem__("lockable", doubles["lockable"] + 1)
    )
    plain.double_clicked.connect(
        lambda: doubles.__setitem__("plain", doubles["plain"] + 1)
    )

    _real_double_click(lockable)
    _real_double_click(plain)

    assert clicks == {"lockable": 1, "plain": 2}
    assert doubles == {"lockable": 1, "plain": 0}


def test_locked_badge_paints_accent_pixels(qapp, qtbot):
    button = RibbonButton("直线", "line", "tip", variant="tool", lockable=True)
    qtbot.addWidget(button)
    button.setCheckable(True)
    button.setChecked(True)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.show()
    qapp.processEvents()
    region = QRect(TOOL_BUTTON_SIZE - 10, 3, 9, 9)
    assert _accent_pixels(button.grab().toImage(), region) == 0

    button.set_locked(True)
    locked_pixels = _accent_pixels(button.grab().toImage(), region)
    assert locked_pixels > 0

    button.setEnabled(False)
    assert _accent_pixels(button.grab().toImage(), region) == 0

    button.setEnabled(True)
    image = QImage(
        TOOL_BUTTON_SIZE * 2,
        TOOL_BUTTON_SIZE * 2,
        QImage.Format.Format_ARGB32,
    )
    image.setDevicePixelRatio(2.0)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        button.render(painter, QPoint(0, 0))
    finally:
        painter.end()
    doubled = _accent_pixels(image, QRect((TOOL_BUTTON_SIZE - 10) * 2, 6, 18, 18))
    assert doubled > locked_pixels


def test_locked_tooltip_and_accessible_name(qapp, qtbot):
    button = RibbonButton("直线", "line", "拖动绘制直线", variant="tool", lockable=True)
    qtbot.addWidget(button)
    base = button.toolTip()
    button.set_locked(True)
    assert "已锁定连续绘制" in button.toolTip()
    assert "已锁定连续绘制" in button.accessibleName()
    button.set_locked(True)
    assert button.toolTip().count("已锁定连续绘制") == 1
    button.set_locked(False)
    assert button.toolTip() == base
    assert "已锁定连续绘制" not in button.accessibleName()


def test_anchor_combo_and_export_busy_state_are_wired(qapp, capture_spy):
    source = QWidget()
    wb = ExportWorkbenchService.get_instance().open(source)
    wb.show()
    qapp.processEvents()
    controller = wb.canvas_view.annotation_controller
    item = ReportAnnotation.create(
        "text",
        ((0.2, 0.2),),
        plot_id="plot-demo",
        text="Demo",
    )
    controller.history = controller.history.add(item)
    controller.selected_id = item.id
    controller._sync_items()
    panel = wb.annotation_panel
    panel.anchor_combo.setCurrentIndex(panel.anchor_combo.findData("data"))
    assert controller.selected.anchor.value == "data"

    tools = (
        wb.ribbon.select_button,
        wb.ribbon.text_button,
        wb.ribbon.arrow_button,
        wb.ribbon.rectangle_button,
        wb.ribbon.ellipse_button,
        wb.ribbon.line_button,
        wb.ribbon.polyline_button,
        wb.ribbon.target_button,
        wb.ribbon.sketch_button,
    )
    wb.set_export_busy(True)
    assert all(not button.isEnabled() for button in tools)
    wb.set_snapshot_state(
        "刷新中",
        revision=wb.canvas_view.snapshot.revision,
        snapshot=wb.canvas_view.snapshot,
    )
    assert all(not button.isEnabled() for button in tools), "忙碌态不得被预览刷新覆盖"
    wb.set_export_busy(False)
    assert all(button.isEnabled() for button in tools)


def test_narrow_workbench_keeps_entries_available(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    wb.show()
    wb.resize(640, 480)
    qapp.processEvents()
    assert wb.width() == 640
    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    wb.ribbon.export_menu_button.click()
    assert wb.export_popover.isVisible()
    assert not wb.canvas_popover.isVisible()
    wb.popovers.close_all()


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


def test_output_dpi_estimate_and_budget_gate(qapp) -> None:
    panel = OutputPanel()
    assert not panel.can_export
    assert panel.dpi == 300.0
    panel.set_canvas(
        CanvasSpec(
            size=Size2D(25.4, 25.4),
            preset=CanvasPreset.CUSTOM,
            unit=LengthUnit.MM,
            ratio_locked=True,
            plot_frame=PlotFrame(0, 0, 25.4, 25.4),
            background=BackgroundMode.TRANSPARENT,
        )
    )
    assert panel.can_export
    assert "300 × 300 px" in panel.estimate_value.text()
    panel.dpi_combo.setCurrentIndex(panel.dpi_combo.findData(150.0))
    assert panel.dpi == 150.0
    assert "150 × 150 px" in panel.estimate_value.text()
    panel.dpi_combo.setCurrentIndex(panel.dpi_combo.count() - 1)
    assert not panel.custom_dpi_spin.isHidden()
    panel.custom_dpi_spin.setValue(2400.0)
    panel.set_canvas(
        CanvasSpec(
            size=Size2D(10_000.0, 10_000.0),
            preset=CanvasPreset.CUSTOM,
            unit=LengthUnit.MM,
            ratio_locked=False,
            plot_frame=PlotFrame(0, 0, 10_000.0, 10_000.0),
            background=BackgroundMode.WHITE,
        )
    )
    assert not panel.can_export
    assert "超出资源预算" in panel.estimate_value.text()
    panel.set_busy(True)
    assert not panel.dpi_combo.isEnabled()
    assert not panel.custom_dpi_spin.isEnabled()
    panel.deleteLater()


def test_svg_format_hides_dpi_and_bypasses_raster_budget(qapp) -> None:
    panel = OutputPanel()
    canvas = CanvasSpec(
        size=Size2D(10_000.0, 10_000.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=False,
        plot_frame=PlotFrame(0, 0, 10_000.0, 10_000.0),
        background=BackgroundMode.WHITE,
    )
    panel.set_canvas(canvas)
    assert not panel.can_export
    panel.format_combo.setCurrentIndex(
        panel.format_combo.findData(OutputFormat.SVG.value)
    )
    assert panel.can_export
    assert panel.dpi_combo.isHidden()
    assert "不适用 DPI" in panel.estimate_value.text()
    panel.set_busy(True)
    assert not panel.format_combo.isEnabled()
    assert not panel.can_export
    panel.deleteLater()


def test_output_element_controls_cover_global_and_per_item_visibility(qapp) -> None:
    snapshot = make_export_snapshot()
    plot = replace(
        snapshot.plots[0],
        cursors=(
            CursorSnapshot("primary", 20.0),
            CursorSnapshot("secondary", 80.0),
        ),
        regions=(
            RegionSnapshot(10.0, 30.0),
            RegionSnapshot(60.0, 90.0),
        ),
    )
    panel = OutputPanel()
    panel.set_snapshot(replace(snapshot, plots=(plot,)))

    assert panel.include_elements == frozenset(
        {"curves", "legend", "title", "axes", "grid", "cursors", "regions"}
    )
    assert not panel.items_container.isHidden()
    panel._element_checks["legend"].setChecked(False)
    panel._cursor_checks[("plot-demo", "secondary")].setChecked(False)
    panel._region_checks[("plot-demo", 1)].setChecked(False)

    assert "legend" not in panel.include_elements
    assert panel.hidden_cursors == frozenset({("plot-demo", "secondary")})
    assert panel.hidden_regions == frozenset({("plot-demo", 1)})
    panel.set_busy(True)
    assert not panel.elements_button.isEnabled()
    assert not panel._cursor_checks[("plot-demo", "primary")].isEnabled()
    panel.deleteLater()


def test_output_budget_controls_png_availability(qapp) -> None:
    panel = OutputPanel()
    size = Size2D(100.0, 100.0)
    panel.set_canvas(
        CanvasSpec(
            size=size,
            preset=CanvasPreset.CUSTOM,
            unit=LengthUnit.MM,
            ratio_locked=True,
            plot_frame=PlotFrame(0.0, 0.0, size.width_mm, size.height_mm),
        )
    )
    panel.set_budget(RasterBudget(pixel_limit=1))

    assert not panel.can_export
    assert not panel.can_copy
    assert "超出资源预算" in panel.estimate_value.text()
    panel.deleteLater()


def test_export_button_uses_file_dialog_and_current_preview_range(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.canvas_panel.ratio_check.setChecked(False)
    wb.canvas_panel.width_spin.setValue(25.4)
    wb.canvas_panel.height_spin.setValue(25.4)
    wb.canvas_panel.background_combo.setCurrentIndex(
        wb.canvas_panel.background_combo.findData(BackgroundMode.WHITE)
    )
    wb.output_panel.dpi_combo.setCurrentIndex(wb.output_panel.dpi_combo.findData(150.0))
    view = wb.canvas_view
    view.scene_model.plot_items["plot-demo"].getViewBox().setXRange(0.5, 1.5)
    view.scene_model.plot_items["plot-demo"].getViewBox().setYRange(0.75, 1.75)
    expected_ranges = view.current_ranges()
    selected = tmp_path / "Demo"
    target = selected.with_suffix(".png")
    dialogs = []

    def save_dialog(_parent, _title, initial, _filter):
        dialogs.append(initial)
        return str(selected), "PNG 图像 (*.png)"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(save_dialog))
    finished = []
    started = []
    service.controller.task_finished.connect(finished.append)
    service.controller.task_started.connect(started.append)
    assert wb.ribbon.export_button.isEnabled()
    wb.ribbon.export_button.click()

    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert len(started) == 1
    task = started[0]
    assert task.output.background is BackgroundMode.WHITE
    assert task.output.overwrite_existing is False
    assert dialogs and dialogs[0].endswith(".png")
    assert Path(dialogs[0]).parent == Path(
        QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
    )
    assert "CSVPlot_" in dialogs[0]
    values = expected_ranges["plot-demo"]
    assert f"X{values[0]:g}-{values[1]:g}" in dialogs[0]
    assert f"Y{values[2]:g}-{values[3]:g}" in dialogs[0]
    assert "Users" not in Path(dialogs[0]).name
    assert dict((item[0], item[1:]) for item in task.view_ranges) == expected_ranges
    parsed = parse_png(target.read_bytes())
    assert (parsed.width, parsed.height) == (150, 150)
    assert parsed.has_srgb and parsed.phys_unit == 1
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_x) == pytest.approx(
        150.0, abs=0.02
    )
    image = QImage(str(target))
    assert not image.isNull()
    corner = image.pixelColor(0, 0)
    assert corner.alpha() == 255
    assert corner.getRgb()[:3] == (255, 255, 255)
    assert not list(tmp_path.glob(".Demo.*.tmp"))
    assert "已导出" in wb.status_bar.currentMessage()
    assert not wb.output_panel.open_button.isHidden()
    assert not service.controller.busy
    assert wb.ribbon.export_button.isEnabled()

    opened = []
    locations = []
    system_urls = []
    monkeypatch.setattr(
        QDesktopServices,
        "openUrl",
        lambda url: system_urls.append(url.toLocalFile()) or True,
    )
    wb.open_export_requested.connect(opened.append)
    wb.export_location_requested.connect(locations.append)
    wb.output_panel.open_button.click()
    wb.output_panel.location_button.click()
    assert opened == [str(target)]
    assert locations == [str(target)]
    assert [Path(value) for value in system_urls] == [
        Path(str(target)),
        Path(str(target.parent)),
    ]


def test_element_switch_updates_preview_and_export_spec(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.output_panel._element_checks["legend"].setChecked(False)
    budget = RasterBudget(pixel_limit=45_000_000, headroom_ratio=1.4)
    wb.output_panel.set_budget(budget)

    assert "legend" not in wb.canvas_view.scene_model.include_elements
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

    wb.ribbon.export_button.click()

    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert len(started) == 1
    assert "legend" not in started[0].output.include_elements
    assert started[0].output.budget == budget
    assert finished[0][0].status == CommitStatus.COMMITTED


def test_export_button_uses_selected_svg_format(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.output_panel.format_combo.setCurrentIndex(
        wb.output_panel.format_combo.findData(OutputFormat.SVG.value)
    )
    target = tmp_path / "Demo.svg"
    dialogs = []

    def save_dialog(_parent, title, initial, selected_filter):
        dialogs.append((title, initial, selected_filter))
        return str(tmp_path / "Demo.png"), "SVG"

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(save_dialog))
    finished = []
    service.controller.task_finished.connect(finished.append)
    wb.ribbon.export_button.click()
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.COMMITTED
    assert parse_svg(target.read_bytes(), wb.canvas_spec).has_path
    assert dialogs[0][0] == "导出 SVG"
    assert dialogs[0][1].endswith(".svg")
    assert ".svg" in dialogs[0][2]
    assert "SVG 已导出" in wb.status_bar.currentMessage()


def test_export_declined_overwrite_keeps_existing_file(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-png")
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), "PNG")),
    )
    questions = []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(
            lambda *args, **kwargs: (
                questions.append((args, kwargs)) or QMessageBox.StandardButton.No
            )
        ),
    )
    wb.ribbon.export_button.click()
    assert len(questions) == 1
    assert questions[0][0][4] is QMessageBox.StandardButton.No
    assert target.read_bytes() == b"old-png"
    assert not service.controller.busy
    assert wb.output_panel.open_button.isHidden()


def test_export_refuses_target_created_after_confirmation(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    import threading

    from src.ui.export import export_worker

    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    target = tmp_path / "Demo.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), "PNG")),
    )
    finished = []
    service.controller.task_finished.connect(finished.append)
    wb.ribbon.export_button.click()
    assert entered.wait(2.0)
    target.write_bytes(b"concurrent")
    release.set()

    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status is CommitStatus.FAILED
    assert "FileExistsError" in finished[0][0].error
    assert target.read_bytes() == b"concurrent"
    assert not list(tmp_path.glob(".Demo.*.tmp"))
    assert wb.output_panel.open_button.isHidden()
    assert wb.ribbon.export_button.isEnabled()


def test_export_dialog_cancel_does_not_start_task(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *_args: ("", ""))
    )
    wb.ribbon.export_button.click()
    assert not service.controller.busy
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("output_format", [OutputFormat.PNG, OutputFormat.SVG])
def test_export_progress_cancel_cleans_worker_and_restores_controls(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy, output_format
) -> None:
    import threading

    from src.ui.export import export_worker

    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.output_panel.load_format(output_format.value)
    target = tmp_path / f"cancelled.{output_format.value}"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), output_format.value.upper())),
    )
    finished = []
    cleaned = []
    controller = service.controller
    controller.task_finished.connect(finished.append)
    controller.task_cleaned.connect(cleaned.append)
    assert wb.ribbon.export_button.isEnabled(), wb.status_bar.currentMessage()
    initial_ranges = wb.canvas_view.current_ranges()
    assert all(x0 < x1 and y0 < y1 for x0, x1, y0, y1 in initial_ranges.values()), (
        initial_ranges
    )
    wb.ribbon.export_button.click()
    assert controller.busy or finished, wb.status_bar.currentMessage()
    assert entered.wait(2.0)
    assert not wb.ribbon.export_button.isEnabled()
    service._show_export_progress()
    expected_progress = (
        "SVG 矢量字节已编码，正在写入并校验"
        if output_format == OutputFormat.SVG
        else "PNG 正在编码和写入"
    )
    assert expected_progress in wb.status_bar.currentMessage()
    button = service._cancel_export_button
    assert button is not None and not button.isHidden()
    button.click()
    qtbot.waitUntil(lambda: bool(finished), timeout=1000)
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert not controller.busy
    assert wb.ribbon.export_button.isEnabled()
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    assert not target.exists()
    assert not list(tmp_path.glob(".cancelled.*.tmp"))


def test_slow_render_shows_real_timer_progress_and_can_cancel_before_worker(
    qapp, qtbot, tmp_path, monkeypatch, capture_spy
) -> None:
    from src.ui.export.export_controller import _TaskLifetime
    from src.ui.export.snapshot_scene import SnapshotScene

    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    target = tmp_path / "slow.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), "PNG")),
    )
    real_render = SnapshotScene.render
    rendered_devices = []

    def slow_first_tile(scene, painter, *args, **kwargs):
        if isinstance(painter.device(), QImage):
            rendered_devices.append(painter.device())
            if len(rendered_devices) == 1:
                time.sleep(1.1)
        return real_render(scene, painter, *args, **kwargs)

    monkeypatch.setattr(SnapshotScene, "render", slow_first_tile)
    worker_starts = []
    monkeypatch.setattr(
        _TaskLifetime,
        "start",
        lambda _lifetime, _request: worker_starts.append(_request),
    )
    finished = []
    service.controller.task_finished.connect(finished.append)
    observed = {}
    deadline = time.monotonic() + 3.0

    def cancel_when_progress_visible():
        button = service._cancel_export_button
        if button is None:
            if time.monotonic() < deadline:
                QTimer.singleShot(5, cancel_when_progress_visible)
            else:
                observed["missed"] = True
            return
        observed["clicked"] = True
        button.click()

    QTimer.singleShot(0, cancel_when_progress_visible)
    wb.ribbon.export_button.click()

    assert observed.get("clicked") and not observed.get("missed")
    assert len(finished) == 1
    assert finished[0][0].status is CommitStatus.CANCELLED
    assert not worker_starts
    assert not service.controller.busy
    assert not target.exists()
    assert wb.ribbon.export_button.isEnabled()


def test_loading_preferences_without_snapshot_does_not_overwrite_saved_canvas(
    qapp, qtbot, monkeypatch
) -> None:
    raw = json.dumps(
        {
            "format": "svg",
            "dpi": 220,
            "preset": "a4_landscape",
            "background": "white",
        }
    )
    writes = []
    fake_settings = SimpleNamespace(
        get_value=lambda _key, default=None: raw,
        set_value=lambda _key, value: writes.append(value),
        sync=lambda: True,
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: fake_settings)

    wb = ExportWorkbench()
    qtbot.addWidget(wb)

    assert wb.output_panel.format == OutputFormat.SVG
    assert wb.output_panel.dpi == 220.0
    assert wb._initial_preset == CanvasPreset.A4_LANDSCAPE
    assert wb._initial_background == BackgroundMode.WHITE
    assert writes == []


def test_export_preferences_restore_without_saving_paths(
    qapp, qtbot, monkeypatch, capture_spy
) -> None:
    state = {
        "raw": json.dumps(
            {
                "format": "png",
                "dpi": 220,
                "preset": "a4_landscape",
                "background": "white",
                "unit": "cm",
                "canvas_width_mm": 297.0,
                "canvas_height_mm": 210.0,
                "margin_mm": 10.0,
                "ratio_locked": False,
                "include_elements": ["curves", "legend"],
                "budget": {
                    "pixel_limit": 50_000_000,
                    "bytes_per_pixel": 4,
                    "headroom_ratio": 1.5,
                },
            }
        ),
        "sync_ok": True,
    }
    fake_settings = SimpleNamespace(
        get_value=lambda _key, default=None: state["raw"] or default,
        set_value=lambda _key, value: state.__setitem__("raw", value),
        sync=lambda: state["sync_ok"],
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: fake_settings)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    assert wb.output_panel.dpi == 220.0
    assert wb.canvas_spec.preset == CanvasPreset.A4_LANDSCAPE
    assert wb.canvas_spec.background == BackgroundMode.WHITE
    assert wb.canvas_spec.unit == LengthUnit.CM
    assert wb.canvas_spec.margin_mm == pytest.approx(10.0)
    assert wb.canvas_spec.ratio_locked is False
    assert wb.output_panel.include_elements == frozenset({"curves", "legend"})
    assert wb.output_panel.budget == RasterBudget(
        pixel_limit=50_000_000,
        bytes_per_pixel=4,
        headroom_ratio=1.5,
    )

    wb.output_panel.dpi_combo.setCurrentIndex(wb.output_panel.dpi_combo.findData(150.0))
    saved = json.loads(state["raw"])
    assert saved["dpi"] == 150.0
    assert saved["format"] == "png"
    assert saved["unit"] == "cm"
    assert saved["margin_mm"] == pytest.approx(10.0)
    assert saved["ratio_locked"] is False
    assert saved["include_elements"] == ["curves", "legend"]
    assert saved["budget"]["pixel_limit"] == 50_000_000
    assert "path" not in saved and "directory" not in saved
    wb.output_panel.format_combo.setCurrentIndex(
        wb.output_panel.format_combo.findData(OutputFormat.SVG.value)
    )
    assert json.loads(state["raw"])["format"] == "svg"
    wb.output_panel._element_checks["legend"].setChecked(False)
    assert json.loads(state["raw"])["include_elements"] == ["curves"]

    ExportWorkbenchService._reset_for_tests()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    assert wb.output_panel.dpi == 150.0
    assert wb.output_panel.format == OutputFormat.SVG
    assert wb.canvas_spec.preset == CanvasPreset.A4_LANDSCAPE
    assert wb.canvas_spec.background == BackgroundMode.WHITE
    assert wb.canvas_spec.unit == LengthUnit.CM
    assert wb.canvas_spec.margin_mm == pytest.approx(10.0)
    assert wb.canvas_spec.ratio_locked is False
    assert wb.output_panel.include_elements == frozenset({"curves"})
    assert wb.output_panel.budget.pixel_limit == 50_000_000

    state["sync_ok"] = False
    wb.output_panel.dpi_combo.setCurrentIndex(wb.output_panel.dpi_combo.findData(300.0))
    assert "设置未能写入" in wb.status_bar.currentMessage()


def test_output_preferences_save_before_snapshot_without_losing_canvas_fields(
    qapp, qtbot, monkeypatch
) -> None:
    state = {
        "raw": json.dumps(
            {
                "preset": "custom",
                "canvas_width_mm": 320.0,
                "canvas_height_mm": 180.0,
                "margin_mm": 5.0,
                "unit": "mm",
                "ratio_locked": False,
            }
        )
    }
    fake_settings = SimpleNamespace(
        get_value=lambda _key, default=None: state["raw"] or default,
        set_value=lambda _key, value: state.__setitem__("raw", value),
        sync=lambda: True,
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: fake_settings)

    wb = ExportWorkbench()
    qtbot.addWidget(wb)
    wb.output_panel.load_format(OutputFormat.SVG.value)
    wb.output_panel.load_dpi(180.0)

    saved = json.loads(state["raw"])
    assert saved["format"] == "svg"
    assert saved["dpi"] == 180.0
    assert saved["preset"] == "custom"
    assert saved["canvas_width_mm"] == 320.0
    assert saved["canvas_height_mm"] == 180.0
    assert saved["margin_mm"] == 5.0
    assert saved["unit"] == "mm"
    assert saved["ratio_locked"] is False


def test_custom_canvas_preferences_restore_size_unit_margin_and_ratio(
    qapp, qtbot, monkeypatch, capture_spy
) -> None:
    raw = json.dumps(
        {
            "preset": "custom",
            "unit": "inch",
            "canvas_width_mm": 320.0,
            "canvas_height_mm": 180.0,
            "margin_mm": 5.0,
            "ratio_locked": False,
        }
    )
    fake_settings = SimpleNamespace(
        get_value=lambda _key, default=None: raw,
        set_value=lambda _key, value: None,
        sync=lambda: True,
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: fake_settings)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()

    wb = service.open(source)

    assert wb.canvas_spec.preset == CanvasPreset.CUSTOM
    assert wb.canvas_spec.size == Size2D(320.0, 180.0)
    assert wb.canvas_spec.unit == LengthUnit.INCH
    assert wb.canvas_spec.margin_mm == pytest.approx(5.0)
    assert wb.canvas_spec.ratio_locked is False


def test_current_preset_refresh_preserves_valid_saved_margin(qapp) -> None:
    panel = CanvasPanel()
    panel.sync_snapshot(make_export_snapshot(source_width_px=800.0))
    panel.apply_export_preferences(
        preset=CanvasPreset.CURRENT,
        background=BackgroundMode.TRANSPARENT,
        margin_mm=50.0,
    )

    panel.sync_snapshot(
        make_export_snapshot(
            revision=2,
            snapshot_id="snapshot-refreshed",
            source_width_px=1200.0,
            source_height_px=600.0,
        )
    )

    assert panel.canvas_spec.preset is CanvasPreset.CURRENT
    assert panel.canvas_spec.size.width_mm == pytest.approx(1200.0 * 25.4 / 96.0)
    assert panel.canvas_spec.size.height_mm == pytest.approx(600.0 * 25.4 / 96.0)
    assert panel.canvas_spec.margin_mm == pytest.approx(50.0)

    panel.sync_snapshot(
        make_export_snapshot(
            revision=3,
            snapshot_id="snapshot-smaller",
            source_width_px=400.0,
            source_height_px=300.0,
        )
    )
    assert panel.canvas_spec.margin_mm == pytest.approx(0.0)
    panel.deleteLater()


def test_oversized_saved_margin_falls_back_without_blocking_restore(
    qapp, qtbot, monkeypatch, capture_spy
) -> None:
    raw = json.dumps(
        {
            "preset": "custom",
            "canvas_width_mm": 100.0,
            "canvas_height_mm": 80.0,
            "margin_mm": 40.0,
        }
    )
    fake_settings = SimpleNamespace(
        get_value=lambda _key, default=None: raw,
        set_value=lambda _key, value: None,
        sync=lambda: True,
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: fake_settings)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()

    wb = service.open(source)

    assert wb.canvas_spec.size == Size2D(100.0, 80.0)
    assert wb.canvas_spec.margin_mm == pytest.approx(0.0)


def test_open_uses_first_visible_container(qapp, monkeypatch):
    from src.ui.main_window import MainWindow

    expected = QWidget()
    hidden = QWidget()
    page = SimpleNamespace(
        visible_containers=lambda: [SimpleNamespace(plot_widget=expected)]
    )
    fake_window = SimpleNamespace(current_page=page)
    fake_window._first_visible_export_source = lambda: (
        fake_window.current_page.visible_containers()[0].plot_widget
        if fake_window.current_page.visible_containers()
        else None
    )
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


def test_sketch_button_toggles_and_follows_busy_state(qapp, capture_spy):
    wb = _open_workbench(qapp)
    ribbon = wb.ribbon
    controller = wb.canvas_view.annotation_controller
    assert ribbon.sketch_button.text() == "手绘"
    assert ribbon.sketch_button.isEnabled()

    ribbon.sketch_button.click()
    assert controller.tool == "sketch"
    assert ribbon.sketch_button.isChecked()
    assert not ribbon.select_button.isChecked()
    assert not ribbon.target_button.isChecked()

    wb.set_export_busy(True)
    assert not ribbon.sketch_button.isEnabled()
    wb.set_export_busy(False)
    assert ribbon.sketch_button.isEnabled()

    controller.set_tool("select")
    assert ribbon.sketch_button.isChecked() is False


def test_sketch_button_unchecked_after_escape(qapp, capture_spy):
    wb = _open_workbench(qapp)
    ribbon = wb.ribbon
    controller = wb.canvas_view.annotation_controller

    ribbon.sketch_button.click()
    assert ribbon.sketch_button.isChecked()

    QTest.keyClick(wb.canvas_view, Qt.Key.Key_Escape)

    assert controller.tool == "select"
    assert ribbon.sketch_button.isChecked() is False


def test_tool_shortcut_checks_ribbon_button(qapp, capture_spy):
    wb = _open_workbench(qapp)
    view = wb.canvas_view

    QTest.keyClick(view, Qt.Key.Key_K)

    assert view.annotation_controller.tool == "sketch"
    assert wb.ribbon.sketch_button.isChecked()
    assert not wb.ribbon.target_button.isChecked()
    assert not wb.ribbon.select_button.isChecked()


def test_sketch_icon_branch_exists(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    button = wb.ribbon.sketch_button
    image = QImage(24, 24, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        # 缺少 sketch 分支时 _paint_icon 会抛 ValueError；grab() 抓不到这种错。
        button._paint_icon(painter, 0.0, 0.0, QColor("black"))
    finally:
        painter.end()

    assert any(
        image.pixelColor(x, y).alpha() > 0 for x in range(24) for y in range(24)
    )
