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
    ExportAction,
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
from src.core.settings import AppSettings, ConfigKey
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.export_workbench_service import (
    CANCEL_AFFORDANCE_DELAY_MS,
    ExportWorkbenchService,
)
from src.ui.export.output_panel import OutputPanel
from src.ui.export.ribbon import (
    BAR_BUTTON_HEIGHT,
    BAR_ICON_SIZE,
    ExportBarButton,
    TOP_BAR_HEIGHT,
)
from src.ui.export.snapshot_service import SnapshotCaptureError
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


def test_ribbon_sizes_and_stage_gates(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    ribbon = wb.ribbon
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
    ):
        assert button.icon_size == BAR_ICON_SIZE == 16
        assert button.height() == BAR_BUTTON_HEIGHT == 30
        assert button.style_option().arrowType == Qt.ArrowType.NoArrow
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
        )
    )
    wb.show()
    qapp.processEvents()


def test_icon_only_bar_buttons_center_their_glyph(qapp):
    # 图标态曾按「图标 + 文字」的左内边距 10pt 绘制，30pt 按钮里右偏 3pt；
    # 这里用字形墨迹质心守住「按钮中心 = 字形中心」。
    for kind in ("fit", "checker"):
        button = ExportBarButton("", kind, "居中检查", variant="bar", with_text=False)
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


def test_top_bar_height_and_compact_fold(qapp, monkeypatch):
    # 该用例直接对 workbench 先 resize 再 show；固定足够大的屏幕，避免
    # showEvent 的无宿主首次定位在 offscreen 800px 屏上按默认尺寸重算。
    monkeypatch.setattr(
        "src.ui.window_placement.current_available_rects",
        lambda: [QRect(0, 0, 1920, 1080)],
    )
    wb = ExportWorkbenchService.get_instance().workbench
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    assert wb.ribbon.top_bar.height() == TOP_BAR_HEIGHT == 44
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


def test_stale_badge_turns_amber(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.set_stale(("X 范围",))

    assert wb.snapshot_value.text().endswith("已过期")
    assert "#B7791F" in wb.snapshot_value.styleSheet()


@pytest.mark.parametrize("size", [(1579, 896), (1200, 760), (900, 620), (640, 480)])
def test_canvas_fills_width_and_popovers_open(qapp, capture_spy, size):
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
    # 字号/线宽改为顶栏下拉卡片：入口按钮在窄窗仍可见可用，卡片在浮层里。
    card = wb.canvas_panel.text_scale_card
    assert card.isHidden() is False
    assert wb.ribbon.text_scale_button.isVisible()
    assert wb.ribbon.text_scale_button.isEnabled()
    assert wb.ribbon.top_bar.width() == wb.width()

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    wb.ribbon.export_menu_button.click()
    assert wb.export_popover.isVisible()
    assert not wb.canvas_popover.isVisible()
    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    assert not wb.export_popover.isVisible()
    wb.popovers.close_all()
    assert not wb.canvas_popover.isVisible()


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


def test_canvas_panel_disabled_when_busy_or_empty(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    assert wb.canvas_panel.isEnabled()
    assert wb.canvas_panel.width_spin.isEnabled()

    wb.set_export_busy(True)
    assert not wb.canvas_panel.isEnabled()
    assert not wb.canvas_panel.width_spin.isEnabled()
    wb.set_export_busy(False)
    assert wb.canvas_panel.isEnabled()

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()
    wb.set_snapshot_state("快照不可用", revision=None)
    assert wb.canvas_view is None
    assert not wb.canvas_panel.isEnabled()
    assert not wb.canvas_popover.isVisible()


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

    card = wb.canvas_panel.text_scale_card
    assert card.smaller_button.isEnabled()
    assert card.larger_button.isEnabled()
    assert not card.reset_button.isEnabled()
    assert card.value_label.text() == "100%"

    wb.set_export_busy(True)
    assert not wb.canvas_popover.isVisible()
    assert not wb.ribbon.canvas_menu_button.isEnabled()
    assert not wb.ribbon.export_menu_button.isEnabled()
    assert not wb.ribbon.refresh_button.isEnabled()
    assert not card.smaller_button.isEnabled()
    assert not card.larger_button.isEnabled()

    wb.set_export_busy(False)
    assert wb.ribbon.canvas_menu_button.isEnabled()
    assert wb.ribbon.export_menu_button.isEnabled()
    assert wb.ribbon.refresh_button.isEnabled()
    assert card.smaller_button.isEnabled()


def test_busy_blocks_all_canvas_shortcuts(qapp, capture_spy) -> None:
    wb = _open_workbench(qapp)
    calls = []
    wb.canvas_view.zoom_by = lambda factor: calls.append(("zoom", factor))
    wb.canvas_view.fit_canvas = lambda: calls.append(("fit", None))
    wb._toggle_canvas_popover = lambda: calls.append(("popover", None))

    wb.set_export_busy(True)
    try:
        wb._shortcut_canvas_popover()
        wb._shortcut_zoom_in()
        wb._shortcut_zoom_out()
        wb._shortcut_fit()
        assert calls == []
        assert not wb.canvas_popover.isVisible()
    finally:
        wb.set_export_busy(False)


def test_busy_disables_canvas_panel_and_restores_original_state(
    qapp, capture_spy
) -> None:
    wb = _open_workbench(qapp)
    assert wb.canvas_panel.isEnabled()

    wb.set_export_busy(True)
    assert not wb.canvas_panel.isEnabled()
    # 重复置忙不得把“已禁用”记成新的原态。
    wb.set_export_busy(True)
    wb.set_export_busy(False)
    assert wb.canvas_panel.isEnabled()

    wb.canvas_panel.setEnabled(False)
    wb.set_export_busy(True)
    wb.set_export_busy(False)
    assert not wb.canvas_panel.isEnabled()


def test_export_busy_property_tracks_state(qapp, capture_spy) -> None:
    wb = _open_workbench(qapp)
    assert wb.export_busy is False

    wb.set_export_busy(True)
    assert wb.export_busy is True

    wb.set_export_busy(False)
    assert wb.export_busy is False


def test_output_panel_busy_closes_elements_and_keeps_last_success_path(
    qapp, capture_spy
) -> None:
    wb = _open_workbench(qapp)
    panel = wb.output_panel
    panel.elements_button.click()
    assert panel.elements_dialog.isVisible()
    panel.set_last_result("first.png", visible=True)

    panel.set_busy(True)
    assert not panel.elements_dialog.isVisible()
    # 失败结果不得覆盖上一次成功路径。
    panel.set_last_result("second.png", visible=False)
    assert panel._last_path == "first.png"
    assert not panel.open_button.isVisible()


def test_output_panel_reset_session_state_clears_result(qapp, capture_spy) -> None:
    wb = _open_workbench(qapp)
    panel = wb.output_panel
    panel.set_last_result("first.png", visible=True)
    panel.elements_button.click()
    panel.set_busy(True)

    panel.reset_session_state()

    assert panel._last_path == ""
    assert not panel.open_button.isVisible()
    assert not panel.elements_dialog.isVisible()
    assert not panel._busy
    card = wb.canvas_panel.text_scale_card
    assert card.larger_button.isEnabled()
    assert not card.reset_button.isEnabled()


def test_clear_canvas_closes_popovers_and_clears_view(qapp, capture_spy):
    wb = ExportWorkbenchService.get_instance().open(QWidget())
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    wb.ribbon.canvas_menu_button.click()
    assert wb.canvas_popover.isVisible()

    wb.set_snapshot_state("快照不可用", revision=None)

    assert not wb.canvas_popover.isVisible()
    assert wb.canvas_view is None
    assert not wb.ribbon.export_button.isEnabled()
    assert not wb.ribbon.copy_button.isEnabled()


def test_clear_canvas_and_shutdown_dispose_snapshot_scene(qapp, capture_spy):
    service = ExportWorkbenchService.get_instance()
    wb = service.open(QWidget())
    scene_model = wb.canvas_view.scene_model
    assert scene_model is not None
    assert scene_model.plot_items
    assert scene_model.scene.items()

    wb.set_snapshot_state("快照不可用", revision=None)
    assert wb.canvas_view is None
    assert scene_model.plot_items == {}
    assert scene_model.scene.items() == []

    wb = service.open(QWidget())
    scene_model2 = wb.canvas_view.scene_model
    assert scene_model2 is not None
    assert scene_model2.plot_items
    assert scene_model2.scene.items()

    service.shutdown()
    assert wb.canvas_view is None
    assert scene_model2.plot_items == {}
    assert scene_model2.scene.items() == []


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
    # 取消入口在顶栏主按钮原位，不再进状态栏。
    assert wb.ribbon.copy_button.text() == "取消导出"
    assert wb.ribbon.copy_button.isEnabled()
    wb.ribbon.copy_button.click()
    qtbot.waitUntil(lambda: bool(finished), timeout=1000)
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert not controller.busy
    assert wb.ribbon.export_button.isEnabled()
    assert wb.ribbon.copy_button.text() == "复制"
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    assert not target.exists()
    assert not list(tmp_path.glob(".cancelled.*.tmp"))


@pytest.mark.slow_timing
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
        if wb.ribbon.copy_button.text() != "取消导出":
            if time.monotonic() < deadline:
                QTimer.singleShot(5, cancel_when_progress_visible)
            else:
                observed["missed"] = True
            return
        observed["clicked"] = True
        wb.ribbon.copy_button.click()

    QTimer.singleShot(0, cancel_when_progress_visible)
    wb.ribbon.export_button.click()

    assert observed.get("clicked") and not observed.get("missed")
    assert len(finished) == 1
    assert finished[0][0].status is CommitStatus.CANCELLED
    assert not worker_starts
    assert not service.controller.busy
    assert not target.exists()
    assert wb.ribbon.export_button.isEnabled()


def test_cancel_action_stays_in_top_bar_without_resizing_status_bar_or_canvas(
    qapp, capture_spy
) -> None:
    """回归：取消入口只能在顶栏主按钮，不得撑高状态栏、不得让画布缩放。

    旧实现把「取消复制」QPushButton 塞进状态栏：QStatusBar 跟着最高控件
    变高（macOS 上 21→49px），中心画布被挤掉 28px，fit 模式重算缩放，
    绘图先缩后涨。
    """

    service = ExportWorkbenchService.get_instance()
    wb = service.open(QWidget())
    wb.resize(1200, 800)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    def geometry():
        top = wb.ribbon.top_bar
        return (
            wb.status_bar.height(),
            wb.canvas_host.height(),
            top.height(),
            wb.ribbon.copy_button.width(),
            wb.ribbon.export_button.mapTo(top, QPoint(0, 0)).x(),
        )

    before = geometry()
    controller = service.controller
    cancel_calls = []
    stub = SimpleNamespace(
        busy=True,
        cancel=lambda: cancel_calls.append("cancel"),
    )
    try:
        service._controller = stub
        service._active_export_action = ExportAction.CLIPBOARD
        service._show_export_progress()
        for _ in range(4):
            qapp.processEvents()

        assert wb.ribbon.copy_button.text() == "取消复制"
        assert wb.ribbon.copy_button.isEnabled()
        assert geometry() == before, "取消入口不得改变任何一行的高度或顶栏横移"
        assert not wb.status_bar.findChildren(QPushButton), (
            "状态栏不得再挂取消按钮"
        )

        cancels = []
        wb.export_cancel_requested.connect(lambda: cancels.append(True))
        wb.ribbon.copy_button.click()
        assert cancels == [True], "取消态下主按钮必须走取消通道"
        assert cancel_calls == ["cancel"], "取消必须落到 controller.cancel()"
    finally:
        service._controller = controller
        service._workbench.set_cancel_action(None)


def test_cancel_affordance_delay_threshold_is_tunable(qapp) -> None:
    """取消入口的延迟阈值是常量 + 构造参数，可按需调整。"""

    service = ExportWorkbenchService.get_instance()
    assert service._export_progress_timer.interval() == CANCEL_AFFORDANCE_DELAY_MS
    assert service._export_progress_timer.isSingleShot()

    tuned = ExportWorkbenchService(cancel_affordance_delay_ms=250)
    try:
        assert tuned._export_progress_timer.interval() == 250
    finally:
        tuned.shutdown()
        tuned._workbench.deleteLater()
        tuned.deleteLater()


def test_cancel_affordance_delay_can_come_from_settings(qapp) -> None:
    """阈值也能写在设置项里，不改代码即可调。"""

    settings = AppSettings()
    settings.set_value(ConfigKey.EXPORT_CANCEL_DELAY_MS, 300)
    try:
        tuned = ExportWorkbenchService()
        try:
            assert tuned._export_progress_timer.interval() == 300
        finally:
            tuned.shutdown()
            tuned._workbench.deleteLater()
            tuned.deleteLater()
    finally:
        settings.set_value(
            ConfigKey.EXPORT_CANCEL_DELAY_MS, CANCEL_AFFORDANCE_DELAY_MS
        )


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


def test_export_icon_branch_exists(qapp):
    wb = ExportWorkbenchService.get_instance().workbench
    button = wb.ribbon.export_button
    image = QImage(24, 24, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        # 缺少 export 分支时 _paint_icon 会抛 ValueError；grab() 抓不到这种错。
        button._paint_icon(painter, 0.0, 0.0, QColor("black"))
    finally:
        painter.end()

    assert any(
        image.pixelColor(x, y).alpha() > 0 for x in range(24) for y in range(24)
    )


def test_switching_source_drops_the_old_manual_frame(qapp, qtbot, capture_spy):
    """换源后不得沿用旧会话的手工版框。

    换源只清了快照与范围，旧会话的手工版框（mode=manual）留在画布上：新页
    内容会被压进旧页的框里，导出版式与预期不符。
    """
    service = ExportWorkbenchService.get_instance()
    first = QWidget()
    qtbot.addWidget(first)
    wb = service.open(first)
    panel = wb.canvas_panel
    panel.set_frame(PlotFrame(x_mm=3.0, y_mm=4.0, width_mm=200.0, height_mm=120.0))
    assert panel._mode == "manual", "前置条件：已拖出手工版框"

    second = QWidget()
    qtbot.addWidget(second)
    service.open(second)

    assert panel._mode != "manual", "换源必须丢掉旧会话的手工版框"

def test_layout_mode_radio_follows_the_manual_frame(qapp, qtbot, capture_spy):
    """单选钮档位必须跟着实际版框走（拖出手工框 → 保持比例；复位 → 拉伸填满）。

    档位只改内部 _mode 而不同步控件时，用户看到的档位与实际版式对不上：
    拖出手工框后控件仍显示「拉伸填满」，换源复位后控件仍停在旧的手工档位。
    """
    service = ExportWorkbenchService.get_instance()
    first = QWidget()
    qtbot.addWidget(first)
    wb = service.open(first)
    panel = wb.canvas_panel

    panel.set_frame(PlotFrame(x_mm=3.0, y_mm=4.0, width_mm=200.0, height_mm=120.0))
    assert panel._mode == "manual", "前置条件：已拖出手工版框"
    assert panel.keep_radio.isChecked(), "手工版框对应「保持比例」档位"
    assert not panel.stretch_radio.isChecked()

    panel.reset_frame()

    assert panel._mode == "stretch"
    assert panel.stretch_radio.isChecked(), "复位后单选钮必须显示「拉伸填满」"
    assert not panel.keep_radio.isChecked()


def test_refresh_keeps_preview_zoom(qapp, qtbot, capture_spy) -> None:
    """刷新快照后顶栏缩放读数不应跳回「适应」。

    服务只持源的弱引用，源必须被 qtbot 强引用持有，否则刷新根本不会发生，
    用例会空跑通过；capture_spy.calls 断言把「确实重新捕获了」钉死。
    """
    source = QWidget()
    qtbot.addWidget(source)
    wb = ExportWorkbenchService.get_instance().open(source)
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    wb._set_zoom_percent(24)
    qapp.processEvents()
    assert wb.ribbon.zoom_percent_button.text() == "24%"

    wb.refresh_requested.emit()  # 与顶栏「刷新」按钮同一条信号
    for _ in range(4):
        qapp.processEvents()

    assert capture_spy.calls == 2, "刷新必须真的重新捕获，否则本例空跑"
    assert wb.ribbon.zoom_percent_button.text() == "24%"
    assert wb.canvas_view.current_percent() == pytest.approx(24.0, abs=0.01)


def test_silent_auto_refresh_keeps_preview_zoom(qapp, qtbot, capture_spy) -> None:
    """源视图仅几何变化（窗口尺寸/轴宽）时的静默自动刷新也不得重置缩放。"""
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.resize(1200, 760)
    wb.show()
    for _ in range(4):
        qapp.processEvents()

    wb._set_zoom_percent(24)
    qapp.processEvents()
    assert wb.ribbon.zoom_percent_button.text() == "24%"

    # 直调私有槽：change hub 的 notify 依赖源绑定状态，测试里不稳定；
    # 这里用真实信号载荷（reasons, structure_matches）模拟「源仅几何变化」。
    service._on_source_changed(("窗口尺寸",), True)
    for _ in range(4):
        qapp.processEvents()

    assert capture_spy.calls == 2, "静默刷新也应重新捕获"
    assert wb.ribbon.zoom_percent_button.text() == "24%"
    assert wb.canvas_view.current_percent() == pytest.approx(24.0, abs=0.01)
