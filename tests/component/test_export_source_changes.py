"""C2：源变化候选、语义签名与陈旧确认。"""

from __future__ import annotations

from types import SimpleNamespace
import threading

import pandas as pd
import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QMessageBox, QTextBrowser

from src.core.export_models import (
    CommitStatus,
    ExportAction,
    ExportScope,
    OutputFormat,
    OutputSpec,
)
from src.core.report_annotation import ReportAnnotation
from src.ui.export import export_worker
from src.ui.export.export_change_hub import ExportChangeHub
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_service import SnapshotCaptureError, SnapshotService
from src.ui.widgets.plot_container import PlotContainerWidget
from src.ui.widgets.plot_page import PlotPage
from tests.fixtures.data_factory import make_timeseries
from tests.fixtures.waits import flush_deferred_deletes, force_delete, pump, settle


@pytest.fixture()
def source(plot_factory, qtbot):
    page = PlotPage(
        parent=None,
        title="Demo",
        rows_max=2,
        cols_max=2,
        rows_current=1,
        cols_current=2,
        row_height_factors={0: 100, 1: 100},
    )
    page._built_rows = 1
    page._built_cols = 2
    page.widget._data_version = 7
    x, y = make_timeseries(n=60)
    widgets = []
    for index in range(2):
        pw = plot_factory(pd.DataFrame({"speed": y, "torque": -y}))
        assert pw.add_variable_to_plot("speed", x_values=x, y_values=y)
        assert pw.add_variable_to_plot("torque", x_values=x, y_values=-y)
        pw.page = page
        pw.window()._data_version = 7
        container = PlotContainerWidget(pw)
        page.plot_layout.addWidget(container, 0, index)
        page.plot_widgets.append(container)
        widgets.append(pw)
    page.widget.resize(800, 500)
    qtbot.addWidget(page.widget)
    page.widget.show()
    settle()
    yield page, page.plot_widgets[0], widgets[0]
    page.widget.close()
    settle()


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


def _wait_for_check():
    pump(180)


def _stop_interaction(page):
    """加载曲线会触发范围变化防抖；先收尾，确保轴宽同步能当次落定。"""
    for container in page.plot_widgets:
        pw = container.plot_widget
        pw._is_interacting = False
        timer = getattr(pw, "_interaction_timer", None)
        if timer is not None:
            timer.stop()


def _add_annotation(workbench):
    controller = workbench.canvas_view.annotation_controller
    annotation = ReportAnnotation.create(
        "rect",
        ((20, 40), (40, 60)),
        plot_id=workbench.canvas_view.snapshot.layout.plot_ids[0],
    )
    controller.history = controller.history.add(annotation)
    controller._sync_items()
    return annotation


def _drop_first_container(page, container):
    """销毁源容器并从页列表摘除，模拟页内布局重建后的旧容器。"""

    container.plot_widget.deleteLater = lambda: None
    force_delete(container)
    if page.plot_widgets and page.plot_widgets[0] is container:
        page.plot_widgets.pop(0)


def test_page_rebuild_keeps_session_refreshable(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    controller = service.controller
    assert controller.snapshot.scope is ExportScope.VISIBLE_PAGE

    first = controller.snapshot
    _drop_first_container(page, container)
    settle()
    _wait_for_check()

    assert controller.snapshot is first
    assert workbench.ribbon.refresh_button.isEnabled()
    assert "已重建" in workbench.status_bar.currentMessage()

    workbench.ribbon.refresh_button.click()
    settle()
    assert controller.snapshot is not first
    assert len(controller.snapshot.plots) == 1
    assert service._source_ref() is page.plot_widgets[0]

    page.plot_widgets[0].plot_widget.view_box.setYRange(-200.0, 200.0, padding=0.0)
    _wait_for_check()
    assert workbench._stale is True


def test_disposed_page_disables_refresh_without_crashing(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    controller = service.controller
    first = controller.snapshot

    page.disposed = True
    _drop_first_container(page, container)
    settle()
    _wait_for_check()

    assert controller.snapshot is first
    assert not workbench.ribbon.refresh_button.isEnabled()
    assert "源子图已关闭" in workbench.status_bar.currentMessage()


def test_page_refresh_confirms_structure_before_pruning(source, monkeypatch):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    controller = service.controller
    annotation = _add_annotation(workbench)
    _drop_first_container(page, container)
    settle()

    answers = iter((QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *_a, **_k: next(answers))
    )

    service.refresh()
    assert "已取消刷新" in workbench.status_bar.currentMessage()
    assert controller.snapshot is not None
    view = workbench.canvas_view
    assert view.annotation_controller.history.items == (annotation,)

    service.refresh()
    settle()
    assert view.annotation_controller.history.items == ()


def test_light_and_full_capture_have_identical_source_signatures(source):
    page, container, pw = source
    full_single = SnapshotService.capture_single(container)
    light_single = SnapshotService.capture_single(container, include_data=False)
    assert (
        full_single.source_signature.semantic_digest
        == light_single.source_signature.semantic_digest
    )
    assert (
        full_single.source_signature.structure_digest
        == light_single.source_signature.structure_digest
    )
    assert full_single.plots[0].curves[0].x_data.size > 0
    assert light_single.plots[0].curves[0].x_data.size == 1
    full_page = SnapshotService.capture_page(page)
    light_page = SnapshotService.capture_page(page, include_data=False)
    assert (
        full_page.source_signature.semantic_digest
        == light_page.source_signature.semantic_digest
    )


def test_light_and_full_cursor_capture_have_identical_source_signatures(source):
    _page, container, pw = source
    pw.apply_cursor_mode("1 anchored cursor", [10.0])
    for label in pw._cursor_item_pool["labels"]:
        label.setVisible(False)
    for circle in pw._cursor_item_pool["circles"]:
        circle.setVisible(False)
    full = SnapshotService.capture_single(container)
    light = SnapshotService.capture_single(container, include_data=False)
    assert (
        full.source_signature.semantic_digest == light.source_signature.semantic_digest
    )


def test_hub_debounces_and_merges_reasons_without_reporting_same_signature(
    source, qtbot, monkeypatch
):
    _page, container, pw = source
    snapshot = SnapshotService.capture_single(container)
    hub = ExportChangeHub()
    hub.bind(container, snapshot)
    events = []
    hub.changed.connect(lambda reasons, matches: events.append((reasons, matches)))
    calls = []
    original = SnapshotService.capture_single

    def counted(*args, **kwargs):
        calls.append(kwargs.get("include_data", True))
        return original(*args, **kwargs)

    monkeypatch.setattr(SnapshotService, "capture_single", staticmethod(counted))
    pw.notify_source_candidate("图例")
    pw.notify_source_candidate("曲线")
    _wait_for_check()
    assert events == []
    assert calls == [False]
    pw.view_box.setXRange(1.0, 20.0, padding=0.0)
    pw.view_box.setYRange(-2.0, 2.0, padding=0.0)
    _wait_for_check()
    assert len(events) == 1
    assert events[0][0] == ("视图范围",)
    assert events[0][1] is True
    hub.unbind()
    hub.deleteLater()


def test_bind_plot_tolerates_destroyed_child():
    """源存活但子控件 C++ 已删除时，绑定不得抛 RuntimeError（P2-05）。"""

    # 用真实 QTextBrowser：document() 是 C++ 调用，C++ 对象删除后会抛
    # RuntimeError；Python 方法替身无法复现该失效路径。
    label = QTextBrowser()
    stub = SimpleNamespace(legend_label=label)
    hub = ExportChangeHub()
    hub._bind_plot(stub)

    shiboken6.delete(label)
    hub._bind_plot(stub)  # 修复前：label.document() 抛 RuntimeError

    hub.unbind()
    hub.deleteLater()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (
            lambda page, pw: (
                setattr(pw.plot_context, "_data_version", 8),
                pw.notify_source_candidate("数据重载"),
            ),
            "数据重载",
        ),
        (
            lambda page, pw: pw._multi_curve_manager.apply_curve_visibility(
                "speed", False
            ),
            "曲线",
        ),
        (
            lambda page, pw: pw._multi_curve_manager.apply_curve_transform(
                "speed", 2.0, 1.0
            ),
            "曲线",
        ),
        (
            lambda page, pw: pw._multi_curve_manager.apply_curve_line_preset(
                "speed", "dash"
            ),
            "曲线",
        ),
        (lambda page, pw: pw.remove_variable_from_plot("torque"), "曲线"),
        (lambda page, pw: pw.view_box.setXRange(2.0, 30.0, padding=0.0), "视图范围"),
        (lambda page, pw: pw.apply_cursor_mode("1 anchored cursor", [10.0]), "游标"),
        (lambda page, pw: pw.add_mark_region(5.0, 15.0), "标记区域"),
        (lambda page, pw: pw.update_legend_label("Demo legend"), "图例"),
        (
            lambda page, pw: (
                pw.plot_item.getAxis("bottom").setLabel("Time (s)"),
                pw.notify_source_candidate("轴标签"),
            ),
            "轴标签",
        ),
        (
            lambda page, pw: (
                setattr(page, "cols_current", 1),
                page._notify_layout_changed(),
            ),
            "页面布局",
        ),
    ],
)
def test_real_source_changes_report_specific_reason(source, change, reason):
    page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    if reason == "页面布局":
        service.change_scope(ExportScope.VISIBLE_PAGE)
    change(page, pw)
    _wait_for_check()
    assert workbench._stale is True
    assert reason in workbench.stale_label.text()
    assert not workbench.ribbon.export_button.isEnabled()
    assert not workbench.ribbon.copy_button.isEnabled()


def test_visible_page_hub_tracks_every_plot_range(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    service.change_scope(ExportScope.VISIBLE_PAGE)
    page.plot_widgets[1].plot_widget.view_box.setYRange(-200.0, 200.0, padding=0.0)
    _wait_for_check()
    assert workbench._stale is True
    assert "视图范围" in workbench.stale_label.text()


def test_refresh_failure_preserves_stale_block(source, monkeypatch):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    pw.view_box.setXRange(3.0, 30.0, padding=0.0)
    _wait_for_check()
    assert workbench._stale

    def fail_refresh(**_kwargs):
        raise SnapshotCaptureError("模拟刷新失败")

    monkeypatch.setattr(service.controller, "refresh", fail_refresh)
    service.refresh()
    assert workbench._stale is True
    assert workbench.stale_bar.isVisible()
    assert not workbench.ribbon.export_button.isEnabled()
    assert not workbench.ribbon.copy_button.isEnabled()


def test_changes_during_structure_confirmation_remain_stale(source, monkeypatch):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    _add_annotation(workbench)
    assert pw.remove_variable_from_plot("torque")

    def confirm_after_change(*_args, **_kwargs):
        pw.view_box.setXRange(8.0, 18.0, padding=0.0)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(confirm_after_change))
    service.refresh()
    _wait_for_check()
    assert workbench._stale is True
    assert "视图范围" in workbench.stale_label.text()
    assert not workbench.ribbon.export_button.isEnabled()


def test_uncapturable_source_marks_old_snapshot_stale(source):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    old_snapshot = service.controller.snapshot
    assert pw.remove_variable_from_plot("speed")
    assert pw.remove_variable_from_plot("torque")
    _wait_for_check()
    assert service.controller.snapshot is old_snapshot
    assert workbench._stale is True
    assert "快照结构" in workbench.stale_label.text()
    assert not workbench.ribbon.export_button.isEnabled()


def test_keep_stale_restores_export_and_retains_old_snapshot_warning(source):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    old_snapshot = service.controller.snapshot
    pw.view_box.setXRange(3.0, 30.0, padding=0.0)
    _wait_for_check()
    service.keep_stale_snapshot()
    assert service.controller.snapshot is old_snapshot
    assert workbench.ribbon.export_button.isEnabled()
    assert workbench.ribbon.copy_button.isEnabled()
    assert workbench.stale_bar.isVisible()
    assert "正在使用旧快照" in workbench.stale_label.text()


def test_refresh_keeps_matching_annotations_and_clears_stale_state(source):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    annotation = _add_annotation(workbench)
    old_snapshot = service.controller.snapshot
    pw.view_box.setXRange(3.0, 30.0, padding=0.0)
    _wait_for_check()
    service.refresh()
    assert service.controller.snapshot is not old_snapshot
    assert workbench.canvas_view.annotation_controller.history.items == (annotation,)
    assert not workbench._stale
    assert not workbench.stale_bar.isVisible()


def test_structure_change_requires_confirmation_and_cancel_preserves_snapshot(
    source, monkeypatch
):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    annotation = _add_annotation(workbench)
    old_snapshot = service.controller.snapshot
    assert pw.remove_variable_from_plot("torque")
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *_a, **_k: QMessageBox.StandardButton.No),
    )
    service.refresh()
    assert service.controller.snapshot is old_snapshot
    assert workbench.canvas_view.annotation_controller.history.items == (annotation,)
    assert "已取消刷新" in workbench.status_bar.currentMessage()


def test_scope_change_prunes_unmatched_annotations_after_confirmation(
    source, monkeypatch
):
    page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    annotation = ReportAnnotation.create(
        "rect", ((20, 40), (40, 60)), plot_id="missing-plot"
    )
    controller = workbench.canvas_view.annotation_controller
    controller.history = controller.history.add(annotation)
    controller._sync_items()
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *_a, **_k: QMessageBox.StandardButton.Yes),
    )
    service.change_scope(ExportScope.VISIBLE_PAGE)
    assert service.controller.snapshot.scope == ExportScope.VISIBLE_PAGE
    assert controller.history.items == ()
    assert page.widget._data_version == 7


def test_source_destroyed_keeps_exportable_snapshot(source):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    snapshot = service.controller.snapshot
    pw.deleteLater = lambda: None
    force_delete(container)
    settle()
    _wait_for_check()
    assert service.controller.snapshot is snapshot
    assert workbench.ribbon.export_button.isEnabled()
    assert not workbench.ribbon.refresh_button.isEnabled()


def test_gui_render_failure_restores_workbench_controls(source, monkeypatch):
    _page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)

    def fail_render(*_args, **_kwargs):
        raise OSError("render failed")

    monkeypatch.setattr(CanvasPainter, "render_png_image", fail_render)
    service._on_copy_requested()

    assert not workbench._export_busy
    assert "复制失败" in workbench.status_bar.currentMessage()
    assert workbench.ribbon.copy_button.isEnabled()
    assert workbench.ribbon.export_button.isEnabled()


def test_stale_task_started_does_not_restore_busy_ui(source):
    _page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    controller = service.controller
    controller.task_started.disconnect(service._on_export_started)
    controller.task_started.connect(lambda _task: controller.cancel())
    controller.task_started.connect(service._on_export_started)

    service._on_copy_requested()

    assert not controller.busy
    assert not workbench._export_busy
    assert workbench.ribbon.copy_button.isEnabled()
    assert workbench.ribbon.export_button.isEnabled()


def test_source_destruction_reason_stays_visible_after_old_snapshot_export(
    source, qtbot, tmp_path, monkeypatch
):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    target = tmp_path / "Demo.png"
    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    finished = []
    service.controller.task_finished.connect(finished.append)
    service.controller.start_export(
        workbench.canvas_spec,
        OutputSpec(
            OutputFormat.PNG,
            ExportAction.FILE,
            dpi=96.0,
            target_path=target,
        ),
    )
    assert entered.wait(2.0)
    pw.deleteLater = lambda: None
    force_delete(container)
    settle()
    release.set()
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=5000)

    assert finished[0][0].status == CommitStatus.COMMITTED
    assert workbench.ribbon.export_button.isEnabled()
    assert not workbench.ribbon.refresh_button.isEnabled()
    assert "源子图已关闭" in workbench.snapshot_value.text()


def test_deferred_change_during_export_is_checked_after_export(source, qtbot):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    service._change_hub.defer_changes()
    workbench.set_export_busy(True)
    pw.view_box.setXRange(4.0, 40.0, padding=0.0)
    workbench.set_export_busy(False)
    service._change_hub.recheck_deferred()
    _wait_for_check()
    assert workbench._stale is True


def test_window_resize_without_annotations_auto_refreshes(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, main_window=page.widget, scope=ExportScope.CURRENT_PLOT)
    old_snapshot = service.controller.snapshot
    old_size = page.widget.size()
    page.widget.resize(old_size.width() + 80, old_size.height() + 60)
    QCoreApplication.sendEvent(page.widget, QResizeEvent(page.widget.size(), old_size))
    pump(180)
    assert service.controller.snapshot is not old_snapshot, workbench.stale_label.text()
    assert service.controller.snapshot.revision == old_snapshot.revision + 1
    assert not workbench._stale


def test_window_resize_with_annotations_requires_choice(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, main_window=page.widget, scope=ExportScope.CURRENT_PLOT)
    _add_annotation(workbench)
    old_snapshot = service.controller.snapshot
    old_size = page.widget.size()
    page.widget.resize(old_size.width() + 80, old_size.height() + 60)
    QCoreApplication.sendEvent(page.widget, QResizeEvent(page.widget.size(), old_size))
    pump(180)
    assert service.controller.snapshot is old_snapshot
    assert workbench._stale
    assert "窗口尺寸" in workbench.stale_label.text()


def test_page_switch_without_semantic_change_does_not_mark_stale(source):
    page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    pw.page = page
    page.rows_current = 1
    page.cols_current = 2
    pw.notify_source_candidate("页面布局")
    pump(180)
    assert not workbench._stale


def test_open_flushes_pending_axis_width_before_capture(source, monkeypatch):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    flushed = []
    original = page.flush_axis_width_sync
    monkeypatch.setattr(
        page,
        "flush_axis_width_sync",
        lambda: flushed.append(True) or original(),
    )
    page.schedule_axis_width_sync(60000)
    assert page._pending_axis_width_sync is True
    _stop_interaction(page)
    service.open(container)
    assert flushed == [True]
    assert page._pending_axis_width_sync is False


def _shrink_axis_width(page):
    """制造一次确定的轴宽落定（当前实测宽远小于 160）。"""
    axis = page.plot_widgets[0].plot_widget.axis_y
    axis.fixedWidth = 160
    _stop_interaction(page)
    page._axis_width_allow_shrink = True
    page._run_axis_width_sync(page.epoch)


def test_axis_width_change_auto_refreshes_without_annotations(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    old_snapshot = service.controller.snapshot
    _shrink_axis_width(page)
    _wait_for_check()
    assert service.controller.snapshot is not old_snapshot
    assert not workbench._stale


def test_axis_width_change_marks_workbench_stale_with_annotations(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    _add_annotation(workbench)
    _shrink_axis_width(page)
    _wait_for_check()
    assert workbench._stale is True
    assert "轴宽" in workbench.stale_label.text()


def test_page_capture_skips_subplot_with_all_curves_hidden(source):
    page, _container, _pw = source
    hidden = page.plot_widgets[1].plot_widget
    hidden._multi_curve_manager.apply_curve_visibility("speed", False)
    hidden._multi_curve_manager.apply_curve_visibility("torque", False)

    snapshot = SnapshotService.capture_page(page, data_version=7)

    assert len(snapshot.plots) == 1
    assert snapshot.layout.rows == 1
    assert snapshot.layout.cols == 2


def test_open_other_source_discards_previous_annotations(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    _add_annotation(workbench)
    assert workbench.canvas_view.annotation_controller.history.items

    service.open(page.plot_widgets[1])

    assert workbench.canvas_view.annotation_controller.history.items == ()


def test_export_busy_disables_canvas_editing(source):
    _page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)

    workbench.set_export_busy(True)
    assert not workbench.canvas_view.isEnabled()

    workbench.set_export_busy(False)
    assert workbench.canvas_view.isEnabled()


def test_repeated_busy_keeps_refresh_available_after_export(source):
    _page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container)
    assert workbench.ribbon.refresh_button.isEnabled()

    # start_export 期间会再次置忙；不能把已禁用的按钮状态记成可用性基线。
    workbench.set_export_busy(True)
    workbench.set_export_busy(True)
    workbench.set_export_busy(False)

    assert workbench.ribbon.refresh_button.isEnabled()


def test_current_plot_scope_ignores_sibling_changes(source):
    page, container, _pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    page.plot_widgets[1].plot_widget.view_box.setYRange(-200.0, 200.0, padding=0.0)
    _wait_for_check()
    assert workbench._stale is False


def test_hiding_cursor_marks_snapshot_stale(source):
    _page, container, pw = source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(container, scope=ExportScope.CURRENT_PLOT)
    pw._cursor_manager.toggle_cursor(True)
    _wait_for_check()
    service.refresh()

    pw._cursor_manager.toggle_cursor(False)
    _wait_for_check()

    assert workbench._stale is True
    assert "游标" in workbench.stale_label.text()
