"""C1：当前页可见子图捕获、网格合成与独立 XLink。"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest
from PySide6.QtWidgets import QGraphicsView

from src.core.config import widget_alive
from src.core.export_math import dpi_to_pixels_per_meter, plot_frames_for_layout
from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CanvasSpec,
    CommitStatus,
    ExportAction,
    ExportScope,
    LengthUnit,
    LayoutSnapshot,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.core.export_png import parse_png
from src.ui.export.canvas_view import CanvasView
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.snapshot_scene import SnapshotScene
from src.ui.export.snapshot_service import SnapshotCaptureError, SnapshotService
from src.ui.widgets.plot_container import PlotContainerWidget
from src.ui.widgets.plot_page import PlotPage
from tests.fixtures.data_factory import make_timeseries
from tests.fixtures.waits import flush_deferred_deletes, pump, settle


def _canvas() -> CanvasSpec:
    return CanvasSpec(
        size=Size2D(120.0, 60.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 120.0, 60.0),
        margin_mm=0.0,
        background=BackgroundMode.WHITE,
    )


@pytest.fixture()
def page_source(plot_factory, qtbot, monkeypatch):
    page = PlotPage(
        parent=None,
        title="Demo",
        rows_max=2,
        cols_max=2,
        rows_current=2,
        cols_current=2,
        row_height_factors={0: 25, 1: 100},
    )
    page._built_rows = 2
    page._built_cols = 2
    page.widget._data_version = 7
    page.plot_layout.setRowStretch(0, 1)
    page.plot_layout.setRowStretch(1, 4)
    containers = []
    plot_widgets = []
    x, y = make_timeseries(n=60)
    for index in range(4):
        pw = plot_factory(pd.DataFrame({"speed": y}))
        if index < 3:
            assert pw.add_variable_to_plot("speed", x_values=x, y_values=y)
        pw.page = page
        pw.window()._data_version = 7
        container = PlotContainerWidget(pw)
        row, col = divmod(index, 2)
        page.plot_layout.addWidget(container, row, col)
        page.plot_widgets.append(container)
        containers.append(container)
        plot_widgets.append(pw)
    page.widget.resize(800, 600)
    qtbot.addWidget(page.widget)
    page.widget.show()
    settle()
    page.plot_layout.activate()
    pump(420)
    settle()

    plot_widgets[0].view_box.setXRange(0.0, 100.0, padding=0.0)
    plot_widgets[0].view_box.setYRange(40.0, 60.0, padding=0.0)
    plot_widgets[1].view_box.setXLink(plot_widgets[0].view_box)
    plot_widgets[1].view_box.setXRange(0.0, 100.0, padding=0.0)
    plot_widgets[2].view_box.setXLink(None)
    plot_widgets[2].view_box.setXRange(10.0, 40.0, padding=0.0)
    plot_widgets[2].view_box.setYRange(45.0, 55.0, padding=0.0)
    # 本用例刻意保留独立 XLink，禁用源页后续自愈以免覆盖夹具。
    page.epoch += 1
    page.cancel_pending()
    monkeypatch.setattr(page, "schedule_xlink_sync", lambda *_args, **_kwargs: None)
    settle()

    yield page, containers, plot_widgets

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


def test_capture_page_skips_empty_cell_and_preserves_grid_and_xlink(
    page_source, qtbot
) -> None:
    page, containers, plot_widgets = page_source
    source_links = [pw.view_box.linkedView(0) for pw in plot_widgets]

    snapshot = SnapshotService.capture_page(page, data_version=7)

    assert snapshot.scope is ExportScope.VISIBLE_PAGE
    assert len(snapshot.plots) == 3
    assert snapshot.layout.plot_ids == tuple(
        container.export_plot_id for container in containers[:3]
    )
    assert snapshot.layout.grid_positions == ((0, 0), (0, 1), (1, 0))
    assert snapshot.layout.rows == 2
    assert snapshot.layout.cols == 2
    heights = [
        containers[0].geometry().height(),
        containers[2].geometry().height(),
    ]
    assert snapshot.layout.row_weights == pytest.approx(heights)
    assert heights[1] > heights[0] * 2.0
    assert snapshot.source_signature.view_ranges == tuple(
        (plot.plot_id, *plot.x_range, *plot.y_range) for plot in snapshot.plots
    )

    first, linked, independent = snapshot.plots
    assert not first.x_linked
    assert first.master_plot_id is None
    assert linked.x_linked
    assert linked.master_plot_id == first.plot_id
    assert not independent.x_linked
    assert independent.master_plot_id is None
    assert independent.x_range == (10.0, 40.0)
    assert independent.y_range == (45.0, 55.0)
    assert [pw.view_box.linkedView(0) for pw in plot_widgets] == source_links

    canvas = _canvas()
    frames = plot_frames_for_layout(snapshot.layout, canvas.plot_frame)
    top_height = canvas.plot_frame.height_mm * heights[0] / sum(heights)
    bottom_y = top_height
    assert frames[first.plot_id] == pytest.approx(PlotFrame(0.0, 0.0, 60.0, top_height))
    assert frames[linked.plot_id] == pytest.approx(
        PlotFrame(60.0, 0.0, 60.0, top_height)
    )
    assert frames[independent.plot_id] == pytest.approx(
        PlotFrame(0.0, bottom_y, 60.0, canvas.plot_frame.height_mm - top_height)
    )

    scene = SnapshotScene(snapshot, canvas, plot_frames=frames)
    first_view = scene.plot_items[first.plot_id].getViewBox()
    linked_view = scene.plot_items[linked.plot_id].getViewBox()
    independent_view = scene.plot_items[independent.plot_id].getViewBox()
    assert linked_view.linkedView(0) is first_view
    assert independent_view.linkedView(0) is None
    assert first_view.viewRange()[0] == pytest.approx(first.x_range)
    assert independent_view.viewRange()[0] == pytest.approx(independent.x_range)

    scene_view = QGraphicsView(scene.scene)
    qtbot.addWidget(scene_view)
    scene_view.resize(600, 300)
    scene_view.show()
    settle()

    first_view.setXRange(5.0, 95.0, padding=0.0)
    settle()
    assert linked_view.viewRange()[0] == pytest.approx(first_view.viewRange()[0])
    assert independent_view.viewRange()[0] == pytest.approx((10.0, 40.0))
    assert independent_view.viewRange()[1] == pytest.approx((45.0, 55.0))
    assert plot_widgets[0].view_box.viewRange()[0] == pytest.approx((0.0, 100.0))
    assert [pw.view_box.linkedView(0) for pw in plot_widgets] == source_links


def test_capture_page_excludes_hidden_rows_without_changing_source(page_source) -> None:
    page, containers, plot_widgets = page_source
    page.rows_current = 1

    snapshot = SnapshotService.capture_page(page, data_version=7)

    assert snapshot.layout.plot_ids == tuple(
        container.export_plot_id for container in containers[:2]
    )
    assert snapshot.layout.grid_positions == ((0, 0), (0, 1))
    assert snapshot.layout.rows == 1
    assert snapshot.layout.row_weights == pytest.approx(
        (containers[0].geometry().height(),)
    )
    assert page.rows_current == 1
    assert plot_widgets[2].view_box.linkedView(0) is None


def test_capture_page_preserves_empty_row_and_hidden_column(page_source) -> None:
    page, containers, _plot_widgets = page_source
    for container in containers[:2]:
        page.plot_layout.removeWidget(container)
    page.plot_layout.addWidget(containers[2], 1, 1)
    page.plot_layout.addWidget(containers[0], 1, 0)
    page.rows_current = 2
    page.cols_current = 1

    snapshot = SnapshotService.capture_page(page, data_version=7)

    assert snapshot.layout.plot_ids == (containers[0].export_plot_id,)
    assert snapshot.layout.grid_positions == ((1, 0),)
    frames = plot_frames_for_layout(snapshot.layout, _canvas().plot_frame)
    assert frames[containers[0].export_plot_id].y_mm == pytest.approx(
        _canvas().plot_frame.height_mm
        * snapshot.layout.row_weights[0]
        / sum(snapshot.layout.row_weights)
    )
    assert (page.rows_current, page.cols_current) == (2, 1)


def test_capture_page_sorts_reordered_visible_seats(page_source) -> None:
    page, containers, _plot_widgets = page_source
    page.plot_layout.removeWidget(containers[3])
    for container, row, col in (
        (containers[0], 0, 1),
        (containers[1], 0, 0),
        (containers[2], 1, 1),
    ):
        page.plot_layout.addWidget(container, row, col)

    snapshot = SnapshotService.capture_page(page, data_version=7)

    assert snapshot.layout.plot_ids == tuple(
        containers[index].export_plot_id for index in (1, 0, 2)
    )
    assert snapshot.layout.grid_positions == ((0, 0), (0, 1), (1, 1))


def test_capture_page_drops_self_and_excluded_master_links(page_source) -> None:
    _page, containers, plot_widgets = page_source
    plot_widgets[1].view_box.setXLink(plot_widgets[1].view_box)
    plot_widgets[2].view_box.setXLink(plot_widgets[3].view_box)

    snapshot = SnapshotService.capture_page(_page, data_version=7)

    assert not snapshot.plots[1].x_linked
    assert snapshot.plots[1].master_plot_id is None
    assert not snapshot.plots[2].x_linked
    assert snapshot.plots[2].master_plot_id is None
    SnapshotScene(
        snapshot,
        _canvas(),
        plot_frames=plot_frames_for_layout(snapshot.layout, _canvas().plot_frame),
    )


def test_layout_positions_survive_explicit_replace_and_validate_seats() -> None:
    layout = LayoutSnapshot(
        rows=2,
        cols=2,
        row_weights=(1.0, 2.0),
        plot_ids=("a", "b"),
        grid_positions=((1, 0), (0, 1)),
    )
    assert layout.positions == ((1, 0), (0, 1))
    assert replace(layout, plot_ids=("a",), grid_positions=((1, 0),)).positions == (
        (1, 0),
    )
    assert replace(layout, plot_ids=("a",), grid_positions=()).positions == ((0, 0),)
    with pytest.raises(ValueError, match="格位"):
        replace(layout, plot_ids=("a",))


def test_scope_switch_capture_failure_restores_selection_and_snapshot(
    page_source, monkeypatch
) -> None:
    page, containers, _plot_widgets = page_source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(containers[0], scope=ExportScope.CURRENT_PLOT)
    controller = service.controller
    original = controller.snapshot
    plot_id = next(iter(workbench.canvas_view.scene_model.plot_items))
    workbench.canvas_view.scene_model.plot_items[plot_id].getViewBox().setXRange(
        -5.0, 5.0, padding=0.0
    )
    settle()
    original_ranges = workbench.canvas_view.current_ranges()

    def fail_capture(*_args, **_kwargs):
        raise SnapshotCaptureError("测试捕获失败")

    monkeypatch.setattr(SnapshotService, "capture_page", fail_capture)
    service.change_scope(ExportScope.VISIBLE_PAGE)

    assert controller.snapshot is original
    assert workbench.canvas_panel.scope_label.text() == "当前子图 · 1 子图"
    assert workbench.canvas_view.current_ranges() == original_ranges
    assert "范围切换失败" in workbench.status_bar.currentMessage()
    assert page.rows_current == 2


def test_change_scope_same_current_plot_does_not_recapture(
    page_source, monkeypatch
) -> None:
    _page, containers, _plot_widgets = page_source
    service = ExportWorkbenchService.get_instance()
    service.open(containers[0], scope=ExportScope.CURRENT_PLOT)
    controller = service.controller
    original = controller.snapshot
    calls = []

    def fail_capture(*_args, **_kwargs):
        calls.append(1)
        raise AssertionError("同范围切换不应重新捕获")

    monkeypatch.setattr(SnapshotService, "capture_single", fail_capture)
    service.change_scope(ExportScope.CURRENT_PLOT)

    assert calls == []
    assert controller.snapshot is original


def test_visible_page_is_the_default_scope_and_builds_multi_plot_png(
    page_source, qtbot, tmp_path
) -> None:
    page, containers, _plot_widgets = page_source
    service = ExportWorkbenchService.get_instance()
    workbench = service.open(containers[0])

    controller = service.controller
    assert controller.snapshot.scope is ExportScope.VISIBLE_PAGE
    assert len(controller.snapshot.plots) == 3
    assert "当前页可见子图" in workbench.canvas_panel.scope_label.text()
    assert "3 子图" in workbench.canvas_panel.scope_label.text()
    assert "可见页" in workbench.snapshot_value.text()
    assert len(workbench.canvas_view.scene_model.plot_items) == 3
    assert all(widget_alive(container.plot_widget) for container in containers)

    view = CanvasView(controller.snapshot, _canvas())
    qtbot.addWidget(view)
    view.resize(480, 240)
    view.show()
    view.fit_canvas()
    settle()
    assert not view.grab().isNull()

    workbench.canvas_panel.ratio_check.setChecked(False)
    workbench.canvas_panel.width_spin.setValue(50.8)
    workbench.canvas_panel.height_spin.setValue(25.4)
    target = tmp_path / "Demo.png"
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=150.0,
        target_path=target,
        background=BackgroundMode.WHITE,
    )
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(
        workbench.canvas_spec,
        output,
        view_ranges=workbench.canvas_view.current_ranges(),
    )

    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status is CommitStatus.COMMITTED
    parsed = parse_png(target.read_bytes())
    assert (parsed.width, parsed.height) == (300, 150)
    assert parsed.pixels_per_meter_x == dpi_to_pixels_per_meter(150.0)
    assert parsed.pixels_per_meter_y == dpi_to_pixels_per_meter(150.0)
    assert parsed.phys_unit == 1
    assert not list(tmp_path.glob("*.tmp"))
    assert page.rows_current == 2
