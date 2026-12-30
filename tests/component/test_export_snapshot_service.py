"""真实 PlotContainerWidget → 不可变导出快照（offscreen）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush, QColor, QFont, QImage, QLinearGradient, QPainter, QPen,
    QTextCursor, QTextDocument,
)
from PySide6.QtWidgets import QGraphicsItem, QGraphicsTextItem, QTextBrowser

from src.core.export_math import MM_PER_INCH
from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CanvasLayoutMode,
    CanvasSpec,
    CaptureReason,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene, _physical_html
from src.ui.export.snapshot_service import SnapshotCaptureError, SnapshotService
from src.ui.widgets.plot_container import PlotContainerWidget
from src.ui.widgets.plot_ui_manager import CURSOR_LINE_COLOR
from tests.fixtures.data_factory import make_timeseries
from tests.fixtures.waits import settle


@pytest.fixture()
def source_container(plot_factory):
    x, y = make_timeseries(n=40)
    pw = plot_factory(pd.DataFrame({"speed": y}))
    pw.units["speed"] = "km/h"
    assert pw.add_variable_to_plot("speed", x_values=x, y_values=y)
    container = PlotContainerWidget(pw)
    container.resize(800, 600)
    container._data_version = 7
    container.show()
    settle()
    yield container, pw, x, y
    container.close()
    settle()


def test_capture_copies_display_arrays_and_view_state(source_container) -> None:
    _container, pw, _x, y = source_container
    pw.view_box.setXRange(10.0, 30.0, padding=0.0)
    assert pw.curves["speed"].curve.opts["connect"] == "auto"
    snapshot = SnapshotService.capture_single(
        _container, data_version=7, capture_reason=CaptureReason.MANUAL_REFRESH
    )
    expected_x, expected_y = pw.curves["speed"].curve.getData()
    expected_x = expected_x.copy()
    expected_y = expected_y.copy()

    curve = snapshot.plots[0].curves[0]
    assert curve.var_name == "speed"
    assert curve.unit == "km/h"
    assert curve.display_name == "speed (km/h)"
    assert curve.curve_id == f"{snapshot.plots[0].plot_id}::speed"
    assert curve.connect == "all"
    assert snapshot.plots[0].x_range == (10.0, 30.0)
    assert snapshot.source_signature.data_version == 7
    assert snapshot.capture_reason is CaptureReason.MANUAL_REFRESH
    assert not curve.x_data.flags.writeable
    assert not curve.y_data.flags.writeable

    pw.curves["speed"].y_data[:] = -999.0
    pw.view_box.setXRange(0.0, 100.0, padding=0.0)
    assert not np.all(curve.y_data == -999.0)
    np.testing.assert_allclose(curve.x_data, expected_x)
    np.testing.assert_allclose(curve.y_data, expected_y)
    assert len(curve.y_data) < len(y)


def test_capture_uses_actual_curve_style_and_axis_orientation(source_container) -> None:
    container, pw, _x, _y = source_container
    info = pw.curves["speed"]
    info.display_name = "车速"
    info.curve.setPen(pg.mkPen("#123456", width=3, style=Qt.PenStyle.DashDotLine))
    info.curve.setSymbol("s")
    info.curve.setSymbolSize(9)
    info.curve.setData(info.x_data, info.y_data, stepMode="left")
    pw.view_box.invertX(True)
    pw.view_box.invertY(True)
    settle()

    snapshot = SnapshotService.capture_single(container)
    plot = snapshot.plots[0]
    curve = plot.curves[0]

    assert curve.display_name == "车速"
    assert curve.color == "#FF123456"
    assert curve.line_width == 3.0
    assert curve.line_style == "dash_dot"
    assert curve.symbol == "s"
    assert curve.symbol_size == 9.0
    assert curve.step_mode == "left"
    assert plot.axis.x_inverted is True
    assert plot.axis.y_inverted is True
    assert plot.axis.y_auto_si_prefix is False
    assert plot.x_range[0] < plot.x_range[1]
    assert plot.y_range[0] < plot.y_range[1]
    assert plot.legend.entries[0].label == "车速"


@pytest.mark.parametrize("px_mode", [True, False])
def test_capture_preserves_curve_px_mode_and_custom_dash(
    source_container, px_mode
) -> None:
    container, pw, x, y = source_container
    pen = pg.mkPen("#123456", width=2.0)
    symbol_pen = pg.mkPen("#654321", width=1.0)
    symbol_pen.setCosmetic(px_mode)
    pen.setDashPattern([1.0, 2.0, 3.0, 4.0])
    pw.curves["speed"].curve.setData(
        x,
        y,
        pen=pen,
        symbol="o",
        symbolSize=8.0,
        symbolPen=symbol_pen,
        pxMode=px_mode,
    )
    settle()

    curve = SnapshotService.capture_single(container).plots[0].curves[0]
    assert curve.px_mode is px_mode
    assert curve.dash_pattern == (1.0, 2.0, 3.0, 4.0)


def test_capture_reads_visible_cursors_and_mark_region_without_mutation(
    source_container,
) -> None:
    container, pw, _x, _y = source_container
    pw.vline.setValue(25.0)
    pw.vline.setVisible(True)
    pw.vline2.setValue(60.0)
    pw.vline2.setVisible(True)
    pw._mark_region_manager.add_mark_region(20.0, 35.0)
    region = pw.mark_region
    region.show()
    settle()

    snapshot = SnapshotService.capture_single(container)
    plot = snapshot.plots[0]

    assert [cursor.x_value for cursor in plot.cursors] == [25.0, 60.0]
    assert all(cursor.visible for cursor in plot.cursors)
    assert all(cursor.line_style == "dash" for cursor in plot.cursors)
    assert all(
        QColor(cursor.color).name().upper() == CURSOR_LINE_COLOR
        for cursor in plot.cursors
    )
    assert plot.regions[0].x_min == 20.0
    assert plot.regions[0].x_max == 35.0
    assert plot.regions[0].alpha > 0.0


def test_capture_does_not_retain_source_graphics_items(source_container) -> None:
    container, _pw, _x, _y = source_container
    snapshot = SnapshotService.capture_single(container)

    def assert_plain(value) -> None:
        assert not isinstance(value, QGraphicsItem)
        if isinstance(value, (tuple, list)):
            for child in value:
                assert_plain(child)
        elif hasattr(value, "__dataclass_fields__"):
            for name in value.__dataclass_fields__:
                assert_plain(getattr(value, name))

    assert_plain(snapshot)


def test_capture_rejects_loading_source_and_preserves_reason(source_container) -> None:
    container, _pw, _x, _y = source_container
    container.window()._reload_in_progress = True
    try:
        with pytest.raises(SnapshotCaptureError, match="重载"):
            SnapshotService.capture_single(container)
    finally:
        container.window()._reload_in_progress = False


def test_capture_rejects_worker_thread(source_container) -> None:
    container, _pw, _x, _y = source_container
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(SnapshotService.capture_single, container)
        with pytest.raises(RuntimeError, match="GUI 线程"):
            future.result()


def test_capture_rejects_when_all_curves_are_hidden(source_container) -> None:
    container, pw, _x, _y = source_container
    info = pw.curves["speed"]
    info.visible = False
    info.curve.setVisible(False)

    with pytest.raises(SnapshotCaptureError, match="可见曲线"):
        SnapshotService.capture_single(container)


def test_capture_ids_are_stable_and_container_scoped(
    source_container, plot_factory
) -> None:
    container, _pw, _x, y = source_container
    first = SnapshotService.capture_single(container)
    second = SnapshotService.capture_single(container)
    other_pw = plot_factory(pd.DataFrame({"speed": y}))
    assert other_pw.add_variable_to_plot("speed", x_values=_x, y_values=y)
    other = PlotContainerWidget(other_pw)
    other.resize(400, 300)
    other._data_version = 7
    try:
        other_snapshot = SnapshotService.capture_single(other)
    finally:
        # plot_factory 负责销毁 plot_widget；先移出容器，避免局部包装器
        # 被回收时连带删除 C++ 子控件，造成 fixture 重复销毁。
        other_pw.setParent(None)
        other.close()
        settle()

    assert first.plots[0].plot_id == second.plots[0].plot_id
    assert first.plots[0].curves[0].curve_id == second.plots[0].curves[0].curve_id
    assert first.plots[0].plot_id != other_snapshot.plots[0].plot_id
    assert (
        first.plots[0].curves[0].curve_id != other_snapshot.plots[0].curves[0].curve_id
    )


@pytest.mark.parametrize("x_log,y_log", [(True, False), (False, True), (True, True)])
def test_capture_uses_post_map_log_display_arrays(
    source_container, x_log, y_log
) -> None:
    _container, pw, x, y = source_container
    pw.plot_item.setLogMode(x_log, y_log)
    settle()
    source_x, source_y = pw.curves["speed"].curve.getData()
    expected_x = source_x.copy()
    expected_y = source_y.copy()

    snapshot = SnapshotService.capture_single(_container)
    curve = snapshot.plots[0].curves[0]

    assert snapshot.plots[0].axis.x_log is x_log
    assert snapshot.plots[0].axis.y_log is y_log
    np.testing.assert_allclose(curve.x_data, expected_x)
    np.testing.assert_allclose(curve.y_data, expected_y)
    if x_log:
        expected_log_x = np.full_like(x, np.nan, dtype=float)
        positive = x > 0.0
        expected_log_x[positive] = np.log10(x[positive])
        np.testing.assert_allclose(curve.x_data, expected_log_x)
    if y_log:
        np.testing.assert_allclose(curve.y_data, np.log10(y))


def test_capture_keeps_downsampled_visible_result(source_container) -> None:
    container, pw, _x, _y = source_container
    pw.curves["speed"].curve.setDownsampling(ds=True, auto=True, method="peak")
    pw.view_box.setXRange(10.0, 30.0, padding=0.0)
    settle()
    expected_x, expected_y = pw.curves["speed"].curve.getData()
    expected_x = expected_x.copy()
    expected_y = expected_y.copy()

    snapshot = SnapshotService.capture_single(container)
    curve = snapshot.plots[0].curves[0]

    assert len(curve.x_data) == len(expected_x)
    assert len(curve.y_data) == len(expected_y)
    np.testing.assert_array_equal(curve.x_data, expected_x)
    np.testing.assert_array_equal(curve.y_data, expected_y)


@pytest.mark.parametrize("step_mode", ["left", "right"])
def test_capture_preserves_step_mode(source_container, step_mode) -> None:
    container, pw, x, y = source_container
    info = pw.curves["speed"]
    info.curve.setData(x, y, connect="finite", stepMode=step_mode)
    settle()

    snapshot = SnapshotService.capture_single(container)
    curve = snapshot.plots[0].curves[0]

    assert curve.step_mode == step_mode
    assert curve.connect == "finite"


def test_capture_preserves_hidden_legend_entries_and_wrap(source_container) -> None:
    container, pw, x, y = source_container
    assert pw.add_variable_to_plot("rpm", x_values=x, y_values=y * 2.0)
    hidden = pw.curves["rpm"]
    hidden.visible = False
    hidden.curve.setVisible(False)
    pw.update_legend_label()
    settle()

    snapshot = SnapshotService.capture_single(container)
    legend = snapshot.plots[0].legend

    assert [entry.label for entry in legend.entries] == ["speed (km/h)", "rpm"]
    assert [entry.visible for entry in legend.entries] == [True, False]
    assert legend.wrap_width_px > 0.0
    assert legend.line_height_px > 0.0
    assert legend.text_alignment in {"left", "center", "right"}


def test_capture_reads_both_cursor_labels_without_creating_items(
    source_container,
) -> None:
    container, pw, x, y = source_container
    assert pw.add_variable_to_plot("rpm", x_values=x, y_values=y * 2.0)
    pw.vline.setValue(25.0)
    pw.vline.setVisible(True)
    pw.vline2.setValue(60.0)
    pw.vline2.setVisible(True)
    manager = pw._cursor_manager
    manager._is_interacting = False
    manager.show_values_only = False
    pw.plot_context.cursor_mode = "2 anchored cursor"
    # 可见性信号可能刚触发过一次节流更新；显式绕过时间节流，
    # 确保本测试验证的是完整双游标布局而非上一帧的残留。
    manager.pw._last_cursor_update_time = 0.0
    manager._update_multi_curve_cursor_label()
    settle()
    before = tuple(tuple(pool) for pool in pw._cursor_item_pool.values())

    snapshot = SnapshotService.capture_single(container)
    cursors = snapshot.plots[0].cursors

    assert [cursor.slot for cursor in cursors] == ["vline", "vline2"]
    for cursor in cursors:
        assert cursor.x_label
        assert {label.curve_id for label in cursor.labels} == {
            curve.curve_id for curve in snapshot.plots[0].curves
        }
        assert all(label.text for label in cursor.labels)
        assert {point.curve_id for point in cursor.points} == {
            curve.curve_id for curve in snapshot.plots[0].curves
        }
        assert {leader.curve_id for leader in cursor.leaders} == {
            curve.curve_id for curve in snapshot.plots[0].curves
        }
        assert all(point.px_mode and point.size_px == 8.0 for point in cursor.points)
        assert all(len(leader.points) >= 2 for leader in cursor.leaders)
        assert all(label.style.border.width_px == 1.5 for label in cursor.labels)
        assert all(label.style.fill.style == "gradient" for label in cursor.labels)
        assert cursor.x_label_item is not None
        assert cursor.x_label_item.space == "viewbox"
        assert cursor.x_label_item.style.anchor == (0.5, 0.0)
    after = tuple(tuple(pool) for pool in pw._cursor_item_pool.values())
    assert [len(pool) for pool in before] == [len(pool) for pool in after]


def test_captured_x_label_rebuilds_on_cursor_line_at_large_text_scale(
    source_container,
) -> None:
    """捕获→重建端到端：字号 130% 下 x 值标签仍与游标线共线并贴住轴底。"""

    container, pw, _x, _y = source_container
    pw.vline.setValue(25.0)
    pw.vline.setVisible(True)
    manager = pw._cursor_manager
    manager._is_interacting = False
    manager.show_values_only = True
    pw._last_cursor_update_time = 0.0
    manager._update_multi_curve_cursor_label()
    settle()

    snapshot = SnapshotService.capture_single(container)
    cursor = snapshot.plots[0].cursors[0]
    assert cursor.x_label_item is not None
    assert cursor.x_label_item.space == "viewbox"
    canvas = CanvasSpec(
        size=Size2D(200.0, 150.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 200.0, 150.0),
        layout_mode=CanvasLayoutMode.CONTAIN,
        scale_styles=True,
        text_scale=1.3,
    )
    scene = SnapshotScene(
        snapshot, canvas, include_elements=frozenset({"axes", "cursors"})
    )
    plot_id = snapshot.plots[0].plot_id
    view = scene.plot_items[plot_id].getViewBox()
    view_rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))
    line = scene.cursor_items[(plot_id, cursor.slot)]["line"][0]
    cursor_pt = view.mapViewToScene(QPointF(float(line.value()), 0.0))
    text = scene.cursor_x_items[(plot_id, cursor.slot)]

    assert text.pos().x() == pytest.approx(cursor_pt.x(), abs=1e-6)
    assert abs(text.pos().y() - view_rect.bottom()) < 0.2


def test_capture_excludes_unstable_tick_font_and_restores_integer_overlap(
    source_container,
) -> None:
    container, pw, _x, _y = source_container
    axis = pw.plot_item.getAxis("bottom")
    axis.setTickFont(QFont("Demo", 13))
    axis.style["hideOverlappingLabels"] = 7
    settle()

    first = SnapshotService.capture_single(container)
    axis.setTickFont(QFont("Demo", 13))
    settle()
    second = SnapshotService.capture_single(container)
    style = first.plots[0].axis.bottom

    assert style.font_size_pt == 13.0
    assert all(key != "tickFont" for key, _raw in style.label_style)
    assert ("hideOverlappingLabels", "7") in style.label_style
    assert first.content_fingerprint == second.content_fingerprint

    canvas = CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(120.0, 90.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 120.0, 90.0),
    )
    scene = SnapshotScene(first, canvas)
    assert (
        scene.plot_items[first.plots[0].plot_id]
        .getAxis("bottom")
        .style["hideOverlappingLabels"]
        == 7
    )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_capture_rejects_visible_curve_without_finite_coordinate_pairs(
    source_container, invalid
) -> None:
    container, pw, x, _y = source_container
    pw.curves["speed"].curve.setData(x, np.full(len(x), invalid))
    settle()

    with pytest.raises(SnapshotCaptureError, match="有限坐标"):
        SnapshotService.capture_single(container)

    y = np.full(len(x), invalid)
    y[0] = 1.0
    pw.curves["speed"].curve.setData(x, y)
    settle()
    assert SnapshotService.capture_single(container).plots[0].curves


@pytest.mark.parametrize(
    "visible_lines,expected_slots",
    [
        ((True, False), ("vline",)),
        ((False, True), ("vline2",)),
        ((True, True), ("vline", "vline2")),
    ],
)
def test_capture_keeps_x_label_slot_when_primary_cursor_is_hidden(
    source_container, visible_lines, expected_slots
) -> None:
    container, pw, _x, _y = source_container
    manager = pw._cursor_manager
    manager.show_values_only = True
    manager.pinned_x_values = []
    pw.plot_context.cursor_mode = "2 anchored cursor"
    for line, value, visible in zip(
        (pw.vline, pw.vline2), (25.0, 60.0), visible_lines, strict=True
    ):
        line.setValue(value)
        line.setVisible(visible)
    manager._show_x_position_only()
    settle()

    snapshot = SnapshotService.capture_single(container)
    cursors = snapshot.plots[0].cursors
    expected_ids = tuple(
        index
        for index, name in enumerate(("vline", "vline2"))
        if name in expected_slots
    )
    visible_x_labels = [
        item
        for item in pw._cursor_item_pool["x_labels"]
        if item.isVisible() and item.toPlainText()
    ]

    assert tuple(cursor.slot for cursor in cursors) == expected_slots
    assert all(cursor.x_label and cursor.x_label_item for cursor in cursors)
    assert tuple(item._export_cursor_id for item in visible_x_labels) == expected_ids


def test_capture_preserves_argb_no_pen_and_symbol_styles(source_container) -> None:
    container, pw, x, y = source_container
    info = pw.curves["speed"]
    gradient = QLinearGradient(QPointF(0.0, 0.0), QPointF(8.0, 0.0))
    gradient.setColorAt(0.0, QColor(10, 20, 30, 40))
    gradient.setColorAt(1.0, QColor(50, 60, 70, 80))
    line_pen = QPen(QColor(18, 52, 86, 96), 2.5)
    line_pen.setCosmetic(True)
    symbol_pen = QPen(QColor(1, 2, 3, 200), 1.25)
    symbol_pen.setCosmetic(True)
    info.curve.setData(
        x,
        y,
        pen=line_pen,
        symbol="s",
        symbolSize=7,
        symbolPen=symbol_pen,
        symbolBrush=QBrush(gradient),
    )

    captured = SnapshotService.capture_single(container).plots[0].curves[0]
    assert captured.color == "#60123456"
    assert captured.line_width == 2.5
    assert captured.symbol_pen.color == "#C8010203"
    assert captured.symbol_pen.width_px == 1.25
    assert captured.symbol_brush.style == "gradient"
    assert captured.symbol_brush.gradient_start_px == (0.0, 0.0)
    assert captured.symbol_brush.gradient_end_px == (8.0, 0.0)
    assert captured.symbol_brush.gradient_stops[-1][1] == "#50323C46"

    info.curve.setPen(QPen(Qt.PenStyle.NoPen))
    captured = SnapshotService.capture_single(container).plots[0].curves[0]
    assert captured.has_pen is False
    assert captured.line_style == "none"


@pytest.mark.parametrize(
    ("symbol_pen", "symbol_brush", "expected_pen", "expected_brush"),
    [
        ((200, 200, 200), (50, 50, 150), "#FFC8C8C8", "#FF323296"),
        ((1, 2, 3, 200), (4, 5, 6, 100), "#C8010203", "#64040506"),
    ],
)
def test_capture_normalizes_color_tuple_symbol_styles(
    source_container, symbol_pen, symbol_brush, expected_pen, expected_brush
) -> None:
    container, pw, _x, _y = source_container
    item = pw.curves["speed"].curve
    item.scatter.opts["pen"] = symbol_pen
    item.scatter.opts["brush"] = symbol_brush
    item.opts["symbolPen"] = (255, 0, 0)
    item.opts["symbolBrush"] = (0, 255, 0)

    captured = SnapshotService.capture_single(container).plots[0].curves[0]
    assert captured.symbol_pen.color == expected_pen
    assert captured.symbol_pen.width_px == 1.0
    assert captured.symbol_pen.visible is True
    assert captured.symbol_brush.color == expected_brush


def test_capture_preserves_all_four_axis_styles_and_region_pen(
    source_container,
) -> None:
    container, pw, _x, _y = source_container
    for index, name in enumerate(("bottom", "left", "top", "right")):
        axis = pw.plot_item.getAxis(name)
        axis.setStyle(showValues=True, tickLength=index + 2)
        axis.setPen(QColor(20 + index, 40 + index, 60 + index, 200))
        axis.setTextPen(QColor(80 + index, 100 + index, 120 + index, 210))
        axis.setTickPen(QColor(140 + index, 160 + index, 180 + index, 220))
    pw._mark_region_manager.add_mark_region(20.0, 35.0)
    pw.mark_region.lines[0].setPen(QColor(10, 120, 230, 180), width=2.25)
    settle()

    plot = SnapshotService.capture_single(container).plots[0]
    for index, name in enumerate(("bottom", "left", "top", "right")):
        style = getattr(plot.axis, name)
        assert style.visible is True
        assert style.show_values is True
        assert style.tick_length_px == float(index + 2)
        assert style.pen.color == f"#C8{20 + index:02X}{40 + index:02X}{60 + index:02X}"
        assert (
            style.text_pen.color
            == f"#D2{80 + index:02X}{100 + index:02X}{120 + index:02X}"
        )
        assert (
            style.tick_pen.color
            == f"#DC{140 + index:02X}{160 + index:02X}{180 + index:02X}"
        )
        assert style.width_ratio is not None
        assert style.height_ratio is not None
        # 拉伸态依赖源轴绝对像素；四轴都必须记录（隐藏轴可为 0）。
        assert style.source_width_px is not None
        assert style.source_height_px is not None
        assert style.source_width_px >= 0.0
        assert style.source_height_px >= 0.0
    assert plot.regions[0].pen.color == "#B40A78E6"
    assert plot.regions[0].pen.width_px == 2.25


def test_capture_preserves_source_legend_html_and_geometry(source_container) -> None:
    container, pw, _x, _y = source_container
    settle()
    snapshot = SnapshotService.capture_single(container)
    legend = snapshot.plots[0].legend

    assert legend.html == pw.legend_label.toHtml()
    assert "speed" in legend.html
    assert 0.0 <= legend.rect_normalized[0] < 1.0
    assert 0.0 <= legend.rect_normalized[1] < 1.0
    assert legend.rect_normalized[2] > 0.0
    assert legend.rect_normalized[3] > 0.0
    assert snapshot.plots[0].plot_rect_normalized[1] >= legend.rect_normalized[3]
    assert legend.document_margin_px >= 0.0
    assert legend.font_weight >= 400

    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        include_elements=frozenset({"legend"}),
    )
    canvas = CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(120.0, 90.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 120.0, 90.0),
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    rendered_text = next(
        item
        for item in scene.items()
        if isinstance(item, QGraphicsTextItem) and "speed" in item.toPlainText()
    )
    rendered_font = rendered_text.document().firstBlock().charFormat().font()
    expected_css_pt = legend.font_size_pt * MM_PER_INCH / 96.0
    assert rendered_font.pointSizeF() == pytest.approx(expected_css_pt)
    assert legend.wrap_width_ratio > 0.0
    assert rendered_text.textWidth() == pytest.approx(120.0 * legend.wrap_width_ratio)
    unconverted = QGraphicsTextItem()
    unconverted.setFont(rendered_text.font())
    unconverted.setHtml(legend.html)
    # 文本宽度由源图例布局固定，且文档含块级边距；高度与字符格式
    # 才是 CSS 字号换算是否正确的独立证据。
    assert (
        rendered_text.boundingRect().height()
        < unconverted.boundingRect().height() / 2.0
    )


def test_legend_square_family_survives_tohtml_and_physical(qapp) -> None:
    """图例色块 family 经 toHtml → _physical_html → QTextDocument 仍保留。

    评审 Major 1：真实捕获取 legend_label.toHtml()，导出只重写 font-size；
    这里在无 Segoe UI Symbol 的 macOS 上也能验证字符串与 charFormat 往返。
    """
    html = (
        "<a href='color:///x' style='color:#1658DB;'>"
        "<span style='font-family:\"Segoe UI Symbol\"; font-weight: bold;'>■</span>"
        "</a>&nbsp;speed"
    )
    browser = QTextBrowser()
    browser.setFont(QFont("Tahoma", 9))
    browser.setHtml(html)
    serialized = browser.toHtml()
    assert "Segoe UI Symbol" in serialized

    physical = _physical_html(serialized, px_to_mm=1.0)
    assert "Segoe UI Symbol" in physical
    converted = _physical_html(
        '<span style=\'font-size:12px\'>x</span>', px_to_mm=1.0
    )
    assert "9pt" in converted and "12px" not in converted

    doc = QTextDocument()
    doc.setHtml(physical)
    cursor = QTextCursor(doc)
    cursor.movePosition(QTextCursor.MoveOperation.Start)
    cursor.movePosition(
        QTextCursor.MoveOperation.NextCharacter,
        QTextCursor.MoveMode.KeepAnchor,
    )
    assert "Segoe UI Symbol" in cursor.charFormat().fontFamilies()


def test_capture_normalizes_plot_and_legend_in_scene_coordinates(
    source_container,
) -> None:
    """版框与图例按控件自身场景矩形归一化，不能重复叠加自身 pos。"""

    container, pw, _x, _y = source_container
    settle()
    snapshot = SnapshotService.capture_single(container)
    plot = snapshot.plots[0]

    layout_rect = pw.plot_item.sceneBoundingRect()
    legend_rect = pw._legend_proxy.sceneBoundingRect()
    # 内容框 = PlotItem ∪ 图例 ∪ 源 PlotWidget 自身矩形（含右 10px/下 5px 内边距）。
    content = layout_rect.united(legend_rect).united(pw.ci.sceneBoundingRect())
    assert plot.plot_rect_normalized == pytest.approx(
        (
            (layout_rect.left() - content.left()) / content.width(),
            (layout_rect.top() - content.top()) / content.height(),
            layout_rect.width() / content.width(),
            layout_rect.height() / content.height(),
        )
    )
    # 右侧/底部留白来自源 PlotWidget 的内边距，不能为 0。
    assert content.right() > layout_rect.right()
    assert content.bottom() > layout_rect.bottom()
    assert plot.legend.rect_normalized[0] == pytest.approx(
        (legend_rect.left() - content.left()) / content.width()
    )
    # 图例左缘应对齐 ViewBox 左缘（即左轴内缘）。
    assert legend_rect.left() == pytest.approx(
        pw.view_box.sceneBoundingRect().left(), abs=1.0
    )


def test_capture_preserves_long_legend_wrap_and_scroll_slot(source_container) -> None:
    container, pw, _x, _y = source_container
    html = "".join(
        f'<p style="margin:0">speed row {index} alpha beta gamma delta</p>'
        for index in range(40)
    )
    pw.legend_label.setHtml(html)
    pw._plot_ui_manager.update_legend_height()
    settle()
    scrollbar = pw.legend_label.verticalScrollBar()
    assert scrollbar.maximum() > 0
    scrollbar.setValue(scrollbar.maximum() // 2)
    settle()

    snapshot = SnapshotService.capture_single(container)
    legend = snapshot.plots[0].legend
    assert legend.wrap_width_px == pytest.approx(pw.legend_label.document().textWidth())
    assert legend.wrap_width_px < pw._legend_proxy.geometry().width()
    layout_rect = pw.plot_item.sceneBoundingRect()
    legend_rect = pw._legend_proxy.sceneBoundingRect()
    content_width = (
        layout_rect.united(legend_rect)
        .united(pw.ci.sceneBoundingRect())
        .width()
    )
    assert legend.wrap_width_ratio == pytest.approx(
        legend.wrap_width_px / content_width
    )
    assert legend.scroll_value_px == pytest.approx(float(scrollbar.value()))

    canvas = CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(120.0, 90.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 120.0, 90.0),
    )
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        include_elements=frozenset({"legend"}),
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=output.include_elements)
    text = next(
        item
        for item in scene.items()
        if isinstance(item, QGraphicsTextItem) and "speed row" in item.toPlainText()
    )
    assert text.textWidth() == pytest.approx(120.0 * legend.wrap_width_ratio)
    assert text.pos().y() == pytest.approx(
        -legend.rect_normalized[3] * 90.0 * legend.scroll_value_ratio
    )


def test_source_and_export_pixels_preserve_key_visual_roles(
    source_container, request
) -> None:
    container, pw, x, y = source_container
    assert pw.add_variable_to_plot("rpm", x_values=x, y_values=y * 2.0)
    pw.curves["speed"].curve.setPen(pg.mkPen("#1658DB", width=2.0))
    pw.curves["rpm"].curve.setPen(pg.mkPen("#C62828", width=2.0))
    pw.vline.setValue(25.0)
    pw.vline.setVisible(True)
    pw._mark_region_manager.add_mark_region(20.0, 35.0)
    pw.update_legend_label()
    settle()
    snapshot = SnapshotService.capture_single(container)
    canvas = CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(120.0, 90.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 120.0, 90.0),
        background=BackgroundMode.TRANSPARENT,
    )
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=600.0 / 90.0 * 25.4,
        background=BackgroundMode.TRANSPARENT,
    )
    exported_scene = SnapshotScene(snapshot, canvas)
    request.addfinalizer(exported_scene.scene.clear)
    exported = CanvasPainter(exported_scene, canvas, output)
    export_image = exported.render_png_image()
    source_image = QImage(800, 600, QImage.Format.Format_ARGB32)
    source_image.fill(Qt.GlobalColor.transparent)
    source_rect = pw.plot_item.sceneBoundingRect()
    painter = QPainter(source_image)
    try:
        pw.plot_item.scene().render(
            painter,
            source_rect,
            QRectF(0.0, 0.0, 800.0, 600.0),
        )
    finally:
        painter.end()

    def color_count(image: QImage, rgb: tuple[int, int, int]) -> int:
        return sum(
            image.pixelColor(px, py).alpha() > 0
            and abs(image.pixelColor(px, py).red() - rgb[0]) <= 3
            and abs(image.pixelColor(px, py).green() - rgb[1]) <= 3
            and abs(image.pixelColor(px, py).blue() - rgb[2]) <= 3
            for py in range(image.height())
            for px in range(image.width())
        )

    plot_snapshot = snapshot.plots[0]
    plot_item = next(iter(exported.scene.plot_items.values()))
    plot_x, plot_y, plot_width, plot_height = plot_snapshot.plot_rect_normalized
    assert plot_y > 0.0  # 为源图例在绘图区上方的外溢内容预留空间
    assert plot_item.geometry() == QRectF(
        plot_x * 120.0,
        plot_y * 90.0,
        plot_width * 120.0,
        plot_height * 90.0,
    )
    assert plot_item.getAxis("bottom").style["tickLength"] < 0.0
    region_color = QColor(plot_snapshot.regions[0].color)
    for role, rgb in {
        "curve": (22, 88, 219),
        "cursor-and-second-curve": (198, 40, 40),
        "region": (region_color.red(), region_color.green(), region_color.blue()),
    }.items():
        source_count = color_count(source_image, rgb)
        export_count = color_count(export_image, rgb)
        assert source_count > 0, role
        assert export_count > 0, role
        assert 0.05 <= export_count / source_count <= 20.0, role

    # 黑色轴线在非整数设备缩放下可能全程处于抗锯齿中间值；单独渲染
    # axes 层并检查深色可见像素，避免标题/图例黑字冒充轴线证据。
    axes_output = replace(output, include_elements=frozenset({"axes"}))
    axes_scene = SnapshotScene(
        snapshot, canvas, include_elements=axes_output.include_elements
    )
    request.addfinalizer(axes_scene.scene.clear)
    axes_image = CanvasPainter(axes_scene, canvas, axes_output).render_png_image()
    visible_axis_pixels = sum(
        axes_image.pixelColor(px, py).alpha() > 0
        for py in range(axes_image.height())
        for px in range(axes_image.width())
    )
    assert visible_axis_pixels > 0, "真实捕获快照的 axes-only 输出必须可见"
    assert any(
        (color := axes_image.pixelColor(px, py)).alpha() > 20
        and max(color.red(), color.green(), color.blue()) < 64
        for py in range(axes_image.height())
        for px in range(axes_image.width())
    ), "axes-only 输出必须包含深色轴线或刻度文字"


def test_capture_legend_bottom_padding(source_container) -> None:
    container, _pw, _x, _y = source_container
    snapshot = SnapshotService.capture_single(container)
    legend = snapshot.plots[0].legend

    assert legend.bottom_padding_px == pytest.approx(4.0, abs=1.5)
    assert legend.bottom_padding_px <= legend.line_height_px


def test_capture_legend_padding_zero_without_proxy(source_container) -> None:
    container, pw, _x, _y = source_container
    pw._legend_proxy = None
    snapshot = SnapshotService.capture_single(container)

    assert snapshot.plots[0].legend.bottom_padding_px == 0.0


def _legend_canvas(
    width: float = 200.0,
    height: float = 150.0,
    *,
    text_scale: float = 1.0,
    mode: CanvasLayoutMode = CanvasLayoutMode.CONTAIN,
    margin: float = 0.0,
) -> CanvasSpec:
    return CanvasSpec(
        size=Size2D(width, height),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(
            margin, margin, width - margin * 2, height - margin * 2
        ),
        layout_mode=mode,
        scale_styles=True,
        text_scale=text_scale,
    )


def test_text_scale_one_keeps_legacy_legend_geometry(source_container) -> None:
    container, _pw, _x, _y = source_container
    snapshot = SnapshotService.capture_single(container)
    plot = snapshot.plots[0]
    canvas = _legend_canvas()
    scene = SnapshotScene(snapshot, canvas)
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]
    x_norm, y_norm, width_norm, height_norm = plot.legend.rect_normalized
    frame = canvas.plot_frame
    view = item.getViewBox()
    view_rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))

    assert clip.geometry().y() == pytest.approx(
        frame.y_mm + y_norm * frame.height_mm
    )
    assert clip.geometry().height() == pytest.approx(
        height_norm * frame.height_mm
    )
    assert clip.geometry().x() == pytest.approx(view_rect.left())
    assert clip.geometry().width() == pytest.approx(view_rect.width())
    text = clip.childItems()[0]
    assert text.pos().x() == pytest.approx(0.0)
    assert text.pos().y() == pytest.approx(0.0)


def test_near_one_text_scale_anchors_legend_bottom(source_container) -> None:
    container, _pw, _x, _y = source_container
    snapshot = SnapshotService.capture_single(container)
    plot = snapshot.plots[0]
    canvas = _legend_canvas(text_scale=1.0005)
    scene = SnapshotScene(snapshot, canvas)
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]
    text = clip.childItems()[0]
    pad = plot.legend.bottom_padding_px * scene._px_to_mm
    avail = item.geometry().top() - canvas.plot_frame.y_mm
    expected_fit = min(max(0.1, text.boundingRect().height() + pad), avail)

    assert clip.geometry().bottom() == pytest.approx(item.geometry().top())
    assert clip.geometry().height() == pytest.approx(expected_fit, abs=1e-6)
    assert clip.geometry().y() == pytest.approx(
        item.geometry().top() - expected_fit, abs=1e-6
    )
    assert clip.geometry().bottom() - text.sceneBoundingRect().bottom() == (
        pytest.approx(pad, abs=0.02)
    )
    assert text.boundingRect().height() <= clip.geometry().height() + 1e-6


def test_text_scale_130_legend_gap_regression(source_container) -> None:
    container, _pw, _x, _y = source_container
    snapshot = SnapshotService.capture_single(container)
    plot = snapshot.plots[0]
    canvas = _legend_canvas(
        338.6666667,
        190.5,
        text_scale=1.3,
        mode=CanvasLayoutMode.STRETCH,
        margin=1.0,
    )
    scene = SnapshotScene(snapshot, canvas)
    item = scene.plot_items[plot.plot_id]
    clip = scene.legend_items[plot.plot_id]
    text = clip.childItems()[0]
    view = item.getViewBox()
    view_rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))
    text_rect = text.sceneBoundingRect()
    gap = view_rect.top() - text_rect.bottom()

    assert clip.geometry().bottom() == pytest.approx(item.geometry().top())
    assert gap <= 2.0
    assert gap <= 0.45 * text_rect.height()
