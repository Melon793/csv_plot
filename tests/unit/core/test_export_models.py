from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.core.export_models import (
    AxisSnapshot,
    BackgroundMode,
    BrushSnapshot,
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    CaptureReason,
    CurveSnapshot,
    CursorLeaderSnapshot,
    CursorSnapshot,
    ExportAction,
    ExportScope,
    ExportSnapshot,
    ExportTask,
    LayoutSnapshot,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    PlotSnapshot,
    RegionSnapshot,
    Size2D,
    SourceSignature,
    compute_source_digests,
    normalize_export_view_ranges,
)


def _curve() -> CurveSnapshot:
    return CurveSnapshot(
        curve_id="curve-1",
        var_name="signal_a",
        x_data=np.array([0.0, 1.0, 2.0]),
        y_data=np.array([1.0, 2.0, 1.5]),
    )


def _plot() -> PlotSnapshot:
    return PlotSnapshot(
        plot_id="plot-1",
        curves=(_curve(),),
        x_range=(0.0, 2.0),
        y_range=(0.0, 3.0),
        axis=AxisSnapshot(),
    )


def test_view_ranges_compare_each_axis_independently_and_follow_plot_order():
    ranges = {
        "plot-2": (0.0, 10.0, 100.0, 200.0),
        "plot-1": (100.0, 200.0, 0.0, 10.0),
    }
    assert normalize_export_view_ranges(("plot-1", "plot-2"), ranges) == (
        ("plot-1", 100.0, 200.0, 0.0, 10.0),
        ("plot-2", 0.0, 10.0, 100.0, 200.0),
    )
    for invalid in (
        {"plot-1": (2.0, 1.0, 0.0, 10.0)},
        {"plot-1": (100.0, 200.0, 10.0, 0.0)},
        {"plot-1": (100.0, 100.0, 0.0, 10.0)},
        {"plot-1": (100.0, 200.0, 10.0, 10.0)},
    ):
        with pytest.raises(ValueError, match="终点必须大于起点"):
            normalize_export_view_ranges(("plot-1",), invalid)


def test_export_task_accepts_independent_axis_ranges_and_freezes_them() -> None:
    canvas = CanvasSpec(
        size=Size2D(25.4, 25.4),
        preset=CanvasPreset.CUSTOM,
        unit="mm",
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
        background="transparent",
    )
    assert canvas.unit is LengthUnit.MM
    assert canvas.preset is CanvasPreset.CUSTOM
    assert canvas.background is BackgroundMode.TRANSPARENT
    # 旧调用不传 layout_mode 时默认保持比例；字符串在 DTO 边界恢复枚举。
    assert canvas.layout_mode is CanvasLayoutMode.CONTAIN
    stretched = CanvasSpec(
        size=Size2D(25.4, 25.4),
        preset=CanvasPreset.CUSTOM,
        unit="mm",
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
        layout_mode="stretch",
    )
    assert stretched.layout_mode is CanvasLayoutMode.STRETCH
    with pytest.raises(ValueError):
        CanvasSpec(
            size=Size2D(25.4, 25.4),
            preset=CanvasPreset.CUSTOM,
            unit="mm",
            ratio_locked=True,
            plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
            layout_mode="zoom",
        )
    ranges = [["plot-1", 100.0, 200.0, 0.0, 10.0]]
    task = ExportTask(
        "task-1",
        1,
        "snapshot-1",
        canvas,
        OutputSpec(OutputFormat.PNG, ExportAction.FILE),
        view_ranges=ranges,
    )
    ranges[0][1:] = [0.0, 1.0, 0.0, 1.0]
    assert task.view_ranges == (("plot-1", 100.0, 200.0, 0.0, 10.0),)


def test_canvas_text_scale_defaults_and_validates_range() -> None:
    base = dict(
        size=Size2D(25.4, 25.4),
        preset=CanvasPreset.CUSTOM,
        unit="mm",
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
    )
    assert CanvasSpec(**base).text_scale == 1.0
    assert CanvasSpec(**base, text_scale=0.8).text_scale == 0.8
    assert CanvasSpec(**base, text_scale=1.3).text_scale == 1.3
    for value in (0.79, 1.31, float("nan"), float("inf"), True, "1.1"):
        with pytest.raises(ValueError, match="文字倍率"):
            CanvasSpec(**base, text_scale=value)


def test_canvas_line_width_scale_defaults_and_validates_range() -> None:
    base = dict(
        size=Size2D(25.4, 25.4),
        preset=CanvasPreset.CUSTOM,
        unit="mm",
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 25.4, 25.4),
    )
    assert CanvasSpec(**base).line_width_scale == 1.0
    assert CanvasSpec(**base, line_width_scale=0.7).line_width_scale == 0.7
    assert CanvasSpec(**base, line_width_scale=1.4).line_width_scale == 1.4
    for value in (0.59, 1.51, float("nan"), float("inf"), True, "1.4"):
        with pytest.raises(ValueError, match="线宽倍率"):
            CanvasSpec(**base, line_width_scale=value)


def test_size_rejects_non_positive_and_non_finite():
    for width, height in ((0, 1), (1, -1), (float("nan"), 1), (1, float("inf"))):
        with pytest.raises(ValueError):
            Size2D(width, height)


def test_curve_copies_and_freezes_arrays():
    x = np.array([0.0, 1.0])
    y = np.array([2.0, 3.0])
    curve = CurveSnapshot("curve-1", "signal_a", x, y)
    x[0] = 99.0
    y[0] = 99.0
    assert curve.x_data[0] == 0.0
    assert curve.y_data[0] == 2.0
    assert not curve.x_data.flags.writeable
    assert not curve.y_data.flags.writeable
    with pytest.raises(ValueError):
        curve.x_data.setflags(write=True)


def test_nested_sequences_are_recursively_immutable():
    brush = BrushSnapshot(gradient_stops=[[0.0, "#FF102030"]])
    assert brush.gradient_stops == ((0.0, "#FF102030"),)
    assert isinstance(brush.gradient_stops[0], tuple)
    signature = SourceSignature(1, (), (), [1, 1, [1.0]], (800, 600))
    assert signature.layout == (1, 1, (1.0,))


def test_source_digests_ignore_negligible_float_noise() -> None:
    layout = LayoutSnapshot(rows=1, cols=1, row_weights=(1.0,), plot_ids=("plot-1",))
    base = replace(
        _plot(), cursors=(CursorSnapshot(slot="vline", x_value=1.730549898167006),)
    )
    noisy = replace(
        _plot(), cursors=(CursorSnapshot(slot="vline", x_value=1.7305498981670062),)
    )
    moved = replace(
        _plot(), cursors=(CursorSnapshot(slot="vline", x_value=1.730549898168),)
    )

    def digests(plot):
        return compute_source_digests(
            data_version=1, plots=(plot,), layout=layout, window_size=(800, 600)
        )

    assert digests(base) == digests(noisy)
    assert digests(base) != digests(moved)


def test_snapshot_copies_all_mutable_sequence_inputs_before_fingerprinting():
    x_range = [0.0, 2.0]
    y_range = [0.0, 3.0]
    leader_points = [[0.0, 1.0], [1.0, 2.0]]
    window_size = [800, 600]
    leader = CursorLeaderSnapshot("curve-1", leader_points)
    cursor = CursorSnapshot(slot="vline", x_value=1.0, leaders=(leader,))
    plot = PlotSnapshot(
        "plot-1",
        (_curve(),),
        x_range,
        y_range,
        cursors=(cursor,),
    )
    signature = SourceSignature(
        1,
        ("curve-1",),
        (("plot-1", 0.0, 2.0, 0.0, 3.0),),
        (1, 1, (1.0,)),
        window_size,
    )
    snapshot = ExportSnapshot(
        "snapshot-1",
        1,
        1,
        ExportScope.CURRENT_PLOT,
        (plot,),
        LayoutSnapshot(1, 1, (1.0,), ("plot-1",)),
        signature,
    )
    fingerprint = snapshot.content_fingerprint

    x_range[:] = [10.0, 20.0]
    y_range[:] = [30.0, 40.0]
    leader_points[0][:] = [99.0, 99.0]
    window_size[:] = [1, 1]

    assert plot.x_range == (0.0, 2.0)
    assert plot.y_range == (0.0, 3.0)
    assert leader.points == ((0.0, 1.0), (1.0, 2.0))
    assert snapshot.source_signature.window_size == (800, 600)
    assert snapshot.content_fingerprint == fingerprint


def test_curve_rejects_mismatched_or_invalid_arrays():
    with pytest.raises(ValueError):
        CurveSnapshot("curve-1", "signal_a", np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        CurveSnapshot("curve-1", "signal_a", np.array([]), np.array([]))
    with pytest.raises(ValueError):
        CurveSnapshot("curve-1", "signal_a", np.array(["a"]), np.array(["b"]))


def test_plot_rejects_empty_curves_and_invalid_ranges():
    with pytest.raises(ValueError):
        PlotSnapshot("plot-1", (), (0, 1), (0, 1))
    with pytest.raises(ValueError):
        PlotSnapshot("plot-1", (_curve(),), (1, 1), (0, 1))
    with pytest.raises(ValueError):
        PlotSnapshot("plot-1", (_curve(),), (0, 1), (0, float("nan")))


def test_plot_rejects_invalid_content_rectangles():
    invalid = (
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 1.0),
        (-0.1, 0.0, 1.0, 1.0),
        (0.0, 0.0, float("nan"), 1.0),
        (0.9, 0.0, 0.2, 1.0),
        (0.0, 0.9, 1.0, 0.2),
    )
    for rectangle in invalid:
        with pytest.raises(ValueError, match="子图版框"):
            PlotSnapshot(
                "plot-1",
                (_curve(),),
                (0, 1),
                (0, 1),
                plot_rect_normalized=rectangle,
            )


def test_canvas_allows_cover_frame_outside_bounds():
    canvas = CanvasSpec(
        size=Size2D(300.0, 200.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, -50.0, 300.0, 300.0),
    )
    assert canvas.plot_frame.y_mm == -50.0


def test_output_defaults_and_constraints():
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE)
    assert output.dpi == 300.0
    assert output.background == BackgroundMode.TRANSPARENT
    assert "curves" in output.include_elements
    assert output.hidden_cursors == frozenset()
    assert output.hidden_regions == frozenset()

    selective = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        include_elements=["curves", "legend"],
        hidden_cursors=[("plot-1", "primary")],
        hidden_regions=[("plot-1", 0)],
    )
    assert selective.include_elements == frozenset({"curves", "legend"})
    assert selective.hidden_cursors == frozenset({("plot-1", "primary")})
    assert selective.hidden_regions == frozenset({("plot-1", 0)})

    clipboard = OutputSpec(OutputFormat.PNG, ExportAction.CLIPBOARD)
    assert clipboard.action == ExportAction.CLIPBOARD
    with pytest.raises(ValueError):
        OutputSpec(OutputFormat.SVG, ExportAction.CLIPBOARD)
    with pytest.raises(ValueError):
        OutputSpec(
            OutputFormat.JPEG,
            ExportAction.FILE,
            background=BackgroundMode.TRANSPARENT,
        )
    with pytest.raises(ValueError):
        OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=2401)


def test_export_snapshot_requires_layout_order_and_unique_ids():
    plot = _plot()
    layout = LayoutSnapshot(rows=1, cols=1, row_weights=(1.0,), plot_ids=("plot-1",))
    signature = SourceSignature(
        data_version=1,
        curve_tokens=("curve-1",),
        view_ranges=(("plot-1", 0.0, 2.0, 0.0, 3.0),),
        layout=(1, 1, (1.0,)),
        window_size=(1000, 700),
    )
    snapshot = ExportSnapshot(
        snapshot_id="snapshot-1",
        revision=1,
        data_version=1,
        scope=ExportScope.CURRENT_PLOT,
        plots=(plot,),
        layout=layout,
        source_signature=signature,
        capture_reason=CaptureReason.OPENED,
    )
    assert snapshot.plots[0].plot_id == "plot-1"
    assert len(snapshot.content_fingerprint) == 64
    assert snapshot.source_signature.content_fingerprint == snapshot.content_fingerprint
    changed = replace(plot, cursors=(CursorSnapshot(slot="vline", x_value=1.0),))
    changed_snapshot = replace(snapshot, plots=(changed,))
    assert changed_snapshot.content_fingerprint != snapshot.content_fingerprint
    assert changed_snapshot.source_signature.content_fingerprint == (
        changed_snapshot.content_fingerprint
    )
    assert signature.content_fingerprint == ""
    assert snapshot.source_signature.content_fingerprint == snapshot.content_fingerprint

    bad_layout = LayoutSnapshot(
        rows=1, cols=1, row_weights=(1.0,), plot_ids=("plot-2",)
    )
    with pytest.raises(ValueError):
        ExportSnapshot(
            snapshot_id="snapshot-2",
            revision=1,
            data_version=1,
            scope=ExportScope.CURRENT_PLOT,
            plots=(plot,),
            layout=bad_layout,
            source_signature=signature,
        )


def test_output_target_path_is_not_validated_as_private_identity(tmp_path):
    target = tmp_path / "Demo.png"
    output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, target_path=target)
    assert output.target_path == Path(target)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda plot: replace(plot, title="changed"),
        lambda plot: replace(plot, title_font_size_pt=14.0),
        lambda plot: replace(plot, x_show_axis_label=False),
        lambda plot: replace(plot, show_grid=False),
        lambda plot: replace(
            plot,
            axis=replace(plot.axis, grid_alpha_x=0.6),
        ),
        lambda plot: replace(
            plot,
            axis=replace(
                plot.axis,
                left=replace(plot.axis.left, tick_length_px=9.0),
            ),
        ),
        lambda plot: replace(
            plot, cursors=(CursorSnapshot(slot="vline", x_value=1.0),)
        ),
        lambda plot: replace(
            plot,
            regions=(RegionSnapshot(x_min=0.5, x_max=1.5),),
        ),
        lambda plot: replace(plot, legend=replace(plot.legend, html="<b>changed</b>")),
        lambda plot: replace(
            plot,
            curves=(replace(plot.curves[0], symbol_size=9.0),),
        ),
        lambda plot: replace(plot, curves=(replace(plot.curves[0], px_mode=False),)),
        lambda plot: replace(
            plot,
            curves=(replace(plot.curves[0], dash_pattern=(1.0, 2.0, 3.0, 4.0)),),
        ),
    ],
    ids=[
        "title",
        "title-font",
        "axis-label-visibility",
        "grid-visibility",
        "grid-alpha",
        "axis-ticks",
        "cursor",
        "region",
        "legend-html",
        "symbol-size",
        "symbol-px-mode",
        "curve-dash-pattern",
    ],
)
def test_content_fingerprint_covers_all_visual_semantics(mutate) -> None:
    plot = _plot()
    layout = LayoutSnapshot(rows=1, cols=1, row_weights=(1.0,), plot_ids=("plot-1",))
    signature = SourceSignature(1, ("curve-1",), (), (1, 1, (1.0,)), (800, 600))
    original = ExportSnapshot(
        "snapshot-1", 1, 1, ExportScope.CURRENT_PLOT, (plot,), layout, signature
    )
    changed = ExportSnapshot(
        "snapshot-2",
        1,
        1,
        ExportScope.CURRENT_PLOT,
        (mutate(plot),),
        layout,
        signature,
    )
    assert changed.content_fingerprint != original.content_fingerprint
    assert changed.source_signature.content_fingerprint == changed.content_fingerprint
    assert signature.content_fingerprint == ""


def test_legend_bottom_padding_defaults_zero_and_rejects_negative():
    from src.core.export_models import LegendSnapshot

    assert LegendSnapshot().bottom_padding_px == 0.0
    with pytest.raises(ValueError):
        LegendSnapshot(bottom_padding_px=-1.0)
