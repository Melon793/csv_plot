from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.export_models import (
    AxisSnapshot,
    BackgroundMode,
    CanvasPreset,
    CanvasSpec,
    CaptureReason,
    CurveSnapshot,
    ExportAction,
    ExportScope,
    ExportSnapshot,
    LayoutSnapshot,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    PlotSnapshot,
    Size2D,
    SourceSignature,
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
        view_ranges=((0.0, 2.0, 0.0, 3.0),),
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
    assert not snapshot.content_fingerprint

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
