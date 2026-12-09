"""纯函数 CanvasSpec 与 CanvasPanel 保存参数路径的等价性。"""

from __future__ import annotations

from dataclasses import replace

import pytest

from src.core.export_canvas import canvas_spec_from_preferences
from src.core.export_math import pixels_to_physical
from src.core.export_models import (
    CanvasLayoutMode,
    CanvasPreset,
    LengthUnit,
    Size2D,
)
from src.core.export_settings import ExportPreferences
from src.ui.export.canvas_panel import CanvasPanel
from tests.fixtures.data_factory import make_export_snapshot


def _panel_spec(snapshot, preferences: ExportPreferences):
    panel = CanvasPanel()
    try:
        panel.sync_snapshot(snapshot)
        panel.apply_export_preferences(
            preset=preferences.preset,
            background=preferences.background,
            canvas_size=Size2D(
                preferences.canvas_width_mm,
                preferences.canvas_height_mm,
            ),
            unit=preferences.unit,
            ratio_locked=preferences.ratio_locked,
            margin_mm=preferences.margin_mm,
            layout_mode=preferences.layout_mode,
            scale_styles=preferences.scale_styles,
            text_scale=preferences.text_scale,
            line_width_scale=preferences.line_width_scale,
        )
        return panel.canvas_spec
    finally:
        panel.deleteLater()


@pytest.mark.parametrize(
    "preferences",
    [
        pytest.param(ExportPreferences(), id="ppt16x9-stretch"),
        pytest.param(
            replace(
                ExportPreferences(),
                preset=CanvasPreset.PPT_4_3,
                layout_mode=CanvasLayoutMode.CONTAIN,
                margin_mm=8.0,
            ),
            id="ppt4x3-contain-margin",
        ),
        pytest.param(
            replace(ExportPreferences(), preset=CanvasPreset.CURRENT),
            id="current-source-size",
        ),
        pytest.param(
            replace(ExportPreferences(), line_width_scale=1.05),
            id="non-tier-line-width-snaps",
        ),
        pytest.param(
            replace(
                ExportPreferences(),
                preset=CanvasPreset.CUSTOM,
                canvas_width_mm=200.0,
                canvas_height_mm=100.0,
                layout_mode=CanvasLayoutMode.CONTAIN,
                unit=LengthUnit.INCH,
                ratio_locked=False,
                scale_styles=False,
                text_scale=1.2,
                line_width_scale=1.4,
            ),
            id="custom-contain",
        ),
    ],
)
def test_spec_matches_canvas_panel_for_saved_preferences(qapp, preferences) -> None:
    snapshot = make_export_snapshot()
    expected = _panel_spec(snapshot, preferences)
    actual = canvas_spec_from_preferences(snapshot, preferences)

    assert actual.size == expected.size
    assert actual.preset == expected.preset
    assert actual.unit == expected.unit
    assert actual.ratio_locked == expected.ratio_locked
    assert actual.background == expected.background
    assert actual.layout_mode == expected.layout_mode
    assert actual.scale_styles == expected.scale_styles
    assert actual.text_scale == pytest.approx(expected.text_scale)
    assert actual.line_width_scale == pytest.approx(expected.line_width_scale)
    assert actual.margin_mm == pytest.approx(expected.margin_mm)
    assert actual.plot_frame.x_mm == pytest.approx(expected.plot_frame.x_mm)
    assert actual.plot_frame.y_mm == pytest.approx(expected.plot_frame.y_mm)
    assert actual.plot_frame.width_mm == pytest.approx(
        expected.plot_frame.width_mm
    )
    assert actual.plot_frame.height_mm == pytest.approx(
        expected.plot_frame.height_mm
    )


def test_custom_preset_uses_saved_canvas_size(qapp) -> None:
    preferences = replace(
        ExportPreferences(),
        preset=CanvasPreset.CUSTOM,
        canvas_width_mm=123.0,
        canvas_height_mm=45.0,
    )
    spec = canvas_spec_from_preferences(make_export_snapshot(), preferences)
    assert spec.size == Size2D(123.0, 45.0)
    assert spec.preset == CanvasPreset.CUSTOM


def test_current_preset_uses_snapshot_source_size(qapp) -> None:
    snapshot = make_export_snapshot(source_width_px=800.0, source_height_px=600.0)
    preferences = replace(ExportPreferences(), preset=CanvasPreset.CURRENT)
    spec = canvas_spec_from_preferences(snapshot, preferences)
    assert spec.size == pixels_to_physical(800, 600, dpi=96.0)


def test_margin_is_clamped_when_too_large(qapp) -> None:
    preferences = replace(
        ExportPreferences(),
        preset=CanvasPreset.CUSTOM,
        canvas_width_mm=100.0,
        canvas_height_mm=50.0,
        margin_mm=500.0,
    )
    spec = canvas_spec_from_preferences(make_export_snapshot(), preferences)
    assert spec.margin_mm == 0.0
    assert spec.plot_frame.width_mm == pytest.approx(100.0)


def test_stretch_and_contain_frames_differ(qapp) -> None:
    snapshot = make_export_snapshot(source_width_px=800.0, source_height_px=600.0)
    stretch = canvas_spec_from_preferences(
        snapshot,
        replace(ExportPreferences(), layout_mode=CanvasLayoutMode.STRETCH),
    )
    contain = canvas_spec_from_preferences(
        snapshot,
        replace(ExportPreferences(), layout_mode=CanvasLayoutMode.CONTAIN),
    )
    assert stretch.plot_frame.width_mm != pytest.approx(
        contain.plot_frame.width_mm
    )


def test_line_width_scale_is_quantized_to_nearest_tier(qapp) -> None:
    preferences = replace(ExportPreferences(), line_width_scale=1.05)
    spec = canvas_spec_from_preferences(make_export_snapshot(), preferences)
    assert spec.line_width_scale == pytest.approx(1.0)

    preferences = replace(ExportPreferences(), line_width_scale=1.25)
    spec = canvas_spec_from_preferences(make_export_snapshot(), preferences)
    assert spec.line_width_scale == pytest.approx(1.4)


def test_text_scale_is_quantized_to_0_1_step(qapp) -> None:
    preferences = replace(ExportPreferences(), text_scale=0.831)
    spec = canvas_spec_from_preferences(make_export_snapshot(), preferences)
    assert spec.text_scale == pytest.approx(0.8)

    preferences = replace(ExportPreferences(), text_scale=0.866)
    spec = canvas_spec_from_preferences(make_export_snapshot(), preferences)
    assert spec.text_scale == pytest.approx(0.9)
