from __future__ import annotations

import math

import pytest

from src.core.export_math import (
    A4_LANDSCAPE_SIZE_MM,
    DOC_3_2_SIZE_MM,
    PPT_16_9_PLOT_SIZE_MM,
    PPT_16_9_SIZE_MM,
    PPT_4_3_SIZE_MM,
    contain_frame,
    cover_frame,
    dpi_to_pixels_per_meter,
    estimate_raster,
    from_mm,
    physical_to_pixels,
    pixels_per_meter_to_dpi,
    pixels_to_physical,
    points_to_mm,
    points_to_pixels,
    preset_size,
    resize_canvas_side,
    round_half_up,
    step_window_size,
    stretch_frame,
    to_mm,
)
from src.core.export_models import (
    CanvasPreset,
    LengthUnit,
    RasterBudget,
    Size2D,
)


def test_unit_conversion_roundtrip():
    assert to_mm(2.54, LengthUnit.CM) == pytest.approx(25.4)
    assert to_mm(1.0, LengthUnit.INCH) == pytest.approx(25.4)
    assert to_mm(300.0, LengthUnit.PX) == pytest.approx(25.4)
    for unit in LengthUnit:
        assert from_mm(to_mm(12.5, unit), unit) == pytest.approx(12.5)


def test_round_half_up_is_not_bankers_rounding():
    assert round_half_up(0.49) == 0
    assert round_half_up(0.5) == 1
    assert round_half_up(1.5) == 2
    assert round_half_up(2.5) == 3
    with pytest.raises(ValueError):
        round_half_up(-0.1)


def test_physical_to_pixels_uses_half_up_and_minimum_one():
    assert physical_to_pixels(Size2D(25.4, 12.7), 300) == (300, 150)
    assert physical_to_pixels(PPT_16_9_SIZE_MM, 300) == (4000, 2250)
    assert physical_to_pixels(Size2D(0.001, 0.001), 72) == (1, 1)


def test_pixels_to_physical_roundtrip():
    size = pixels_to_physical(3200, 1800, 300)
    assert size.width_mm == pytest.approx(270.9333333333)
    assert size.height_mm == pytest.approx(152.4)
    assert physical_to_pixels(size, 300) == (3200, 1800)


def test_png_dpi_metadata_roundtrip_tolerance():
    for dpi in (150, 220, 300, 600, 299.5):
        ppm = dpi_to_pixels_per_meter(dpi)
        assert pixels_per_meter_to_dpi(ppm) == pytest.approx(dpi, abs=0.02)


def test_point_unit_conversion():
    assert points_to_mm(72.0) == pytest.approx(25.4)
    assert points_to_pixels(12.0, 300) == pytest.approx(50.0)


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        (CanvasPreset.PPT_16_9, PPT_16_9_SIZE_MM),
        (CanvasPreset.PPT_16_9_PLOT, PPT_16_9_PLOT_SIZE_MM),
        (CanvasPreset.PPT_4_3, PPT_4_3_SIZE_MM),
        (CanvasPreset.DOC_3_2, DOC_3_2_SIZE_MM),
        (CanvasPreset.A4_LANDSCAPE, A4_LANDSCAPE_SIZE_MM),
    ],
)
def test_canvas_presets(preset, expected):
    assert preset_size(preset) is expected


def test_ppt_plot_preset_is_20_by_9():
    size = preset_size(CanvasPreset.PPT_16_9_PLOT)
    assert size.width_mm / size.height_mm == pytest.approx(20.0 / 9.0)
    assert size.width_mm == pytest.approx(preset_size(CanvasPreset.PPT_16_9).width_mm)


def test_current_and_custom_canvas_presets():
    current = Size2D(120.0, 80.0)
    custom = Size2D(200.0, 100.0)
    assert preset_size(CanvasPreset.CURRENT, current=current) is current
    assert preset_size(CanvasPreset.CUSTOM, custom=custom) is custom
    with pytest.raises(ValueError):
        preset_size(CanvasPreset.CURRENT)


def test_confirmed_ppt_presets_have_expected_physical_size():
    assert PPT_16_9_SIZE_MM.width_mm == pytest.approx(338.67, abs=0.01)
    assert PPT_16_9_SIZE_MM.height_mm == pytest.approx(190.5)
    assert PPT_16_9_SIZE_MM.aspect == pytest.approx(16.0 / 9.0)
    assert PPT_4_3_SIZE_MM.aspect == pytest.approx(4.0 / 3.0)
    assert DOC_3_2_SIZE_MM.aspect == pytest.approx(3.0 / 2.0)


def test_contain_frame_preserves_aspect_and_margin():
    canvas = Size2D(300.0, 200.0)
    frame = contain_frame(canvas, 16.0 / 9.0, margin_mm=10.0)
    assert frame.aspect == pytest.approx(16.0 / 9.0)
    assert frame.x_mm >= 10.0
    assert frame.y_mm >= 10.0
    assert frame.x_mm + frame.width_mm <= 290.0 + 1e-9
    assert frame.y_mm + frame.height_mm <= 190.0 + 1e-9


def test_stretch_frame_fills_canvas_minus_margin():
    canvas = Size2D(300.0, 200.0)
    frame = stretch_frame(canvas)
    assert (frame.x_mm, frame.y_mm) == (0.0, 0.0)
    assert frame.width_mm == pytest.approx(300.0)
    assert frame.height_mm == pytest.approx(200.0)

    inset = stretch_frame(canvas, margin_mm=10.0)
    assert (inset.x_mm, inset.y_mm) == (10.0, 10.0)
    assert inset.width_mm == pytest.approx(280.0)
    assert inset.height_mm == pytest.approx(180.0)

    with pytest.raises(ValueError):
        stretch_frame(canvas, margin_mm=100.0)


def test_cover_frame_may_crop():
    canvas = Size2D(300.0, 200.0)
    frame = cover_frame(canvas, 1.0)
    assert frame.width_mm == pytest.approx(300.0)
    assert frame.height_mm == pytest.approx(300.0)
    assert frame.y_mm == pytest.approx(-50.0)


def test_resize_canvas_side_with_and_without_ratio_lock():
    size = Size2D(160.0, 90.0)
    assert resize_canvas_side(size, width_mm=320.0, ratio_locked=True) == Size2D(
        320.0, 180.0
    )
    assert resize_canvas_side(size, width_mm=320.0, ratio_locked=False) == Size2D(
        320.0, 90.0
    )
    with pytest.raises(ValueError):
        resize_canvas_side(size, width_mm=320.0, height_mm=180.0, ratio_locked=True)


def test_window_step_clamps_to_screen_and_minimum():
    result = step_window_size(
        (900, 700),
        1.1,
        available=(1000, 800),
        minimum=(600, 400),
    )
    assert (result.width, result.height) == (990, 770)
    assert not result.at_available_boundary
    assert not result.at_minimum_boundary

    at_screen = step_window_size(
        (990, 770),
        1.1,
        available=(1000, 800),
        minimum=(600, 400),
    )
    assert (at_screen.width, at_screen.height) == (1000, 800)
    assert at_screen.at_available_boundary

    at_minimum = step_window_size(
        (600, 400),
        0.9,
        available=(1000, 800),
        minimum=(600, 400),
    )
    assert (at_minimum.width, at_minimum.height) == (600, 400)
    assert at_minimum.at_minimum_boundary


def test_raster_budget_boundary_and_memory_estimate():
    budget = RasterBudget(pixel_limit=40_000_000)
    size = pixels_to_physical(8000, 5000, 300)
    estimate = estimate_raster(size, 300, budget)
    assert estimate.pixels == 40_000_000
    assert estimate.image_bytes == 160_000_000
    assert estimate.planned_bytes == math.ceil(160_000_000 * 1.35)
    assert estimate.within_budget

    over = pixels_to_physical(8001, 5000, 300)
    assert not estimate_raster(over, 300, budget).within_budget
