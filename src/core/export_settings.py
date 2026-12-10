"""导出工作台偏好的严格 JSON 单值编解码。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import math

from src.core.export_math import preset_size
from src.core.export_models import (
    DEFAULT_EXPORT_ELEMENTS,
    LINE_WIDTH_SCALE_DEFAULT,
    LINE_WIDTH_SCALE_MAX,
    LINE_WIDTH_SCALE_MIN,
    TEXT_SCALE_DEFAULT,
    TEXT_SCALE_MAX,
    TEXT_SCALE_MIN,
    BackgroundMode,
    CanvasLayoutMode,
    CanvasPreset,
    LengthUnit,
    OutputFormat,
    RasterBudget,
    Size2D,
)


_DEFAULT_CANVAS_SIZE = preset_size(CanvasPreset.PPT_16_9)
_MAX_CANVAS_MM = 100_000.0
_MAX_PIXEL_LIMIT = 1_000_000_000


@dataclass(frozen=True, slots=True)
class ExportPreferences:
    format: OutputFormat = OutputFormat.PNG
    dpi: float = 300.0
    preset: CanvasPreset = CanvasPreset.PPT_16_9
    background: BackgroundMode = BackgroundMode.TRANSPARENT
    layout_mode: CanvasLayoutMode = CanvasLayoutMode.STRETCH
    unit: LengthUnit = LengthUnit.MM
    canvas_width_mm: float = _DEFAULT_CANVAS_SIZE.width_mm
    canvas_height_mm: float = _DEFAULT_CANVAS_SIZE.height_mm
    margin_mm: float = 0.0
    ratio_locked: bool = True
    scale_styles: bool = True
    text_scale: float = TEXT_SCALE_DEFAULT
    line_width_scale: float = LINE_WIDTH_SCALE_DEFAULT
    include_elements: frozenset[str] = field(
        default_factory=lambda: DEFAULT_EXPORT_ELEMENTS
    )
    budget: RasterBudget = field(default_factory=RasterBudget)


def _enum_value(enum_type, value: object, default):
    if not isinstance(value, str):
        return default
    try:
        return enum_type(value)
    except ValueError:
        return default


def _output_format(value: object) -> OutputFormat:
    output_format = _enum_value(OutputFormat, value, OutputFormat.PNG)
    return (
        output_format
        if output_format in {OutputFormat.PNG, OutputFormat.SVG}
        else OutputFormat.PNG
    )


def _number(
    value: object,
    default: float,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    lower_ok = number >= minimum if minimum_inclusive else number > minimum
    return number if lower_ok and number <= maximum else default


def _integer(value: object, default: int, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value if minimum <= value <= maximum else default


def _elements(value: object) -> frozenset[str]:
    if not isinstance(value, list):
        return DEFAULT_EXPORT_ELEMENTS
    if any(
        not isinstance(item, str) or item not in DEFAULT_EXPORT_ELEMENTS
        for item in value
    ):
        return DEFAULT_EXPORT_ELEMENTS
    return frozenset(value)


def _budget(value: object) -> RasterBudget:
    if not isinstance(value, dict):
        return RasterBudget()
    default = RasterBudget()
    return RasterBudget(
        pixel_limit=_integer(
            value.get("pixel_limit"),
            default.pixel_limit,
            minimum=1,
            maximum=_MAX_PIXEL_LIMIT,
        ),
        bytes_per_pixel=_integer(
            value.get("bytes_per_pixel"),
            default.bytes_per_pixel,
            minimum=1,
            maximum=16,
        ),
        headroom_ratio=_number(
            value.get("headroom_ratio"),
            default.headroom_ratio,
            minimum=1.0,
            maximum=10.0,
        ),
    )


def _enum_token(value: object) -> object:
    return value.value if isinstance(value, Enum) else value


def _margin_for_canvas(
    value: object,
    *,
    preset: CanvasPreset,
    width_mm: float,
    height_mm: float,
) -> float:
    margin = _number(value, 0.0, minimum=0.0, maximum=_MAX_CANVAS_MM)
    if preset == CanvasPreset.CURRENT:
        return margin
    size = (
        preset_size(preset)
        if preset != CanvasPreset.CUSTOM
        else Size2D(width_mm, height_mm)
    )
    return 0.0 if margin * 2.0 >= min(size.width_mm, size.height_mm) else margin


def parse_export_preferences(raw: object) -> ExportPreferences:
    if not isinstance(raw, str) or not raw:
        return ExportPreferences()
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return ExportPreferences()
    if not isinstance(data, dict):
        return ExportPreferences()
    preset = _enum_value(CanvasPreset, data.get("preset"), CanvasPreset.PPT_16_9)
    canvas_width_mm = _number(
        data.get("canvas_width_mm"),
        _DEFAULT_CANVAS_SIZE.width_mm,
        minimum=0.0,
        maximum=_MAX_CANVAS_MM,
        minimum_inclusive=False,
    )
    canvas_height_mm = _number(
        data.get("canvas_height_mm"),
        _DEFAULT_CANVAS_SIZE.height_mm,
        minimum=0.0,
        maximum=_MAX_CANVAS_MM,
        minimum_inclusive=False,
    )
    return ExportPreferences(
        format=_output_format(data.get("format")),
        dpi=_number(data.get("dpi"), 300.0, minimum=1.0, maximum=2400.0),
        preset=preset,
        background=_enum_value(
            BackgroundMode,
            data.get("background"),
            BackgroundMode.TRANSPARENT,
        ),
        layout_mode=_enum_value(
            CanvasLayoutMode,
            data.get("layout_mode"),
            CanvasLayoutMode.STRETCH,
        ),
        unit=_enum_value(LengthUnit, data.get("unit"), LengthUnit.MM),
        canvas_width_mm=canvas_width_mm,
        canvas_height_mm=canvas_height_mm,
        margin_mm=_margin_for_canvas(
            data.get("margin_mm"),
            preset=preset,
            width_mm=canvas_width_mm,
            height_mm=canvas_height_mm,
        ),
        ratio_locked=(
            data.get("ratio_locked")
            if isinstance(data.get("ratio_locked"), bool)
            else True
        ),
        scale_styles=(
            data.get("scale_styles")
            if isinstance(data.get("scale_styles"), bool)
            else True
        ),
        text_scale=_number(
            data.get("text_scale"),
            TEXT_SCALE_DEFAULT,
            minimum=TEXT_SCALE_MIN,
            maximum=TEXT_SCALE_MAX,
        ),
        line_width_scale=_number(
            data.get("line_width_scale"),
            LINE_WIDTH_SCALE_DEFAULT,
            minimum=LINE_WIDTH_SCALE_MIN,
            maximum=LINE_WIDTH_SCALE_MAX,
        ),
        include_elements=_elements(data.get("include_elements")),
        budget=_budget(data.get("budget")),
    )


def export_preferences_to_json(preferences: ExportPreferences) -> str:
    preset = _enum_value(
        CanvasPreset,
        _enum_token(preferences.preset),
        CanvasPreset.PPT_16_9,
    )
    canvas_width_mm = _number(
        preferences.canvas_width_mm,
        _DEFAULT_CANVAS_SIZE.width_mm,
        minimum=0.0,
        maximum=_MAX_CANVAS_MM,
        minimum_inclusive=False,
    )
    canvas_height_mm = _number(
        preferences.canvas_height_mm,
        _DEFAULT_CANVAS_SIZE.height_mm,
        minimum=0.0,
        maximum=_MAX_CANVAS_MM,
        minimum_inclusive=False,
    )
    elements = preferences.include_elements
    budget = preferences.budget
    normalized = ExportPreferences(
        format=_output_format(_enum_token(preferences.format)),
        dpi=_number(preferences.dpi, 300.0, minimum=1.0, maximum=2400.0),
        preset=preset,
        background=_enum_value(
            BackgroundMode,
            _enum_token(preferences.background),
            BackgroundMode.TRANSPARENT,
        ),
        layout_mode=_enum_value(
            CanvasLayoutMode,
            _enum_token(preferences.layout_mode),
            CanvasLayoutMode.STRETCH,
        ),
        unit=_enum_value(
            LengthUnit,
            _enum_token(preferences.unit),
            LengthUnit.MM,
        ),
        canvas_width_mm=canvas_width_mm,
        canvas_height_mm=canvas_height_mm,
        margin_mm=_margin_for_canvas(
            preferences.margin_mm,
            preset=preset,
            width_mm=canvas_width_mm,
            height_mm=canvas_height_mm,
        ),
        ratio_locked=(
            preferences.ratio_locked
            if isinstance(preferences.ratio_locked, bool)
            else True
        ),
        scale_styles=(
            preferences.scale_styles
            if isinstance(preferences.scale_styles, bool)
            else True
        ),
        text_scale=_number(
            preferences.text_scale,
            TEXT_SCALE_DEFAULT,
            minimum=TEXT_SCALE_MIN,
            maximum=TEXT_SCALE_MAX,
        ),
        line_width_scale=_number(
            preferences.line_width_scale,
            LINE_WIDTH_SCALE_DEFAULT,
            minimum=LINE_WIDTH_SCALE_MIN,
            maximum=LINE_WIDTH_SCALE_MAX,
        ),
        include_elements=(
            _elements(list(elements))
            if isinstance(elements, (set, frozenset, list, tuple))
            else DEFAULT_EXPORT_ELEMENTS
        ),
        budget=_budget(
            {
                "pixel_limit": budget.pixel_limit,
                "bytes_per_pixel": budget.bytes_per_pixel,
                "headroom_ratio": budget.headroom_ratio,
            }
            if isinstance(budget, RasterBudget)
            else None
        ),
    )
    return json.dumps(
        {
            "format": normalized.format.value,
            "dpi": normalized.dpi,
            "preset": normalized.preset.value,
            "background": normalized.background.value,
            "layout_mode": normalized.layout_mode.value,
            "unit": normalized.unit.value,
            "canvas_width_mm": normalized.canvas_width_mm,
            "canvas_height_mm": normalized.canvas_height_mm,
            "margin_mm": normalized.margin_mm,
            "ratio_locked": normalized.ratio_locked,
            "scale_styles": normalized.scale_styles,
            "text_scale": normalized.text_scale,
            "line_width_scale": normalized.line_width_scale,
            "include_elements": sorted(normalized.include_elements),
            "budget": {
                "pixel_limit": normalized.budget.pixel_limit,
                "bytes_per_pixel": normalized.budget.bytes_per_pixel,
                "headroom_ratio": normalized.budget.headroom_ratio,
            },
        },
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
