from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.core.export_models import (
    DEFAULT_EXPORT_ELEMENTS,
    BackgroundMode,
    CanvasLayoutMode,
    CanvasPreset,
    LengthUnit,
    OutputFormat,
    RasterBudget,
)
from src.core.export_settings import (
    ExportPreferences,
    export_preferences_to_json,
    parse_export_preferences,
)


_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _run(code: str, config_dir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CSV_PLOT_CONFIG_DIR"] = str(config_dir)
    env["QT_QPA_PLATFORM"] = "offscreen"
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=_PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "raw",
    [None, "", "{}", "[]", "{not json", ["png", "300"], "png"],
)
def test_missing_or_malformed_preferences_use_safe_defaults(raw) -> None:
    preferences = parse_export_preferences(raw)

    assert preferences == ExportPreferences()


def test_preferences_roundtrip_all_non_sensitive_fields() -> None:
    preferences = ExportPreferences(
        format=OutputFormat.SVG,
        dpi=220.0,
        preset=CanvasPreset.CUSTOM,
        background=BackgroundMode.WHITE,
        layout_mode=CanvasLayoutMode.CONTAIN,
        unit=LengthUnit.CM,
        canvas_width_mm=320.0,
        canvas_height_mm=180.0,
        margin_mm=12.5,
        ratio_locked=False,
        scale_styles=False,
        text_scale=1.2,
        line_width_scale=1.4,
        include_elements=frozenset({"curves", "legend"}),
        budget=RasterBudget(
            pixel_limit=50_000_000,
            bytes_per_pixel=4,
            headroom_ratio=1.5,
        ),
    )

    encoded = export_preferences_to_json(preferences)

    assert parse_export_preferences(encoded) == preferences
    payload = json.loads(encoded)
    assert set(payload) == {
        "format",
        "dpi",
        "preset",
        "background",
        "layout_mode",
        "unit",
        "canvas_width_mm",
        "canvas_height_mm",
        "margin_mm",
        "ratio_locked",
        "scale_styles",
        "text_scale",
        "line_width_scale",
        "include_elements",
        "budget",
    }
    assert "path" not in encoded.lower()
    assert "directory" not in encoded.lower()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("format", "jpeg"),
        ("format", "pdf"),
        ("format", "tiff"),
        ("format", True),
        ("dpi", True),
        ("dpi", "220"),
        ("dpi", 0),
        ("dpi", 2401),
        ("dpi", float("nan")),
        ("dpi", float("inf")),
        ("dpi", 10**1000),
        ("canvas_width_mm", 10**1000),
        ("preset", "unknown"),
        ("background", "unknown"),
        ("layout_mode", "unknown"),
        ("layout_mode", 1),
        ("unit", "unknown"),
        ("canvas_width_mm", True),
        ("canvas_width_mm", 0),
        ("canvas_height_mm", -1),
        ("margin_mm", -0.1),
        ("ratio_locked", "false"),
        ("text_scale", 0.79),
        ("text_scale", 1.31),
        ("text_scale", True),
        ("text_scale", "1.1"),
        ("text_scale", float("nan")),
        ("line_width_scale", 0.59),
        ("line_width_scale", 1.51),
        ("line_width_scale", True),
        ("line_width_scale", "1.4"),
        ("line_width_scale", float("nan")),
        ("include_elements", "curves"),
        ("include_elements", ["curves", "unknown"]),
        ("include_elements", ["curves", 1]),
    ],
)
def test_dirty_scalar_and_element_values_fall_back_individually(
    key: str, value: object
) -> None:
    raw = json.dumps({key: value})

    preferences = parse_export_preferences(raw)

    assert getattr(preferences, key) == getattr(ExportPreferences(), key)


def test_empty_element_set_is_valid() -> None:
    preferences = parse_export_preferences(json.dumps({"include_elements": []}))

    assert preferences.include_elements == frozenset()


@pytest.mark.parametrize(
    ("preset", "width", "height", "margin"),
    [
        ("custom", 10.0, 10.0, 6.0),
        ("custom", 100.0, 80.0, 40.0),
        ("ppt_16_9", 338.67, 190.5, 100.0),
    ],
)
def test_margin_is_validated_against_effective_canvas_size(
    preset: str, width: float, height: float, margin: float
) -> None:
    raw = json.dumps(
        {
            "preset": preset,
            "canvas_width_mm": width,
            "canvas_height_mm": height,
            "margin_mm": margin,
        }
    )

    assert parse_export_preferences(raw).margin_mm == 0.0


def test_serializer_normalizes_invalid_dto_values() -> None:
    preferences = ExportPreferences(
        dpi=True,
        include_elements=frozenset({"curves", "unknown"}),
        layout_mode="unknown",  # type: ignore[arg-type]
    )

    payload = json.loads(export_preferences_to_json(preferences))

    assert payload["dpi"] == 300.0
    assert payload["include_elements"] == sorted(DEFAULT_EXPORT_ELEMENTS)
    assert payload["layout_mode"] == "stretch"


@pytest.mark.parametrize("value", [True, 0.79, 1.31, float("nan")])
def test_serializer_normalizes_invalid_text_scale(value) -> None:
    payload = json.loads(
        export_preferences_to_json(ExportPreferences(text_scale=value))
    )

    assert payload["text_scale"] == 1.0


def test_layout_mode_defaults_to_stretch_and_roundtrips() -> None:
    assert ExportPreferences().layout_mode is CanvasLayoutMode.STRETCH
    payload = json.loads(export_preferences_to_json(ExportPreferences()))
    assert payload["layout_mode"] == "stretch"
    keep = parse_export_preferences(json.dumps({"layout_mode": "contain"}))
    assert keep.layout_mode is CanvasLayoutMode.CONTAIN


@pytest.mark.parametrize(
    "budget",
    [
        None,
        [],
        {"pixel_limit": True},
        {"pixel_limit": 0},
        {"pixel_limit": 1_000_000_001},
        {"bytes_per_pixel": 0},
        {"bytes_per_pixel": 17},
        {"headroom_ratio": 0.99},
        {"headroom_ratio": 10.1},
        {"headroom_ratio": "1.35"},
        {"headroom_ratio": float("nan")},
    ],
)
def test_dirty_budget_values_use_default_budget(budget: object) -> None:
    preferences = parse_export_preferences(json.dumps({"budget": budget}))

    assert preferences.budget == RasterBudget()


def test_cross_process_json_roundtrip(tmp_path: Path) -> None:
    write = (
        "from src.core.export_settings import ExportPreferences, "
        "export_preferences_to_json\n"
        "from src.core.export_models import OutputFormat, CanvasPreset\n"
        "from src.core.settings import AppSettings, ConfigKey\n"
        "p = ExportPreferences(format=OutputFormat.SVG, "
        "preset=CanvasPreset.CUSTOM, dpi=180.0)\n"
        "s = AppSettings()\n"
        "s.set_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, "
        "export_preferences_to_json(p))\n"
        "assert s.sync()\n"
    )
    result = _run(write, tmp_path)
    assert result.returncode == 0, result.stderr

    read = (
        "from src.core.export_settings import parse_export_preferences, "
        "export_preferences_to_json\n"
        "from src.core.settings import AppSettings, ConfigKey\n"
        "raw = AppSettings().get_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, '')\n"
        "print(export_preferences_to_json(parse_export_preferences(raw)))\n"
    )
    result = _run(read, tmp_path)
    assert result.returncode == 0, result.stderr
    restored = parse_export_preferences(result.stdout.strip().splitlines()[-1])
    assert restored.format is OutputFormat.SVG
    assert restored.preset is CanvasPreset.CUSTOM
    assert restored.dpi == 180.0


def test_cross_process_legacy_string_list_is_rejected(tmp_path: Path) -> None:
    write = (
        "from PySide6.QtCore import QSettings\n"
        "from src.core.settings import ConfigKey\n"
        "s = QSettings(%r, QSettings.Format.IniFormat)\n"
        "s.setValue(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, ['png', '300'])\n"
        "s.sync()\n" % (str(tmp_path / "app.ini"),)
    )
    result = _run(write, tmp_path)
    assert result.returncode == 0, result.stderr

    read = (
        "import json\n"
        "from src.core.export_settings import parse_export_preferences\n"
        "from src.core.settings import AppSettings, ConfigKey\n"
        "raw = AppSettings().get_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, '')\n"
        "p = parse_export_preferences(raw)\n"
        "print(json.dumps({'type': type(raw).__name__, "
        "'format': p.format.value, 'dpi': p.dpi, "
        "'elements': sorted(p.include_elements)}))\n"
    )
    result = _run(read, tmp_path)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["type"] == "list"
    assert payload["format"] == OutputFormat.PNG.value
    assert payload["dpi"] == 300.0
    assert set(payload["elements"]) == DEFAULT_EXPORT_ELEMENTS
