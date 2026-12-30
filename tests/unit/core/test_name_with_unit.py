"""EMPTY_UNITS 唯一真源与 name_with_unit 拼接口径单元测试（R-2 / B-12）。"""

from __future__ import annotations

import pytest

from src.core.data_types import EMPTY_UNITS, name_with_unit


def test_empty_units_constant():
    assert EMPTY_UNITS == ("", "-")


@pytest.mark.parametrize("unit", ["", "-", "   ", " - ", None])
def test_name_with_unit_omits_empty_units(unit):
    assert name_with_unit("Speed", unit) == "Speed"
    assert name_with_unit("Speed", unit, sep="\n") == "Speed"


def test_name_with_unit_formats_valid_unit():
    assert name_with_unit("Speed", "km/h") == "Speed (km/h)"
    assert name_with_unit("Speed", " km/h ") == "Speed (km/h)"
    assert name_with_unit("Speed", "km/h", sep="\n") == "Speed\n(km/h)"
