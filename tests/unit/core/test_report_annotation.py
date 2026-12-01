from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest

from src.core.report_annotation import (
    ANNOTATION_KINDS,
    CoordinateSpace,
    MAX_ANNOTATIONS_PER_PLOT,
    MAX_POLYLINE_POINTS,
    MAX_TEXT_LENGTH,
    ReportAnnotation,
    new_annotation_id,
    parse_report_annotations,
)


def _points(kind: str) -> list[list[float]]:
    if kind in ("text", "target"):
        return [[0.25, 0.75]]
    return [[0.0, 0.0], [0.5, 1.0]]


def _payload(kind: str = "rect", **overrides: object) -> dict:
    payload = {
        "id": "annotation-1",
        "plot_id": "plot-1",
        "kind": kind,
        "coordinate_space": "data",
        "anchor": "data",
        "points": [[0.0, 0.0], [1.0, 2.0]],
    }
    payload.update(overrides)
    return payload


def test_factory_uses_text_canvas_and_geometry_data_defaults() -> None:
    text = ReportAnnotation.create("text", [(0.2, 0.3)], plot_id="plot-1")
    arrow = ReportAnnotation.create("arrow", [(0.0, 0.0), (1.0, 1.0)], plot_id="plot-1")
    assert text.coordinate_space is CoordinateSpace.CANVAS
    assert text.anchor == "canvas"
    assert arrow.coordinate_space is CoordinateSpace.DATA
    assert arrow.anchor == "data"
    assert text.id != arrow.id


def test_canvas_anchor_can_be_unbound_to_any_plot() -> None:
    item = ReportAnnotation.create(
        "line", [(0.1, 0.2), (0.9, 0.8)], coordinate_space="canvas"
    )
    assert item.plot_id == ""
    assert item.anchor.value == "canvas"
    assert ReportAnnotation.from_dict(item.to_dict()) == item
    assert ReportAnnotation.from_dict(_payload(plot_id="")) is None, "数据锚仍需宿主子图"


@pytest.mark.parametrize("invalid", ("", 0, False))
def test_explicit_invalid_coordinate_space_is_not_replaced_by_default(
    invalid: object,
) -> None:
    with pytest.raises(ValueError, match="坐标空间"):
        ReportAnnotation.create(
            "rect", [(0.2, 0.3), (0.8, 0.9)], plot_id="plot-1", coordinate_space=invalid
        )


@pytest.mark.parametrize("kind", ANNOTATION_KINDS)
def test_all_seven_kinds_round_trip_as_plain_json(kind: str) -> None:
    item = ReportAnnotation.from_dict(_payload(kind=kind, points=_points(kind)))
    assert item is not None
    encoded = json.dumps(item.to_dict(), allow_nan=False)
    restored = ReportAnnotation.from_dict(json.loads(encoded))
    assert restored == item
    assert restored.to_dict() == item.to_dict()


def test_stroke_dash_roundtrip_and_fallbacks() -> None:
    for dash in ("dash", "dot"):
        item = ReportAnnotation.create(
            "line", [(0.0, 0.0), (1.0, 1.0)], plot_id="plot-1", stroke_dash=dash
        )
        assert item.stroke_dash == dash
        restored = ReportAnnotation.from_dict(item.to_dict())
        assert restored == item
        assert restored.stroke_dash == dash

    missing = ReportAnnotation.from_dict(_payload())
    assert missing is not None and missing.stroke_dash == "solid"
    invalid = ReportAnnotation.from_dict(_payload(stroke_dash="wavy"))
    assert invalid is not None and invalid.stroke_dash == "solid"
    constructed = ReportAnnotation.create(
        "line", [(0.0, 0.0), (1.0, 1.0)], plot_id="plot-1", stroke_dash="wavy"
    )
    assert constructed.stroke_dash == "solid"


@pytest.mark.parametrize("space", ("data", "canvas"))
def test_explicit_coordinate_space_preserves_point_domain(space: str) -> None:
    points = [(1.5, -2.0), (4.0, 8.0)] if space == "data" else [(0.1, 0.2), (0.8, 0.9)]
    item = ReportAnnotation.create(
        "rect", points, plot_id="plot-1", coordinate_space=space
    )
    assert ReportAnnotation.from_dict(item.to_dict()).points == item.points
    assert item.stroke_width_pt == 1.0
    assert item.font_size_pt == 12.0


@pytest.mark.parametrize("space", ("data", "canvas"))
def test_anchor_mismatch_is_rejected_in_constructor_and_codec(space: str) -> None:
    other = "canvas" if space == "data" else "data"
    with pytest.raises(ValueError, match="必须一致"):
        ReportAnnotation.create(
            "rect",
            [(0.1, 0.2), (0.8, 0.9)],
            plot_id="plot-1",
            coordinate_space=space,
            anchor=other,
        )
    payload = _payload(
        coordinate_space=space,
        anchor=other,
        points=[[0.1, 0.2], [0.8, 0.9]],
    )
    assert ReportAnnotation.from_dict(payload) is None


@pytest.mark.parametrize("point", ((-0.01, 0.5), (1.01, 0.5), (0.5, -1.0), (0.5, 2.0)))
def test_canvas_points_must_be_normalized(point: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ReportAnnotation.create(
            "rect", [point, (0.8, 0.9)], plot_id="plot-1", coordinate_space="canvas"
        )
    payload = _payload(
        coordinate_space="canvas", anchor="canvas", points=[list(point), [0.8, 0.9]]
    )
    assert ReportAnnotation.from_dict(payload) is None


@pytest.mark.parametrize(
    "bad", (float("nan"), float("inf"), float("-inf"), "1", None, True)
)
def test_non_finite_or_non_numeric_geometry_is_rejected(bad: object) -> None:
    assert ReportAnnotation.from_dict(_payload(points=[[0.0, 0.0], [bad, 1.0]])) is None
    with pytest.raises(ValueError):
        ReportAnnotation.create("rect", [(0.0, 0.0), (bad, 1.0)], plot_id="plot-1")


def test_oversized_integer_is_rejected_without_codec_exception() -> None:
    assert (
        ReportAnnotation.from_dict(_payload(points=[[0.0, 0.0], [10**10000, 1.0]]))
        is None
    )
    with pytest.raises(ValueError):
        ReportAnnotation.create(
            "rect", [(0.0, 0.0), (10**10000, 1.0)], plot_id="plot-1"
        )


@pytest.mark.parametrize("kind", ANNOTATION_KINDS)
def test_unknown_or_missing_identity_never_silently_attaches(kind: str) -> None:
    assert ReportAnnotation.from_dict(_payload(kind="unknown")) is None
    assert ReportAnnotation.from_dict(_payload(kind=kind, plot_id="")) is None
    assert ReportAnnotation.from_dict(_payload(kind=kind, plot_id=None)) is None
    assert (
        ReportAnnotation.from_dict(_payload(kind=kind, coordinate_space="viewport"))
        is None
    )


def test_fixed_arity_extra_points_are_truncated_on_load() -> None:
    item = ReportAnnotation.from_dict(
        _payload(kind="rect", points=[[0.0, 0.0], [1.0, 1.0], [9.0, 9.0]])
    )
    assert item is not None
    assert item.points == ((0.0, 0.0), (1.0, 1.0))


def test_stroke_alpha_roundtrip_and_clamp() -> None:
    item = ReportAnnotation.create(
        "line",
        [(0.0, 0.0), (1.0, 1.0)],
        plot_id="plot-1",
        stroke_alpha=128,
    )
    assert item.stroke_alpha == 128
    restored = ReportAnnotation.from_dict(item.to_dict())
    assert restored is not None and restored.stroke_alpha == 128

    missing = ReportAnnotation.from_dict(_payload())
    assert missing is not None and missing.stroke_alpha == 255
    clamped = ReportAnnotation.from_dict(_payload(stroke_alpha=999))
    assert clamped is not None and clamped.stroke_alpha == 255
    constructed = ReportAnnotation.create(
        "line", [(0.0, 0.0), (1.0, 1.0)], plot_id="plot-1", stroke_alpha=-5
    )
    assert constructed.stroke_alpha == 0


def test_polyline_cap_truncates_on_load_but_constructor_rejects_overflow() -> None:
    points = [[float(index), 0.0] for index in range(MAX_POLYLINE_POINTS + 5)]
    item = ReportAnnotation.from_dict(_payload(kind="polyline", points=points))
    assert item is not None and len(item.points) == MAX_POLYLINE_POINTS
    with pytest.raises(ValueError, match="点数"):
        ReportAnnotation.create("polyline", points, plot_id="plot-1")


def test_model_copies_and_recursively_freezes_input_points() -> None:
    points = [[0.0, 0.0], [1.0, 1.0]]
    item = ReportAnnotation.create("rect", points, plot_id="plot-1")
    points[0][0] = 99.0
    assert item.points[0] == (0.0, 0.0)
    assert isinstance(item.points, tuple) and isinstance(item.points[0], tuple)
    with pytest.raises(FrozenInstanceError):
        item.stroke_width_pt = 4.0


def test_text_length_and_dirty_styles_are_safely_normalized() -> None:
    item = ReportAnnotation.from_dict(
        _payload(
            text="字" * (MAX_TEXT_LENGTH + 20),
            stroke_color="red",
            stroke_width_pt=999,
            font_size_pt=-2,
            fill_color="chartreuse",
            fill_alpha=999,
            marker_size_pt=999,
            visible="false",
            z_order=-1,
        )
    )
    assert item is not None
    assert len(item.text) == MAX_TEXT_LENGTH
    assert item.stroke_color == "#1658DB" and item.fill_color == "#1658DB"
    assert item.stroke_width_pt == 8.0 and item.font_size_pt == 8.0
    assert item.fill_alpha == 255 and item.marker_size_pt == 32.0
    assert item.visible is True and item.z_order == 0


def test_zero_stroke_width_means_borderless_text_and_is_not_promoted() -> None:
    item = ReportAnnotation.from_dict(
        _payload(kind="text", points=[[0.1, 0.2]], stroke_width_pt=0)
    )
    assert item is not None and item.stroke_width_pt == 0.0


def test_parse_skips_bad_records_renames_duplicate_ids_and_limits_each_plot() -> None:
    first = _payload()
    duplicate = dict(first, text="duplicate")
    other_plot = _payload(id="annotation-2", plot_id="plot-2")
    raw = [first, None, duplicate, other_plot]
    raw.extend(
        _payload(id=f"extra-{index}") for index in range(MAX_ANNOTATIONS_PER_PLOT)
    )
    parsed = parse_report_annotations(raw)
    assert len(parsed) == MAX_ANNOTATIONS_PER_PLOT + 1
    assert len({item.id for item in parsed}) == len(parsed)
    assert sum(item.plot_id == "plot-1" for item in parsed) == MAX_ANNOTATIONS_PER_PLOT
    assert sum(item.plot_id == "plot-2" for item in parsed) == 1


def test_with_new_id_preserves_geometry_and_style() -> None:
    item = ReportAnnotation.create(
        "target", [(1.0, 2.0)], plot_id="plot-1", marker_size_pt=10.0
    )
    copied = item.with_new_id()
    assert copied.id != item.id
    assert copied.points == item.points and copied.marker_size_pt == 10.0
    assert copied.to_dict() | {"id": item.id} == item.to_dict()


def test_generated_ids_are_unique() -> None:
    assert len({new_annotation_id() for _ in range(500)}) == 500
