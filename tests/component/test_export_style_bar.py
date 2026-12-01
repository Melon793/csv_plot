"""导出工作台样式快捷组：图标映射与档位匹配的纯函数契约。"""

from __future__ import annotations

import pytest

from src.core.config import DEFAULT_CURVE_COLORS
from src.ui.export.style_options import (
    LINE_STYLES,
    PALETTE,
    alpha_to_percent,
    line_icon_px,
    match_line_style,
    palette_name,
    percent_to_alpha,
    ring_icon_px,
    snap_alpha_percent,
)


def test_line_icon_mapping_is_monotonic() -> None:
    anchors = ((0.75, 1.2), (1.0, 1.8), (1.5, 2.4), (2.5, 3.4))
    for width_pt, px in anchors:
        assert line_icon_px(width_pt) == px

    assert line_icon_px(0.0) == 1.2
    assert line_icon_px(0.5) == 1.2
    assert line_icon_px(8.0) == 3.4

    widths = sorted({style.width_pt for style in LINE_STYLES})
    mapped = [line_icon_px(width) for width in widths]
    assert all(
        left < right for left, right in zip(mapped, mapped[1:], strict=False)
    )

    assert line_icon_px(1.2) == pytest.approx(2.04)
    assert line_icon_px(1.25) == pytest.approx(2.1)


def test_ring_mapping_clamps_at_both_ends() -> None:
    assert ring_icon_px(0.0) == 1.5
    assert ring_icon_px(0.75) == pytest.approx(2.025)
    assert ring_icon_px(1.0) == pytest.approx(2.2)
    assert ring_icon_px(2.5) == pytest.approx(3.25)
    assert ring_icon_px(8.0) == 3.4


def test_match_line_style_requires_exact_width_and_dash() -> None:
    assert match_line_style(1.0, "solid").id == "thin"
    assert match_line_style(1.25, "dash").id == "dash"
    assert match_line_style(1.25, "dot").id == "dot"
    assert match_line_style(1.2, "solid") is None
    assert match_line_style(1.0, "dash") is None


def test_palette_reuses_curve_colors_and_keeps_legacy_names() -> None:
    assert tuple(value for _name, value in PALETTE[:12]) == DEFAULT_CURVE_COLORS
    assert len(PALETTE) == 16
    assert {value for _name, value in PALETTE[-4:]} == {
        "#1F2329",
        "#6B7280",
        "#D0D5DD",
        "#FFFFFF",
    }
    assert palette_name("#1658DB") == "钴蓝"
    assert palette_name("#b42318") == "红"
    assert palette_name("#123456") == "自定义"


def test_alpha_percent_mapping_and_snap() -> None:
    assert alpha_to_percent(255) == 100
    assert alpha_to_percent(191) == 75
    assert alpha_to_percent(128) == 50
    assert alpha_to_percent(64) == 25
    assert percent_to_alpha(25) == 64
    assert percent_to_alpha(50) == 128
    assert percent_to_alpha(75) == 191
    assert percent_to_alpha(100) == 255
    assert snap_alpha_percent(23) == 25
    assert snap_alpha_percent(48) == 50
    assert snap_alpha_percent(37) == 37
    assert snap_alpha_percent(73) == 75