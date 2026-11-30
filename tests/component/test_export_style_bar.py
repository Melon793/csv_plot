"""导出工作台样式快捷组：图标映射与档位匹配的纯函数契约。"""

from __future__ import annotations

import pytest

from src.ui.export.style_options import (
    LINE_STYLES,
    line_icon_px,
    match_line_style,
    ring_icon_px,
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