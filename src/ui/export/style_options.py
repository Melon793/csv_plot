"""标注样式档位、图标映射与语义色板：纯数据与纯函数，不依赖 Qt。

图标线宽的换算在本模块唯一定义：控件、弹层与测试都调用同一组函数，
不各自复制常数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LineStyle:
    id: str
    label: str
    width_pt: float
    dash: str


LINE_STYLES: tuple[LineStyle, ...] = (
    LineStyle("hairline", "特细", 0.75, "solid"),
    LineStyle("thin", "细", 1.0, "solid"),
    LineStyle("medium", "中", 1.5, "solid"),
    LineStyle("bold", "粗", 2.5, "solid"),
    LineStyle("dash", "虚线", 1.25, "dash"),
    LineStyle("dot", "点线", 1.25, "dot"),
)

PALETTE: tuple[tuple[str, str], ...] = (
    ("蓝", "#1658DB"),
    ("红", "#B42318"),
    ("金", "#C98A00"),
    ("绿", "#18864B"),
    ("紫", "#7A3EB1"),
    ("近黑", "#1F2328"),
    ("灰", "#6B7280"),
    ("白", "#FFFFFF"),
)
PALETTE_NAMES = {value: name for name, value in PALETTE}

FONT_SIZES: tuple[int, ...] = (10, 12, 14, 18)

DASH_PATTERNS: dict[str, tuple[float, ...] | None] = {
    "solid": None,
    "dash": (5.0, 3.0),
    "dot": (1.0, 2.0),
}
DASH_LABELS = {"solid": "实线", "dash": "虚线", "dot": "点线"}

# 档位与表外值共用同一条映射曲线：锚点间线性，两端夹紧。
_ICON_ANCHORS: tuple[tuple[float, float], ...] = (
    (0.75, 1.2),
    (1.0, 1.8),
    (1.5, 2.4),
    (2.5, 3.4),
)
_RING_LIMITS = (1.5, 3.4)


def line_icon_px(width_pt: float) -> float:
    """把描边线宽换算为线形图标的视觉线宽（px，18px 字形内）。"""

    value = float(width_pt)
    first_pt, first_px = _ICON_ANCHORS[0]
    last_pt, last_px = _ICON_ANCHORS[-1]
    if value <= first_pt:
        return first_px
    if value >= last_pt:
        return last_px
    for (left_pt, left_px), (right_pt, right_px) in zip(
        _ICON_ANCHORS, _ICON_ANCHORS[1:], strict=False
    ):
        if value <= right_pt:
            ratio = (value - left_pt) / (right_pt - left_pt)
            return left_px + (right_px - left_px) * ratio
    return last_px


def ring_icon_px(width_pt: float) -> float:
    """把描边线宽换算为空心环的环宽（px）。"""

    value = 1.5 + 0.7 * float(width_pt)
    return min(max(value, _RING_LIMITS[0]), _RING_LIMITS[1])


def match_line_style(width_pt: float, dash: str) -> LineStyle | None:
    """只有精确命中档位才返回；表外值返回 None，由调用方显示「自定义」。"""

    for style in LINE_STYLES:
        if style.dash == dash and math.isclose(
            style.width_pt, float(width_pt), rel_tol=0.0, abs_tol=1e-9
        ):
            return style
    return None


def palette_name(color: str) -> str:
    """语义色名；不在色板内的自定义色返回「自定义」。"""

    return PALETTE_NAMES.get(color.upper(), "自定义")