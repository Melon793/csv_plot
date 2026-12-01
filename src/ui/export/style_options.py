"""标注样式档位、图标映射与语义色板：纯数据与纯函数，不依赖 Qt。

图标线宽的换算在本模块唯一定义：控件、弹层与测试都调用同一组函数，
不各自复制常数。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.core.config import DEFAULT_CURVE_COLORS

# 标注色板与曲线色板同源：前 12 色顺序/hex 完全一致，后 4 色补常用中性色。
# 白/浅灰只用于标注（曲线分配里白色不可见、灰色是失效占位，不能进循环）。
_CURVE_LABELS = (
    "钴蓝",
    "红",
    "青绿",
    "天蓝",
    "橙",
    "粉紫",
    "深紫",
    "棕",
    "橄榄",
    "酒红",
    "深青",
    "深红",
)
_NEUTRAL_PALETTE: tuple[tuple[str, str], ...] = (
    ("近黑", "#1F2329"),
    ("灰", "#6B7280"),
    ("浅灰", "#D0D5DD"),
    ("白", "#FFFFFF"),
)
PALETTE: tuple[tuple[str, str], ...] = (
    tuple(zip(_CURVE_LABELS, DEFAULT_CURVE_COLORS, strict=True))
    + _NEUTRAL_PALETTE
)
PALETTE_NAMES = {value: name for name, value in PALETTE}
# 旧标注/旧预设存的是这些 hex，tooltip 仍按色名显示，不要落到「自定义」。
_LEGACY_NAMES = {
    "#B42318": "红",
    "#C98A00": "金",
    "#18864B": "绿",
    "#7A3EB1": "紫",
}

# 不透明度：模型存 0–255，界面用 5–100%（5% 步进，吸附 25/50/75/100）。
ALPHA_MIN_PERCENT = 5
ALPHA_MAX_PERCENT = 100
ALPHA_SNAP_PERCENTS = (25, 50, 75, 100)
ALPHA_SNAP_TOLERANCE = 2


def alpha_to_percent(alpha: int) -> int:
    """0–255 → 5–100%；用于回显（旧值如 96 显示为 38%）。"""

    percent = round(int(alpha) * 100 / 255)
    return max(ALPHA_MIN_PERCENT, min(ALPHA_MAX_PERCENT, percent))


def percent_to_alpha(percent: int) -> int:
    """5–100% → 0–255；整数四舍五入，25/50/75/100 → 64/128/191/255。"""

    alpha = (int(percent) * 255 + 50) // 100
    return max(1, min(255, alpha))


def snap_alpha_percent(percent: int) -> int:
    """拖动时吸附到 25/50/75/100（容差 ±2）。"""

    stop = min(ALPHA_SNAP_PERCENTS, key=lambda item: abs(item - percent))
    return stop if abs(stop - percent) <= ALPHA_SNAP_TOLERANCE else percent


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

FONT_SIZES: tuple[int, ...] = (10, 12, 14, 18)

DASH_PATTERNS: dict[str, tuple[float, ...] | None] = {
    "solid": None,
    "dash": (5.0, 3.0),
    "dot": (1.0, 3.0),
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
    """语义色名；旧色板 hex 仍可命名，完全表外返回「自定义」。"""

    key = color.upper()
    return PALETTE_NAMES.get(key) or _LEGACY_NAMES.get(key) or "自定义"