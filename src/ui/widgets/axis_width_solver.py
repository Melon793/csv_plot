"""Y 轴左边缘宽度求解（纯计算，便于单测）。

测量源是 ``AxisItem.textWidth``：pyqtgraph 每次绘制结束都会回写该值
（``generateDrawSpecs`` → ``_updateMaxTextSize``），已包含 painter 字体、
设备像素密度与 10px 收缩滞后，与 ``fixedWidth`` 是否设置无关。
"""

from __future__ import annotations

import math

from src.core.config import (
    Y_AXIS_WIDTH_MAX_PX,
    Y_AXIS_WIDTH_MAX_RATIO,
    Y_AXIS_WIDTH_MIN_PX,
    Y_AXIS_WIDTH_PAD_PX,
    Y_AXIS_WIDTH_QUANTUM,
    Y_AXIS_WIDTH_SHRINK_DEADBAND,
)


def measure_y_axis_width(axis) -> int:
    """容纳当前已绘制 Y 刻度文本所需总宽度（不含余量）；无有效测量返回 0。"""
    if axis is None or not axis.isVisible():
        return 0
    text_w = int(getattr(axis, "textWidth", 0) or 0)
    if text_w <= 0:
        return 0
    style = axis.style
    extra = int(style["tickTextOffset"][0]) + max(0, int(style["tickLength"]))
    label = getattr(axis, "label", None)
    if label is not None and label.isVisible():
        # 与 pyqtgraph _updateWidth 对齐：竖排标题厚度取 unrotated 行高 * 0.8
        extra += int(label.boundingRect().height() * 0.8)
    return text_w + extra


def solve_width(
    candidates,
    current,
    col_width,
    *,
    min_px: int = Y_AXIS_WIDTH_MIN_PX,
    allow_shrink: bool = True,
) -> int:
    """由候选宽度求列级目标宽度：量化吸附 + 收缩死区 + 上下限夹断。

    ``candidates`` 为空表示该列当前没有可测量的可见图，回落 ``min_px``。
    增长不设死区——宽度不足会让 pyqtgraph 整条丢弃刻度文本。
    ``allow_shrink=False`` 时只增不减（交互期策略）；比例/绝对上限仍优先，
    列宽缩小时允许被动收窄。
    """
    largest = max(candidates, default=0)
    if largest > 0:
        target = largest + Y_AXIS_WIDTH_PAD_PX
    else:
        target = min_px

    if col_width > 0:
        upper = min(Y_AXIS_WIDTH_MAX_PX, int(col_width * Y_AXIS_WIDTH_MAX_RATIO))
    else:
        upper = Y_AXIS_WIDTH_MAX_PX
    upper = max(min_px, upper)
    upper = (upper // Y_AXIS_WIDTH_QUANTUM) * Y_AXIS_WIDTH_QUANTUM
    upper = max(min_px, upper)

    target = min(max(target, min_px), upper)
    target = int(math.ceil(target / Y_AXIS_WIDTH_QUANTUM) * Y_AXIS_WIDTH_QUANTUM)
    if current is not None:
        current = int(current)
        if not allow_shrink:
            return min(max(target, current), upper)
        if target < current and current - target < Y_AXIS_WIDTH_SHRINK_DEADBAND:
            return min(current, upper)
    return min(target, upper)
