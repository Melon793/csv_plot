"""合成笔迹工厂：固定种子的纯 Python 点列，供单测与组件测试共用。

所有坐标都是合成占位值（不含真实文件名、路径或标识符），抖动来自
``random.Random(seed)``，禁止使用全局 ``random``。
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence

Point = tuple[float, float]


def _jitter(points: Sequence[Point], sigma: float, seed: int) -> list[Point]:
    rng = random.Random(seed)
    return [
        (x + (rng.random() - 0.5) * 2.0 * sigma, y + (rng.random() - 0.5) * 2.0 * sigma)
        for x, y in points
    ]


def _segment(a: Point, b: Point, n: int) -> list[Point]:
    n = max(1, int(n))
    return [
        (a[0] + (b[0] - a[0]) * index / n, a[1] + (b[1] - a[1]) * index / n)
        for index in range(n + 1)
    ]


def _path(waypoints: Sequence[Point], n: int) -> list[Point]:
    result: list[Point] = []
    for index in range(len(waypoints) - 1):
        segment = _segment(waypoints[index], waypoints[index + 1], n)
        result.extend(segment if index == 0 else segment[1:])
    return result


def _arc(
    cx: float, cy: float, r: float, start: float, end: float, n: int
) -> list[Point]:
    n = max(1, int(n))
    return [
        (
            cx + math.cos(start + (end - start) * index / n) * r,
            cy + math.sin(start + (end - start) * index / n) * r,
        )
        for index in range(n + 1)
    ]


def stroke_line(
    a: Point, b: Point, *, n: int = 60, jitter: float = 1.5, seed: int = 0
) -> list[Point]:
    return _jitter(_segment(a, b, n), jitter, seed)


def stroke_circle(
    cx: float,
    cy: float,
    r: float,
    *,
    n: int = 90,
    squash: float = 1.0,
    sweep: float = 0.97,
    jitter: float = 1.5,
    seed: int = 0,
) -> list[Point]:
    """``sweep`` 是画完整圈的比例；1.0 表示首尾重合的整圆。"""

    points = [
        (x, cy + (y - cy) * squash)
        for x, y in _arc(cx, cy, r, 0.0, math.tau * sweep, n)
    ]
    return _jitter(points, jitter, seed)


def stroke_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    n: int = 22,
    start: str = "corner",
    index: int = 0,
    jitter: float = 1.5,
    seed: int = 0,
) -> list[Point]:
    """矩形笔迹；``start="edge"`` 从某条边的中点起笔（P0 缺陷的回归入口）。"""

    corners = [
        (x, y),
        (x + w, y),
        (x + w, y + h),
        (x, y + h),
    ]
    perimeter: list[Point] = []
    for corner in range(4):
        perimeter.extend(_segment(corners[corner], corners[(corner + 1) % 4], n)[:-1])
    perimeter.append(corners[0])
    if start == "edge":
        offset = (index % 4) * n + n // 2
    elif start == "corner":
        offset = (index % 4) * n
    else:
        raise ValueError("start 只能是 corner 或 edge")
    rotated = perimeter[offset:] + perimeter[1 : offset + 1]
    return _jitter(rotated, jitter, seed)


def stroke_arrow(
    tail: Point,
    tip: Point,
    *,
    n: int = 50,
    head: float = 0.2,
    jitter: float = 1.2,
    seed: int = 0,
) -> list[Point]:
    """尾 → 尖 → 一侧倒钩 → 另一侧倒钩，模拟真实的箭头一笔画法。"""

    dx = tip[0] - tail[0]
    dy = tip[1] - tail[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    half = length * head * 0.5
    base = (tip[0] - ux * length * head, tip[1] - uy * length * head)
    left = (base[0] - uy * half, base[1] + ux * half)
    right = (base[0] + uy * half, base[1] - ux * half)
    points = _segment(tail, tip, n)
    points.extend(_segment(tip, left, 6)[1:])
    points.extend(_segment(left, right, 8)[1:])
    return _jitter(points, jitter, seed)


def stroke_polyline(
    waypoints: Iterable[Point], *, n: int = 20, jitter: float = 1.2, seed: int = 0
) -> list[Point]:
    return _jitter(_path(list(waypoints), n), jitter, seed)


def stroke_spiral(
    cx: float, cy: float, *, turns: float = 3.0, step: float = 9.0, seed: int = 0
) -> list[Point]:
    """阿基米德螺旋：兜底组用例（不得误判为任何一种标准形状）。"""

    points: list[Point] = []
    count = int(turns * 60)
    for index in range(count + 1):
        angle = index / count * math.tau * turns
        radius = 20.0 + angle * step
        points.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
    return _jitter(points, 1.2, seed)


def stroke_u_letter(
    cx: float, cy: float, *, width: float = 160.0, height: float = 140.0, seed: int = 0
) -> list[Point]:
    """字母 U 的一笔画法：开放笔迹，但不是直线/箭头。"""

    half = width / 2.0
    return stroke_polyline(
        [
            (cx - half, cy - height / 2.0),
            (cx - half, cy + height * 0.2),
            (cx - half * 0.4, cy + height / 2.0),
            (cx + half * 0.4, cy + height / 2.0),
            (cx + half, cy + height * 0.2),
            (cx + half, cy - height / 2.0),
        ],
        n=6,
        seed=seed,
    )


def stroke_rounded_rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    radius: float = 28.0,
    n: int = 8,
    jitter: float = 1.5,
    seed: int = 0,
) -> list[Point]:
    """圆角矩形：四角用 1/4 圆弧替换，应落入折线兜底组。"""

    r = min(radius, w / 2.0, h / 2.0)
    points: list[Point] = []
    edges = (
        ((x + r, y), (x + w - r, y), 0.0),
        ((x + w, y + r), (x + w, y + h - r), 0.0),
        ((x + w - r, y + h), (x + r, y + h), 0.0),
        ((x, y + h - r), (x, y + r), 0.0),
    )
    arcs = (
        ((x + w - r, y + r), -math.pi / 2.0, 0.0),
        ((x + w - r, y + h - r), 0.0, math.pi / 2.0),
        ((x + r, y + h - r), math.pi / 2.0, math.pi),
        ((x + r, y + r), math.pi, math.pi * 1.5),
    )
    for index, (start, end, _unused) in enumerate(edges):
        points.extend(_segment(start, end, n)[:-1])
        center, a0, a1 = arcs[index]
        points.extend(_arc(center[0], center[1], r, a0, a1, max(3, n // 2))[:-1])
    points.append(points[0])
    return _jitter(points, jitter, seed)


def stroke_double_arrow(
    tail: Point, tip: Point, *, n: int = 40, jitter: float = 1.2, seed: int = 0
) -> list[Point]:
    """双向箭头一笔画：两端各一对倒钩；按设计应落入折线兜底。"""

    dx = tip[0] - tail[0]
    dy = tip[1] - tail[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    half = length * 0.1
    head = length * 0.2

    def barbs(at: Point, sign: float) -> tuple[Point, Point]:
        base = (at[0] + ux * head * sign, at[1] + uy * head * sign)
        left = (base[0] - uy * half, base[1] + ux * half)
        right = (base[0] + uy * half, base[1] - ux * half)
        return left, right

    tail_left, tail_right = barbs(tail, 1.0)
    tip_left, tip_right = barbs(tip, -1.0)
    waypoints = [tail_left, tail_right, tail, tip, tip_left, tip_right]
    return stroke_polyline(waypoints, n=n, jitter=jitter, seed=seed)
