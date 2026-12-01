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


# 6 条真实手绘箭头（来自一次预览标记的探测页，已归一到包围盒左下角并降采样到 ≤29 点）。
# 它们是"人工手绘、非参数化合成"的召回回归样本：头部两侧幅度严重不对称（弱侧可低至 1%），
# 其中第 6 条因头部回卷而首尾靠近（closed=True）。纯几何坐标，不含任何标识符。
PREVIEW_ARROW_SAMPLES: tuple[tuple[Point, ...], ...] = (
    (
        (180.1, 0.0),
        (172.2, 13.3),
        (164.0, 30.3),
        (150.6, 61.0),
        (125.2, 117.4),
        (91.2, 185.6),
        (62.5, 241.8),
        (38.7, 296.2),
        (18.7, 352.4),
        (4.2, 395.8),
        (0.0, 405.1),
        (1.6, 390.6),
        (3.8, 371.2),
        (6.2, 361.0),
        (8.4, 362.5),
        (10.4, 390.7),
        (11.0, 415.6),
        (13.4, 429.6),
        (16.2, 435.5),
        (21.9, 432.9),
        (26.2, 428.6),
        (30.4, 422.7),
        (33.6, 415.9),
        (37.9, 405.9),
        (42.0, 396.2),
        (44.6, 387.8),
        (47.9, 379.9),
        (50.6, 373.5),
        (51.5, 371.7),
    ),
    (
        (122.4, 0.0),
        (122.3, 9.3),
        (121.0, 19.6),
        (118.4, 32.0),
        (113.9, 49.2),
        (106.6, 70.4),
        (95.0, 99.7),
        (78.3, 138.2),
        (59.5, 177.5),
        (38.9, 217.0),
        (21.4, 247.9),
        (10.5, 266.8),
        (4.1, 278.2),
        (1.3, 282.9),
        (0.0, 282.6),
        (0.0, 278.8),
        (0.5, 274.8),
        (1.1, 270.3),
        (1.8, 265.9),
        (2.4, 260.8),
        (2.5, 256.3),
        (1.9, 252.9),
        (2.2, 248.9),
        (3.8, 244.5),
        (5.3, 241.0),
        (6.3, 237.7),
        (6.8, 233.5),
        (7.8, 231.8),
        (8.9, 233.7),
    ),
    (
        (251.4, 0.0),
        (242.3, 17.6),
        (229.0, 41.6),
        (206.3, 81.6),
        (172.1, 138.5),
        (135.8, 193.3),
        (103.4, 238.1),
        (74.8, 274.0),
        (51.4, 304.4),
        (31.9, 332.7),
        (20.8, 349.9),
        (14.3, 359.7),
        (12.1, 357.8),
        (13.4, 343.8),
        (15.2, 328.1),
        (16.5, 314.0),
        (17.4, 306.8),
        (16.7, 312.4),
        (12.3, 332.1),
        (5.6, 356.5),
        (1.7, 374.7),
        (0.0, 385.1),
        (2.2, 387.7),
        (16.4, 382.1),
        (36.4, 373.7),
        (51.8, 367.0),
        (64.3, 361.2),
        (72.9, 357.1),
        (77.6, 354.0),
    ),
    (
        (42.8, 0.0),
        (44.8, 8.5),
        (45.7, 23.5),
        (45.3, 46.2),
        (43.2, 92.9),
        (39.2, 183.3),
        (33.0, 283.6),
        (30.3, 346.2),
        (30.3, 369.2),
        (29.9, 380.8),
        (29.4, 387.8),
        (30.4, 396.8),
        (32.5, 404.7),
        (32.6, 403.6),
        (29.6, 391.3),
        (24.7, 377.7),
        (19.0, 362.8),
        (14.3, 345.5),
        (10.0, 327.2),
        (4.6, 308.3),
        (1.4, 297.1),
        (0.1, 288.5),
        (0.0, 280.7),
        (0.3, 274.6),
        (2.6, 268.8),
        (18.5, 268.9),
        (52.4, 270.1),
        (68.9, 270.8),
        (74.0, 270.8),
    ),
    (
        (16.6, 0.0),
        (21.1, 12.0),
        (24.4, 39.8),
        (25.9, 84.0),
        (23.9, 136.5),
        (20.2, 188.8),
        (15.5, 229.5),
        (12.1, 247.4),
        (10.0, 255.5),
        (8.8, 254.0),
        (8.3, 243.8),
        (6.4, 236.3),
        (3.5, 227.3),
        (1.3, 217.9),
        (0.0, 208.4),
        (0.0, 193.9),
        (0.0, 184.2),
        (1.8, 176.9),
        (14.5, 174.1),
        (33.9, 173.0),
        (48.0, 173.2),
        (55.5, 174.6),
        (63.3, 176.7),
        (66.5, 182.3),
        (59.1, 195.5),
        (45.1, 217.3),
        (33.0, 235.0),
        (28.4, 241.7),
        (27.5, 243.1),
    ),
    (
        (17.4, 0.0),
        (15.6, 14.2),
        (14.2, 40.3),
        (10.1, 100.2),
        (4.5, 154.4),
        (2.5, 194.8),
        (2.4, 223.8),
        (2.7, 233.7),
        (3.1, 241.4),
        (3.8, 250.0),
        (2.8, 246.7),
        (1.8, 237.9),
        (1.7, 229.6),
        (0.7, 218.9),
        (0.0, 202.1),
        (0.0, 177.6),
        (1.0, 148.5),
        (2.3, 130.0),
        (3.7, 114.5),
        (5.4, 99.5),
        (6.9, 84.6),
        (8.0, 68.5),
        (8.4, 57.3),
        (9.2, 47.1),
        (10.1, 37.9),
        (11.5, 27.3),
        (13.1, 18.7),
        (22.5, 18.0),
        (23.9, 18.2),
    ),
)
