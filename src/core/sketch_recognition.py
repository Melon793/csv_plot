"""自由笔迹识别核心（零 Qt 依赖）：直笔 → 直线/箭头，闭合 → 圆/椭圆/矩形。

输入是视口逻辑像素坐标序列，输出是标准形状或折线兜底。管线固定为
清洗 → 插值 → 门限 → 重采样 → 闭合判定 → 取角 → 平滑 → 拟合 → 仲裁 → 角度吸附 → 兜底。
所有候选按 ``score = residual / limit`` 归一化后再比较，避免不同形状的
残差分母不同而互相抢胜。函数不抛异常、不使用随机数。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

Point = tuple[float, float]

_TIE_MARGIN = 0.08
_MAX_DIAGONAL_PX = 1e7
_MAX_DENSIFIED_POINTS = 4096
_COMPLEXITY = {"line": 1.0, "arrow": 1.2, "ellipse": 1.25, "rect": 1.5}
_DEFAULT_LABELS = {
    "line": "直线",
    "ellipse": "椭圆",
    "rect": "矩形",
    "arrow": "箭头",
    "polyline": "折线",
    "none": "",
}


@dataclass(frozen=True, slots=True)
class SketchThresholds:
    """一次识别用到的全部阈值；测试可注入边界值，生产用默认值。"""

    resample_n: int = 160
    min_diagonal_px: float = 12.0
    min_path_px: float = 16.0
    close_gap_ratio: float = 0.12
    line_err: float = 0.035
    line_straight: float = 0.90
    ellipse_err: float = 0.10
    circle_snap_ratio: float = 0.90
    rect_err: float = 0.05
    rect_tilt_deg: float = 15.0
    rect_angle_tol_deg: float = 25.0
    rect_min_edge_ratio: float = 0.12
    arrow_body_err: float = 0.06
    arrow_side_min: float = 0.03
    arrow_side_px: float = 4.0
    arrow_head_noise: float = 1.5
    arrow_head_noise_closed: float = 3.0
    arrow_tail_max: float = 0.055
    arrow_fold: float = 0.02
    arrow_span_min: float = 0.04
    arrow_span_max: float = 0.60
    snap_angle_deg: float = 6.0
    tie_margin: float = 0.08
    max_points: int = 64


DEFAULT_THRESHOLDS = SketchThresholds()


@dataclass(frozen=True, slots=True)
class SketchCandidate:
    """一个通过自身阈值门限的候选形状。"""

    kind: str
    label: str
    points: tuple[Point, ...]
    residual: float
    limit: float
    complexity: float

    @property
    def score(self) -> float:
        if self.limit <= 0.0:
            return 1.0
        return min(1.0, self.residual / self.limit)


@dataclass(frozen=True, slots=True)
class SketchResult:
    """识别结果；``polyline`` / ``none`` 没有候选，score 固定为 1.0。"""

    kind: str
    label: str
    points: tuple[Point, ...]
    score: float
    closed: bool
    diagonal_px: float
    candidates: tuple[SketchCandidate, ...] = ()
    reason: str = ""


def arbitrate(
    candidates: Sequence[SketchCandidate], *, tie_margin: float = _TIE_MARGIN
) -> SketchCandidate | None:
    """按 score 升序取第一；第二名在 tie_margin 内且更简单时取代它。"""

    ordered = sorted(candidates, key=lambda item: (item.score, item.complexity))
    if not ordered:
        return None
    best = ordered[0]
    if len(ordered) < 2:
        return best
    second = ordered[1]
    if second.score - best.score < tie_margin and second.complexity < best.complexity:
        return second
    return best


# -- 几何工具 -----------------------------------------------------------


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _path_len(points: Sequence[Point]) -> float:
    return sum(_dist(points[i - 1], points[i]) for i in range(1, len(points)))


def _bbox(points: Sequence[Point]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _percentile_box(
    points: Sequence[Point], ratio: float
) -> tuple[float, float, float, float]:
    """2%/98% 截尾 bbox：过滤快速甩线首尾的离群点。"""

    xs = sorted(point[0] for point in points)
    ys = sorted(point[1] for point in points)
    low = math.floor((len(xs) - 1) * ratio)
    high = math.ceil((len(xs) - 1) * (1.0 - ratio))
    return xs[low], ys[low], xs[high], ys[high]


def _densify(
    points: Sequence[Point],
    max_gap: float,
    limit: int = _MAX_DENSIFIED_POINTS,
) -> list[Point]:
    """相邻点间距超过 max_gap 时线性补点，修复低采样率快甩。

    总长 / 间距可能让补点数量爆炸（快速甩线 + 极稀疏采样），这里按总长
    自适应放大间距，保证结果不超过 ``limit``；否则 RDP 会在 GUI 线程里
    跑出秒级卡顿。
    """

    if len(points) < 2:
        return [(float(x), float(y)) for x, y in points]
    total = _path_len(points)
    if total > max_gap * (limit - 1):
        max_gap = total / (limit - 1)
    result: list[Point] = [points[0]]
    for index in range(1, len(points)):
        a = points[index - 1]
        b = points[index]
        gap = _dist(a, b)
        steps = max(1, math.ceil(gap / max_gap))
        for step in range(1, steps + 1):
            if len(result) >= limit:
                return result
            t = step / steps
            result.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return result


def _resample(points: Sequence[Point], count: int) -> list[Point] | None:
    """按弧长等距重采样；总长趋零时返回 None。"""

    total = _path_len(points)
    if total < 1e-9 or count < 2:
        return None
    step = total / (count - 1)
    result: list[Point] = [points[0]]
    prev = points[0]
    acc = 0.0
    target = step
    for index in range(1, len(points)):
        current = points[index]
        seg = _dist(prev, current)
        while seg > 1e-9 and acc + seg >= target and len(result) < count:
            t = (target - acc) / seg
            q = (
                prev[0] + (current[0] - prev[0]) * t,
                prev[1] + (current[1] - prev[1]) * t,
            )
            result.append(q)
            prev = q
            seg = _dist(prev, current)
            acc = 0.0
            target = step
        acc += seg
        prev = current
    while len(result) < count:
        result.append(points[-1])
    return result


def _smooth(points: Sequence[Point], window: int = 3) -> list[Point]:
    """3 点滑动平均，端点保留；只用于残差，不用于取角。"""

    half = window // 2
    last = len(points) - 1
    result: list[Point] = []
    for index in range(len(points)):
        sx = 0.0
        sy = 0.0
        n = 0
        for other in range(max(0, index - half), min(last, index + half) + 1):
            sx += points[other][0]
            sy += points[other][1]
            n += 1
        result.append((sx / n, sy / n))
    result[0] = points[0]
    result[last] = points[last]
    return result


def _perp_dist(point: Point, start: Point, end: Point) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return _dist(point, start)
    return abs((point[0] - start[0]) * dy - (point[1] - start[1]) * dx) / length


def _rdp(points: Sequence[Point], eps: float) -> list[Point]:
    """迭代版 Ramer–Douglas–Peucker；2000 点输入也不会触发递归上限。"""

    if len(points) < 3:
        return list(points)
    keep = [False] * len(points)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(points) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        a = points[start]
        b = points[end]
        farthest = -1.0
        index = -1
        for cursor in range(start + 1, end):
            distance = _perp_dist(points[cursor], a, b)
            if distance > farthest:
                farthest = distance
                index = cursor
        if farthest > eps and index > start:
            keep[index] = True
            stack.append((start, index))
            stack.append((index, end))
    return [point for point, kept in zip(points, keep) if kept]


def _closed_corners(points: Sequence[Point], eps: float) -> list[Point]:
    """闭环先在离起点最远处断开再分别 RDP，避免首尾重合的退化弦。"""

    index = 1
    best = -1.0
    origin = points[0]
    for cursor in range(1, len(points)):
        distance = _dist(points[cursor], origin)
        if distance > best:
            best = distance
            index = cursor
    head = list(points[: index + 1])
    tail = list(points[index:]) + [points[0]]
    corners = _rdp(head, eps) + _rdp(tail, eps)[1:-1]
    merged: list[Point] = []
    for corner in corners:
        if not merged or _dist(merged[-1], corner) >= eps * 2:
            merged.append(corner)
    if len(merged) > 2 and _dist(merged[0], merged[-1]) < eps * 2:
        merged.pop()
    return merged


# -- 形状拟合 -----------------------------------------------------------


def _line_fit(
    points: Sequence[Point],
) -> tuple[Point, Point, float, float, float] | None:
    """最小二乘主方向直线：端点、归一化残差、直度、弦长。"""

    count = len(points)
    if count < 2:
        return None
    mx = sum(point[0] for point in points) / count
    my = sum(point[1] for point in points) / count
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in points:
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    angle = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    dx = math.cos(angle)
    dy = math.sin(angle)
    t_min = math.inf
    t_max = -math.inf
    for x, y in points:
        t = (x - mx) * dx + (y - my) * dy
        t_min = min(t_min, t)
        t_max = max(t_max, t)
    a = (mx + dx * t_min, my + dy * t_min)
    b = (mx + dx * t_max, my + dy * t_max)
    length = max(_dist(a, b), 1e-9)
    squared = 0.0
    for point in points:
        offset = _perp_dist(point, a, b)
        squared += offset * offset
    residual = math.sqrt(squared / count) / length
    straight = _dist(points[0], points[-1]) / max(_path_len(points), 1e-9)
    return a, b, residual, straight, length


def _fit_line(
    points: Sequence[Point], thresholds: SketchThresholds
) -> SketchCandidate | None:
    fit = _line_fit(points)
    if fit is None:
        return None
    a, b, residual, straight, _length = fit
    if residual > thresholds.line_err or straight < thresholds.line_straight:
        return None
    return SketchCandidate(
        "line", _DEFAULT_LABELS["line"], (a, b), residual, thresholds.line_err, 1.0
    )


def _fit_ellipse(
    points: Sequence[Point], thresholds: SketchThresholds
) -> SketchCandidate | None:
    x0, y0, x1, y1 = _percentile_box(points, 0.02)
    width = x1 - x0
    height = y1 - y0
    if width < 1e-6 or height < 1e-6:
        return None
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    rx = width / 2.0
    ry = height / 2.0
    squared = 0.0
    for x, y in points:
        radial = math.hypot((x - cx) / rx, (y - cy) / ry) - 1.0
        squared += radial * radial
    residual = math.sqrt(squared / len(points))
    ratio = min(rx, ry) / max(rx, ry)
    circle = ratio >= thresholds.circle_snap_ratio
    if circle:
        radius = (rx + ry) / 2.0
        rx = radius
        ry = radius
    if residual > thresholds.ellipse_err:
        return None
    label = "圆形" if circle else _DEFAULT_LABELS["ellipse"]
    return SketchCandidate(
        "ellipse",
        label,
        ((cx - rx, cy - ry), (cx + rx, cy + ry)),
        residual,
        thresholds.ellipse_err,
        _COMPLEXITY["ellipse"],
    )


def _dist_to_rect(point: Point, box: tuple[float, float, float, float]) -> float:
    left, top, right, bottom = box
    dx = max(left - point[0], point[0] - right, 0.0)
    dy = max(top - point[1], point[1] - bottom, 0.0)
    if dx == 0.0 and dy == 0.0:
        return min(point[0] - left, right - point[0], point[1] - top, bottom - point[1])
    return math.hypot(dx, dy)


def _quad_area(corners: Sequence[Point]) -> float:
    area = 0.0
    for index in range(4):
        x1, y1 = corners[index]
        x2, y2 = corners[(index + 1) % 4]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _fit_rect(
    points: Sequence[Point],
    corners: Sequence[Point],
    diagonal: float,
    thresholds: SketchThresholds,
) -> SketchCandidate | None:
    if len(corners) < 4 or len(corners) > 8:
        return None
    count = len(corners)
    best: SketchCandidate | None = None
    best_area = 0.0
    for a in range(count):
        for b in range(a + 1, count):
            for c in range(b + 1, count):
                for d in range(c + 1, count):
                    quad = [corners[a], corners[b], corners[c], corners[d]]
                    cx = sum(point[0] for point in quad) / 4.0
                    cy = sum(point[1] for point in quad) / 4.0
                    ordered = sorted(
                        quad,
                        key=lambda point: math.atan2(point[1] - cy, point[0] - cx),
                    )
                    ok = True
                    max_tilt = 0.0
                    for index in range(4):
                        pa = ordered[index]
                        pb = ordered[(index + 1) % 4]
                        pc = ordered[(index + 2) % 4]
                        e1x, e1y = pb[0] - pa[0], pb[1] - pa[1]
                        e2x, e2y = pc[0] - pb[0], pc[1] - pb[1]
                        l1 = math.hypot(e1x, e1y)
                        l2 = math.hypot(e2x, e2y)
                        if (
                            l1 < diagonal * thresholds.rect_min_edge_ratio
                            or l2 < diagonal * thresholds.rect_min_edge_ratio
                        ):
                            ok = False
                            break
                        cosine = (e1x * e2x + e1y * e2y) / (l1 * l2)
                        angle = math.degrees(math.acos(min(1.0, max(-1.0, cosine))))
                        if abs(angle - 90.0) > thresholds.rect_angle_tol_deg:
                            ok = False
                            break
                        edge_angle = math.degrees(math.atan2(e1y, e1x))
                        tilt = abs(((edge_angle % 90.0) + 90.0) % 90.0)
                        max_tilt = max(max_tilt, min(tilt, 90.0 - tilt))
                    if not ok or max_tilt > thresholds.rect_tilt_deg:
                        continue
                    bx0, by0, bx1, by1 = _bbox(ordered)
                    box = (bx0, by0, bx1, by1)
                    squared = 0.0
                    for point in points:
                        offset = _dist_to_rect(point, box)
                        squared += offset * offset
                    residual = math.sqrt(squared / len(points)) / diagonal
                    if residual > thresholds.rect_err:
                        continue
                    area = _quad_area(ordered)
                    if best is not None and area <= best_area:
                        continue
                    width = bx1 - bx0
                    height = by1 - by0
                    ratio = min(width, height) / max(width, height)
                    best = SketchCandidate(
                        "rect",
                        "正方形" if ratio >= 0.9 else _DEFAULT_LABELS["rect"],
                        ((bx0, by0), (bx1, by1)),
                        residual,
                        thresholds.rect_err,
                        _COMPLEXITY["rect"],
                    )
                    best_area = area
    return best


def _fit_arrow(
    points: Sequence[Point],
    raw: Sequence[Point],
    thresholds: SketchThresholds,
    *,
    closed: bool,
) -> SketchCandidate | None:
    # 主轴由 PCA 定方向，与起笔方向无关；必须两个朝向都试，
    # 否则只有指向 ±x 正方向的箭头能识别（反向画法会漏）。
    for ordered in (list(points), list(reversed(points))):
        fit = _line_fit(ordered)
        if fit is None:
            continue
        pa, pb, _residual, _straight, length = fit
        if length < 20.0:
            continue
        for a, b in ((pa, pb), (pb, pa)):
            candidate = _arrow_in_direction(
                ordered, a, b, length, raw, thresholds, closed=closed
            )
            if candidate is not None:
                return candidate
    return None


def _fold_back(projections: Sequence[float], fold: float) -> bool:
    """笔迹是否在轴上折返。

    先把轴向对齐到笔迹的净推进方向：`_fit_arrow` 会正反、首尾都试一遍，其中一半组合
    t 是单调递减的，不对齐的话这里会恒为真。对齐后看 t 是否从历史最高点回撤 ≥ ``fold``。
    """

    if len(projections) < 2:
        return False
    walk = (
        [1.0 - value for value in projections]
        if projections[-1] < projections[0]
        else projections
    )
    highest = -math.inf
    for value in walk:
        if value < highest - fold:
            return True
        highest = max(highest, value)
    return False


def _arrow_in_direction(
    ordered: Sequence[Point],
    a: Point,
    b: Point,
    length: float,
    raw: Sequence[Point],
    thresholds: SketchThresholds,
    *,
    closed: bool,
) -> SketchCandidate | None:
    dir_x = (b[0] - a[0]) / length
    dir_y = (b[1] - a[1]) / length
    nrm_x = -dir_y
    nrm_y = dir_x
    body_squared = 0.0
    body_count = 0
    head_pos = 0.0
    head_neg = 0.0
    tail_spread = 0.0
    projections: list[float] = []
    for point in ordered:
        t = ((point[0] - a[0]) * dir_x + (point[1] - a[1]) * dir_y) / length
        d = (point[0] - a[0]) * nrm_x + (point[1] - a[1]) * nrm_y
        projections.append(t)
        if t <= 0.72:
            body_squared += d * d
            body_count += 1
        else:
            head_pos = max(head_pos, d)
            head_neg = min(head_neg, d)
        if t <= 0.15:
            # 尾端必须贴近轴线；若另一头也张开了倒钩（双向箭头），
            # 这里会超过单个倒钩的幅度，交给折线兜底。
            tail_spread = max(tail_spread, abs(d))
    body_err = math.sqrt(body_squared / max(body_count, 1)) / length
    span = (head_pos - head_neg) / length
    head_px = max(head_pos, -head_neg)
    noise_px = body_err * length
    noise_ratio = (
        thresholds.arrow_head_noise_closed if closed else thresholds.arrow_head_noise
    )
    if (
        body_err <= thresholds.arrow_body_err
        and tail_spread / length <= thresholds.arrow_tail_max
        and head_px / length >= thresholds.arrow_side_min
        and head_px >= max(thresholds.arrow_side_px, noise_ratio * noise_px)
        and thresholds.arrow_span_min <= span <= thresholds.arrow_span_max
        and _fold_back(projections, thresholds.arrow_fold)
    ):
        return SketchCandidate(
            "arrow",
            _DEFAULT_LABELS["arrow"],
            _arrow_endpoints(raw, a, b),
            body_err,
            thresholds.arrow_body_err,
            _COMPLEXITY["arrow"],
        )
    return None


def _arrow_endpoints(
    points: Sequence[Point], a: Point, b: Point
) -> tuple[Point, Point]:
    """用未平滑的原始点取端点：平滑会把尖角平均掉 3~4px。"""

    dir_x = (b[0] - a[0]) / max(_dist(a, b), 1e-9)
    dir_y = (b[1] - a[1]) / max(_dist(a, b), 1e-9)
    length = max(_dist(a, b), 1e-9)
    body = [
        point
        for point in points
        if ((point[0] - a[0]) * dir_x + (point[1] - a[1]) * dir_y) / length <= 0.72
    ]
    fit = _line_fit(body)
    if fit is None:
        return a, b
    fa, fb, _residual, _straight, _length = fit
    ax = (fb[0] - fa[0]) / max(_dist(fa, fb), 1e-9)
    ay = (fb[1] - fa[1]) / max(_dist(fa, fb), 1e-9)
    low_point = min(
        points, key=lambda point: (point[0] - fa[0]) * ax + (point[1] - fa[1]) * ay
    )
    high_point = max(
        points, key=lambda point: (point[0] - fa[0]) * ax + (point[1] - fa[1]) * ay
    )
    # 保持「尾 → 尖」：原 b 端是箭头尖，按它在主轴上的朝向决定点序。
    if (b[0] - fa[0]) * ax + (b[1] - fa[1]) * ay >= (a[0] - fa[0]) * ax + (
        a[1] - fa[1]
    ) * ay:
        return low_point, high_point
    return high_point, low_point


def _fallback(points: Sequence[Point], diagonal: float, max_points: int) -> list[Point]:
    eps = max(2.0, 0.02 * diagonal)
    simplified = _rdp(points, eps)
    guard = 0
    while len(simplified) > max_points and guard < 40:
        eps *= 1.5
        simplified = _rdp(points, eps)
        guard += 1
    if len(simplified) > max_points:
        simplified = simplified[:max_points]
    return simplified


def _none(reason: str, *, closed: bool = False, diagonal: float = 0.0) -> SketchResult:
    return SketchResult("none", "", (), 1.0, closed, float(diagonal), (), reason)


# -- 角度吸附 -----------------------------------------------------------


def _snap_axis(a: Point, b: Point, tol_deg: float) -> tuple[Point, Point]:
    """把直笔的轴吸附到最近的 0°/90°；超出 ``tol_deg`` 或退化为点时原样返回。

    锚点取两端点中点（落在最小二乘拟合线上），端点取原端点在量化轴上的投影，
    因此吸附只"掰直"不平移；长度按 cos(偏差角) 微缩（≤0.5%），尾→尖的点序不变。
    """

    if tol_deg <= 0.0:
        return a, b
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    if math.hypot(dx, dy) < 1e-9:
        return a, b
    angle = math.degrees(math.atan2(dy, dx))
    target = round(angle / 90.0) * 90.0
    if abs(angle - target) > tol_deg:
        return a, b
    radians = math.radians(target)
    ux = math.cos(radians)
    uy = math.sin(radians)
    mx = (a[0] + b[0]) / 2.0
    my = (a[1] + b[1]) / 2.0

    def project(point: Point) -> Point:
        t = (point[0] - mx) * ux + (point[1] - my) * uy
        return (mx + ux * t, my + uy * t)

    return project(a), project(b)


def _snap_candidate(
    candidate: SketchCandidate, thresholds: SketchThresholds
) -> SketchCandidate:
    """只对直笔（直线/箭头）做角度吸附；无变化时返回原对象。"""

    if candidate.kind not in {"line", "arrow"} or len(candidate.points) != 2:
        return candidate
    snapped = _snap_axis(
        candidate.points[0], candidate.points[1], thresholds.snap_angle_deg
    )
    if snapped == candidate.points:
        return candidate
    return replace(candidate, points=snapped)


def _clean(raw: Iterable[object]) -> list[Point]:
    cleaned: list[Point] = []
    for item in raw:
        try:
            x, y = item  # type: ignore[misc]
            x = float(x)
            y = float(y)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            cleaned.append((x, y))
        if len(cleaned) >= 20000:
            break
    return cleaned


def recognize_sketch(
    points_px: Sequence[Point],
    *,
    thresholds: SketchThresholds = DEFAULT_THRESHOLDS,
) -> SketchResult:
    """识别一条视口像素笔迹；任何输入都不抛异常，结果确定。"""

    try:
        return _recognize(points_px, thresholds)
    except (ArithmeticError, ValueError, TypeError):
        # 极端输入（溢出/精度）兜底为“未识别”，绝不向 GUI 线程抛异常。
        return _none("笔迹无法识别")


def _recognize(
    points_px: Sequence[Point], thresholds: SketchThresholds
) -> SketchResult:
    cleaned = _clean(points_px)
    if len(cleaned) < 2:
        return _none("笔迹太短")
    x0, y0, x1, y1 = _bbox(cleaned)
    diagonal = math.hypot(x1 - x0, y1 - y0)
    input_length = _path_len(cleaned)
    if (
        not math.isfinite(diagonal)
        or not math.isfinite(input_length)
        or diagonal > _MAX_DIAGONAL_PX
    ):
        return _none("笔迹无法识别")

    raw = _densify(cleaned, 6.0)
    if len(raw) < 3:
        return _none("笔迹太短")
    total_length = _path_len(raw)
    if diagonal < thresholds.min_diagonal_px or total_length < thresholds.min_path_px:
        return _none("笔迹太小（视为误触）", diagonal=diagonal)

    resampled = _resample(raw, thresholds.resample_n)
    if resampled is None:
        return _none("笔迹太短", diagonal=diagonal)

    gap_ratio = _dist(resampled[0], resampled[-1]) / max(total_length, 1e-9)
    closed = gap_ratio <= thresholds.close_gap_ratio
    eps = max(2.0, 0.02 * diagonal)
    corners = _closed_corners(resampled, eps) if closed else _rdp(resampled, eps)
    smoothed = _smooth(resampled, 3)
    loop = [*smoothed, smoothed[0]] if closed else smoothed

    candidates: list[SketchCandidate] = []
    if closed:
        ellipse = _fit_ellipse(loop, thresholds)
        if ellipse is not None:
            candidates.append(ellipse)
        rect = _fit_rect(loop, corners, diagonal, thresholds)
        if rect is not None:
            candidates.append(rect)
        if not candidates:
            # 头部回卷会让首尾靠近（closed=True），圆/矩形都不成立时再试箭头。
            # line 不试：闭合蕴含 straight ≤ close_gap_ratio < line_straight，恒不成立。
            arrow = _fit_arrow(smoothed, raw, thresholds, closed=True)
            if arrow is not None:
                candidates.append(arrow)
    else:
        line = _fit_line(smoothed, thresholds)
        if line is not None:
            candidates.append(line)
        arrow = _fit_arrow(smoothed, raw, thresholds, closed=False)
        if arrow is not None:
            candidates.append(arrow)

    if not candidates:
        fallback = _fallback(raw, diagonal, thresholds.max_points)
        if len(fallback) < 2:
            return _none("笔迹太短", closed=closed, diagonal=diagonal)
        return SketchResult(
            "polyline",
            _DEFAULT_LABELS["polyline"],
            tuple((float(x), float(y)) for x, y in fallback),
            1.0,
            closed,
            float(diagonal),
            (),
            "未识别为标准形状",
        )

    ordered = tuple(sorted(candidates, key=lambda item: (item.score, item.complexity)))
    winner = arbitrate(ordered, tie_margin=thresholds.tie_margin) or ordered[0]
    snapped = _snap_candidate(winner, thresholds)
    if snapped is not winner:
        ordered = tuple(snapped if item is winner else item for item in ordered)
        winner = snapped
    return SketchResult(
        winner.kind,
        winner.label,
        winner.points,
        winner.score,
        closed,
        float(diagonal),
        ordered,
        "",
    )
