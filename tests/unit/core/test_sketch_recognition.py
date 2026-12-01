"""自由笔迹识别核心的确定性单测（零 Qt，固定种子）。"""

from __future__ import annotations

import math
import random
import time
from dataclasses import replace

import pytest

from src.core.report_annotation import MAX_POLYLINE_POINTS
from src.core.sketch_recognition import (
    DEFAULT_THRESHOLDS,
    SketchCandidate,
    arbitrate,
    recognize_sketch,
)
from tests.fixtures import sketch_factory as F

VALID_KINDS = {"line", "ellipse", "rect", "arrow", "polyline", "none"}
TWO_POINT_KINDS = {"line", "ellipse", "rect", "arrow"}


def _endpoint_error(points, expected) -> float:
    """两个端点与期望的最近配对距离（端点顺序不作契约）。"""

    (px, py), (qx, qy) = points
    (ex0, ey0), (ex1, ey1) = expected
    direct = max(math.dist((px, py), (ex0, ey0)), math.dist((qx, qy), (ex1, ey1)))
    swapped = max(math.dist((px, py), (ex1, ey1)), math.dist((qx, qy), (ex0, ey0)))
    return min(direct, swapped)


# -- 直线 ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "start", "end", "kwargs", "tolerance"),
    [
        ("水平", (90.0, 250.0), (520.0, 250.0), {}, 2.0),
        ("垂直", (300.0, 60.0), (300.0, 320.0), {}, 2.0),
        ("斜线", (90.0, 250.0), (520.0, 110.0), {}, 2.0),
        ("40px 短线", (200.0, 200.0), (240.0, 228.0), {"n": 30, "jitter": 0.5}, 2.0),
    ],
)
def test_line_variants(name, start, end, kwargs, tolerance) -> None:
    result = recognize_sketch(F.stroke_line(start, end, seed=0, **kwargs))

    assert result.kind == "line", name
    assert result.label == "直线"
    assert len(result.points) == 2
    assert _endpoint_error(result.points, (start, end)) <= tolerance
    assert result.closed is False
    assert 0.0 <= result.score <= 1.0


def test_two_point_quick_swipe_is_densified_into_a_line() -> None:
    # 计划 §3.1.2 写「<3 点 → none」，但插值在第 2 步、先于门限：
    # 两个真实采样点仍应还原成直线（v2 参考实现同样如此）。
    result = recognize_sketch([(100.0, 200.0), (400.0, 120.0)])

    assert result.kind == "line"
    assert _endpoint_error(result.points, ((100.0, 200.0), (400.0, 120.0))) <= 2.0


def test_three_point_fast_swipe_is_densified_into_a_line() -> None:
    result = recognize_sketch([(100.0, 200.0), (250.0, 160.0), (400.0, 120.0)])

    assert result.kind == "line"
    assert _endpoint_error(result.points, ((100.0, 200.0), (400.0, 120.0))) <= 2.0


# -- 圆 / 椭圆 ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "kwargs", "expected_label", "radius"),
    [
        ("整圆", {"sweep": 1.0}, "圆形", 95.0),
        ("缺口 10%", {"sweep": 0.90}, "圆形", 95.0),
        ("r=30", {"n": 50}, "圆形", 30.0),
        ("扁椭圆 0.6", {"squash": 0.6}, "椭圆", 95.0),
    ],
)
def test_circle_and_ellipse(name, kwargs, expected_label, radius) -> None:
    radius_in = radius if name == "r=30" else 95.0
    result = recognize_sketch(F.stroke_circle(300, 170, radius_in, seed=0, **kwargs))

    assert result.kind == "ellipse", name
    assert result.label == expected_label
    assert len(result.points) == 2
    assert result.closed is True
    if expected_label == "圆形":
        (x0, y0), (x1, y1) = result.points
        measured = (abs(x1 - x0) + abs(y1 - y0)) / 4.0
        assert abs(measured - radius) / radius <= 0.03


# -- 矩形 ---------------------------------------------------------------


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_rect_from_each_corner(index) -> None:
    result = recognize_sketch(
        F.stroke_rect(210, 80, 180, 180, n=22, start="corner", index=index, seed=0)
    )

    assert result.kind == "rect"
    assert result.label == "正方形"
    assert _endpoint_error(result.points, ((210.0, 80.0), (390.0, 260.0))) <= 3.0


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_rect_from_each_edge_midpoint(index) -> None:
    result = recognize_sketch(
        F.stroke_rect(210, 80, 180, 180, n=22, start="edge", index=index, seed=0)
    )

    assert result.kind == "rect"
    assert _endpoint_error(result.points, ((210.0, 80.0), (390.0, 260.0))) <= 3.0


@pytest.mark.parametrize(
    ("side", "jitter", "n"),
    [
        (60.0, 1.0, 8),
        (90.0, 1.5, 11),
        (140.0, 1.5, 18),
        (200.0, 1.5, 25),
    ],
)
def test_rect_sizes(side, jitter, n) -> None:
    x = 300.0 - side / 2.0
    y = 170.0 - side / 2.0
    result = recognize_sketch(
        F.stroke_rect(x, y, side, side, n=n, jitter=jitter, seed=0)
    )

    assert result.kind == "rect"
    assert result.label == "正方形"
    assert _endpoint_error(result.points, ((x, y), (x + side, y + side))) <= 3.0


def test_elongated_rect_label() -> None:
    result = recognize_sketch(F.stroke_rect(150, 100, 320, 140, n=24, seed=0))

    assert result.kind == "rect"
    assert result.label == "矩形"
    assert _endpoint_error(result.points, ((150.0, 100.0), (470.0, 240.0))) <= 3.0


# -- 箭头 ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "tail", "tip"),
    [
        ("正向", (100.0, 240.0), (500.0, 120.0)),
        ("反向画法", (500.0, 120.0), (100.0, 240.0)),
        ("竖直", (300.0, 60.0), (300.0, 320.0)),
    ],
)
def test_arrow_keeps_tail_to_tip_order(name, tail, tip) -> None:
    result = recognize_sketch(F.stroke_arrow(tail, tip, seed=0))

    assert result.kind == "arrow", name
    assert len(result.points) == 2
    start, end = result.points
    assert math.dist(start, tail) <= 3.0
    assert math.dist(end, tip) <= 3.0
    assert result.closed is False


def test_reversed_traversal_is_still_an_arrow() -> None:
    result = recognize_sketch(
        F.stroke_arrow((100.0, 240.0), (500.0, 120.0), seed=0)[::-1]
    )

    assert result.kind == "arrow"
    assert math.dist(result.points[0], (100.0, 240.0)) <= 3.0
    assert math.dist(result.points[1], (500.0, 120.0)) <= 3.0


def test_arrow_side_bounds() -> None:
    # 工厂的 head 参数：倒钩后撤 head×轴长、左右各偏 head×0.5×轴长（轴长≈415px）。
    # head=0.06 → 强侧 0.035、展幅 0.060，通过；
    # head=0.045 → 强侧 0.026 低于 0.03，此时展幅 0.045 已过下界、侧向 11px 也高于 6px 地板，
    # 拒绝的唯一原因是强侧不足。
    wide = recognize_sketch(
        F.stroke_arrow((100.0, 240.0), (500.0, 120.0), head=0.06, seed=0)
    )
    narrow = recognize_sketch(
        F.stroke_arrow((100.0, 240.0), (500.0, 120.0), head=0.045, seed=0)
    )

    assert wide.kind == "arrow"
    assert narrow.kind == "polyline"


def test_real_hand_drawn_arrows_are_recognized() -> None:
    # 6 条真实手绘样本：两侧倒钩严重不对称（弱侧可低至 1%），第 6 条头部回卷使首尾靠近。
    # 它们来自预览标记的探测页，是召回回归的基线。
    for index, points in enumerate(F.PREVIEW_ARROW_SAMPLES, 1):
        result = recognize_sketch(points)

        assert result.kind == "arrow", f"样本 #{index}"
        assert len(result.points) == 2, f"样本 #{index}"


def test_arrow_requires_fold_back() -> None:
    # T 形头：倒钩沿法向展开，轴向投影不折返 → 不判箭头。
    result = recognize_sketch(
        F.stroke_polyline(
            [(100.0, 240.0), (460.0, 240.0), (460.0, 180.0), (460.0, 300.0)],
            n=20,
            seed=0,
        )
    )

    assert result.kind != "arrow"


def test_single_sided_barb_is_arrow() -> None:
    # 单侧倒钩（⇀）：不再要求两侧都有倒钩（真实样本弱侧可低至 1% 轴长）。
    result = recognize_sketch(
        F.stroke_polyline([(100.0, 200.0), (400.0, 120.0), (330.0, 80.0)], n=25, seed=0)
    )

    assert result.kind == "arrow"


def test_thin_loop_is_not_arrow() -> None:
    # 细长闭环（去程折回、回程外凸）：倒钩幅度未显著高于杆身噪声 → 折线。
    out = [(100.0 + 300.0 * i / 30, 200.0) for i in range(31)]
    back = [(400.0 - 300.0 * i / 30, 212.0) for i in range(1, 31)]
    result = recognize_sketch(F.stroke_polyline(out + back, n=1, jitter=0.8, seed=0))

    assert result.kind == "polyline"


def test_closed_stroke_falls_back_to_arrow() -> None:
    # 第 6 条真实样本头部回卷，首尾靠近被判闭合；圆/矩形都不成立时兜底试箭头。
    result = recognize_sketch(F.PREVIEW_ARROW_SAMPLES[5])

    assert result.closed is True
    assert result.kind == "arrow"


def test_bowed_line_is_not_arrow() -> None:
    # 20px 弓形（5% 轴长）不是箭头：回折判定要对齐净推进方向才不会误触发。
    bowed = [
        (80.0 + 400.0 * i / 40, 320.0 - 80.0 * (i / 40) * (1 - i / 40))
        for i in range(41)
    ]
    result = recognize_sketch(F.stroke_polyline(bowed, n=1, jitter=1.5, seed=3))

    assert result.kind != "arrow"


def test_short_line_with_small_hook_is_not_arrow() -> None:
    # 80px 短笔 + 5px 回钩（侧向 3.4px）：低于 4px 侧向地板 → 折线。
    # 回钩到 8px（侧向 5px）时会判箭头，与"小箭头"几何同构，属已知行为。
    result = recognize_sketch(
        F.stroke_polyline(
            [(100.0, 200.0), (180.0, 200.0), (176.5, 196.5)], n=26, seed=0
        )
    )

    assert result.kind != "arrow"


def test_small_arrow_with_five_px_head_is_arrow() -> None:
    # 50px 杆 + 侧向约 5px 的头部：真实小标注的尺寸，4px 地板下必须认（6px 地板会漏）。
    result = recognize_sketch(
        F.stroke_arrow((100.0, 100.0), (140.0, 130.0), head=0.2, seed=0)
    )

    assert result.kind == "arrow"


def test_short_arrow_with_small_head() -> None:
    result = recognize_sketch(
        F.stroke_arrow((150.0, 220.0), (370.0, 140.0), head=0.15, seed=0)
    )

    assert result.kind == "arrow"


# -- 角度吸附 -----------------------------------------------------------


def test_line_snaps_to_horizontal_within_tolerance() -> None:
    # 画成 -2.1°，落在 6° 容差内 → 必须正好水平，且不整体平移。
    result = recognize_sketch(F.stroke_line((100.0, 260.0), (500.0, 245.0), seed=0))

    assert result.kind == "line"
    (x0, y0), (x1, y1) = result.points
    assert y0 == y1
    assert x0 == pytest.approx(100.0, abs=3.0)
    assert x1 == pytest.approx(500.0, abs=3.0)
    # 吸附线的纵向位置 = 笔迹拟合线的位置（≈ 端点中点 252.5），不能跳走。
    assert y0 == pytest.approx(252.5, abs=1.0)


def test_line_snaps_to_vertical_within_tolerance() -> None:
    # 画成 91.3° → 吸附成 90°。
    result = recognize_sketch(F.stroke_line((320.0, 80.0), (312.0, 420.0), seed=0))

    assert result.kind == "line"
    (x0, y0), (x1, y1) = result.points
    assert x0 == x1
    # 直线端点顺序不作契约，比较排序后的纵坐标。
    assert min(y0, y1) == pytest.approx(80.0, abs=3.0)
    assert max(y0, y1) == pytest.approx(420.0, abs=3.0)


def test_line_keeps_slope_beyond_tolerance() -> None:
    # -8.5° 超出容差 → 原样保留，不得被掰直。
    result = recognize_sketch(F.stroke_line((100.0, 260.0), (500.0, 200.0), seed=0))

    assert result.kind == "line"
    (x0, y0), (x1, y1) = result.points
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    assert angle == pytest.approx(-8.5, abs=0.6)


def test_forty_five_degree_line_is_not_snapped() -> None:
    # 只吸附 0°/90°：45° 附近不参与量化。
    result = recognize_sketch(F.stroke_line((100.0, 380.0), (460.0, 20.0), seed=0))

    assert result.kind == "line"
    (x0, y0), (x1, y1) = result.points
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    assert abs(abs(angle) - 45.0) <= 0.5


def test_arrow_axis_snaps_without_losing_tail_to_tip_order() -> None:
    result = recognize_sketch(F.stroke_arrow((100.0, 240.0), (500.0, 225.0), seed=0))

    assert result.kind == "arrow"
    tail, tip = result.points
    assert tail[1] == tip[1]  # 轴被吸附成水平
    assert math.dist((tail[0], 232.5), (100.0, 232.5)) <= 3.0
    assert math.dist((tip[0], 232.5), (500.0, 232.5)) <= 3.0
    assert tip[0] > tail[0]  # 尾 → 尖 的点序不变


def test_snap_can_be_disabled_via_thresholds() -> None:
    points = F.stroke_line((100.0, 260.0), (500.0, 245.0), seed=0)

    result = recognize_sketch(
        points, thresholds=replace(DEFAULT_THRESHOLDS, snap_angle_deg=0.0)
    )

    assert result.kind == "line"
    (x0, y0), (x1, y1) = result.points
    assert y0 != y1


# -- 兜底 ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "make"),
    [
        (
            "zigzag",
            lambda: F.stroke_polyline(
                [(90 + 44 * i, 120 + (110 if i % 2 else 0)) for i in range(11)],
                n=8,
                seed=0,
            ),
        ),
        ("螺旋", lambda: F.stroke_spiral(300, 170, seed=0)),
        ("半圆", lambda: F.stroke_circle(300, 170, 95, sweep=0.5, n=45, seed=0)),
        (
            "三角形",
            lambda: F.stroke_polyline(
                [(300, 60), (420, 250), (180, 250), (300, 60)], n=20, seed=0
            ),
        ),
        (
            "对勾",
            lambda: F.stroke_polyline(
                [(100, 150), (180, 230), (320, 60)], n=20, seed=0
            ),
        ),
        ("字母 U", lambda: F.stroke_u_letter(300, 170, seed=0)),
        (
            "双向箭头",
            lambda: F.stroke_double_arrow((120, 240), (480, 120), seed=0),
        ),
        (
            "圆角矩形",
            lambda: F.stroke_rounded_rect(200, 120, 200, 120, seed=0),
        ),
    ],
)
def test_fallbacks_stay_polyline(name, make) -> None:
    result = recognize_sketch(make())

    assert result.kind == "polyline", name
    assert 2 <= len(result.points) <= MAX_POLYLINE_POINTS
    assert all(math.isfinite(value) for point in result.points for value in point)
    assert result.score == 1.0
    assert result.candidates == ()


# -- 边界 ---------------------------------------------------------------


def test_gap_ratio_boundary_uses_twelve_percent() -> None:
    # 缺口 10% 周长（弦/路径 ≈0.11）→ 闭合；14%（≈0.15）→ 开放兜底。
    closed = recognize_sketch(F.stroke_circle(300, 170, 95, sweep=0.90, seed=0))
    open_stroke = recognize_sketch(F.stroke_circle(300, 170, 95, sweep=0.86, seed=0))

    assert closed.kind == "ellipse"
    assert closed.closed is True
    assert open_stroke.kind == "polyline"
    assert open_stroke.closed is False


def test_axis_ratio_snaps_circle_at_ninety_percent() -> None:
    flatter = recognize_sketch(F.stroke_circle(300, 170, 110, squash=0.89, seed=0))
    rounder = recognize_sketch(F.stroke_circle(300, 170, 110, squash=0.91, seed=0))

    assert flatter.kind == "ellipse"
    assert flatter.label == "椭圆"
    assert rounder.kind == "ellipse"
    assert rounder.label == "圆形"


def test_rotated_square_falls_back_beyond_tilt_limit() -> None:
    # 设计口径：轴对齐残差 + 15° 倾角门限。14°/16° 的中间态在合成
    # 抖动下没有余量（14° 的 AABB 残差已≈0.07），这里用 0°/20° 锁定
    # 「对齐 → 矩形」「明显斜置 → 兜底」两端。
    points = F.stroke_rect(200, 70, 200, 200, n=25, seed=0)
    angle = math.radians(20.0)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotated = [
        (
            300 + (x - 300) * cos_a - (y - 170) * sin_a,
            170 + (x - 300) * sin_a + (y - 170) * cos_a,
        )
        for x, y in points
    ]

    assert recognize_sketch(points).kind == "rect"
    assert recognize_sketch(rotated).kind == "polyline"


# -- 仲裁 ---------------------------------------------------------------


def _candidate(kind: str, residual: float, limit: float, complexity: float):
    return SketchCandidate(
        kind, kind, ((0.0, 0.0), (1.0, 1.0)), residual, limit, complexity
    )


def test_arbitrate_compares_score_not_raw_residual() -> None:
    # 原始残差选 A（0.030 < 0.050），归一化 score 选 B（0.50 < 0.857）。
    a = _candidate("arrow", residual=0.030, limit=0.035, complexity=1.2)
    b = _candidate("rect", residual=0.050, limit=0.100, complexity=1.5)

    assert a.score > b.score
    assert arbitrate((a, b)) is b


def test_arbitrate_prefers_simpler_within_tie_margin() -> None:
    complex_first = _candidate("rect", residual=0.050, limit=0.100, complexity=1.5)
    simple_second = _candidate("line", residual=0.054, limit=0.100, complexity=1.0)

    assert arbitrate((complex_first, simple_second)) is simple_second


def test_arbitrate_keeps_clear_winner_and_handles_empty() -> None:
    best = _candidate("line", residual=0.010, limit=0.035, complexity=1.0)
    worse_simple = _candidate("ellipse", residual=0.090, limit=0.100, complexity=1.25)

    assert arbitrate((best, worse_simple)) is best
    assert arbitrate(()) is None


# -- 结果不变量 ---------------------------------------------------------


def test_candidates_are_sorted_and_normalized() -> None:
    result = recognize_sketch(F.stroke_rect(210, 80, 180, 180, n=22, seed=0))

    assert result.kind == "rect"
    assert result.candidates
    scores = [candidate.score for candidate in result.candidates]
    assert scores == sorted(scores)
    assert all(0.0 <= score <= 1.0 for score in scores)
    assert all(candidate.residual <= candidate.limit for candidate in result.candidates)


def test_none_results_have_score_one_and_no_points() -> None:
    result = recognize_sketch([(10.0, 10.0), (12.0, 11.0)])

    assert result.kind == "none"
    assert result.points == ()
    assert result.score == 1.0
    assert result.reason


def test_same_input_is_deterministic() -> None:
    points = F.stroke_circle(300, 170, 95, seed=3)

    first = recognize_sketch(points)
    second = recognize_sketch(points)

    assert first == second


def test_two_point_kinds_always_emit_exactly_two_points() -> None:
    samples = [
        F.stroke_line((90, 250), (520, 110), seed=1),
        F.stroke_circle(300, 170, 95, seed=2),
        F.stroke_rect(210, 80, 180, 180, seed=3),
        F.stroke_arrow((100, 240), (500, 120), seed=4),
    ]

    for points in samples:
        result = recognize_sketch(points)
        assert result.kind in TWO_POINT_KINDS
        assert len(result.points) == 2
        assert all(math.isfinite(value) for point in result.points for value in point)


def test_random_polylines_never_raise_and_stay_legal() -> None:
    rng = random.Random(20261201)
    for _ in range(1000):
        count = rng.randint(0, 16)
        points = [
            (rng.uniform(-50.0, 650.0), rng.uniform(-50.0, 450.0)) for _ in range(count)
        ]
        result = recognize_sketch(points)

        assert result.kind in VALID_KINDS
        assert all(math.isfinite(value) for point in result.points for value in point)
        if result.kind == "polyline":
            assert 2 <= len(result.points) <= MAX_POLYLINE_POINTS
        elif result.kind in TWO_POINT_KINDS:
            assert len(result.points) == 2


@pytest.mark.parametrize(
    "points",
    [
        [],
        [(1.0, 2.0)],
        [(5.0, 5.0), (5.0, 5.0), (5.0, 5.0)],
        [(float("nan"), 1.0), (2.0, 3.0), (4.0, 5.0)],
        [(float("inf"), 0.0), (0.0, 1.0), (1.0, 2.0)],
        [(1e308, 1e308), (-1e308, -1e308), (0.0, 0.0)],
        [(0.0, 0.0), (1e-9, 1e-9), (2e-9, 2e-9)],
        [(0.0, 0.0), (10.0, 0.0)] * 400,
    ],
)
def test_hostile_inputs_never_raise(points) -> None:
    result = recognize_sketch(points)

    assert result.kind in VALID_KINDS
    assert all(math.isfinite(value) for point in result.points for value in point)


def test_two_thousand_points_stay_under_soft_budget() -> None:
    points = F.stroke_circle(300, 170, 95, n=2000, seed=1)

    start = time.perf_counter()
    result = recognize_sketch(points)
    elapsed = time.perf_counter() - start

    assert result.kind == "ellipse"
    assert elapsed < 0.5


def test_custom_thresholds_are_injectable() -> None:
    points = F.stroke_line((100.0, 200.0), (400.0, 200.0), seed=0)

    strict = recognize_sketch(
        points,
        thresholds=type(DEFAULT_THRESHOLDS)(line_err=1e-9, line_straight=1.0),
    )

    assert strict.kind == "polyline"


def test_six_hundred_points_under_component_budget() -> None:
    """组件路径的软护栏：600 点笔迹单次识别 <0.1s（不做 5ms 目标）。"""

    points = F.stroke_circle(300, 170, 95, n=600, seed=1)

    start = time.perf_counter()
    recognize_sketch(points)
    elapsed = time.perf_counter() - start

    assert elapsed < 0.1


def test_sparse_fast_swing_samples_stay_under_soft_budget() -> None:
    """极稀疏采样（相邻 600px）曾让补点/RDP 跑出秒级卡顿。"""

    points = [(0.0 if index % 2 else 600.0, 0.0) for index in range(2000)]

    start = time.perf_counter()
    result = recognize_sketch(points)
    elapsed = time.perf_counter() - start

    assert result.kind in VALID_KINDS
    assert elapsed < 0.5


def test_default_thresholds_are_locked() -> None:
    """阈值固化：调参必须显式改这里，避免识别行为被无意漂移。"""

    thresholds = DEFAULT_THRESHOLDS

    assert thresholds.resample_n == 160
    assert thresholds.min_diagonal_px == 12.0
    assert thresholds.min_path_px == 16.0
    assert thresholds.close_gap_ratio == 0.12
    assert thresholds.line_err == 0.035
    assert thresholds.line_straight == 0.90
    assert thresholds.ellipse_err == 0.10
    assert thresholds.circle_snap_ratio == 0.90
    assert thresholds.rect_err == 0.05
    assert thresholds.rect_tilt_deg == 15.0
    assert thresholds.rect_angle_tol_deg == 25.0
    assert thresholds.rect_min_edge_ratio == 0.12
    assert thresholds.arrow_body_err == 0.06
    assert thresholds.arrow_side_min == 0.03
    assert thresholds.arrow_side_px == 4.0
    assert thresholds.arrow_head_noise == 1.5
    assert thresholds.arrow_head_noise_closed == 3.0
    assert thresholds.arrow_tail_max == 0.055
    assert thresholds.arrow_fold == 0.02
    assert thresholds.arrow_span_min == 0.04
    assert thresholds.arrow_span_max == 0.60
    assert thresholds.snap_angle_deg == 6.0
    assert thresholds.tie_margin == 0.08
    assert thresholds.max_points == MAX_POLYLINE_POINTS
