"""``src/data/can_db_recommend.py`` 的单元测试。

断言分两类，各管一种失效模式：

1. **贪心集合覆盖本身**：单库全覆盖、两库互补、空库跳过、边际增益阈值；
2. **口径正确性**：按通道推荐必须与 :meth:`CanDatabaseSet.find_frame` 的
   通道敏感、不回落语义**逐帧一致** —— 这条最容易在重构时悄悄漂移，
   所以直接拿真实 ``CanDatabaseSet`` 对拍，而不是复算一遍公式。
"""

from __future__ import annotations

import pytest

from src.data.can_database import CanDatabaseSet
from src.data.can_db_recommend import recommend_pool
from tests.fixtures.data_factory import write_dbc


def _frame(can_id: int, name: str = "F") -> dict:
    return {
        "name": name,
        "can_id": can_id,
        "size": 8,
        "cycle_ms": 20,
        "sender": "ECU",
        "signals": (
            {
                "name": "Speed",
                "start": 0,
                "size": 16,
                "order": "intel",
                "factor": 1.0,
                "offset": 0.0,
                "minimum": 0.0,
                "maximum": 1000.0,
                "unit": "rpm",
                "sweep": 10,
            },
        ),
    }


def test_a_single_library_that_covers_everything_is_the_only_recommendation():
    counts = {(0, 0x100, False): 600, (0, 0x200, False): 400}
    db_ids = {"a.dbc": {(0x100, False), (0x200, False)}}
    rec = recommend_pool(counts, db_ids)
    assert rec.libraries == ("a.dbc",)
    assert rec.covered_frames == 1000
    assert rec.total_frames == 1000
    assert rec.coverage == pytest.approx(1.0)
    assert rec.per_library == {"a.dbc": pytest.approx(1.0)}


def test_two_complementary_libraries_are_both_recommended():
    counts = {(0, 0x100, False): 600, (0, 0x200, False): 400}
    db_ids = {"a.dbc": {(0x100, False)}, "b.dbc": {(0x200, False)}}
    rec = recommend_pool(counts, db_ids)
    assert set(rec.libraries) == {"a.dbc", "b.dbc"}
    assert rec.covered_frames == 1000
    assert rec.coverage == pytest.approx(1.0)
    assert rec.per_library["a.dbc"] == pytest.approx(0.6)
    assert rec.per_library["b.dbc"] == pytest.approx(0.4)


def test_a_library_without_any_frame_definition_is_skipped():
    counts = {(0, 0x100, False): 1000}
    db_ids = {"empty.dbc": set(), "a.dbc": {(0x100, False)}}
    rec = recommend_pool(counts, db_ids)
    assert rec.libraries == ("a.dbc",), "空库不能占掉推荐名额"
    assert rec.per_library["empty.dbc"] == pytest.approx(0.0)


def test_the_marginal_gain_threshold_stops_the_selection():
    """边际增益太小就不再加库：再加也是白占一个名额。"""
    counts = {(0, 0x100, False): 10_000, (0, 0x200, False): 10}
    db_ids = {"a.dbc": {(0x100, False)}, "b.dbc": {(0x200, False)}}
    rec = recommend_pool(counts, db_ids, min_gain=0.005)
    # 总帧 10_010，阈值 50.05：B 只带来 10 帧 → 不选
    assert rec.libraries == ("a.dbc",)
    assert rec.covered_frames == 10_000


def test_the_recommendation_never_exceeds_top_k():
    counts = {(0, 0x100 + i, False): 1000 for i in range(10)}
    db_ids = {f"{i}.dbc": {(0x100 + i, False)} for i in range(10)}
    rec = recommend_pool(counts, db_ids, top_k=3)
    assert len(rec.libraries) == 3


def test_an_empty_log_yields_an_empty_recommendation():
    rec = recommend_pool({}, {"a.dbc": {(0x100, False)}})
    assert rec.libraries == ()
    assert rec.covered_frames == 0
    assert rec.total_frames == 0
    assert rec.per_channel == {}


def test_cross_channel_same_ids_are_recommended_per_channel():
    """跨通道同 ID：按通道推荐只看该通道的帧，两个通道各推各的库。"""
    counts = {
        (0, 0x100, False): 700,
        (0, 0x200, False): 300,
        (1, 0x100, False): 900,
        (1, 0x300, False): 100,
    }
    db_ids = {
        "a.dbc": {(0x100, False), (0x200, False)},
        "b.dbc": {(0x100, False), (0x300, False)},
    }
    rec = recommend_pool(counts, db_ids)
    assert set(rec.libraries) == {"a.dbc", "b.dbc"}
    assert rec.covered_frames == 2000
    per = rec.per_channel
    assert per[0].libraries == ("a.dbc",), "CAN1 的 0x200 只有 a.dbc 有"
    assert per[0].covered_frames == 1000
    assert per[0].total_frames == 1000
    assert per[1].libraries == ("b.dbc",), "CAN2 的 0x300 只有 b.dbc 有"
    assert per[1].covered_frames == 1000
    assert per[1].total_frames == 1000


def test_a_channel_with_no_worthwhile_library_gets_no_recommendation():
    """没有值得单独绑的库时**不给**建议 —— 不能报成「一个都解不出」。"""
    counts = {(0, 0x100, False): 10_000, (1, 0x900, False): 3}
    db_ids = {"a.dbc": {(0x100, False)}}
    rec = recommend_pool(counts, db_ids)
    assert 1 not in rec.per_channel, "小到不值得建议的通道不出现在推荐里"
    assert 0 in rec.per_channel


def test_a_channel_below_the_global_gain_threshold_gets_no_recommendation():
    """帧数占比低于 min_gain 的通道拿不到推荐 —— 这是已拍板的保守取舍。

    ``min_gain`` 的分母统一用**全局总帧数**（计划 §4.2，评审 N-3）：两套算法
    用同一个分母，全局与按通道的结果才可比。代价就是小通道拿不到推荐 ——
    这里把它钉住，要改必须先改计划。
    """
    counts = {
        (0, 0x100, False): 998_000,
        (1, 0x900, False): 2_000,
    }
    db_ids = {
        "a.dbc": {(0x100, False)},
        "b.dbc": {(0x900, False)},
    }
    rec = recommend_pool(counts, db_ids)
    assert 0 in rec.per_channel, "大通道照常推荐"
    assert 1 not in rec.per_channel, (
        "通道 1 只占全局 0.2%，低于 min_gain=0.5% 的全局阈值 → 不推荐"
    )
    # 全局推荐同样止步于阈值：b.dbc 的边际增益也只有 0.2%
    assert rec.libraries == ("a.dbc",)
    assert rec.coverage == pytest.approx(0.998)


def test_the_per_channel_coverage_agrees_with_find_frame(tmp_path):
    """按通道推荐的百分比必须与 ``find_frame`` 的实际解码结果逐帧一致。

    这是最关键的一条：按通道推荐的口径是「已绑定、不回落」，一旦与
    ``find_frame`` 分歧，用户照着绑就会拿到与预览不符的结果。
    """
    dbc_a = write_dbc(tmp_path / "a.dbc", [_frame(0x100, "A")])
    dbc_b = write_dbc(tmp_path / "b.dbc", [_frame(0x100, "B"), _frame(0x200, "B2")])
    counts = {
        (0, 0x100, False): 600,
        (0, 0x200, False): 400,
        (1, 0x100, False): 900,
    }
    db_ids = {
        str(dbc_a): {(0x100, False)},
        str(dbc_b): {(0x100, False), (0x200, False)},
    }
    rec = recommend_pool(counts, db_ids)

    for channel, chan_rec in rec.per_channel.items():
        db_set = CanDatabaseSet(
            [str(dbc_a), str(dbc_b)],
            bindings={channel: list(chan_rec.libraries)},
        )
        covered = sum(
            n for (ch, aid, ext), n in counts.items()
            if ch == channel and db_set.find_frame(channel, aid, ext) is not None
        )
        assert chan_rec.covered_frames == covered, (
            f"通道 {channel} 的推荐覆盖率与 find_frame 实际结果不一致"
        )
        assert chan_rec.coverage == pytest.approx(covered / chan_rec.total_frames)


def test_a_channel_bound_to_a_subset_never_falls_back_to_the_global_pool(tmp_path):
    """绑定子集后解不出来的 ID 就是解不出来 —— 推荐值不得比它乐观。"""
    dbc_a = write_dbc(tmp_path / "a.dbc", [_frame(0x100, "A")])
    dbc_b = write_dbc(tmp_path / "b.dbc", [_frame(0x200, "B2")])
    counts = {(0, 0x100, False): 600, (0, 0x200, False): 400}
    db_ids = {
        str(dbc_a): {(0x100, False)},
        str(dbc_b): {(0x200, False)},
    }
    rec = recommend_pool(counts, db_ids)
    chan_rec = rec.per_channel[0]
    assert set(chan_rec.libraries) == {str(dbc_a), str(dbc_b)}
    db_set = CanDatabaseSet(
        [str(dbc_a), str(dbc_b)],
        bindings={0: list(chan_rec.libraries)},
    )
    assert db_set.find_frame(0, 0x100, False) is not None
    assert db_set.find_frame(0, 0x200, False) is not None
    assert chan_rec.covered_frames == 1000


# ---------------------------------------------------------------------------
# 小通道提示：占比低于全局阈值的通道拿不到按通道推荐，但仍可能需要绑定
# ---------------------------------------------------------------------------


def test_a_small_unbound_channel_with_ambiguous_ids_gets_a_risky_hint():
    """小通道 + 未绑定 + 多个库都定义了该通道的报文 → 提示按池顺序可能解错。

    占比低不等于不重要：两个库定义了同一个 ID 时，按池顺序解会解错其中一路，
    静默掉等于把风险藏起来。
    """
    counts = {
        (0, 0x100, False): 998_000,
        (1, 0x900, False): 2_000,
    }
    db_ids = {
        "a.dbc": {(0x100, False), (0x900, False)},
        "b.dbc": {(0x100, False), (0x900, False)},
    }
    rec = recommend_pool(counts, db_ids)
    assert 1 not in rec.per_channel, "小通道仍不进按通道推荐（阈值未变）"
    hint = rec.hints[1]
    assert hint.library == "a.dbc", "同分时取池顺序靠前的库"
    assert hint.risky is True
    assert hint.gap_frames == 0, "未绑定 → 没有「解不出」的帧，是「可能解错」"
    assert hint.gain_frames == 2_000


def test_a_small_channel_bound_to_a_subset_gets_a_gap_hint():
    """小通道已绑定、但绑的库解不全 → 提示补哪个库、能多解多少帧。"""
    counts = {
        (0, 0x100, False): 998_000,
        (1, 0x900, False): 2_000,
    }
    db_ids = {
        "a.dbc": {(0x100, False)},
        "b.dbc": {(0x900, False)},
    }
    rec = recommend_pool(counts, db_ids, bindings={1: ("a.dbc",)})
    hint = rec.hints[1]
    assert hint.library == "b.dbc"
    assert hint.risky is False
    assert hint.gap_frames == 2_000
    assert hint.gain_frames == 2_000


def test_a_small_channel_that_is_already_covered_gets_no_hint():
    """已绑定且解得全 → 没有可执行动作，不提示。"""
    counts = {
        (0, 0x100, False): 998_000,
        (1, 0x900, False): 2_000,
    }
    db_ids = {
        "a.dbc": {(0x100, False)},
        "b.dbc": {(0x900, False)},
    }
    rec = recommend_pool(counts, db_ids, bindings={1: ("b.dbc",)})
    assert 1 not in rec.hints


def test_a_small_unbound_channel_with_one_defining_library_gets_no_hint():
    """只有一个库定义该通道的报文 → 池顺序没得选，不会解错，不提示。"""
    counts = {
        (0, 0x100, False): 998_000,
        (1, 0x900, False): 2_000,
    }
    db_ids = {
        "a.dbc": {(0x100, False)},
        "b.dbc": {(0x900, False)},
    }
    rec = recommend_pool(counts, db_ids)
    assert 1 not in rec.hints


def test_a_channel_no_library_defines_gets_no_hint():
    """没有任何库定义该通道的报文 → 补库也补不上，不提示。"""
    counts = {
        (0, 0x100, False): 998_000,
        (1, 0x900, False): 2_000,
    }
    rec = recommend_pool(counts, {"a.dbc": {(0x100, False)}})
    assert 1 not in rec.hints
    assert not rec.hints


def test_a_channel_with_a_normal_recommendation_never_gets_a_hint():
    """拿到按通道推荐的通道不再提示 —— 提示只补被阈值挡下的那些。"""
    counts = {(0, 0x100, False): 1_000}
    db_ids = {"a.dbc": {(0x100, False)}, "b.dbc": {(0x100, False)}}
    rec = recommend_pool(counts, db_ids)
    assert 0 in rec.per_channel
    assert not rec.hints


# ---------------------------------------------------------------------------
# 批 4 回归：既有绑定不收窄（P1-7）、risky 仅判同 ID 冲突（P1-10）、缺口补库（N-P2-09）
# ---------------------------------------------------------------------------


def test_existing_binding_is_never_narrowed_below_current_coverage(tmp_path):
    """P1-7：已有绑定里的低占比库不得被全球阈值裁掉，零增益废库也不补回。"""
    dbc_a = write_dbc(tmp_path / "a.dbc", [_frame(0x100, "A100"), _frame(0x200, "A200")])
    dbc_b = write_dbc(tmp_path / "b.dbc", [_frame(0x201, "B201")])
    dbc_idle = write_dbc(tmp_path / "idle.dbc", [_frame(0x300, "Idle")])
    counts = {
        (0, 0x100, False): 2_000_000,
        (1, 0x200, False): 20_000,
        (1, 0x201, False): 100,
    }
    db_ids = {
        str(dbc_a): {(0x100, False), (0x200, False)},
        str(dbc_b): {(0x201, False)},
        str(dbc_idle): {(0x300, False)},
    }
    rec = recommend_pool(
        counts, db_ids, bindings={1: [str(dbc_a), str(dbc_b), str(dbc_idle)]},
    )
    ch1 = rec.per_channel[1]
    assert set(ch1.libraries) == {str(dbc_a), str(dbc_b)}
    assert str(dbc_idle) not in ch1.libraries, "零增益库不应被补回"
    assert ch1.covered_frames == 20_100
    db_set = CanDatabaseSet(
        [str(dbc_a), str(dbc_b), str(dbc_idle)],
        bindings={1: list(ch1.libraries)},
    )
    covered = sum(
        n for (ch, aid, ext), n in counts.items()
        if ch == 1 and db_set.find_frame(1, aid, ext) is not None
    )
    assert ch1.covered_frames == covered


def test_disjoint_libraries_on_small_unbound_channel_are_not_risky():
    """P1-10a：两个库定义互不相交的 ID 时不存在串库冲突，不误报 risky。"""
    counts = {
        (0, 0x100, False): 100_000,
        (1, 0x200, False): 10,
        (1, 0x300, False): 10,
    }
    db_ids = {
        "a.dbc": {(0x100, False), (0x200, False)},
        "b.dbc": {(0x300, False)},
    }
    rec = recommend_pool(counts, db_ids)
    assert 1 not in rec.per_channel
    assert 1 not in rec.hints


def test_ambiguous_small_channel_hint_lists_complementary_libraries():
    """P1-10b：同 ID 冲突且另有互补库时，hint.libraries 给出完整覆盖组合。"""
    counts = {
        (0, 0x100, False): 100_000,
        (1, 0x200, False): 10,
        (1, 0x300, False): 5,
    }
    db_ids = {
        "a.dbc": {(0x100, False), (0x200, False)},
        "b.dbc": {(0x200, False)},
        "c.dbc": {(0x300, False)},
    }
    rec = recommend_pool(counts, db_ids)
    hint = rec.hints[1]
    assert hint.risky is True
    assert hint.library == "a.dbc"
    assert hint.libraries == ("a.dbc", "c.dbc")
    assert hint.gain_frames == 15


def test_small_channel_gap_hint_picks_libraries_covering_the_gap():
    """N-P2-09：已绑定有缺口时按未解帧选互补库，不被已覆盖总帧数遮蔽。"""
    counts = {
        (0, 0x100, False): 100_000,
        (1, 0x200, False): 90,
        (1, 0x201, False): 5,
        (1, 0x202, False): 5,
    }
    db_ids = {
        "a.dbc": {(0x100, False), (0x200, False)},
        "b.dbc": {(0x201, False)},
        "c.dbc": {(0x202, False)},
    }
    rec = recommend_pool(counts, db_ids, bindings={1: ("a.dbc",)})
    hint = rec.hints[1]
    assert hint.risky is False
    assert hint.gap_frames == 10
    assert hint.gain_frames == 10
    assert set(hint.libraries) == {"b.dbc", "c.dbc"}
    assert hint.library in {"b.dbc", "c.dbc"}


# ---------------------------------------------------------------------------
# P2-15：通道绑定的纯投影（lost / gained / winner_changed）
# ---------------------------------------------------------------------------


def test_projection_winner_changed_on_same_id_keeps_total_coverage():
    from src.data.can_db_recommend import project_channel_binding

    key = (0x100, False)
    projection = project_channel_binding(
        0,
        {(0, 0x100, False): 100, (1, 0x100, False): 1_000},
        {key: ("b.dbc", "a.dbc")},  # 定义链顺序 = 池序，集合次序不算
        {"a.dbc"},
        {"b.dbc"},
    )
    assert projection.channel == 0
    assert projection.lost == frozenset()
    assert projection.gained == frozenset()
    assert projection.winner_changed == frozenset({key})
    assert projection.before_covered_frames == 100
    assert projection.after_covered_frames == 100
    assert projection.winner_changed_frames == 100
    assert projection.lost_frames == 0
    assert projection.gained_frames == 0
    assert projection.winner_changes == {key: ("a.dbc", "b.dbc")}


def test_projection_lost_when_id_loses_definition():
    from src.data.can_db_recommend import project_channel_binding

    key = (0x100, False)
    projection = project_channel_binding(
        0, {(0, 0x100, False): 10}, {key: ("a.dbc",)}, {"a.dbc"}, {"b.dbc"},
    )
    assert projection.lost == frozenset({key})
    assert projection.gained == frozenset()
    assert projection.winner_changed == frozenset()
    assert projection.lost_frames == 10
    assert projection.before_covered_frames == 10
    assert projection.after_covered_frames == 0
    assert projection.winner_changes == {}


def test_projection_gained_when_id_gets_definition():
    from src.data.can_db_recommend import project_channel_binding

    key = (0x100, False)
    projection = project_channel_binding(
        0, {(0, 0x100, False): 10}, {key: ("a.dbc",)}, {"b.dbc"}, {"a.dbc"},
    )
    assert projection.gained == frozenset({key})
    assert projection.lost == frozenset()
    assert projection.winner_changed == frozenset()
    assert projection.gained_frames == 10
    assert projection.before_covered_frames == 0
    assert projection.after_covered_frames == 10


def test_projection_ignores_unresolved_ids_and_nonpositive_weights():
    from src.data.can_db_recommend import project_channel_binding

    zero = (0x200, False)
    negative = (0x201, False)
    projection = project_channel_binding(
        0,
        {
            (0, 0x100, False): 50,   # 两边都没有定义 → 不计入任何类别或覆盖帧
            (0, 0x200, False): 0,    # 0 帧 → 忽略
            (0, 0x201, False): -3,   # 非正帧权 → 忽略
        },
        {zero: ("a.dbc", "b.dbc"), negative: ("a.dbc", "b.dbc")},
        {"a.dbc"},
        {"b.dbc"},
    )
    assert projection.lost == frozenset()
    assert projection.gained == frozenset()
    assert projection.winner_changed == frozenset()
    assert projection.before_covered_frames == 0
    assert projection.after_covered_frames == 0
    assert projection.lost_frames == 0
    assert projection.gained_frames == 0
    assert projection.winner_changed_frames == 0


def test_projection_equal_weight_lost_and_gained_are_separate_and_totals_equal():
    from src.data.can_db_recommend import project_channel_binding

    lost_key = (0x100, False)
    gained_key = (0x200, False)
    flipped = (0x300, False)
    projection = project_channel_binding(
        0,
        {
            (0, 0x100, False): 10,
            (0, 0x200, False): 10,
            (0, 0x300, False): 30,
        },
        {
            lost_key: ("a.dbc",),
            gained_key: ("b.dbc",),
            flipped: ("a.dbc", "b.dbc"),
        },
        {"a.dbc"},
        {"b.dbc"},
    )
    assert projection.lost == frozenset({lost_key})
    assert projection.gained == frozenset({gained_key})
    assert projection.winner_changed == frozenset({flipped})
    assert projection.lost_frames == 10
    assert projection.gained_frames == 10
    assert projection.winner_changed_frames == 30
    assert projection.before_covered_frames == 40
    assert projection.after_covered_frames == 40
    assert projection.winner_changes == {flipped: ("a.dbc", "b.dbc")}


def test_projection_uses_ordered_definition_chain_and_normalizes_extended_flag():
    from src.data.can_db_recommend import project_channel_binding

    key = (0x100, True)
    # 定义链的 tuple 顺序就是池序：两个库都允许时由靠前的 b.dbc 生效，
    # 与传入的 set 迭代次序无关。
    index = {key: ("b.dbc", "a.dbc")}
    both_before = project_channel_binding(
        0, {(0, 0x100, 1): 7}, index, {"a.dbc", "b.dbc"}, {"a.dbc"},
    )
    assert both_before.winner_changed == frozenset({key})
    assert both_before.winner_changes == {key: ("b.dbc", "a.dbc")}
    assert both_before.lost == frozenset()
    assert both_before.before_covered_frames == 7
    assert both_before.after_covered_frames == 7

    # after 同时允许 a/b 时仍是定义链里靠前的 b.dbc → 没有变更。
    no_change = project_channel_binding(
        0, {(0, 0x100, 1): 7}, index, {"b.dbc"}, {"a.dbc", "b.dbc"},
    )
    assert no_change.winner_changed == frozenset()
    assert no_change.lost == frozenset()
    assert no_change.gained == frozenset()
    assert no_change.winner_changes == {}


def test_projection_both_unresolved_and_extended_zero_weight_ignored():
    from src.data.can_db_recommend import project_channel_binding

    zero = (0x100, True)
    projection = project_channel_binding(
        0,
        {(0, 0x100, False): 5, (0, 0x100, True): 0},
        {zero: ("a.dbc", "b.dbc")},
        {"a.dbc"},
        {"b.dbc"},
    )
    assert projection.lost == frozenset()
    assert projection.gained == frozenset()
    assert projection.winner_changed == frozenset()
    assert projection.winner_changes == {}
    assert projection.before_covered_frames == 0
    assert projection.after_covered_frames == 0


def test_projection_all_ids_kept_winner_only_is_not_lost():
    from src.data.can_db_recommend import project_channel_binding

    winner = (0x101, False)
    kept = (0x103, False)
    projection = project_channel_binding(
        0,
        {(0, 0x101, False): 20, (0, 0x103, False): 10, (0, 0x104, False): 20},
        {winner: ("a.dbc", "b.dbc"), kept: ("b.dbc", "c.dbc")},
        {"a.dbc", "b.dbc", "c.dbc"},   # 未绑定 = 全体池
        {"b.dbc"},                     # 限定到推荐库
    )
    assert projection.lost == frozenset()
    assert projection.gained == frozenset()
    assert projection.winner_changed == frozenset({winner})
    assert projection.winner_changes == {winner: ("a.dbc", "b.dbc")}
    assert projection.before_covered_frames == 30
    assert projection.after_covered_frames == 30
    assert projection.winner_changed_frames == 20


def test_projection_gained_only_when_unbound_pool_is_superset():
    """未绑定全局池已含全部推荐库：只能是换定义库/lost，不能声称 gained。
    真正 gained-only 发生在原受限绑定缺少的 ID 定义被推荐库补上。"""
    from src.data.can_db_recommend import project_channel_binding

    key = (0x100, False)
    limited = project_channel_binding(
        0, {(0, 0x100, False): 7}, {key: ("b.dbc",)},
        {"a.dbc"}, {"a.dbc", "b.dbc"},
    )
    assert limited.gained == frozenset({key})
    assert limited.lost == frozenset()
    assert limited.winner_changed == frozenset()
    assert limited.before_covered_frames == 0
    assert limited.after_covered_frames == 7
