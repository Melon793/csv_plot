# -*- coding: utf-8 -*-
"""组级一致性判定 group_relation（纯函数单测）。

判据是**纯组级**的：只看整组通道裸名集合，不掺通道级加分 —— 兄弟组
（同设备采两遍）必然共享 ECU / 设备 / 采集名 / 单位，加分对它们没有
区分度。第 7 轮审查报告 P0-1：旧口径拿含加分的分数当否决线，于是
「组级相似度 >= 0.30 就放行」，否决机制在最需要它的场景下必然失效。
"""
from __future__ import annotations

from src.core.group_fingerprint import (
    GROUP_RELATION_DIFFERENT,
    GROUP_RELATION_SAME,
    GROUP_RELATION_SAME_ACQ_SUBSET,
    GROUP_RELATION_UNKNOWN,
    build_group_fingerprint,
    group_relation,
)


def _fp(names, acq="100ms", comment=""):
    return build_group_fingerprint(names, acq, comment)


def _fp_trunc(names, acq="100ms", comment=""):
    fp = build_group_fingerprint(names, acq, comment)
    fp["truncated"] = True
    return fp


class TestGroupRelation:
    def test_same_group_extra_channel(self):
        """同组多出新通道：仍是同一组（不误否）。"""
        assert group_relation(
            _fp(["Press", "State"]),
            _fp(["Press", "State", "Extra"]),
        ) == GROUP_RELATION_SAME

    def test_same_group_missing_channel(self):
        """同组少了通道：仍是同一组（不误否合法情形）。"""
        assert group_relation(
            _fp(["Press", "State", "Label"]),
            _fp(["Press", "State"]),
        ) == GROUP_RELATION_SAME

    def test_subset_lost_over_half_same_acq_is_subset(self):
        """候选组是模板组的真子集且丢失过半，同 acq 名：标记同 acq 子集。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"]), _fp(["A"])
        ) == GROUP_RELATION_SAME_ACQ_SUBSET

    def test_subset_lost_over_half_different_acq_is_different(self):
        """严格子集但组名不同：仍是另一个组（不放宽 L0）。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"], acq="BusA"),
            _fp(["A"], acq="BusB"),
        ) == GROUP_RELATION_DIFFERENT

    def test_subset_missing_acq_is_different(self):
        """严格子集但双方都没有组名：证据不足，fail-closed 判不同组。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"], acq=""),
            _fp(["A"], acq=""),
        ) == GROUP_RELATION_DIFFERENT

    def test_subset_one_side_missing_acq_is_different(self):
        """严格子集且只有一侧有组名：无法证明同 acq，判不同组。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"], acq="BusA"),
            _fp(["A"], acq=""),
        ) == GROUP_RELATION_DIFFERENT

    def test_subset_comment_fallback_matches(self):
        """acq_name 为空时回退 comment：注释相同 -> 同 acq 子集。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"], acq="", comment="BusA"),
            _fp(["A"], acq="", comment="BusA"),
        ) == GROUP_RELATION_SAME_ACQ_SUBSET

    def test_subset_whitespace_acq_falls_back_to_comment(self):
        """纯空白 acq_name 不算有效组名，先归一再看 comment。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"], acq="   ", comment="BusA"),
            _fp(["A"], acq=" \t ", comment="BusA"),
        ) == GROUP_RELATION_SAME_ACQ_SUBSET
        # 注释也不同则回到 fail-closed
        assert group_relation(
            _fp(["A", "B", "C", "D"], acq="   ", comment="BusA"),
            _fp(["A"], acq="   ", comment="BusB"),
        ) == GROUP_RELATION_DIFFERENT

    def test_subset_loss_exactly_half_is_same(self):
        """丢失恰好 50%（未超过阈值）：仍是同组，不进入子集关系。"""
        assert group_relation(
            _fp(["A", "B", "C", "D"]), _fp(["A", "B"])
        ) == GROUP_RELATION_SAME

    def test_subset_loss_just_over_half_is_subset(self):
        """丢失 3/5 = 60%：超过阈值 -> 同 acq 子集。"""
        assert group_relation(
            _fp(["A", "B", "C", "D", "E"]), _fp(["A", "B"])
        ) == GROUP_RELATION_SAME_ACQ_SUBSET

    def test_sibling_groups_mutual_excess(self):
        """兄弟组互有超出：不是同一组（核心场景）。"""
        assert group_relation(
            _fp(["Press", "AuxA"]), _fp(["Press", "AuxB"])
        ) == GROUP_RELATION_DIFFERENT

    def test_sibling_groups_high_overlap(self):
        """兄弟组 18 条共有信号：Jaccard 0.905 也必须判不同组。"""
        shared = ["Sig%02d" % i for i in range(18)]
        assert group_relation(
            _fp(["Press", "AuxA"] + shared),
            _fp(["Press", "AuxB"] + shared),
        ) == GROUP_RELATION_DIFFERENT

    def test_identical_channel_sets_are_same(self):
        """通道集合完全相同：组级证据不可区分，判同组（既有 R2 接管场景依赖）。"""
        assert group_relation(
            _fp(["Press"]), _fp(["Press"])
        ) == GROUP_RELATION_SAME

    def test_missing_evidence_is_unknown(self):
        """证据缺失 != 矛盾：无指纹 / 空集合 -> unknown（不否决）。"""
        assert group_relation(None, _fp(["Press"])) == GROUP_RELATION_UNKNOWN
        assert group_relation(_fp([]), _fp(["Press"])) == GROUP_RELATION_UNKNOWN
        assert group_relation(_fp(["Press"]), None) == GROUP_RELATION_UNKNOWN

    def test_truncated_low_overlap_is_different(self):
        """截断组：名字交集低 -> 不是同一组（旧口径在这里 score=1.0 放行）。"""
        assert group_relation(
            _fp_trunc(["S%03d" % i for i in range(140)]),
            _fp_trunc(["S%03d" % i for i in range(28)]
                      + ["X%03d" % i for i in range(112)]),
        ) == GROUP_RELATION_DIFFERENT

    def test_truncated_same_names_is_same(self):
        """截断组：名字完全一致 -> 同组（模板套回自身文件不得被误否）。"""
        names = ["S%03d" % i for i in range(140)]
        assert group_relation(
            _fp_trunc(names), _fp_trunc(names)
        ) == GROUP_RELATION_SAME

    def test_truncated_acq_conflict_is_different(self):
        """截断组：采集任务名不同 -> 不是同一组（差集是噪声时的组级证据）。"""
        assert group_relation(
            _fp_trunc(["S%03d" % i for i in range(140)], acq="BusA"),
            _fp_trunc(["S%03d" % i for i in range(140)], acq="BusB"),
        ) == GROUP_RELATION_DIFFERENT

    def test_truncated_whitespace_acq_falls_back_to_comment(self):
        """截断组：纯空白 acq_name 不算有效组名，仍要回退 comment。

        旧实现用 ``acq_name or comment``：空白串是 truthy，归一后变空，
        于是不同 comment 也被当成「组名缺失」放行（same），组级闸门失效。
        """
        names = ["S%03d" % i for i in range(140)]
        assert group_relation(
            _fp_trunc(names, acq="   ", comment="BusA"),
            _fp_trunc(names, acq=" \t ", comment="BusB"),
        ) == GROUP_RELATION_DIFFERENT
        assert group_relation(
            _fp_trunc(names, acq="   ", comment="BusA"),
            _fp_trunc(names, acq=" \t ", comment="BusA"),
        ) == GROUP_RELATION_SAME

    def test_truncated_same_acq_subset_stays_different(self):
        """截断组不适用同 acq 子集放宽：Jaccard 过低仍判不同组。"""
        assert group_relation(
            _fp_trunc(["S%03d" % i for i in range(140)], acq="BusA"),
            _fp_trunc(["S%03d" % i for i in range(28)], acq="BusA"),
        ) == GROUP_RELATION_DIFFERENT

    def test_truncated_missing_acq_falls_back_to_jaccard(self):
        """截断组：采集名缺失 -> 退回纯 Jaccard（证据缺失不否决）。"""
        assert group_relation(
            _fp_trunc(["S%03d" % i for i in range(140)], acq=""),
            _fp_trunc(["S%03d" % i for i in range(140)], acq=""),
        ) == GROUP_RELATION_SAME
