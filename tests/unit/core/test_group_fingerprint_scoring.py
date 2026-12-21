"""R2 证据打分（C3）：权重、封顶、单位冲突与变化标签。"""

from __future__ import annotations

from src.core.config import (
    GROUP_FP_BONUS_ACQ,
    GROUP_FP_BONUS_SI_NAME,
    GROUP_FP_BONUS_SI_PATH,
    GROUP_FP_BONUS_UNIT,
    GROUP_FP_COMMENT_MAX_LEN,
    GROUP_FP_PENALTY_UNIT_MISMATCH,
)
from src.core.group_fingerprint import (
    CHANGE_DEVICE,
    CHANGE_ECU,
    CHANGE_GROUP,
    CHANGE_SOURCE,
    CHANGE_UNIT,
    score_candidate,
)

NAMES = ["h1", "h2", "h3"]


def fp(names=None, acq="100ms", comment="", truncated=False):
    return {
        "acq_name": acq,
        "comment": comment,
        "names_hash": list(NAMES if names is None else names),
        "truncated": truncated,
    }


def ident(**kwargs):
    base = {"original_name": "Press", "kind": "mdf"}
    base.update(kwargs)
    return base


class TestBaseScore:
    def test_identical_group_full_score(self):
        result = score_candidate(fp(), fp())
        assert result["raw"] == 1.0 + GROUP_FP_BONUS_ACQ
        assert result["score"] == 1.0  # 展示封顶
        assert result["changes"] == []
        assert result["unit_conflict"] is False

    def test_partial_jaccard(self):
        result = score_candidate(
            fp(acq=""), fp(names=["h1", "h2", "h4"], acq="")
        )
        assert abs(result["raw"] - 2 / 4) < 1e-9
        assert result["score"] == 2 / 4

    def test_empty_sets_zero(self):
        result = score_candidate(fp(names=[], acq=""), fp(names=[], acq=""))
        assert result["raw"] == 0.0
        assert result["score"] == 0.0

    def test_truncated_degrades_to_text_and_unit(self):
        result = score_candidate(
            fp(truncated=True, acq="100ms"),
            fp(truncated=False, acq="100ms"),
            ident(unit="bar"),
            ident(unit="bar"),
        )
        # 0.5（采集组）+ 0.5（单位）+ acq 加分 + 单位加分
        assert abs(
            result["raw"]
            - (0.5 + 0.5 + GROUP_FP_BONUS_ACQ + GROUP_FP_BONUS_UNIT)
        ) < 1e-9
        assert result["truncated"] is True
        assert "Jaccard 降级" in result["basis"]
        assert result["score"] == 1.0

    def test_truncated_without_text_or_unit_zero(self):
        result = score_candidate(
            fp(truncated=True, acq="100ms"),
            fp(truncated=True, acq="10ms"),
            ident(unit="bar"),
            ident(unit="degC"),
        )
        # 文本不同、单位不同：基础分 0，单位冲突扣分
        assert abs(result["raw"] + GROUP_FP_PENALTY_UNIT_MISMATCH) < 1e-9
        assert result["score"] == 0.0


class TestBonuses:
    def test_all_evidence_equal(self):
        result = score_candidate(
            fp(),
            fp(),
            ident(device="Dev1", ecu="ECU_A", unit="bar"),
            ident(device="Dev1", ecu="ECU_A", unit="bar"),
        )
        expected = (
            1.0
            + GROUP_FP_BONUS_ACQ
            + GROUP_FP_BONUS_SI_NAME
            + GROUP_FP_BONUS_SI_PATH
            + GROUP_FP_BONUS_UNIT
        )
        assert abs(result["raw"] - expected) < 1e-9
        assert result["score"] == 1.0
        assert result["basis"].count("ECU") == 1
        assert "设备" in result["basis"]

    def test_empty_values_do_not_bonus(self):
        result = score_candidate(
            fp(), fp(),
            ident(device="", ecu="", unit=""),
            ident(device="", ecu="", unit=""),
        )
        assert result["raw"] == 1.0 + GROUP_FP_BONUS_ACQ
        assert result["unit_conflict"] is False

    def test_dash_unit_counts_as_empty(self):
        result = score_candidate(fp(), fp(), ident(unit="-"), ident(unit="-"))
        assert result["raw"] == 1.0 + GROUP_FP_BONUS_ACQ

    def test_comment_used_as_acq_fallback(self):
        template = {"names_hash": NAMES, "comment": "100ms time synchronous"}
        candidate = {"names_hash": NAMES, "comment": "100ms time synchronous"}
        result = score_candidate(template, candidate)
        assert result["raw"] == 1.0 + GROUP_FP_BONUS_ACQ

    def test_whitespace_acq_name_falls_back_to_comment(self):
        same = score_candidate(
            fp(acq="   ", comment="BusA"),
            fp(acq="   ", comment="BusA"),
        )
        assert same["raw"] == 1.0 + GROUP_FP_BONUS_ACQ
        diff = score_candidate(
            fp(acq="   ", comment="BusA"),
            fp(acq="   ", comment="BusB"),
        )
        assert CHANGE_GROUP in diff["changes"]

    def test_truncated_whitespace_acq_name_falls_back_to_comment(self):
        result = score_candidate(
            fp(names=["h1"], acq="   ", comment="BusA", truncated=True),
            fp(names=["h1"], acq="   ", comment="BusA", truncated=True),
        )
        assert abs(result["raw"] - (0.5 + GROUP_FP_BONUS_ACQ)) < 1e-9
        assert result["score"] == 0.5 + GROUP_FP_BONUS_ACQ

    def test_long_comment_truncated_before_compare(self):
        long_text = "x" * (GROUP_FP_COMMENT_MAX_LEN + 50)
        result = score_candidate(
            fp(acq="", comment=long_text),
            fp(acq="", comment=long_text),
        )
        assert result["raw"] == 1.0 + GROUP_FP_BONUS_ACQ


class TestUnitConflict:
    def test_unit_mismatch_penalty_and_flag(self):
        result = score_candidate(
            fp(), fp(), ident(unit="bar"), ident(unit="degC")
        )
        assert result["unit_conflict"] is True
        assert abs(
            result["raw"] - (1.0 + GROUP_FP_BONUS_ACQ - GROUP_FP_PENALTY_UNIT_MISMATCH)
        ) < 1e-9
        assert CHANGE_UNIT in result["changes"]

    def test_one_side_unit_missing_no_conflict(self):
        result = score_candidate(fp(), fp(), ident(unit="bar"), ident(unit=""))
        assert result["unit_conflict"] is False
        assert CHANGE_UNIT not in result["changes"]


class TestChangeLabels:
    def test_device_change(self):
        result = score_candidate(
            fp(), fp(), ident(device="Dev1"), ident(device="Dev2")
        )
        assert CHANGE_DEVICE in result["changes"]

    def test_ecu_change(self):
        result = score_candidate(
            fp(), fp(), ident(ecu="ECU_A"), ident(ecu="ECU_B")
        )
        assert CHANGE_ECU in result["changes"]

    def test_acq_change(self):
        result = score_candidate(fp(acq="100ms"), fp(acq="10ms"))
        assert CHANGE_GROUP in result["changes"]

    def test_source_change_when_all_differ_and_names_similar(self):
        result = score_candidate(
            fp(acq="100ms"),
            fp(acq="10ms"),
            ident(device="Dev1", ecu="ECU_A", unit="bar"),
            ident(device="Dev2", ecu="ECU_B", unit="degC"),
        )
        assert CHANGE_SOURCE in result["changes"]
        assert CHANGE_DEVICE in result["changes"]
        assert CHANGE_ECU in result["changes"]
        assert CHANGE_GROUP in result["changes"]
        assert CHANGE_UNIT in result["changes"]

    def test_source_change_not_added_when_names_low(self):
        result = score_candidate(
            fp(names=["a"]),
            fp(names=["b"]),
            ident(device="Dev1", ecu="ECU_A", unit="bar"),
            ident(device="Dev2", ecu="ECU_B", unit="degC"),
        )
        assert CHANGE_SOURCE not in result["changes"]

    def test_no_change_when_one_side_missing(self):
        result = score_candidate(
            fp(), fp(), ident(device="Dev1", ecu="ECU_A"), ident()
        )
        assert result["changes"] == []
