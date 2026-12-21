"""R2 组指纹评分级联（C3）：命中、阈值、margin、单位冲突与占用。"""

from __future__ import annotations

import logging

import pytest

from src.core.group_fingerprint import build_group_fingerprint
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import _Resolver, resolve_identities

from tests.unit.core.test_template_identity import (
    FakeLoader,
    mdf_identity,
    mdf_info,
    session,
)


class GroupLoader:
    """MDF 形态 loader 替身：身份 + 组索引 + 组指纹。"""

    def __init__(self, infos, groups, fingerprints):
        self._infos = infos
        self.var_names = list(infos)
        self._groups = groups
        self._fingerprints = fingerprints

    def get_channel_info(self, name):
        return self._infos[name]

    def get_var_group_index(self, name):
        return self._groups[name]

    def get_group_fingerprint(self, gi):
        return {
            **self._fingerprints[gi],
            "names_hash": list(self._fingerprints[gi]["names_hash"]),
        }


def _loader(g0_names, g1_names, *, acq0="100ms", acq1="10ms", unit1="degC"):
    """按组的裸名清单生成一致的 infos / 组索引 / 组指纹。"""
    all_names = list(g0_names) + list(g1_names)
    infos: dict = {}
    groups: dict = {}
    for gi, names in ((0, g0_names), (1, g1_names)):
        for bare in names:
            display = (
                f"{bare}_G{gi}" if all_names.count(bare) > 1 else bare
            )
            if display in infos:
                continue
            unit = ""
            if bare == "Press":
                unit = "bar" if gi == 0 else unit1
            elif bare == "State":
                unit = "st"
            infos[display] = mdf_info(bare, unit)
            groups[display] = gi
    fingerprints = {
        0: build_group_fingerprint(g0_names, acq0, ""),
        1: build_group_fingerprint(g1_names, acq1, ""),
    }
    return GroupLoader(infos, groups, fingerprints)


def _config(curves, identity, fp, group_ref="g0"):
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(
            curves=list(curves),
            curve_identities={name: dict(identity) for name in curves},
            group_fingerprints={group_ref: fp},
        )])]
    )


TEMPLATE_NAMES = ["Press", "State", "Label"]
TEMPLATE_FP = build_group_fingerprint(TEMPLATE_NAMES, "100ms", "")
IDENTITY = {
    "original_name": "Press", "kind": "mdf", "unit": "bar", "group_ref": "g0",
}


class TestR2Hit:
    def test_unique_best_remaps(self):
        loader = _loader(TEMPLATE_NAMES, ["Press", "Other", "Y", "Z"])
        cfg = _config(["Press_G9"], IDENTITY, TEMPLATE_FP)
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G9": "Press_G0"}
        assert resolved.pages[0].plots[0].curves == ["Press_G0"]
        assert demoted == []

    def test_invalid_curve_uses_own_plot_fingerprint(self):
        """评审 P1-4：第二个 plot 的指纹不得串到第一个 plot 的占位曲线。"""
        loader = _loader(
            TEMPLATE_NAMES, ["Other", "Y", "Z", "W"], acq1="10ms"
        )
        fp_a = build_group_fingerprint(TEMPLATE_NAMES, "100ms", "")
        fp_b = build_group_fingerprint(["Other", "Y", "Z", "W"], "10ms", "")
        plot_a = PlotConfig(
            curves=[],
            invalid_curves=["Press_G9"],
            curve_identities={"Press_G9": dict(IDENTITY)},
            group_fingerprints={"g0": fp_a},
        )
        plot_b = PlotConfig(curves=[], group_fingerprints={"g0": fp_b})
        cfg = PlotSessionConfig(
            pages=[PlotPageConfig(plots=[plot_a, plot_b])]
        )

        resolved, _remap, _demoted = resolve_identities(cfg, loader)
        assert resolved.pages[0].plots[0].invalid_curves == ["Press"]

    def test_no_demoted_from_r2(self):
        loader = _loader(TEMPLATE_NAMES, ["Press", "Other", "Y", "Z"])
        cfg = _config(["Press_G9"], IDENTITY, TEMPLATE_FP)
        _resolved, _remap, demoted = resolve_identities(cfg, loader)
        assert demoted == []


class TestR2FailClosed:
    def test_margin_below_threshold_no_hit(self):
        # 两组证据完全相同（含 acq）→ 分差 0，必须交回 L2（裸名不唯一
        # → 保持原名）
        loader = _loader(
            TEMPLATE_NAMES, TEMPLATE_NAMES, acq1="100ms", unit1="bar"
        )
        cfg = _config(["Press_G9"], IDENTITY, TEMPLATE_FP)
        _resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == []

    def test_score_below_threshold_no_hit(self):
        # 两组都只与模板共享 1/5 个名字，且无 SI / 单位证据
        loader = _loader(
            ["Press", "A1", "B1", "C1", "D1"],
            ["Press", "A2", "B2", "C2", "D2"],
        )
        cfg = _config(["Press_G9"], IDENTITY, TEMPLATE_FP)
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}

    def test_unit_conflict_never_auto_hits(self):
        # 最高分候选单位 degC ≠ 模板 bar：禁止自动命中
        loader = _loader(TEMPLATE_NAMES, ["Press", "Other", "Y", "Z"])
        cfg = _config(
            ["Press_G9"],
            {**IDENTITY, "unit": "degC"},
            TEMPLATE_FP,
        )
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}

    def test_occupied_top_candidate_falls_to_next(self):
        # 两条模板曲线争用同一目标：第一条占 Press_G0，第二条只剩 Press_G1
        # （g1 与模板共享 3/4 个名字且同单位 bar，单独评分仍 ≥0.60）
        loader = _loader(
            TEMPLATE_NAMES, ["Press", "State", "Label", "Other"], unit1="bar"
        )
        cfg = PlotSessionConfig(
            pages=[PlotPageConfig(plots=[PlotConfig(
                curves=["Press_G9", "Press_G8"],
                curve_identities={
                    "Press_G9": dict(IDENTITY),
                    "Press_G8": dict(IDENTITY),
                },
                group_fingerprints={"g0": TEMPLATE_FP},
            )])]
        )
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap["Press_G9"] == "Press_G0"
        assert remap["Press_G8"] == "Press_G1"
        assert resolved.pages[0].plots[0].curves == ["Press_G0", "Press_G1"]

    def test_single_candidate_skips_r2_to_l2(self):
        # 同裸名候选仅 1 个 → R2 不参与，L2 唯一命中
        loader = _loader(TEMPLATE_NAMES, ["Other", "Y", "Z"])
        cfg = _config(["Press_G9"], IDENTITY, TEMPLATE_FP)
        resolved, remap, _ = resolve_identities(cfg, loader)
        # Press 只存在于 g0、无同名冲突 → 显示名就是裸名 Press
        assert remap == {"Press_G9": "Press"}
        assert resolved.pages[0].plots[0].curves == ["Press"]


class TestR2Switch:
    def test_disabled_skips_r2(self, monkeypatch):
        import src.core.template_identity as ti

        monkeypatch.setattr(ti, "IDENTITY_GROUP_FP_ENABLED", False)
        loader = _loader(TEMPLATE_NAMES, ["Press", "Other", "Y", "Z"])
        cfg = _config(["Press_G9"], IDENTITY, TEMPLATE_FP)
        _resolved, remap, _ = resolve_identities(cfg, loader)
        # R2 关闭后两条候选 → L2 不唯一 → 保持原名
        assert remap == {}


# ---------------------------------------------------------------------------
# A2-3：全量 top/second/margin + 对 top 组级否决
# ---------------------------------------------------------------------------

_SAME = "same"
_DIFFERENT = "different"
_SUBSET = "same_acq_subset"


def _resolver():
    """只测 _pick_r2：不需要真实 loader，只需要占用表。"""
    return _Resolver(lambda name: None, [])


def _cand(name, raw, relation=_SAME, *, unit_conflict=False):
    return {
        "name": name,
        "raw": raw,
        "score": min(1.0, raw),
        "unit_conflict": unit_conflict,
        "group_relation": relation,
    }


class TestR2FullMargin:
    def test_top_different_never_hits_even_with_large_margin(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.95, _DIFFERENT), _cand("B", 0.10)]
        )
        assert picked is None
        assert resolver._claimed == {}

    def test_top_different_with_small_margin_never_hits(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.70, _DIFFERENT), _cand("B", 0.68)]
        )
        assert picked is None
        assert resolver._claimed == {}

    def test_top_subset_never_hits(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.99, _SUBSET), _cand("B", 0.10)]
        )
        assert picked is None
        assert resolver._claimed == {}

    def test_top_same_second_different_small_margin_no_hit(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.70), _cand("B", 0.65, _DIFFERENT)]
        )
        assert picked is None
        assert resolver._claimed == {}

    def test_top_same_second_different_large_margin_hits(self):
        """second 是 DIFFERENT 不阻塞 top：只对 top 做组级否决。"""
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.90), _cand("B", 0.30, _DIFFERENT)]
        )
        assert picked == ("A", False)
        assert resolver._claimed == {"A": "Old"}

    def test_top_same_second_subset_small_margin_no_hit(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.70), _cand("B", 0.65, _SUBSET)]
        )
        assert picked is None
        assert resolver._claimed == {}

    def test_top_same_second_subset_large_margin_hits(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.90), _cand("B", 0.30, _SUBSET)]
        )
        assert picked == ("A", False)
        assert resolver._claimed == {"A": "Old"}

    def test_only_free_candidate_same_hits(self):
        resolver = _resolver()
        picked = resolver._pick_r2("Old", [_cand("A", 0.80)])
        assert picked == ("A", False)
        assert resolver._claimed == {"A": "Old"}

    def test_only_free_candidate_different_does_not_hit(self):
        resolver = _resolver()
        picked = resolver._pick_r2("Old", [_cand("A", 0.80, _DIFFERENT)])
        assert picked is None
        assert resolver._claimed == {}

    def test_only_free_candidate_subset_does_not_hit(self):
        resolver = _resolver()
        picked = resolver._pick_r2("Old", [_cand("A", 0.80, _SUBSET)])
        assert picked is None
        assert resolver._claimed == {}

    def test_claimed_top_is_excluded_before_margin(self):
        resolver = _resolver()
        resolver._claimed["A"] = "Other"
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.99), _cand("B", 0.80)]
        )
        assert picked == ("B", False)
        assert resolver._claimed == {"A": "Other", "B": "Old"}

    def test_unit_conflict_does_not_claim(self):
        resolver = _resolver()
        picked = resolver._pick_r2(
            "Old", [_cand("A", 0.95, unit_conflict=True), _cand("B", 0.10)]
        )
        assert picked is None
        assert resolver._claimed == {}

    def test_top_below_threshold_does_not_claim(self):
        resolver = _resolver()
        picked = resolver._pick_r2("Old", [_cand("A", 0.40)])
        assert picked is None
        assert resolver._claimed == {}


# ---------------------------------------------------------------------------
# A2-4a：d9_conflict / group_vetoed 内部语义与日志拆分
# ---------------------------------------------------------------------------

_TRUTH_TEMPLATE_FP = build_group_fingerprint(
    ["Press", "State", "Label"], "100ms", ""
)
_TRUTH_IDENTITY = {
    "original_name": "Press",
    "kind": "mdf",
    "unit": "bar",
    "device": "Dev1",
    "ecu": "ECU_A",
    "group_ref": "g0",
}


class _TruthLoader:
    """info 可缺失、组关系可选的 loader 替身（A2-4a 真值表专用）。"""

    def __init__(self, infos, group_fp=None, *, groups_available=True):
        self._infos = infos
        self.var_names = list(infos)
        self._group_fp = group_fp
        self._groups_available = groups_available

    def get_channel_info(self, name):
        return self._infos[name]

    def get_var_group_index(self, name):
        if not self._groups_available:
            raise AttributeError("组接口不可用")
        return 0

    def get_group_fingerprint(self, gi):
        if not self._groups_available:
            raise AttributeError("组接口不可用")
        return dict(self._group_fp)


def _truth_loader(info_kind, relation):
    if info_kind == "none":
        old_info = None
    elif info_kind == "conflict":
        old_info = mdf_info("Press", "degC", "Dev9", "ECU_B")
    else:
        old_info = mdf_info("Press", "bar", "Dev1", "ECU_A")
    other = mdf_info("Press", "degC", "Dev3", "ECU_C")
    if relation == "different":
        fp = build_group_fingerprint(["Press", "Decoy"], "100ms", "")
    else:
        fp = build_group_fingerprint(["Press", "State", "Label"], "100ms", "")
    return _TruthLoader(
        {"Old": old_info, "Other": other},
        fp,
        groups_available=(relation != "unknown"),
    )


@pytest.mark.parametrize(
    "info_kind,relation,expect_demoted,expect_d9_log,expect_group_log",
    [
        ("consistent", "same", False, False, False),
        ("consistent", "different", True, False, True),
        ("conflict", "same", True, True, False),
        ("conflict", "different", True, True, True),
        ("none", "same", False, False, False),
        ("none", "different", True, False, True),
        ("consistent", "unknown", False, False, False),
        ("conflict", "unknown", True, True, False),
    ],
)
def test_d9_group_truth_table(
    info_kind,
    relation,
    expect_demoted,
    expect_d9_log,
    expect_group_log,
    caplog,
):
    """info 有/无 × D9 一致/矛盾 × group 一致/不一致：终态与日志各归各位。"""
    cfg = _config(["Old"], _TRUTH_IDENTITY, _TRUTH_TEMPLATE_FP)
    loader = _truth_loader(info_kind, relation)
    with caplog.at_level(
        logging.WARNING, logger="src.core.template_identity"
    ):
        _resolved, _remap, demoted = resolve_identities(cfg, loader)

    assert demoted == (["Old"] if expect_demoted else [])
    messages = [record.getMessage() for record in caplog.records]
    assert any("身份矛盾" in message for message in messages) is expect_d9_log
    assert (
        any("组级不一致" in message for message in messages)
        is expect_group_log
    )


def test_d9_conflict_unique_same_name_still_not_demoted(caplog):
    """D9 矛盾但 L2 唯一同名候选回选自身：唯一即信例外仍在，且不记降占位。"""
    cfg = session(
        PlotConfig(
            curves=["Press"],
            curve_identities={"Press": mdf_identity("Press", "bar")},
        )
    )
    loader = FakeLoader({"Press": mdf_info("Press", "degC")})
    with caplog.at_level(
        logging.WARNING, logger="src.core.template_identity"
    ):
        resolved, _remap, demoted = resolve_identities(cfg, loader)

    assert demoted == []
    assert resolved.pages[0].plots[0].curves == ["Press"]
    assert not any(
        "降占位" in record.getMessage() for record in caplog.records
    )


class TestR2AndL05GateClosure:
    """第 8 轮 N-P1-01 / N-P1-02：R2 拒收不被 L2 救回，L0.5 服从组级闸门。"""

    def test_r2_rejected_unit_conflict_not_rescued_by_l2(self):
        # Press_G0 被前曲线占用后，只剩唯一 SAME 组候选 Press_G1，但单位冲突
        # （模板 bar vs 候选 degC）→ R2 拒收后不得被 L2 唯一未占用候选救回。
        loader = GroupLoader(
            infos={
                "Press_G0": mdf_info("Press", "bar", "Dev1", "ECU_A"),
                "Press_G1": mdf_info("Press", "degC", "Dev1", "ECU_A"),
                "AuxA": mdf_info("AuxA", "s"),
                "AuxB": mdf_info("AuxB", "s"),
            },
            groups={"Press_G0": 0, "AuxA": 0, "Press_G1": 1, "AuxB": 1},
            fingerprints={
                0: build_group_fingerprint(["Press", "AuxA"], "BusA", ""),
                1: build_group_fingerprint(["Press", "AuxB"], "BusB", ""),
            },
        )
        fp_b = build_group_fingerprint(["Press", "AuxB"], "BusB", "")
        cfg = PlotSessionConfig(
            pages=[
                PlotPageConfig(
                    plots=[
                        PlotConfig(
                            curves=["Press_G0", "TplPress"],
                            curve_identities={
                                "Press_G0": {
                                    "original_name": "Press", "kind": "mdf",
                                    "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
                                },
                                "TplPress": {
                                    "original_name": "Press", "kind": "mdf",
                                    "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
                                    "group_ref": "gB",
                                },
                            },
                            group_fingerprints={"gB": fp_b},
                        )
                    ]
                )
            ]
        )
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert "TplPress" not in remap
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press_G0", "TplPress"]

    def test_r2_rejected_unit_conflict_no_si_not_rescued_by_l2(self):
        # 无 device/ecu（跳过 L1）：纯 R2→L2 路径下唯一未占用 SAME 组候选
        # 因单位冲突被 R2 拒收，不得被 L2 救回绑定。
        loader = GroupLoader(
            infos={
                "Press_G0": mdf_info("Press", "bar"),
                "Press_G1": mdf_info("Press", "degC"),
                "AuxA": mdf_info("AuxA", "s"),
                "AuxB": mdf_info("AuxB", "s"),
            },
            groups={"Press_G0": 0, "AuxA": 0, "Press_G1": 1, "AuxB": 1},
            fingerprints={
                0: build_group_fingerprint(["Press", "AuxA"], "BusA", ""),
                1: build_group_fingerprint(["Press", "AuxB"], "BusB", ""),
            },
        )
        fp_b = build_group_fingerprint(["Press", "AuxB"], "BusB", "")
        cfg = PlotSessionConfig(
            pages=[
                PlotPageConfig(
                    plots=[
                        PlotConfig(
                            curves=["Press_G0", "TplPress"],
                            curve_identities={
                                "Press_G0": {"original_name": "Press", "kind": "mdf", "unit": "bar"},
                                "TplPress": {
                                    "original_name": "Press", "kind": "mdf",
                                    "unit": "bar", "group_ref": "gB",
                                },
                            },
                            group_fingerprints={"gB": fp_b},
                        )
                    ]
                )
            ]
        )
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert "TplPress" not in remap
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press_G0", "TplPress"]

    def test_r2_rejected_low_score_not_rescued_by_l2(self):
        # 候选 0 被前曲线占用；剩余候选 1 为 UNKNOWN 组关系（模拟无组指纹）
        # 且 R2 评分低于阈值 → 不得被 L2 唯一未占用候选救回。
        loader = GroupLoader(
            infos={
                "Press_G0": mdf_info("Press", "bar"),
                "Press_G1": mdf_info("Press", "bar"),
                "AuxA": mdf_info("AuxA", "s"),
            },
            groups={"Press_G0": 0, "AuxA": 0, "Press_G1": 1},
            fingerprints={
                0: build_group_fingerprint(["Press", "AuxA"], "BusA", ""),
                1: {"acq_name": "", "comment": "", "names_hash": [], "truncated": False},
            },
        )
        tpl_fp = build_group_fingerprint(["Press", "S1", "S2", "S3"], "BusZ", "")
        cfg = PlotSessionConfig(
            pages=[
                PlotPageConfig(
                    plots=[
                        PlotConfig(
                            curves=["Press_G0", "TplPress"],
                            curve_identities={
                                "Press_G0": {"original_name": "Press", "kind": "mdf", "unit": "bar"},
                                "TplPress": {
                                    "original_name": "Press", "kind": "mdf",
                                    "unit": "bar", "group_ref": "gT",
                                },
                            },
                            group_fingerprints={"gT": tpl_fp},
                        )
                    ]
                )
            ]
        )
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert "TplPress" not in remap
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press_G0", "TplPress"]

    def test_l05_alias_blocked_by_different_group_gate(self):
        # 兄弟组同设备 (ECU_A, Dev1)：L0 组级否决后 L0.5 不得绕过闸门吞掉 group_vetoed。
        loader = GroupLoader(
            infos={
                "Press": mdf_info("Press", "bar", "Dev1", "ECU_A"),
                "AuxB": mdf_info("AuxB", ""),
            },
            groups={"Press": 0, "AuxB": 0},
            fingerprints={
                0: build_group_fingerprint(["Press", "AuxB"], "BusB", ""),
            },
        )
        tpl_fp = build_group_fingerprint(["Press", "AuxA"], "BusA", "")
        cfg = PlotSessionConfig(
            pages=[
                PlotPageConfig(
                    plots=[
                        PlotConfig(
                            curves=["Press"],
                            curve_identities={
                                "Press": {
                                    "original_name": "Press", "kind": "mdf",
                                    "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
                                    "group_ref": "gA",
                                }
                            },
                            group_fingerprints={"gA": tpl_fp},
                            device_aliases={"Press": {"ecu": "ECU_A", "device": "Dev1"}},
                        )
                    ]
                )
            ]
        )
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == ["Press"]
        assert resolved.pages[0].plots[0].curves == []
        assert resolved.pages[0].plots[0].invalid_curves == ["Press"]

    def test_l05_alias_allowed_in_same_group(self):
        # 同一组内仅换了设备标识：组级闸门放行，L0.5 别名照常命中。
        fp_same = build_group_fingerprint(["Press", "AuxA"], "BusA", "")
        loader = GroupLoader(
            infos={
                "Press": mdf_info("Press", "bar", "Dev2", "ECU_B"),
                "AuxA": mdf_info("AuxA", ""),
            },
            groups={"Press": 0, "AuxA": 0},
            fingerprints={0: fp_same},
        )
        cfg = PlotSessionConfig(
            pages=[
                PlotPageConfig(
                    plots=[
                        PlotConfig(
                            curves=["Press"],
                            curve_identities={
                                "Press": {
                                    "original_name": "Press", "kind": "mdf",
                                    "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
                                    "group_ref": "gA",
                                }
                            },
                            group_fingerprints={"gA": fp_same},
                            device_aliases={"Press": {"ecu": "ECU_B", "device": "Dev2"}},
                        )
                    ]
                )
            ]
        )
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press"]
