"""R2 组指纹评分级联（C3）：命中、阈值、margin、单位冲突与占用。"""

from __future__ import annotations

from src.core.group_fingerprint import build_group_fingerprint
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import _Resolver, resolve_identities

from tests.unit.core.test_template_identity import mdf_info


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
        # （g1 与模板共享 3/4 个名字，单独评分仍 ≥0.60）
        loader = _loader(TEMPLATE_NAMES, ["Press", "State", "Label", "Other"])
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
