"""template_identity 匹配引擎单测（身份匹配 C2 / D4/D6/D9/D10/D12）。

全部用合成 loader 替身（var_names + get_channel_info），零 Qt、零磁盘。
info dict 形状与 MDFLazyLoader/BLFLazyLoader.get_channel_info 同构。
"""

from types import SimpleNamespace

import pytest

from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import (
    _Resolver,
    identity_from_channel_info,
    resolve_identities,
)


def mdf_info(original_name, unit="", device=None, ecu=None):
    return {
        "meta": SimpleNamespace(original_name=original_name, unit=unit),
        "source": {"path": device, "name": ecu},
    }


def blf_info(original_name, frame, can_id, *, unit="", extended=False, bus=0):
    return {
        "meta": SimpleNamespace(original_name=original_name, unit=unit),
        "can": {
            "message_name": frame,
            "can_id": can_id,
            "is_extended": extended,
            "bus_channel_index": bus,
        },
    }


class FakeLoader:
    def __init__(self, infos: dict):
        self._infos = infos
        self.var_names = list(infos)

    def get_channel_info(self, name):
        return self._infos[name]


def session(*plots, v2=True):
    plots = list(plots)
    if v2:
        return PlotSessionConfig(
            pages=[PlotPageConfig(plots=list(plots))],
            plots=[
                PlotConfig.from_dict(p.to_dict()) for p in plots
            ],  # from_dict 口径：顶层与 pages 独立对象
        )
    return PlotSessionConfig(plots=plots)


def mdf_identity(original_name, unit=None, device=None, ecu=None):
    entry = {"original_name": original_name, "kind": "mdf"}
    if unit:
        entry["unit"] = unit
    if device:
        entry["device"] = device
    if ecu:
        entry["ecu"] = ecu
    return entry


def blf_identity(original_name, frame, can_id, *, unit=None, extended=False, bus=0):
    entry = {
        "original_name": original_name, "kind": "blf", "frame": frame,
        "can_id": can_id, "extended": extended, "bus_channel": bus,
    }
    if unit:
        entry["unit"] = unit
    return entry


class TestL0:
    def test_identity_hit_no_remap(self):
        cfg = session(PlotConfig(curves=["Press_G0", "Speed"]))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar"),
            "Press_G1": mdf_info("Press", "degC"),
            "Speed": mdf_info("Speed", "km/h"),
        })
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["Press_G0", "Speed"]

    def test_old_doc_without_identity_keeps_l0(self):
        """D9 残余风险披露：旧档无身份条目，同名换内容不可检测，维持现状。"""
        cfg = session(PlotConfig(curves=["Press_G0"]))
        loader = FakeLoader({"Press_G0": mdf_info("Press", "degC")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["Press_G0"]

    def test_consistent_identity_keeps_l0(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", "bar", "Dev1", "ECU_A")},
        ))
        loader = FakeLoader({"Press_G0": mdf_info("Press", "bar", "Dev1", "ECU_A")})
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}


class TestDeviceAlias:
    """R5：L0.5 设备别名唯一命中。"""

    def test_alias_picks_the_aliased_device(self):
        """别名 + 裸名唯一命中：直接落到用户映射过的设备。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            device_aliases={"Press_G0": {"ecu": "ECU_A", "device": "Dev1"}},
        ))
        loader = FakeLoader({
            "Press_G1": mdf_info("Press", "bar", "Dev1", "ECU_A"),
            "Press_G2": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.pages[0].plots[0].curves == ["Press_G1"]
        assert demoted == []

    def test_alias_works_without_identity_entry(self):
        """旧模板无身份条目：别名按裸名 + 设备命中。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            device_aliases={"Press_G0": {"ecu": "ECU_B", "device": "Dev2"}},
        ))
        loader = FakeLoader({
            "Press_G1": mdf_info("Press", "bar", "Dev1", "ECU_A"),
            "Press_G2": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G2"}

    def test_ambiguous_alias_does_not_guess(self):
        """同设备同裸名多候选 → 别名不构成唯一证据，一律不猜。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            device_aliases={"Press_G0": {"ecu": "ECU_A", "device": "Dev1"}},
        ))
        loader = FakeLoader({
            "Press_G1": mdf_info("Press", "bar", "Dev1", "ECU_A"),
            "Press_G2": mdf_info("Press", "degC", "Dev1", "ECU_A"),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}

    def test_alias_without_device_info_is_ignored(self):
        """空别名等于没写：不得改变原有级联结果。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            device_aliases={"Press_G0": {}},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar", "Dev1", "ECU_A"),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}


class TestD9:
    def _swapped_loader(self):
        # BL-1 场景：组序对调后 Press_G0 同名仍在但单位 bar↔degC
        return FakeLoader({
            "Press_G0": mdf_info("Press", "degC", "Dev2", "ECU_B"),
            "Press_G1": mdf_info("Press", "bar", "Dev1", "ECU_A"),
        })

    def test_unit_contradiction_demotes_and_l1_finds_correct(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", "bar", "Dev1", "ECU_A")},
        ))
        resolved, remap, demoted = resolve_identities(cfg, self._swapped_loader())
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.pages[0].plots[0].curves == ["Press_G1"]
        # M-1 方案乙：矛盾但 L1 唯一命中 → 正常 remap，不降占位
        assert demoted == []

    def test_original_name_mismatch_demotes(self):
        cfg = session(PlotConfig(
            curves=["X"],
            curve_identities={"X": mdf_identity("Press", "bar", device="D")},
        ))
        loader = FakeLoader({
            "X": mdf_info("Other", "bar", "D"),
            "Y": mdf_info("Press", "bar", "D"),
        })
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"X": "Y"}
        assert resolved.pages[0].plots[0].curves == ["Y"]

    def test_fingerprint_contradiction_demotes(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", "bar", "Dev1")},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar", "Dev9"),
            "Press_G1": mdf_info("Press", "bar", "Dev1"),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}

    def test_blf_quadruple_contradiction_demotes(self):
        cfg = session(PlotConfig(
            curves=["EngineData.EngineSpeed_G0"],
            curve_identities={
                "EngineData.EngineSpeed_G0": blf_identity("EngineSpeed", "EngineData", 0x1A0, bus=0)
            },
        ))
        loader = FakeLoader({
            "EngineData.EngineSpeed_G0": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=1),
            "EngineData.EngineSpeed_G1": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=0),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"EngineData.EngineSpeed_G0": "EngineData.EngineSpeed_G1"}

    def test_demote_unique_candidate_l2_reselects_self(self):
        """D10 字面口径：D9 降级后 L2 唯一候选仍可回选自身（无更优候选时
        维持现状绘制），不构成改名、不计入 remap、不降占位。"""
        cfg = session(PlotConfig(
            curves=["Press"],
            curve_identities={"Press": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({"Press": mdf_info("Press", "degC")})
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press"]

    def test_empty_units_not_compared(self):
        """双方单位均非空才比对：'-' 与 '' 都视为空。"""
        cfg = session(PlotConfig(
            curves=["Press"],
            curve_identities={"Press": mdf_identity("Press")},
        ))
        loader = FakeLoader({"Press": mdf_info("Press", "-")})
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}


class TestFailClosed:
    """M-1 方案乙（用户拍板）：D9 矛盾 + 无法唯一重映射 → 降占位不绘制。"""

    def test_d9_unit_contradiction_multi_candidate_demoted(self):
        """无 SI + 单位矛盾 + 多候选 + 原名仍在 → 移入 invalid_curves。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "bar"),
        })
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == ["Press_G0"]
        p = resolved.pages[0].plots[0]
        assert p.curves == []
        assert p.invalid_curves == ["Press_G0"]
        # 顶层独立对象同步（MJ-5）
        assert resolved.plots[0].curves == []
        assert resolved.plots[0].invalid_curves == ["Press_G0"]

    def test_d9_original_name_contradiction_multi_demoted(self):
        cfg = session(PlotConfig(
            curves=["X"],
            curve_identities={"X": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({
            "X": mdf_info("Other", "bar"),
            "Y": mdf_info("Press", "bar"),
            "Z": mdf_info("Press", "bar"),
        })
        resolved, _remap, demoted = resolve_identities(cfg, loader)
        # L1 无指纹不命中；L2 键 X 无索引命中 → 降占位
        assert demoted == ["X"]
        assert resolved.pages[0].plots[0].curves == []
        assert resolved.pages[0].plots[0].invalid_curves == ["X"]

    def test_blf_quadruple_contradiction_multi_demoted(self):
        cfg = session(PlotConfig(
            curves=["EngineData.EngineSpeed_G0"],
            curve_identities={
                "EngineData.EngineSpeed_G0": blf_identity("EngineSpeed", "EngineData", 0x1A0, bus=0)
            },
        ))
        loader = FakeLoader({
            "EngineData.EngineSpeed_G0": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=1),
            "EngineData.EngineSpeed_G1": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=2),
        })
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == ["EngineData.EngineSpeed_G0"]
        assert resolved.pages[0].plots[0].curves == []
        assert resolved.pages[0].plots[0].invalid_curves == ["EngineData.EngineSpeed_G0"]

    def test_old_doc_no_identity_unchanged(self):
        """旧档无身份条目：L0 维持现状，不降占位（残余风险 #3 不变）。"""
        cfg = session(PlotConfig(curves=["Press_G0"]))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "bar"),
        })
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press_G0"]

    def test_pure_missing_l3_not_demoted(self):
        """纯名字缺失的 L3 不走 fail-closed（套用端因缺失自然落占位）。"""
        cfg = session(PlotConfig(
            curves=["Press_G9"],
            curve_identities={"Press_G9": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar"),
            "Press_G1": mdf_info("Press", "degC"),
        })
        resolved, _remap, demoted = resolve_identities(cfg, loader)
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press_G9"]
        assert resolved.pages[0].plots[0].invalid_curves == []

    def test_conflict_l3_not_demoted(self):
        """冲突被占用的 L3 不走 fail-closed（m-1/m-2 路径维持现状）。"""
        cfg = session(PlotConfig(
            curves=["A_G0", "B_G0"],
            curve_identities={
                "A_G0": mdf_identity("X", device="D"),
                "B_G0": mdf_identity("X", device="D"),
            },
        ))
        loader = FakeLoader({"X_G7": mdf_info("X", device="D")})
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"A_G0": "X_G7"}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["X_G7", "B_G0"]

    def test_demoted_idempotent(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_settings={"Press_G0": {"factor": 2.0}},
            curve_identities={"Press_G0": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "bar"),
        })
        resolved, _remap, demoted = resolve_identities(cfg, loader)
        assert demoted == ["Press_G0"]
        again, remap2, demoted2 = resolve_identities(resolved, loader)
        assert remap2 == {}
        assert demoted2 == []
        assert again.pages[0].plots[0].curves == []
        assert again.pages[0].plots[0].invalid_curves == ["Press_G0"]

    def test_demoted_keeps_identity_and_settings_keys(self):
        """降占位不改名：身份/设置键原位保留（复活时带回）。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_settings={"Press_G0": {"display_name": "自定义"}},
            curve_identities={"Press_G0": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "bar"),
        })
        resolved, _remap, _demoted = resolve_identities(cfg, loader)
        p = resolved.pages[0].plots[0]
        assert p.curve_settings == {"Press_G0": {"display_name": "自定义"}}
        assert "Press_G0" in p.curve_identities

    def test_demoted_dedup_across_plots(self):
        cfg = session(
            PlotConfig(curves=["Press_G0"],
                       curve_identities={"Press_G0": mdf_identity("Press", "bar")}),
            PlotConfig(curves=["Press_G0"],
                       curve_identities={"Press_G0": mdf_identity("Press", "bar")}),
        )
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "bar"),
        })
        resolved, _remap, demoted = resolve_identities(cfg, loader)
        assert demoted == ["Press_G0"]  # 去重
        for p in resolved.pages[0].plots:
            assert p.curves == []
            assert p.invalid_curves == ["Press_G0"]

    def test_demote_then_claimed_by_later_remap(self):
        """聚焦评审 m-1「先降后占」：后置曲线经全指纹 L1 合法占用降占位名
        → 保留曲线侧、invalid 不共存、demoted 口径撤销（不计数已绘制）。"""
        cfg = session(PlotConfig(
            curves=["Press_G0", "Old"],
            curve_identities={
                "Press_G0": mdf_identity("Press", "bar"),  # 无 SI，单位矛盾
                "Old": mdf_identity("Press", "degC", "Dev1", "ECU_A"),  # 全 SI
            },
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC", "Dev1", "ECU_A"),
            "Press_G1": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"Old": "Press_G0"}
        assert demoted == []  # 实际被绘制，不计降占位
        p = resolved.pages[0].plots[0]
        assert p.curves == ["Press_G0"]
        assert p.invalid_curves == []
        assert resolved.plots[0].curves == ["Press_G0"]
        assert resolved.plots[0].invalid_curves == []

    def test_demote_then_claimed_cross_plot(self):
        """m-1 跨子图变体：plot1 降占位名被 plot2 合法 remap 绘制 →
        plot1 占位保留（跨格同名允许），但全局 demoted 口径撤销。"""
        cfg = session(
            PlotConfig(curves=["Press_G0"],
                       curve_identities={"Press_G0": mdf_identity("Press", "bar")}),
            PlotConfig(curves=["Old"],
                       curve_identities={"Old": mdf_identity("Press", "degC", "Dev1", "ECU_A")}),
        )
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC", "Dev1", "ECU_A"),
            "Press_G1": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"Old": "Press_G0"}
        assert demoted == []
        assert resolved.pages[0].plots[0].invalid_curves == ["Press_G0"]
        assert resolved.pages[0].plots[1].curves == ["Press_G0"]


class TestMergeDemoted:
    def test_empty_demoted_identical(self):
        from src.core.template_identity import merge_demoted
        ratio, matched, unmatched = merge_demoted({"a"}, {"b"}, [])
        assert ratio == 0.5
        assert matched == {"a"}
        assert unmatched == {"b"}

    def test_demoted_in_denominator_and_unmatched(self):
        from src.core.template_identity import merge_demoted
        ratio, matched, unmatched = merge_demoted({"a"}, set(), ["Press_G0"])
        assert ratio == 0.5
        assert unmatched == {"Press_G0"}

    def test_all_demoted_ratio_zero(self):
        from src.core.template_identity import merge_demoted
        ratio, _matched, unmatched = merge_demoted(set(), set(), ["Press_G0"])
        assert ratio == 0.0
        assert unmatched == {"Press_G0"}

    def test_empty_total_ratio_one(self):
        from src.core.template_identity import merge_demoted
        ratio, _m, _u = merge_demoted(set(), set(), [])
        assert ratio == 1.0


class TestL1Mdf:
    def test_unique_fingerprint_hit(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", device="Dev1", ecu="ECU_A")},
        ))
        loader = FakeLoader({
            "Press_G5": mdf_info("Press", "bar", "Dev1", "ECU_A"),
            "Press_G9": mdf_info("Press", "degC", "Dev2", "ECU_B"),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G5"}

    def test_contradiction_veto_mj6(self):
        """MJ-6：{Dev1,ECU_A} vs {Dev1,ECU_B} 不得按 OR 命中。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", device="Dev1", ecu="ECU_A")},
        ))
        loader = FakeLoader({"Press_G7": mdf_info("Press", "bar", "Dev1", "ECU_B")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        # L1 矛盾否决；L2 键 Press 唯一候选 → 兜底命中（D10）
        assert remap == {"Press_G0": "Press_G7"}

    def test_contradiction_veto_with_alternative(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", device="Dev1", ecu="ECU_A")},
        ))
        loader = FakeLoader({
            "Press_G7": mdf_info("Press", "bar", "Dev1", "ECU_B"),
            "Press_G8": mdf_info("Press", "bar", "Dev1", "ECU_A"),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G8"}

    def test_no_si_entry_l1_impossible_falls_l2(self):
        """至少一对非空相等：无 SI 条目 L1 不可能命中，退 L2。"""
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press")},
        ))
        loader = FakeLoader({"Press_G3": mdf_info("Press", "bar")})
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G3"}

    def test_multiple_fingerprint_hits_no_guess(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", device="Dev1")},
        ))
        loader = FakeLoader({
            "Press_G1": mdf_info("Press", "bar", "Dev1"),
            "Press_G2": mdf_info("Press", "bar", "Dev1"),
        })
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["Press_G0"]


class TestL1Blf:
    def test_bus_renumber_unique_hit(self):
        """总线改号 buses=(0,1)→(1,2)：四元组失配 → L2 限定基名唯一候选。"""
        cfg = session(PlotConfig(
            curves=["EngineData.EngineSpeed_G0"],
            curve_identities={
                "EngineData.EngineSpeed_G0": blf_identity("EngineSpeed", "EngineData", 0x1A0, bus=0)
            },
        ))
        loader = FakeLoader({
            "EngineData.EngineSpeed_G1": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=1),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"EngineData.EngineSpeed_G0": "EngineData.EngineSpeed_G1"}

    def test_quadruple_hit_across_suffix_drift(self):
        cfg = session(PlotConfig(
            curves=["EngineData.EngineSpeed_G0"],
            curve_identities={
                "EngineData.EngineSpeed_G0": blf_identity("EngineSpeed", "EngineData", 0x1A0, bus=1)
            },
        ))
        loader = FakeLoader({
            "EngineData.EngineSpeed_G2": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=1),
            "EngineData.EngineSpeed_G3": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=2),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"EngineData.EngineSpeed_G0": "EngineData.EngineSpeed_G2"}

    def test_bus_subset_multi_candidate_l3(self):
        """MN-6 风险披露：换总线子集 → L1 失配且 L2 多候选 → 落占位。"""
        cfg = session(PlotConfig(
            curves=["EngineData.EngineSpeed_G0"],
            curve_identities={
                "EngineData.EngineSpeed_G0": blf_identity("EngineSpeed", "EngineData", 0x1A0, bus=0)
            },
        ))
        loader = FakeLoader({
            "EngineData.EngineSpeed_G1": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=1),
            "EngineData.EngineSpeed_G2": blf_info("EngineSpeed", "EngineData", 0x1A0, bus=2),
        })
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["EngineData.EngineSpeed_G0"]


class TestL2OldDoc:
    def test_mdf_suffix_drift_unique(self):
        cfg = session(PlotConfig(curves=["Press_G0"]))
        loader = FakeLoader({"Press_G1": mdf_info("Press", "bar")})
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}

    def test_mdf_multi_candidate_l3(self):
        cfg = session(PlotConfig(curves=["Press_G0"]))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "bar"),
        })
        # Press_G0 同名仍在 → L0 命中（旧档无身份不校验）
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}

    def test_mdf_absent_multi_candidate_l3(self):
        cfg = session(PlotConfig(curves=["Press_G2"]))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar"),
            "Press_G1": mdf_info("Press", "degC"),
        })
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["Press_G2"]

    def test_blf_qualified_to_bare(self):
        """BLF 限定名↔裸名双向（BL-2）：旧档限定名，当前裸名唯一。"""
        cfg = session(PlotConfig(curves=["EngineData.EngineSpeed_G0"]))
        loader = FakeLoader({"EngineSpeed": blf_info("EngineSpeed", "EngineData", 0x1A0)})
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"EngineData.EngineSpeed_G0": "EngineSpeed"}

    def test_blf_bare_to_qualified(self):
        cfg = session(PlotConfig(curves=["EngineSpeed_G0"]))
        loader = FakeLoader({
            "EngineData.EngineSpeed": blf_info("EngineSpeed", "EngineData", 0x1A0),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"EngineSpeed_G0": "EngineData.EngineSpeed"}

    def test_signal_name_with_dots_no_split(self):
        """D10：信号名本身含点，限定基名索引由 loader 构造，不做点号拆分。"""
        cfg = session(PlotConfig(curves=["Msg.Sig.Sub_G2"]))
        loader = FakeLoader({
            "Msg.Sig.Sub": blf_info("Sig.Sub", "Msg", 0x100),
        })
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Msg.Sig.Sub_G2": "Msg.Sig.Sub"}

    def test_placeholder_name_heuristic(self):
        """占位无身份（D2），跨文件回退靠 L2；改名后仍是占位。"""
        cfg = session(PlotConfig(curves=[], invalid_curves=["Press_G0"]))
        loader = FakeLoader({"Press_G1": mdf_info("Press", "bar")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.pages[0].plots[0].invalid_curves == ["Press_G1"]
        assert resolved.pages[0].plots[0].curves == []


class TestConflictAndStructure:
    def test_conflict_first_come_first_served(self):
        cfg = session(PlotConfig(
            curves=["A_G0", "B_G0"],
            curve_identities={
                "A_G0": mdf_identity("X", device="D"),
                "B_G0": mdf_identity("X", device="D"),
            },
        ))
        loader = FakeLoader({"X_G7": mdf_info("X", device="D")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"A_G0": "X_G7"}
        assert resolved.pages[0].plots[0].curves == ["X_G7", "B_G0"]

    def test_conflict_logs_warning(self, caplog):
        """终审 m-1：§3.2 明文要求冲突退 L3 必须 log warning。"""
        import logging

        cfg = session(PlotConfig(
            curves=["A_G0", "B_G0"],
            curve_identities={
                "A_G0": mdf_identity("X", device="D"),
                "B_G0": mdf_identity("X", device="D"),
            },
        ))
        loader = FakeLoader({"X_G7": mdf_info("X", device="D")})
        with caplog.at_level(logging.WARNING, logger="src.core.template_identity"):
            resolve_identities(cfg, loader)
        assert any(
            "冲突" in r.message and "B_G0" in r.message
            for r in caplog.records
        ), f"冲突退 L3 必须有 warning: {[r.message for r in caplog.records]}"

    def test_l0_claimed_by_other_logs_warning(self, caplog):
        """真实字面曲线优先：A_G0 不得抢占 X，冲突退 L3 且保留 X。"""
        import logging

        cfg = session(PlotConfig(
            curves=["A_G0", "X"],
            curve_identities={"A_G0": mdf_identity("X", device="D")},
        ))
        loader = FakeLoader({"X": mdf_info("X", device="D")})
        with caplog.at_level(logging.WARNING, logger="src.core.template_identity"):
            resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["A_G0", "X"]
        assert any("冲突" in r.message and "A_G0" in r.message for r in caplog.records)

    def test_same_name_two_plots_both_kept(self):
        """同一变量画在两个子图是正常资产，不得当冲突。"""
        cfg = session(
            PlotConfig(curves=["Press_G0"]),
            PlotConfig(curves=["Press_G0"]),
        )
        loader = FakeLoader({"Press_G1": mdf_info("Press")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.pages[0].plots[0].curves == ["Press_G1"]
        assert resolved.pages[0].plots[1].curves == ["Press_G1"]

    def test_from_dict_dual_structure_synced(self):
        """MJ-5：from_dict 顶层与 pages 独立对象，两份都要换名。"""
        cfg = PlotSessionConfig.from_dict({
            "plots": [{"curves": ["Press_G0"]}],
            "pages": [{"plots": [{"curves": ["Press_G0"]}]}],
        })
        assert cfg.plots[0] is not cfg.pages[0].plots[0]
        loader = FakeLoader({"Press_G1": mdf_info("Press")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.plots[0].curves == ["Press_G1"]
        assert resolved.pages[0].plots[0].curves == ["Press_G1"]

    def test_export_shared_structure_synced(self):
        shared = PlotConfig(curves=["Press_G0"])
        cfg = PlotSessionConfig(
            plots=[shared], pages=[PlotPageConfig(plots=[shared])]
        )
        loader = FakeLoader({"Press_G1": mdf_info("Press")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.plots[0] is resolved.pages[0].plots[0]
        assert resolved.plots[0].curves == ["Press_G1"]

    def test_settings_and_identity_keys_synced_orphan_kept(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_settings={
                "Press_G0": {"factor": 2.0},
                "orphan": {"display_name": "手改遗留"},
            },
            curve_identities={
                "Press_G0": mdf_identity("Press"),
                "orphan": mdf_identity("Ghost"),
            },
        ))
        loader = FakeLoader({"Press_G1": mdf_info("Press")})
        resolved, _remap, _demoted = resolve_identities(cfg, loader)
        p = resolved.pages[0].plots[0]
        assert p.curve_settings == {
            "Press_G1": {"factor": 2.0},
            "orphan": {"display_name": "手改遗留"},
        }
        assert set(p.curve_identities) == {"Press_G1", "orphan"}

    def test_original_config_untouched_d6(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press")},
        ))
        loader = FakeLoader({"Press_G1": mdf_info("Press")})
        resolved, _remap, _demoted = resolve_identities(cfg, loader)
        assert cfg.pages[0].plots[0].curves == ["Press_G0"]
        assert cfg.plots[0].curves == ["Press_G0"]
        assert resolved is not cfg

    def test_idempotent(self):
        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_settings={"Press_G0": {"factor": 2.0}},
            curve_identities={"Press_G0": mdf_identity("Press", "bar", "Dev1")},
        ))
        loader = FakeLoader({"Press_G1": mdf_info("Press", "bar", "Dev1")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        again, remap2, _demoted = resolve_identities(resolved, loader)
        assert remap2 == {}
        assert again.pages[0].plots[0].curves == ["Press_G1"]
        assert again.pages[0].plots[0].curve_settings == {"Press_G1": {"factor": 2.0}}
        assert again.plots[0].curves == ["Press_G1"]

    def test_v1_top_level_only(self):
        cfg = session(PlotConfig(curves=["Press_G0"]), v2=False)
        loader = FakeLoader({"Press_G1": mdf_info("Press")})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap == {"Press_G0": "Press_G1"}
        assert resolved.plots[0].curves == ["Press_G1"]


class TestRestoreIdentityRegressions:
    """恢复链路 R1/R2/R3：身份分配与 v2 权威视图的失败回归。"""

    @staticmethod
    def _rename_collision():
        plot = PlotConfig(
            curves=["Old", "X"],
            curve_identities={
                "Old": mdf_identity("Signal", device="Demo", ecu="ECU01"),
                "X": mdf_identity("Other", device="Demo", ecu="ECU01"),
            },
            curve_settings={
                "Old": {"display_name": "旧显示名", "factor": 2.0},
                "X": {"display_name": "X显示名", "factor": 3.0},
            },
        )
        return session(plot), FakeLoader({
            "X": mdf_info("Signal", device="Demo", ecu="ECU01"),
        })

    def test_r1_rename_collision_fails_closed_without_metadata_leak(self):
        """Old→X 碰撞不得串元数据；X 身份矛盾按 D9 降占位。"""
        cfg, loader = self._rename_collision()
        resolved, remap, demoted = resolve_identities(cfg, loader)
        plot = resolved.pages[0].plots[0]

        assert plot.curves == ["Old"]
        assert plot.invalid_curves == ["X"]
        assert remap == {}
        assert demoted == ["X"]
        assert plot.curve_settings == {
            "Old": {"display_name": "旧显示名", "factor": 2.0},
            "X": {"display_name": "X显示名", "factor": 3.0},
        }
        assert plot.curve_identities == {
            "Old": mdf_identity("Signal", device="Demo", ecu="ECU01"),
            "X": mdf_identity("Other", device="Demo", ecu="ECU01"),
        }
        assert resolved.plots[0].to_dict() == plot.to_dict()

    def test_r1_rename_collision_second_resolve_is_idempotent(self):
        """碰撞首次解析后，二次 resolve 的曲线/占位/设置/身份必须完全不变。"""
        cfg, loader = self._rename_collision()
        first, _remap1, _demoted1 = resolve_identities(cfg, loader)
        second, remap2, demoted2 = resolve_identities(first, loader)

        assert second.to_dict() == first.to_dict()
        assert remap2 == {}
        assert demoted2 == []
        assert second.plots[0].to_dict() == second.pages[0].plots[0].to_dict()

    @pytest.mark.parametrize(
        "placeholder_first", [True, False], ids=["placeholder-first", "curve-first"]
    )
    def test_r2_real_curve_claims_unique_channel_before_placeholder(self, placeholder_first):
        """占位在前/在后都先分配真实曲线，唯一通道不能被占位抢先 claim。"""
        placeholder = PlotPageConfig(
            title="placeholder",
            plots=[PlotConfig(curves=[], invalid_curves=["Press_G0"])],
        )
        real = PlotPageConfig(
            title="real",
            plots=[PlotConfig(curves=["Press_G2"])],
        )
        pages = [placeholder, real] if placeholder_first else [real, placeholder]
        cfg = PlotSessionConfig(pages=pages)
        loader = FakeLoader({"Press_G1": mdf_info("Press", "bar")})

        resolved, remap, demoted = resolve_identities(cfg, loader)
        by_title = {page.title: page.plots[0] for page in resolved.pages}

        assert by_title["real"].curves == ["Press_G1"]
        assert by_title["real"].invalid_curves == []
        assert by_title["placeholder"].curves == []
        assert by_title["placeholder"].invalid_curves == ["Press_G0"]
        assert remap == {"Press_G2": "Press_G1"}
        assert demoted == []

    @pytest.mark.parametrize(
        "placeholder_first", [True, False], ids=["placeholder-first", "curve-first"]
    )
    def test_r2_identified_placeholder_does_not_reserve_real_name(self, placeholder_first):
        """带身份占位也不能阻挡真实曲线抢占唯一通道。"""
        placeholder = PlotPageConfig(
            title="placeholder",
            plots=[PlotConfig(
                curves=[], invalid_curves=["Press_G0"],
                curve_identities={"Press_G0": mdf_identity("Press", "bar")},
            )],
        )
        real = PlotPageConfig(
            title="real",
            plots=[PlotConfig(curves=["Press_G2"])],
        )
        pages = [placeholder, real] if placeholder_first else [real, placeholder]
        cfg = PlotSessionConfig(pages=pages)
        loader = FakeLoader({"Press_G0": mdf_info("Press", "bar")})

        resolved, remap, demoted = resolve_identities(cfg, loader)
        again, remap2, demoted2 = resolve_identities(resolved, loader)
        by_title = {page.title: page.plots[0] for page in resolved.pages}

        assert by_title["real"].curves == ["Press_G0"]
        assert by_title["real"].invalid_curves == []
        assert by_title["placeholder"].curves == []
        assert by_title["placeholder"].invalid_curves == ["Press_G0"]
        assert remap == {"Press_G2": "Press_G0"}
        assert demoted == []
        assert again.to_dict() == resolved.to_dict()
        assert remap2 == {}
        assert demoted2 == []

    def test_r1_renamed_source_metadata_overrides_target_orphan(self):
        """Old→X 时源设置/身份胜出，目标键上的孤儿元数据不得污染结果。"""
        cfg = session(PlotConfig(
            curves=["Old"],
            curve_settings={
                "Old": {"display_name": "源显示名", "factor": 2.0},
                "X": {"display_name": "孤儿显示名", "factor": 9.0},
            },
            curve_identities={
                "Old": mdf_identity("Signal", device="Demo", ecu="ECU01"),
                "X": mdf_identity("Other", device="Demo", ecu="ECU01"),
            },
        ))
        loader = FakeLoader({
            "X": mdf_info("Signal", device="Demo", ecu="ECU01"),
        })

        resolved, remap, demoted = resolve_identities(cfg, loader)
        again, remap2, demoted2 = resolve_identities(resolved, loader)
        plot = resolved.pages[0].plots[0]

        assert plot.curves == ["X"]
        assert plot.invalid_curves == []
        assert plot.curve_settings == {"X": {"display_name": "源显示名", "factor": 2.0}}
        assert plot.curve_identities == {
            "X": mdf_identity("Signal", device="Demo", ecu="ECU01"),
        }
        assert remap == {"Old": "X"}
        assert demoted == []
        assert again.to_dict() == resolved.to_dict()
        assert remap2 == {}
        assert demoted2 == []

    @pytest.mark.parametrize("reverse", [False, True], ids=["a-first", "b-first"])
    def test_r1_renamed_curve_does_not_release_literal_name_to_another_curve(self, reverse):
        """整批真实曲线解析期间，改名旧名仍属全局预留，不得被后一曲线链式抢占。"""
        a = PlotConfig(
            curves=["A_G0"],
            curve_identities={"A_G0": mdf_identity("A", device="Demo_A")},
        )
        b = PlotConfig(
            curves=["B_G0"],
            curve_identities={"B_G0": mdf_identity("B", device="Demo_B")},
        )
        pages = [
            PlotPageConfig(title="a", plots=[a]),
            PlotPageConfig(title="b", plots=[b]),
        ]
        if reverse:
            pages.reverse()
        cfg = PlotSessionConfig(pages=pages)
        loader = FakeLoader({
            "A_G0": mdf_info("B", device="Demo_B"),
            "B_G0": mdf_info("C", device="Demo_C"),
            "C_G0": mdf_info("A", device="Demo_A"),
        })

        resolved, remap, demoted = resolve_identities(cfg, loader)
        by_title = {page.title: page.plots[0] for page in resolved.pages}

        assert remap == {"A_G0": "C_G0"}
        assert by_title["a"].curves == ["C_G0"]
        assert by_title["b"].curves == []
        assert by_title["b"].invalid_curves == ["B_G0"]
        assert demoted == ["B_G0"]

    def test_r3_shared_plot_object_is_resolved_once_without_metadata_loss(self, monkeypatch):
        """权威页共享同一 Plot 对象时只解析一次，不能二次处理同一份元数据。"""
        import src.core.template_identity as identity_module

        resolved_names: list[str] = []
        real_resolve = identity_module._Resolver.resolve_curve

        def record_resolve(self, name, *args, **kwargs):
            resolved_names.append(name)
            return real_resolve(self, name, *args, **kwargs)

        monkeypatch.setattr(identity_module._Resolver, "resolve_curve", record_resolve)
        shared = PlotConfig(
            curves=["Press_G0"],
            curve_settings={"Press_G0": {"display_name": "压力", "factor": 2.0}},
            curve_identities={
                "Press_G0": mdf_identity("Press", "bar", "Dev1"),
            },
        )
        cfg = PlotSessionConfig(pages=[
            PlotPageConfig(title="first", plots=[shared]),
            PlotPageConfig(title="second", plots=[shared]),
        ])
        loader = FakeLoader({"Press_G0": mdf_info("Press", "bar", "Dev1")})

        resolved, remap, demoted = resolve_identities(cfg, loader)

        assert remap == {}
        assert demoted == []
        assert resolved_names == ["Press_G0"]
        for page in resolved.pages:
            plot = page.plots[0]
            assert plot.curves == ["Press_G0"]
            assert plot.curve_settings == {
                "Press_G0": {"display_name": "压力", "factor": 2.0},
            }
            assert plot.curve_identities == {
                "Press_G0": mdf_identity("Press", "bar", "Dev1"),
            }

    def test_r3_v2_pages_are_authoritative_and_sync_v1_fallback_view(self):
        """顶层 v1 回退视图与 pages 分歧时，不参与 remap/demoted/统计。"""
        from src.core.template_identity import merge_demoted

        cfg = PlotSessionConfig.from_dict({
            "pages": [{
                "title": "authoritative",
                "plots": [{
                    "curves": ["Press_G0"],
                    "curve_settings": {"Press_G0": {"factor": 2.0}},
                    "curve_identities": {
                        "Press_G0": mdf_identity("Press", "bar", "Dev1"),
                    },
                }],
            }],
            "plots": [{
                "curves": ["Ghost_G0", "Lost"],
                "curve_settings": {
                    "Ghost_G0": {"factor": 9.0},
                    "Lost": {"display_name": "回退视图"},
                },
                "curve_identities": {
                    "Ghost_G0": mdf_identity("Ghost", "bar", "Dev1"),
                    "Lost": mdf_identity("Ghost", "bar", "Dev1"),
                },
            }],
        })
        loader = FakeLoader({
            "Press_G0": mdf_info("Other", "bar", "Dev2"),
            "Press_G5": mdf_info("Press", "bar", "Dev1"),
            "Ghost_G7": mdf_info("Ghost", "bar", "Dev1"),
            "Lost": mdf_info("Other", "bar", "Dev1"),
        })

        resolved, remap, demoted = resolve_identities(cfg, loader)
        authoritative = resolved.pages[0].plots[0]

        assert authoritative.curves == ["Press_G5"]
        assert authoritative.invalid_curves == []
        assert authoritative.curve_settings == {"Press_G5": {"factor": 2.0}}
        assert remap == {"Press_G0": "Press_G5"}
        assert demoted == []
        # v2 顶层 plots 是第 1 页的兼容回退视图，必须同步权威页而非独立解析。
        assert resolved.plots[0].to_dict() == authoritative.to_dict()

        page_vars = {
            name
            for page in resolved.normalized_pages()
            for plot in page.plots
            for name in plot.curves
        }
        current = set(loader.var_names)
        ratio, matched, unmatched = merge_demoted(
            page_vars & current, page_vars - current, demoted
        )
        assert matched == {"Press_G5"}
        assert unmatched == set()
        assert ratio == 1.0


class TestGuards:
    def test_none_loader(self):
        cfg = session(PlotConfig(curves=["a"]))
        resolved, remap, _demoted = resolve_identities(cfg, None)
        assert resolved is cfg
        assert remap == {}

    def test_csv_loader_without_gci(self):
        """D8：CSV/Excel 无 get_channel_info → 原样返回。"""
        cfg = session(PlotConfig(curves=["a"]))
        loader = SimpleNamespace(var_names=["a", "b"])
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert resolved is cfg
        assert remap == {}

    def test_loader_without_var_names(self):
        cfg = session(PlotConfig(curves=["a"]))
        loader = SimpleNamespace(get_channel_info=lambda n: {})
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert resolved is cfg
        assert remap == {}

    def test_gci_keyerror_tolerated(self):
        class Broken(FakeLoader):
            def get_channel_info(self, name):
                raise KeyError(name)

        cfg = session(PlotConfig(curves=["Press_G0"]))
        resolved, remap, _demoted = resolve_identities(cfg, Broken({}))
        assert remap == {}
        assert resolved.pages[0].plots[0].curves == ["Press_G0"]


class TestIdentityFromInfo:
    def test_mdf_with_si(self):
        entry = identity_from_channel_info(mdf_info("Press", "bar", "Dev1", "ECU_A"))
        assert entry == {
            "original_name": "Press", "kind": "mdf",
            "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
        }

    def test_asammdf_artifact_ecu_filtered(self):
        """MJ-9：合成 v3 被注入的伪影 source.name 视为空。"""
        entry = identity_from_channel_info(
            mdf_info("Press", "bar", None, "Channel inserted by Python Script")
        )
        assert entry == {"original_name": "Press", "kind": "mdf", "unit": "bar"}

    def test_dash_unit_omitted(self):
        entry = identity_from_channel_info(mdf_info("Press", "-"))
        assert "unit" not in entry

    def test_blf_full(self):
        entry = identity_from_channel_info(
            blf_info("EngineSpeed", "EngineData", 0x1A0, unit="rpm", bus=1)
        )
        assert entry == {
            "original_name": "EngineSpeed", "kind": "blf", "frame": "EngineData",
            "can_id": 0x1A0, "extended": False, "bus_channel": 1, "unit": "rpm",
        }

    def test_blf_missing_int_can_id_rejected(self):
        info = blf_info("EngineSpeed", "EngineData", 0x1A0)
        del info["can"]["can_id"]
        assert identity_from_channel_info(info) is None

    def test_unknown_kind_rejected(self):
        assert identity_from_channel_info(
            {"meta": SimpleNamespace(original_name="a", unit="")}
        ) is None

    def test_empty_original_name_rejected(self):
        assert identity_from_channel_info(mdf_info("", "bar")) is None

class TestResolveCurveNames:
    """R4 薄解析：只换名，不改配置（C2 接口，R3 评分在 C3 接入）。"""

    def test_exact_kept(self):
        from src.core.template_identity import resolve_curve_names

        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar"),
            "Speed": mdf_info("Speed", "km/h"),
        })
        remap, demoted, details = resolve_curve_names(
            {"Press_G0": mdf_identity("Press", "bar")}, loader,
            names=["Press_G0", "Speed"],
        )
        assert remap == {"Press_G0": "Press_G0", "Speed": "Speed"}
        assert demoted == set()
        assert [d["status"] for d in details] == ["exact", "exact"]

    def test_l2_remaps_stale_suffix(self):
        from src.core.template_identity import resolve_curve_names

        loader = FakeLoader({"Press_G3": mdf_info("Press", "bar")})
        remap, demoted, details = resolve_curve_names(
            {"Press_G0": mdf_identity("Press", "bar")}, loader
        )
        # L1 指纹（无 device/ecu）不命中，L2 裸名唯一命中 Press_G3
        assert remap == {"Press_G0": "Press_G3"}
        assert demoted == set()
        assert details[0]["status"] == "remapped"

    def test_missing_name_reports_unmatched(self):
        from src.core.template_identity import resolve_curve_names

        loader = FakeLoader({"Speed": mdf_info("Speed", "km/h")})
        remap, demoted, details = resolve_curve_names(
            {"Ghost_G0": None}, loader
        )
        assert remap == {"Ghost_G0": "Ghost_G0"}
        assert demoted == set()
        assert details[0]["status"] == "unmatched"

    def test_d9_contradiction_reports_demoted(self):
        from src.core.template_identity import resolve_curve_names

        # 同名多候选 → L2 无法唯一，D9 矛盾降占位
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "degC"),
            "Press_G2": mdf_info("Press", "degC"),
        })
        remap, demoted, details = resolve_curve_names(
            {"Press_G0": mdf_identity("Press", "bar")}, loader
        )
        assert remap == {"Press_G0": "Press_G0"}
        assert demoted == {"Press_G0"}
        assert details[0]["status"] == "demoted"

    def test_none_loader_degrades(self):
        from src.core.template_identity import resolve_curve_names

        remap, demoted, details = resolve_curve_names(
            {"Press_G0": mdf_identity("Press")}, None, names=["Press_G0"]
        )
        assert remap == {"Press_G0": "Press_G0"}
        assert demoted == set()
        assert details[0]["status"] == "unmatched"


class TestCandidateEnumeration:
    """R8 候选枚举：新形态后缀也要能反推裸名。

    显示名改成「裸名 + 设备段 / 通道号段 / 兜底序号」后，模板名在当前
    文件里往往不存在（换录制），候选列表必须还能按裸名找到候选，否则
    R8 弹窗里下拉是空的，用户无从选。
    """

    @staticmethod
    def _resolver(infos):
        loader = FakeLoader(infos)
        return _Resolver(loader.get_channel_info, loader.var_names)

    def test_source_suffix_name_resolves_to_bare_candidates(self):
        resolver = self._resolver({
            "Press_ECU_A_Dev1": mdf_info(
                "Press", "bar", device="Dev1", ecu="ECU_A"
            ),
            "Press_ECU_B_Dev2": mdf_info(
                "Press", "degC", device="Dev2", ecu="ECU_B"
            ),
        })
        # 模板里的名字当前文件里不存在（换录制）→ 仍要按裸名给出候选
        assert resolver.name_candidates("Press_ECU_Z_Dev9") == [
            "Press_ECU_A_Dev1",
            "Press_ECU_B_Dev2",
        ]

    def test_channel_suffix_name_resolves_to_bare_candidates(self):
        resolver = self._resolver({
            "Press_~1": mdf_info("Press", "bar"),
            "Press_~1_C1": mdf_info("Press", "degC"),
        })
        assert resolver.name_candidates("Press_~1") == ["Press_~1", "Press_~1_C1"]
        assert resolver.name_candidates("Press_~9") == ["Press_~1", "Press_~1_C1"]

    def test_legacy_group_suffix_qualified_name_resolves_to_candidates(self):
        """旧模板名「报文名.信号名_G{gi}」仍要能查到候选。

        base 时代 loader 对重名信号产出 ``报文名.信号名_G{gi}`` 形态的名字，
        旧模板里存的就是这个形态。R3 去组号后当前文件的名字不再带 ``_G``，
        而 ``_bare_keys`` 剥掉 ``_G{gi}`` 得到的是「报文名.信号名」——
        它是 ``_by_qualified`` 的键。只查 ``_by_original`` 会让候选为空，
        旧模板套用时 R8 弹窗无候选可选（fail-closed，但用户无法完成映射）。
        """
        resolver = self._resolver({
            "EngineData.EngineSpeed": blf_info(
                "EngineSpeed", "EngineData", 0x100
            ),
            "EngineData.CoolantTemp": blf_info(
                "CoolantTemp", "EngineData", 0x101
            ),
        })
        # 旧模板名（带 _G 组号）→ 当前文件里已无组号的同名通道
        assert resolver.name_candidates("EngineData.EngineSpeed_G0") == [
            "EngineData.EngineSpeed",
        ]
        # 剥掉组号后的限定基名同样要能查到
        assert resolver.name_candidates("EngineData.EngineSpeed") == [
            "EngineData.EngineSpeed",
        ]
        # 裸名路径不受影响
        assert resolver.name_candidates("EngineSpeed") == [
            "EngineData.EngineSpeed",
        ]

    def test_underscore_bare_name_does_not_pollute_candidates(self):
        """裸名含下划线时，不得把更短前缀（另一个通道）混进候选。

        评审阻断 2：``Press_XCP`` 与 ``Press`` 同现时，前缀反推会把
        ``Press`` 收进候选 → R8 弹窗把无关通道列为可选目标 → 错绑风险。
        """
        resolver = self._resolver({
            "Press_XCP_ECU_A_Dev1": mdf_info(
                "Press_XCP", "bar", device="Dev1", ecu="ECU_A"
            ),
            "Press_ECU_B_Dev2": mdf_info(
                "Press", "bar", device="Dev2", ecu="ECU_B"
            ),
        })
        assert resolver.name_candidates("Press_XCP") == [
            "Press_XCP_ECU_A_Dev1",
        ]

    def test_blf_qualified_name_resolves_to_bare_candidates(self):
        resolver = self._resolver({
            "EngineData.EngineSpeed": blf_info(
                "EngineSpeed", "EngineData", 0x1A0
            ),
        })
        assert resolver.name_candidates("EngineData.EngineSpeed_C1") == [
            "EngineData.EngineSpeed",
        ]


class TestLiteralGroupSuffixProtection:
    """第 8 轮 P1-6：合法以 ``_G数字`` 结尾的信号名不得被 L2 / L0.5 误剥错绑。"""

    def test_mdf_literal_g_suffix_not_stripped_by_l2_or_l05(self):
        cfg = session(
            PlotConfig(
                curves=["Torque_G1"],
                curve_identities={
                    "Torque_G1": mdf_identity("Torque_G1", "Nm", "Dev1", "ECU_A")
                },
                device_aliases={"Torque_G1": {"ecu": "ECU_B", "device": "Dev2"}},
            )
        )
        loader = FakeLoader({"Torque": mdf_info("Torque", "Nm", "Dev2", "ECU_B")})
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Torque_G1"]

    def test_blf_literal_g_suffix_not_stripped_by_l2(self):
        cfg = session(
            PlotConfig(
                curves=["Torque_G1"],
                curve_identities={
                    "Torque_G1": blf_identity("Torque_G1", "Msg", 0x100, unit="Nm")
                },
            )
        )
        loader = FakeLoader({"Msg.Torque": blf_info("Torque", "Msg", 0x100, unit="Nm")})
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Torque_G1"]

    def test_literal_g_suffix_with_derived_group_suffix_still_remaps(self):
        cfg = session(
            PlotConfig(
                curves=["Torque_G1_G0"],
                curve_identities={"Torque_G1_G0": mdf_identity("Torque_G1", "Nm")},
            )
        )
        loader = FakeLoader({"Torque_G1": mdf_info("Torque_G1", "Nm")})
        resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"Torque_G1_G0": "Torque_G1"}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Torque_G1"]
