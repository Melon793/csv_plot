"""R3 模板 / 旧名自推组（C3）：_G 分组、包含率与唯一最高。"""

from __future__ import annotations

from src.core.group_fingerprint import build_group_fingerprint
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import resolve_curve_names, resolve_identities

from tests.unit.core.test_template_identity import mdf_info


class GroupLoader:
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


def _loader(g0_names, g1_names):
    all_names = list(g0_names) + list(g1_names)
    infos: dict = {}
    groups: dict = {}
    for gi, names in ((0, g0_names), (1, g1_names)):
        for bare in names:
            display = f"{bare}_G{gi}" if all_names.count(bare) > 1 else bare
            if display in infos:
                continue
            infos[display] = mdf_info(bare)
            groups[display] = gi
    fingerprints = {
        0: build_group_fingerprint(g0_names, "A", ""),
        1: build_group_fingerprint(g1_names, "B", ""),
    }
    return GroupLoader(infos, groups, fingerprints)


def _config(curves):
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(curves=list(curves))])]
    )


class TestR3Hit:
    def test_unique_highest_containment_remaps(self):
        # 模板组 {Press, Speed}；g0 含两者（1.0），g1 只有 Press（0.5）
        loader = _loader(["Press", "Speed", "State"], ["Press", "X", "Y"])
        cfg = _config(["Press_G5", "Speed_G5"])
        resolved, remap, _demoted = resolve_identities(cfg, loader)
        assert remap["Press_G5"] == "Press_G0"
        # Speed 只存在于 g0、当前文件无同名冲突 → 显示名就是 Speed
        assert remap["Speed_G5"] == "Speed"
        assert resolved.pages[0].plots[0].curves == ["Press_G0", "Speed"]

    def test_digit_is_template_key_not_group_index(self):
        # 旧后缀 G5 与当前组序号无关，仍按名字集合命中 G0
        loader = _loader(["Press", "Speed"], ["Press", "X", "Y"])
        cfg = _config(["Press_G5", "Speed_G5"])
        _resolved, remap, _ = resolve_identities(cfg, loader)
        assert remap["Press_G5"] == "Press_G0"

    def test_same_group_two_curves_required(self):
        """同组只存 1 条曲线时无法区分 → 落 L3（L2 也不唯一）。"""
        loader = _loader(["Press", "Other"], ["Press", "X"])
        cfg = _config(["Press_G5"])
        _resolved, remap, _ = resolve_identities(cfg, loader)
        assert remap == {}


class TestR3FailClosed:
    def test_tie_no_hit(self):
        # g0 / g1 都只含 Press → 包含率 0.5 平局 → 不命中
        loader = _loader(["Press", "Other"], ["Press", "X"])
        cfg = _config(["Press_G5", "Speed_G5"])
        _resolved, remap, _ = resolve_identities(cfg, loader)
        assert remap.get("Press_G5", "Press_G5") == "Press_G5"

    def test_low_containment_no_hit(self):
        # 模板组 {Press, Speed, Brake}；两组都只含 Press → 1/3 < 0.5
        loader = _loader(["Press", "Other"], ["Press", "X"])
        cfg = _config(["Press_G5", "Speed_G5", "Brake_G5"])
        _resolved, remap, _ = resolve_identities(cfg, loader)
        assert remap == {}

    def test_name_without_suffix_skips_r3(self):
        loader = _loader(["Press", "Other"], ["Press", "X"])
        cfg = _config(["Press"])
        _resolved, remap, _ = resolve_identities(cfg, loader)
        assert remap == {}

    def test_switch_disabled(self, monkeypatch):
        import src.core.template_identity as ti

        monkeypatch.setattr(ti, "IDENTITY_R3_ENABLED", False)
        loader = _loader(["Press", "Speed", "State"], ["Press", "X", "Y"])
        cfg = _config(["Press_G5", "Speed_G5"])
        _resolved, remap, _ = resolve_identities(cfg, loader)
        assert remap.get("Press_G5", "Press_G5") == "Press_G5"


class TestResolveCurveNamesR3:
    def test_reload_old_names_self_infer(self):
        loader = _loader(["Press", "Speed", "State"], ["Press", "X", "Y"])
        remap, demoted, details = resolve_curve_names(
            {}, loader, names=["Press_G5", "Speed_G5"]
        )
        assert remap["Press_G5"] == "Press_G0"
        assert remap["Speed_G5"] == "Speed"
        assert demoted == set()
        statuses = {d["name"]: d["status"] for d in details}
        assert statuses == {"Press_G5": "remapped", "Speed_G5": "remapped"}

    def test_cross_plot_scope_not_merged(self):
        """不同子图的同名 _G 数字属于不同组，不能合并成模板组。"""
        loader = _loader(["Press", "Speed", "State"], ["Press", "X", "Y"])
        remap, _demoted, _details = resolve_curve_names(
            {},
            loader,
            names=["Press_G5", "Speed_G5"],
            name_groups=[["Press_G5"], ["Speed_G5"]],
        )
        # Press 组只有 1 条 → R3 不参与，L2 两候选不唯一 → 保持
        assert remap["Press_G5"] == "Press_G5"
        # Speed 只有 g0 含 → L2 唯一命中
        assert remap["Speed_G5"] == "Speed"
