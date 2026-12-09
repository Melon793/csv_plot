"""身份匹配 MDF 组序对调语义测试（C3 / BL-1 / MJ-9，真实 loader + 合成夹具）。

不只断言名字命中：remap 目标必须单位/设备归属正确（画的是 bar 那条
Press，而不是同名 degC 那条）。SI 有/无两态夹具显式构造。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import resolve_identities
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.plot_config_manager import PlotConfigManager
from tests.fixtures.data_factory import write_mdf


@pytest.fixture()
def mdf_pair(tmp_path):
    """A：主组在前（Press_ECU_A_Dev1=bar）；B：组序对调。

    组序变了，但**名字不变** —— 显示名不再带组号，且自带设备段，
    模板套用零重映射（R3）。
    """
    a = write_mdf(
        tmp_path / "syn_a.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True, press_si=True,
    )
    b = write_mdf(
        tmp_path / "syn_b.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True, press_si=True,
        dup_group_first=True,
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    yield la, lb
    la.close()
    lb.close()


def _template_from(loader, names):
    cfg = PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(curves=list(names))])]
    )
    PlotConfigManager._collect_curve_identities(cfg, SimpleNamespace(loader=loader))
    return cfg


def test_fixture_group_order_swapped(mdf_pair):
    """组序对调后，名字仍跟着身份走（名字里不再带组号）。"""
    la, lb = mdf_pair
    assert la.get_channel_info("Press_ECU_A_Dev1")["meta"].unit == "bar"
    assert lb.get_channel_info("Press_ECU_A_Dev1")["meta"].unit == "bar"
    assert lb.get_channel_info("Press_ECU_B_Dev2")["meta"].unit == "degC"
    assert la.get_channel_info("Press_ECU_B_Dev2")["meta"].unit == "degC"


def test_template_applies_without_remap_when_name_carries_device(mdf_pair):
    """BL-1 语义断言：名字自带设备段 → 套用零重映射，且命中 bar/Dev1/ECU_A。

    旧口径下这里必须靠「Press_G0 → Press_G1」的重映射才能落到正确通道；
    现在名字本身就带设备段，换文件套用直接命中。
    """
    la, lb = mdf_pair
    cfg = _template_from(la, ["Press_ECU_A_Dev1"])
    entry = cfg.pages[0].plots[0].curve_identities["Press_ECU_A_Dev1"]
    assert entry["device"] == "Dev1"
    assert entry["ecu"] == "ECU_A"
    assert entry["unit"] == "bar"

    resolved, remap, _demoted = resolve_identities(cfg, lb)
    assert remap == {}
    assert resolved.pages[0].plots[0].curves == ["Press_ECU_A_Dev1"]
    info = lb.get_channel_info("Press_ECU_A_Dev1")
    assert info["meta"].unit == "bar"
    assert info["source"]["path"] == "Dev1"
    assert info["source"]["name"] == "ECU_A"


def test_si_absent_state_collected_without_fingerprint(tmp_path):
    """MJ-9 两态：press_si=False → 无 device/ecu（伪影源被过滤）。"""
    p = write_mdf(
        tmp_path / "syn_nosi.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True, press_si=False,
    )
    loader = MDFLazyLoader(str(p))
    try:
        cfg = _template_from(loader, ["Press_~1"])
        entry = cfg.pages[0].plots[0].curve_identities["Press_~1"]
        assert entry["original_name"] == "Press"
        assert "device" not in entry
        assert "ecu" not in entry
    finally:
        loader.close()


def test_si_absent_swapped_multi_candidate_l3(tmp_path):
    """无 SI + 组序对调：L1 无指纹、L2 多候选 → 落占位（不猜，D4）。"""
    a = write_mdf(
        tmp_path / "syn_a.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True,
    )
    b = write_mdf(
        tmp_path / "syn_b.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True,
        dup_group_first=True,
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        cfg = _template_from(la, ["Press_G2"])  # 两边都不存在的旧后缀
        resolved, remap, demoted = resolve_identities(cfg, lb)
        assert remap == {}
        assert demoted == []  # 纯缺失 L3 不走 fail-closed
        assert resolved.pages[0].plots[0].curves == ["Press_G2"]
    finally:
        la.close()
        lb.close()


def test_si_absent_swapped_original_r2_resolves(tmp_path):
    """R2 接管原 fail-closed 场景：无 SI + 组序对调 + 原名仍在 + 单位矛盾。

    新模板携带组指纹（C1/C2 采集），R2 按组名集合选中正确的 bar 那条
    （旧 Press_G0 → 新 Press_G1），不再降占位。
    """
    a = write_mdf(
        tmp_path / "syn_a.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True,
    )
    b = write_mdf(
        tmp_path / "syn_b.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True,
        dup_group_first=True,
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        cfg = _template_from(la, ["Press_~1"])
        entry = cfg.pages[0].plots[0].curve_identities["Press_~1"]
        assert entry["unit"] == "bar"
        assert "device" not in entry  # 无 SI 指纹
        assert entry["group_ref"] in cfg.pages[0].plots[0].group_fingerprints
        resolved, remap, demoted = resolve_identities(cfg, lb)
        assert remap == {"Press_~1": "Press_~1_C1"}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["Press_~1_C1"]
        assert lb.get_channel_info("Press_~1_C1")["meta"].unit == "bar"
        assert lb.get_channel_info("Press_~1")["meta"].unit == "degC"
    finally:
        la.close()
        lb.close()


def test_legacy_without_group_fp_still_fail_closed(tmp_path):
    """旧模板（无组指纹）无法消歧时仍 fail-closed：降占位不绘制。"""
    a = write_mdf(
        tmp_path / "syn_a.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True,
    )
    b = write_mdf(
        tmp_path / "syn_b.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True,
        dup_group_first=True,
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        cfg = _template_from(la, ["Press_~1"])
        plot = cfg.pages[0].plots[0]
        # 模拟旧模板：清空组指纹与引用
        plot.group_fingerprints = {}
        for entry in plot.curve_identities.values():
            entry.pop("group_ref", None)
        resolved, remap, demoted = resolve_identities(cfg, lb)
        assert remap == {}
        assert demoted == ["Press_~1"]
        p = resolved.pages[0].plots[0]
        assert p.curves == []
        assert p.invalid_curves == ["Press_~1"]
    finally:
        la.close()
        lb.close()


def test_old_doc_l0_residual_risk(mdf_pair):
    """D9 披露：旧档无身份条目，同名换内容不可检测，L0 维持现状。"""
    _la, lb = mdf_pair
    cfg = PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(curves=["Press_G0"])])]
    )
    resolved, remap, _demoted = resolve_identities(cfg, lb)
    assert remap == {}
    assert resolved.pages[0].plots[0].curves == ["Press_G0"]


def test_v3_artifact_source_not_collected(tmp_path):
    """MJ-9：合成 v3 被 asammdf 注入伪影 source.name，采集侧视为空。"""
    p = write_mdf(
        tmp_path / "syn_v3.dat", version="3.30", n=10,
        with_enum=False, with_string=False, with_dup_group=True, press_si=True,
    )
    loader = MDFLazyLoader(str(p))
    try:
        cfg = _template_from(loader, ["Press_~1"])
        entry = cfg.pages[0].plots[0].curve_identities["Press_~1"]
        assert entry["kind"] == "mdf"
        assert "ecu" not in entry
        assert "device" not in entry
    finally:
        loader.close()