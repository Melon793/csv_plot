# -*- coding: utf-8 -*-
"""组级闸门端到端（真实 MDF + 真实 resolver）：兄弟组不得静默错绑。

第 7 轮审查报告 P0-1 / P0-2：

- P0-1 组指纹否决被通道级加分架空 -> 兄弟组错绑（画的是另一条物理
  通道的数值，状态却是 exact）；
- P0-2 L0 否决信号被 L1/L2 唯一命中吞掉 -> 日志说降级，实际
  demoted=[] / status=exact。

指标用**值域**：错绑 = 解析出的目标通道值与模板通道值不同。另加组级
口径：目标所属组与模板组不得是 DIFFERENT 关系。
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.core.curve_proposal import build_resolved_snapshot, propose_identities
from src.core.group_fingerprint import (
    GROUP_RELATION_DIFFERENT,
    build_group_fingerprint,
    group_relation,
)
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import resolve_identities, resolve_identity_snapshot
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.plot_config_manager import PlotConfigManager
from tests.fixtures.data_factory import write_mdf_channels


def _template_from(loader, names=None):
    cfg = PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(
            curves=list(names or loader.var_names))])]
    )
    PlotConfigManager._collect_curve_identities(
        cfg, SimpleNamespace(loader=loader))
    return cfg


def _wrong_bindings(la, lb):
    """返回 [(模板名, 目标名), ...]：目标画的是另一条物理通道的数值。"""
    cfg = _template_from(la)
    props = propose_identities(cfg, lb)
    snap = build_resolved_snapshot(cfg, props, {}, lb)
    drawn = set(snap.config.pages[0].plots[0].curves)
    wrong = []
    for p in props:
        if p.status not in ("exact", "remapped") or p.target not in drawn:
            continue
        src_val = float(np.mean(la.get_series(p.template_name)))
        dst_val = float(np.mean(lb.get_series(p.target)))
        if abs(dst_val - src_val) > 1e-6:
            wrong.append((p.template_name, p.target))
    return cfg, props, snap, wrong


def _assert_no_different_group_target(cfg, lb, props):
    """组级口径：没有目标属于「不是同一组」的候选。"""
    plot = cfg.pages[0].plots[0]
    for p in props:
        if p.status not in ("exact", "remapped") or not p.target:
            continue
        identity = plot.curve_identities.get(p.template_name) or {}
        tfp = plot.group_fingerprints.get(identity.get("group_ref"))
        if tfp is None:
            continue
        gi = lb.get_var_group_index(p.target)
        dfp = lb.get_group_fingerprint(gi)
        assert group_relation(tfp, dfp) != GROUP_RELATION_DIFFERENT, (
            "模板曲线 %r 被绑到组级不一致的候选 %r" % (p.template_name, p.target)
        )


def _sibling_pair(tmp_path, shared=0):
    """兄弟组：组序对调（真实工程常态：同设备两次录制）。"""
    shared_ch = [("Sig%02d" % i, "", "", "") for i in range(shared)]
    a = write_mdf_channels(
        tmp_path / "a.dat",
        [
            ("BusA", [("Press", "ECU_A", "Dev1", "bar"), ("AuxA", "", "", "")]
             + shared_ch),
            ("BusB", [("Press", "ECU_A", "Dev1", "bar"), ("AuxB", "", "", "")]
             + shared_ch),
        ],
        group_values={"BusA": 100.0, "BusB": 200.0},
    )
    b = write_mdf_channels(
        tmp_path / "b.dat",
        [
            ("BusB", [("Press", "ECU_A", "Dev1", "bar"), ("AuxB", "", "", "")]
             + shared_ch),
            ("BusA", [("Press", "ECU_A", "Dev1", "bar"), ("AuxA", "", "", "")]
             + shared_ch),
        ],
        group_values={"BusA": 100.0, "BusB": 200.0},
    )
    return MDFLazyLoader(str(a)), MDFLazyLoader(str(b))


def _subset_pair(tmp_path, *, candidate_device="Dev1", template_size=24,
                 candidate_size=5):
    """同 acq 严格子集：模板组大、候选组小（F1→F4 / F5→F1 形态）。

    ``candidate_device`` 与模板不同时构造 D9 device 矛盾（F5→F1/F2 形态）。
    """
    template = [("Press", "ECU_A", "Dev1", "bar")] + [
        ("S%02d" % i, "", "", "") for i in range(template_size - 1)
    ]
    candidate = [("Press", "ECU_A", candidate_device, "bar")] + [
        ("S%02d" % i, "", "", "") for i in range(candidate_size - 1)
    ]
    a = write_mdf_channels(
        tmp_path / "a.dat", [("BusA", template)],
        group_values={"BusA": 100.0},
    )
    b = write_mdf_channels(
        tmp_path / "b.dat", [("BusA", candidate)],
        group_values={"BusA": 200.0},
    )
    return MDFLazyLoader(str(a)), MDFLazyLoader(str(b))


def _write_nested_groups(path, *, small_first):
    """写两个同 acq 名的嵌套组（小组合集于大组），组序可对调。

    每组写不同常量，用于「错绑 = 画的是另一组的值」断言。直接构造
    asammdf：``write_mdf_channels`` 的 ``group_values`` 按 acq 名索引，
    同 acq 的两个组无法给不同常量。全部为合成占位值。
    """
    from asammdf import MDF, Signal, Source

    large = [("Press", "ECU_A", "Dev1", "bar")] + [
        ("S%02d" % i, "", "", "") for i in range(19)
    ]
    small = [("Press", "ECU_A", "Dev1", "bar")] + [
        ("S%02d" % i, "", "", "") for i in range(4)
    ]
    groups = (
        [(small, 200.0), (large, 100.0)] if small_first
        else [(large, 100.0), (small, 200.0)]
    )
    mdf = MDF(version="4.10")
    t = np.arange(8, dtype=np.float64) * 0.1
    for channels, constant in groups:
        signals = [
            Signal(
                np.full(8, constant, dtype=np.float32),
                t,
                name=name,
                unit=unit,
                source=Source(
                    name=ecu, path=device, comment="",
                    source_type=1, bus_type=0,
                ),
            )
            for name, ecu, device, unit in channels
        ]
        mdf.append(signals, acq_name="BusA", comment="BusA")
    out = mdf.save(str(path), overwrite=True)
    mdf.close()
    return out


def test_sibling_groups_never_wrong_bind(tmp_path):
    """兄弟组（互有超出）：模板曲线不得绑到另一个组的通道上。"""
    la, lb = _sibling_pair(tmp_path)
    try:
        cfg, props, snap, wrong = _wrong_bindings(la, lb)
        assert wrong == []
        _assert_no_different_group_target(cfg, lb, props)
    finally:
        la.close()
        lb.close()


def test_sibling_groups_with_shared_signals_never_wrong_bind(tmp_path):
    """兄弟组 18 条共有信号（Jaccard 0.905）：同样不得错绑。"""
    la, lb = _sibling_pair(tmp_path, shared=18)
    try:
        cfg, props, snap, wrong = _wrong_bindings(la, lb)
        assert wrong == []
        _assert_no_different_group_target(cfg, lb, props)
    finally:
        la.close()
        lb.close()


def test_truncated_group_never_wrong_bind(tmp_path):
    """>128 通道的组：截断路径下也不得错绑（旧口径 score=1.0 直接放行）。"""
    a = write_mdf_channels(
        tmp_path / "a.dat",
        [("BusX", [("S%03d" % i, "ECU_A", "Dev1", "bar") for i in range(140)])],
        group_values={"BusX": 100.0},
    )
    b = write_mdf_channels(
        tmp_path / "b.dat",
        [("BusX", [("S%03d" % i, "ECU_A", "Dev1", "bar") for i in range(28)]
          + [("X%03d" % i, "ECU_A", "Dev1", "bar") for i in range(112)])],
        group_values={"BusX": 200.0},
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        cfg, props, snap, wrong = _wrong_bindings(la, lb)
        assert wrong == []
        _assert_no_different_group_target(cfg, lb, props)
    finally:
        la.close()
        lb.close()


def test_rejected_candidate_is_not_claimed(tmp_path):
    """组级否决拒掉的候选不得被占用：后一条曲线仍能绑定同一候选。

    闸门在 claim 之前生效 —— L1/L2 的唯一候选若组级不一致，既不绑定也
    不占用；后一条曲线仍可绑定它（不需要另加 unclaim 机制）。
    """
    a = write_mdf_channels(
        tmp_path / "a.dat",
        [("BusA", [("Press", "ECU_A", "Dev1", "bar")])],
    )
    b = write_mdf_channels(
        tmp_path / "b.dat",
        [("BusB", [("Press", "ECU_A", "Dev1", "bar"), ("Oil", "", "", "bar")])],
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        ident = {
            "original_name": "Press", "kind": "mdf",
            "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
        }
        # 两条模板曲线指向同一裸名，但分属不同模板组：
        # g0 与当前文件的组不一致（应被拒），g1 与当前文件的组一致（应绑定）。
        cfg = PlotSessionConfig(pages=[PlotPageConfig(plots=[PlotConfig(
            curves=["OldPress", "NewPress"],
            curve_identities={
                "OldPress": {**ident, "group_ref": "g0"},
                "NewPress": {**ident, "group_ref": "g1"},
            },
            group_fingerprints={
                "g0": build_group_fingerprint(["Press", "AuxA"], "BusA", ""),
                "g1": build_group_fingerprint(["Press", "Oil"], "BusB", ""),
            },
        )])])
        resolved, remap, demoted = resolve_identities(cfg, lb)
        # 第一条被组级否决（不绑定、不占用），第二条仍能绑定该候选
        assert remap == {"NewPress": "Press"}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == ["OldPress", "Press"]
    finally:
        la.close()
        lb.close()


def test_group_veto_not_swallowed_by_l2(tmp_path):
    """L0 组级否决不得被 L2 唯一命中吞掉：降占位而非 status=exact。"""
    a = write_mdf_channels(
        tmp_path / "a.dat",
        [("AcqA", [("Press", "", "", "bar"), ("Speed", "", "", "km/h")])],
        group_values={"AcqA": 100.0},
    )
    b = write_mdf_channels(
        tmp_path / "b.dat",
        [("AcqB", [("Press", "", "", "bar"), ("Oil", "", "", "bar")])],
        group_values={"AcqB": 200.0},
    )
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        cfg = _template_from(la)
        snap = resolve_identity_snapshot(cfg, lb)
        assert "Press" in snap.demoted
        assert snap.config.pages[0].plots[0].invalid_curves == ["Press"]
        props = propose_identities(cfg, lb)
        press = [p for p in props if p.template_name == "Press"][0]
        assert press.status == "demoted"
        assert press.target == ""
    finally:
        la.close()
        lb.close()


def test_same_acq_subset_d9_consistent_is_exact(tmp_path):
    """同 acq 严格子集 + identity 字段一致 -> exact（不再误杀同组少采通道）。"""
    la, lb = _subset_pair(tmp_path)
    try:
        cfg = _template_from(la)
        props = propose_identities(cfg, lb)
        press = [p for p in props if p.template_name == "Press"][0]
        assert press.status == "exact"
        assert press.target == "Press"
        snap = resolve_identity_snapshot(cfg, lb)
        assert "Press" in snap.config.pages[0].plots[0].curves
        assert "Press" not in snap.demoted
    finally:
        la.close()
        lb.close()


def test_same_acq_subset_device_conflict_is_demoted(tmp_path):
    """同 acq 严格子集 + device 矛盾 -> 必须 demoted（L0-only 不放宽 D9）。"""
    la, lb = _subset_pair(tmp_path, candidate_device="Dev2")
    try:
        cfg = _template_from(la)
        props = propose_identities(cfg, lb)
        press = [p for p in props if p.template_name == "Press"][0]
        assert press.status == "demoted"
        assert press.target == ""
        snap = resolve_identity_snapshot(cfg, lb)
        assert "Press" in snap.demoted
        assert "Press" not in snap.config.pages[0].plots[0].curves
    finally:
        la.close()
        lb.close()


@pytest.mark.xfail(
    strict=True,
    reason="A2-5 文件级最佳组守卫前，L0 subset-collision 已知残余",
)
def test_same_acq_subset_display_collision_group_swap(tmp_path):
    """同 acq 子集 + 显示名碰撞 + 组序对调：L0 可能错绑子集组（已知残余）。

    断言「期望行为」= 0 错绑；当前实现会按显示名 L0 恒等命中到组序对调后
    的另一个物理组，故 xfail 锁定。A2-5 用 source_key / 文件级最佳组守卫
    关闭后本用例会 XPASS（strict 失败），提示移除 xfail。
    """
    a = _write_nested_groups(tmp_path / "a.dat", small_first=False)
    b = _write_nested_groups(tmp_path / "b.dat", small_first=True)
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        _cfg, _props, _snap, wrong = _wrong_bindings(la, lb)
        assert wrong == [], wrong
    finally:
        la.close()
        lb.close()
