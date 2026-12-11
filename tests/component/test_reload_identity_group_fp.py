# -*- coding: utf-8 -*-
"""A2-2：reload 路径接组指纹（R4）。

覆盖：

- 快照采集 ``group_refs`` / ``group_fingerprints``（同组只存一份；invalid 也采集）；
- ``IDENTITY_GROUP_FP_ENABLED`` 关闭时不采集、行为与旧路径一致；
- 兄弟组（互有超出）不得错绑；
- source drift：≥2 个同裸名候选 + decoy，``group_fp`` 缺失时对照组 unmatched；
- 单候选 source drift 仍 unmatched（R2 入口要求 ≥2 候选）；
- 同 acq 子集 D9 一致 → exact；D9 矛盾 → demoted；
- identity 为 None 时不传 group_fp，R3 仍可用；
- 无组接口的 loader 行为不变；
- ``group_ref`` 透传启用 R8「同组跟随」。

夹具全部为纯 Python 替身，不使用真实文件或真实设备标识。
"""

from __future__ import annotations

from types import SimpleNamespace

from src.core.curve_proposal import (
    STATUS_DEMOTED,
    STATUS_EXACT,
    STATUS_REMAPPED,
    STATUS_UNMATCHED,
)
from src.ui.dialogs.identity_confirm_dialog import IdentityConfirmDialog
from src.ui.file_loader_manager import FileLoaderManager
from tests.component.test_reload_identity_remap import (
    FakeContainer,
    FakeMDFLoader,
    FakeMW,
    FakeWidget,
    _curve_state,
)


def _env(old_loader, curves, invalid=None):
    widget = FakeWidget(
        {name: _curve_state(name) for name in curves},
        {name: _curve_state(name) for name in (invalid or ())},
    )
    mw = FakeMW(old_loader)
    mw.plot_widgets.append(FakeContainer(widget))
    return mw, FileLoaderManager(mw), widget


def _capture_and_prepare(mw, manager, new_loader):
    manager._capture_identity_snapshot()
    mw.loader = new_loader
    manager._prepare_reload_identity_remap()
    return manager._reload_identity_snapshot


def _two_group_old():
    return FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Speed",
                        "original": "Speed",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            },
            {
                "gi": 1,
                "acq": "100ms",
                "channels": [
                    {
                        "name": "Mass",
                        "original": "Mass",
                        "device": "Dev2",
                        "ecu": "ECU_B",
                    }
                ],
            },
        ]
    )


def test_capture_collects_group_refs_and_fingerprints(qapp):
    old = _two_group_old()
    mw, manager, _widget = _env(old, ["Press", "Speed"], invalid=["Mass"])

    manager._capture_identity_snapshot()

    asset = manager._reload_identity_snapshot.plots[0]
    assert asset.group_refs == {"Press": "g0", "Speed": "g0", "Mass": "g1"}
    # 同一组只存一份指纹
    assert set(asset.group_fingerprints) == {"g0", "g1"}
    assert len(asset.group_fingerprints["g0"]["names_hash"]) == 2
    # invalid 曲线也采集
    assert asset.group_refs["Mass"] == "g1"


def test_capture_respects_group_fp_switch(qapp, monkeypatch):
    monkeypatch.setattr(
        "src.ui.file_loader_manager.IDENTITY_GROUP_FP_ENABLED", False
    )
    old = _two_group_old()
    mw, manager, _widget = _env(old, ["Press", "Speed"], invalid=["Mass"])

    manager._capture_identity_snapshot()

    asset = manager._reload_identity_snapshot.plots[0]
    assert asset.group_refs == {}
    assert asset.group_fingerprints == {}


def _sibling_new_loader():
    """两个同名兄弟组 + decoy：只有例外组与模板组通道集合一致。"""
    return FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "100ms",
                "channels": [
                    {
                        "name": "Press_G0",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Decoy",
                        "original": "Decoy",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            },
            {
                "gi": 1,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press_G1",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Aux",
                        "original": "Aux",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            },
        ]
    )


def _sibling_template_old():
    return FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Aux",
                        "original": "Aux",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            }
        ]
    )


def test_reload_group_gate_blocks_sibling_wrong_bind(qapp):
    mw, manager, widget = _env(_sibling_template_old(), ["Press"])
    snapshot = _capture_and_prepare(mw, manager, _sibling_new_loader())

    assert snapshot is not None
    press = snapshot.proposals[0]
    # 同名双组：组指纹把候选收敛到同组（Aux）那个，而不是 decoy 组
    assert press.status == STATUS_REMAPPED
    assert press.target == "Press_G1"
    assert set(widget.curves) == {"Press_G1"}


def test_reload_group_fp_remaps_source_drift(qapp):
    """≥2 同裸名候选 + decoy：group_fp 找回同组候选，control 为 unmatched。"""
    mw, manager, widget = _env(_sibling_template_old(), ["Press"])
    snapshot = _capture_and_prepare(mw, manager, _sibling_new_loader())

    press = snapshot.proposals[0]
    assert press.target == "Press_G1"
    assert press.status == STATUS_REMAPPED
    assert "Press_G1" in widget.curves


def test_reload_group_fp_disabled_leaves_source_drift_unmatched(
    qapp, monkeypatch
):
    """同一 source drift 场景，关掉组指纹采集后必须 unmatched（对照）。"""
    monkeypatch.setattr(
        "src.ui.file_loader_manager.IDENTITY_GROUP_FP_ENABLED", False
    )
    mw, manager, widget = _env(_sibling_template_old(), ["Press"])
    snapshot = _capture_and_prepare(mw, manager, _sibling_new_loader())

    press = snapshot.proposals[0]
    assert press.status == STATUS_UNMATCHED
    assert press.target == ""
    # 旧名未落入 widget 曲线；保持原名等待 R8 / 用户处理
    assert "Press" in widget.curves


def test_reload_single_candidate_source_drift_stays_unmatched(qapp):
    """单候选 + source drift：R2 入口要求 ≥2 候选，当前明确仍 unmatched。"""
    old = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        # 旧显示名带来源段（真实 loader 形态）；换源后旧名
                        # 不再命中 L2（_SUFFIX_RE 只剥 _G{n}），单候选又
                        # 不满足 R2 入口，故保持 unmatched。
                        "name": "Press_XCP",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Aux",
                        "original": "Aux",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            }
        ]
    )
    new = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press_LZCU",
                        "original": "Press",
                        "device": "Dev2",
                        "ecu": "ECU_B",
                    },
                    {
                        "name": "Aux",
                        "original": "Aux",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            }
        ]
    )
    mw, manager, widget = _env(old, ["Press_XCP"])
    snapshot = _capture_and_prepare(mw, manager, new)

    press = snapshot.proposals[0]
    assert press.status == STATUS_UNMATCHED
    assert press.target == ""
    assert "Press_XCP" in widget.curves


def _subset_old():
    channels = [
        {
            "name": "Press",
            "original": "Press",
            "device": "Dev1",
            "ecu": "ECU_A",
        }
    ] + [
        {"name": "S%02d" % i, "original": "S%02d" % i}
        for i in range(23)
    ]
    return FakeMDFLoader([{"gi": 0, "acq": "BusA", "channels": channels}])


def _subset_new(device="Dev1"):
    channels = [
        {
            "name": "Press",
            "original": "Press",
            "device": device,
            "ecu": "ECU_A",
        }
    ] + [
        {"name": "S%02d" % i, "original": "S%02d" % i}
        for i in range(4)
    ]
    return FakeMDFLoader([{"gi": 0, "acq": "BusA", "channels": channels}])


def test_reload_same_acq_subset_d9_consistent_is_exact(qapp):
    mw, manager, widget = _env(_subset_old(), ["Press"])
    snapshot = _capture_and_prepare(mw, manager, _subset_new())

    press = snapshot.proposals[0]
    assert press.status == STATUS_EXACT
    assert press.target == "Press"
    assert "Press" in widget.curves


def test_reload_same_acq_subset_d9_conflict_demotes(qapp):
    mw, manager, widget = _env(_subset_old(), ["Press"])
    snapshot = _capture_and_prepare(mw, manager, _subset_new(device="Dev2"))

    press = snapshot.proposals[0]
    assert press.status == STATUS_DEMOTED
    assert press.target == ""
    # 降占位：曲线不落在 widget.curves
    assert "Press" not in widget.curves


def test_reload_identity_none_does_not_disable_r3(qapp):
    """identity 为 None 时不传 group_fp；R3 仍能按旧 _G 后缀自推组。"""
    old = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {"name": "Other", "original": "Other"},
                ],
            }
        ]
    )
    new = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "100ms",
                "channels": [
                    {"name": "SigA_X", "original": "SigA"},
                    {"name": "SigC", "original": "SigC"},
                ],
            },
            {
                "gi": 1,
                "acq": "10ms",
                "channels": [
                    {"name": "SigA_Y", "original": "SigA"},
                    {"name": "SigB_Y", "original": "SigB"},
                ],
            },
        ]
    )
    mw, manager, widget = _env(old, ["SigA_G1", "SigB_G1"])
    snapshot = _capture_and_prepare(mw, manager, new)

    by_name = {p.template_name: p for p in snapshot.proposals}
    assert by_name["SigA_G1"].status == STATUS_REMAPPED
    assert by_name["SigA_G1"].target == "SigA_Y"
    assert "SigA_Y" in widget.curves


class _NoGroupLoader:
    """包装 loader：隐藏组接口，模拟 CSV / 旧 loader。"""

    _HIDDEN = ("get_var_group_index", "get_group_fingerprint")

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        if name in self._HIDDEN:
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_reload_without_group_methods_keeps_old_behavior(qapp):
    old = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Speed",
                        "original": "Speed",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            }
        ]
    )
    new = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "100ms",
                "channels": [
                    {
                        "name": "Press_G0",
                        "original": "Press",
                        "device": "Dev2",
                        "ecu": "ECU_B",
                    }
                ],
            },
            {
                "gi": 1,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press_G1",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Speed",
                        "original": "Speed",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            },
        ]
    )
    mw, manager, widget = _env(_NoGroupLoader(old), ["Press", "Speed"])
    snapshot = _capture_and_prepare(mw, manager, _NoGroupLoader(new))

    assert snapshot is not None
    asset = snapshot.plots[0]
    assert asset.group_refs == {}
    assert asset.group_fingerprints == {}
    assert set(widget.curves) == {"Press_G1", "Speed"}


class _FollowLoader(FakeMDFLoader):
    """带来源索引 / 元数据的替身，供 R8「同组跟随」使用。"""

    def __init__(self, groups, source_index, group_ids):
        super().__init__(groups)
        self._source_index = source_index
        self._group_ids = group_ids

    def get_source_index(self):
        return {name: dict(info) for name, info in self._source_index.items()}

    def get_metadata(self, name):
        info = self._channels[name]
        return SimpleNamespace(
            original_name=info["meta"].original_name,
            unit=info["meta"].unit,
            group_index=self._group_ids[name],
        )


def test_reload_group_ref_enables_r8_same_group_follow(qapp):
    """group_ref 透传后，R8 对同组候选执行同组跟随（启用是预期行为）。"""
    old = FakeMDFLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Speed",
                        "original": "Speed",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            }
        ]
    )
    # 两个物理组通道集合相同（R2 打分打平、不自动命中），来源组标签区分。
    new = _FollowLoader(
        [
            {
                "gi": 0,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press_0",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Speed_0",
                        "original": "Speed",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            },
            {
                "gi": 1,
                "acq": "10ms",
                "channels": [
                    {
                        "name": "Press_1",
                        "original": "Press",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                    {
                        "name": "Speed_1",
                        "original": "Speed",
                        "device": "Dev1",
                        "ecu": "ECU_A",
                    },
                ],
            },
        ],
        source_index={
            "Press_0": {"device": "Dev1", "ecu": "ECU_A", "group": "BusA"},
            "Speed_0": {"device": "Dev1", "ecu": "ECU_A", "group": "BusA"},
            "Press_1": {"device": "Dev1", "ecu": "ECU_A", "group": "BusB"},
            "Speed_1": {"device": "Dev1", "ecu": "ECU_A", "group": "BusB"},
        },
        group_ids={"Press_0": 0, "Speed_0": 0, "Press_1": 1, "Speed_1": 1},
    )
    mw, manager, _widget = _env(old, ["Press", "Speed"])
    snapshot = _capture_and_prepare(mw, manager, new)
    assert snapshot is not None

    # 同一旧组的提案共享非空 group_ref —— R8 同组跟随的入口条件
    refs = {p.group_ref for p in snapshot.proposals}
    assert len(refs) == 1 and "" not in refs

    dialog = IdentityConfirmDialog(
        snapshot.proposals, template_name="Demo", loader=new
    )
    try:
        rows = {
            p.template_name: row
            for row, p in enumerate(dialog._proposals)
        }
        press_row = rows["Press"]
        speed_row = rows["Speed"]
        dialog._combos[press_row].set_target("Press_1")
        dialog._follow_same_group(press_row)
        assert dialog._row_target(speed_row) == "Speed_1"
    finally:
        dialog.deleteLater()
