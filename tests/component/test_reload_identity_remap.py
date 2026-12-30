"""R4 换数据 / 重载身份重映射（C5）组件测试。

覆盖：
- 旧 loader 快照采集与 ``_data_version`` 绑定；
- draw_mode 仅用户钉住时进入接力快照（与统一 reload 同口径）；
- L1 身份唯一命中 → 首次重建改写 widget 键；
- 撞名 fail-closed（后到者降占位、禁止复活）；
- R8 取消 → 不一致项降占位、恒等项保留；
- 跨 kind（MDF→CSV）不做 remap；
- 成功 / 失败路径快照清理。

夹具全部为纯 Python 替身，不使用真实文件或真实设备标识。
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from src.core.curve_proposal import STATUS_REMAPPED
from src.core.group_fingerprint import build_group_fingerprint
from src.ui.file_loader_manager import FileLoaderManager
from src.ui.main_window_state import MainWindowStateMixin


class _Meta:
    def __init__(self, original_name: str, unit: str = "bar"):
        self.original_name = original_name
        self.unit = unit


class FakeMDFLoader:
    """最小 MDF loader 替身：身份 / 组 / 指纹接口与真实 loader 同形。"""

    LOADER_TYPE = "mdf"

    def __init__(self, groups, datalength: int = 10):
        self._channels: dict[str, dict] = {}
        self._groups: dict[int, dict] = {}
        self.datalength = datalength
        for group in groups:
            gi = group["gi"]
            channels = group["channels"]
            self._groups[gi] = build_group_fingerprint(
                [channel["original"] for channel in channels],
                group.get("acq", ""),
                group.get("comment", ""),
            )
            for channel in channels:
                self._channels[channel["name"]] = {
                    "meta": _Meta(
                        channel["original"], channel.get("unit", "bar")
                    ),
                    "source": {
                        "path": channel.get("device", ""),
                        "name": channel.get("ecu", ""),
                    },
                    "group": gi,
                }
        self.var_names = list(self._channels)
        self.units = {
            name: info["meta"].unit for name, info in self._channels.items()
        }
        self.df_validity = {name: -2 for name in self.var_names}
        self.time_channels_info = {}
        self.time_column_name = None
        self.time_axis_label = ""
        self.df = None

    def get_channel_info(self, name: str) -> dict:
        return self._channels[name]

    def get_var_group_index(self, name: str) -> int:
        return self._channels[name]["group"]

    def get_group_fingerprint(self, gi: int) -> dict:
        return dict(self._groups[gi])


class FakeCSVLoader:
    LOADER_TYPE = "csv"

    def __init__(self, names):
        self.var_names = list(names)
        self.datalength = 10
        self.units = {name: "" for name in names}
        self.df_validity = {name: 1 for name in names}
        self.time_channels_info = {}
        self.time_column_name = None
        self.time_axis_label = "Index"
        self.df = None


def _curve_state(name: str, color: str = "#123456", visible: bool = True):
    return SimpleNamespace(
        var_name=name,
        color=color,
        visible=visible,
        symbol_policy="auto",
        draw_mode="auto",
        draw_mode_source="auto",
        line_preset="auto",
        display_name="",
        factor=1.0,
        offset=0.0,
    )


class FakeWidget:
    def __init__(self, curves=None, invalid=None):
        self.curves = dict(curves or {})
        self.invalid_curves = dict(invalid or {})
        self.data = None
        self.units = {}
        self.time_channels_info = {}
        self.time_column_name = None
        self.time_axis_label = ""


class FakeContainer:
    def __init__(self, widget):
        self.plot_widget = widget
        self.page = None


class FakeCursorSync:
    def __init__(self):
        self.calls: list[dict] = []

    def replots_after_loading(self, skip_pin_reset=False, **kwargs):
        self.calls.append({"skip_pin_reset": skip_pin_reset, **kwargs})
        return "restored"


class FakeMW(MainWindowStateMixin):
    def __init__(self, loader=None):
        self.loader = loader
        self._data_version = 2
        self._is_loading_new_data = False
        self._is_being_destroyed = False
        self.plot_widgets: list[FakeContainer] = []
        self.value_cache = OrderedDict()
        self._enum_text_maps = {}
        self.messages: list[str] = []
        self.cursor_sync_manager = FakeCursorSync()

    def _show_status_message(self, message: str):
        self.messages.append(message)


def _old_loader():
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
            }
        ]
    )


def _new_loader_moved():
    """旧唯一名 Press 在新文件里变成同名双组（SI 可区分）。"""
    return FakeMDFLoader(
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


def _new_loader_press_only():
    """只保留 Press（同名恒等），Speed 缺失。"""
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
                    }
                ],
            }
        ]
    )


@pytest.fixture()
def env(qapp):
    old = _old_loader()
    widget = FakeWidget(
        {
            "Press": _curve_state("Press", "#111111"),
            "Speed": _curve_state("Speed", "#222222", visible=False),
        }
    )
    mw = FakeMW(old)
    mw.plot_widgets.append(FakeContainer(widget))
    manager = FileLoaderManager(mw)
    return mw, manager, widget


def _capture_and_prepare(mw, manager, new_loader):
    manager._capture_identity_snapshot()
    mw.loader = new_loader
    manager._prepare_reload_identity_remap()
    return manager._reload_identity_snapshot


def test_capture_binds_data_version_and_identity(env):
    mw, manager, _widget = env
    manager._capture_identity_snapshot()

    snapshot = manager._reload_identity_snapshot
    assert snapshot is not None
    assert snapshot.version == mw._data_version
    assert snapshot.loader_type == "mdf"
    assert [asset.names for asset in snapshot.plots] == [
        ["Press", "Speed"]
    ]
    identities = snapshot.plots[0].identities
    assert identities["Press"]["ecu"] == "ECU_A"
    assert identities["Speed"]["original_name"] == "Speed"


def test_capture_keeps_draw_mode_only_when_user_pinned(env):
    """R8 二次重建的接力状态与统一 reload 同口径：auto 判定不冒充用户钉住。"""
    _mw, manager, widget = env
    widget.curves["Press"].draw_mode = "line"
    widget.curves["Press"].draw_mode_source = "user"
    widget.curves["Speed"].draw_mode = "enum"
    widget.curves["Speed"].draw_mode_source = "auto"
    manager._capture_identity_snapshot()

    state = manager._reload_identity_snapshot.plots[0].curve_state
    assert state["Press"]["draw_mode"] == "line"
    assert state["Speed"]["draw_mode"] is None


def test_first_pass_l1_remaps_widget_keys(env):
    mw, manager, widget = env
    snapshot = _capture_and_prepare(mw, manager, _new_loader_moved())

    assert snapshot is not None
    assert snapshot.pending is True
    assert [proposal.status for proposal in snapshot.proposals] == [
        STATUS_REMAPPED,
        "exact",
    ]
    # Dev1/ECU_A 的新显示名是 Press_G1；Speed 同名恒等
    assert set(widget.curves) == {"Press_G1", "Speed"}
    assert widget.curves["Press_G1"].color == "#111111"
    assert widget.curves["Speed"].color == "#222222"
    assert widget.curves["Speed"].visible is False
    assert snapshot.first_pass_global == {"Press": "Press_G1"}


def test_first_pass_duplicate_target_demotes_later(env):
    mw, manager, widget = env
    manager._capture_identity_snapshot()
    snapshot = manager._reload_identity_snapshot
    asset = snapshot.plots[0]
    manager._apply_first_pass_mapping(
        asset, {"Press": "Press_G1", "Speed": "Press_G1"}
    )

    assert set(widget.curves) == {"Press_G1"}
    assert "Speed" in widget.invalid_curves
    assert asset.no_revive == {"Speed"}


def test_cross_kind_clears_snapshot_without_touching_curves(env):
    mw, manager, widget = env
    manager._capture_identity_snapshot()
    mw.loader = FakeCSVLoader(["Press", "Speed"])
    manager._prepare_reload_identity_remap()

    assert manager._reload_identity_snapshot is None
    assert set(widget.curves) == {"Press", "Speed"}


def test_r8_confirm_rebuilds_from_original_snapshot(env):
    mw, manager, widget = env
    snapshot = _capture_and_prepare(mw, manager, _new_loader_moved())
    assert snapshot is not None

    # 用户显式改选另一个同名候选
    manager._apply_reload_identity_choice(
        snapshot, {0: "Press_G0", 1: "Speed"}
    )

    call = mw.cursor_sync_manager.calls[-1]
    override = call["asset_override"][id(widget)]
    saved_state, invalid_snapshot = override
    assert set(saved_state) == {"Press_G0", "Speed"}
    assert invalid_snapshot == {}
    assert widget.curves == {}
    assert widget.invalid_curves == {}


def test_r8_cancel_demotes_inconsistent_and_keeps_exact(env):
    mw, manager, widget = env
    snapshot = _capture_and_prepare(mw, manager, _new_loader_press_only())
    assert snapshot is not None
    proposals = snapshot.proposals
    assert proposals[0].status == "exact"
    assert proposals[1].status != "exact"

    final = {
        index: (
            ""
            if proposal.status != "exact"
            else (proposal.target or proposal.template_name)
        )
        for index, proposal in enumerate(proposals)
    }
    manager._apply_reload_identity_choice(snapshot, final)

    call = mw.cursor_sync_manager.calls[-1]
    saved_state, invalid_snapshot = call["asset_override"][id(widget)]
    blocked = call["no_revive"][id(widget)]
    assert set(saved_state) == {"Press"}
    assert "Speed" in invalid_snapshot
    assert "Speed" in blocked


def test_r8_dialog_cancel_clears_snapshot(env, monkeypatch):
    mw, manager, widget = env
    snapshot = _capture_and_prepare(mw, manager, _new_loader_moved())
    assert snapshot is not None and snapshot.pending

    recorded: list[dict] = []

    def fake_choice(snap, assignments):
        recorded.append(dict(assignments))

    monkeypatch.setattr(manager, "_apply_reload_identity_choice", fake_choice)
    monkeypatch.setattr(
        "src.ui.dialogs.identity_confirm_dialog.IdentityConfirmDialog",
        _RejectingDialog,
    )

    manager._maybe_confirm_reload_identities()

    assert manager._reload_identity_snapshot is None
    assert recorded
    # row0 重映射 → 取消降占位；row1 恒等 → 保留
    assert recorded[0] == {0: "", 1: "Speed"}
    assert mw.messages and "降为占位" in mw.messages[-1]


class _RejectingDialog:
    def __init__(self, proposals, **kwargs):
        self._proposals = list(proposals)

    def exec(self):
        from PySide6.QtWidgets import QDialog

        return QDialog.DialogCode.Rejected

    def assignments(self):
        return {}

    def deleteLater(self):
        return None


def test_r8_delta_includes_demoted_and_conflict_curves(env, monkeypatch):
    """N-P1-08：第一遍标为 DEMOTED/CONFLICT（targets[name]==''）时，R8 改选须同步 delta。"""
    mw, manager, _widget = env
    snapshot = _capture_and_prepare(mw, manager, _new_loader_moved())
    assert snapshot is not None
    asset = snapshot.plots[0]
    asset.targets["Press"] = ""
    asset.targets["Speed"] = ""

    recorded_deltas: list[dict[str, str]] = []
    monkeypatch.setattr(
        manager,
        "_remap_bypass",
        lambda mapping, *, live_columns: recorded_deltas.append(dict(mapping)),
    )

    manager._apply_reload_identity_choice(
        snapshot, {0: "Press_G0", 1: "Speed_New"}
    )

    assert recorded_deltas == [{"Press": "Press_G0", "Speed": "Speed_New"}]
