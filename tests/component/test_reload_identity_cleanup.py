"""R4 换数据身份快照生命周期清理（C5）。

需求 §7：成功、失败、取消、早退、窗口销毁都必须清理，且按
``_data_version`` 守卫，禁止跨加载残留。
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest

from src.core.group_fingerprint import build_group_fingerprint
from src.ui.file_loader_manager import FileLoaderManager
from src.ui.main_window_state import MainWindowStateMixin


class _Meta:
    def __init__(self, original_name: str):
        self.original_name = original_name
        self.unit = "bar"


class _FakeLoader:
    LOADER_TYPE = "mdf"
    datalength = 3
    var_names = ["Press"]
    units = {"Press": "bar"}
    df_validity = {"Press": -2}
    time_channels_info = {}
    time_column_name = None
    time_axis_label = ""
    df = None

    def get_channel_info(self, name):
        return {"meta": _Meta("Press"), "source": {"path": "Dev1", "name": "ECU_A"}}

    def get_var_group_index(self, name):
        return 0

    def get_group_fingerprint(self, gi):
        return build_group_fingerprint(["Press"], "10ms", "")


class _Widget:
    def __init__(self):
        self.curves = {
            "Press": SimpleNamespace(
                var_name="Press",
                color="#111111",
                visible=True,
                symbol_policy="auto",
                draw_mode=None,
                draw_mode_source="auto",
                line_preset="auto",
                display_name="",
                factor=1.0,
                offset=0.0,
            )
        }
        self.invalid_curves = {}


class _Container:
    def __init__(self, widget):
        self.plot_widget = widget
        self.page = None


class _Button:
    def __init__(self):
        self.enabled = True

    def setEnabled(self, value):
        self.enabled = bool(value)


class _MW(MainWindowStateMixin):
    def __init__(self, loader):
        self.loader = loader
        self._data_version = 3
        self._is_loading_new_data = False
        self._is_being_destroyed = False
        self.plot_widgets = []
        self.value_cache = OrderedDict()
        self._enum_text_maps = {}
        self.load_btn = _Button()
        self.reload_btn = _Button()
        self.availability = True

    def set_action_availability(self, status, asset_actions=None):
        self.availability = status

    def end_load_feedback(self, *args, **kwargs):
        return None


@pytest.fixture()
def env(qapp):
    loader = _FakeLoader()
    mw = _MW(loader)
    widget = _Widget()
    mw.plot_widgets.append(_Container(widget))
    manager = FileLoaderManager(mw)
    manager._capture_identity_snapshot()
    assert manager._reload_identity_snapshot is not None
    return manager, mw, widget


def test_disabled_switch_skips_snapshot(qapp, monkeypatch):
    """V12：R4 开关关闭时不采集快照，重载完全走改造前路径。"""
    monkeypatch.setattr(
        "src.ui.file_loader_manager.IDENTITY_RELOAD_REMAP_ENABLED", False
    )
    manager = FileLoaderManager(_MW(_FakeLoader()))
    manager._capture_identity_snapshot()
    assert getattr(manager, "_reload_identity_snapshot", None) is None


def test_finish_load_failure_clears_snapshot(env):
    manager, _mw, _widget = env
    manager._finish_load_failure(is_reload=True)
    assert manager._reload_identity_snapshot is None


def test_on_load_error_clears_snapshot(env, monkeypatch):
    manager, _mw, _widget = env
    monkeypatch.setattr(
        "src.ui.file_loader_manager.QMessageBox.critical",
        lambda *args, **kwargs: None,
    )
    manager._on_load_error("boom")
    assert manager._reload_identity_snapshot is None


def test_version_guard_does_not_clear_newer_snapshot(env):
    manager, mw, _widget = env
    manager._clear_identity_snapshot(version=mw._data_version)
    assert manager._reload_identity_snapshot is None

    manager._capture_identity_snapshot()
    manager._clear_identity_snapshot(version=mw._data_version - 1)
    assert manager._reload_identity_snapshot is not None


def test_capture_again_overwrites_previous_snapshot(env):
    manager, mw, _widget = env
    first = manager._reload_identity_snapshot
    mw._data_version += 1
    manager._capture_identity_snapshot()
    second = manager._reload_identity_snapshot
    assert second is not None and second is not first
    assert second.version == mw._data_version
