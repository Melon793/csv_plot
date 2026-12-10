"""模板编辑器白名单再生成携带 curve_identities（C3 / D11 / BL-3 回归）。

漏写等于「编辑 → 保存」清空全部身份（与 invalid_curves/curve_settings
同类事故）。孤儿身份条目（用户手改曲线名留下）保留不删。
"""

from __future__ import annotations

import yaml
import pytest
from PySide6.QtWidgets import QMessageBox

from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_manager import TemplateManager
from src.ui.dialogs.template_editor_dialog import TemplateEditorDialog
from tests.fixtures.waits import flush_deferred_deletes


MDF_ENTRY = {
    "original_name": "Press", "kind": "mdf",
    "device": "Dev1", "ecu": "ECU_A", "unit": "bar",
}
BLF_ENTRY = {
    "original_name": "EngineSpeed", "kind": "blf", "frame": "EngineData",
    "can_id": 0x1A0, "extended": False, "bus_channel": 0, "unit": "rpm",
}


@pytest.fixture()
def manager(qapp, tmp_path):
    return TemplateManager(storage_path=tmp_path / "templates")


@pytest.fixture(autouse=True)
def boxes(monkeypatch):
    def fake(parent, title, text, *args, **kwargs):
        return QMessageBox.StandardButton.Ok

    for kind in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(fake))


def _config_with_identities() -> PlotSessionConfig:
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(
            curves=["Press_G0", "EngineData.EngineSpeed_G0"],
            curve_identities={
                "Press_G0": dict(MDF_ENTRY),
                "EngineData.EngineSpeed_G0": dict(BLF_ENTRY),
                # 孤儿条目：用户手改曲线名留下，引擎按精确键查，保留不删
                "orphan": {"original_name": "Ghost", "kind": "mdf"},
            },
        )])]
    )


GROUP_FP = {
    "acq_name": "NormalGroup",
    "comment": "synthetic test group",
    "names_hash": ["0" * 16, "1" * 16],
    "truncated": False,
}


def _config_with_group_fingerprints() -> PlotSessionConfig:
    identity = dict(MDF_ENTRY)
    identity["group_ref"] = "g0"
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": identity},
            group_fingerprints={"g0": dict(GROUP_FP)},
        )])]
    )


def _config_with_device_aliases() -> PlotSessionConfig:
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(
            curves=["Press_G0"],
            device_aliases={"Press_G0": {"ecu": "ECU_A", "device": "Dev1"}},
        )])]
    )


def _editor(manager, qtbot, config=None, edit_template_id=None):
    dlg = TemplateEditorDialog(
        manager, current_config=config, edit_template_id=edit_template_id
    )
    qtbot.addWidget(dlg)
    return dlg


def test_generated_yaml_carries_identities(manager, qtbot):
    editor = _editor(manager, qtbot, _config_with_identities())
    try:
        payload = yaml.safe_load(editor._yaml_edit.toPlainText())
        identities = payload["pages"][0]["plots"][0]["curve_identities"]
        assert identities["Press_G0"] == MDF_ENTRY
        assert identities["EngineData.EngineSpeed_G0"] == BLF_ENTRY
        assert identities["orphan"] == {"original_name": "Ghost", "kind": "mdf"}
    finally:
        editor.deleteLater()
        flush_deferred_deletes()


def test_edit_save_roundtrip_keeps_identities(manager, qtbot):
    """编辑 → 保存 → 身份仍在（BL-3 核心回归）。"""
    saved_ids: list[str] = []
    editor = _editor(manager, qtbot, _config_with_identities())
    try:
        editor.template_saved.connect(saved_ids.append)
        editor._name_edit.setText("身份模板")
        editor._save_btn.click()
        assert saved_ids, "保存必须成功"
        template = manager.get_template(saved_ids[-1])
        plot = template.config["pages"][0]["plots"][0]
        assert plot["curve_identities"]["Press_G0"] == MDF_ENTRY
        assert plot["curve_identities"]["EngineData.EngineSpeed_G0"] == BLF_ENTRY
    finally:
        editor.deleteLater()
        flush_deferred_deletes()

    # 再编辑已保存模板 → 再生成 → 再保存：身份不丢
    editor2 = _editor(manager, qtbot, edit_template_id=saved_ids[-1])
    try:
        payload = yaml.safe_load(editor2._yaml_edit.toPlainText())
        assert payload["pages"][0]["plots"][0]["curve_identities"]["Press_G0"] == MDF_ENTRY
        editor2.template_saved.connect(saved_ids.append)
        editor2._save_btn.click()
        template = manager.get_template(saved_ids[-1])
        plot = template.config["pages"][0]["plots"][0]
        assert plot["curve_identities"]["EngineData.EngineSpeed_G0"] == BLF_ENTRY
        assert "orphan" in plot["curve_identities"]
    finally:
        editor2.deleteLater()
        flush_deferred_deletes()


def test_generated_yaml_carries_device_aliases(manager, qtbot):
    """R5：设备别名必须随全文再生成携带（漏写＝编辑保存清空映射）。"""
    editor = _editor(manager, qtbot, _config_with_device_aliases())
    try:
        payload = yaml.safe_load(editor._yaml_edit.toPlainText())
        aliases = payload["pages"][0]["plots"][0]["device_aliases"]
        assert aliases == {"Press_G0": {"ecu": "ECU_A", "device": "Dev1"}}
    finally:
        editor.deleteLater()
        flush_deferred_deletes()


def test_edit_save_roundtrip_keeps_device_aliases(manager, qtbot):
    """编辑 → 保存 → 设备别名仍在。"""
    saved_ids: list[str] = []
    editor = _editor(manager, qtbot, _config_with_device_aliases())
    try:
        editor.template_saved.connect(saved_ids.append)
        editor._name_edit.setText("别名模板")
        editor._save_btn.click()
        assert saved_ids, "保存必须成功"
        template = manager.get_template(saved_ids[-1])
        plot = template.config["pages"][0]["plots"][0]
        assert plot["device_aliases"] == {
            "Press_G0": {"ecu": "ECU_A", "device": "Dev1"}
        }
    finally:
        editor.deleteLater()
        flush_deferred_deletes()


def test_no_identities_no_key(manager, qtbot):
    cfg = PlotSessionConfig(pages=[PlotPageConfig(plots=[PlotConfig(curves=["speed"])])])
    editor = _editor(manager, qtbot, cfg)
    try:
        payload = yaml.safe_load(editor._yaml_edit.toPlainText())
        assert "curve_identities" not in payload["pages"][0]["plots"][0]
    finally:
        editor.deleteLater()
        flush_deferred_deletes()


def test_generated_yaml_carries_group_fingerprints(manager, qtbot):
    editor = _editor(manager, qtbot, _config_with_group_fingerprints())
    try:
        payload = yaml.safe_load(editor._yaml_edit.toPlainText())
        plot = payload["pages"][0]["plots"][0]
        assert plot["curve_identities"]["Press_G0"]["group_ref"] == "g0"
        assert plot["group_fingerprints"]["g0"] == GROUP_FP
    finally:
        editor.deleteLater()
        flush_deferred_deletes()


def test_edit_save_roundtrip_keeps_group_fingerprints(manager, qtbot):
    """编辑 → 保存 → 组指纹仍在（V14 扩展）。"""
    saved_ids: list[str] = []
    editor = _editor(manager, qtbot, _config_with_group_fingerprints())
    try:
        editor.template_saved.connect(saved_ids.append)
        editor._name_edit.setText("组指纹模板")
        editor._save_btn.click()
        assert saved_ids, "保存必须成功"
        template = manager.get_template(saved_ids[-1])
        plot = template.config["pages"][0]["plots"][0]
        assert plot["group_fingerprints"]["g0"] == GROUP_FP
        assert plot["curve_identities"]["Press_G0"]["group_ref"] == "g0"
    finally:
        editor.deleteLater()
        flush_deferred_deletes()

    editor2 = _editor(manager, qtbot, edit_template_id=saved_ids[-1])
    try:
        payload = yaml.safe_load(editor2._yaml_edit.toPlainText())
        assert payload["pages"][0]["plots"][0]["group_fingerprints"]["g0"] == GROUP_FP
    finally:
        editor2.deleteLater()
        flush_deferred_deletes()