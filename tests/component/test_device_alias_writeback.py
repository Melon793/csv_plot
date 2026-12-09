"""R5：设备映射写回模板（device_aliases）。

三层契约：
- 模板字段往返：device_aliases 是**可选**字段（仅非空落键 + 容错解析）；
- 主窗口写回：只记录「改指」且「目标带设备信息」的条目，并落盘到模板；
- 落盘失败只记日志，不得让套用失败（模板内容已套用，不能回滚）。
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

from src.core.curve_proposal import CurveProposal
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig


def _session(plot):
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=[plot])],
        plots=[PlotConfig.from_dict(plot.to_dict())],
    )


def test_device_aliases_is_optional_field():
    """仅非空落键；旧档缺省读作空 dict，往返零影响。"""
    plot = PlotConfig(curves=["Press_G0"])
    assert "device_aliases" not in plot.to_dict()
    assert PlotConfig.from_dict({"curves": []}).device_aliases == {}

    plot.device_aliases = {"Press_G0": {"ecu": "ECU_A", "device": "Dev1"}}
    data = plot.to_dict()
    assert data["device_aliases"] == {
        "Press_G0": {"ecu": "ECU_A", "device": "Dev1"}
    }
    assert PlotConfig.from_dict(data).device_aliases == plot.device_aliases


def test_device_aliases_parsing_is_tolerant():
    """非 dict / 非 str / 空条目一律丢弃，绝不抛异常。"""
    parsed = PlotConfig.from_dict({
        "curves": [],
        "device_aliases": {
            "a": {"ecu": "ECU_A", "device": ""},
            "b": {"ecu": "", "device": ""},
            "c": "not-a-dict",
            7: {"ecu": "ECU_B"},
        },
    })
    assert parsed.device_aliases == {
        "a": {"ecu": "ECU_A"},
        "7": {"ecu": "ECU_B"},
    }


class _FakeTemplateManager:
    def __init__(self):
        self.saved = {}

    def save_template(self, config, name, description, template_id):
        self.saved = {
            "config": config,
            "name": name,
            "description": description,
            "template_id": template_id,
        }


def _fake_main(source_index):
    manager = _FakeTemplateManager()
    return SimpleNamespace(
        loader=SimpleNamespace(
            get_source_index=lambda: dict(source_index)
        ),
        _logger=logging.getLogger("test.device_alias"),
        plot_config_manager=SimpleNamespace(template_manager=manager),
    ), manager


def _proposals():
    return [
        CurveProposal(
            template_name="Press_G0", status="remapped", target="Press_G1"
        ),
        CurveProposal(
            template_name="Speed", status="exact", target="Speed"
        ),
        CurveProposal(
            template_name="Other_G0", status="remapped", target="Plain"
        ),
    ]


def test_record_device_aliases_writes_remapped_with_device_info():
    """只记「改指」且「目标带设备信息」的条目。"""
    from src.ui.main_window import MainWindow

    fake, manager = _fake_main({
        "Press_G1": {"ecu": "ECU_A", "device": "Dev1"},
        "Speed": {"ecu": "ECU_B", "device": "Dev2"},
        "Plain": {"ecu": "", "device": ""},
    })
    config = _session(PlotConfig(curves=["Press_G0", "Speed", "Other_G0"]))

    ok = MainWindow._record_device_aliases(
        fake, config, "tid", "模板名", "描述", _proposals(),
        {0: "Press_G1", 1: "Speed", 2: "Plain"},
    )
    assert ok is True
    assert manager.saved["template_id"] == "tid"
    assert manager.saved["name"] == "模板名"
    assert manager.saved["description"] == "描述"
    aliases = manager.saved["config"].pages[0].plots[0].device_aliases
    assert aliases == {"Press_G0": {"ecu": "ECU_A", "device": "Dev1"}}


def test_record_device_aliases_skips_when_nothing_to_write():
    """没有可写条目时不落盘（模板不得被无意义地改写）。"""
    from src.ui.main_window import MainWindow

    fake, manager = _fake_main({
        "Press_G1": {"ecu": "ECU_A", "device": "Dev1"},
    })
    config = _session(PlotConfig(curves=["Press_G0"]))

    ok = MainWindow._record_device_aliases(
        fake, config, "tid", "模板名", "描述", _proposals(),
        {0: "Press_G0"},
    )
    assert ok is False
    assert manager.saved == {}


def test_record_device_aliases_survives_save_failure():
    """落盘失败只记日志：模板已套用，不得因此把套用判成失败。"""
    from src.ui.main_window import MainWindow

    class _Broken:
        def save_template(self, *args, **kwargs):
            raise RuntimeError("存储不可用")

    fake = SimpleNamespace(
        loader=SimpleNamespace(
            get_source_index=lambda: {
                "Press_G1": {"ecu": "ECU_A", "device": "Dev1"}
            }
        ),
        _logger=logging.getLogger("test.device_alias"),
        plot_config_manager=SimpleNamespace(template_manager=_Broken()),
    )
    config = _session(PlotConfig(curves=["Press_G0"]))

    ok = MainWindow._record_device_aliases(
        fake, config, "tid", "模板名", "描述", _proposals(), {0: "Press_G1"}
    )
    assert ok is False
