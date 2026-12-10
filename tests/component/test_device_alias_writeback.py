"""R5：设备映射写回模板（device_aliases）。

三层契约：
- 模板字段往返：device_aliases 是**可选**字段（仅非空落键 + 容错解析）；
- 主窗口写回：只记录「改指」且「目标带设备信息」的条目，并落盘到模板；
- 落盘失败只记日志，不得让套用失败（模板内容已套用，不能回滚）。
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from src.core.curve_proposal import CurveProposal
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import identity_from_channel_info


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


def _write_mdf(path, groups):
    """按 [(组名, [(通道名, ecu, 设备)])] 写合成 MDF4。

    设备位故意留空（SI.path 缺失）——设备只能从**通道名后缀**推断，
    这正是「写回侧与匹配侧口径不一致」的现场。
    """
    import numpy as np
    from asammdf import MDF, Signal, Source

    mdf = MDF(version="4.10")
    t = np.arange(6, dtype=np.float64) * 0.1
    for acq_name, channels in groups:
        signals = []
        for ch_name, ecu, device in channels:
            signals.append(Signal(
                np.linspace(1.0, 2.0, 6).astype(np.float32),
                t,
                name=ch_name,
                unit="bar",
                source=Source(
                    name=ecu, path=device, comment="",
                    source_type=1, bus_type=0,
                ),
            ))
        mdf.append(signals, acq_name=acq_name, comment=acq_name)
    out = mdf.save(str(path), overwrite=True)
    mdf.close()
    return Path(out)


def test_device_resolution_is_identical_on_both_sides(tmp_path):
    """写回侧（来源索引）与匹配侧（身份条目）必须给出同一个 device。

    评审 B1：SI.path 缺失时来源索引会按通道名后缀推断设备，而身份条目
    只认 SI.path —— 两侧口径不同，「别名写进模板却永远不命中」。
    """
    from src.data.mdf_lazy_loader import MDFLazyLoader

    path = _write_mdf(
        tmp_path / "a.mf4", [("G0", [("Press\\XCP:1", "ECU_A", "")])]
    )
    loader = MDFLazyLoader(str(path))
    try:
        name = "Press\\XCP:1"
        assert loader.get_source_index()[name]["device"] == "XCP:1"
        info = loader.get_channel_info(name)
        assert identity_from_channel_info(info)["device"] == "XCP:1"
        assert info["source"]["device"] == "XCP:1"
    finally:
        loader.close()


def test_alias_roundtrip_hits_after_reload(tmp_path):
    """端到端：映射写回 → 落盘 → 重读 → 套用真的命中。

    评审 B1 的缺口：此前只断言 save_template 被调用，从未验证别名落盘
    后仍在、且下次套用时真的按设备命中。
    """
    from src.core.template_identity import resolve_identities
    from src.data.mdf_lazy_loader import MDFLazyLoader
    from src.ui.plot_config_manager import PlotConfigManager

    a = _write_mdf(
        tmp_path / "a.mf4", [("G0", [("Press\\XCP:1", "ECU_A", "")])]
    )
    # B：同名通道出现两次 → 显示名带后缀 → 模板里的旧名不再存在，
    # 只能靠设备别名（L0.5）命中
    b = _write_mdf(tmp_path / "b.mf4", [
        ("G0", [("Press\\XCP:1", "ECU_B", "")]),
        ("G1", [("Press\\XCP:1", "ECU_A", "")]),
    ])
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        cfg = PlotSessionConfig(
            pages=[PlotPageConfig(plots=[
                PlotConfig(curves=["Press\\XCP:1"])
            ])]
        )
        PlotConfigManager._collect_curve_identities(
            cfg, SimpleNamespace(loader=la)
        )
        entry = cfg.pages[0].plots[0].curve_identities["Press\\XCP:1"]
        assert entry["device"] == "XCP:1"
        cfg.pages[0].plots[0].device_aliases = {
            "Press\\XCP:1": {"ecu": "ECU_A", "device": "XCP:1"}
        }

        # 落盘 → 重读：别名仍在
        reloaded = PlotSessionConfig.from_dict(cfg.to_dict())
        assert reloaded.pages[0].plots[0].device_aliases == {
            "Press\\XCP:1": {"ecu": "ECU_A", "device": "XCP:1"}
        }

        target = next(
            n for n, info in lb.get_source_index().items()
            if info.get("ecu") == "ECU_A"
        )
        resolved, remap, demoted = resolve_identities(reloaded, lb)
        assert remap == {"Press\\XCP:1": target}
        assert demoted == []
        assert resolved.pages[0].plots[0].curves == [target]
    finally:
        la.close()
        lb.close()


def test_record_device_aliases_targets_the_owning_plot():
    """同一曲线名出现在多个子图时，别名必须写到各自所属的子图。

    评审阻断 1：此前按曲线名找子图（只认第一个命中项），第二个子图
    拿不到别名 —— 下次套用时它回落 L1/R2，会绑到同名但不同 ECU 的通道
    （画错数据）。
    """
    from src.ui.main_window import MainWindow

    fake, manager = _fake_main({
        "Press_ECU_B_Dev2": {"ecu": "ECU_B", "device": "Dev2"},
        "Press_ECU_A_Dev1": {"ecu": "ECU_A", "device": "Dev1"},
    })
    config = PlotSessionConfig(pages=[PlotPageConfig(plots=[
        PlotConfig(curves=["Press_G0"], cell_index=0),
        PlotConfig(curves=["Press_G0"], cell_index=1),
    ])])
    proposals = [
        CurveProposal(
            template_name="Press_G0", status="remapped",
            target="Press_ECU_B_Dev2", page_index=0, cell_index=0,
        ),
        CurveProposal(
            template_name="Press_G0", status="remapped",
            target="Press_ECU_A_Dev1", page_index=0, cell_index=1,
        ),
    ]

    ok = MainWindow._record_device_aliases(
        fake, config, "tid", "模板名", "描述", proposals,
        {0: "Press_ECU_B_Dev2", 1: "Press_ECU_A_Dev1"},
    )
    assert ok is True
    plots = manager.saved["config"].pages[0].plots
    assert plots[0].device_aliases == {
        "Press_G0": {"ecu": "ECU_B", "device": "Dev2"}
    }
    assert plots[1].device_aliases == {
        "Press_G0": {"ecu": "ECU_A", "device": "Dev1"}
    }


def test_alias_in_every_plot_resolves_to_the_same_channel(tmp_path):
    """别名写到两个子图后，两个子图都按设备命中同一条通道（不再错绑）。

    评审阻断 1 的端到端口径：写回 → 套用，两个子图必须落到同一条
    物理通道；此前第二个子图没有别名，只能绑到别的同名通道或绑不上。
    """
    from src.core.template_identity import resolve_identities
    from src.data.mdf_lazy_loader import MDFLazyLoader
    from src.ui.main_window import MainWindow

    a = _write_mdf(tmp_path / "a.mf4", [("G0", [("Press", "ECU_A", "Dev1")])])
    b = _write_mdf(tmp_path / "b.mf4", [
        ("G0", [("Press", "ECU_A", "Dev1")]),
        ("G1", [("Press", "ECU_B", "Dev2")]),
    ])
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        config = PlotSessionConfig(pages=[PlotPageConfig(plots=[
            PlotConfig(curves=["Press"], cell_index=0),
            PlotConfig(curves=["Press"], cell_index=1),
        ])])
        proposals = [
            CurveProposal(
                template_name="Press", status="remapped",
                target="Press_ECU_A_Dev1", page_index=0, cell_index=0,
            ),
            CurveProposal(
                template_name="Press", status="remapped",
                target="Press_ECU_A_Dev1", page_index=0, cell_index=1,
            ),
        ]
        fake = SimpleNamespace(
            loader=lb,
            _logger=logging.getLogger("test.device_alias"),
            plot_config_manager=SimpleNamespace(
                template_manager=_FakeTemplateManager()
            ),
        )
        ok = MainWindow._record_device_aliases(
            fake, config, "tid", "模板名", "描述", proposals,
            {0: "Press_ECU_A_Dev1", 1: "Press_ECU_A_Dev1"},
        )
        assert ok is True

        resolved, _remap, _demoted = resolve_identities(config, lb)
        curves = [plot.curves for plot in resolved.pages[0].plots]
        assert curves == [["Press_ECU_A_Dev1"], ["Press_ECU_A_Dev1"]], curves
    finally:
        la.close()
        lb.close()

def test_two_plots_mapped_to_different_ecus_keep_their_own_alias(tmp_path):
    """两个子图改指到不同 ECU 时，各自保留自己的别名（画错数据口径）。

    复评补强：别名是**按子图**存的，同一曲线名在两个子图指向不同通道时，
    两个子图必须各绑各的 —— 不能互相覆盖，也不能都绑到同一个。
    """
    from src.core.template_identity import resolve_identities
    from src.data.mdf_lazy_loader import MDFLazyLoader
    from src.ui.main_window import MainWindow

    a = _write_mdf(tmp_path / "a.mf4", [("G0", [("Press", "ECU_A", "Dev1")])])
    b = _write_mdf(tmp_path / "b.mf4", [
        ("G0", [("Press", "ECU_A", "Dev1")]),
        ("G1", [("Press", "ECU_B", "Dev2")]),
    ])
    la, lb = MDFLazyLoader(str(a)), MDFLazyLoader(str(b))
    try:
        config = PlotSessionConfig(pages=[PlotPageConfig(plots=[
            PlotConfig(curves=["Press"], cell_index=0),
            PlotConfig(curves=["Press"], cell_index=1),
        ])])
        proposals = [
            CurveProposal(
                template_name="Press", status="remapped",
                target="Press_ECU_A_Dev1", page_index=0, cell_index=0,
            ),
            CurveProposal(
                template_name="Press", status="remapped",
                target="Press_ECU_B_Dev2", page_index=0, cell_index=1,
            ),
        ]
        fake = SimpleNamespace(
            loader=lb,
            _logger=logging.getLogger("test.device_alias"),
            plot_config_manager=SimpleNamespace(
                template_manager=_FakeTemplateManager()
            ),
        )
        ok = MainWindow._record_device_aliases(
            fake, config, "tid", "模板名", "描述", proposals,
            {0: "Press_ECU_A_Dev1", 1: "Press_ECU_B_Dev2"},
        )
        assert ok is True

        resolved, _remap, _demoted = resolve_identities(config, lb)
        curves = [plot.curves for plot in resolved.pages[0].plots]
        assert curves == [
            ["Press_ECU_A_Dev1"],
            ["Press_ECU_B_Dev2"],
        ], curves
    finally:
        la.close()
        lb.close()


def test_record_device_aliases_tolerates_dirty_proposal_positions():
    """脏提案（页序非整数 / 格序越界）不得抛异常，也不得写错子图。

    复评补强：定位不到子图时宁可不写 —— 写错子图等于画错数据。
    """
    from src.ui.main_window import MainWindow

    fake, manager = _fake_main({
        "Press_ECU_A_Dev1": {"ecu": "ECU_A", "device": "Dev1"},
    })
    config = PlotSessionConfig(pages=[PlotPageConfig(plots=[
        PlotConfig(curves=["Press"], cell_index=0),
    ])])
    proposals = [CurveProposal(
        template_name="Press", status="remapped",
        target="Press_ECU_A_Dev1", page_index="abc", cell_index=99,
    )]

    ok = MainWindow._record_device_aliases(
        fake, config, "tid", "模板名", "描述", proposals,
        {0: "Press_ECU_A_Dev1"},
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
