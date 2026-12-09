"""R8 匹配提案（C2）：状态、上下文、候选与冲突复检。"""

from __future__ import annotations

from types import SimpleNamespace

from src.core.curve_proposal import (
    ProposalContext,
    propose_identities,
    propose_reload_identities,
    recheck_conflicts,
)
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig

from tests.unit.core.test_template_identity import (
    FakeLoader,
    blf_info,
    mdf_identity,
    mdf_info,
    session,
)
from tests.unit.core.test_template_identity_r2 import (
    IDENTITY as R2_IDENTITY,
    TEMPLATE_FP as R2_TEMPLATE_FP,
    _loader as r2_loader,
)


def _config(*plots, group_fingerprints=None):
    plots = list(plots)
    if group_fingerprints is not None:
        plots[0].group_fingerprints = group_fingerprints
    return PlotSessionConfig(
        pages=[PlotPageConfig(plots=list(plots))],
        plots=[PlotConfig.from_dict(p.to_dict()) for p in plots],
    )


class TestDeviceAliasProposals:
    """R5：设备别名参与提案（映射写回模板 → 下次按设备优先命中）。"""

    def test_old_template_without_identity_still_produces_mapping_proposal(self):
        """旧模板（无身份条目）也要走映射弹窗：提案非恒等即触发 R8。"""
        cfg = _config(PlotConfig(curves=["Press_G0"]))
        loader = FakeLoader({
            "Press": mdf_info("Press", "bar", "Dev1", "ECU_A")
        })
        proposals = propose_identities(cfg, loader)
        assert len(proposals) == 1
        assert proposals[0].status != "exact"
        assert proposals[0].target == "Press"

    def test_alias_in_template_drives_the_proposal(self):
        """模板里的设备别名参与解析：提案直接落到别名指定的设备。"""
        cfg = _config(PlotConfig(
            curves=["Press_G0"],
            device_aliases={"Press_G0": {"ecu": "ECU_B", "device": "Dev2"}},
        ))
        loader = FakeLoader({
            "Press_G1": mdf_info("Press", "bar", "Dev1", "ECU_A"),
            "Press_G2": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        proposals = propose_identities(cfg, loader)
        assert proposals[0].target == "Press_G2"
        assert proposals[0].status == "remapped"


class TestProposeIdentities:
    def test_all_exact(self):
        cfg = _config(PlotConfig(curves=["Press_G0", "Speed"]))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar"),
            "Speed": mdf_info("Speed", "km/h"),
        })
        proposals = propose_identities(cfg, loader)
        assert [p.status for p in proposals] == ["exact", "exact"]
        assert [p.target for p in proposals] == ["Press_G0", "Speed"]
        assert all(p.mode == "template" for p in proposals)

    def test_remapped_and_unmatched(self):
        cfg = _config(
            PlotConfig(
                curves=["Press_G0", "Ghost_G0"],
                curve_identities={"Press_G0": mdf_identity("Press", "bar")},
            )
        )
        loader = FakeLoader({"Press_G3": mdf_info("Press", "bar")})
        proposals = propose_identities(cfg, loader)
        press, ghost = proposals
        assert press.status == "remapped"
        assert press.target == "Press_G3"
        assert ghost.status == "unmatched"
        assert ghost.target == ""

    def test_demoted_status(self):
        cfg = _config(
            PlotConfig(
                curves=["Press_G0"],
                curve_identities={"Press_G0": mdf_identity("Press", "bar")},
            )
        )
        # 同名多候选（L2 无法唯一）→ D9 矛盾降占位
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "degC"),
            "Press_G2": mdf_info("Press", "degC"),
        })
        proposal = propose_identities(cfg, loader)[0]
        assert proposal.status == "demoted"
        assert proposal.target == ""

    def test_context_carries_page_cell_plot_and_group(self):
        plot = PlotConfig(
            curves=["Press_G0"],
            cell_index=3,
            curve_identities={
                "Press_G0": {**mdf_identity("Press", "bar"), "group_ref": "g0"}
            },
        )
        cfg = _config(plot)
        loader = FakeLoader({"Press_G0": mdf_info("Press", "bar")})
        proposal = propose_identities(cfg, loader)[0]
        assert proposal.page_index == 0
        assert proposal.cell_index == 3
        assert proposal.plot_ref is plot
        assert proposal.group_ref == "g0"

    def test_candidates_list_same_original_name(self):
        cfg = _config(
            PlotConfig(
                curves=["Press_G0"],
                curve_identities={"Press_G0": mdf_identity("Press", "bar")},
            )
        )
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar"),
            "Press_G1": mdf_info("Press", "bar"),
            "Speed": mdf_info("Speed"),
        })
        proposal = propose_identities(cfg, loader)[0]
        assert [c.name for c in proposal.candidates] == ["Press_G0", "Press_G1"]

    def test_csv_loader_returns_empty(self):
        cfg = _config(PlotConfig(curves=["speed"]))
        assert propose_identities(cfg, SimpleNamespace(var_names=["speed"])) == []


class TestCandidatesAndConflicts:
    def test_candidate_occupied_by_other_template_name(self):
        cfg = _config(
            PlotConfig(
                curves=["Press_G0", "Alias"],
                curve_identities={
                    "Press_G0": mdf_identity("Press", "bar", "Dev1", "ECU_A"),
                    "Alias": mdf_identity("Press", "bar", "Dev2", "ECU_B"),
                },
            )
        )
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "bar", "Dev1", "ECU_A"),
            "Press_G1": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        proposals = propose_identities(cfg, loader)
        by_name = {p.template_name: p for p in proposals}
        assert by_name["Alias"].status == "remapped"
        assert by_name["Alias"].target == "Press_G1"
        candidates = {c.name: c for c in by_name["Press_G0"].candidates}
        assert candidates["Press_G1"].occupied is True
        assert candidates["Press_G0"].occupied is False

    def test_recheck_conflicts_marks_rows(self):
        cfg = _config(PlotConfig(curves=["A", "B"]))
        loader = FakeLoader({"A": mdf_info("A"), "B": mdf_info("B")})
        proposals = propose_identities(cfg, loader)
        assert recheck_conflicts(proposals) == set()
        conflicts = recheck_conflicts(proposals, {0: "B", 1: "B"})
        assert conflicts == {0, 1}

    def test_same_template_name_shared_target_not_conflict(self):
        cfg = PlotSessionConfig(
            pages=[PlotPageConfig(plots=[
                PlotConfig(curves=["A"]),
                PlotConfig(curves=["A"]),
            ])]
        )
        loader = FakeLoader({"A": mdf_info("A")})
        proposals = propose_identities(cfg, loader)
        assert recheck_conflicts(proposals) == set()


class TestProposeReload:
    def test_reload_mode_and_cancel_policy(self):
        loader = FakeLoader({"Press_G3": mdf_info("Press", "bar")})
        entries = [
            (
                "Press_G0",
                mdf_identity("Press", "bar"),
                frozenset(),
                ProposalContext(cell_index=1, group_ref=""),
            )
        ]
        proposals = propose_reload_identities(entries, loader)
        assert proposals[0].status == "remapped"
        assert proposals[0].target == "Press_G3"
        assert proposals[0].mode == "reload"
        assert proposals[0].cancel_policy == "placeholder"
        assert proposals[0].cell_index == 1

    def test_blf_identity_flow(self):
        loader = FakeLoader({
            "EngineData.EngineSpeed_G0": blf_info(
                "EngineSpeed", "EngineData", 0x1A0
            )
        })
        entries = [(
            "EngineData.EngineSpeed_G1",
            {
                "original_name": "EngineSpeed", "kind": "blf",
                "frame": "EngineData", "can_id": 0x1A0,
                "extended": False, "bus_channel": 0,
            },
            frozenset(),
            ProposalContext(),
        )]
        proposals = propose_reload_identities(entries, loader)
        # L1 四元组全等唯一命中
        assert proposals[0].status == "remapped"
        assert proposals[0].target == "EngineData.EngineSpeed_G0"


class TestR2ProposalConsistency:
    """级联与 proposal 必须共用同一打分核：目标与分数一致。"""

    def test_proposal_matches_cascade(self):
        from src.core.template_identity import resolve_identities

        loader = r2_loader(
            ["Press", "State", "Label"],
            ["Press", "State", "Label", "Other"],
        )
        cfg = PlotConfig(
            curves=["Press_G9"],
            curve_identities={"Press_G9": dict(R2_IDENTITY)},
            group_fingerprints={"g0": R2_TEMPLATE_FP},
        )
        session_cfg = PlotSessionConfig(
            pages=[PlotPageConfig(plots=[cfg])],
            plots=[PlotConfig.from_dict(cfg.to_dict())],
        )
        _resolved, remap, _demoted = resolve_identities(session_cfg, loader)
        proposal = propose_identities(session_cfg, loader)[0]
        assert proposal.status == "remapped"
        assert proposal.target == remap["Press_G9"] == "Press_G0"
        assert proposal.confidence >= 0.6
        target_candidate = next(
            c for c in proposal.candidates if c.name == proposal.target
        )
        assert target_candidate.score == proposal.confidence


class TestBuildResolvedSnapshot:
    """R8 用户映射落地：按选择重写、占位迁移、元数据改键。"""

    def _config(self):
        cfg = PlotConfig(
            curves=["A_G0", "B_G1"],
            curve_settings={
                "A_G0": {"factor": 2.0},
                "B_G1": {"offset": 1.0},
                "orphan": {"factor": 3.0},
            },
        )
        return PlotSessionConfig(pages=[PlotPageConfig(plots=[cfg])])

    def test_placeholder_and_settings_kept_by_old_key(self):
        from src.core.curve_proposal import build_resolved_snapshot

        loader = FakeLoader({"A_G0": mdf_info("A"), "B_G1": mdf_info("B")})
        cfg = self._config()
        proposals = propose_identities(cfg, loader)
        snapshot = build_resolved_snapshot(
            cfg, proposals, {0: "A_G0", 1: ""}, loader
        )
        plot = snapshot.config.pages[0].plots[0]
        assert plot.curves == ["A_G0"]
        assert "B_G1" in plot.invalid_curves
        assert plot.curve_settings["B_G1"] == {"offset": 1.0}
        assert plot.curve_settings["orphan"] == {"factor": 3.0}
        assert snapshot.demoted == ["B_G1"]
        assert snapshot.remap == {}

    def test_user_target_rewrites_curve_and_metadata_key(self):
        from src.core.curve_proposal import build_resolved_snapshot

        loader = FakeLoader({"A_G0": mdf_info("A"), "B_G5": mdf_info("B")})
        cfg = self._config()
        proposals = propose_identities(cfg, loader)
        snapshot = build_resolved_snapshot(
            cfg, proposals, {0: "A_G0", 1: "B_G5"}, loader
        )
        plot = snapshot.config.pages[0].plots[0]
        assert plot.curves == ["A_G0", "B_G5"]
        assert plot.curve_settings["B_G5"] == {"offset": 1.0}
        assert "B_G1" not in plot.curve_settings
        assert snapshot.remap == {"B_G1": "B_G5"}
        assert snapshot.demoted == []
        # 顶层 plots 是 pages[0] 的镜像，必须同步重写
        assert snapshot.config.plots[0].curves == ["A_G0", "B_G5"]

    def test_placeholder_metadata_follows_cascade_rename(self):
        """占位侧元数据键跟随 base 快照的级联改名迁移，旧键不残留。"""
        from src.core.curve_proposal import build_resolved_snapshot
        from src.core.template_identity import resolve_identity_snapshot

        cfg = session(PlotConfig(
            curves=["A"],
            invalid_curves=["Old_G0"],
            curve_settings={"Old_G0": {"factor": 2.0}},
            curve_identities={
                "A": mdf_identity("A", "bar", "Dev1", "ECU_A"),
                "Old_G0": mdf_identity("Press", "degC", "Dev1", "ECU_A"),
            },
        ))
        loader = FakeLoader({
            "A": mdf_info("A", "bar", "Dev1", "ECU_A"),
            "Press_G0": mdf_info("Press", "degC", "Dev1", "ECU_A"),
        })
        base = resolve_identity_snapshot(cfg, loader)
        assert base.config.pages[0].plots[0].invalid_curves == ["Press_G0"]

        proposals = propose_identities(cfg, loader)
        snapshot = build_resolved_snapshot(cfg, proposals, {0: "A"}, loader)
        plot = snapshot.config.pages[0].plots[0]
        assert plot.invalid_curves == ["Press_G0"]
        assert "Press_G0" in plot.curve_identities
        assert "Old_G0" not in plot.curve_identities
        assert plot.curve_settings.get("Press_G0") == {"factor": 2.0}
        assert "Old_G0" not in plot.curve_settings

    def test_reused_base_snapshot_avoids_second_resolve(self, monkeypatch):
        import src.core.template_identity as ti
        from src.core.curve_proposal import build_resolved_snapshot

        loader = FakeLoader({"A_G0": mdf_info("A"), "B_G1": mdf_info("B")})
        cfg = self._config()
        base = ti.resolve_identity_snapshot(cfg, loader)
        calls = []
        real = ti.resolve_identity_snapshot

        def counted(config, target_loader):
            calls.append(1)
            return real(config, target_loader)

        monkeypatch.setattr(ti, "resolve_identity_snapshot", counted)
        build_resolved_snapshot(
            cfg, propose_identities(cfg, loader), {0: "A_G0", 1: ""},
            loader, base_snapshot=base,
        )
        assert calls == []

    def test_placeholder_metadata_stays_in_own_plot_on_name_collision(self):
        """P1-03：同名旧模板在两个子图解析到不同目标时，占位元数据不得
        迁到另一个子图的曲线名上。

        base.remap 是跨子图的全局表且按「首次写入优先」记录：这里 'X' 在
        plot0 解析成 'Xa'、在 plot1 解析成 'Xb'，全局表只留 'Xb'。旧实现
        直接拿全局表改名，plot0 的占位设置被挂到 plot1 的曲线名上，
        plot0 自己的占位反而丢元数据（身份与曲线设置静默挂错对象）。
        """
        from src.core.curve_proposal import build_resolved_snapshot
        from src.core.template_identity import resolve_identity_snapshot

        cfg = PlotSessionConfig(
            pages=[
                PlotPageConfig(plots=[
                    PlotConfig(
                        curves=["Other"],
                        invalid_curves=["X"],
                        curve_identities={
                            "X": mdf_identity("X", "bar", "D1", "E1"),
                        },
                        curve_settings={"X": {"factor": 2.0}},
                    ),
                ]),
                PlotPageConfig(plots=[
                    PlotConfig(
                        curves=["X"],
                        curve_identities={
                            "X": mdf_identity("X", "degC", "D2", "E2"),
                        },
                        curve_settings={"X": {"factor": 3.0}},
                    ),
                ]),
            ],
            plots=[],
        )
        loader = FakeLoader({
            "Xa": mdf_info("X", "bar", "D1", "E1"),
            "Xb": mdf_info("X", "degC", "D2", "E2"),
        })

        base = resolve_identity_snapshot(cfg, loader)
        # 全局表按首次写入优先，只留一个映射（这正是串味的来源）
        assert base.remap == {"X": "Xb"}
        # 逐子图表必须给出各自的映射
        assert base.plot_remaps[(0, 0)] == {"X": "Xa"}
        assert base.plot_remaps[(1, 0)] == {"X": "Xb"}

        proposals = propose_identities(cfg, loader)
        snapshot = build_resolved_snapshot(cfg, proposals, {}, loader)

        plot0 = snapshot.config.pages[0].plots[0]
        plot1 = snapshot.config.pages[1].plots[0]
        # plot0 的占位元数据跟着自己的占位名走（'Other' 未匹配 → 降占位）
        assert plot0.invalid_curves == ["Xa", "Other"]
        assert plot0.curve_settings == {"Xa": {"factor": 2.0}}
        assert "Xb" not in plot0.curve_settings
        assert list(plot0.curve_identities) == ["Xa"]
        # plot1 不受影响
        assert plot1.curves == ["Xb"]
        assert plot1.curve_settings == {"Xb": {"factor": 3.0}}

    def test_remapped_placeholder_leaves_no_ghost_invalid(self):
        """P1-04：用户把占位曲线改映射到别的候选后，base 残留的占位要剔除。

        base 把 Press_G0 降成占位（fail-closed）；用户经 R8 把它改映射到
        Press_G1 后，Press_G0 已经被画出来，就不能再留成幽灵占位
        （否则同一条曲线既被绘制又留占位，播报与匹配率口径跟着失真）。
        """
        from src.core.curve_proposal import build_resolved_snapshot
        from src.core.template_identity import resolve_identity_snapshot

        cfg = session(PlotConfig(
            curves=["Press_G0"],
            curve_identities={"Press_G0": mdf_identity("Press", "bar")},
        ))
        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC"),
            "Press_G1": mdf_info("Press", "degC"),
            "Press_G2": mdf_info("Press", "degC"),
        })

        base = resolve_identity_snapshot(cfg, loader)
        base_plot = base.config.pages[0].plots[0]
        assert base_plot.invalid_curves == ["Press_G0"]

        proposals = propose_identities(cfg, loader)
        snapshot = build_resolved_snapshot(cfg, proposals, {0: "Press_G1"}, loader)

        plot = snapshot.config.pages[0].plots[0]
        assert plot.curves == ["Press_G1"]
        assert "Press_G0" not in plot.invalid_curves
        # 用户没有把它降占位，就不该出现在 demoted 里
        assert snapshot.demoted == []


class TestReservationConsistency:
    def test_demoted_name_claimable_like_cascade(self):
        """先降后占：本行降占位即释放字面名，后置曲线可经 L1 合法占用
        （与 resolve_identity_snapshot 的 demote→release 同口径）。"""
        from src.core.template_identity import resolve_identities

        loader = FakeLoader({
            "Press_G0": mdf_info("Press", "degC", "Dev1", "ECU_A"),
            "Press_G1": mdf_info("Press", "bar", "Dev2", "ECU_B"),
        })
        cfg = session(PlotConfig(
            curves=["Press_G0", "Old"],
            curve_identities={
                "Press_G0": mdf_identity("Press", "bar"),  # 无 SI，单位矛盾
                "Old": mdf_identity("Press", "degC", "Dev1", "ECU_A"),  # 全 SI
            },
        ))
        _resolved, remap, demoted = resolve_identities(cfg, loader)
        assert remap == {"Old": "Press_G0"}
        assert demoted == []

        proposals = propose_identities(cfg, loader)
        by_name = {p.template_name: p for p in proposals}
        assert by_name["Press_G0"].status == "demoted"
        assert by_name["Old"].status == "remapped"
        assert by_name["Old"].target == "Press_G0"

    def test_template_names_reserved_like_cascade(self):
        """提案必须先预占模板字面名，结果必须与 resolve_identity_snapshot 一致。"""
        from src.core.template_identity import resolve_identities

        loader = FakeLoader({"Press": mdf_info("Press", "bar")})
        cfg = PlotSessionConfig(
            pages=[PlotPageConfig(plots=[PlotConfig(
                curves=["Press_G9", "Press"],
                curve_identities={"Press_G9": mdf_identity("Press", "bar")},
            )])]
        )
        _resolved, remap, _demoted = resolve_identities(cfg, loader)
        proposals = propose_identities(cfg, loader)
        by_name = {p.template_name: p for p in proposals}
        assert "Press_G9" not in remap
        assert by_name["Press_G9"].status == "unmatched"
        assert by_name["Press"].status == "exact"
        assert by_name["Press"].target == "Press"
