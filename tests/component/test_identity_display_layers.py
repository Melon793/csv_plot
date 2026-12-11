"""C3 / C4 / C5：内部名不外泄、同名兄弟可区分、默认不指向零数据通道。

三条验收：
- C3：变量列表给**同名兄弟**追加来源短标签（否则三行长得一模一样）；
- C4：搜索栏 / 数值表头 / 变量信息里不再出现内部名（_G{gi} 形态）；
- C5：R8 弹窗的默认目标不得指向**零数据**通道（否则用户点确认就留下
  一条静默空曲线），且候选上要标出实际点数。

全部用桩 loader，不含任何真实数据。
"""

from __future__ import annotations

import pandas as pd
import pytest
from PySide6.QtCore import Qt

from src.core.curve_proposal import (
    STATUS_EXACT,
    STATUS_REMAPPED,
    CurveProposal,
    ProposalCandidate,
)
from src.ui.dialogs.identity_confirm_dialog import IdentityConfirmDialog
from src.ui.identity_labels import (
    bare_name,
    copy_bare_names,
    load_original_name_index,
)
from src.ui.table_dialog import PandasTableModel
from src.ui.variable_list import MyTableWidget
from src.ui.widgets.variable_search_bar import VariableSearchBar

EMPTY_NAME = "Torque_G0_Dev2"
DATA_NAME = "Torque_G0_Dev1"
#: 另一通道组里的同名兄弟（跨组：master 时间轴不同）
OTHER_GROUP_NAME = "Torque_G1_Dev3"


class _Meta:
    def __init__(self, original: str, unit: str = "", group_index: int = 0):
        self.original_name = original
        self.unit = unit
        self.group_index = group_index
        self.effective_rate_hz = 10.0
        self.sample_count = 2000


class _Loader:
    """桩 loader：两条同名兄弟 Torque，一条有数据、一条空。"""

    def __init__(self):
        self._metas = {
            DATA_NAME: _Meta("Torque", group_index=0),
            EMPTY_NAME: _Meta("Torque", group_index=0),
            OTHER_GROUP_NAME: _Meta("Torque", group_index=1),
            "Speed": _Meta("Speed", "km/h", 0),
        }
        self.var_names = list(self._metas)
        self._points = {
            DATA_NAME: 1000,
            EMPTY_NAME: 0,
            OTHER_GROUP_NAME: 500,
            "Speed": 5,
        }
        self._index = {
            DATA_NAME: {"device": "Dev1", "ecu": "ECU_A", "group": "G1"},
            EMPTY_NAME: {"device": "Dev2", "ecu": "ECU_A", "group": "G1"},
            OTHER_GROUP_NAME: {"device": "Dev3", "ecu": "ECU_B", "group": "G2"},
            "Speed": {"device": "Dev1", "ecu": "ECU_A", "group": "G1"},
        }

    def get_metadata(self, name):
        return self._metas.get(name)

    def get_source_index(self):
        return {key: dict(value) for key, value in self._index.items()}

    def get_original_name_index(self):
        """显示名 → 原始名（与 loader 契约一致）。"""
        return {name: meta.original_name for name, meta in self._metas.items()}

    def get_series(self, name):
        count = self._points.get(name, 0)
        return pd.Series([float(i) for i in range(count)], name=name)


def _proposal(target=EMPTY_NAME, candidates=None):
    return CurveProposal(
        template_name="Torque_G0",
        status=STATUS_REMAPPED,
        target=target,
        confidence=0.9,
        basis="级联唯一命中",
        candidates=candidates
        or [
            ProposalCandidate(EMPTY_NAME, {"device": "Dev2"}, 0.9, False),
            ProposalCandidate(DATA_NAME, {"device": "Dev1"}, 0.5, False),
        ],
    )


class TestBareNameFallback:
    def test_identity_is_used_when_name_absent_from_loader(self):
        """模板名不在 loader 里时，身份条目的裸名必须顶上来。"""
        loader = _Loader()
        identity = {"original_name": "Torque"}
        assert bare_name("Torque_G0_OLD", loader, identity=identity) == "Torque"

    def test_without_identity_old_behaviour_is_kept(self):
        """没有身份条目时保持旧行为：旧形态 _G{gi} 仍按原正则剥离。"""
        loader = _Loader()
        assert bare_name("Press_G5", loader) == "Press"

    def test_new_shape_cannot_be_stripped_by_shape_alone(self):
        """新形态（_G{gi}_{设备}）按名称形状剥不动 —— 这正是要身份兜底的原因。"""
        loader = _Loader()
        assert bare_name("Torque_G0_Dev9", loader) == "Torque_G0_Dev9"
        assert bare_name(
            "Torque_G0_Dev9", loader, identity={"original_name": "Torque"}
        ) == "Torque"

    def test_loader_meta_wins_over_identity(self):
        """名字在 loader 里时以 meta 为准（身份条目只是兜底）。"""
        loader = _Loader()
        assert bare_name(DATA_NAME, loader, identity={"original_name": "X"}) == (
            "Torque"
        )

    def test_tabular_loader_keeps_legal_group_suffix(self):
        """CSV/Excel 没有元数据/原始名索引：列名必须原样保留。

        ``Torque_G1`` 是合法列名，不是 MDF/BLF 的内部组号后缀。旧实现
        走正则兜底会剥成 ``Torque``；本轮搜索/复制/候选展示接上裸名后，
        会变成“搜不到、复制错”的可见回归。
        """

        class _CsvLoader:
            LOADER_TYPE = "csv"
            var_names = ["Torque_G1", "Torque_G2", "Speed"]

        loader = _CsvLoader()
        assert bare_name("Torque_G1", loader) == "Torque_G1"
        assert copy_bare_names(loader, ["Torque_G1"]) == "Torque_G1"
        # loader 不可用时仍保持既有“按形状剥内部名”的兜底
        assert copy_bare_names(None, ["Press_G5"]) == "Press"


class TestOriginalNameIndex:
    """原始名索引兜底：meta 取不到时查表，而不是按名称形状猜。"""

    def test_index_lookup_replaces_regex_guess(self):
        """meta 取不到时按索引查表：新形态不再被原样漏给用户。

        索引按**显示名**建键（loader 的显示名 → 原始通道名），
        因此只在 loader 关闭（meta 路径失效）时才有意义。
        """

        class _Closed(_Loader):
            """loader 已关闭：get_metadata 必然失败。"""

            def get_metadata(self, name):
                raise KeyError(name)

        index = load_original_name_index(_Loader())
        assert bare_name(DATA_NAME, _Closed(), index=index) == "Torque"
        # 没有索引时只剩正则兜底：新形态剥不动，内部名原样漏出
        assert bare_name(DATA_NAME, _Closed()) == "Torque_G0_Dev1"

    def test_missing_interface_degrades_to_empty(self):
        class _NoIndex:
            pass

        assert load_original_name_index(_NoIndex()) == {}
        assert load_original_name_index(None) == {}

    def test_broken_loader_degrades_to_empty(self):
        class _Broken:
            def get_original_name_index(self):
                raise RuntimeError("closed")

        assert load_original_name_index(_Broken()) == {}

    def test_meta_wins_over_index(self):
        """meta 在手时以 meta 为准，索引只是兜底。"""
        loader = _Loader()
        index = {DATA_NAME: "WRONG"}
        assert bare_name(DATA_NAME, loader, index=index) == "Torque"


def test_mdf_loader_exposes_original_name_index(mdf_loader):
    """真实 MDF loader 必须提供原始名索引（显示层兜底契约）。"""
    index = mdf_loader.get_original_name_index()
    assert index
    assert all(isinstance(v, str) and v for v in index.values())


class TestCopyBareNames:
    """R2：「复制变量名」必须给裸名，内部名不进剪贴板。"""

    def test_copy_gives_bare_names(self):
        loader = _Loader()
        assert copy_bare_names(loader, [DATA_NAME, "Speed"]) == "Torque Speed"

    def test_copy_does_not_leak_internal_name(self):
        loader = _Loader()
        text = copy_bare_names(loader, [DATA_NAME, OTHER_GROUP_NAME])
        assert "_G" not in text

    def test_copy_without_loader_strips_group_suffix(self):
        """loader 不可用时退化为剥末尾组号，绝不原样交出内部名。"""
        assert copy_bare_names(None, ["Press_G5"]) == "Press"

    def test_copy_empty_input_gives_empty_text(self):
        assert copy_bare_names(_Loader(), []) == ""

    def test_copy_uses_caller_supplied_index(self):
        """调用方传缓存索引时用它：整表 1.2 万条，每次现取会卡。"""
        assert copy_bare_names(
            None, ["Press_ECU_A_Dev1"], index={"Press_ECU_A_Dev1": "Press"}
        ) == "Press"

    def test_copy_fallback_strips_current_form_tails(self):
        """loader 不可用时也要剥得掉当前形态的通道号段（含其后的兜底序号）。"""
        assert copy_bare_names(None, ["Press_~1"]) == "Press"
        assert copy_bare_names(None, ["Press_~1_C1"]) == "Press"

    def test_copy_fallback_keeps_legal_c_suffix_name(self):
        """单独的 _C{n} 是合法通道名写法（Torque_C1），兜底不得剥它。"""
        assert copy_bare_names(None, ["Torque_C1"]) == "Torque_C1"


class TestVariableListBadge:
    def _table(self, qapp):
        loader = _Loader()
        table = MyTableWidget()
        names = loader.var_names
        table.populate(
            names,
            {},
            {name: 1 for name in names},
            loader=loader,
            source_index=loader.get_source_index(),
        )
        return table, loader

    def test_badge_only_for_duplicate_bare_names(self, qapp):
        """只有裸名重复的行才挂来源徽标，避免每行都是噪声。"""
        table, _loader = self._table(qapp)
        assert "Dev1" in table.source_badge(DATA_NAME)
        assert "Dev2" in table.source_badge(EMPTY_NAME)
        assert table.source_badge("Speed") == ""

    def test_display_role_stays_the_bare_name(self, qapp):
        """UserRole+3 仍是纯裸名：搜索与排序都以裸名为准。"""
        table, _loader = self._table(qapp)
        for row in range(table.rowCount()):
            display = table.item(row, 0).data(Qt.ItemDataRole.UserRole + 3)
            assert "_G" not in display
        assert table.source_badge(DATA_NAME).startswith(" ·")


class TestTableHeader:
    def _model(self):
        loader = _Loader()
        df = pd.DataFrame(
            {
                DATA_NAME: [1.0],
                EMPTY_NAME: [2.0],
                "Speed": [3.0],
            }
        )
        return PandasTableModel(df, {}, loader=loader)

    def test_header_shows_bare_name_plus_source(self):
        """表头给裸名 + 来源短标签，内部名不得外泄。"""
        model = self._model()
        head = model.headerData(
            0, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        )
        assert head.startswith("Torque")
        assert "Dev1" in head
        assert "_G0" not in head

    def test_unique_column_header_is_bare_name_only(self):
        """没有同名兄弟时只给裸名，不挂徽标。"""
        model = self._model()
        head = model.headerData(
            2, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        )
        assert head.startswith("Speed")
        assert "Dev" not in head

    def test_without_loader_columns_keep_their_raw_name(self):
        """没有 loader 时保持原列名，绝不猜。"""
        df = pd.DataFrame({"Torque_G0_Dev1": [1.0]})
        model = PandasTableModel(df, {})
        head = model.headerData(
            0, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        )
        assert "Torque_G0_Dev1" in head


class TestSearchBar:
    def test_candidate_text_is_bare_name_with_badge(self, qapp):
        """搜索栏候选不再显示内部名；同名兄弟靠来源徽标区分。"""
        loader = _Loader()
        bar = VariableSearchBar(
            list(loader.var_names),
            {},
            {name: 1 for name in loader.var_names},
            None,
            loader=loader,
        )
        text = bar._build_display_text(DATA_NAME, False)
        assert text.startswith("Torque")
        assert "Dev1" in text
        assert "_G0" not in text
        bar.deleteLater()


class TestSearchBarMatching:
    """R1：编辑器搜索栏只匹配裸名（与左栏同口径）。"""

    def _bar(self, qapp):
        loader = _Loader()
        bar = VariableSearchBar(
            list(loader.var_names),
            {},
            {name: 1 for name in loader.var_names},
            None,
            loader=loader,
        )
        return bar

    def _names(self, bar):
        return [
            bar.candidate_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(bar.candidate_list.count())
        ]

    def test_bare_name_matches_all_siblings(self, qapp):
        """贴裸名命中全部同名兄弟（与左栏一致）。"""
        bar = self._bar(qapp)
        bar.search_edit.setText("torque")
        bar._refresh_list()
        assert set(self._names(bar)) == {
            DATA_NAME,
            EMPTY_NAME,
            OTHER_GROUP_NAME,
        }
        bar.deleteLater()

    def test_internal_name_does_not_match(self, qapp):
        """内部名不参与匹配。"""
        bar = self._bar(qapp)
        bar.search_edit.setText("torque_g0")
        bar._refresh_list()
        assert bar.candidate_list.count() == 0
        bar.deleteLater()

    def test_source_terms_do_not_match(self, qapp):
        """ECU / 设备 / 来源不进搜索语料（只加裸名这一个匹配源）。"""
        bar = self._bar(qapp)
        for term in ("ecu_a", "dev1", "g1"):
            bar.search_edit.setText(term)
            bar._refresh_list()
            assert bar.candidate_list.count() == 0, term
        bar.deleteLater()


class TestR8Defaults:
    def test_default_target_avoids_zero_data_channel(self, qtbot):
        """默认目标指向 0 点通道时，必须改指到有数据的同名兄弟。"""
        loader = _Loader()
        dlg = IdentityConfirmDialog([_proposal()], loader=loader)
        qtbot.addWidget(dlg)
        assert dlg.assignments()[0] == DATA_NAME
        dlg.deleteLater()

    def test_candidates_are_annotated_with_point_count(self, qtbot):
        """候选下拉要标出实际点数，并让有数据的排在前面。"""
        loader = _Loader()
        dlg = IdentityConfirmDialog([_proposal()], loader=loader)
        qtbot.addWidget(dlg)
        combo = dlg._combos[0]
        labels = [combo.itemText(i) for i in range(combo.count())]
        assert any("1000 点" in text for text in labels)
        assert any("无数据" in text for text in labels)
        assert dlg._proposals[0].candidates[0].name == DATA_NAME
        dlg.deleteLater()

    def test_basis_explains_the_switch(self, qtbot):
        """改指必须写在依据列里，不能是静默行为。"""
        loader = _Loader()
        dlg = IdentityConfirmDialog([_proposal()], loader=loader)
        qtbot.addWidget(dlg)
        basis = dlg._table.item(0, 3).text()
        assert "无数据" in basis
        dlg.deleteLater()

    def test_no_switch_into_a_target_owned_by_another_curve(self, qtbot):
        """目标已被别的曲线占用时不得改指（否则立刻变成冲突）。"""
        loader = _Loader()
        proposals = [
            _proposal(),
            CurveProposal(
                template_name="Other_G0",
                status=STATUS_EXACT,
                target=DATA_NAME,
                confidence=1.0,
                basis="显示名一致",
                candidates=[ProposalCandidate(DATA_NAME, {}, 1.0, False)],
            ),
        ]
        dlg = IdentityConfirmDialog(proposals, loader=loader)
        qtbot.addWidget(dlg)
        assignments = dlg.assignments()
        assert assignments[0] == EMPTY_NAME
        assert dlg.confirm_enabled()
        dlg.deleteLater()

    def test_accept_all_keeps_the_data_bearing_default(self, qtbot):
        """「全部接受推荐」也必须落到有数据的那条。"""
        loader = _Loader()
        dlg = IdentityConfirmDialog([_proposal()], loader=loader)
        qtbot.addWidget(dlg)
        dlg.accept_all()
        assert dlg.assignments()[0] == DATA_NAME
        dlg.deleteLater()


class TestR8RedirectGuards:
    """评审 F1 / F2 / F3 / F5：改指的三条硬约束 + 如实披露。

    改指只解决「旧模板曲线默认指向零数据通道」这一个迁移问题，绝不能
    顺手推翻身份结论（F1）、换掉时间轴（F2）、或让多子图拿到不同目标
    （F3）。
    """

    def test_exact_proposal_keeps_its_own_target(self, qtbot):
        """F1：EXACT 已通过 D9 校验，改指就是推翻身份结论。"""
        loader = _Loader()
        proposal = CurveProposal(
            template_name=EMPTY_NAME,
            status=STATUS_EXACT,
            target=EMPTY_NAME,
            confidence=1.0,
            basis="显示名一致",
            candidates=[
                ProposalCandidate(EMPTY_NAME, {"device": "Dev2"}, 1.0, False),
                ProposalCandidate(DATA_NAME, {"device": "Dev1"}, 0.5, False),
            ],
        )
        dlg = IdentityConfirmDialog([proposal], loader=loader)
        qtbot.addWidget(dlg)
        assert dlg.assignments()[0] == EMPTY_NAME
        dlg.deleteLater()

    def test_redirect_never_crosses_channel_group(self, qtbot):
        """F2：跨组兄弟分属不同 master 时间轴，可读但不可改指。"""
        loader = _Loader()
        proposal = CurveProposal(
            template_name="Torque_G0",
            status=STATUS_REMAPPED,
            target=EMPTY_NAME,
            confidence=0.9,
            basis="级联唯一命中",
            candidates=[
                ProposalCandidate(EMPTY_NAME, {"device": "Dev2"}, 0.9, False),
                ProposalCandidate(
                    OTHER_GROUP_NAME, {"device": "Dev3"}, 0.5, False
                ),
            ],
        )
        dlg = IdentityConfirmDialog([proposal], loader=loader)
        qtbot.addWidget(dlg)
        assert dlg.assignments()[0] == EMPTY_NAME
        dlg.deleteLater()

    def test_same_template_name_shares_one_target(self, qtbot):
        """F3：同一模板名在多个子图必须拿到同一目标。"""
        loader = _Loader()
        proposals = [
            _proposal(),
            CurveProposal(
                template_name="Torque_G0",
                status=STATUS_REMAPPED,
                target=EMPTY_NAME,
                confidence=0.9,
                basis="级联唯一命中",
                candidates=[
                    ProposalCandidate(EMPTY_NAME, {"device": "Dev2"}, 0.9, False),
                    ProposalCandidate(DATA_NAME, {"device": "Dev1"}, 0.5, False),
                ],
            ),
        ]
        dlg = IdentityConfirmDialog(proposals, loader=loader)
        qtbot.addWidget(dlg)
        assignments = dlg.assignments()
        assert assignments[0] == DATA_NAME
        assert assignments[1] == DATA_NAME
        dlg.deleteLater()

    def test_basis_discloses_device_change(self, qtbot):
        """F5：改指换了设备必须如实说出来，不能只说「无数据」。"""
        loader = _Loader()
        dlg = IdentityConfirmDialog([_proposal()], loader=loader)
        qtbot.addWidget(dlg)
        assert "设备归属不同" in dlg._table.item(0, 3).text()
        dlg.deleteLater()
