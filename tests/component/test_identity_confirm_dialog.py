"""R8 匹配确认弹窗（C4 / 需求 §11）。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QApplication, QDialog

from src.core.curve_proposal import (
    CurveProposal,
    ProposalCandidate,
    STATUS_DEMOTED,
    STATUS_EXACT,
    STATUS_REMAPPED,
    STATUS_UNMATCHED,
)
from src.ui.dialogs.identity_confirm_dialog import IdentityConfirmDialog


class LabelLoader:
    def __init__(self, metas, index=None):
        self._metas = metas
        self._index = index or {}
        self.var_names = list(metas)

    def get_metadata(self, name):
        return self._metas.get(name)

    def get_source_index(self):
        return {key: dict(value) for key, value in self._index.items()}


def _meta(original):
    return SimpleNamespace(original_name=original)


def _loader():
    return LabelLoader(
        {
            "Press_G0": _meta("Press"),
            "Press_G1": _meta("Press"),
            "Speed": _meta("Speed"),
        },
        {
            "Press_G0": {"device": "Dev1", "ecu": "ECU_A", "group": "100ms"},
            "Press_G1": {"device": "Dev2", "ecu": "ECU_B", "group": "10ms"},
            "Speed": {"device": "Dev1", "ecu": "ECU_A", "group": "100ms"},
        },
    )


def _proposals():
    # 原始顺序：exact / remapped / unmatched / demoted。
    # 弹窗默认按 冲突→未匹配→低置信度→高置信度 排序：
    #   row0 Ghost(unmatched) / row1 Brake(demoted) /
    #   row2 Press(remapped 0.83) / row3 Speed(exact)
    return [
        CurveProposal(
            template_name="Speed",
            status=STATUS_EXACT,
            target="Speed",
            confidence=1.0,
            basis="显示名一致",
        ),
        CurveProposal(
            template_name="Press_G9",
            status=STATUS_REMAPPED,
            target="Press_G0",
            confidence=0.83,
            basis="Jaccard 0.83",
            changes=["测量设备 / 通道变更"],
            candidates=[
                ProposalCandidate("Press_G0", {"ecu": "ECU_A"}, 0.83, True),
                ProposalCandidate("Press_G1", {"ecu": "ECU_B"}, 0.61, False),
            ],
        ),
        CurveProposal(
            template_name="Ghost_G3",
            status=STATUS_UNMATCHED,
            target="",
            basis="当前数据缺失",
            candidates=[
                ProposalCandidate("Ghost", {"ecu": "ECU_A"}, 0.0, False),
                ProposalCandidate("Press_G1", {"ecu": "ECU_B"}, 0.0, False),
            ],
        ),
        CurveProposal(
            template_name="Brake_G4",
            status=STATUS_DEMOTED,
            target="",
            basis="身份矛盾，无法唯一重映射",
        ),
    ]


@pytest.fixture()
def dialog(qtbot):
    dlg = IdentityConfirmDialog(
        _proposals(), template_name="整车标定", loader=_loader()
    )
    qtbot.addWidget(dlg)
    yield dlg
    dlg.deleteLater()


class TestKeyboardFlow:
    def test_tab_commits_each_row_without_mouse(self, dialog, qtbot):
        """V10：逐行输入后 Tab 提交并流转，4 行全部生效。"""
        dialog.show()
        for row in range(dialog._table.rowCount()):
            combo = dialog._table.cellWidget(row, 2)
            edit = combo.lineEdit()
            edit.setFocus()
            if combo.count() > 1:
                edit.setText(combo.itemText(1))
            qtbot.keyClick(edit, Qt.Key.Key_Tab)
            expected = combo.current_target()
            assert (
                dialog.assignments()[dialog._original_index[row]] == expected
            ), f"第 {row} 行 Tab 未提交当前输入"
            if combo.count() > 1:
                assert expected, f"第 {row} 行 Tab 后目标不应为空"
        dialog.close()

    def test_escape_abandons_uncommitted_input(self, dialog, qtbot):
        combo = dialog._table.cellWidget(0, 2)
        before = combo.current_target()
        edit = combo.lineEdit()
        edit.setFocus()
        edit.setText("完全不存在的过滤词")
        qtbot.keyClick(edit, Qt.Key.Key_Escape)

        assert combo.current_target() == before
        assert edit.text() == combo.itemText(combo.currentIndex())
        dialog.close()


class TestUncommittedInputDiscard:
    """P2-18：未提交过滤文本不是绑定；确认时回显已选候选并丢弃输入。"""

    @staticmethod
    def _press_combo(dialog):
        # 行 2 = Press（原始提案序号 1），当前已选候选 Press_G0。
        row = 2
        return row, dialog._original_index[row], dialog._combos[row]

    def test_unmatched_tab_and_backtab_restore_committed_display(
        self, dialog, qtbot, qapp
    ):
        for key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            row, orig, combo = self._press_combo(dialog)
            edit = combo.lineEdit()
            before_index = combo.currentIndex()
            before_target = combo.current_target()
            before_assignments = dialog.assignments()
            before_user_set = set(dialog._user_set)
            assert combo.itemText(before_index) == edit.text()
            edits_commit = QSignalSpy(combo.targetChanged)

            dialog.show()
            qapp.processEvents()
            edit.setFocus()
            qapp.processEvents()
            assert combo.hasFocus() or edit.hasFocus(), "焦点应落在行内编辑框"
            before_focus = QApplication.focusWidget()
            assert before_focus in (edit, combo)
            edit.setText("完全不存在的过滤词")
            assert edit.text() != combo.itemText(combo.currentIndex())

            qtbot.keyClick(edit, key)
            qapp.processEvents()

            assert QApplication.focusWidget() is not before_focus, (
                "Tab/Backtab 必须交还焦点链"
            )
            assert not edit.hasFocus()
            assert edit.text() == combo.itemText(combo.currentIndex()), (
                "无匹配 Tab/Backtab 后必须回显当前已选候选，不得残留过滤词"
            )
            assert combo.currentIndex() == before_index
            assert combo.current_target() == before_target
            assert dialog.assignments() == before_assignments
            assert dialog.assignments()[orig] == before_target
            assert dialog._user_set == before_user_set
            assert edits_commit.count() == 0, "回显丢弃不得 emit targetChanged"
            assert dialog.isVisible()
            assert dialog.result() != QDialog.DialogCode.Accepted
            dialog.reject()
            qapp.processEvents()

    def test_confirm_click_with_unmatched_text_echoes_old_candidate(
        self, dialog, qtbot, qapp, monkeypatch
    ):
        dialog.show()
        qapp.processEvents()
        row, orig, combo = self._press_combo(dialog)
        edit = combo.lineEdit()
        before_index = combo.currentIndex()
        before_item = combo.itemText(before_index)
        before_assignments = dialog.assignments()
        before_user_set = set(dialog._user_set)
        commits = QSignalSpy(combo.targetChanged)
        searches = []
        monkeypatch.setattr(
            dialog, "_exec_menu", lambda *args: searches.append(args)
        )

        edit.setText("完全不存在的过滤词")
        qtbot.mouseClick(dialog._confirm, Qt.MouseButton.LeftButton)
        qapp.processEvents()

        assert dialog.result() == QDialog.DialogCode.Accepted
        assert searches == [], "确认归一不得新开全域搜索"
        assert combo.currentIndex() == before_index
        assert combo.current_target() == before_assignments[orig]
        assert edit.text() == before_item
        assert dialog.assignments() == before_assignments
        assert dialog._user_set == before_user_set
        assert commits.count() == 0
        assert combo.lineEdit().text() == combo.itemText(combo.currentIndex())

    def test_confirm_click_with_matching_partial_filter_echoes_old_candidate(
        self, dialog, qtbot, qapp, monkeypatch
    ):
        dialog.show()
        qapp.processEvents()
        row, orig, combo = self._press_combo(dialog)
        edit = combo.lineEdit()
        before_index = combo.currentIndex()
        old_target = combo.current_target()
        before_assignments = dialog.assignments()
        before_user_set = set(dialog._user_set)
        assert old_target == "Press_G0"
        commits = QSignalSpy(combo.targetChanged)
        searches = []
        monkeypatch.setattr(
            dialog, "_exec_menu", lambda *args: searches.append(args)
        )

        # 过滤串命中候选 Press_G1，但用户未 Enter/Tab/下拉选中。
        edit.setText("ecu_b")
        assert combo.current_target() == old_target
        assert dialog.assignments() == before_assignments
        qtbot.mouseClick(dialog._confirm, Qt.MouseButton.LeftButton)
        qapp.processEvents()

        assert dialog.result() == QDialog.DialogCode.Accepted
        assert searches == []
        assert combo.currentIndex() == before_index
        assert combo.current_target() == old_target, "未提交过滤串不得成为绑定"
        assert edit.text() == combo.itemText(before_index)
        assert dialog.assignments() == before_assignments
        assert dialog._user_set == before_user_set
        assert commits.count() == 0

    def test_empty_text_confirm_click_echoes_previous_candidate(
        self, dialog, qtbot, qapp, monkeypatch
    ):
        """S-7：清空文本直接确认 = 丢弃未提交输入，回显旧候选、不改绑定。"""
        dialog.show()
        qapp.processEvents()
        row, orig, combo = self._press_combo(dialog)
        edit = combo.lineEdit()
        before_index = combo.currentIndex()
        old_target = combo.current_target()
        before_item = combo.itemText(before_index)
        before_assignments = dialog.assignments()
        before_user_set = set(dialog._user_set)
        commits = QSignalSpy(combo.targetChanged)
        searches = []
        monkeypatch.setattr(
            dialog, "_exec_menu", lambda *args: searches.append(args)
        )

        edit.setText("")
        qtbot.mouseClick(dialog._confirm, Qt.MouseButton.LeftButton)
        qapp.processEvents()

        assert dialog.result() == QDialog.DialogCode.Accepted
        assert searches == []
        assert combo.currentIndex() == before_index
        assert combo.current_target() == old_target
        assert edit.text() == before_item
        assert edit.text() == combo.itemText(combo.currentIndex())
        assert dialog.assignments() == before_assignments
        assert dialog._user_set == before_user_set
        assert commits.count() == 0

    @pytest.mark.parametrize("via", ["commit_text", "enter"])
    def test_empty_text_commit_selects_index0_placeholder_regression(
        self, dialog, qtbot, qapp, via
    ):
        """S-7：同一空串按 Enter/_commit_text 提交 = 选 index0 占位（不是回显旧候选）。"""
        dialog.show()
        qapp.processEvents()
        row, orig, combo = self._press_combo(dialog)
        edit = combo.lineEdit()
        before_assignments = dialog.assignments()
        before_user_set = set(dialog._user_set)
        commits = QSignalSpy(combo.targetChanged)

        edit.setFocus()
        edit.setText("")
        if via == "commit_text":
            combo._commit_text()
        else:
            qtbot.keyClick(edit, Qt.Key.Key_Return)
        qapp.processEvents()

        assert combo.count() > 0
        assert combo.currentIndex() == 0, "空串提交按占位 index0"
        assert combo.current_target() == ""
        assert combo.itemText(0) == edit.text()
        assert dialog.assignments()[orig] == ""
        assert dialog.assignments() != before_assignments
        assert dialog._user_set != before_user_set
        assert commits.count() == 1

    def test_confirm_click_after_tab_committed_selection_accepts_consistent(
        self, dialog, qtbot, qapp
    ):
        """回归：Tab 提交后真实点击确认——Accepted、回显与 assignments 一致、无残留。"""
        dialog.show()
        qapp.processEvents()
        row, orig, combo = self._press_combo(dialog)
        edit = combo.lineEdit()
        edit.setFocus()
        edit.setText("ecu_b")
        qtbot.keyClick(edit, Qt.Key.Key_Tab)
        qapp.processEvents()
        assert combo.current_target() == "Press_G1", "Tab 匹配必须提交第一候选"
        assert edit.text() == combo.itemText(combo.currentIndex())
        assert dialog.assignments()[orig] == "Press_G1"
        assert dialog._user_set, "提交候选选择仍走原 _on_changed 标记用户指定"

        qtbot.mouseClick(dialog._confirm, Qt.MouseButton.LeftButton)
        qapp.processEvents()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert dialog.assignments()[orig] == "Press_G1"
        for index, row_combo in enumerate(dialog._combos):
            assert row_combo.lineEdit().text() == row_combo.itemText(
                row_combo.currentIndex()
            )
            assert (
                dialog.assignments()[dialog._original_index[index]]
                == row_combo.current_target()
            )


class TestRowsAndSummary:
    def test_rows_follow_sorted_order(self, dialog):
        assert dialog._table.rowCount() == 4
        labels = [
            dialog._table.item(row, 0).text() for row in range(4)
        ]
        assert labels == ["Ghost", "Brake", "Press", "Speed"]

    def test_template_labels_never_show_internal_name(self, dialog):
        labels = [
            dialog._table.item(row, 0).text() for row in range(4)
        ]
        assert all("_G" not in text for text in labels)

    def test_summary_counts(self, dialog):
        text = dialog._chips.text()
        assert "完全匹配 1" in text
        assert "自动重映射 1" in text
        assert "未匹配 1" in text
        assert "降占位 1" in text

    def test_status_texts(self, dialog):
        assert dialog.row_status(0) == "占位"
        assert dialog.row_status(1) == "占位"
        assert dialog.row_status(2) == "重映射"
        assert dialog.row_status(3) == "匹配"

    def test_default_assignments_map_back_to_original_index(self, dialog):
        # 原始索引：0=Speed 1=Press 2=Ghost 3=Brake
        assert dialog.assignments() == {
            0: "Speed", 1: "Press_G0", 2: "", 3: ""
        }

    def test_only_pending_default_on_hides_exact(self, dialog):
        assert dialog._only_pending.isChecked()
        assert not dialog._table.isRowHidden(0)
        assert dialog._table.isRowHidden(3)

    def test_only_pending_off_shows_all(self, dialog):
        dialog._only_pending.setChecked(False)
        assert not dialog._table.isRowHidden(3)


class TestEditing:
    def test_select_target_marks_user_specified(self, dialog):
        assert dialog.set_row_target(2, "Press_G1")
        assert dialog.assignments()[1] == "Press_G1"
        assert dialog.row_status(2) == "用户指定"
        assert dialog.confirm_enabled()

    def test_invalid_target_rejected(self, dialog):
        assert not dialog.set_row_target(2, "NotExist")
        assert dialog.assignments()[1] == "Press_G0"

    def test_set_placeholder(self, dialog):
        assert dialog.set_row_target(2, "")
        assert dialog.assignments()[1] == ""
        assert dialog.row_status(2) == "占位"

    def test_conflict_disables_confirm_and_blocks_until_resolved(self, dialog):
        # 两行争用 Press_G1（模板名不同 → 冲突）
        dialog.set_row_target(2, "Press_G1")
        dialog.set_row_target(0, "Press_G1")
        assert dialog.row_status(2) == "冲突"
        assert dialog.row_status(0) == "冲突"
        assert not dialog.confirm_enabled()
        # 改开一项后恢复
        dialog.set_row_target(0, "")
        assert dialog.confirm_enabled()
        assert dialog.row_status(2) == "用户指定"

    def test_accept_all_does_not_override_user_specified(self, dialog):
        """C4-4：用户手改后，后续批量操作不得覆盖。"""
        dialog.set_row_target(2, "Press_G1")
        dialog.accept_all()
        assert dialog.assignments()[1] == "Press_G1"
        assert dialog.row_status(2) == "用户指定"

    def test_accept_confident_does_not_override_user_specified(self, dialog):
        dialog.set_row_target(2, "Press_G1")
        dialog.accept_confident(0.8)
        assert dialog.assignments()[1] == "Press_G1"
        assert dialog.row_status(2) == "用户指定"



class TestGroupFollow:
    def _dialog(self, qtbot):
        loader = LabelLoader(
            {
                name: _meta(bare)
                for name, bare in (
                    ("Press_G0", "Press"), ("Press_G1", "Press"),
                    ("Speed_G0", "Speed"), ("Speed_G1", "Speed"),
                )
            },
            {
                "Press_G0": {"device": "Dev1", "ecu": "ECU_A", "group": "100ms"},
                "Press_G1": {"device": "Dev2", "ecu": "ECU_B", "group": "10ms"},
                "Speed_G0": {"device": "Dev1", "ecu": "ECU_A", "group": "100ms"},
                "Speed_G1": {"device": "Dev2", "ecu": "ECU_B", "group": "10ms"},
            },
        )
        base = {"group_ref": "g0", "candidates": [
            ProposalCandidate("Press_G0", {"device": "Dev1", "ecu": "ECU_A", "group": "100ms"}),
            ProposalCandidate("Press_G1", {"device": "Dev2", "ecu": "ECU_B", "group": "10ms"}),
        ]}
        proposals = [
            CurveProposal(
                template_name="Press_G0", status=STATUS_REMAPPED,
                target="Press_G0", confidence=0.9, basis="Jaccard",
                **base,
            ),
            CurveProposal(
                template_name="Speed_G1", status=STATUS_UNMATCHED, target="",
                group_ref="g0", candidates=[
                    ProposalCandidate("Speed_G0", {"device": "Dev1", "ecu": "ECU_A", "group": "100ms"}),
                    ProposalCandidate("Speed_G1", {"device": "Dev2", "ecu": "ECU_B", "group": "10ms"}),
                ],
            ),
        ]
        dlg = IdentityConfirmDialog(proposals, template_name="组跟随", loader=loader)
        qtbot.addWidget(dlg)
        return dlg

    def test_change_follows_same_template_group(self, qtbot):
        dlg = self._dialog(qtbot)
        try:
            # 排序后 row0=未匹配 Speed，row1=已重映射 Press
            assert dlg.set_row_target(1, "Press_G1")
            # Speed 跟随到与 Press_G1 相同的当前组（Dev2 / ECU_B）
            assert dlg.assignments() == {0: "Press_G1", 1: "Speed_G1"}
        finally:
            dlg.deleteLater()

    def test_group_follow_can_be_disabled(self, qtbot):
        dlg = self._dialog(qtbot)
        try:
            dlg._follow_group.setChecked(False)
            assert dlg.set_row_target(1, "Press_G1")
            assert dlg.assignments() == {0: "Press_G1", 1: ""}
        finally:
            dlg.deleteLater()

    def test_group_follow_skips_user_specified_sibling(self, qtbot):
        dlg = self._dialog(qtbot)
        try:
            assert dlg.set_row_target(0, "Speed_G0")
            assert dlg.set_row_target(1, "Press_G1")
            # row0 已是用户指定，不得被组跟随覆盖
            assert dlg.assignments() == {0: "Press_G1", 1: "Speed_G0"}
        finally:
            dlg.deleteLater()


class TestCandidateLabels:
    def test_recommended_starred_and_scored(self, dialog):
        combo = dialog._combos[2]
        labels = [combo.itemText(i) for i in range(combo.count())]
        assert labels[1].startswith("★ ")
        assert "0.83" in labels[1]
        assert "0.61" in labels[2]
        assert all("_G" not in text for text in labels[1:])

    def test_input_filters_candidates_with_and_tokens(self, dialog):
        combo = dialog._combos[2]
        line = combo.lineEdit()
        line.setText("ecu_b")
        combo._commit_text()
        assert combo.current_target() == "Press_G1"
        line.setText("ecu_b dev2")
        combo._commit_text()
        assert combo.current_target() == "Press_G1"

    def test_no_match_falls_back_to_full_variable_search(
        self, dialog, monkeypatch
    ):
        monkeypatch.setattr(
            dialog, "_exec_menu", lambda menu, _combo: menu.actions()[0]
        )
        combo = dialog._combos[0]  # Ghost 行，候选中没有 Speed
        combo.lineEdit().setText("spe")
        combo._commit_text()
        assert combo.current_target() == "Speed"
        assert dialog.assignments()[2] == "Speed"


class TestLowMatchWarning:
    def test_warning_visible(self, qtbot):
        dlg = IdentityConfirmDialog(
            _proposals(), template_name="T", loader=_loader(),
            low_match_ratio=0.25,
        )
        qtbot.addWidget(dlg)
        texts = [
            label.text() for label in dlg.findChildren(type(dlg._chips))
        ]
        assert any("匹配率仅 25%" in text for text in texts)
        dlg.deleteLater()
