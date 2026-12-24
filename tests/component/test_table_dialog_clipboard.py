"""P1-M（上轮 P1-11）：剪贴板复制的向量化 TSV 组装。

逐格 ``df.iloc[r, c]`` 标量访问在大表「复制全部」时是百万级调用，GUI
线程冻结分钟级。``_rows_to_tsv_lines`` 改为整块 ``to_numpy(object)`` +
NaN 掩码 + ``str()`` 列表推导。本文件锁住文本语义：NaN → 空串、其余
``str(val)``、列序/行序按传入子矩阵保持。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from PySide6.QtCore import QItemSelectionModel, QPoint
from PySide6.QtWidgets import QMenu

from src.ui.table_dialog import DataTableDialog
from tests.fixtures.waits import flush_deferred_deletes, settle


_COPY_ALL_TEXT = "复制表内所有数据到剪贴板"


class _TriggerCopyAllMenu(QMenu):
    """QMenu 替身：阻止模态 exec，模拟用户点中「复制表内所有数据」。"""

    menus: list[QMenu] = []
    action_texts: list[list[str]] = []

    def __init__(self, parent=None):
        super().__init__(parent)
        _TriggerCopyAllMenu.menus.append(self)

    def exec(self, *args, **kwargs):
        actions = self.actions()
        texts = [a.text() for a in actions]
        _TriggerCopyAllMenu.action_texts.append(texts)
        if _COPY_ALL_TEXT not in texts:
            raise AssertionError(f"菜单缺少「复制表内所有数据」：{texts}")
        actions[texts.index(_COPY_ALL_TEXT)].trigger()
        return None


@pytest.fixture()
def copy_all_menu(monkeypatch):
    _TriggerCopyAllMenu.menus.clear()
    _TriggerCopyAllMenu.action_texts.clear()
    monkeypatch.setattr("src.ui.table_dialog.QMenu", _TriggerCopyAllMenu)
    return _TriggerCopyAllMenu


def _expected_copy_all_text(df, ordered_cols, units):
    """按给定逻辑列序独立拼出「表头/单位/全部数据行」期望文本。"""
    names = [str(df.columns[c]) for c in ordered_cols]
    lines = [
        "\t".join(names),
        "\t".join(units.get(name, "") for name in names),
    ]
    for row in df.iloc[:, list(ordered_cols)].to_numpy(dtype=object):
        lines.append("\t".join("" if pd.isna(v) else str(v) for v in row))
    return "\n".join(lines)


@pytest.fixture()
def fake_clipboard(qapp, monkeypatch):
    """offscreen 下不依赖平台剪贴板：直接截获 setText。"""

    class _Fake:
        def __init__(self):
            self.text = None

        def setText(self, value):
            self.text = value

    fake = _Fake()
    monkeypatch.setattr(
        "src.ui.table_dialog.QApplication.clipboard",
        staticmethod(lambda: fake),
    )
    return fake


class TestRowsToTsvLines:
    def test_nan_becomes_empty_string(self):
        df = pd.DataFrame({"a": [1.5, np.nan], "b": [np.nan, 2.0]})
        assert DataTableDialog._rows_to_tsv_lines(df) == ["1.5\t", "\t2.0"]

    def test_str_semantics_match_scalar_str(self):
        """向量化路径的 str() 必须与逐格 df.iloc 的 str() 一致。"""
        df = pd.DataFrame(
            {
                "int": [1, 2],
                "float": [0.1, 1e20],
                "str": ["x", "含\t制表"],
                "bool": [True, False],
            }
        )
        expected = []
        for r in range(df.shape[0]):
            row = [str(df.iloc[r, c]) for c in range(df.shape[1])]
            expected.append("\t".join(row))
        assert DataTableDialog._rows_to_tsv_lines(df) == expected

    def test_column_and_row_order_follow_input(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        sub = df.iloc[[2, 0], [1, 0]]
        assert DataTableDialog._rows_to_tsv_lines(sub) == ["6\t3", "4\t1"]

    def test_empty_matrix_returns_no_lines(self):
        assert DataTableDialog._rows_to_tsv_lines(pd.DataFrame()) == []
        assert (
            DataTableDialog._rows_to_tsv_lines(pd.DataFrame({"a": []})) == []
        )


class TestCopyPathsUseVectorizedRows:
    def test_copy_selected_tsv_layout(self, fake_clipboard):
        dlg = DataTableDialog()
        try:
            df = pd.DataFrame(
                {"time": [0.0, 0.1, 0.2], "speed": [10.0, np.nan, 30.0]}
            )
            dlg.units = {"time": "s", "speed": "km/h"}
            # 行序倒置 + 只取第 2 列：验证按传入索引组装
            dlg._copy_selected_to_clipboard([1], [2, 0], df=df)
            assert fake_clipboard.text == (
                "speed\nkm/h\n30.0\n10.0"
            )
        finally:
            dlg.deleteLater()

    def test_copy_all_tab_mode_tsv_layout(self, fake_clipboard):
        dlg = DataTableDialog()
        try:
            tab_df = pd.DataFrame(
                {"time": [0.0, 0.1], "flag": [1.0, np.nan]}
            )
            dlg.units = {"time": "s", "flag": "-"}
            # tab 模式：df 非 self._df，按列序直接复制
            dlg._copy_all_to_clipboard(df=tab_df)
            assert fake_clipboard.text == (
                "time\tflag\ns\t-\n0.0\t1.0\n0.1\t"
            )
        finally:
            dlg.deleteLater()


class TestCopyAllFollowsVisualColumnOrder:
    """R8F-P2-26：tab 全表复制必须按所属表头视觉列序（含表头拖动后）。"""

    def test_copy_all_from_real_tab_context_menu_uses_sender_visual_order(
        self, shown_tab_dialog, fake_clipboard, copy_all_menu
    ):
        dlg = shown_tab_dialog
        state = dlg._add_variable_to_tab("Press_~1", 0)
        assert dlg._add_variable_to_tab("State", 0) is state
        # 再开一个 tab：探针要确认用的是 sender 对应的 state，而非第一个 tab。
        other = dlg._add_variable_to_tab("Press_~1_C1", 1)
        settle()
        assert other is not state

        header = state.view.horizontalHeader()
        header.moveSection(header.visualIndex(2), 0)
        other_header = other.view.horizontalHeader()
        other_header.moveSection(other_header.visualIndex(1), 0)
        settle()
        assert list(state.df.columns) == ["time", "Press_~1", "State"]
        assert [header.logicalIndex(v) for v in range(header.count())] == [2, 0, 1]
        assert list(other.df.columns) == ["time", "Press_~1_C1"]
        assert [other_header.logicalIndex(v) for v in range(other_header.count())] == [
            1,
            0,
        ]

        sm = state.view.selectionModel()
        sm.select(
            state.model.index(0, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        assert sm.selectedIndexes(), "有选中才会构建右键菜单"
        # 经真实 sender 走 contextMenuRequested → _show_table_context_menu，
        # 菜单替身按用户意图触发「复制表内所有数据」。
        state.view.customContextMenuRequested.emit(QPoint(4, 4))
        settle()

        assert copy_all_menu.action_texts, "菜单必须实际构建"
        assert _COPY_ALL_TEXT in copy_all_menu.action_texts[-1]
        expected = _expected_copy_all_text(state.df, [2, 0, 1], dlg.units)
        assert fake_clipboard.text == expected
        lines = fake_clipboard.text.splitlines()
        assert lines[0] == "State\ttime\tPress_~1"
        assert lines[1] == "st\t\tbar"
        assert len(lines) == state.df.shape[0] + 2
        values = state.df.to_numpy(dtype=object)
        assert "\t".join(str(v) for v in values[0, [2, 0, 1]]) == lines[2]
        assert "\t".join(str(v) for v in values[-1, [2, 0, 1]]) == lines[-1]

        # 另一个 tab 的视觉列序不同：同一菜单动作必须按它自己的 sender view 取序。
        fake_clipboard.text = "sentinel"
        other_sm = other.view.selectionModel()
        other_sm.select(
            other.model.index(0, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect,
        )
        other.view.customContextMenuRequested.emit(QPoint(4, 4))
        settle()
        assert fake_clipboard.text == _expected_copy_all_text(
            other.df, [1, 0], dlg.units
        )
        assert fake_clipboard.text.splitlines()[0] == "Press_~1_C1\ttime"

    def test_copy_all_legacy_direct_call_without_view_keeps_logical_order(
        self, shown_tab_dialog, fake_clipboard
    ):
        dlg = shown_tab_dialog
        state = dlg._add_variable_to_tab("Press_~1", 0)
        assert dlg._add_variable_to_tab("State", 0) is state
        settle()
        header = state.view.horizontalHeader()
        header.moveSection(header.visualIndex(2), 0)
        assert [header.logicalIndex(v) for v in range(header.count())] == [2, 0, 1]

        # 旧脚本兼容：保留位置参数 df，且无 view 时仍按 df 的逻辑列序。
        dlg._copy_all_to_clipboard(state.df)
        assert fake_clipboard.text == _expected_copy_all_text(
            state.df, [0, 1, 2], dlg.units
        )
        assert fake_clipboard.text.splitlines()[0] == "time\tPress_~1\tState"

    def test_copy_all_tab_visual_order_requires_same_state_df_and_sender_view(
        self, shown_tab_dialog, fake_clipboard
    ):
        dlg = shown_tab_dialog
        state = dlg._add_variable_to_tab("Press_~1", 0)
        assert dlg._add_variable_to_tab("State", 0) is state
        settle()
        header = state.view.horizontalHeader()
        header.moveSection(header.visualIndex(2), 0)
        assert [header.logicalIndex(v) for v in range(header.count())] == [2, 0, 1]

        # view 是 tab 的，但 df 不是该 state 的 df（内容相同也不行）：按逻辑序。
        lookalike = state.df.copy()
        dlg._copy_all_to_clipboard(lookalike, view=state.view)
        assert fake_clipboard.text == _expected_copy_all_text(
            lookalike, [0, 1, 2], dlg.units
        )
        # df 是 tab 的，但发送方不是该 tab 的 view：不套用 tab 表头，仍按逻辑序。
        fake_clipboard.text = "sentinel"
        dlg._copy_all_to_clipboard(state.df, view=dlg.main_view)
        assert fake_clipboard.text == _expected_copy_all_text(
            state.df, [0, 1, 2], dlg.units
        )

    @pytest.mark.parametrize("sender_name", ["main_view", "frozen_view"])
    def test_copy_all_single_table_sender_still_frozen_then_main_visual_order(
        self, qapp, fake_clipboard, copy_all_menu, sender_name
    ):
        dlg = DataTableDialog()
        dlg.resize(900, 500)
        dlg.show()
        try:
            dlg.units = {
                "a": "uA",
                "b": "uB",
                "c": "uC",
                "d": "uD",
                "e": "uE",
            }
            for name, values in (
                ("a", [1.0, 2.0, 3.0]),
                ("b", [10.0, 20.0, 30.0]),
                ("c", [100.0, np.nan, 300.0]),
                ("d", [1000.0, 2000.0, 3000.0]),
                ("e", [10000.0, 20000.0, 30000.0]),
            ):
                dlg._add_variable_to_table(
                    name, pd.Series(values, name=name, dtype="float64")
                )
            dlg.freeze_column(1)  # b
            dlg.freeze_column(list(dlg._df.columns).index("e"))
            main_header = dlg.main_view.horizontalHeader()
            frozen_header = dlg.frozen_view.horizontalHeader()

            def move_before(view, row_header, moving, target):
                columns = list(dlg._df.columns)
                row_header.moveSection(
                    row_header.visualIndex(columns.index(moving)),
                    row_header.visualIndex(columns.index(target)),
                )
                assert not view.isColumnHidden(columns.index(moving))
                assert not view.isColumnHidden(columns.index(target))

            move_before(dlg.main_view, main_header, "d", "a")
            move_before(dlg.frozen_view, frozen_header, "e", "b")
            settle()

            assert list(dlg._df.columns) == ["b", "e", "a", "c", "d"]
            assert dlg.frozen_columns == ["b", "e"]
            main_visible = [
                dlg._df.columns[main_header.logicalIndex(v)]
                for v in range(main_header.count())
                if not dlg.main_view.isColumnHidden(main_header.logicalIndex(v))
            ]
            frozen_visible = [
                dlg._df.columns[frozen_header.logicalIndex(v)]
                for v in range(frozen_header.count())
                if not dlg.frozen_view.isColumnHidden(frozen_header.logicalIndex(v))
            ]
            assert main_visible == ["d", "a", "c"]
            assert frozen_visible == ["e", "b"]

            sender = getattr(dlg, sender_name)
            selected_col = (
                list(dlg._df.columns).index("a")
                if sender is dlg.main_view
                else list(dlg._df.columns).index("b")
            )
            sender.selectionModel().select(
                dlg.model.index(0, selected_col),
                QItemSelectionModel.SelectionFlag.ClearAndSelect,
            )
            assert sender.selectionModel().selectedIndexes()
            sender.customContextMenuRequested.emit(QPoint(4, 4))
            settle()

            ordered = ["e", "b", "d", "a", "c"]
            ordered_cols = [list(dlg._df.columns).index(name) for name in ordered]
            expected = _expected_copy_all_text(dlg._df, ordered_cols, dlg.units)
            assert fake_clipboard.text == expected
            lines = fake_clipboard.text.splitlines()
            assert lines[0] == "e\tb\td\ta\tc"
            assert lines[1] == "uE\tuB\tuD\tuA\tuC"
            assert lines[2] == "10000.0\t10.0\t1000.0\t1.0\t100.0"
            assert lines[3] == "20000.0\t20.0\t2000.0\t2.0\t"  # NaN → 空串
            assert lines[4] == "30000.0\t30.0\t3000.0\t3.0\t300.0"
            assert len(lines) == 5
        finally:
            dlg.hide()
            dlg.deleteLater()
            flush_deferred_deletes()

    def test_copy_all_empty_table_leaves_clipboard_untouched(self, fake_clipboard):
        dlg = DataTableDialog()
        try:
            fake_clipboard.text = "sentinel"
            dlg._copy_all_to_clipboard()
            assert fake_clipboard.text == "sentinel"
            dlg._copy_all_to_clipboard(pd.DataFrame({"a": []}))
            assert fake_clipboard.text == "sentinel"
            dlg._copy_all_to_clipboard(pd.DataFrame(columns=["a", "b"]))
            assert fake_clipboard.text == "sentinel"
            rows_only = pd.DataFrame(index=[0, 1])
            dlg._copy_all_to_clipboard(rows_only)
            assert fake_clipboard.text == "sentinel"
        finally:
            dlg.deleteLater()
