"""变量列表 R5：裸名显示 / 来源筛选 / 信息条文本。"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QApplication

from src.ui.variable_list import MyTableWidget, selection_summary


class _Meta:
    def __init__(self, original, unit):
        self.original_name = original
        self.unit = unit
        self.effective_rate_hz = 10.0
        self.sample_count = 2000


class _Loader:
    def __init__(self):
        self._meta = {
            "Press_G0": _Meta("Press", "bar"),
            "Press_G1": _Meta("Press", "degC"),
            "Speed": _Meta("Speed", "km/h"),
        }

    def get_metadata(self, name):
        return self._meta[name]

    def get_source_index(self):
        return {
            "Press_G0": {"device": "Dev1", "ecu": "ECU_A", "group": "10ms"},
            "Press_G1": {"device": "Dev2", "ecu": "ECU_B", "group": "100ms"},
            "Speed": {"device": "Dev1", "ecu": "ECU_A", "group": "10ms"},
        }


def _table(qapp):
    loader = _Loader()
    table = MyTableWidget()
    names = ["Press_G0", "Press_G1", "Speed"]
    units = {name: meta.unit for name, meta in loader._meta.items()}
    table.populate(
        names,
        units,
        {name: 1 for name in names},
        loader=loader,
        source_index=loader.get_source_index(),
    )
    return table, loader, names, units


def test_populate_stores_bare_name_for_display_only(qapp):
    table, _loader, _names, _units = _table(qapp)

    for row in range(table.rowCount()):
        internal = table.item(row, 0).data(Qt.ItemDataRole.UserRole + 1)
        display = table.item(row, 0).data(Qt.ItemDataRole.UserRole + 3)
        if internal.startswith("Press"):
            assert display == "Press"
        else:
            assert display == internal
        # 逻辑键保持不变
        assert table.var_name_at(row) == internal
    tip = table.item(0, 0).toolTip()
    assert "ECU_A" in tip and "Dev1" in tip
    assert "_G" not in tip
    table.deleteLater()


def test_sort_rebuild_keeps_bare_name_and_source_tooltip(qapp):
    """评审 P1-1：排序重建不得回退到内部名 / var_tooltip。"""
    table, _loader, _names, _units = _table(qapp)
    table.sortItems(1, Qt.SortOrder.DescendingOrder)

    for row in range(table.rowCount()):
        internal = table.item(row, 0).data(Qt.ItemDataRole.UserRole + 1)
        display = table.item(row, 0).data(Qt.ItemDataRole.UserRole + 3)
        tip = table.item(row, 0).toolTip()
        if internal.startswith("Press"):
            assert display == "Press"
            assert "ECU_" in tip  # 排序后仍带来源
            assert "_G" not in tip
        else:
            assert display == internal
    table.deleteLater()


def test_name_filter_matches_bare_name_not_internal(qapp):
    table, _loader, _names, units = _table(qapp)

    table.hide_non_matching(["press"], [], units)
    assert table.visible_row_count() == 2

    table.hide_non_matching(["press_g0"], [], units)
    assert table.visible_row_count() == 0, "内部名不应参与搜索"

    table.hide_non_matching(["Press_G0".lower()], [], units)
    assert table.visible_row_count() == 0

    table.show_all_rows()
    assert table.visible_row_count() == 3
    table.deleteLater()


def test_source_filter_combines_with_keywords(qapp):
    table, _loader, _names, units = _table(qapp)

    def dev1(info):
        return (info or {}).get("device") == "Dev1"

    table.hide_non_matching(["press"], [], units, source_filter=dev1)

    visible = [
        name
        for row, name in enumerate(table._row_var_names)
        if not table.isRowHidden(row)
    ]
    assert visible == ["Press_G0"]

    # 无关键词、仅来源条件也必须真正过滤（不能走 show_all_rows 短路）
    table.hide_non_matching([], [], units, source_filter=dev1)
    assert table.visible_row_count() == 2
    table.deleteLater()


class _FakeMenu(QObject):
    """QMenu 替身：exec 直接触发指定文案的 action。

    真实 QMenu.exec 在 offscreen 下会进原生模态循环（会卡死），
    故与图例菜单测试同策略：替换类而不是替换 exec 方法。
    """

    def __init__(self, parent=None):
        super().__init__()
        self._acts = []

    def addAction(self, *args):
        act = args[-1]
        self._acts.append(act)
        return act

    def addSeparator(self):
        return None

    def exec(self, pos=None):
        for act in self._acts:
            if act.text() == "复制变量名":
                act.trigger()
                return act
        return None

    def deleteLater(self):
        pass


def test_copy_variable_name_gives_bare_name(qapp, monkeypatch):
    """R2：左栏右键「复制变量名」必须给裸名（内部名不进剪贴板）。"""
    import src.ui.variable_list as vl

    table, _loader, _names, _units = _table(qapp)
    table.selectRow(0)  # Press_G0

    monkeypatch.setattr(vl, "QMenu", _FakeMenu)
    QApplication.clipboard().setText("SENTINEL")
    rect = table.visualItemRect(table.item(0, 0))
    table._show_context_menu(rect.center())

    assert QApplication.clipboard().text() == "Press"
    table.deleteLater()


def test_selection_summary_single_and_multi(qapp):
    loader = _Loader()
    index = loader.get_source_index()
    units = {name: meta.unit for name, meta in loader._meta.items()}

    line, tooltip = selection_summary(loader, ["Press_G0"], units, index)
    assert line == "ECU_A · Dev1 · 10ms"
    assert tooltip == line

    # 无来源时单选信息条为空：不重复列表里已有的变量名 / 单位
    assert selection_summary(loader, ["Press_G0"], units, {}) == ("", "")

    line, tooltip = selection_summary(
        loader, ["Press_G0", "Speed"], units, index
    )
    assert line == "已选 2 条 · ECU_A×2"
    assert "Press · ECU_A · Dev1 · 10ms · bar" in tooltip
    assert "Speed · ECU_A · Dev1 · 10ms · km/h" in tooltip

    same_unit = {"Press_G0": "bar", "Speed": "bar"}
    line, _ = selection_summary(
        loader, ["Press_G0", "Speed"], same_unit, index
    )
    assert line == "已选 2 条 · ECU_A×2"

    line, _ = selection_summary(
        loader, ["Press_G0", "Press_G1"], units, index
    )
    assert line == "已选 2 条 · ECU_A×1，ECU_B×1"

    # 无来源信息（CSV / Excel）退回单位口径
    line, _ = selection_summary(loader, ["Press_G0", "Speed"], units, {})
    assert line == "已选 2 条 · 单位不一致"

    line, _ = selection_summary(loader, ["Press_G0"], {}, index)
    assert "bar" not in line
