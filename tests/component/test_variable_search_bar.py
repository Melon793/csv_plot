"""变量搜索栏增量标记更新 component 测试（由 tmp/verify_incremental_marks.py 转正）。

覆盖设计文档 v1.3 第 6 节验收标准：
- 查询词变化全量重建 / 键盘与鼠标路径的增量标记差异
- curves_changed 增量幂等 / 过滤外变量无副作用
- reset_session 与 update_data_source（重载场景）
"""

import pytest

from PySide6.QtCore import QObject, Qt, Signal

from src.ui.widgets.variable_search_bar import VariableSearchBar


class FakePlotWidget(QObject):
    """最小 plot_widget 替身：curves 字典 + curves_changed 信号"""

    curves_changed = Signal()

    def __init__(self):
        super().__init__()
        self.curves: dict = {}
        self.units = {}


@pytest.fixture()
def bar(qapp):
    pw = FakePlotWidget()
    var_names = [f"engine_rpm_{i}" for i in range(50)] + ["temp_coolant", "temp_oil"]
    units = {n: "rpm" for n in var_names}
    validity = {n: 1 for n in var_names}
    search_bar = VariableSearchBar(var_names, units, validity, pw)
    yield search_bar, pw
    search_bar.deleteLater()


def _item_names(search_bar):
    return [
        search_bar.candidate_list.item(i).data(Qt.ItemDataRole.UserRole)
        for i in range(search_bar.candidate_list.count())
    ]


def test_full_refresh_on_query(bar):
    """查询词变化 → 全量重建 + 选中第一个未添加项"""
    search_bar, _ = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()  # 直接调，跳过防抖
    assert search_bar.candidate_list.count() == 50
    assert search_bar.candidate_list.currentRow() == 0


def test_incremental_mark_added_keyboard(bar):
    """键盘 Enter 添加 → 增量标记 + 选中后移，列表不重建"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    items_before = [search_bar.candidate_list.item(i)
                    for i in range(search_bar.candidate_list.count())]
    var = _item_names(search_bar)[0]

    pw.curves[var] = object()
    search_bar._last_input_was_mouse = False
    search_bar.mark_added(var)

    items_after = [search_bar.candidate_list.item(i)
                   for i in range(search_bar.candidate_list.count())]
    assert items_before == items_after  # item 对象未重建（同一批实例）
    assert search_bar.candidate_list.count() == 50
    text0 = search_bar.candidate_list.item(0).text()
    assert text0.endswith("(已添加)")
    assert "(rpm)" in text0  # 单位保留在文本中
    assert bool(search_bar.candidate_list.item(0).data(Qt.ItemDataRole.UserRole + 2))
    # 选中移动到下一个未添加项（索引 1）
    assert search_bar.candidate_list.currentRow() == 1


def test_incremental_mark_removed_keyboard(bar):
    """键盘 Enter 移除 → 增量标记，选中停留原项"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    var = _item_names(search_bar)[3]
    pw.curves[var] = object()
    search_bar._last_input_was_mouse = False
    search_bar.mark_added(var)  # 选中会跳到索引 4
    search_bar.candidate_list.setCurrentRow(3)  # 模拟用户回到该项

    del pw.curves[var]
    search_bar._last_input_was_mouse = False
    search_bar.mark_removed(var)

    assert not search_bar.candidate_list.item(3).text().endswith("(已添加)")
    assert search_bar.candidate_list.currentRow() == 3  # 选中停留原项


def test_mouse_path_no_selection_change(bar):
    """鼠标添加 → 滚动条与选中完全不动"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    search_bar.candidate_list.setCurrentRow(10)
    search_bar.candidate_list.scrollToBottom()
    scroll_before = search_bar.candidate_list.verticalScrollBar().value()
    var = _item_names(search_bar)[12]

    pw.curves[var] = object()
    search_bar._last_input_was_mouse = True
    search_bar.mark_added(var)

    assert search_bar.candidate_list.verticalScrollBar().value() == scroll_before
    assert search_bar.candidate_list.currentRow() == 10
    assert bool(search_bar.candidate_list.item(12).data(Qt.ItemDataRole.UserRole + 2))


def test_idempotent_and_curves_changed(bar):
    """curves_changed 增量路径 + 幂等"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    pw.curves["engine_rpm_5"] = object()
    search_bar._on_curves_changed()
    # curves_changed 走增量：标记已更新
    assert bool(search_bar.candidate_list.item(5).data(Qt.ItemDataRole.UserRole + 2))
    snapshot = [search_bar.candidate_list.item(i).text()
                for i in range(search_bar.candidate_list.count())]
    search_bar._on_curves_changed()  # 第二次：应全部 skip
    snapshot2 = [search_bar.candidate_list.item(i).text()
                 for i in range(search_bar.candidate_list.count())]
    assert snapshot == snapshot2  # 幂等：第二次调用无变化


def test_external_var_outside_filter(bar):
    """过滤结果之外的变量被增删 → 列表不受影响"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    pw.curves["temp_coolant"] = object()  # 不在当前过滤结果中
    search_bar._on_curves_changed()
    assert search_bar.candidate_list.count() == 50
    assert all(
        search_bar.candidate_list.item(i).data(Qt.ItemDataRole.UserRole + 2) is False
        for i in range(search_bar.candidate_list.count())
    )


def test_reset_session(bar):
    """reset_session（表格删除/清空）→ 仅样式更新，不跳顶"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    pw.curves["engine_rpm_1"] = object()
    pw.curves["engine_rpm_2"] = object()
    search_bar._on_curves_changed()
    search_bar.candidate_list.setCurrentRow(20)
    search_bar.candidate_list.scrollToBottom()
    scroll_before = search_bar.candidate_list.verticalScrollBar().value()

    pw.curves.clear()
    search_bar.reset_session()

    assert all(
        not search_bar.candidate_list.item(i).data(Qt.ItemDataRole.UserRole + 2)
        for i in range(search_bar.candidate_list.count())
    )
    assert search_bar.candidate_list.currentRow() == 20  # 选中停留原位
    assert search_bar.candidate_list.verticalScrollBar().value() == scroll_before


def test_update_data_source(bar):
    """update_data_source（重载场景）→ 快照替换 + 保留搜索词全量重建"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    assert search_bar.candidate_list.count() == 50

    new_names = [f"new_rpm_{i}" for i in range(10)] + ["new_temp"]
    pw.units = {n: "r/min" for n in new_names}
    search_bar.update_data_source(new_names, pw.units, {n: 1 for n in new_names})

    assert search_bar.search_edit.text() == "rpm"  # 搜索词保留
    assert search_bar.candidate_list.count() == 10
    assert "engine_rpm_0" not in _item_names(search_bar)  # 陈旧变量已消失
    assert "(r/min)" in search_bar.candidate_list.item(0).text()  # 新单位生效
    assert search_bar.candidate_list.currentRow() == 0


def test_update_data_source_takes_new_loader(qapp):
    """换文件后 loader 实例已替换：不刷新就拿旧文件的裸名去匹配新变量。

    新 loader 把同一显示名映射到另一个裸名，旧 loader 的裸名索引对新
    变量完全失效，必须随 update_data_source 一起换掉。
    """

    class _Meta:
        def __init__(self, original):
            self.original_name = original

    class _Loader:
        def __init__(self, mapping):
            self._mapping = mapping

        def get_metadata(self, name):
            return _Meta(self._mapping[name])

        def get_original_name_index(self):
            return dict(self._mapping)

    pw = FakePlotWidget()
    bar = VariableSearchBar(
        ["Press_G0"], {}, {"Press_G0": 1}, pw,
        loader=_Loader({"Press_G0": "Press"}),
    )
    bar.search_edit.setText("press")
    bar._refresh_list()
    assert _item_names(bar) == ["Press_G0"]

    bar.update_data_source(
        ["Press_G0"], {}, {"Press_G0": 1},
        loader=_Loader({"Press_G0": "Torque"}),
    )
    bar.search_edit.setText("press")
    bar._refresh_list()
    assert _item_names(bar) == [], "旧 loader 的裸名不得继续用于匹配"

    bar.search_edit.setText("torque")
    bar._refresh_list()
    assert _item_names(bar) == ["Press_G0"]
    bar.deleteLater()


def test_tabular_loader_search_keeps_legal_group_suffix(qapp):
    """CSV/Excel 的 `_G数字` 是合法列名，搜索不得把它剥掉。"""

    class _CsvLoader:
        LOADER_TYPE = "csv"
        var_names = ["Torque_G1", "Torque_G2", "Speed"]

    pw = FakePlotWidget()
    loader = _CsvLoader()
    bar = VariableSearchBar(
        loader.var_names,
        {},
        {name: 1 for name in loader.var_names},
        pw,
        loader=loader,
    )
    bar.search_edit.setText("_G1")
    bar._refresh_list()
    assert _item_names(bar) == ["Torque_G1"]
    bar.deleteLater()


def test_no_match_and_empty_query(bar):
    """无匹配/空查询 → curves_changed 回退全量刷新无副作用"""
    search_bar, pw = bar
    search_bar.search_edit.setText("zzz_no_match")
    search_bar._refresh_list()
    assert search_bar.candidate_list.count() == 0
    pw.curves["engine_rpm_0"] = object()
    search_bar._on_curves_changed()  # 走 else 全量分支
    assert search_bar.candidate_list.count() == 0
    assert search_bar.candidate_list.currentRow() == -1

    search_bar.search_edit.clear()
    search_bar._refresh_list()
    assert search_bar.candidate_list.count() == 0
    search_bar._on_curves_changed()
    assert search_bar.candidate_list.count() == 0


def test_consecutive_keyboard_adds(bar):
    """连续 Enter 快速添加 5+ 个 → 选中逐项后移，末尾不回绕"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    search_bar.candidate_list.setCurrentRow(46)  # 接近末尾
    for expected_row in (46, 47, 48):
        var = search_bar.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole)
        pw.curves[var] = object()
        search_bar._last_input_was_mouse = False
        search_bar.mark_added(var)
        assert search_bar.candidate_list.currentRow() == expected_row + 1

    # 添加最后一个后无未添加项 → 清除选中（不回绕）
    var = search_bar.candidate_list.currentItem().data(Qt.ItemDataRole.UserRole)
    pw.curves[var] = object()
    search_bar._last_input_was_mouse = False
    search_bar.mark_added(var)
    assert search_bar.candidate_list.currentRow() == -1


def test_wildcard_star_filter(bar):
    """`*` 通配：跨段命中，仍保持候选排序/选中逻辑"""
    search_bar, _ = bar
    search_bar.search_edit.setText("engine_*_5")
    search_bar._refresh_list()
    assert _item_names(search_bar) == ["engine_rpm_5"]
    assert search_bar.candidate_list.currentRow() == 0


def test_wildcard_question_filter(bar):
    """`?` 只匹配一个字符：engine_rpm_?0 → 10/20/30/40"""
    search_bar, _ = bar
    search_bar.search_edit.setText("engine_rpm_?0")
    search_bar._refresh_list()
    assert _item_names(search_bar) == [
        "engine_rpm_10",
        "engine_rpm_20",
        "engine_rpm_30",
        "engine_rpm_40",
    ]


def test_multi_keyword_wildcard_keeps_ranking(bar):
    """多关键词 + 通配：后输入关键词命中的候选仍优先（last_hit_rank）"""
    search_bar, _ = bar
    search_bar.search_edit.setText("engine_* temp")
    search_bar._refresh_list()
    names = _item_names(search_bar)
    assert names[:2] == ["temp_coolant", "temp_oil"]  # 关键词 2 命中 → 排最前
    assert len(names) == 52
    assert all(name.startswith("engine_rpm_") for name in names[2:])


def test_multi_keyword_hit_count_ranks_first(qapp):
    """同时命中多个关键词的变量优先（hit_count_rank 单遍合并后仍生效）"""
    pw = FakePlotWidget()
    # 原始顺序刻意与排序结果相反：若 hit_count_rank 失效，顺序会退回
    # last_hit_rank + original_idx，本用例即转红（防假阳性）
    names = ["temp_only", "engine_rpm_1", "engine_temp_2", "other"]
    search_bar = VariableSearchBar(names, {}, {n: 1 for n in names}, pw)
    try:
        search_bar.search_edit.setText("engine_* temp")
        search_bar._refresh_list()
        assert _item_names(search_bar) == [
            "engine_temp_2",  # 两个关键词都命中
            "temp_only",      # 只命中后一个关键词
            "engine_rpm_1",   # 只命中前一个关键词
        ]
    finally:
        search_bar.deleteLater()


def test_blue_tokens_come_from_theme(bar):
    """focus 边框与候选选中底走 theme token（防止再引入硬编码蓝）"""
    from src.ui import theme

    search_bar, _ = bar
    assert theme.ACCENT in search_bar.search_edit.styleSheet()
    assert theme.TINT_SOFT in search_bar.candidate_list.styleSheet()


def test_refresh_marks_idempotent_no_navigation_and_empty_safe(bar):
    """refresh_marks：仅按实时 curves 刷新样式；幂等，不动选中/滚动，不重建 item。"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    list_widget = search_bar.candidate_list
    items_before = [list_widget.item(i) for i in range(list_widget.count())]
    list_widget.setCurrentRow(20)
    list_widget.scrollToBottom()
    current_before = list_widget.currentRow()
    scroll_before = list_widget.verticalScrollBar().value()
    assert current_before == 20
    search_bar._last_input_was_mouse = False

    added = _item_names(search_bar)[5]
    pw.curves[added] = object()
    search_bar.mark_pending(added)
    search_bar.refresh_marks()
    assert search_bar.is_pending(added) is True, "refresh_marks 只刷样式，不代替 clear/mark_added"
    assert search_bar.candidate_list.item(5).text().endswith(" (已添加)"), "已添加样式优先于读取中"
    assert search_bar.candidate_list.currentRow() == 20, "不得导航/推进到下一未添加项"
    assert search_bar.candidate_list.verticalScrollBar().value() == scroll_before
    assert [
        search_bar.candidate_list.item(i) for i in range(search_bar.candidate_list.count())
    ] == items_before, "不得重建列表"

    snapshot = [
        search_bar.candidate_list.item(i).text()
        for i in range(search_bar.candidate_list.count())
    ]
    search_bar.refresh_marks()
    search_bar.refresh_marks()
    assert search_bar.candidate_list.count() == len(items_before), "幂等，不重复插入/重建"
    assert [
        search_bar.candidate_list.item(i).text()
        for i in range(search_bar.candidate_list.count())
    ] == snapshot
    assert search_bar.candidate_list.currentRow() == current_before
    assert search_bar.candidate_list.verticalScrollBar().value() == scroll_before

    # 键盘 Enter 场景下真正的 mark_added 才推进（旧契约保持不变）
    search_bar.mark_added(added)
    assert search_bar.is_pending(added) is False
    assert search_bar.candidate_list.currentRow() != 20, "键盘 mark_added 仍推进到下一个未添加项"
    list_widget.setCurrentRow(-1)
    search_bar.refresh_marks()
    assert search_bar.candidate_list.currentRow() == -1, "无选中时 refresh_marks 也不自动选首项"

    # 列表为空（空查询/折叠）安全 no-op
    search_bar.search_edit.setText("")
    search_bar._refresh_list()
    assert search_bar.candidate_list.count() == 0
    for _ in range(3):
        search_bar.refresh_marks()
    assert search_bar.candidate_list.count() == 0
    assert search_bar.candidate_list.currentRow() == -1


def test_clear_pending_contract_for_non_pending_name_early_returns(bar, monkeypatch):
    """clear_pending 对未处于 pending 的名字照旧 early-return，不触任何刷新。"""
    search_bar, _pw = bar
    search_bar.search_edit.setText("rpm")
    search_bar._refresh_list()
    calls = []
    original = search_bar._update_existing_marks
    monkeypatch.setattr(
        search_bar, "_update_existing_marks", lambda: calls.append(1) or original()
    )
    search_bar.clear_pending("engine_rpm_0")
    assert calls == []
    current = search_bar.candidate_list.currentRow()
    search_bar.mark_pending("engine_rpm_1")
    assert calls == [1]
    search_bar.clear_pending("engine_rpm_1")
    assert calls == [1, 1]
    search_bar.clear_pending("engine_rpm_1")
    assert calls == [1, 1]
    assert search_bar.candidate_list.currentRow() == current, "clear_pending 也不导航"


def test_refresh_list_stops_active_debounce_timer(bar, qtbot):
    """直接调用 _refresh_list() 时必须停止活跃防抖定时器，防止延迟二次刷新跳行。"""
    search_bar, pw = bar
    search_bar.search_edit.setText("rpm")
    assert search_bar._debounce_timer.isActive() is True
    search_bar._refresh_list()
    assert search_bar._debounce_timer.isActive() is False
    assert search_bar.candidate_list.currentRow() == 0

    # 模拟后台添加在 100ms 窗口内完成：仅更新标记、不得因旧定时器触发而跳到第 1 行
    pw.curves["engine_rpm_0"] = object()
    search_bar.refresh_marks()
    assert search_bar.candidate_list.currentRow() == 0
    qtbot.wait(160)
    assert search_bar.candidate_list.currentRow() == 0
