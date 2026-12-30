"""变量数值表：tab 模型、时间锚点、行号与定位。

由 test_table_dialog_tab_mode.py 拆分而来（只搬运，未改任何断言）：
tab 数据模型与快照重建、切换/滚动的时间锚点同步、行号表头宽度、
变量定位器与 locate_time 的落点。
"""

import numpy as np
import pandas as pd
import pytest

from PySide6.QtCore import Qt, QItemSelectionModel
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QMenu,
    QMessageBox,
    QTableView,
)

from tests.fixtures.data_factory import write_mdf
from tests.fixtures.waits import flush_deferred_deletes, settle
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.file_loader_manager import FileLoaderManager
from src.ui.table_dialog import (
    DataTableDialog,
    PandasTableModel,
    _nearest_time_row,
    _state_time_array,
)
from src.ui.widgets.plot_widget import DraggableGraphicsLayoutWidget

from tests.component._tab_mode_shared import FakeCsvLoader


def _row_header_floor(font) -> int:
    """小表（4 位行号）应有的定宽 —— 与 ``_row_header_width`` 同一公式。

    48px 是**下限**，不是结果值：Windows 的默认 UI 字体更宽，同一公式在真机
    实测算出 58px。把 48 写死进断言，测的就不是「宽度够不够」而是「字体像不像
    macOS」了，所以这里按字体现算，另处再断言它不低于 48。
    """
    return max(48, QFontMetrics(font).horizontalAdvance("9" * 4) + 10)


# ---------- T2(纯函数) _nearest_time_row：中点/端点钳制 ----------

def test_nearest_time_row():
    t = np.arange(10, dtype=np.float64)
    assert _nearest_time_row(t, 2.4) == 2
    assert _nearest_time_row(t, 2.6) == 3
    assert _nearest_time_row(t, 5.0) == 5  # 精确命中
    assert _nearest_time_row(t, -5.0) == 0  # 下越界钳到首行
    assert _nearest_time_row(t, 99.0) == 9  # 上越界钳到末行


# ---------- P0 单例回归：closeEvent 清除类级 _instance ----------

def test_close_clears_class_singleton(qapp, app_settings):
    monkey_dlg = DataTableDialog()
    DataTableDialog._instance = monkey_dlg
    monkey_dlg._add_variable_to_table("a", pd.Series([1.0, 2.0, 3.0], name="a"))
    monkey_dlg._saved_scroll_pos = 7
    monkey_dlg.set_skip_close_confirmation(True)

    monkey_dlg.close()

    # 旧写法 self._instance = None 只设实例属性，这里必须看到类属性被清空
    assert DataTableDialog._instance is None
    # 滚动位置是实例状态：关窗不需要（也不应该）去清类属性
    assert DataTableDialog._saved_scroll_pos is None
    monkey_dlg.deleteLater()
    flush_deferred_deletes()  # closeEvent 已 deleteLater，这里让删除真正落地


def test_saved_scroll_pos_is_instance_scoped_and_consumed(qapp, app_settings):
    """P2-8：滚动位置统一走实例属性，且消费一次后立即复位"""
    dlg = DataTableDialog()
    dlg._add_variable_to_table("a", pd.Series([1.0, 2.0, 3.0], name="a"))
    assert DataTableDialog._saved_scroll_pos is None, "类属性只做默认值，不得被写入"

    dlg._saved_scroll_pos = 12
    dlg._add_variable_to_table("b", pd.Series([1.0, 2.0, 3.0], name="b"))
    assert dlg._saved_scroll_pos is None, "消费后必须复位，否则下一个调用方拿到陈旧值"
    settle()

    # 未显式保存位置的调用方不受上一个调用方的残留影响
    dlg._add_variable_to_table("c", pd.Series([1.0, 2.0, 3.0], name="c"))
    assert dlg._saved_scroll_pos is None
    dlg.hide()
    dlg.deleteLater()
    flush_deferred_deletes()


# ---------- T3 + has_table_content：tab 模式判据 ----------

def test_tab_mode_row_header_and_content(tab_dialog, mdf_loader):
    state = tab_dialog._add_variable_to_tab("Press_~1", 0)

    assert state is not None
    assert tab_dialog._tab_mode is True
    assert tab_dialog._df.empty, "tab 模式下 _df 恒空（旧判据据此误判）"
    assert tab_dialog.has_table_content() is True
    # 行号表头：可见 + 定宽（PandasTableModel.headerData 提供 1-based 行号）
    vh = state.view.verticalHeader()
    assert not vh.isHidden()
    floor = _row_header_floor(state.view.font())
    assert vh.minimumWidth() == vh.maximumWidth() == floor


# ---------- P1 重置链：clear_all_columns 快照 + update_data 重建 ----------

def test_clear_all_columns_leaves_snapshots(tab_dialog):
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    tab_dialog._add_variable_to_tab("Press_~1_C1", 1)

    tab_dialog.clear_all_columns()

    assert tab_dialog._tab_vars_snapshot == {0: ["Press_~1"], 1: ["Press_~1_C1"]}
    assert set(tab_dialog._table_vars_snapshot) == {"Press_~1", "Press_~1_C1"}
    # tab 状态整体释放
    assert tab_dialog._tab_mode is False
    assert tab_dialog._group_tabs == {}
    assert tab_dialog._tab_widget.count() == 0
    assert tab_dialog._var_locator.count() == 0
    assert not tab_dialog.has_table_content()


def test_update_data_mdf_to_csv_resets_tabs(tab_dialog, monkeypatch):
    """问题②核心回归：MDF tab 表拖入 CSV 重载后不得残留旧 tab。"""
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    tab_dialog.clear_all_columns()  # file_loader_manager 的真实调用顺序

    called = {}

    def _info(parent, title, text, *a, **k):
        called["text"] = text

    monkeypatch.setattr(
        "src.ui.table_dialog.QMessageBox.information", staticmethod(_info)
    )
    # 新 CSV 里没有旧变量 → removed 提示 + 空表自动关闭
    tab_dialog.update_data(FakeCsvLoader(pd.DataFrame({" unrelated": [1, 2, 3] })))

    assert tab_dialog._tab_mode is False
    assert tab_dialog._group_tabs == {}
    assert "Press_~1" in called.get("text", "")
    assert not tab_dialog.has_table_content()
    assert tab_dialog.isVisible() is False, "空表应自动关闭"


def test_update_data_rebuilds_matching_columns(tab_dialog):
    """快照中的变量在新数据里同名存在 → 单表重建并继续显示。"""
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    tab_dialog.clear_all_columns()

    df = pd.DataFrame({"Press_~1": [1.0, 2.0, 3.0], "z": [4.0, 5.0, 6.0]})
    tab_dialog.update_data(FakeCsvLoader(df))

    assert tab_dialog._tab_mode is False
    assert tab_dialog.get_column_names() == ["Press_~1"]
    assert tab_dialog.has_table_content()
    assert tab_dialog.model is not None


class SwappedGroupLoader:
    """代理 loader，只把 get_var_group_index 的 group 归属按 mapping 改写。

    用于模拟“换了一个 MDF，同名通道落在另一个 channel group”——此时旧
    快照里的 group 索引在新文件里语义已变，重建必须按名反查。
    """

    def __init__(self, inner, mapping):
        self.__dict__["_inner"] = inner
        self.__dict__["_mapping"] = mapping

    def __getattr__(self, item):
        return getattr(self._inner, item)

    def get_var_group_index(self, display_name):
        return self._mapping.get(
            self._inner.get_var_group_index(display_name),
            self._inner.get_var_group_index(display_name),
        )


# ---------- 审查回归 R1（P0）：重建后自关闭不得让调用方解引用 None ----------

def test_refresh_table_dialog_survives_self_close(qapp, app_settings, monkeypatch):
    """变量数值表开着 → 重载一个变量名完全不重叠的文件。

    update_data 会因表空自行 close()，closeEvent 经类名把 _instance 置
    None；旧版调用方继续解引用 DataTableDialog._instance → AttributeError
    中断 _post_load_actions 后续步骤。走真实调用链 FileLoaderManager。
    """
    monkeypatch.setattr(
        "src.ui.table_dialog.QMessageBox.information", staticmethod(lambda *a, **k: None)
    )
    dlg = DataTableDialog()
    monkeypatch.setattr(DataTableDialog, "_instance", None)
    DataTableDialog._instance = dlg
    dlg._add_variable_to_table("a", pd.Series([1.0, 2.0, 3.0], name="a"))
    dlg.show()
    settle()
    assert DataTableDialog._instance is dlg

    # file_loader_manager 的真实顺序：_release_old_data 先快照再清空
    dlg.clear_all_columns()
    mgr = FileLoaderManager.__new__(FileLoaderManager)  # 不跑 __init__
    mgr._refresh_table_dialog(FakeCsvLoader(pd.DataFrame({"other": [1, 2, 3]})))

    assert DataTableDialog._instance is None, "表空应已自关"
    assert dlg.isVisible() is False
    assert not dlg.has_table_content()
    dlg.deleteLater()
    flush_deferred_deletes()


# ---------- 审查回归 R2（P1）：group 归属以变量名为准 ----------

def test_add_variable_to_tab_regroups_by_name(tab_dialog, mdf_loader, monkeypatch):
    """传错的 group_index 必须按名归位，不得塞进别人组的时间轴。"""
    warns = []
    monkeypatch.setattr(
        "src.ui.table_dialog.logger.warning",
        lambda msg, *a, **k: warns.append(msg % a if a else msg),
    )

    # Press_~1_C1 实属 G1（6 点 @0.2s），却请求加入 G0（12 点 @0.1s）
    state = tab_dialog._add_variable_to_tab("Press_~1_C1", 0)

    assert state is not None
    assert set(tab_dialog._group_tabs) == {1}, "tab 必须按名归位到 G1"
    assert len(state.df) == len(mdf_loader.get_series("Press_~1_C1")), "不得被 G0 时轴裁剪/填充"
    assert any("按名归位" in w for w in warns), "应留下告警"


def test_update_data_follows_new_file_group(tab_dialog, mdf_loader, monkeypatch):
    """换文件后重建不得沿用旧 group 索引（快照键）。"""
    tab_dialog._add_variable_to_tab("Press_~1_C1", 1)
    tab_dialog.clear_all_columns()
    assert tab_dialog._tab_vars_snapshot == {1: ["Press_~1_C1"]}, "快照基于旧文件"

    swapped = SwappedGroupLoader(mdf_loader, {1: 0})
    tab_dialog._resolve_loader = lambda: swapped
    tab_dialog.update_data(swapped)

    assert set(tab_dialog._group_tabs) == {0}, "新文件里 Press_~1_C1 属 G0"
    state = tab_dialog._group_tabs[0]
    assert len(state.df) == len(mdf_loader.get_group_time_array(0)) == 12
    assert "Press_~1_C1" in state.df.columns


# ---------- 审查回归 R5（P2）：空 group 的 0 行 tab 不算内容 ----------

def test_empty_group_tab_is_not_content(qapp, app_settings, tmp_path, monkeypatch):
    monkeypatch.setattr(DataTableDialog, "_instance", None)
    path = write_mdf(
        tmp_path / "empty_grp.mf4",
        version="4.10",
        n=12,
        with_single_shot_group=True,
        with_empty_group=True,
    )
    loader = MDFLazyLoader(str(path))
    dlg = DataTableDialog()
    dlg._resolve_loader = lambda: loader

    gi = loader.get_var_group_index("EmptyCh")
    state = dlg._add_variable_to_tab("EmptyCh", gi)

    assert state is not None and len(state.df) == 0, "空组 tab 0 行"
    assert dlg.has_table_content() is False, "0 行空 tab 不得误判为“有内容”"
    loader.close()
    dlg.deleteLater()
    flush_deferred_deletes()


# ---------- T4 变量定位器 ----------

def test_var_locator_items_and_activate(tab_dialog):
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    state1 = tab_dialog._add_variable_to_tab("Press_~1_C1", 1)

    combo = tab_dialog._var_locator
    assert combo.count() == 2, "time 列不得入条目"
    datas = {combo.itemData(i) for i in range(combo.count())}
    assert datas == {("Press_~1", 0), ("Press_~1_C1", 1)}
    texts = " | ".join(combo.itemText(i) for i in range(combo.count()))
    assert "[bar]" in texts and "[degC]" in texts  # 单位展示
    # 子串过滤必须 MatchContains（默认 MatchStartsWith 只能前缀匹配）
    assert combo.completer().filterMode() == Qt.MatchFlag.MatchContains

    # 选中 G1 条目：仅切 tab + 定位，不新增变量
    idx = next(i for i in range(combo.count()) if combo.itemData(i)[0] == "Press_~1_C1")
    combo.lineEdit().setText("Press_~1_C1")
    tab_dialog._on_var_locator_activated(idx)

    assert tab_dialog._tab_widget.currentIndex() == state1.widget_index
    assert combo.lineEdit().text() == ""
    assert combo.count() == 2, "定位不得向表里添加变量"


# ---------- T2 时间锚点同步 ----------

def test_tab_switch_syncs_time_anchor(tab_dialog):
    state0 = tab_dialog._add_variable_to_tab("Press_~1", 0)
    state1 = tab_dialog._add_variable_to_tab("Press_~1_C1", 1)
    # 新 tab 会自动切页（已在 state1）：先切回 G0 模拟用户视角，
    # 否则 setCurrentIndex(state1) 不触发 currentChanged
    tab_dialog._tab_widget.setCurrentIndex(state0.widget_index)

    # 模拟用户在 G0（0.1s 步长）滚到第 6 行 → 锚点 0.6s
    tab_dialog._update_time_anchor(state0, 6)
    assert tab_dialog._current_time_anchor == pytest.approx(0.6)

    calls = []
    state1.view.scrollTo = lambda idx, hint: calls.append((idx.row(), hint))
    tab_dialog._tab_widget.setCurrentIndex(state1.widget_index)

    # G1 是 0.2s 步长：0.6s → 第 3 行（行号相同反而错）
    assert calls and calls[-1] == (
        3,
        QAbstractItemView.ScrollHint.PositionAtTop,
    )


def test_tab_switch_out_of_range_does_not_jump(tab_dialog):
    """锚点超出目标表时间轴覆盖 → 不跳端点（旧实现钳到末行，用户视角
    即“莫名跳到表末尾”），保持该表历史位置且锚点不动。"""
    state0 = tab_dialog._add_variable_to_tab("Press_~1", 0)
    state1 = tab_dialog._add_variable_to_tab("Press_~1_C1", 1)
    # 让当前页回到 G0，保证切到 G1 能触发 currentChanged
    tab_dialog._tab_widget.setCurrentIndex(state0.widget_index)

    tab_dialog._current_time_anchor = 100.0  # 超出 G1 [0, 1.0]s
    calls = []
    state1.view.scrollTo = lambda idx, hint: calls.append((idx.row(), hint))
    tab_dialog._tab_widget.setCurrentIndex(state1.widget_index)

    assert calls == [], "越界不得 scrollTo 到端点"
    assert tab_dialog._current_time_anchor == 100.0, "锚点不得被回写"


def test_locate_time(tab_dialog):
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    state1 = tab_dialog._add_variable_to_tab("Press_~1_C1", 1)

    assert tab_dialog.locate_time(999, 0.0) is False, "未知 group 返回 False"
    assert tab_dialog.locate_time(1, 0.9) is True

    settle()
    sm = state1.view.selectionModel()
    rows = {idx.row() for idx in sm.selectedIndexes()}
    assert rows == {5}, "0.9s 在 G1(0.2s 步长) 上最近行为末行 5"
    assert tab_dialog._current_time_anchor == pytest.approx(0.9)
    assert tab_dialog._tab_widget.currentIndex() == state1.widget_index


# ---------- T0 右键/复制守卫 ----------

def test_tab_selection_analysis_and_copy(tab_dialog):
    state = tab_dialog._add_variable_to_tab("Press_~1", 0)
    sm = state.view.selectionModel()
    sm.select(
        state.model.index(0, 1), QItemSelectionModel.SelectionFlag.ClearAndSelect
    )
    sm.select(state.model.index(1, 1), QItemSelectionModel.SelectionFlag.Select)
    sm.select(state.model.index(2, 1), QItemSelectionModel.SelectionFlag.Select)

    analysis = tab_dialog._analyze_selection(state.view)

    assert analysis is not None
    assert analysis["can_copy"] is True
    assert analysis["df"] is state.df, "tab 分析结果必须自带 df（透传守卫）"
    assert analysis["model"] is state.model

    tab_dialog._copy_selected_to_clipboard(
        analysis["ordered_cols"], analysis["rows_order"], df=analysis["df"]
    )
    lines = QApplication.clipboard().text().splitlines()
    assert lines[0] == "Press_~1"
    assert lines[1] == "bar"  # 单位行
    assert len(lines) == 5  # 头 + 单位 + 3 数据行
    assert float(lines[2]) == pytest.approx(float(state.df["Press_~1"].iloc[0]))


def test_plot_menu_uses_tab_model(tab_dialog):
    """选 time+变量两列：绘图菜单用 tab 自带 model 取列名（旧版用空单表 model 崩溃）"""
    state = tab_dialog._add_variable_to_tab("Press_~1", 0)
    sm = state.view.selectionModel()
    first = True
    for col in (0, 1):
        for row in (0, 1):
            flag = (
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                if first
                else QItemSelectionModel.SelectionFlag.Select
            )
            sm.select(state.model.index(row, col), flag)
            first = False

    analysis = tab_dialog._analyze_selection(state.view)
    assert analysis["plot_enabled"] is True

    menu = QMenu()
    added = tab_dialog._build_plot_menu(menu, analysis)
    assert added is True
    texts = [a.text() for a in menu.actions()]
    assert any("绘制x/y图" in t and "time" in t for t in texts)
    menu.deleteLater()


# ---------- 入口守卫：数据源变更后不得往旧 tab 里加新数据 ----------

def test_ensure_loader_consistent_resets_stale_tabs(tab_dialog):
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    assert tab_dialog._group_tabs

    # 模拟 loader 已被替换（路径/变量数变化），而入口未走过置路径
    tab_dialog._tab_loader_key = ("mdf", "other.mf4", 999)
    tab_dialog._ensure_loader_consistent()

    assert tab_dialog._group_tabs == {}
    assert tab_dialog._tab_mode is False
    # 一致时不误伤：key 与当前 loader 相符则保留 tab
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    tab_dialog._tab_loader_key = tab_dialog._loader_identity(tab_dialog._resolve_loader())
    tab_dialog._ensure_loader_consistent()
    assert len(tab_dialog._group_tabs) == 1


# ---------- jump_to_data 委托链：plot_widget → dlg.locate_time ----------

def test_jump_to_data_delegates_to_locate_time(tab_dialog, mdf_loader):
    """_jump_to_data_mdf_tab 只做反算+查 group，定位全部委托 locate_time。"""
    tab_dialog._add_variable_to_tab("Press_~1", 0)
    tab_dialog._add_variable_to_tab("Press_~1_C1", 1)

    class FakePlot:
        factor = 1.0
        offset = 0.0

    # 不构造重量级 widget，直接非绑定调用；x=0.55s → G1(0.2s 步长) 最近行 3
    DraggableGraphicsLayoutWidget._jump_to_data_mdf_tab(
        FakePlot(), tab_dialog, ["Press_~1_C1"], 0.55, mdf_loader
    )
    settle()

    assert tab_dialog._current_time_anchor == pytest.approx(0.55)
    assert tab_dialog._tab_widget.currentIndex() == tab_dialog._group_tabs[1].widget_index
    sm = tab_dialog._group_tabs[1].view.selectionModel()
    rows = {i.row() for i in sm.selectedIndexes()}
    assert rows == {3}  # t1[3]=0.6 距 0.55 最近

    # factor=0 防护：不得碰锚点
    anchor_before = tab_dialog._current_time_anchor
    FakePlot.factor = 0.0
    DraggableGraphicsLayoutWidget._jump_to_data_mdf_tab(
        FakePlot(), tab_dialog, ["Press_~1"], 1.0, mdf_loader
    )
    assert tab_dialog._current_time_anchor == anchor_before


def test_anchor_ignores_hidden_tab_scroll(shown_tab_dialog):
    dlg = shown_tab_dialog
    state0 = dlg._add_variable_to_tab("Press_~1", 0)
    state1 = dlg._add_variable_to_tab("Press_~1_C1", 1)
    settle()
    # 新 tab 自动切页：当前在 G1，G0 处于隐藏页
    assert dlg._tab_widget.currentIndex() == state1.widget_index

    sb0 = state0.view.verticalScrollBar()
    if sb0.maximum() <= 0:
        pytest.skip("窗口字体/行高导致无滚动范围，本用例环境下无效")

    before = dlg._current_time_anchor
    sb0.setValue(sb0.maximum())  # 隐藏页 G0 滚到末尾
    settle()
    assert dlg._current_time_anchor == before, "隐藏 tab 的滚动不得污染全局锚点"

    # 当前可见 tab 的滚动仍要正常回写（守卫不能一刀切）
    dlg._tab_widget.setCurrentIndex(state0.widget_index)
    settle()
    sb0.setValue(3)
    settle()
    assert dlg._current_time_anchor == pytest.approx(0.3)


def test_scroll_to_column_preserves_vertical(shown_tab_dialog):
    dlg = shown_tab_dialog
    state0 = dlg._add_variable_to_tab("Press_~1", 0)
    settle()

    sb0 = state0.view.verticalScrollBar()
    if sb0.maximum() <= 0:
        pytest.skip("窗口字体/行高导致无滚动范围，本用例环境下无效")
    sb0.setValue(6)
    settle()
    before = sb0.value()

    # 旧实现用 index(0, col)+PositionAtCenter 做水平滚动，垂直被连带
    # 拉到第 0 行居中（实测 12345→0）：定位新变量后时刻丢失跳回 0s
    dlg._scroll_tab_to_column(state0, "Press_~1", blink=False)
    settle()

    assert abs(sb0.value() - before) <= 1, "水平定位列不得改变垂直位置"


def test_tab_switch_out_of_range_keeps_own_position(shown_tab_dialog):
    """越界切换保持目标表历史位置（真实布局，端到端验证 value 层面行为）。"""
    dlg = shown_tab_dialog
    state0 = dlg._add_variable_to_tab("Press_~1", 0)  # G0 时轴 [0, 1.1]s
    state1 = dlg._add_variable_to_tab("Press_~1_C1", 1)  # 新 tab 自动切页 → 当前在 G1
    settle()

    sb0 = state0.view.verticalScrollBar()
    if sb0.maximum() <= 0:
        pytest.skip("窗口字体/行高导致无滚动范围，本用例环境下无效")

    # 用户在 G0 滚到第 4 行后离开 → scroll_pos 链记住 4
    dlg._tab_widget.setCurrentIndex(state0.widget_index)
    settle()
    sb0.setValue(4)
    settle()
    dlg._tab_widget.setCurrentIndex(state1.widget_index)
    settle()

    # 锚点拉到 G0 时间轴覆盖不到的大时刻（模拟长时组里的视线）
    dlg._current_time_anchor = 50.0
    dlg._tab_widget.setCurrentIndex(state0.widget_index)
    settle()

    assert sb0.value() == 4, "越界时 G0 应停在历史位置而非跳端点"
    assert dlg._current_time_anchor == 50.0


# ---------- 审查回归 R3（P1）：新建 tab 就要对齐时间锚点 ----------

def test_new_tab_aligns_anchor_on_creation(shown_tab_dialog):
    """当前 tab 滚到某时刻 → 首次添加另一个 group 的变量→新建 tab 必须
    直接落在同一时刻，而非停在表头（旧版 state 注册晚于 setCurrentIndex，
    _on_tab_switched 反查为 None 直接 return）。
    """
    dlg = shown_tab_dialog
    state0 = dlg._add_variable_to_tab("Press_~1", 0)  # 0.1s 步长
    settle()
    sb0 = state0.view.verticalScrollBar()
    if sb0.maximum() <= 0:
        pytest.skip("窗口字体/行高导致无滚动范围，本用例环境下无效")

    sb0.setValue(4)  # 锚点 0.4s（G1 时轴 [0,1.0] 覆盖得到）
    settle()
    assert dlg._current_time_anchor == pytest.approx(0.4)

    state1 = dlg._add_variable_to_tab("Press_~1_C1", 1)  # 新建 tab（自动切页）
    settle()

    assert dlg._tab_widget.currentIndex() == state1.widget_index
    # 行高/视口高度随平台字体变化，锚点行靠近表尾时 PositionAtTop 会被
    # 滚动范围钳制，首可见行可能是锚点行的上一行；应断言锚点行可见且
    # 列表确实滚动过（旧版 state 注册晚于切页时会停在表头）。
    target_row = _nearest_time_row(_state_time_array(state1), 0.4)
    target_rect = state1.view.visualRect(state1.model.index(target_row, 0))
    assert state1.view.viewport().rect().intersects(target_rect), (
        f"新 tab 应滚到当前锚点行 {target_row} 可见"
    )
    assert state1.view.verticalScrollBar().value() > 0, (
        "新 tab 不得停在表头（旧版注册晚于切页的回归）"
    )


def test_removing_last_var_closes_tab_and_remaps_index(tab_dialog):
    """删到该组无变量列 → 整页移除；后续页的 widget_index 必须重映射。"""
    dlg = tab_dialog
    state0 = dlg._add_variable_to_tab("Press_~1", 0)
    state1 = dlg._add_variable_to_tab("Press_~1_C1", 1)
    assert (state0.widget_index, state1.widget_index) == (0, 1)

    dlg._remove_tab_column(state0, "Press_~1")

    assert dlg._tab_widget.count() == 1
    assert list(dlg._group_tabs) == [1]
    assert state1.widget_index == 0, "页序前移后未重映射 → 反查会拿到别的 state"
    assert dlg._group_state_by_widget_index(0) is state1
    assert dlg._tab_widget.widget(0) is state1.view
    assert dlg.get_column_names() == ["Press_~1_C1"]


def test_removing_final_tab_falls_back_to_single_table_ui(tab_dialog):
    """最后一个 tab 被删空：退回单表 UI，不留一个空标签栏。"""
    dlg = tab_dialog
    state0 = dlg._add_variable_to_tab("Press_~1", 0)

    dlg._remove_tab_column(state0, "Press_~1")

    assert dlg._tab_mode is False and dlg._group_tabs == {}
    assert dlg.has_table_content() is False
    assert not dlg.splitter.isHidden()  # 单表视图重新可见（对话框本身未 show）


def test_clear_all_columns_in_tab_mode(tab_dialog, monkeypatch):
    """tab 模式“清空列表”：旧写法用 self.model（单表模为 None）直接 AttributeError。"""
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    dlg = tab_dialog
    dlg._add_variable_to_tab("Press_~1", 0)

    dlg._clear_all_columns()

    assert dlg._group_tabs == {} and dlg._tab_mode is False
    assert dlg._table_vars_snapshot == [] and dlg._tab_vars_snapshot == {}
    assert dlg.has_table_content() is False


# ---------- R19：删空退回单表时的空态观感 ----------

def test_reset_to_single_table_shows_empty_table_not_blank_panels(tab_dialog):
    """删空最后一个 tab 退回单表：必须是一个空表，而不是左右两块白板。

    进 tab 模式时单表模型被置 None，退回时若不补回空模型，_update_views 会直接
    return → 两个视图都没内容、frozen_view 也得不到隐藏（线上截图里就是两块白板）。
    """
    dlg = tab_dialog
    state = dlg._add_variable_to_tab("Press_~1", 0)

    dlg._remove_tab_column(state, "Press_~1")

    assert dlg.model is not None, "退回单表后必须补回空模型"
    assert dlg.model.columnCount() == 0 and dlg.model.rowCount() == 0
    assert dlg.main_view.model() is dlg.model
    assert dlg.frozen_view.model() is dlg.model
    assert dlg.frozen_view.isHidden(), "无冻结列时 frozen_view 必须隐藏"
    assert not dlg.main_view.isHidden()


def test_reset_to_single_table_keeps_existing_model(tab_dialog):
    """单表原本有内容时退回（_switch_to_group_mode 路径）不得被空模型覆盖。"""
    dlg = tab_dialog
    df = pd.DataFrame({"Press_~1": np.arange(12.0)})
    dlg._df = df
    dlg.model = PandasTableModel(df, dlg.units)
    dlg.main_view.setModel(dlg.model)
    dlg.frozen_view.setModel(dlg.model)

    dlg._reset_tab_mode()

    assert dlg.model is not None
    assert dlg.model.rowCount() == 12, "退回不得抹掉已有单表内容"
    assert dlg.main_view.model() is dlg.model


# ---------- R8：tab 不得钉住 loader 的时间轴缓存 ----------

def test_tab_does_not_pin_loader_time_cache(tab_dialog, mdf_loader):
    """时间轴必须只存于 tab 自己的 df：另存一份缓存数组本体会让 LRU 形同虚设。"""
    dlg = tab_dialog
    t_cached = mdf_loader.get_group_time_array(0)
    state = dlg._add_variable_to_tab("Press_~1", 0)

    assert not hasattr(state, "time_array"), "state 不得另存时间轴副本"
    assert not np.shares_memory(state.df["time"].to_numpy(), t_cached)

    mdf_loader._time_cache.clear()  # 模拟 LRU 逐出该 group

    assert np.array_equal(_state_time_array(state), t_cached)


# ---------- R10：嵌套程序化滚动的锚点抑制 ----------

def test_nested_programmatic_scroll_keeps_anchor_suppression(tab_dialog):
    """守卫必须是深度计数：内层 finally 把 bool 复位会提前解除外层抑制。"""
    dlg = tab_dialog
    dlg._add_variable_to_tab("Press_~1", 0)
    state1 = dlg._add_variable_to_tab("Press_~1_C1", 1)  # 0.2s 步长，当前页

    dlg._tab_sync_depth = 1  # 模拟外层正在程序化滚动
    try:
        dlg._on_tab_switched(1)
        assert dlg._tab_sync_depth == 1, "内层不得把外层抑制清零"
        dlg._update_time_anchor(state1, 3)
        assert dlg._current_time_anchor is None, "抑制期内不得回写锚点"
    finally:
        dlg._tab_sync_depth = 0

    dlg._update_time_anchor(state1, 3)
    assert dlg._current_time_anchor == pytest.approx(0.6)


# ---------- R11：短缺数据补空值，不伪造平线 ----------

def test_align_len_pads_missing_tail_with_empty_values():
    """旧写法用尾值填充，会在数据缺失区间伪造一条平线且长度看起来正常。"""
    f = DataTableDialog._align_len

    out = f(np.array([1.0, 2.0]), 5)
    assert out[0] == 1.0 and out[1] == 2.0
    assert np.isnan(out[2:]).all()

    ints = f(np.array([1, 2], dtype=np.int64), 4)
    assert list(ints[:2]) == [1, 2]
    assert ints[2] is None and ints[3] is None  # 整型无法承载 NaN

    assert list(f(np.array([1.0, 2.0, 3.0]), 2)) == [1.0, 2.0]  # 过长仍截断


def test_short_series_shows_empty_cells(tab_dialog, mdf_loader, monkeypatch):
    """整列变短时表里必须是空格子（模型渲染为 ""），不是重复的末值。"""
    dlg = tab_dialog
    real = mdf_loader.get_series("Press_~1")
    short = real.iloc[: len(real) // 2]
    monkeypatch.setattr(mdf_loader, "get_series", lambda name: short)

    state = dlg._add_variable_to_tab("Press_~1", 0)
    vals = state.df["Press_~1"].to_numpy()

    assert len(vals) == len(real) == 12
    assert not pd.isna(vals[: len(short)]).any()
    assert pd.isna(vals[len(short):]).all()
    assert (
        state.model.data(state.model.index(11, 1), Qt.ItemDataRole.DisplayRole) == ""
    )


# ---------- 定位目标列：jump_to_data / locate_time ----------

def test_jump_to_data_targets_first_var_present_in_table(tab_dialog, mdf_loader, monkeypatch):
    """曲线名全集里被跳过的那个会让 var_names[0] 在表里查不到（旧版 KeyError）。"""
    dlg = tab_dialog
    dlg._add_variable_to_tab("Press_~1_C1", 1)
    calls = []
    monkeypatch.setattr(
        dlg,
        "locate_time",
        lambda gi, t, var_name=None: calls.append((gi, t, var_name)),
    )

    class FakePlot:
        factor = 1.0
        offset = 0.0

    DraggableGraphicsLayoutWidget._jump_to_data_mdf_tab(
        FakePlot(), dlg, ["NoSuchCurve", "Press_~1_C1"], 0.55, mdf_loader
    )
    assert calls == [(1, 0.55, "Press_~1_C1")]

    calls.clear()
    DraggableGraphicsLayoutWidget._jump_to_data_mdf_tab(
        FakePlot(), dlg, ["NoSuchCurve"], 0.55, mdf_loader
    )
    assert calls == [], "没有变量入表时不得盲目跳转"


def test_locate_time_selects_target_variable_column(tab_dialog):
    """locate_time 传入 var_name 时选中该变量列，而非总落在第 0 列 time。"""
    dlg = tab_dialog
    state = dlg._add_variable_to_tab("Press_~1", 0)
    dlg._add_variable_to_tab("State", 0)

    assert dlg.locate_time(0, 0.5, var_name="State") is True
    settle()
    sel = {
        (i.row(), i.column()) for i in state.view.selectionModel().selectedIndexes()
    }
    assert sel == {(5, 2)}

    assert dlg.locate_time(0, 0.5) is True
    settle()
    sel = {
        (i.row(), i.column()) for i in state.view.selectionModel().selectedIndexes()
    }
    assert sel == {(5, 0)}, "未指定变量时回退 time 列"

    assert dlg.locate_time(0, 0.5, var_name="NotInThisTab") is True
    settle()
    sel = {
        (i.row(), i.column()) for i in state.view.selectionModel().selectedIndexes()
    }
    assert sel == {(5, 0)}, "变量不在本 tab 时回退 time 列"


# ---------- R18：行号列宽度跟着行位数走（线上截图发现） ----------

def test_row_header_width_grows_with_row_count(qapp):
    """行号表头右对齐，宽度不足被裁的是高位数字（固定 48px 只容 5 位）。"""
    font = QTableView().font()
    fm = QFontMetrics(font)
    floor = _row_header_floor(font)

    narrow = DataTableDialog._row_header_width(999, font)
    wide = DataTableDialog._row_header_width(1_000_000, font)

    assert narrow == floor, "小表维持下限宽度（4 位数字 + 余量），不得随行数变宽"
    assert floor >= 48
    assert wide > narrow
    # 断言相对关系而非绝对像素：offscreen 与真机字体不同
    assert wide >= fm.horizontalAdvance("999999") + 2, "6 位行号不得被裁切"
    assert DataTableDialog._row_header_width(0, font) == floor, "空表不得算出 0 位"


def test_tab_row_header_width_matches_row_count(tab_dialog):
    """建 tab 时必须按该 group 的行数定宽，而不是写死 48px。"""
    state = tab_dialog._add_variable_to_tab("Press_~1", 0)
    vh = state.view.verticalHeader()
    expect = DataTableDialog._row_header_width(len(state.df), state.view.font())

    assert vh.minimumWidth() == vh.maximumWidth() == expect
    assert vh.width() >= QFontMetrics(state.view.font()).horizontalAdvance(
        str(len(state.df))
    ), "行号文本宽度必须小于列宽"


def test_tab_row_header_widens_for_six_digit_rows(tab_dialog, mdf_loader, monkeypatch):
    """6 位行号的长时程文件：行号列必须自动变宽（旧写法锁 48px 会裁掉高位）。"""
    n = 120_000
    monkeypatch.setattr(
        mdf_loader, "get_group_time_array", lambda gi: np.arange(n) * 0.01
    )
    monkeypatch.setattr(mdf_loader, "get_series", lambda name: pd.Series(np.zeros(n)))

    state = tab_dialog._add_variable_to_tab("Press_~1", 0)
    vh = state.view.verticalHeader()

    assert len(state.df) == n
    assert vh.maximumWidth() > 48, "仍被锁在 48px → 高位数字会被裁"
    assert vh.maximumWidth() >= QFontMetrics(state.view.font()).horizontalAdvance(
        str(n)
    ) + 2


# ---------- R-17 ①：单表双视图 _analyze_selection 接线（纯函数判定见 unit） ----------

def _single_table_dialog_with_frozen_columns():
    dlg = DataTableDialog()
    for name, values in (
        ("a", [1.0, 2.0, 3.0]),
        ("b", [10.0, 20.0, 30.0]),
        ("c", [100.0, 200.0, 300.0]),
    ):
        dlg._add_variable_to_table(
            name, pd.Series(values, name=name, dtype="float64")
        )
    cols = list(dlg._df.columns)
    dlg.freeze_column(cols.index("b"))
    dlg.freeze_column(cols.index("c"))
    dlg.resize(900, 500)
    dlg.show()
    settle()
    return dlg


def _select_cells(view, model, col, rows):
    sm = view.selectionModel()
    for row in rows:
        sm.select(model.index(row, col), QItemSelectionModel.SelectionFlag.Select)


def test_single_table_analyze_selection_puts_frozen_before_main(qapp, app_settings):
    dlg = _single_table_dialog_with_frozen_columns()
    try:
        cols = list(dlg._df.columns)
        frozen_header = dlg.frozen_view.horizontalHeader()
        # 冻结区表头重排：c 排到 b 之前
        frozen_header.moveSection(
            frozen_header.visualIndex(cols.index("c")),
            frozen_header.visualIndex(cols.index("b")),
        )
        settle()
        frozen_visible = [
            dlg._df.columns[frozen_header.logicalIndex(v)]
            for v in range(frozen_header.count())
            if not dlg.frozen_view.isColumnHidden(frozen_header.logicalIndex(v))
        ]
        assert frozen_visible == ["c", "b"], f"冻结区视觉序未按预期重排: {frozen_visible}"

        # 三列同行对齐：冻结列按冻结区视觉序在前，主区列在后
        _select_cells(dlg.frozen_view, dlg.model, cols.index("b"), [0, 1])
        _select_cells(dlg.frozen_view, dlg.model, cols.index("c"), [0, 1])
        _select_cells(dlg.main_view, dlg.model, cols.index("a"), [0, 1])
        analysis = dlg._analyze_selection(dlg.main_view)
        assert analysis is not None
        assert "df" not in analysis and "model" not in analysis
        assert analysis["can_copy"] is True
        assert analysis["ordered_cols"] == [
            cols.index("c"),
            cols.index("b"),
            cols.index("a"),
        ]
        assert analysis["rows_order"] == [0, 1]
        assert analysis["plot_enabled"] is False

        # 两列（冻结 + 主区）：x 取冻结列，y 取主区列
        dlg.frozen_view.selectionModel().clearSelection()
        dlg.main_view.selectionModel().clearSelection()
        _select_cells(dlg.frozen_view, dlg.model, cols.index("c"), [0, 1])
        _select_cells(dlg.main_view, dlg.model, cols.index("a"), [0, 1])
        analysis = dlg._analyze_selection(dlg.main_view)
        assert analysis["ordered_cols"] == [cols.index("c"), cols.index("a")]
        assert (analysis["x_col"], analysis["y_col"]) == (
            cols.index("c"),
            cols.index("a"),
        )
        assert analysis["plot_enabled"] is True
        assert analysis["plot_rows"] == [0, 1]
    finally:
        dlg.hide()
        dlg.deleteLater()
        flush_deferred_deletes()


def test_analyze_selection_none_when_clicked_view_has_no_selection(qapp, app_settings):
    dlg = _single_table_dialog_with_frozen_columns()
    try:
        cols = list(dlg._df.columns)
        _select_cells(dlg.frozen_view, dlg.model, cols.index("b"), [0, 1])
        assert dlg.frozen_view.selectionModel().selectedIndexes()
        assert not dlg.main_view.selectionModel().selectedIndexes()
        # 严守原口径：当前点击视图无选区 → None，即使另一视图有选区
        assert dlg._analyze_selection(dlg.main_view) is None
    finally:
        dlg.hide()
        dlg.deleteLater()
        flush_deferred_deletes()
