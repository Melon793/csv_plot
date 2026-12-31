"""变量数值表 —— Cluster A 协作类：MDF tab 模式（UI / 切换 / 定位 / 页级菜单）。

R-17④（第 2 批）：从 ``src/ui/table_dialog.py`` 抽离。全部 Qt 控件与 tab 状态
字段仍留在 ``DataTableDialog`` 上，本模块只通过 weakref 持有宿主，跨方法调用
一律走 ``dlg.<method>``；模型重建统一经 ``dlg._build_table_model(...)``，以守护
``src.ui.table_dialog.PandasTableModel`` 的 monkeypatch 口径；logger 复用
``get_logger("ui.table_dialog")`` 单例，守护对 ``src.ui.table_dialog.logger`` 的
monkeypatch。
"""

from __future__ import annotations

import weakref
from collections import Counter
from typing import TYPE_CHECKING
from dataclasses import dataclass

import numpy as np
import pandas as pd

from PySide6.QtCore import (
    Qt,
    QTimer,
    QEventLoop,
    QItemSelectionModel,
    QPoint,
)
from PySide6.QtGui import QFontMetrics, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QAbstractItemView,
    QTableView,
    QMenu,
    QTabWidget,
    QComboBox,
    QCompleter,
    QMessageBox,
    QProgressDialog,
)

from src.core.logger import get_logger
from src.ui.identity_labels import bare_name, source_short_label
from src.ui.tooltip_text import identity_tooltip

logger = get_logger("ui.table_dialog")

if TYPE_CHECKING:  # 仅注解用：避免与宿主模块循环导入
    from src.ui.table_dialog import PandasTableModel


def _delegate_cls():
    """惰性取宿主模块的 ``CustomDelegate``（避免与 table_dialog 循环导入）。"""
    from src.ui.table_dialog import CustomDelegate

    return CustomDelegate


@dataclass
class _GroupTabState:
    """MDF tab 模式下，每个 channel group 对应的 tab 状态。"""

    group_index: int
    view: QTableView
    df: pd.DataFrame
    model: PandasTableModel | None = None
    scroll_pos: int = 0
    widget_index: int = -1  # 在 QTabWidget 中的索引


# 无时间轴时的共用空数组（避免每次判定都新建 ndarray）
_EMPTY_TIME = np.array([], dtype=np.float64)

# 「添加本组其余变量」的两个护栏（集中在模块级，便于按实际文件规模调整）。
# 不弹确认框：右键标签已经是明确的页级意图，弹框只会挡住结果。
# 进度框阈值定在 300 而非“一屏列数”：实测真实文件里 200 列 x 107,001 行整组
# 添加只要 0.25 s，为它弹一个模态框得不偿失——弹框关闭时 Qt 会把窗口叠序交给
# 主窗口，反而把数值表藏到后面（就是用户反馈的现象）。超过 300 列才对应
# 734 列 x 17 万行、要 23 秒的长批量，那时进度条和「取消」才真正有用。
_BULK_ADD_MAX_COLS = 2000
_BULK_ADD_PROGRESS_COLS = 300
# 只卡列数不卡内存，护栏恰好在大文件上失效：1999 列 × 17 万行 ≈ 2.7 GB 照样放行。
# 1200 MB 是「按 float64 上界估算」的内存闸门（17 万行时约对应 880 列），
# 给 model/视图与后续绘图留余量；实测降转换后真实占用约为该估算的一半
_BULK_ADD_MAX_EST_MB = 1200.0


def _nearest_time_row(time_array: np.ndarray, target_time: float) -> int:
    """二分查找 time_array 中与 target_time 最接近的行号。

    tab 切换的时间锚点同步与 jump_to_data 共用同一实现，避免两处取整
    逻辑漂移。端点钳制由调用方处理（空数组返回 0，由调用方先行判空）。
    """
    row = int(np.searchsorted(time_array, target_time, side="left"))
    row = max(0, min(row, len(time_array) - 1))
    if row > 0 and abs(time_array[row - 1] - target_time) < abs(
        time_array[row] - target_time
    ):
        row -= 1
    return row


def _state_time_array(state: _GroupTabState) -> np.ndarray:
    """取 tab 的时间轴：唯一真相是 state.df 的 'time' 列。

    不在 state 上另存一份 loader 缓存数组本体：tab 生命周期等于会话，那份
    引用会把旧 loader 的 _time_cache 钉住不让 LRU 逐出（旧 MDF 文件常驻内存）；
    且 df 行数可能因 _align_len 填充或 update_data 重建而变化，另存一份必然
    与 df 错位。0 行空 tab（cycles_nr=0 的 group）无时间轴，返回空数组，
    调用方自行跳过锚点计算。
    """
    if "time" in state.df.columns and len(state.df) > 0:
        # float64 列的 to_numpy() 是视图而非拷贝（实测 1e7 点×5 次 0.0ms）
        return state.df["time"].to_numpy()
    return _EMPTY_TIME

class TableTabController:
    """MDF tab 模式协作类（Cluster A）。

    以 weakref 持有宿主对话框：宿主被回收后任何访问都抛 ``RuntimeError``。
    """

    def __init__(self, dialog):
        self._dlg_ref = weakref.ref(dialog)

    @property
    def dlg(self):
        dlg = self._dlg_ref()
        if dlg is None:
            raise RuntimeError("DataTableDialog 已回收，TableTabController 不可用")
        return dlg

    def setup_tab_mode_ui(self):
        """创建 tab 模式 UI 组件（变量定位下拉框 + QTabWidget），初始隐藏。"""
        dlg = self.dlg
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # 变量定位下拉框：只列出已添加到表中的变量，选中仅定位不添加。
        # 默认 completer 是前缀匹配（MatchStartsWith），必须改成 MatchContains
        # 才能实现“输入任意子串即过滤”；caseSensitivity 另设，两开关独立。
        dlg._var_locator = QComboBox()
        dlg._var_locator.setEditable(True)
        dlg._var_locator.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        completer = dlg._var_locator.completer()
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        dlg._var_locator.setMaxVisibleItems(15)
        dlg._var_locator.lineEdit().setPlaceholderText("定位变量... (Ctrl+F)")
        dlg._var_locator.setToolTip(
            "列出已添加到变量数值表的变量；输入关键字过滤，回车或点击选中项定位到对应列。"
        )
        dlg._var_locator.activated.connect(dlg._on_var_locator_activated)
        loc_layout = QHBoxLayout()
        loc_layout.setContentsMargins(0, 0, 0, 0)
        loc_layout.addWidget(dlg._var_locator)
        layout.addLayout(loc_layout)

        # Ctrl+F 快捷键
        shortcut = QShortcut(QKeySequence.StandardKey.Find, dlg)
        shortcut.activated.connect(dlg._focus_search)

        # Tab widget
        dlg._tab_widget = QTabWidget()
        dlg._tab_widget.setUsesScrollButtons(True)
        dlg._tab_widget.setTabsClosable(False)
        dlg._tab_widget.setMovable(False)
        dlg._tab_widget.currentChanged.connect(dlg._on_tab_switched)
        # 标签栏右键＝页级操作（批量添加本组变量/关闭标签页）。与表头右键菜单
        # 分工：表头面向“某一列”，标签面向“整页”
        tab_bar = dlg._tab_widget.tabBar()
        tab_bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        tab_bar.customContextMenuRequested.connect(dlg._on_tab_bar_right_click)
        layout.addWidget(dlg._tab_widget)

        # 添加到主布局（在 splitter 之后）
        main_layout = dlg.centralWidget().layout()
        main_layout.addWidget(container)
        container.setVisible(False)
        dlg._tab_container_widget = container

    @staticmethod
    def loader_identity(loader):
        """数据源身份标识：类型+路径+变量数。用于检测 tab 建立后 loader 被替换。"""
        if loader is None:
            return None
        return (
            getattr(loader, "LOADER_TYPE", ""),
            str(getattr(loader, "path", "") or ""),
            len(getattr(loader, "var_names", None) or ()),
        )

    def ensure_loader_consistent(self):
        """数据源已变更但未走过置路径时，在入口处重置 tab 状态。

        正常重载路径由 update_data 负责重置；但存在绕过它的入口
        （如直接拖拽/双击），若不拦截会把新数据的变量往旧数据的 tab 里
        添加（group 索引语义不同，行对齐错乱）。
        """
        dlg = self.dlg
        if not dlg._tab_mode and not dlg._group_tabs:
            return
        loader = dlg._resolve_loader()
        if (
            dlg._tab_loader_key is not None
            and dlg._loader_identity(loader) != dlg._tab_loader_key
        ):
            logger.info("DataTableDialog 检测到数据源变更，重置 tab 状态")
            dlg._reset_tab_mode()

    def switch_to_tab_mode(self):
        """从单表模式切换到 MDF tab 模式。"""
        dlg = self.dlg
        if dlg._tab_mode:
            return
        # 进入 tab 模式前清空单表残留（旧 CSV/Excel 列会以隐藏表形式滞留）
        if not dlg._df.empty:
            dlg._df = pd.DataFrame()
            dlg.model = None
            dlg.frozen_columns = []
            dlg.main_view.setModel(None)
            dlg.frozen_view.setModel(None)
        dlg._tab_mode = True
        loader = dlg._resolve_loader()
        dlg._tab_loader_key = dlg._loader_identity(loader)
        # units 供定位框/复制头行查单位；旧单表分支不会在 tab 模式下刷新它
        if loader is not None and hasattr(loader, "units"):
            dlg.units = loader.units

        # 隐藏单表模式 UI
        dlg.splitter.setVisible(False)

        # 显示 tab 模式 UI
        if dlg._tab_container_widget:
            dlg._tab_container_widget.setVisible(True)

    def focus_search(self):
        """聚焦变量定位下拉框并全选，便于直接输入过滤。"""
        dlg = self.dlg
        if dlg._tab_mode and dlg._var_locator:
            dlg._var_locator.setFocus()
            dlg._var_locator.lineEdit().selectAll()

    def refresh_var_locator_items(self):
        """按表内已添加变量重建定位下拉框条目（只定位，不添加新变量）。"""
        dlg = self.dlg
        combo = dlg._var_locator
        if combo is None:
            return
        text = combo.lineEdit().text()
        combo.clear()
        # 单位表优先用已缓存的 dlg.units：loader.units 是每次重建全量 dict 的
        # property（文件变量上千时），而本函数每加一列就被调一次
        units = dlg.units
        if not units:
            loader = dlg._resolve_loader()
            units = getattr(loader, "units", None) or {} if loader is not None else {}
        loader = dlg._resolve_loader()
        source_index, name_index = dlg._identity_indexes()
        # 同一裸名可能出现在多个 tab（同名兄弟）：此时补来源短标签，
        # 否则下拉里会出现若干条一模一样的条目，用户无从分辨
        bare_counts: Counter = Counter()
        for gi in sorted(dlg._group_tabs.keys()):
            state = dlg._group_tabs[gi]
            for col in state.df.columns:
                if col == "time":
                    continue
                bare_counts[bare_name(col, loader, index=name_index)] += 1
        for gi in sorted(dlg._group_tabs.keys()):
            state = dlg._group_tabs[gi]
            for col in state.df.columns:
                if col == "time":
                    continue
                unit = units.get(col, "")
                unit_text = f" [{unit}]" if unit and unit != "-" else ""
                # 显示名走裸名 + 来源短标签；内部名只留在 itemData 的逻辑键里
                base = bare_name(col, loader, index=name_index)
                label = base
                if bare_counts.get(base, 0) > 1:
                    badge = source_short_label(loader, col, source_index)
                    if badge:
                        label = f"{base} ·{badge}"
                combo.addItem(f"{label}{unit_text}", (col, gi))
                # 弹窗宽度固定，长变量名会右截断；ToolTipRole 随 combo 模型进 completer 弹窗
                combo.setItemData(
                    combo.count() - 1,
                    identity_tooltip(
                        loader, col, unit, source_index, name_index
                    ),
                    Qt.ItemDataRole.ToolTipRole,
                )
        combo.lineEdit().setText(text)

    def on_var_locator_activated(self, index: int):
        """选中定位条目（点选或回车）：切换到对应 tab 并滚动到该列。"""
        dlg = self.dlg
        if index < 0 or dlg._var_locator is None:
            return
        data = dlg._var_locator.itemData(index)
        if not data:
            return
        var_name, group_index = data
        state = dlg._group_tabs.get(group_index)
        if state is None:
            return
        if dlg._tab_widget:
            dlg._tab_widget.setCurrentIndex(state.widget_index)
        dlg._scroll_tab_to_column(state, var_name)
        dlg._var_locator.setCurrentIndex(-1)
        dlg._var_locator.lineEdit().setText("")

    def scroll_tab_to_column(
        self, tab_state: _GroupTabState, var_name: str, blink: bool = True
    ):
        """在指定 tab 中水平滚动到目标列，保持垂直位置不动，可选闪烁高亮。"""
        dlg = self.dlg
        if var_name not in tab_state.df.columns:
            return
        col_idx = tab_state.df.columns.get_loc(var_name)
        if tab_state.model:
            # scrollTo 的 PositionAtCenter 是二维的：若用第 0 行构造 index，
            # 垂直方向也会被拉回 0（实测 value 12345→0），毁掉时间锚点。
            # 改用"当前首可见行 + 半页"的行居中：居中后新 value == 原 value，
            # 垂直零位移。
            # 取首可见行行号，计算视口中间行，构造 index 做 scrollTo
            top_idx = tab_state.view.indexAt(QPoint(0, 0))
            top_row = top_idx.row() if top_idx.isValid() else 0
            page_rows = max(1, tab_state.view.viewport().height() // max(1, tab_state.view.rowHeight(0)))
            center_row = min(top_row + page_rows // 2, tab_state.model.rowCount() - 1)
            qindex = tab_state.model.index(center_row, col_idx)
            tab_state.view.scrollTo(
                qindex, QAbstractItemView.ScrollHint.PositionAtCenter
            )
        if not blink:
            return
        # 闪烁高亮（代际令牌：重置后 tab_state 已释放，过期回调自杀）
        gen = dlg._gen

        def _do_blink():
            if gen == dlg._gen:
                dlg._blink_tab_column(tab_state, var_name)

        dlg._later(100, _do_blink)

    def blink_tab_column(
        self, tab_state: _GroupTabState, var_name: str, pulse: int = 800
    ):
        """在 tab 模式中闪烁高亮指定列。"""
        dlg = self.dlg
        if var_name not in tab_state.df.columns:
            return
        col_idx = tab_state.df.columns.get_loc(var_name)
        if tab_state.model is None:
            return
        delegate = tab_state.view.itemDelegate()
        if isinstance(delegate, _delegate_cls()):
            dlg._blink_step_on(delegate, col_idx, tab_state.view)
            # off 回调需要令牌 + 身份双判，并兜住 RuntimeError：
            # - _reset_tab_mode 会升 _gen，过期回调直接作废；
            # - _remove_tab 不升 _gen（单页关闭），只看令牌会漏掉「整页已被
            #   单独移除」，届时 :2516 的 view.deleteLater() 已把视图销毁；
            # - 对话框整体销毁（关窗/退出）同样只剩 Python 包装器。
            # 单表路径（:1368）早已按这套契约静默收尾，这里是漏网的一处。
            gen = dlg._gen

            def _off(g=gen, d=delegate, c=col_idx, v=tab_state.view, st=tab_state):
                if g != dlg._gen:
                    return
                if dlg._group_tabs.get(st.group_index) is not st:
                    logger.debug("闪烁 off 回调跳过：tab 页已移除")
                    return
                try:
                    dlg._blink_step_off(d, c, v)
                except RuntimeError:
                    logger.debug("闪烁 off 回调跳过：视图已销毁", exc_info=True)

            QTimer.singleShot(pulse, _off)

    def group_state_by_widget_index(self, widget_index: int):
        dlg = self.dlg
        if widget_index < 0:
            return None
        for state in dlg._group_tabs.values():
            if state.widget_index == widget_index:
                return state
        return None

    def group_state_by_view(self, view):
        """按视图反查 tab state（页序变动时 widget_index 会陈旧，view 不会）。"""
        dlg = self.dlg
        for state in dlg._group_tabs.values():
            if state.view is view:
                return state
        return None

    def bind_tab_scroll_sync(self, state: _GroupTabState):
        """监听tab 视图垂直滚动，实时更新全局时间锚点。
    
        Qt6/PySide6 QTableView 默认 ScrollPerPixel，
        verticalScrollBar().value() 返回像素位置而非行号，
        必须用 view.rowAt() 转换为行号后再传给 _update_time_anchor。
        """
        dlg = self.dlg
        gen = dlg._gen
    
        def on_scroll(_pixel: int, st=state, g=gen):
            if g != dlg._gen:
                return  # tab 已重置，过期回调自杀
            # 取首可见行行号：indexAt(QPoint(0,0)) 返回视口左上角处的模型索引
            idx = st.view.indexAt(QPoint(0, 0))
            row = idx.row() if idx.isValid() else 0
            dlg._update_time_anchor(st, row)

        state.view.verticalScrollBar().valueChanged.connect(on_scroll)

    def update_time_anchor(self, state: _GroupTabState, row: int):
        """记录"当前可见首行时刻"作为切 tab 同步锚点。
    
        调用方负责将滚动位置转换为行号（Qt6 ScrollPerPixel 下
        scrollbar value 是像素，需用 indexAt 转换）。
        程序化滚动（guard 生效中）不回写，避免跳变覆盖用户真实视线。
        只认当前可见 tab 的滚动：隐藏 tab 的 valueChanged（hide/show 时
        viewport 尺寸变化引发的范围重算/值钳制微调、残留程序化滚动）会把
        全局锚点污染成其停留位置的时刻（实测：G0 滚到 150s 后切 G1，
        锚点被隐藏 G1 的滚动信号覆写为其末尾时刻 → 切换直接跳末尾）。
        """
        dlg = self.dlg
        if dlg._tab_sync_depth:
            return
        _cur = (
            dlg._group_state_by_widget_index(dlg._tab_widget.currentIndex())
            if dlg._tab_widget is not None
            else None
        )
        if _cur is not state:
            return
        t = _state_time_array(state)
        if len(t) == 0:
            return
        _idx = min(row, len(t) - 1)
        dlg._current_time_anchor = float(t[_idx])

    def on_tab_switched(self, index: int):
        """tab 切换：保存旧 tab 行位置，目标 tab 对齐到当前时间锚点。

        锚点存在且被目标时间轴覆盖时按时间二分映射到目标 tab 的行
        （不同 group 采样率不同，相同的行号不等于相同的时刻）；目标
        时间轴不覆盖锚点（该表没有对应时刻的数据）时恢复其自己上次
        位置、锚点不动——旧实现钳到最近端点，表首/表尾行的大时刻
        在用户视角就是“莫名跳到表末尾”。
        """
        dlg = self.dlg
        if not dlg._tab_mode:
            dlg._prev_tab_index = index
            return
        # 只保存上一个 tab 的位置（全量覆写会把新 tab 当前值误存为其历史位置）
        prev = dlg._group_state_by_widget_index(dlg._prev_tab_index)
        if prev is not None and prev.view is not None:
            prev.scroll_pos = prev.view.verticalScrollBar().value()

        target = dlg._group_state_by_widget_index(index)
        dlg._prev_tab_index = index
        if target is None or target.view is None or target.model is None:
            return

        anchor = dlg._current_time_anchor
        t_target = _state_time_array(target)
        dlg._tab_sync_depth += 1
        try:
            in_range = False
            if anchor is not None and len(t_target) > 0:
                # 用 min/max 而非 t[0]/t[-1] 判覆盖：对单调轴两者等价，
                # 还能兼容 asammdf 跨块拼装出的非单调轴
                in_range = float(t_target.min()) <= anchor <= float(t_target.max())
            if in_range:
                row = _nearest_time_row(t_target, anchor)
                # scrollTo 而非 sb.setValue：后者在尾部 pageStep-1 行被钓制，
                # 且页面首次布局时 max 会抖动
                target.view.scrollTo(
                    target.model.index(row, 0),
                    QAbstractItemView.ScrollHint.PositionAtTop,
                )
            else:
                # 锚点越界（或无锚点）：保持该表自己的历史位置
                target.view.verticalScrollBar().setValue(target.scroll_pos)
        finally:
            dlg._tab_sync_depth -= 1

    def locate_time(
        self, group_index: int, target_time: float, var_name: str | None = None
    ) -> bool:
        """跳转到指定 group 的 tab 并定位到 target_time 最近行（jump_to_data 用）。

        返回是否成功找到目标 tab。先把锚点设为 target_time 并用 guard 拑住
        程序化滚动的回写，避免切换瞬间旧锚点把本次跳转目标覆盖。

        Args:
            var_name: 需要高亮/居中的目标变量列；None 或该变量不在本 tab 时
                回退到 time 列（col 0）。
        """
        dlg = self.dlg
        state = dlg._group_tabs.get(group_index)
        if (
            state is None
            or state.view is None
            or state.model is None
            or len(_state_time_array(state)) == 0
        ):
            return False
        row = _nearest_time_row(_state_time_array(state), target_time)
        dlg._current_time_anchor = float(target_time)
        if dlg._tab_widget:
            dlg._tab_sync_depth += 1
            try:
                dlg._tab_widget.setCurrentIndex(state.widget_index)
            finally:
                dlg._tab_sync_depth -= 1
        # 选中目标变量列而不是总在第 0 列的 time：多变量跳一时能看出落点
        col = 0
        if var_name is not None and var_name in state.df.columns:
            col = int(state.df.columns.get_loc(var_name))
        qindex = state.model.index(row, col)
        gen = dlg._gen

        def _do():
            if gen != dlg._gen or state.model is None:
                return
            dlg._tab_sync_depth += 1
            try:
                state.view.scrollTo(
                    qindex, QAbstractItemView.ScrollHint.PositionAtCenter
                )
                sm = state.view.selectionModel()
                if sm is not None:
                    sm.select(
                        qindex,
                        QItemSelectionModel.SelectionFlag.ClearAndSelect,
                    )
            finally:
                dlg._tab_sync_depth -= 1
                # scroll_pos 统一存像素值（与 _on_tab_switched 一致）
                state.scroll_pos = state.view.verticalScrollBar().value()

        dlg._later(0, _do)
        return True

    def reset_tab_mode(self):
        """退出 tab 模式并完整释放所有 group tab 的视图/模型/数据。

        顺序敏感：先降级 _tab_mode 并摘走 _group_tabs（使信号回调看到一致的
        空态），断开 currentChanged 防止 clear() 触发 index=-1 回灌，升代际
        令牌作废在途 QTimer 闭包，再逐个摘事件过滤器、解绑模型、deleteLater
        视图，最后清空快照。时间轴不在 state 上另存副本（见
        _state_time_array），旧 loader 的 _time_cache 数组本体因此可被 LRU
        正常逐出，不必等整个 tab 关闭。定位下拉框是容器
        复用控件，只清条目不销毁。
        """
        dlg = self.dlg
        if not dlg._tab_mode and not dlg._group_tabs:
            return
        dlg._tab_mode = False
        tabs, dlg._group_tabs = dlg._group_tabs, {}
        dlg._gen += 1
        dlg._current_time_anchor = None
        dlg._prev_tab_index = -1
        dlg._tab_loader_key = None
        if dlg._tab_widget is not None:
            try:
                dlg._tab_widget.currentChanged.disconnect(dlg._on_tab_switched)
            except (RuntimeError, TypeError):
                pass
        for state in tabs.values():
            try:
                state.view.viewport().removeEventFilter(dlg.drop_filter)
            except RuntimeError:
                pass
            state.view.setModel(None)
            state.view.deleteLater()
            state.df = pd.DataFrame()
            state.model = None
            state.scroll_pos = 0
        if dlg._tab_widget is not None:
            dlg._tab_widget.clear()
            dlg._tab_widget.currentChanged.connect(dlg._on_tab_switched)
        if dlg._var_locator is not None:
            dlg._var_locator.clear()
        if dlg._tab_container_widget is not None:
            dlg._tab_container_widget.setVisible(False)
        dlg.splitter.setVisible(True)
        if dlg.model is None:
            # 进 tab 模式时 _switch_to_tab_mode 把单表模型置了 None；删空最后一个
            # tab 退回时若不补一个空模型，_update_views 会直接 return，窗口就是
            # 左右两块白板（frozen_view 也得不到隐藏）
            dlg._df = pd.DataFrame()
            dlg.model = dlg._build_table_model(dlg._df)
            dlg.main_view.setModel(dlg.model)
            dlg.frozen_view.setModel(dlg.model)
            dlg._connect_signals()
        dlg._update_views()

    @staticmethod
    def align_len(values: np.ndarray, n: int) -> np.ndarray:
        """列数据长度对齐时间轴：过长截断、过短补空值、空列填 None。

        MDF 重载/异常数据下 y 长度与 master 时间轴可能不一致，旧写法
        `y[:n]` 只防变长不防变短，赋列时抛 ValueError。

        短缺部分补空值而不是重复尾值：重复尾值会在数据缺失区间伪造出一条
        平线，行数和数值看起来都正常、时刻却全错，用户无从察觉；NaN/None
        在模型里渲染为空单元格（见 PandasTableModel.data 的 notnull 分支）。
        整型/字符串列无法承载 NaN，转 object 列填 None。
        """
        if n <= 0:
            return values[:0]
        if len(values) >= n:
            return values[:n]
        if len(values) == 0:
            return np.full(n, None, dtype=object)
        logger.warning(
            "列数据长度 %d 短于时间轴 %d，尾部 %d 行按空值处理（数据缺失）",
            len(values),
            n,
            n - len(values),
        )
        if values.dtype.kind == "f":
            pad = np.full(n - len(values), np.nan, dtype=values.dtype)
            return np.concatenate([values, pad])
        pad = np.full(n - len(values), None, dtype=object)
        return np.concatenate([values.astype(object), pad])

    @staticmethod
    def row_header_width(n_rows: int, font: QFont) -> int:
        """行号列定宽：按最大行号的位数估算，下限 48px。

        行号表头右对齐，宽度不够时被裁的是左边的**高位**数字：实测 48px 只
        容得下 5 位，100Hz 长时程文件的 6 位行号会显示成“03580”（实为 103580），
        用户无从察觉。不用 ResizeToContents：万行表逐节测量代价大。
        取 "9"×位数而非 str(n_rows)：“9” 是最宽的字形，估计偏保守。
        """
        digits = max(4, len(str(max(1, n_rows))))
        return max(48, QFontMetrics(font).horizontalAdvance("9" * digits) + 10)

    def add_variable_to_tab(
        self,
        var_name: str,
        group_index: int,
        loader=None,
    ) -> _GroupTabState | None:
        """将变量添加到指定 group 的 tab。返回对应的 _GroupTabState。

        由 _add_variable_to_table（MDF 分支）与 update_data 重建路径调用，
        内部自带 _switch_to_tab_mode，保证任何入口下 _tab_mode 与
        _group_tabs 一致（旧版存在“建了 tab 但未切模式→加了看不见”的缝）。

        Args:
            var_name: 变量名
            group_index: 目标 channel group 索引（内部会按名校正）
            loader: 取数用的 loader；缺省回退到 owner 的当前 loader。
                update_data 必须显式下传入参 loader，否则会出现
                “按新 loader 查 group、按旧 loader 取数”的静默串数据。
        """
        dlg = self.dlg
        if loader is None:
            loader = dlg._resolve_loader()
        if loader is None:
            return None
        if not dlg._tab_mode:
            dlg._switch_to_tab_mode()

        # group 归属以变量名为准：调用方（update_data 拿的是旧文件的 group
        # 快照）传入的 group_index 在新数据里语义可能不同，直接沿用会把变量
        # 塞进错误的时间轴——行数以该轴为准做截断/填充，数据看起来正常但时刻
        # 全错，用户无从察觉
        get_gi = getattr(loader, "get_var_group_index", None)
        if callable(get_gi):
            try:
                real_gi = get_gi(var_name)
            except KeyError:
                real_gi = group_index  # 变量不存在，交给下方 get_series 报错
            if real_gi != group_index:
                logger.warning(
                    "变量 '%s' 实属 G%d，却请求加入 G%d tab，已按名归位",
                    var_name,
                    real_gi,
                    group_index,
                )
                group_index = real_gi

        # 获取 group 时间数组
        try:
            time_array = loader.get_group_time_array(group_index)
        except Exception:
            logger.warning("获取 group %d 时间数组失败", group_index, exc_info=True)
            return None

        # 获取变量数据
        try:
            series = loader.get_series(var_name)
        except KeyError:
            logger.warning("变量 '%s' 不存在", var_name)
            return None

        y_data = series.to_numpy()

        if group_index in dlg._group_tabs:
            # 已有 tab，添加列
            state = dlg._group_tabs[group_index]
            if var_name in state.df.columns:
                return state  # 已存在
            state.df[var_name] = dlg._align_len(y_data, len(state.df))
            state.model = dlg._build_table_model(state.df)
            state.view.setModel(state.model)
            # 与新 tab 分支对齐：切到该列所在页。否则向非当前 tab 加列时
            # “加了看不见”，且调用方随后打在隐藏页上的闪烁用户完全看不到
            if dlg._tab_widget is not None:
                dlg._tab_widget.setCurrentIndex(state.widget_index)
            dlg._refresh_var_locator_items()
            return state
        else:
            # 创建新 tab，time 作为首列（列名避开变量命名空间）
            # DataFrame 构造会拷贝一份时间轴（实测 pandas 3.0 不与入参共享内存），
            # 因此 tab 持有的是自己那一份，不会钉住 loader 的 _time_cache
            tab_df = pd.DataFrame({"time": np.asarray(time_array)})
            tab_df[var_name] = dlg._align_len(y_data, len(tab_df))
            tab_model = dlg._build_table_model(tab_df)

            tab_view = QTableView()
            tab_view.setModel(tab_model)
            # 行号列：PandasTableModel.headerData 的 Vertical 分支提供 1-based
            # 行号，打开内建表头即可，不要 ResizeToContents（万行表测量代价大）
            vh = tab_view.verticalHeader()
            vh.setVisible(True)
            # 宽度跟着该 group 的行数走：固定 48px 在 6 位以上行号会裁掉高位
            vh_width = dlg._row_header_width(len(tab_df), tab_view.font())
            vh.setMinimumWidth(vh_width)
            vh.setMaximumWidth(vh_width)
            vh.setDefaultAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            tab_view.setSelectionBehavior(
                QAbstractItemView.SelectionBehavior.SelectItems
            )
            tab_view.horizontalHeader().setSectionsMovable(True)
            tab_view.horizontalHeader().setDragEnabled(True)
            tab_view.horizontalHeader().setDragDropMode(
                QAbstractItemView.DragDropMode.InternalMove
            )
            tab_view.horizontalHeader().setDragDropOverwriteMode(False)
            tab_view.horizontalHeader().setDefaultAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            tab_view.setWordWrap(False)
            tab_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            tab_view.customContextMenuRequested.connect(
                dlg._show_table_context_menu
            )
            # 表头右键菜单与单表模式对齐：删除列/复制变量名/清空列表在 tab
            # 模式下原本无处可用（冻结列不适用，置灰而非静默无效）
            tab_view.horizontalHeader().setContextMenuPolicy(
                Qt.ContextMenuPolicy.CustomContextMenu
            )
            tab_view.horizontalHeader().customContextMenuRequested.connect(
                lambda pos, v=tab_view: dlg._on_header_right_click(pos, v)
            )
            tab_view.setAcceptDrops(True)
            tab_view.viewport().installEventFilter(dlg.drop_filter)

            # 表头字体加粗
            font = tab_view.horizontalHeader().font()
            font.setBold(True)
            tab_view.horizontalHeader().setFont(font)

            # 行高
            fm = QFontMetrics(tab_view.font())
            safe_height = int(fm.height() * 1.6)
            tab_view.verticalHeader().setDefaultSectionSize(safe_height)

            # 委托
            delegate = _delegate_cls()(tab_view)
            delegate.highlighted_rows = set()
            tab_view.setItemDelegate(delegate)

            # 添加到 tab widget
            if dlg._tab_widget is None:
                return None
            widget_index = dlg._tab_widget.addTab(tab_view, f"G{group_index}")
            # 设置 tooltip
            try:
                label = loader.get_group_label(group_index)
                dlg._tab_widget.setTabToolTip(widget_index, label)
            except Exception:
                dlg._tab_widget.setTabToolTip(widget_index, f"Group {group_index}")

            state = _GroupTabState(
                group_index=group_index,
                view=tab_view,
                df=tab_df,
                model=tab_model,
                widget_index=widget_index,
            )
            # 注册与滚动监听必须先于切页：setCurrentIndex 同步触发
            # _on_tab_switched，而它第一步就按 widget_index 反查 state，
            # 查不到直接 return → 新建 tab 停在第 0 行、时间锚点同步失效
            # （_bind 前置也安全：程序化滚动仍被 _tab_sync_depth 拑住）
            dlg._group_tabs[group_index] = state
            dlg._bind_tab_scroll_sync(state)
            dlg._refresh_var_locator_items()
            # 新 tab 自动切换为当前页（旧版不切页：双击新 group 变量时
            # 闪烁打在隐藏页，用户视角“加了看不见”）
            dlg._tab_widget.setCurrentIndex(widget_index)
            return state

    def remove_tab_column(self, state: _GroupTabState, var_name: str):
        """tab 模式删除一列；该组已无变量列时整页移除。"""
        dlg = self.dlg
        if var_name == "time" or var_name not in state.df.columns:
            return
        state.df.drop(columns=[var_name], inplace=True)
        if any(c != "time" for c in state.df.columns):
            # setModel 只换模型不换视图，垂直滚动条对象不变 → 锚点监听仍有效
            state.model = dlg._build_table_model(state.df)
            state.view.setModel(state.model)
            dlg._refresh_var_locator_items()
            return
        dlg._remove_tab(state)

    def remove_tab(self, state: _GroupTabState):
        """整页移除一个 tab。

        removeTab 会让后续页的 widget_index 整体前移，必须按 view 反查重映射；
        否则 _group_state_by_widget_index 会查到错误的 state：切页时把 A 组的
        历史位置写进 B 组、锚点对齐跳到无关的行。
        """
        dlg = self.dlg
        dlg._group_tabs.pop(state.group_index, None)
        tw = dlg._tab_widget
        was_current = tw is not None and tw.indexOf(state.view) == tw.currentIndex()
        if tw is not None:
            try:
                tw.currentChanged.disconnect(dlg._on_tab_switched)
            except (RuntimeError, TypeError):
                pass
            idx = tw.indexOf(state.view)
            if idx >= 0:
                tw.removeTab(idx)
            for i in range(tw.count()):
                target = dlg._group_state_by_view(tw.widget(i))
                if target is not None:
                    target.widget_index = i
            dlg._prev_tab_index = tw.currentIndex()
            tw.currentChanged.connect(dlg._on_tab_switched)
        try:
            state.view.viewport().removeEventFilter(dlg.drop_filter)
        except RuntimeError:
            pass
        state.view.setModel(None)
        state.view.deleteLater()
        state.df = pd.DataFrame()
        state.model = None
        state.scroll_pos = 0
        if not dlg._group_tabs:
            # 最后一个 tab 被删空：退回单表模式 UI，不留一个空标签栏
            dlg._reset_tab_mode()
            return
        if was_current and tw is not None and tw.currentIndex() >= 0:
            # 删的是当前页：补做一次切页，让顶上来的页对齐全局时间锚点
            dlg._on_tab_switched(tw.currentIndex())
        dlg._refresh_var_locator_items()

    def tab_var_count(self, state: _GroupTabState) -> int:
        """页内变量列数（不含 time 首列），用于菜单项里的数量文案。"""
        return sum(1 for c in state.df.columns if c != "time")

    def group_tab_label(self, state: _GroupTabState) -> str:
        """标签的可读名：优先用 loader 的 group 标签，取不到回落 G{gi}。"""
        dlg = self.dlg
        loader = dlg._resolve_loader()
        getter = getattr(loader, "get_group_label", None)
        if getter is not None:
            try:
                return str(getter(state.group_index))
            except Exception:
                logger.debug("get_group_label(%s) 失败", state.group_index, exc_info=True)
        return f"G{state.group_index}"

    def pending_group_var_count(self, state: _GroupTabState) -> int:
        """本组尚未加入本页的变量数；返回 -1 表示数据源不提供该能力。

        CSV/Excel 的 loader 没有 get_group_variables，测试替身也可能没有，
        统一用 -1 让菜单把该项置灰而不是抛异常或静默无效。
        """
        dlg = self.dlg
        loader = dlg._resolve_loader()
        getter = getattr(loader, "get_group_variables", None)
        if getter is None:
            return -1
        try:
            names = getter(state.group_index)
        except Exception:
            logger.warning("get_group_variables(%s) 失败", state.group_index, exc_info=True)
            return -1
        return len([n for n in names if n not in state.df.columns])

    @staticmethod
    def fmt_mem(mb: float) -> str:
        """内存预估的可读写法：“0.05 GB”这种读数不如 MB 直观。"""
        return f"{mb / 1000:.2f} GB" if mb >= 1000 else f"{mb:,.0f} MB"

    def on_tab_bar_right_click(self, pos, *, menu_cls=QMenu):
        """tab 标签右键菜单：添加本组其余变量 / 关闭本页 / 关闭其他 / 关闭所有。

        页序变动时 widget_index 会陈旧，所以命中后一律用 view 对象身份反查
        state：PySide6 的 QTabBar 不暴露 logicalIndexFromTabIndex，tabAt 拿到
        的是视觉索引，只能靠 setMovable(False) 保证两者一致，反查是最后一道闸。
        """
        dlg = self.dlg
        tw = dlg._tab_widget
        if tw is None:
            return
        tab_bar = tw.tabBar()
        idx = tab_bar.tabAt(pos)
        state = dlg._group_state_by_view(tw.widget(idx)) if idx >= 0 else None
        if state is None:
            # 落在标签右侧空白、或反查不到 state：宁可不弹，也不能对错误的 tab 动手
            return

        menu = menu_cls(dlg)
        pending = dlg._pending_group_var_count(state)
        if pending > 0:
            act_add_group = menu.addAction(f"添加本组其余变量（+{pending} 列）")
            act_add_group.setToolTip(
                f"把 {dlg._group_tab_label(state)} 中尚未添加的 {pending} 个变量加入本页"
            )
        elif pending == 0:
            act_add_group = menu.addAction("本组变量已全部添加")
            act_add_group.setEnabled(False)
        else:
            act_add_group = menu.addAction("添加本组其余变量（数据源不可用）")
            act_add_group.setEnabled(False)

        n_vars = dlg._tab_var_count(state)
        # 关闭不再弹确认框，代价是把后果写进 tooltip：点了什么心里有数
        close_tip = (
            "移除页内全部变量列；已绘制的曲线不受影响，"
            "但重载数据后这些变量不会自动恢复。"
        )
        act_close = menu.addAction(
            f"关闭此标签页（移除 {n_vars} 个变量）" if n_vars else "关闭此标签页"
        )
        act_close.setToolTip(close_tip)

        others = [st for gi, st in dlg._group_tabs.items() if gi != state.group_index]
        act_close_others = act_close_all = None
        if others:
            menu.addSeparator()
            act_close_others = menu.addAction(
                f"关闭其他标签页（{len(others)} 页 / "
                f"{sum(dlg._tab_var_count(st) for st in others)} 个变量）"
            )
            act_close_others.setToolTip(close_tip)
            all_states = list(dlg._group_tabs.values())
            act_close_all = menu.addAction(
                f"关闭所有标签页（{len(all_states)} 页 / "
                f"{sum(dlg._tab_var_count(st) for st in all_states)} 个变量）"
            )
            act_close_all.setToolTip(close_tip)

        selected = menu.exec(tab_bar.mapToGlobal(pos))
        menu.deleteLater()  # 第 6 轮 E-2：exec 后释放
        if selected is None:
            return
        # exec 自己跑嵌套事件循环，菜单打开期间后台重载可以完成并重建 tab。
        # 此时 state 已是死页：_remove_tab/_close_tabs 按 group_index pop，
        # 放行会误摘同键的新页（用户没点过它），批量则把列全写进僵尸 df。
        # 不一致时宁可不执行，让用户重右键一次。
        if dlg._group_tabs.get(state.group_index) is not state:
            logger.info("菜单打开期间 tab 已重建，放弃执行动作 %r", selected.text())
            return
        # 用 == 而非 is：从 actions()/exec() 取回的可能是同一 C++ QAction 的
        # 另一个 Python 包装对象（测试里的 _NoExecMenu 就是这样返回动作的）
        if selected == act_add_group and pending > 0:
            dlg._add_group_remaining_variables(state)
        elif selected == act_close:
            dlg._remove_tab(state)
        elif selected == act_close_others:
            dlg._close_tabs([st.group_index for st in others])
        elif selected == act_close_all:
            dlg._close_tabs(list(dlg._group_tabs.keys()))

    def add_group_remaining_variables(
        self,
        state: _GroupTabState,
        *,
        progress_cls=QProgressDialog,
        progress_cols=_BULK_ADD_PROGRESS_COLS,
        max_cols=_BULK_ADD_MAX_COLS,
        max_est_mb=_BULK_ADD_MAX_EST_MB,
    ):
        """把本组尚未添加的变量一次性加进当前页。

        与 _add_variable_to_tab 的关键差别：后者每列都重建 model + setModel +
        刷新定位框，逐列调 N 次在 700+ 列的组上必然假死；这里逐列只写进 df，
        结束时一次性重建。不做 df.copy() 去碎片：实测碎片化对 iloc 取值只有
        +7% 开销（一屏约 600 格 = 2.8 ms），而 copy 会让峰值内存翻倍。

        不弹确认框（用户要求：右键标签就是明确的页级意图）；仅保留硬上限拒绝。
        凡是弹过模态框的分支（上限提示 / 进度框 / 跳过提示）收尾都要把窗口拉回
        前台，否则模态框关闭时的激活转交会把它压到主窗口后面。

        循环里的 processEvents 会把事件循环让给其它槽：后台重载完成
        （update_data → _reset_tab_mode）或用户关窗（closeEvent 同样重置 tab）
        都可能随时销毁本页。因此每轮开头用代际令牌 + 本页在位双重判定，失效
        即中止，收尾前再判一次——否则整批列写进僵尸 df 静默丢失，余下列对已
        关闭的 loader 逐个 KeyError、被计入 skipped 后弹出完全误导的错误框。
        """
        dlg = self.dlg
        loader = dlg._resolve_loader()
        getter = getattr(loader, "get_group_variables", None)
        if getter is None:
            return
        try:
            names = list(getter(state.group_index))
        except Exception:
            # 与 _pending_group_var_count 同一口径：loader 已 close 时
            # _ensure_open 抛 KeyError，"未知组返空列表"只对越界组成立。
            # 裸调会把异常以未捕获形式抛给 Qt 槽，用户视角是"点了没反应"；
            # 降级为一条提示，并按惯例把弹过框的窗口拉回前台
            logger.warning(
                "get_group_variables(%s) 失败，批量添加中止", state.group_index, exc_info=True
            )
            QMessageBox.information(
                dlg, "添加失败", "数据源不可用，无法读取本组变量列表。\n若刚重载过数据，请重新打开本页。"
            )
            dlg._restore_foreground()
            return
        todo = [n for n in names if n not in state.df.columns]
        if not todo:
            return

        rows = len(state.df)

        est_mb = len(todo) * max(rows, 1) * 8 / 1e6
        if est_mb > max_est_mb or len(todo) > max_cols:
            # 只报真正触发的那条轴：列数超标时内存估算往往小得离谱，
            # 一起写出来只会得到「约占用 0 MB 内存」这种没用的读数
            if est_mb > max_est_mb:
                reason = (
                    f"按 {rows} 行估算约需 {dlg._fmt_mem(est_mb)} 内存，"
                    f"超过 {dlg._fmt_mem(max_est_mb)} 的批量上限"
                )
            else:
                reason = f"待补 {len(todo)} 列，超过 {max_cols} 列的批量上限"
            QMessageBox.information(
                dlg,
                "本组数据量过大",
                f"本组尚有 {len(todo)} 个变量未添加，{reason}。\n"
                "请改用变量列表按需拖拽添加。",
            )
            dlg._restore_foreground()
            return

        progress = None
        if len(todo) > progress_cols:
            progress = progress_cls("正在添加本组变量…", "取消", 0, len(todo), dlg)
            progress.setWindowTitle("添加本组其余变量")
            progress.setWindowModality(Qt.WindowModality.ApplicationModal)
            progress.setAutoClose(False)
            progress.setMinimumDuration(0)
            progress.show()

        added: list[str] = []
        skipped: list[str] = []
        gen = dlg._gen

        def tab_alive() -> bool:
            # _remove_tab 不升 _gen（单页关闭），光看令牌会漏掉"整页被单独移除"，
            # 必须同时按 group_index 反查身份
            return dlg._gen == gen and dlg._group_tabs.get(state.group_index) is state

        try:
            for i, name in enumerate(todo):
                if progress is not None and progress.wasCanceled():
                    break
                if not tab_alive():
                    break
                try:
                    arr = loader.get_series(name).to_numpy()
                except Exception:
                    skipped.append(name)
                    logger.warning("批量添加取数失败，跳过变量 %s", name, exc_info=True)
                else:
                    state.df[name] = dlg._align_len(arr, rows)
                    added.append(name)
                if progress is not None:
                    progress.setValue(i + 1)
                    # 进度框路径保持放行输入：它是 app-modal，本就只收"取消"点击，
                    # 挡掉输入会让取消失效；timer 类重入由 tab_alive 兜底
                    QApplication.processEvents()
                elif (i + 1) % 50 == 0:
                    # 无进度框时也让界面能重绘，否则大组取数期间窗口无响应。
                    # 但排除用户输入事件：重绘等待期不能让人点 ✕ 关窗/删列进来重入
                    QApplication.processEvents(
                        QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                    )
        finally:
            if progress is not None:
                progress.close()
                dlg._restore_foreground()

        if not tab_alive():
            logger.info(
                "批量添加中途 tab 已失效（数据重载或窗口关闭），已中止：%d/%d 列已写入",
                len(added),
                len(todo),
            )
            return

        if added:
            state.model = dlg._build_table_model(state.df)
            state.view.setModel(state.model)
            dlg._refresh_var_locator_items()
            # 定位到第一个新列、不闪烁：734 列时闪烁既无意义又拖时间；
            # 垂直零位移由 _scroll_tab_to_column 内部保证，不必再存取滚动位置
            dlg._scroll_tab_to_column(state, added[0], blink=False)

        if skipped:
            shown = ", ".join(skipped[:10]) + (" …" if len(skipped) > 10 else "")
            logger.warning("批量添加本组变量：跳过 %d 个取数失败的通道（%s）", len(skipped), shown)
            if added:
                QMessageBox.information(
                    dlg,
                    "部分变量未添加",
                    f"{len(added)} 个变量已加入本页；{len(skipped)} 个取数失败已跳过：{shown}",
                )
            else:
                QMessageBox.information(
                    dlg, "添加失败", f"{len(skipped)} 个变量取数失败，本页未发生变化：{shown}"
                )
            dlg._restore_foreground()

    def close_tabs(self, group_indexes: list[int]):
        """批量关闭标签页（其他/所有）：直接关，不弹确认。

        循环里按 group_index 重新取 state：_remove_tab 会改 _group_tabs（最后一个
        被删空时还会 _reset_tab_mode），拿循环前的 state 对象引用会越用越陈旧。
        """
        dlg = self.dlg
        for gi in group_indexes:
            st = dlg._group_tabs.get(gi)
            if st is not None:
                dlg._remove_tab(st)
