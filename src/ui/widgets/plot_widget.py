from __future__ import annotations
import sys
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from src.ui.widgets.scroll_gesture import TrackpadScroll
from src.utils.platform_setup import setup_platform
setup_platform()

import numpy as np

from src.ui.drag_drop import (
    VAR_SEPARATOR,
    parse_var_names_from_mimedata,
    LEGEND_MIME_FORMAT,
    SHELF_MIME_FORMAT,
    CurveStyleSnapshot,
    active_legend_drag_origin,
    build_legend_var_mimedata,
    clear_active_legend_drag,
    get_active_legend_drag_source,
    get_active_shelf_drag_source,
    is_active_legend_batch_drag,
    is_copy_modifier,
    is_legend_drag_active,
    is_shelf_drag_active,
    parse_shelf_mime_payload,
    set_active_legend_drag,
)
from src.ui.identity_labels import (
    bare_name,
    load_source_index,
    source_short_label,
)
from src.ui.drag_visuals import (
    PIXMAP_PAD,
    DragItem,
    build_drag_pixmap,
    drag_hotspot,
    transfer_hint,
)
from src.core.curve_transform import unproject_x
from src.core.data_types import (
    CurveStyle,
    DRAW_MODE_AUTO,
    LINE_PRESET_AUTO,
    SYMBOL_POLICY_AUTO,
)
from src.ui.transfer_broadcast import announce_selection, broadcast_transfer
from src.core.config import (safe_callback, safe_qt_op, CURVE_LIFT_LONG_PRESS_MS, DEFAULT_PADDING_VAL_X, FACTOR_SCROLL_ZOOM, is_grouped_loader, is_lazy_loader, DEFAULT_SHOW_X_AXIS_LABEL, INVALID_CURVE_COLOR, SCROLL_APPLY_INTERVAL_MS, CTRL_NOTCH_ZOOM_FACTOR, WHEEL_NOTCH_UNIT)
from src.core.logger import get_logger


from PySide6.QtCore import Qt, QTimer, QPoint, QSize, QRect, QRectF, QItemSelectionModel, Signal, QEvent
from PySide6.QtGui import QCursor, QDrag, QPixmap

logger = get_logger("widget.plot")
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView,
    QLabel,
    QMessageBox,
    QWidget,
)
import pyqtgraph as pg


def __getattr__(name):
    """延迟导出变量编辑器，保留既有 monkeypatch 接口而不增加启动导入。"""
    if name == "PlotVariableEditorDialog":
        from src.ui.plot_variable_editor import PlotVariableEditorDialog

        return PlotVariableEditorDialog
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class TransferResult:
    """一次曲线搬运（legend / 暂存区 / P1 批量）的结果汇总。

    判重与失败必须区分开：``skipped`` 是目标已存在（按 on_duplicate 策略
    跳过），``failed`` 是数据校验失败——后者绝不能触发源端删除。
    """

    requested: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    #: 目标已存在且用户确认「从源移除」（仅 on_duplicate="ask" 的移动语义）
    merged: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.merged)


class DraggableGraphicsLayoutWidget(pg.GraphicsLayoutWidget):
    """
    可拖拽的图形布局控件类
    支持图表区域的拖拽重排和动态布局调整
    提供灵活的图表排列和交互功能
    """
    # 曲线集合变化信号（添加/删除/清空时 emit）
    curves_changed = Signal()

    source_candidate_changed = Signal(str)

    def notify_source_candidate(self, reason: str) -> None:
        if not getattr(self, "_is_being_destroyed", False):
            self.source_candidate_changed.emit(reason)

    def __init__(self, units_dict, dataframe, time_channels_info=None, synchronizer=None):
        if time_channels_info is None:
            time_channels_info = {}
        super().__init__()
        # 原生捏合事件会先落到 QGraphicsView 的 viewport；在 viewport 与控件
        # event() 两侧共用同一处理入口，避免 macOS 事件在子控件处被吞掉。
        self.viewport().installEventFilter(self)
        self.factor = 1.0
        self.offset = 0.0
        self.mark_region = None
        self.is_cursor_pinned = False  # 记录cursor是否被固定
        self.last_valid_cursor_mode = "1 free cursor"
        self.pinned_x_value = None  # 记录固定的x值
        self.pinned_index_value = None  # 记录固定的索引值
        self.pinned_x_values = []
        self.pinned_index_values = []
        self._is_updating_data = False  # 标志：正在更新数据，禁止某些操作
        self._is_being_destroyed = False  # 标志：对象正在被销毁
        self._clear_epoch = 0  # 内容清空代次：作废清空前排队的延迟提交（R8F-P1-03）
        # X 轴锁定（MainWindow.set_x_axis_locked 广播 / 建图补种）：
        # 滚轮 zoom_x、Shift 框选 release、右键菜单可见性都读它
        self._x_mouse_locked = False
        self._trackpad_scroll = TrackpadScroll()
        self._explicit_wheel_kind: str | None = None
        self._scroll_modifiers = None
        self._scroll_center_x = 0.0
        self._scroll_apply_timer = QTimer(self)
        self._scroll_apply_timer.setSingleShot(True)
        self._scroll_apply_timer.timeout.connect(self._flush_trackpad_scroll)
        # C++ 侧析构一开始就置位，覆盖所有不经过显式拆卸点的路径（如主窗口
        # 退出时的子对象析构）。必须用 lambda 连：连到绑定方法上时 PySide6 在
        # 包装器失效时会丢掉这条连接，实测不再回调。
        self.destroyed.connect(
            lambda *_: setattr(self, "_is_being_destroyed", True)
        )
        self._suppress_pin_update = False  # 标志：临时禁止pin状态自动更新
        self._mid_press_over_legend = False  # 本次中键按下的起点是否在图例内
        # 曲线选中联动：本次左键 press 的起点（仅落在绘图区内才记录），
        # release 侧据此判"无位移单击"。非左键/Shift/区外一律置 None。
        self._curve_click_press_pos = None
        # press 时刻的 Ctrl/⌘ 快照（release 侧消费，避免按下带 ⌘、松开前
        # 放开修饰键时手势摇摆）
        self._curve_click_ctrl = False
        # QDrag 消费 release 时用于抑制下一次误判的兜底位（press 顶部清零）
        self._suppress_curve_click = False
        # 长按抬框搬运状态：计时器、起点、抬起变量集、副框与光标所有权
        self._lift_timer = QTimer(self)
        self._lift_timer.setSingleShot(True)
        self._lift_timer.setInterval(CURVE_LIFT_LONG_PRESS_MS)
        self._lift_timer.timeout.connect(self._on_lift_timeout)
        self._lift_press_pos = None
        self._lift_names: list[str] = []
        self._lift_active = False
        self._lift_card: QLabel | None = None
        self._lift_cursor_owner = False
        self._cursor_label_busy = False
        self._cached_data_version = 0  # 【稳定性优化】缓存的数据版本号
        self._pending_delete_items = []  # 【稳定性优化】待删除对象队列
        self._drag_indicator_source = None
        self._drag_indicator_var_names = None  # 缓存当前拖入变量名，供定时器轮询 Shift 时复用
        self._drag_indicator_last_text = None  # 缓存上次提示文字，避免定时器重复刷新
        self._drag_indicator_guard = QTimer(self)
        self._drag_indicator_guard.setInterval(120)
        self._drag_indicator_guard.timeout.connect(self._enforce_drag_indicator_visibility)
        # 【稳定性优化】安全删除timer
        self._cleanup_timer = QTimer(self)
        self._cleanup_timer.setSingleShot(True)
        self._cleanup_timer.timeout.connect(self._process_pending_deletes)
        self.plot_context = None  # 由 layout_manager 赋值为 PlotContext 实例
        self._init_manager_chain()
        self.setup_ui(units_dict, dataframe, time_channels_info, synchronizer)

    def mark_being_destroyed(self):
        """提前进入销毁期：从「决定拆掉这个 plot」到 C++ 骨架真析构之间就生效

        `destroyed` 兜底要等到析构那一刻，而 `deleteLater()` 与析构之间还隔着
        一轮事件循环，期间排着的定时器/防抖回调仍会打到这个 plot。
        """
        self._is_being_destroyed = True
        self._reset_trackpad_scroll()
        self._cancel_lift(restore_cursor=True)
        # 浮卡挂在主窗口上，不会随 plot 一起析构，这里显式回收。
        card = getattr(self, "_lift_card", None)
        if card is not None:
            try:
                card.deleteLater()
            except RuntimeError:
                pass
            self._lift_card = None

    def setup_ui(self, units_dict, dataframe, time_channels_info=None, synchronizer=None):
        if time_channels_info is None:
            time_channels_info = {}
        self._plot_ui_manager.setup_ui(units_dict, dataframe, time_channels_info, synchronizer)

    def _init_manager_chain(self):
        # 设计：单一 weakref 锚点 + 依赖链委托
        # 仅 PlotUIManager 继承 BasePlotManager 持有 plot_widget 的 weakref；
        # 其余 manager 通过 _xxx_manager 强引用链访问 pw，断链时各 manager
        # 的 pw property 抛统一 RuntimeError（详见 base_manager.py）。
        from src.ui.widgets.plot_ui_manager import PlotUIManager
        from src.ui.widgets.axis_manager import AxisManager
        from src.ui.widgets.plot_data_manager import PlotDataManager
        from src.ui.widgets.multi_curve_manager import MultiCurveManager
        from src.ui.widgets.cursor_manager import CursorManager
        from src.ui.widgets.mark_region_manager import MarkRegionManager
        from src.ui.widgets.event_handler import EventHandler

        self._plot_ui_manager = PlotUIManager(self)
        self._axis_manager = AxisManager(self._plot_ui_manager)
        self._plot_data_manager = PlotDataManager(self._axis_manager)
        self._multi_curve_manager = MultiCurveManager(self._plot_data_manager)
        self._cursor_manager = CursorManager(self._multi_curve_manager)
        self._mark_region_manager = MarkRegionManager(self._cursor_manager)
        self._event_handler = EventHandler(self._mark_region_manager)

    @property
    def curve_strategy(self):
        from src.core.curve_strategy import UnifiedCurveStrategy
        return UnifiedCurveStrategy(self)

    def setup_header(self):
        """配置顶部 header → 委托到 PlotUIManager"""
        self._plot_ui_manager._setup_header(self)

    def setup_plot_area(self):
        """配置绘图区域 → 委托到 PlotUIManager"""
        self._plot_ui_manager._setup_plot_area(self)

    def update_x_axis_label(self):
        """更新 X 轴标签文本 → 委托到 AxisManager（初始化阶段 fallback 到内联实现）"""
        if not hasattr(self, '_axis_manager'):
            axis = self.plot_item.getAxis('bottom')
            if DEFAULT_SHOW_X_AXIS_LABEL:
                label = self.time_axis_label if self.time_axis_label else "Index"
                axis.setLabel(label)
                axis.showLabel(True)
            else:
                axis.showLabel(False)
            return
        self._axis_manager.update_x_axis_label()
        
    def jump_to_data_impl(self, x):
        strategy = self.curve_strategy
        if not strategy.has_data():
            return

        var_names = strategy.get_curve_names()

        main_window = self.window()
        if not hasattr(main_window, 'loader') or main_window.loader is None:
            return

        # a. 打开/激活变量数值表，并添加所有变量
        from src.ui.table_dialog import DataTableDialog

        is_mdf_loader = is_grouped_loader(main_window.loader)
        is_lazy = is_lazy_loader(main_window.loader)
        dlg = None
        # 实际入表的变量名：上面两个 continue 会跳过取数失败/列不存在的曲线，
        # 而 var_names[0] 正是这类情况下最容易被跳过的那个
        opened: list[str] = []
        for var_name in var_names:
            if is_lazy:
                try:
                    series = main_window.loader.get_series(var_name)
                except KeyError:
                    continue
            elif main_window.loader.df is None or var_name not in main_window.loader.df.columns:
                continue
            else:
                series = main_window.loader.df[var_name]
            dlg = DataTableDialog.popup(var_name, series, parent=main_window)
            opened.append(var_name)

        # 如果没有成功打开任何dialog，直接返回
        if dlg is None:
            return

        # 判断“变量数值表”窗口是否被最小化了，如果是，则恢复正常状态
        if dlg.isMinimized():
            dlg.showNormal()

        # b. MDF tab 模式：使用每个变量自己的时间轴做二分查找
        if is_mdf_loader and dlg._tab_mode:
            self._jump_to_data_mdf_tab(dlg, opened, x, main_window.loader)
            return

        # c. 非 MDF 数据：原有单表逻辑
        raw_index = unproject_x(x, self.factor, self.offset)
        if raw_index is None:
            return  # 避免除零或非有限值

        index = int(round(raw_index)) - 1  # 转换为 0-based 行索引
        index = max(0, min(index, main_window.loader.datalength - 1))

        # 用真正入表的第一个变量定位（取数失败被跳过的曲线会让
        # var_names[0] 在表里找不到，get_loc 直接抛 KeyError）
        first_var_name = next((v for v in opened if dlg.has_column(v)), None)
        if first_var_name is None or dlg.model is None:
            return

        # 获取模型和列索引
        model = dlg.model
        col_idx = dlg._df.columns.get_loc(first_var_name)  # 逻辑列索引

        # 确定使用哪个视图（冻结或主视图）
        if first_var_name in dlg.frozen_columns:
            view = dlg.frozen_view
        else:
            view = dlg.main_view

        # 创建 QModelIndex
        qindex = model.index(index, col_idx)

        # 跳转并居中，使用 QTimer 确保在窗口显示后执行
        QTimer.singleShot(0, lambda: safe_qt_op(
            view.scrollTo, qindex, QAbstractItemView.ScrollHint.PositionAtCenter
        ))

        # 选中该单元格
        QTimer.singleShot(0, lambda: safe_qt_op(
            lambda: view.selectionModel().select(qindex, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        ))

    def _jump_to_data_mdf_tab(self, dlg, var_names, x, loader):
        """MDF tab 模式下的 jump to data：委托 dlg.locate_time 统一定位。

        锚点设置、tab 切换、延时滚动、单元格选中均由 locate_time 内部处理
        （含代际令牌，防止对话框重置后过期回调访问已释放的 tab）。

        Args:
            var_names: 实际已入表的变量名列表（不是曲线名全集）；取第一个
                能在表里找到的变量定位——多曲线跳转时它们通常同组。
        """
        # 反算目标时间（MDF 场景下通常为 offset=0, factor=1，x 即时间）
        target_time = unproject_x(x, self.factor, self.offset)
        if target_time is None:
            return

        target_var = next((v for v in var_names if dlg.has_column(v)), None)
        if target_var is None:
            return
        try:
            group_index = loader.get_var_group_index(target_var)
        except KeyError:
            return

        dlg.locate_time(group_index, float(target_time), var_name=target_var)

    def auto_range(self, external_xmin: float | None = None, external_xmax: float | None = None):
        """自动调整视图范围 → 委托到 AxisManager"""
        return self._axis_manager.auto_range(external_xmin, external_xmax)

    def auto_y_in_x_range(self):
        """在当前 X 范围内自动调整 Y 轴 → 委托到 AxisManager"""
        self._axis_manager.auto_y_in_x_range()

    def update_legend_label(self, text=None):
        """更新顶部 legend 内容（纯文本 → 占位态，HTML → 图例态）"""
        if text is None:
            return
        label = self.legend_label
        if "<a " in text or "<span" in text:
            # 保存滚动位置：setHtml 会重置文档导致 scrollbar 跳顶
            sb = label.verticalScrollBar()
            saved_pos = sb.value()
            label.setHtml(text)
            sb.setValue(saved_pos)
            # P1：图例重建后重放选择高亮，并修剪已不存在的条目（R3）
            # 曲线选中联动：改调两投影收口（tint/prune + 曲线加粗），
            # prune 在 tint 投影内发生，加粗投影按修剪后的集合刷新。
            self._refresh_selection_projections()
        else:
            # 回归占位态：clear() 置空文档显示 placeholder，
            # 避免 setPlainText 继承光标处残留字符格式
            # （点击过彩色锚点后占位文字会变成锚点颜色）
            # 注意：纯文本 text 仅作触发占位态的信号，其内容被忽略，
            # 实际占位文案以 plot_ui_manager 中 setPlaceholderText 为准
            label.clear()
            # 图例回归占位 = 无曲线：选择集失效，必须清空（评审 Non-blocking）
            clear_selection = getattr(label, "clear_legend_selection", None)
            if callable(clear_selection):
                clear_selection()
        # 文本光标复位到文档开头：防止光标停留在彩色锚点内，
        # 导致后续内容替换继承残留颜色
        cursor = label.textCursor()
        if cursor.position() != 0:
            cursor.setPosition(0)
            label.setTextCursor(cursor)
        self._plot_ui_manager.update_legend_height()
        self.notify_source_candidate("图例")

    def _refresh_selection_projections(self) -> None:
        """选择集两投影统一收口：legend tint（含 prune）+ 曲线加粗。

        ``pw._legend_selection`` 是唯一真相源，本函数是它的全部状态投影
        出口——所有选择集变化点（toggle / range / clear / 图例重建重放 /
        plot 点击分派）都经此刷新，保证两投影不脱节。

        顺序有含义：先 tint（其内部 prune 修剪已不存在的条目），再按修剪
        后的集合刷加粗。**播报不在此处**——它是手势时刻的瞬时事件，系统
        路径（setHtml 重放 / 占位清选 / reload prune）必须静默。
        本函数不 emit curves_changed（选择是视图态，不该刷新编辑器/搜索栏）。
        """
        label = self.legend_label
        refresh = getattr(label, "refresh_selection_highlight", None)
        if callable(refresh):
            refresh()
        self._multi_curve_manager.refresh_selection_emphasis()

    # ---------------- 页级选择作用域（薄门面） ----------------
    # 选择集存储仍是每 plot 一份；同页只允许一个 plot 持有非空选择。
    # 无 page（component 测试里的裸 widget / FakeHost）时退化为只作用于自身。
    def page_has_any_selection(self) -> bool:
        page = getattr(self, "page", None)
        has_any = getattr(page, "has_any_selection", None)
        if callable(has_any):
            try:
                return bool(has_any())
            except RuntimeError:
                pass
        return bool(getattr(self, "_legend_selection", ()))

    def clear_page_selection(self) -> bool:
        """清空本页当前持有的选择；返回是否真的清到了东西。"""
        page = getattr(self, "page", None)
        clear_page = getattr(page, "clear_page_selection", None)
        if callable(clear_page):
            try:
                return bool(clear_page())
            except RuntimeError:
                pass
        return self._clear_own_selection()

    def clear_page_selection_except_self(self) -> None:
        page = getattr(self, "page", None)
        clear_others = getattr(page, "clear_selection_except", None)
        if callable(clear_others):
            try:
                clear_others(self)
            except RuntimeError:
                pass

    def _clear_own_selection(self) -> bool:
        """无 page 时的退化清空：只清本 plot（clear 不可用时不清也不播报）。"""
        label = getattr(self, "legend_label", None)
        clear = getattr(label, "clear_legend_selection", None)
        if not callable(clear):
            return False
        had = bool(getattr(self, "_legend_selection", ()))
        clear()
        return had

    def _get_safe_x_range(self, min_x: float, max_x: float) -> tuple[float, float]:
        """确保 X 轴范围非零 → 委托到 AxisManager"""
        return self._axis_manager._get_safe_x_range(min_x, max_x)

    def _get_min_x_range_value(self) -> float:
        """计算最小的可缩放 X 范围 → 委托到 AxisManager"""
        return self._axis_manager._get_min_x_range_value()

    def _set_x_limits_with_min_range(self, limits_xMin: float | None, limits_xMax: float | None):
        """统一设置 X 轴的 limits 和 minXRange → 委托到 AxisManager"""
        self._axis_manager._set_x_limits_with_min_range(limits_xMin, limits_xMax)

    def _set_min_x_range(self, minXRange: float):
        """设置 X 轴的最小范围 → 委托到 AxisManager"""
        self._axis_manager._set_min_x_range(minXRange)

    def _recalc_max_point_density(self):
        """重新计算最大数据点密度 → 委托到 AxisManager"""
        self._axis_manager._recalc_max_point_density()

    def _refresh_global_x_limits(self):
        """按当前全局密度重写 X limits → 委托到 AxisManager"""
        self._axis_manager.refresh_global_x_limits()

    def _set_safe_y_range(self, min_y: float, max_y: float, set_limits: bool = True):
        """设置 Y 轴的 viewRange 和 limits → 委托到 AxisManager"""
        self._axis_manager._set_safe_y_range(min_y, max_y, set_limits)

    def reset_plot(self, index_xMin, index_xMax):
        """重置绘图 → 委托到 PlotDataManager"""
        self._plot_data_manager.reset_plot(index_xMin, index_xMax)


    def setup_axes(self):
        """配置坐标轴样式 → 委托到 PlotUIManager"""
        self._plot_ui_manager._setup_axes(self)

    def setup_interaction(self):
        """配置交互元素 → 委托到 PlotUIManager"""
        self._plot_ui_manager._setup_interaction(self)

    def _init_ui_refresh_coordinator(self):
        """初始化 UI 刷新调度器 → 委托到 PlotUIManager"""
        self._plot_ui_manager._init_ui_refresh_coordinator(self)

    def _queue_ui_refresh(self, *, style=True, cursor=True, stats=True, immediate=False):
        """调度 UI 更新 → 委托到 PlotUIManager"""
        self._plot_ui_manager._queue_ui_refresh(self, style=style, cursor=cursor, stats=stats, immediate=immediate)

    def _cancel_ui_refresh(self, *tasks):
        """取消 UI 刷新 → 委托到 PlotUIManager"""
        self._plot_ui_manager._cancel_ui_refresh(self, *tasks)

    def _run_style_refresh(self):
        """执行样式刷新 → 委托到 PlotUIManager"""
        self._plot_ui_manager._run_style_refresh(self)

    def _run_cursor_refresh(self):
        """执行光标刷新 → 委托到 PlotUIManager"""
        self._plot_ui_manager._run_cursor_refresh(self)

    def _run_stats_refresh(self):
        """执行统计刷新 → 委托到 PlotUIManager"""
        self._plot_ui_manager._run_stats_refresh(self)

    def _extract_var_names_from_text(self, text: str) -> list[str]:
        if not text:
            return []
        seen: set[str] = set()
        result: list[str] = []
        for name in text.split(VAR_SEPARATOR):
            name = name.strip()
            if name and name not in seen:
                result.append(name)
                seen.add(name)
        return result

    def _should_hide_drag_indicator(self, main_window) -> bool:
        cursor_pos = QCursor.pos()
        top_left = main_window.mapToGlobal(QPoint(0, 0))
        window_rect = QRect(top_left, main_window.size())
        if not window_rect.contains(cursor_pos):
            return True

        container = None
        if hasattr(main_window, 'layout_manager'):
            container = main_window.layout_manager._get_plot_container(self)
        if container is None:
            container = getattr(main_window, '_active_drag_container', None)
        if not container or not container.isVisible():
            return True

        container_rect = QRect(container.mapToGlobal(QPoint(0, 0)), container.size())
        if container_rect.contains(cursor_pos):
            return False

        widget_under_cursor = QApplication.widgetAt(cursor_pos)
        if widget_under_cursor:
            current = widget_under_cursor
            while current:
                if current is container:
                    return False
                current = current.parentWidget()

            target_window = widget_under_cursor.window()
            from src.ui.table_dialog import DataTableDialog
            from src.ui.plot_variable_editor import PlotVariableEditorDialog

            if isinstance(target_window, (DataTableDialog, PlotVariableEditorDialog)):
                return True
            if target_window is not main_window:
                return True

        return True

    def _enforce_drag_indicator_visibility(self):
        main_window = self.window()
        if not main_window:
            self._drag_indicator_guard.stop()
            self._drag_indicator_source = None
            return

        container = getattr(main_window, '_active_drag_container', None)
        if not container or getattr(container, 'plot_widget', None) is not self:
            self._drag_indicator_guard.stop()
            if self._drag_indicator_source is not None:
                self._drag_indicator_source = None
            return

        if self._drag_indicator_source is not None:
            source_widget = self._drag_indicator_source
            if not source_widget or not source_widget.isVisible():
                self._drag_indicator_source = None
            else:
                # source_widget 存在（从变量编辑器拖入）：跳过 Shift 轮询，保持需求边界清晰
                return

        if self._should_hide_drag_indicator(main_window):
            self._drag_indicator_source = None
            self._drag_indicator_var_names = None
            self._drag_indicator_last_text = None
            self._drag_indicator_guard.stop()
            main_window.layout_manager._hide_drag_indicator_for_plot(self)
            return

        # 修饰键轮询：解决 dragMoveEvent 在鼠标静止时不触发、无法实时切换提示文字的问题。
        var_names = getattr(self, '_drag_indicator_var_names', None)
        if var_names is None:
            return
        mods = QApplication.queryKeyboardModifiers()
        # 检测目标是否已含所有拖入变量（用于"已存在"文案）
        already = bool(var_names) and all(name in self.curves for name in var_names)

        if is_legend_drag_active():
            # legend/曲线来源：轮询 Alt（复制切换），无修饰键=移动，Shift 忽略（设计 §2.2）
            copy_pressed = is_copy_modifier(mods)
            action = "复制" if copy_pressed else "移动"
            if is_active_legend_batch_drag() or active_legend_drag_origin() == "curve":
                # 批量/曲线来源判重是 skip：120ms 轮询不得把 skip 文案
                # 覆盖回「释放以移动」
                desired_text = self._build_skip_indicator_text(var_names, action)
            else:
                desired_text = self._build_indicator_text(var_names, action, already)
        elif is_shelf_drag_active():
            # P1-5（第 5 轮）：暂存区来源与 hover 拦截同语义（Alt=复制出 /
            # 无修饰=移出，判重 skip）。此前漏分支落入变量列表 Shift 轮询，
            # 120ms 守卫把正确文案覆盖成「释放以添加/替换」。
            copy_pressed = is_copy_modifier(mods)
            action = "复制" if copy_pressed else "移动"
            desired_text = self._build_skip_indicator_text(var_names, action)
        else:
            # 变量列表来源：轮询 Shift（添加/替换切换）
            shift_pressed = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            desired_text = self._build_variable_drag_indicator_text(
                var_names, replace=shift_pressed, already=already
            )

        if desired_text != getattr(self, '_drag_indicator_last_text', '_unset'):
            self._drag_indicator_last_text = desired_text
            main_window.layout_manager._show_drag_indicator_for_plot(self, var_names, desired_text)

    def _notify_drag_indicator(
        self,
        var_names: list[str] | None = None,
        hide: bool = False,
        source_widget: QWidget | None = None,
        indicator_text: str | None = None,
    ):
        main_window = self.window()

        if not main_window or not hasattr(main_window, 'layout_manager'):
            return

        if not hide and source_widget is None and self._should_hide_drag_indicator(main_window):
            hide = True

        if hide:
            self._drag_indicator_source = None
            self._drag_indicator_var_names = None  # 清空缓存
            self._drag_indicator_last_text = None  # 清空缓存
            self._drag_indicator_guard.stop()
            main_window.layout_manager._hide_drag_indicator_for_plot(self)
            return

        self._drag_indicator_source = source_widget
        self._drag_indicator_var_names = var_names or []  # 缓存供定时器轮询使用
        self._drag_indicator_last_text = indicator_text  # 缓存当前提示文字
        main_window.layout_manager._show_drag_indicator_for_plot(self, var_names or [], indicator_text)
        if not self._drag_indicator_guard.isActive():
            self._drag_indicator_guard.start()


    def handle_single_point_limits(self, x_values, y_values):
        """处理单点或所有点x坐标相同的特殊情况 → 委托到 PlotDataManager"""
        return self._plot_data_manager.handle_single_point_limits(x_values, y_values)
        
    def paintEvent(self, event):
        """重写 paintEvent：数据重载期间跳过绘制，防止 SIGSEGV。

        虽然 _begin_data_reload 会调用 setUpdatesEnabled(False)，
        但 QWidgetRepaintManager::sync() 可能绕过该标志强制刷新，
        导致 QGraphicsView 在 scene items 被销毁/重建期间尝试绘制。
        """
        if getattr(self, '_is_updating_data', False):
            return
        if getattr(self, '_is_cursor_modifying_scene', False):
            return
        main_window = self.window()
        if main_window is None:
            return
        if getattr(main_window, '_is_loading_new_data', False):
            return
        if hasattr(self, 'plot_item') and self.plot_item is not None:
            try:
                if self.plot_item.scene() is None:
                    return
            except RuntimeError:
                return
        if hasattr(self, 'vline'):
            try:
                if self.vline.scene() is None:
                    # v5.11: vline 已从 scene 移除（reload 期间），跳过绘制
                    return
            except RuntimeError:
                return
        if hasattr(self, 'vline2'):
            try:
                if self.vline2.scene() is None:
                    return
            except RuntimeError:
                return
        try:
            super().paintEvent(event)
        except RuntimeError as e:
            logger.debug("paintEvent RuntimeError (C++对象可能已销毁): %s", e)
        except Exception:
            logger.warning("paintEvent 异常", exc_info=True)

    def _scroll_now(self) -> float:
        return time.monotonic_ns() / 1_000_000.0

    def _scroll_input_blocked(self) -> bool:
        return (
            self._is_updating_data
            or self._is_being_destroyed
            or self._x_mouse_locked
        )

    def _reset_trackpad_scroll(self) -> None:
        vb = self.plot_item.getViewBox()
        cancel_scan = getattr(vb, "cancel_scroll_scan", None)
        if callable(cancel_scan):
            cancel_scan()
        self._trackpad_scroll.reset()
        self._explicit_wheel_kind = None
        self._scroll_apply_timer.stop()

    def _sync_scroll_modifiers(self, modifiers) -> None:
        if self._scroll_modifiers != modifiers:
            self._flush_trackpad_scroll()
            self._reset_trackpad_scroll()
            self._scroll_modifiers = modifiers

    def _sync_explicit_wheel_kind(self, kind: str | None) -> None:
        if kind == self._explicit_wheel_kind:
            return
        # 旧尾量仍属于上一次输入：必须用旧中心 flush，再让新事件重新映射。
        self._flush_trackpad_scroll()
        self._reset_trackpad_scroll()
        self._explicit_wheel_kind = kind

    @staticmethod
    def _wheel_input_kind(phase, delta: int) -> str | None:
        if phase != Qt.ScrollPhase.NoScrollPhase:
            return "trackpad"
        if delta == 0:
            return None
        # macOS 无相位是 Magic Mouse/普通鼠标；Windows/Linux 无相位亚齿
        # 保留有界连续滚动，整齿仍按鼠标逐格处理。
        if sys.platform == "darwin":
            return "mouse"
        if delta % WHEEL_NOTCH_UNIT != 0:
            return "trackpad"
        return "mouse"

    def _feed_trackpad_scroll(
        self,
        dx: float,
        dy: float,
        center_x: float,
        input_kind: str | None = None,
    ):
        if self._scroll_input_blocked():
            self._reset_trackpad_scroll()
            return None
        self._scroll_center_x = center_x
        step = self._trackpad_scroll.feed(dx, dy, self._scroll_now(), input_kind)
        if (
            step is None
            and self._trackpad_scroll.mode == "trackpad"
            and not self._scroll_apply_timer.isActive()
        ):
            self._scroll_apply_timer.start(SCROLL_APPLY_INTERVAL_MS)
        return step

    def _flush_trackpad_scroll(self) -> None:
        if self._scroll_input_blocked():
            self._reset_trackpad_scroll()
            return
        step = self._trackpad_scroll.flush(self._scroll_now())
        if step is not None:
            self._apply_scroll_step(step)

    def _apply_scroll_step(self, step) -> None:
        if step.zoom_log != 0:
            self._axis_manager.zoom_x(math.exp(step.zoom_log), self._scroll_center_x)
        if step.pan_fraction != 0:
            self._axis_manager.pan_x(step.pan_fraction)

    def _handle_native_gesture(self, event) -> bool:
        """把 macOS 原生捏合增量接入统一的 X 轴缩放路径。"""
        gesture_type = event.gestureType()
        if gesture_type not in (
            Qt.NativeGestureType.BeginNativeGesture,
            Qt.NativeGestureType.ZoomNativeGesture,
            Qt.NativeGestureType.EndNativeGesture,
        ):
            return False

        plot_item = getattr(self, "plot_item", None)
        if plot_item is None:
            return False
        if gesture_type in (
            Qt.NativeGestureType.BeginNativeGesture,
            Qt.NativeGestureType.EndNativeGesture,
        ):
            # 捏合与滚轮滑动可能交替出现，Begin/End 都要清掉未应用增量，
            # 避免同一次触摸手势被两条路径重复缩放。
            self._reset_trackpad_scroll()
            event.accept()
            return True
        if self._scroll_input_blocked():
            event.accept()
            return True

        # 事件可能由 viewport 接收，local position 的坐标系随接收者变化；
        # 统一从全局坐标回算，确保锚点始终落在实际手势位置。
        local_pos = self.mapFromGlobal(event.globalPosition().toPoint())
        scene_pos = self.mapToScene(local_pos)
        vb = plot_item.getViewBox()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return False
        if self._is_pos_over_legend(local_pos):
            return False

        value = float(event.value())
        if not math.isfinite(value):
            event.accept()
            return True
        # macOS 双指张开的 magnification 为正；绘图中的“放大”应缩小 X 跨度，
        # 因此取倒数，保持手势方向与用户预期一致。
        scale = 1.0 + value
        if scale <= 0.0:
            event.accept()
            return True
        factor = max(0.000001, 1.0 / scale)
        self._axis_manager.zoom_x(factor, vb.mapSceneToView(scene_pos).x())
        event.accept()
        return True

    def event(self, event):
        if event.type() == QEvent.Type.NativeGesture:
            if self._handle_native_gesture(event):
                return True
        return super().event(event)

    def wheelEvent(self, ev):
        vb = self.plot_item.getViewBox()
        angle = ev.angleDelta()
        dx = angle.x()
        delta = angle.y()
        modifiers = ev.modifiers()
        phase = ev.phase()
        scene_pos = self.mapToScene(ev.position().toPoint())

        # macOS/Windows 精密触控板会提供 ScrollPhase。横滑刷选一旦开始，
        # 就由 ScrollEnd 提交；先于修饰键同步处理，兼容“先松 Shift 再抬手”。
        if vb.scroll_scan_active and phase in (
            Qt.ScrollPhase.ScrollBegin,
            Qt.ScrollPhase.ScrollUpdate,
            Qt.ScrollPhase.ScrollEnd,
        ):
            if phase == Qt.ScrollPhase.ScrollEnd:
                vb.feed_scroll_scan(0, scene_pos, phase)
            elif dx != 0:
                vb.feed_scroll_scan(dx, scene_pos, phase)
            ev.accept()
            return

        self._sync_scroll_modifiers(modifiers)
        in_view_box = vb.sceneBoundingRect().contains(scene_pos)
        over_legend = getattr(
            self, "_legend_proxy", None
        ) is not None and self._legend_proxy.sceneBoundingRect().contains(scene_pos)
        horizontal_dominant = dx != 0 and abs(dx) >= abs(delta)
        shift_horizontal_scan = (
            modifiers == Qt.KeyboardModifier.ShiftModifier
            and in_view_box
            and not over_legend
            and (
                horizontal_dominant
                or (vb.scroll_scan_active and dx != 0)
            )
        )
        if vb.scroll_scan_active and not shift_horizontal_scan:
            vb.cancel_scroll_scan()
        x_zoom_modifiers = modifiers == Qt.KeyboardModifier.NoModifier or (
            modifiers == Qt.KeyboardModifier.ShiftModifier and in_view_box
        )

        if x_zoom_modifiers and (dx != 0 or delta != 0) and over_legend:
            if dx != 0:
                ev.accept()
                return
            sb = self.legend_label.verticalScrollBar()
            if sb.maximum() > sb.minimum():
                fm = self.legend_label.fontMetrics()
                steps = delta / 120
                sb.setValue(int(sb.value() - steps * 3 * fm.lineSpacing()))
                ev.accept()
                return

        if shift_horizontal_scan and vb.feed_scroll_scan(dx, scene_pos, phase):
            ev.accept()
            return

        if x_zoom_modifiers:
            if not in_view_box and delta == 0 and dx != 0:
                super().wheelEvent(ev)
                return
            if dx != 0 or delta != 0:
                input_kind = self._wheel_input_kind(phase, delta)
                self._sync_explicit_wheel_kind(input_kind)
                # 来源切换可能 flush 旧尾量并改变 X 范围，映射必须发生在 flush 之后。
                mouse_x = vb.mapSceneToView(scene_pos).x()
                step = self._feed_trackpad_scroll(
                    dx, delta, mouse_x, input_kind=input_kind
                )
                if step is not None:
                    self._apply_scroll_step(step)
                if self._trackpad_scroll.mode == "mouse" and delta != 0:
                    factor = (
                        max(0.000001, 1 - FACTOR_SCROLL_ZOOM)
                        if delta > 0
                        else (1 + FACTOR_SCROLL_ZOOM)
                    )
                    self._axis_manager.zoom_x(factor, mouse_x)
                ev.accept()
            else:
                super().wheelEvent(ev)
            return

        if modifiers == Qt.KeyboardModifier.ControlModifier:
            if not in_view_box:
                super().wheelEvent(ev)
                return
            if dx == 0 and delta == 0:
                super().wheelEvent(ev)
                return
            if self._scroll_input_blocked():
                self._reset_trackpad_scroll()
                ev.accept()
                return
            if delta == 0:
                ev.accept()
                return

            mouse_x = vb.mapSceneToView(scene_pos).x()
            if delta % WHEEL_NOTCH_UNIT == 0:
                self._flush_trackpad_scroll()
                self._reset_trackpad_scroll()
                factor = CTRL_NOTCH_ZOOM_FACTOR ** (-delta / WHEEL_NOTCH_UNIT)
                self._axis_manager.zoom_x(factor, mouse_x)
            else:
                step = self._feed_trackpad_scroll(0, delta, mouse_x)
                if step is not None:
                    self._apply_scroll_step(step)
            ev.accept()
            return

        super().wheelEvent(ev)
    
    @safe_callback
    def mouse_moved(self, evt):
        """鼠标移动事件处理"""
        pos = evt[0]
        if not self.plot_item.sceneBoundingRect().contains(pos):
            return
        if self._is_cursor_update_locked():
            return
        mousePoint = self.plot_item.vb.mapSceneToView(pos)

        # cursor被固定时不跟随鼠标移动，仅在非 pin 状态下同步
        if not self.is_cursor_pinned:
            if hasattr(self.window(), 'cursor_sync_manager'):
                self.window().cursor_sync_manager.sync_crosshair(mousePoint.x(), self)

    def _is_cursor_update_locked(self) -> bool:
        """判断 cursor 更新是否被锁定 → 委托到 CursorManager"""
        return self._cursor_manager._is_cursor_update_locked()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_event_handler'):
            self._schedule_cursor_geometry_update()
        if hasattr(self, '_plot_ui_manager'):
            self._plot_ui_manager.update_legend_height()

    def eventFilter(self, obj, event):
        """viewport 原生捏合，以及 legend/轴尺寸变化后的布局补偿。"""
        if obj is self.viewport() and event.type() == QEvent.Type.NativeGesture:
            return self._handle_native_gesture(event)
        if (
            obj is getattr(self, "legend_label", None)
            and event.type() == QEvent.Type.Resize
        ):
            new_w = event.size().width()
            if new_w != getattr(self, "_legend_last_w", None):
                self._legend_last_w = new_w
                if hasattr(self, "_plot_ui_manager"):
                    self._plot_ui_manager.update_legend_height()
        # 左轴宽度变化（y 轴刻度位数改变）→ 重算 legend 左右对齐
        if (
            obj is getattr(self, "_legend_left_axis", None)
            and event.type() == QEvent.Type.GraphicsSceneResize
        ):
            new_w = round(obj.size().width(), 1)
            if new_w != getattr(self, "_legend_axis_last_w", None):
                self._legend_axis_last_w = new_w
                if hasattr(self, "_plot_ui_manager"):
                    self._plot_ui_manager.update_legend_height()
        return super().eventFilter(obj, event)

    @safe_callback
    def on_vline_position_changed(self, line_obj=None):
        """vline 位置变化时更新光标状态 → 委托到 CursorManager"""
        self._cursor_manager.on_vline_position_changed(line_obj)

    def sInt_to_fmtStr(self, value: int):
        """将秒数转换为时间字符串 → 委托到 CursorManager"""
        return self._cursor_manager.sInt_to_fmtStr(value)
    
    def dateInt_to_fmtStr(self, value: int):
        """将时间戳转换为日期字符串 → 委托到 CursorManager"""
        return self._cursor_manager.dateInt_to_fmtStr(value)
    


    def set_xrange_with_link_handling(self, xmin, xmax, padding: float = 0):
        """设置 X 轴范围并处理联动 → 委托到 AxisManager"""
        self._axis_manager.set_xrange_with_link_handling(xmin, xmax, padding)

    def _get_cursor_mode(self):
        """获取光标模式 → 委托到 CursorManager"""
        return self._cursor_manager._get_cursor_mode()

    def _get_cursor_x_positions(self):
        """获取光标 X 位置列表 → 委托到 CursorManager"""
        return self._cursor_manager._get_cursor_x_positions()

    def _set_vline_visibility_for_mode(self, visible: bool, mode: str):
        """设置 vline 可见性 → 委托到 CursorManager"""
        self._cursor_manager._set_vline_visibility_for_mode(visible, mode)

    def _set_vline_bounds(self, bounds):
        """设置光标线边界 → 委托到 AxisManager"""
        self._axis_manager._set_vline_bounds(bounds)

    def _cursor_x_domain(self):
        """游标 X 域的唯一权威源 → 委托到 AxisManager"""
        return self._axis_manager.cursor_x_domain()

    def _apply_cursor_x_domain(self):
        """按权威源设置光标线边界 → 委托到 AxisManager"""
        return self._axis_manager.apply_cursor_x_domain()

    def _apply_cursor_x_domain_and_limits(self):
        """按权威源同时设置光标线边界与 X limits → 委托到 AxisManager"""
        return self._axis_manager.apply_cursor_x_domain_and_limits()

    def apply_cursor_mode(self, mode, pinned_x_values):
        """应用光标模式 → 委托到 CursorManager"""
        self._cursor_manager.apply_cursor_mode(mode, pinned_x_values)

    def update_cursor_label(self):
        """更新光标标签 → 委托到 CursorManager"""
        self._cursor_manager.update_cursor_label()

    
    
    def _get_circle_from_pool(self, index):
        """从对象池获取 ScatterPlotItem → 委托到 CursorManager"""
        return self._cursor_manager._get_circle_from_pool(index)

    def _get_label_from_pool(self, index):
        """从对象池获取 TextItem → 委托到 CursorManager"""
        return self._cursor_manager._get_label_from_pool(index)

    def _get_x_label_from_pool(self, index: int):
        """获取 X 轴标签 TextItem → 委托到 CursorManager"""
        return self._cursor_manager._get_x_label_from_pool(index)

    def _clear_cursor_items(self, hide_only=True):
        """清除或隐藏所有 cursor 可视化元素 → 委托到 CursorManager"""
        self._cursor_manager._clear_cursor_items(hide_only)

    def _queue_item_for_deletion(self, item):
        """将 item 加入待删除队列 → 委托到 CursorManager"""
        self._cursor_manager._queue_item_for_deletion(item)

    def _process_pending_deletes(self):
        """处理待删除队列 → 委托到 CursorManager"""
        self._cursor_manager._process_pending_deletes()

    def _collect_visible_curve_arrays(self, key: str) -> list[np.ndarray]:
        """收集可见曲线的数据数组 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager._collect_visible_curve_arrays(key)

    def _collect_visible_curve_pairs(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """收集可见曲线的 x-y 数据对 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager._collect_visible_curve_pairs()

    def get_curve_x_limits(self, curves_filter: str = "visible") -> tuple[float | None, float | None]:
        """获取曲线 X 轴限制 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager.get_curve_x_limits(curves_filter)

    def _safe_clear_plot_items(self):
        """安全地清理所有plot items → 委托到 PlotDataManager"""
        self._plot_data_manager._safe_clear_plot_items()
    
    def _update_multi_curve_cursor_label(self):
        """更新多曲线光标标签 → 委托到 CursorManager"""
        self._cursor_manager._update_multi_curve_cursor_label()

    def _position_labels_avoid_overlap(self, cursor_values: list[dict], x_min: float, x_max: float, y_min: float, y_max: float) -> None:
        """标签定位算法 → 委托到 CursorManager"""
        self._cursor_manager._position_labels_avoid_overlap(cursor_values, x_min, x_max, y_min, y_max)

    def toggle_cursor(self, show: bool, hide_values_only: bool = False):
        """切换光标显示状态 → 委托到 CursorManager"""
        self._cursor_manager.toggle_cursor(show, hide_values_only)

    def _show_x_position_only(self, x_positions=None):
        """仅显示 x 位置标签 → 委托到 CursorManager"""
        self._cursor_manager._show_x_position_only(x_positions)

    def _has_visible_curve_data(self) -> bool:
        """判断当前 plot 是否有可见且有数据的曲线 → 委托到 CursorManager"""
        return self._cursor_manager._has_visible_curve_data()

    def pin_cursor(self, x_value):
        """将光标固定到最近的 x 并同步到所有 plot → 委托到 CursorManager"""
        self._cursor_manager.pin_cursor(x_value)

    def free_cursor(self):
        """释放光标固定并恢复自由移动 → 委托到 CursorManager"""
        self._cursor_manager.free_cursor()

    def reset_pin_state(self):
        """重置 pin 状态 → 委托到 CursorManager"""
        self._cursor_manager.reset_pin_state()

    def _update_vline_bounds_from_data(self):
        """根据当前绘制的数据更新vline bounds → 委托到 CursorManager"""
        return self._cursor_manager._update_vline_bounds_from_data()
    
    def _update_cursor_after_plot(
        self, min_x_bound: float, max_x_bound: float, *, scene: bool = True
    ):
        """绘图后更新光标边界和可见性 → 委托到 CursorManager

        ``scene=False`` 只写纯数值（vline 边界）并标记所属页场景待重建，
        供数据重载时处理非活动页使用（设计文档 §5.5）。
        """
        self._cursor_manager._update_cursor_after_plot(
            min_x_bound, max_x_bound, scene=scene
        )

    def mark_dirty_for_activation(self):
        """把所属页标记为场景待重建（隐藏页切回时按全局状态补建）。"""
        page = getattr(self, "page", None)
        if page is not None and hasattr(page, "mark_dirty_for_activation"):
            page.mark_dirty_for_activation()

    def clear_value_cache(self):
        """清除值缓存 → 委托到 PlotDataManager"""
        self._plot_data_manager.clear_value_cache()

    def datetime_to_unix_seconds(self, series: Any) -> Any:
        """将datetime Series转换为Unix时间戳 → 委托到 PlotDataManager"""
        return self._plot_data_manager.datetime_to_unix_seconds(series)
        
    def get_value_from_name(self, var_name) -> tuple | None:
        """根据变量名获取值和格式 → 委托到 PlotDataManager"""
        return self._plot_data_manager.get_value_from_name(var_name)
    
    def update_time_correction(
        self,
        new_factor,
        new_offset,
        *,
        scene: bool = True,
        sync_min_xrange: bool = True,
    ):
        """更新时间修正参数 → 委托到 PlotDataManager"""
        self._plot_data_manager.update_time_correction(
            new_factor,
            new_offset,
            scene=scene,
            sync_min_xrange=sync_min_xrange,
        )

    # ---------------- 拖拽相关 ----------------
    def _build_indicator_text(
        self, var_names: list[str], action: str, already: bool
    ) -> str:
        """统一指示器文案构建（设计 §2.2 扩展 + 用户反馈统一）

        Args:
            var_names: 拖入的变量名列表
            action: 动作动词（"添加"/"替换"/"复制"/"移动"）
            already: 目标是否已含该变量

        Returns:
            指示器文案

        文案规则：
        - 正常态："释放以{action}"
        - 已存在态："变量已存在" 或 "变量已存在，释放以{action}"
        """
        if already:
            return f"变量已存在，释放以{action}" if action in ("替换", "移动") else "变量已存在"
        return f"释放以{action}"

    def _build_variable_drag_indicator_text(
        self, var_names: list[str], *, replace: bool, already: bool
    ) -> str:
        """变量列表来源的 hover/修饰键轮询共用文案，避免轮询丢失范围说明。"""
        action = "替换" if replace else "添加"
        text = self._build_indicator_text(var_names, action, already)
        if replace:
            if not var_names:
                return "空载荷，释放不会更改当前子图"
            return text.replace("释放以替换", "释放以替换当前子图")
        return text

    def _build_skip_indicator_text(self, var_names: list[str], action: str) -> str:
        """判重策略为 skip 的拖入指示文案（暂存区 / P1 批量 legend）。"""
        existing = [name for name in var_names if name in self.curves]
        if existing and len(existing) == len(var_names):
            return "变量已存在，释放将跳过"
        if existing:
            return "部分变量已存在，释放将跳过"
        return f"释放以{action}"

    def _handle_drag_hover(self, event):
        """dragEnter/dragMove 共用：按来源出指示文案并 accept"""
        mime = event.mimeData()
        if not mime.hasText():
            self._notify_drag_indicator(hide=True)
            event.ignore()
            return
        var_names = self._extract_var_names_from_text(mime.text())
        # 检测目标是否已含所有拖入变量（用于"已存在"文案）
        already = bool(var_names) and all(name in self.curves for name in var_names)

        # 曲线来源拖回源 plot：直接拒绝（legend 来源保持既有语义，
        # 不在 hover 拦截，避免无关回归）
        if (
            mime.hasFormat(LEGEND_MIME_FORMAT)
            and active_legend_drag_origin() == "curve"
            and get_active_legend_drag_source(mime) is self
        ):
            self._notify_drag_indicator(hide=True)
            event.ignore()
            return

        modifiers = event.keyboardModifiers()
        copy_pressed = is_copy_modifier(modifiers)

        if mime.hasFormat(SHELF_MIME_FORMAT):
            # 暂存区来源：Alt=复制出，无修饰键=移出；判重策略是跳过，
            # 已存在时文案不能再承诺「释放以移动」（Blocking 4：分支须在 else 前）
            action = "复制" if copy_pressed else "移动"
            text_override = self._build_skip_indicator_text(var_names, action)
        elif mime.hasFormat(LEGEND_MIME_FORMAT):
            # legend/曲线来源：Alt=复制，无修饰键=移动，Shift 忽略。Ctrl/⌘ 不参与（选择/抓取专用）
            # 批量与曲线来源判重是 skip：已存在时文案不能承诺「释放以移动」。
            action = "复制" if copy_pressed else "移动"
            if is_active_legend_batch_drag() or active_legend_drag_origin() == "curve":
                text_override = self._build_skip_indicator_text(var_names, action)
            else:
                text_override = self._build_indicator_text(var_names, action, already)
        else:
            # 变量列表来源：Shift=替换，否则=添加
            shift_pressed = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            text_override = self._build_variable_drag_indicator_text(
                var_names, replace=shift_pressed, already=already
            )

        self._notify_drag_indicator(var_names, hide=False, indicator_text=text_override)
        if mime.hasFormat(SHELF_MIME_FORMAT) or mime.hasFormat(LEGEND_MIME_FORMAT):
            # 光标与文案一致：Alt 复制时不能继续显示「移动」光标
            event.setDropAction(
                Qt.DropAction.CopyAction if copy_pressed else Qt.DropAction.MoveAction
            )
            event.accept()
        else:
            event.acceptProposedAction()

    def dragEnterEvent(self, event):
        self._handle_drag_hover(event)

    def dragMoveEvent(self, event):
        self._handle_drag_hover(event)

    def dragLeaveEvent(self, event):
        self._notify_drag_indicator(hide=True)
        event.accept()

    def dropEvent(self, event):
        self._notify_drag_indicator(hide=True)
        host = self.window()
        reject = getattr(host, "reject_when_loading", None)
        if reject is not None and reject("拖入变量"):
            # 加载期旧 loader 随时被释放，此时建曲线会落在即将消失的数据上
            event.ignore()
            return
        mime = event.mimeData()
        try:
            var_names = parse_var_names_from_mimedata(mime)
        except Exception:
            logger.warning("解析拖入变量失败", exc_info=True)
            shift_pressed = bool(
                event.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier
            )
            QMessageBox.information(
                self,
                "提示",
                "拖入数据解析失败，"
                + (
                    "当前子图未更改。"
                    if shift_pressed
                    else "未添加变量。"
                ),
            )
            event.ignore()
            return

        if mime.hasFormat(SHELF_MIME_FORMAT):
            # 暂存区来源（带 text/plain 兼容层）必须先于 else 判定（Blocking 4），
            # 否则会被当成变量列表添加：无样式、无移出
            self._handle_shelf_drop(event, var_names)
        elif mime.hasFormat(LEGEND_MIME_FORMAT):
            self._handle_legend_drop(event, var_names)
        else:
            shift_pressed = bool(event.keyboardModifiers() & Qt.KeyboardModifier.ShiftModifier)
            if shift_pressed:
                # 先校验并备好可添加曲线，全部失败时原图完全不动。
                if not self.replace_variables_in_plot(var_names):
                    event.ignore()
                    return
            # 普通拖入 = 添加（统一路径：plot_variable 内部自动判断首绘/追加）
            elif len(var_names) > 1:
                from src.ui.undo_commands import (
                    CurveAddCommand,
                    push_asset_command,
                    snapshot_plot_assets,
                )

                before = snapshot_plot_assets(self)
                count_before = len(self.curves)
                self.add_variables_to_plot(var_names)
                added = len(self.curves) - count_before
                if added:
                    push_asset_command(
                        self.window(),
                        self,
                        before,
                        CurveAddCommand,
                        f"新增 {added} 条曲线",
                    )
            elif len(var_names) == 1:
                from src.ui.undo_commands import (
                    CurveAddCommand,
                    push_asset_command,
                    snapshot_plot_assets,
                )

                before = snapshot_plot_assets(self)
                existed = var_names[0] in self.curves
                self.plot_variable(var_names[0])
                if not existed and var_names[0] in self.curves:
                    push_asset_command(
                        self.window(),
                        self,
                        before,
                        CurveAddCommand,
                        f"新增曲线 {var_names[0]}",
                    )
            # var_names 为空时无操作

        event.acceptProposedAction()
        # 与 _notify_drag_indicator 的防御模式对齐：window() 非 MainWindow 时（如独立顶层/测试环境）无 layout_manager
        main_window = self.window()
        if main_window is not None and hasattr(main_window, 'layout_manager'):
            main_window.layout_manager.request_mark_stats_refresh()

    def _handle_legend_drop(self, event, var_names: list[str]):
        """legend 来源 drop：默认移动，Alt=复制（Shift 忽略，设计 §2.1/§3.3）。

        单变量走批量助手的 list-of-1 路径，但判重策略必须显式区分
        （Blocking 1：不能靠 len 判断单变量还是批量）：
        移动 = ``on_duplicate="ask"``（保留既有 question 确认窗）、
        复制 = ``"notify"``（保留既有 information 提示）、quiet=False。
        """
        # legend 拖拽恒为单变量（press 瞬间锁定单个锚点）；曲线来源可多变量，
        # 但其路由在下方批量分支先行拦截
        name = var_names[0] if var_names else None
        if name is None:
            event.ignore()
            return
        # 拖回原 plot：视为取消操作，不弹窗/不添加/不删除（复制/移动统一）。
        # 该早退只属于 legend 分支——暂存区拖回来源图是合法撤销，不得套用。
        source = get_active_legend_drag_source(event.mimeData())
        if source is not None and source is self:
            return
        # 样式继承：drop 时从源 plot 快照全量样式（颜色走 preferred_color
        # 通道，显隐经 _schedule_visibility_restore 幂等恢复）。source 已由
        # get_active_legend_drag_source 做过存活校验，source.curves 是纯
        # Python dict，无需再包 try/except。
        # 目标空图存在同名占位时占位色优先（既有复活规则），源色不生效。
        style = None
        if source is not None:
            src_ci = source.curves.get(name)
            if src_ci is not None:
                style = CurveStyleSnapshot.from_curve_info(src_ci)
        # 反转：无修饰键=移动，Alt=复制（Shift 忽略；Ctrl/⌘ 是选择/抓取专用）
        copy_pressed = is_copy_modifier(event.keyboardModifiers())

        # P1 多选批量 / 曲线来源：走 skip + quiet 批量协议（判重静默跳过并汇总）
        if is_active_legend_batch_drag() or active_legend_drag_origin() == "curve":
            self._handle_legend_batch_drop(
                event, var_names, source, copy_pressed
            )
            return

        remove_source_cb: Callable[[list[str]], None] | None = None
        if not copy_pressed and source is not None:
            def _remove_source(names_to_remove: list[str]) -> None:
                # 延迟一拍执行源端删除：dropEvent 调用栈内直接对源 scene
                # removeItem + setHtml 重建，存在 BSP 中间态与 paint 并发
                # 风险（项目历史踩坑）。singleShot(0) 晚于 drop 栈返回、
                # 仍早于源端 exec 返回（对象存活）
                def _deferred_remove(src=source, var=names_to_remove[0]):
                    try:
                        src.remove_variable_from_plot(var)
                    except RuntimeError:
                        logger.debug("legend 移动拖拽：源 plot 已销毁，跳过删除")

                QTimer.singleShot(0, _deferred_remove)

            remove_source_cb = _remove_source

        # 源已销毁 + 移动语义：无源可删，按复制处理并播报降级（§5.3）
        degraded = source is None and not copy_pressed
        result = self._transfer_curves(
            [name],
            style_map={name: style},
            on_duplicate="notify" if (copy_pressed or source is None) else "ask",
            remove_source_cb=remove_source_cb,
            quiet=False,
            batch=False,
        )
        # 第 6 轮 P2-33：单变量与批量同口径统一播报（含降级注记），
        # 不再仅 degraded 时出声、成功移动/复制静默。
        # 评审 B1：结果守卫与出区 _announce_transfer_result 同口径——
        # ask-合并（merged-only，源已删）恢复旧静默，不得错报「未搬运」。
        if result.added or result.skipped or result.failed:
            broadcast_transfer(
                self.window(),
                "copy" if copy_pressed else "move",
                result.added,
                src_label=self._plot_badge_label_for(source),
                dst_label=self._plot_badge_label(),
                skipped=result.skipped,
                failed=result.failed,
                degraded=degraded and bool(result.added),
            )
        # 落点成功：只清目标自己的旧选择（全 skip 时保持）
        if result.added:
            self._clear_own_selection()

    def _handle_legend_batch_drop(
        self, event, var_names: list[str], source: Any, copy_pressed: bool
    ) -> None:
        """P1 legend 多选批量拖拽：与暂存区出区共用 skip + quiet 批量协议。"""
        names = list(dict.fromkeys(var_names))
        style_map: dict[str, Any] = {}
        if source is not None:
            for name in names:
                ci = source.curves.get(name)
                if ci is not None:
                    style_map[name] = CurveStyleSnapshot.from_curve_info(ci)

        remove_source_cb: Callable[[list[str]], None] | None = None
        if not copy_pressed and source is not None:
            def _remove_source(names_to_remove: list[str]) -> None:
                def _make_remove(src: Any, var: str):
                    def _deferred_remove():
                        try:
                            src.remove_variable_from_plot(var)
                        except RuntimeError:
                            logger.debug(
                                "legend 批量移动：源 plot 已销毁，跳过删除"
                            )

                    return _deferred_remove

                for name in names_to_remove:
                    QTimer.singleShot(0, _make_remove(source, name))

            remove_source_cb = _remove_source

        degraded = source is None and not copy_pressed
        result = self._transfer_curves(
            names,
            style_map=style_map,
            on_duplicate="skip",
            quiet=True,
            batch=len(names) > 1,
            remove_source_cb=remove_source_cb,
        )
        broadcast_transfer(
            self.window(),
            "copy" if copy_pressed else "move",
            result.added,
            src_label=self._plot_badge_label_for(source),
            dst_label=self._plot_badge_label(),
            skipped=result.skipped,
            failed=result.failed,
            degraded=degraded and bool(result.added),
        )
        # 搬运成功落到本 plot：只清本 plot 自己的旧选择（不动源），
        # 全被 skip 时保持原选择，避免「什么都没发生却清选」
        if result.added:
            self._clear_own_selection()

    def land_shelf_entries(
        self,
        entries: list[Any],
        *,
        batch: bool | None = None,
        scene: bool = True,
        remove_entries_cb: Callable[[list[str]], None] | None = None,
    ) -> TransferResult:
        """把暂存条目落地到本图（不播报，不自行删托盘条目）。

        drop 与「退回原图」共用。``remove_entries_cb`` 由
        ``_transfer_curves`` 在 ``if result.added`` 守卫内调用——全 skipped /
        failed 时不得删除条目（那是剪切后曲线的唯一副本）。
        """
        live = [entry for entry in entries if not getattr(entry, "stale", False)]
        if not live:
            return TransferResult()
        return self._transfer_curves(
            [entry.var_name for entry in live],
            style_map={entry.var_name: entry for entry in live},
            on_duplicate="skip",
            quiet=True,
            batch=batch,
            scene=scene,
            remove_entries_cb=remove_entries_cb,
            action_label="暂存区落地",
        )

    def _handle_shelf_drop(self, event, var_names: list[str]):
        """暂存区来源 drop：无修饰=移出（条目消失）/ Alt=复制出（条目保留）。

        判重固定 skip + quiet（全程无模态）；失败条目不删源、不删托盘条目。
        拖回来源图是合法撤销：本函数不做「source is self」早退。
        """
        mime = event.mimeData()
        shelf = get_active_shelf_drag_source(mime)
        payload = parse_shelf_mime_payload(mime)
        if shelf is None or payload is None:
            # 托盘已关闭 / 拖拽上下文已失效：条目快照不可读，静默忽略
            event.ignore()
            return
        entries = [
            entry
            for entry in shelf.entries_for_keys(payload["keys"])
            if not entry.stale
        ]
        if not entries:
            event.ignore()
            return
        # 暂存区出区改了本图曲线集：栈里的旧命令一律作废（需求 §2.2 / FR8）
        from src.ui.undo_commands import clear_undo_stack

        clear_undo_stack(self.window(), "暂存区曲线入图")
        copy_mode = is_copy_modifier(event.keyboardModifiers())

        def _remove_entries(added_names: list[str]) -> None:
            # 只删成功入图的条目，按 key 精确删除（防同名重入误删）
            added_set = set(added_names)
            shelf.remove_entries(
                [entry.key for entry in entries if entry.var_name in added_set]
            )

        result = self.land_shelf_entries(
            entries,
            batch=len(entries) > 1,
            remove_entries_cb=None if copy_mode else _remove_entries,
        )
        self._announce_transfer_result(result, copy_mode=copy_mode)
        event.acceptProposedAction()

    def _transfer_curves(
        self,
        names: list[str],
        *,
        style_map: dict[str, Any] | None = None,
        on_duplicate: str = "skip",
        remove_source_cb: Callable[[list[str]], None] | None = None,
        remove_entries_cb: Callable[[list[str]], None] | None = None,
        quiet: bool = True,
        batch: bool | None = None,
        scene: bool = True,
        action_label: str = "移动",
        visibility_now: bool = False,
        sync_min_xrange: bool = True,
    ) -> TransferResult:
        """曲线搬运共享助手（legend list-of-1 / 暂存区 / P1 批量共用）。

        Args:
            names: 待搬运变量名（保序）
            style_map: 变量名 → 样式快照（含 color/visible/draw_mode/
                symbol_policy/draw_mode_source；缺省按默认样式落地）
            on_duplicate: 判重策略，**显式传入、不得靠 len 推断**：
                "ask"（单变量 legend 移动，确认后合并）/ "notify"
                （单变量 legend 复制，提示后跳过）/ "skip"（批量/暂存区，
                静默跳过并汇总播报）
            remove_source_cb: 成功搬运（含确认合并）后调用，参数为变量名列表
            remove_entries_cb: 成功搬运后调用（暂存区移出用）
            quiet: 批量/暂存区传 True——失败不弹模态框
            batch: 是否包 ``_batch_adding`` 批量收尾；None 时按 len(names)>1
            scene: ``False`` 供非活动页落地（暂存区退回原图）：首绘跳过
                场景尾，收尾由 ``_finalize_batch_add(scene=False)`` 独占。
                此时强制 batch=True，避免单条路径绕过收尾。
            action_label: 仅日志语义，保留调用语境
            visibility_now: ``True`` 供整页复制：隐藏色就地落地（写
                ``ci.visible`` + ``setVisible``），不排 0ms 定时器——保证
                随后的 ``_finalize_batch_add`` 计算 Y/图例时已排除隐藏曲线
            sync_min_xrange: 透传给 ``_finalize_batch_add``；整页复制传
                ``False``，由调用方在所有格子完成后统一同步一次

        Returns:
            TransferResult（added / merged / skipped / failed）
        """
        if on_duplicate not in ("ask", "notify", "skip"):
            raise ValueError(f"非法判重策略: {on_duplicate!r}")
        style_map = style_map or {}
        result = TransferResult(requested=list(names))
        if batch is None:
            batch = len(names) > 1
        if not scene:
            # 场景收尾必须由 _finalize_batch_add(scene=False) 独占：
            # 单条路径不进批量尾巴，会把场景写回隐藏页
            batch = True
        # P1-4（第 5 轮）：scene=False（隐藏页退回/落地）必须锁住整条
        # range-change → 交互防抖 → 游标刷新链（_update_axes_for_multi_curve
        # 无条件跑，sigRangeChanged 会进 event_handler）。与 reload 的
        # replots_after_loading 置 _is_updating_data 同纪律；try/finally 复位。
        prev_updating = getattr(self, "_is_updating_data", False)
        if not scene:
            self._is_updating_data = True
        try:
            if batch:
                self._batch_adding = True
            for name in names:
                # 前置判重而非依赖 plot_variable 返回值：后者无法区分
                # "重复拒绝"与"数据校验失败"，校验失败时绝不能触发源端删除
                if name in self.curves:
                    decision = self._resolve_duplicate_transfer(
                        name, on_duplicate
                    )
                    if decision == "merge":
                        result.merged.append(name)
                    else:
                        result.skipped.append(name)
                    continue

                style = style_map.get(name)
                preferred_color = getattr(style, "color", None) or None
                added = self.plot_variable(
                    name,
                    show_duplicate_warning=False,
                    preferred_color=preferred_color,
                    quiet=quiet,
                    scene=scene,
                )
                if not added:
                    result.failed.append(name)
                    continue
                result.added.append(name)
                self._apply_transfer_style(
                    name, style, visibility_now=visibility_now
                )

            if batch and result.added:
                # 唯一权威收尾：补偿批量模式跳过的 header/轴/vline/密度，
                # 合并 emit（不逐条触发 legend/编辑器重建）。scene=False
                # 时改走信号阻断 + 标脏，场景留到切页 restore_scene。
                self._multi_curve_manager._finalize_batch_add(
                    scene=scene, sync_min_xrange=sync_min_xrange
                )
        except Exception:
            if result.added:
                try:
                    removed = self.remove_variables_from_plot(list(result.added))
                    if removed:
                        self.curves_changed.emit()
                except Exception:
                    logger.exception("曲线搬运失败后回滚目标资产失败")
            raise
        finally:
            if batch:
                self._batch_adding = False
            if not scene:
                self._is_updating_data = prev_updating

        if batch and result.added:
            self.curves_changed.emit()
            if not quiet:
                self._multi_curve_manager._announce_auto_step(
                    result.added, batch=True
                )

        if result.added or result.merged:
            # 搬运改了源图与目标图的曲线集，栈里的旧命令全部作废（需求 FR8）
            from src.ui.undo_commands import clear_undo_stack

            clear_undo_stack(self.window(), f"{action_label}曲线")
        if remove_source_cb is not None:
            victims = list(result.added) + list(result.merged)
            if victims:
                remove_source_cb(victims)
        if remove_entries_cb is not None and result.added:
            remove_entries_cb(list(result.added))
        logger.debug(
            "[TRANSFER] %s: requested=%s added=%s merged=%s skipped=%s failed=%s",
            action_label, result.requested, result.added, result.merged,
            result.skipped, result.failed,
        )
        return result

    def copy_curves_from(
        self, source: Any, *, action_label: str = "复制绘图页"
    ) -> TransferResult:
        """把 ``source`` 的曲线与占位按样式快照复制到本图。

        调用前提：本图属于**非活动页**（``scene=False`` 的批量路径）。
        顺序对齐 reload：先 demote 占位（让收尾的图例包含占位行）→ 再批量
        画曲线（可见性就地落地、抑制逐格 minXRange 同步）→ 纯占位格补刷。

        保真范围：颜色/可见性/绘制方式(+来源)/symbol 策略/线型预设/显示名/
        线性换算；曲线名顺序按源 ``curves`` 插入序。
        """
        invalid_src = dict(getattr(source, "invalid_curves", {}) or {})
        # 1) 占位先落地。源页 curves 与 invalid_curves 互斥，故下方 names
        #    不会命中刚建立的占位（不会触发 _consume_invalid_ref 复活）。
        #    包 _batch_adding 与隐藏页模板/reload 的既有纪律对齐（占位本身
        #    不花 header/Y；这里只防被复用到非空目标格）。
        prev_batch = getattr(self, "_batch_adding", False)
        self._batch_adding = True
        try:
            for name, ref in invalid_src.items():
                if name in self.curves:
                    continue
                self.demote_to_invalid(
                    name,
                    getattr(ref, "color", INVALID_CURVE_COLOR)
                    or INVALID_CURVE_COLOR,
                    bool(getattr(ref, "visible_preference", True)),
                    display_name=getattr(ref, "display_name", "") or "",
                    factor=float(getattr(ref, "factor", 1.0)),
                    offset=float(getattr(ref, "offset", 0.0)),
                    symbol_policy=getattr(ref, "symbol_policy", SYMBOL_POLICY_AUTO),
                    line_preset=getattr(ref, "line_preset", LINE_PRESET_AUTO)
                    or LINE_PRESET_AUTO,
                )
        finally:
            self._batch_adding = prev_batch

        # 2) 曲线批量复制（保序）
        names = list(getattr(source, "curves", {}) or {})
        style_map = {
            name: CurveStyleSnapshot.from_curve_info(source.curves[name])
            for name in names
        }
        result = self._transfer_curves(
            names,
            style_map=style_map,
            on_duplicate="skip",
            quiet=True,
            scene=False,
            action_label=action_label,
            visibility_now=True,
            sync_min_xrange=False,
        )

        # 3) 纯占位格：transfer 无 added 时不 finalize/emit，这里补一次
        if invalid_src and not result.added:
            self._update_header_for_curves()
            self.curves_changed.emit()

        # 4) 颜色游标只增不减：复制页后续新加曲线的取色与源页同轨
        self.current_color_index = max(
            int(getattr(self, "current_color_index", 0)),
            int(getattr(source, "current_color_index", 0)),
        )
        return result

    def _resolve_duplicate_transfer(self, name: str, on_duplicate: str) -> str:
        """目标已含变量时的判重决策 → "skip" / "merge"。

        - skip：静默跳过（暂存区/批量）
        - notify：弹 information 提示后跳过（单变量 legend 复制）
        - ask：弹 question 确认，Yes 表示「从源 plot 移除」→ merge
        """
        if on_duplicate == "skip":
            return "skip"
        if on_duplicate == "notify":
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.information(self, "提示", f"变量 {name} 已在绘图中")
            return "skip"
        from PySide6.QtWidgets import QMessageBox

        reply = QMessageBox.question(
            self, "移动确认",
            f"变量 {name} 已在目标绘图中。\n是否从源 plot 移除该变量？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return "merge" if reply == QMessageBox.StandardButton.Yes else "skip"

    def _apply_transfer_style(
        self, name: str, style: Any, *, visibility_now: bool = False
    ) -> None:
        """把快照样式落到目标曲线（颜色已由 preferred_color 通道传入）。

        Blocking 2：``apply_curve_draw_mode`` 会把 ``draw_mode_source`` 强制
        钉成 'user'，落完必须回写快照值，否则 'auto' 被误钉、改变 reload
        后行为；整批的 emit 合并由 ``_batch_adding`` 抑制 + 收尾统一 emit。
        ``visibility_now=True`` 供整页复制：隐藏态就地落地，不排延迟定时器。
        """
        if style is None:
            return
        ci = self.curves.get(name)
        if ci is None:
            return
        mcm = self._multi_curve_manager

        want_mode = getattr(style, "draw_mode", None)
        want_source = getattr(style, "draw_mode_source", None)
        if want_mode and (
            getattr(ci, "draw_mode", DRAW_MODE_AUTO) != want_mode
            or (
                want_source is not None
                and getattr(ci, "draw_mode_source", None) != want_source
            )
        ):
            if mcm.apply_curve_draw_mode(name, want_mode):
                ci = self.curves.get(name)
                if ci is not None and want_source is not None:
                    ci.draw_mode_source = want_source

        want_policy = getattr(style, "symbol_policy", None)
        if (
            want_policy
            and getattr(ci, "symbol_policy", SYMBOL_POLICY_AUTO) != want_policy
        ):
            mcm.apply_curve_symbol_policy(name, want_policy)

        want_preset = getattr(style, "line_preset", None)
        if want_preset and getattr(ci, "line_preset", "auto") != want_preset:
            mcm.apply_curve_line_preset(name, want_preset)

        # 编辑器强化轮 D3/D6：显示名/换算随快照落地（共享入口，同值 no-op；
        # 批量窗口内入口自行抑制 emit/播报）
        want_dn = getattr(style, "display_name", "") or ""
        if want_dn != getattr(ci, "display_name", ""):
            mcm.apply_curve_display_name(name, want_dn)
        want_f = getattr(style, "factor", 1.0)
        want_o = getattr(style, "offset", 0.0)
        if (want_f, want_o) != (
            getattr(ci, "factor", 1.0), getattr(ci, "offset", 0.0)
        ):
            # 搬运不抢目标图视野：单条搬运 batch=False 也会走到这里（P1-5）
            mcm.apply_curve_transform(name, want_f, want_o, allow_y_rescue=False)

        if getattr(style, "visible", True) is False:
            if visibility_now:
                # 整页复制：就地落地。_schedule_visibility_restore 是 0ms
                # 定时器，会让随后的 _finalize_batch_add 把隐藏曲线计入 Y/图例
                ci_now = self.curves.get(name)
                if ci_now is not None:
                    ci_now.visible = False
                    curve_now = getattr(ci_now, "curve", None)
                    if curve_now is not None:
                        try:
                            curve_now.setVisible(False)
                        except Exception:
                            logger.debug(
                                "复制落地可见性失败: %s", name, exc_info=True
                            )
            else:
                self._schedule_visibility_restore(name, False)

    def _plot_badge_label(self) -> str:
        """反算本图徽章「页N·图M」（播报用；不可用返回空串）。"""
        return self._plot_badge_label_for(self)

    def _plot_badge_label_for(self, plot_widget: Any) -> str:
        """反算指定 plot 的「页N·图M」徽章（来源/目标播报共用）。"""
        page = getattr(plot_widget, "page", None)
        host = self.window()
        if page is None or host is None:
            return ""
        try:
            page_index = host.page_index(page)
            plot_index = next(
                (
                    index
                    for index, container in enumerate(page.plot_widgets)
                    if getattr(container, "plot_widget", None) is plot_widget
                ),
                -1,
            )
        except Exception:
            return ""
        if page_index < 0 or plot_index < 0:
            return ""
        return f"页{page_index + 1}·图{plot_index + 1}"

    def _announce_transfer_result(
        self, result: TransferResult, *, copy_mode: bool
    ) -> None:
        """出区搬运结果统一播报（成功/判重跳过/失败汇总成一条）。"""
        if not (result.added or result.skipped or result.failed):
            return
        broadcast_transfer(
            self.window(),
            "copy" if copy_mode else "move",
            result.added,
            src_label="暂存区",
            dst_label=self._plot_badge_label(),
            skipped=result.skipped,
            failed=result.failed,
        )

    def _schedule_visibility_restore(self, var_name: str, want: bool) -> None:
        """legend 拖拽后的显隐继承（方案 A Step 2）：延迟一拍幂等恢复。

        - singleShot(0)：与源端删除同构，避开 dropEvent 调用栈内的场景
          BSP 中间态与 paint 并发（项目历史踩坑）。
        - 幂等比对：目标可能因"同名占位复活"（visible_preference=False）
          本已隐藏，无条件 toggle 会把隐藏态翻成可见；visible 一致直接返回。
        - toggle_curve_visibility_by_name 在 curve 不在场景中时走
          _recreate_curve；第 6 轮批次 B 已让重建钉住恢复 visible/policy，
          隐藏态不再丢失（原「已知限制」注记随修复消除）。
        """
        def _restore(target=self, var=var_name):
            try:
                ci = target.curves.get(var)
                if ci is None or ci.visible == want:
                    return
                # P1-4（第 5 轮）：延迟一拍落地时目标页可能已切走（隐藏）。
                # toggle 尾部的 update_cursor_label 会写隐藏页场景，须与
                # _transfer_curves(scene=False) 同纪律置数据锁；可见页不锁。
                page = getattr(target, "page", None)
                host = target.window()
                hidden = (
                    page is not None
                    and host is not None
                    and getattr(host, "current_page", None) is not page
                )
                prev = getattr(target, "_is_updating_data", False)
                if hidden:
                    target._is_updating_data = True
                try:
                    target._multi_curve_manager.toggle_curve_visibility_by_name(
                        var, is_user=False
                    )
                finally:
                    if hidden:
                        target._is_updating_data = prev
                        # 评审 N-D：游标刷新被锁跳过，显式置脏保证激活补建
                        target.mark_dirty_for_activation()
            except RuntimeError:
                logger.debug("legend 拖拽：目标 plot 已销毁，跳过显隐恢复")

        QTimer.singleShot(0, _restore)

    def add_variables_to_plot(self, var_names: list[str]):
        """批量添加变量到当前绘图区 → 委托到 MultiCurveManager"""
        if not var_names:
            return
        prev_count = len(self.curves)
        self._multi_curve_manager.add_variables_to_plot(var_names)
        # 仅多变量分支 emit（len==1 时内部调 plot_variable，由后者 emit，避免双 emit）
        if len(var_names) > 1:
            cur_count = len(self.curves)
            if cur_count != prev_count:
                self.curves_changed.emit()

    def replace_variables_in_plot(self, var_names: list[str]) -> bool:
        """Shift 拖入专用：校验通过后才清空并替换当前子图。"""
        success = self._multi_curve_manager.replace_variables_in_plot(var_names)
        if success:
            # 单变量替换也走批量提交，必须显式通知编辑器/搜索栏刷新。
            self.curves_changed.emit()
        return success

    def _validate_plot_data(self, var_name: str) -> tuple[bool, str]:
        """验证绘图数据的有效性 → 委托到 PlotDataManager"""
        return self._plot_data_manager._validate_plot_data(var_name)

    def _get_x_data_for_variable(self, y_len: int) -> np.ndarray:
        return np.arange(1, y_len + 1, dtype=np.float32)

    def _prepare_plot_data(self, var_name: str) -> tuple[bool, str, np.ndarray, np.ndarray, str]:
        """准备绘图数据 → 委托到 PlotDataManager"""
        return self._plot_data_manager._prepare_plot_data(var_name)

    def plot_variable(
        self,
        var_name: str,
        show_duplicate_warning: bool = True,
        preferred_color: str | None = None,
        quiet: bool = False,
        scene: bool = True,
    ) -> bool:
        """绘制变量到图表 → 委托到 PlotDataManager

        quiet=True 供 reload/模板套用等程序化批量路径使用：失败不弹
        模态框（调用方负责降级为占位并汇总播报），只落日志。
        scene=False 供非活动页数据重建（暂存区退回原图）：空图首绘
        跳过场景尾，收尾交给 _finalize_batch_add(scene=False)。
        """
        success = self._plot_data_manager.plot_variable(
            var_name,
            show_duplicate_warning,
            preferred_color,
            quiet=quiet,
            scene=scene,
        )
        return self._finish_plot_variable_wrapper(success)

    def plot_variable_prepared(
        self,
        prepared,
        *,
        show_duplicate_warning: bool = True,
        preferred_color: str | None = None,
        quiet: bool = False,
        scene: bool = True,
    ) -> bool:
        """用 PreparedVariableData 首绘/追加（异步提交路径，不重跑准备）。

        信号语义与 plot_variable 包装层完全一致：仅首绘分支 emit
        curves_changed；成功后 notify_source_candidate("曲线")。
        """
        success = self._plot_data_manager.plot_prepared_variable(
            prepared,
            show_duplicate_warning=show_duplicate_warning,
            preferred_color=preferred_color,
            quiet=quiet,
            scene=scene,
        )
        return self._finish_plot_variable_wrapper(success)

    def _finish_plot_variable_wrapper(self, success: bool) -> bool:
        # 仅首绘分支 emit（委托给 add_variable_to_plot 时由后者 emit，避免双 emit）；
        # 批量搬运窗口内抑制逐条 emit，由 _transfer_curves 收尾统一发一次
        if (
            success
            and len(self.curves) == 1
            and not getattr(self, "_batch_adding", False)
        ):
            self.curves_changed.emit()
        if success and not getattr(self, "_batch_adding", False):
            self.notify_source_candidate("曲线")
        return success

    def _compute_valid_min_max(self, values) -> tuple[float | None, float | None]:
        """Safely compute min/max ignoring NaN/INF values → 委托到 PlotDataManager"""
        return self._plot_data_manager._compute_valid_min_max(values)

    def _get_y_range_in_x_window(self, x_values: np.ndarray, y_values: np.ndarray, x_min: float, x_max: float):
        """计算在指定x轴范围内的y值范围 → 委托到 PlotDataManager"""
        return self._plot_data_manager._get_y_range_in_x_window(x_values, y_values, x_min, x_max)
    
    def _reset_plot_limits(self):
        """重置绘图限制 → 委托到 AxisManager"""
        self._axis_manager._reset_plot_limits()

    def _clear_plot_data(self, clear_invalid: bool = False, *, strict: bool = False):
        """清除绘图数据 → 委托到 PlotDataManager"""
        self._plot_data_manager._clear_plot_data(
            clear_invalid=clear_invalid, strict=strict
        )
        self.curves_changed.emit()
        self.notify_source_candidate("曲线")

    def clear_plot_item(self, clear_invalid: bool = False, *, strict: bool = False):
        """清除绘图项 → 委托到 PlotDataManager

        ``clear_invalid`` 缺省 False：reload 路径保留占位跨清空存活；
        模板应用 / 用户显式清空传 True（完整还原，不留孤儿占位，§4.3）。
        ``strict=True`` 仅供 Shift 替换：失败抛给调用方做局部回滚。
        """
        from src.ui.plot_add_coordinator import cancel_pending_for_plot

        # 内容作废在先：取消该子图的在途异步添加，并作废清空前排队的延迟提交
        cancel_pending_for_plot(self.window(), self)
        self._clear_epoch = getattr(self, "_clear_epoch", 0) + 1
        self._plot_data_manager.clear_plot_item(
            clear_invalid=clear_invalid, strict=strict
        )
        self.curves_changed.emit()
        self.notify_source_candidate("曲线")

    def demote_to_invalid(
        self, var_name: str, color: str, visible_preference: bool = True,
        *, display_name: str | None = None,
        factor: float | None = None, offset: float | None = None,
        symbol_policy: str | None = None,
        line_preset: str | None = None,
        style: CurveStyle | None = None,
    ) -> None:
        """把不可绘制的变量降级为失效占位 → 委托到 PlotDataManager（不 emit）"""
        self._plot_data_manager.demote_to_invalid(
            var_name, color, visible_preference,
            display_name=display_name, factor=factor, offset=offset,
            symbol_policy=symbol_policy,
            line_preset=line_preset,
            style=style,
        )

    def clear_current_plot(self) -> None:
        """清当前子图 + 播报（右键菜单与双击中键两个用户入口共用）。

        与 clear_plot_item 的分工：只有"用户主动清当前子图"才走这里；模板应用
        （plot_config_manager）、Shift 拖入替换、重载重建仍直接调
        clear_plot_item 或替换助手，那些路径各有自己的说法，不该被这句播报认领。
        标记统计刷新仍由各调用点自理（本函数只管清 + 播报）。
        用户显式清空连带清占位（clear_invalid=True，§7），不留孤儿资产。
        清空同时作废该子图在途的异步添加与排队中的延迟提交（经
        clear_plot_item 中心钩子取消并递增 ``_clear_epoch``）。
        """
        cleared = len(self.curves)  # 必须在清之前取
        # D4（review M1）：用户主动清当前子图 → 自动解锁+播报。clear_plot_item
        # 还被模板/reload 重建复用，但那些路径各自入口先解锁（此处 no-op）；
        # 没清到曲线时数据域未变，冻结窗口仍有效，不解锁
        if cleared:
            unlock = getattr(self.window(), "set_x_axis_locked", None)
            if unlock is not None:
                unlock(False, reason="绘图已清除")
        self.clear_plot_item(clear_invalid=True)
        # 清空子图是结构性动作（需求 FR8）：不入撤销栈，旧命令一律作废
        from src.ui.undo_commands import clear_undo_stack

        clear_undo_stack(self.window(), "清空当前子图")
        if self.plot_context:
            self.plot_context.announce_cleared("已清除当前子图", cleared)

    def remove_variable_from_plot(self, var_name: str, *, emit_changed: bool = True) -> bool:
        """从 plot 移除单个变量 → 委托到 PlotDataManager"""
        return self._plot_data_manager.remove_variable_from_plot(
            var_name, emit_changed=emit_changed
        )

    def remove_variables_from_plot(self, var_names: list[str]) -> list[str]:
        """批量移除变量（不 emit，调用方按需触发）→ 委托到 PlotDataManager"""
        return self._plot_data_manager.remove_variables_from_plot(var_names)

    def _finalize_batch_add(self, **kwargs):
        """批量添加收尾补偿（唯一权威实现）→ 委托到 MultiCurveManager"""
        self._multi_curve_manager._finalize_batch_add(**kwargs)

    def add_variable_to_plot(self, var_name: str, x_values: np.ndarray = None, y_values: np.ndarray = None,
                             y_format: str = None, skip_existence_check: bool = False,
                             show_duplicate_warning: bool = True, preferred_color: str | None = None,
                             quiet: bool = False, announce_step: bool = True,
                             initial_mode: str | None = None,
                             original_index: np.ndarray | None = None) -> bool:
        """添加变量到多曲线绘图 → 委托到 MultiCurveManager

        quiet=True 供 reload/模板套用等程序化批量路径使用：失败不弹
        模态框（调用方负责降级为占位并汇总播报），只落日志。
        announce_step=False 供程序化重建（_recreate_curve）抑制
        枚举自动阶梯的状态栏播报。
        initial_mode / original_index 仅供异步提交内部传入 prepared 数据，
        跳过 decide_initial_draw_mode 与 x 反算；公共调用默认 None 行为不变。
        """
        success = self._multi_curve_manager.add_variable_to_plot(
            var_name, x_values, y_values, y_format,
            skip_existence_check, show_duplicate_warning, preferred_color,
            quiet=quiet, announce_step=announce_step,
            initial_mode=initial_mode,
            original_index=original_index,
        )
        # 仅成功添加才 emit；批量窗口内抑制逐条 emit，由批量收尾统一
        # 发一次（Blocking 2：避免 N 条曲线 ≈3N 次 legend/编辑器重建）
        if success and not getattr(self, "_batch_adding", False):
            self.curves_changed.emit()
        return success

    def _update_header_for_curves(self):
        """统一的 header 更新 → 委托到 MultiCurveManager"""
        self._multi_curve_manager._update_header_for_curves()

    def update_legend(self):
        """更新图例显示 → 委托到 MultiCurveManager"""
        self._multi_curve_manager.update_legend()
    
    def toggle_curve_visibility_by_name(self, var_name, *, is_user: bool = True):
        """通过变量名切换曲线可见性 → 委托到 MultiCurveManager

        ``is_user=False`` 为程序化调用：不入撤销栈（返回值 None）。
        """
        return self._multi_curve_manager.toggle_curve_visibility_by_name(
            var_name, is_user=is_user
        )

    def solo_curve_visibility(self, var_name: str) -> bool:
        """仅显示指定曲线 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager.solo_curve_visibility(var_name)

    def show_all_curves(self) -> bool:
        """恢复所有曲线可见 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager.show_all_curves()

    def can_solo(self, var_name: str) -> bool:
        """「仅显示此变量」是否生效 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager.can_solo(var_name)

    def can_show_all(self) -> bool:
        """「显示全部变量」是否生效 → 委托到 MultiCurveManager"""
        return self._multi_curve_manager.can_show_all()

    def _recreate_curve(self, var_name):
        """重新创建失效的曲线 → 委托到 MultiCurveManager"""
        self._multi_curve_manager._recreate_curve(var_name)
    
    def _on_legend_anchor_clicked(self, url):
        """Legend 锚点点击 → 委托到 MultiCurveManager"""
        self._multi_curve_manager._on_legend_anchor_clicked(url)
    
    def _update_axes_for_multi_curve(
        self, update_x_range: bool = False, *, allow_y_expand: bool = True
    ):
        """为多曲线更新坐标轴范围 → 委托到 MultiCurveManager"""
        self._multi_curve_manager._update_axes_for_multi_curve(
            update_x_range, allow_y_expand=allow_y_expand
        )

    def open_variable_editor(self):
        """打开绘图变量编辑器（唯一实现）。

        双击绘图区、ViewBox 右键菜单（request_variable_editor 信号）、
        legend 右键菜单三路均调本方法，避免多份构造逻辑漂移。
        非模态 Tool 窗口：真实对话框按 plot 去重激活（D1），已打开时直接
        置前；不同 plot 新建实例并错位级联。monkeypatch 替身类保持每次新建。
        """
        dialog_cls = globals().get("PlotVariableEditorDialog")
        if dialog_cls is None:
            dialog_cls = __getattr__("PlotVariableEditorDialog")

        from src.ui.plot_variable_editor import (
            PlotVariableEditorDialog as _RealEditorDialog,
            find_open_editor_for,
        )

        if dialog_cls is _RealEditorDialog:
            existing = find_open_editor_for(self)
            if existing is not None:
                if existing.isMinimized():
                    existing.showNormal()
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return existing

        dialog = dialog_cls(self, self.window())
        dialog.show_initial()
        return dialog

    # ---------------- 双击轴弹出对话框 ----------------
    def _is_pos_over_legend(self, view_pos) -> bool:
        """位置是否落在图例 proxy 内（中键双击清空护栏的几何判定）。

        view 层 mouseDoubleClickEvent 先于 scene 分发（T0 探针实证：
        tmp/2026-11-12/probe_legend_middle_button.py，图例上中键双击
        会清空本格），故中键清空前先查位置：图例区内交回 super() 走
        scene→proxy 链，由 LegendTextBrowser 就地终结（中键删除手势）。

        注意该几何会随内容变化：中键单击删除条目后图例立即变矮，所以
        双击判定不能只用当前位置，还要并上按下瞬间的命中结果
        （_mid_press_over_legend，见 mouseDoubleClickEvent）。
        """
        proxy = self.legend_label.graphicsProxyWidget()
        if proxy is None:
            return False
        scene_pos = self.mapToScene(view_pos)
        return proxy.boundingRect().contains(proxy.mapFromScene(scene_pos))

    def mouseDoubleClickEvent(self, event):
        # 双击会打开编辑器/轴对话框：先取消可能悬着的长按抬框
        self._cancel_lift(restore_cursor=True)
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            super().mouseDoubleClickEvent(event)
            return
        from src.ui.dialogs.axis import AxisDialog

        if event.button() == Qt.MouseButton.MiddleButton:
            # 图例区内中键手势归图例（快速删除），不清空本格。
            # 判定 = 本次按下命中 ∪ 当前位置命中：双击序列的第一次
            # release 已在 singleShot 里删掉条目并使图例变矮，到 dblclick
            # 时同一坐标可能已落在图例矩形之外（多行图例实测可复现），
            # 只看当前位置会误清空整格。
            pressed_over_legend = self._mid_press_over_legend
            self._mid_press_over_legend = False  # 一次手势只消费一次
            if pressed_over_legend or self._is_pos_over_legend(
                event.position().toPoint()
            ):
                super().mouseDoubleClickEvent(event)
                return
            self.clear_current_plot()
            self.window().layout_manager.request_mark_stats_refresh(immediate=True)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                # ⌘/Ctrl 专属曲线选择：首击未命中后原地补点会被 Qt 合成双击，
                # 不得因此弹编辑器/轴对话框（选择手势交回基类，不在此消费）
                super().mouseDoubleClickEvent(event)
                return
            scene_pos = self.mapToScene(event.pos())
            
            # 获取坐标轴区域
            y_axis_rect_scene = self.axis_y.mapToScene(self.axis_y.boundingRect()).boundingRect()
            x_axis_rect_scene = self.axis_x.mapToScene(self.axis_x.boundingRect()).boundingRect()
            
            # 获取绘图区域的实际范围（排除坐标轴区域）- 使用view_box而不是plot_item
            view_box_rect = self.view_box.boundingRect()
            view_box_rect_scene = self.view_box.mapToScene(view_box_rect).boundingRect()
            
            # 缩小X轴检测区域，只检测X轴标签区域（底部部分）
            x_axis_label_rect = QRectF(x_axis_rect_scene.left(), x_axis_rect_scene.bottom() - 30, x_axis_rect_scene.width(), 30)
            
            # 优先检测X轴标签区域（最具体）
            if x_axis_label_rect.contains(scene_pos):
                dialog = AxisDialog(self.axis_x, self.view_box, "X", self)
                try:
                    if dialog.exec():
                        min_val, max_val = self.view_box.viewRange()[0]
                        # 广播限本页（多页设计 §6.2：XLink 只在页内，隐藏页
                        # 的范围由切页跟随管理）；findChildren 会命中所有页。
                        page = getattr(self, "page", None)
                        if page is not None:
                            views = [
                                container.plot_widget
                                for container in page.plot_widgets
                                if getattr(container, "plot_widget", None) is not None
                            ]
                        else:
                            views = self.window().findChildren(DraggableGraphicsLayoutWidget)
                        for view in views:
                            view.set_xrange_with_link_handling(xmin=min_val, xmax=max_val, padding=DEFAULT_PADDING_VAL_X)
                            view.plot_item.update()
                finally:
                    dialog.deleteLater()
                return
            # 然后检测绘图区域（在检测Y轴之前）
            elif view_box_rect_scene.contains(scene_pos):
                # 双击绘图区域（网格内部），弹出变量编辑器（统一入口）
                self.open_variable_editor()
                return
            # 最后检测Y轴区域（最后兜底）
            elif y_axis_rect_scene.contains(scene_pos):
                dialog = AxisDialog(self.axis_y, self.view_box, "Y", self)
                try:
                    if dialog.exec():
                        self.plot_item.update()
                finally:
                    dialog.deleteLater()
                return
        return super().mouseDoubleClickEvent(event)

    def _curve_click_press_candidate(self, event):
        """press 侧点击起点判定：左键 + 无 Shift + 在绘图区内 + 不在图例内。

        不满足任一条即返回 None（清空记录）。区域校验与 release 侧对齐，
        构成跨区误触的双保险：图例上的 press 也会先到 widget 层，且图例区
        与 vb 区相邻、startDragDistance=10，"press 落图例/轴区、release
        移 ≤10px 进绘图区"几何可达（评审 B3）。
        Shift 留给框选缩放专属（R4），中键/右键不留陈旧记录（评审 N2）。
        """
        if event.button() != Qt.MouseButton.LeftButton:
            return None
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return None
        pos = event.position().toPoint()
        if self._is_pos_over_legend(pos):
            return None
        if not self.view_box.sceneBoundingRect().contains(self.mapToScene(pos)):
            return None
        return pos

    def _handle_curve_click_release(self, event) -> None:
        """左键无位移 release → 曲线选择手势（选择只由 ⌘/Ctrl 触发）。

        调用前 super().mouseReleaseEvent 已先行完成 ViewBox 平移收尾，
        本方法不 accept、不拦截，故左键拖拽平移零影响。判定顺序：
        左键 → 有 press 记录 → 位移 < startDragDistance → release 仍在
        绘图区内 → 命中检测 → 手势分派 → 两投影收口。

        手势语义：裸单击命中=无操作；Ctrl/⌘+命中=toggle（复用 legend 的
        ``_toggle_legend_selection``）；裸单击空白=清空本页选择；
        Ctrl/⌘+空白=保持。修饰键取 press 时刻快照，选择变化不 emit
        curves_changed。
        """
        from src.ui.widgets.multi_curve_manager import hit_test_curve

        press_pos = self._curve_click_press_pos
        self._curve_click_press_pos = None
        if self._suppress_curve_click:
            # QDrag 消费 release 后的兜底：本次不是点击
            self._suppress_curve_click = False
            return
        if event.button() != Qt.MouseButton.LeftButton or press_pos is None:
            return
        release_pos = event.position().toPoint()
        if (release_pos - press_pos).manhattanLength() >= QApplication.startDragDistance():
            return  # 是拖拽（平移/搬运）不是点击
        scene_pos = self.mapToScene(release_pos)
        if not self.view_box.sceneBoundingRect().contains(scene_pos):
            return
        if self._is_pos_over_legend(release_pos):
            return

        name = hit_test_curve(self, scene_pos)
        ctrl = bool(getattr(self, "_curve_click_ctrl", False))
        label = self.legend_label
        if name is not None:
            if not ctrl:
                return  # 裸单击曲线：无操作（选择只由 ⌘/Ctrl 触发）
            toggle = getattr(label, "_toggle_legend_selection", None)
            selection = getattr(self, "_legend_selection", None)
            if not callable(toggle) or selection is None:
                return
            toggle(name)
            # toggle 无返回值 → 按事后成员判定 select/deselect
            action = "select" if name in selection else "deselect"
            self._refresh_selection_projections()
            announce_selection(self, action, name)
            return
        if ctrl:
            return  # Ctrl/⌘+空白：选择保持（与 legend 口径一致）
        # 裸单击空白：清空本页选择（可能持有者在同页另一个 plot 上）
        cleared = self.clear_page_selection()
        self._refresh_selection_projections()
        if cleared:
            announce_selection(self, "clear")

    def mousePressEvent(self, event):
        # 每次左键 press 顶部清零兜底位：QDrag 永久消费 release 时，
        # 只靠 release 清会吞掉下一次正常点击
        if event.button() == Qt.MouseButton.LeftButton:
            self._suppress_curve_click = False
            self._cancel_lift()
        # 曲线选中联动：先按口径记录/清空点击起点，再走既有分支（不改控制流）
        scan_armed = bool(getattr(self.view_box, "_scan_armed", False))
        self._curve_click_press_pos = (
            None if scan_armed else self._curve_click_press_candidate(event)
        )
        self._curve_click_ctrl = (
            False
            if scan_armed
            else bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        )
        # 长按抬框：Shift 不参与（框选缩放专属）；Alt/Ctrl/⌘ 允许——macOS
        # ⌥/⌘ 是「先按修饰键再拖动」的习惯路径，排除 Ctrl 会让选择手感断裂。
        # 只记起点并起表，不拦截、不 accept、不跑命中检测（平移热路径）
        candidate = self._curve_click_press_pos
        if (
            candidate is not None
            and event.button() == Qt.MouseButton.LeftButton
            and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            self._lift_press_pos = candidate
            self._lift_timer.start()
        if event.button() == Qt.MouseButton.MiddleButton:
            # 记录本次中键手势的起点是否在图例内，供 mouseDoubleClickEvent
            # 判定（双击序列的第二次 press 被 dblclick 取代，必须在此留存）
            self._mid_press_over_legend = self._is_pos_over_legend(
                event.position().toPoint()
            )
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton and event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            if self._is_pos_over_legend(event.position().toPoint()):
                # 图例区的 Shift 属于范围选择手势：本层不得起框选缩放。
                # view 层先于 scene 分发，若在此 accept，legend 收不到 press
                # → 范围选择失效；松手时 0×0 框不缩放，但若带位移就会把
                # 图例上的 Shift 拖动变成 plot 放大（用户可见的 zoom in）。
                super().mousePressEvent(event)
                return
            self.origin = event.pos()
            self.rubberBand.setGeometry(QRect(self.origin, QSize()))
            self.rubberBand.show()
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.rubberBand.isVisible():
            self.rubberBand.setGeometry(QRect(self.origin, event.pos()).normalized())
            event.accept()
            return
        if self._lift_active:
            # release 丢失兜底：任何不含左键的 move 都视为手势已结束
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._cancel_lift(restore_cursor=True)
                return
            pos = event.position().toPoint()
            self._move_lift_card(pos)
            if (
                self._lift_press_pos is not None
                and (pos - self._lift_press_pos).manhattanLength()
                >= QApplication.startDragDistance()
            ):
                self._start_curve_drag(list(self._lift_names))
                return
            event.accept()
            return
        if self._lift_press_pos is not None and self._lift_timer.isActive():
            # 计时器到期前已超过点击阈值：是平移，不再抬框
            if (
                event.position().toPoint() - self._lift_press_pos
            ).manhattanLength() >= QApplication.startDragDistance():
                # ⌘/Ctrl 是「抓取许可」：越过阈值立刻抓（不等 300ms），
                # 手感与平移同级；未命中曲线则照常平移
                if self._curve_click_ctrl:
                    names = self._curve_grab_names(self._lift_press_pos)
                    if names:
                        self._start_curve_drag(names)
                        return
                self._cancel_lift()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._cancel_lift(restore_cursor=True)
        if self.rubberBand.isVisible() and event.button() == Qt.MouseButton.LeftButton:
            self.rubberBand.hide()
            rect = self.rubberBand.geometry()
            if rect.width() > 10 and rect.height() > 10:  # 避免误触
                topLeft = self.mapToScene(rect.topLeft())
                bottomRight = self.mapToScene(rect.bottomRight())

                p1 = self.view_box.mapSceneToView(topLeft)
                p2 = self.view_box.mapSceneToView(bottomRight)

                x_min = min(p1.x(), p2.x())
                x_max = max(p1.x(), p2.x())
                y_min = min(p1.y(), p2.y())
                y_max = max(p1.y(), p2.y())

                # 添加10% margin
                dx = x_max - x_min
                dy = y_max - y_min
                margin = 0.1
                x_min -= margin * dx
                x_max += margin * dx
                y_min -= margin * dy
                y_max += margin * dy

                if getattr(self, "_x_mouse_locked", False):
                    # D13：锁定时框选只写 Y（与右拖 Y 缩放同族）——框选是显式
                    # 意图，Y 收益保留；X 不动，也不走 setXRange 旁路
                    self.view_box.setYRange(y_min, y_max, padding=0)
                else:
                    self.view_box.setXRange(x_min, x_max, padding=0)
                    self.view_box.setYRange(y_min, y_max, padding=0)
            event.accept()
        else:
            super().mouseReleaseEvent(event)
            if self._suppress_curve_click:
                # QDrag 消费 release 的兜底：本次不是点击
                self._suppress_curve_click = False
                self._curve_click_press_pos = None
                return
            # super 先行完成 ViewBox 收尾后再判选择手势（不 accept 不拦截）。
            # 抬框后未越过拖拽阈值就松手也走这里：副框只是拖拽预备态，
            # 没拖走就按点击收口（Ctrl 慢点击仍能 toggle）
            self._handle_curve_click_release(event)

    # ---------------- 长按抬框搬运 ----------------
    def hideEvent(self, event):
        # 切页只 hide（不是销毁）：取消未完成的抬框，但**不清选择**
        self._cancel_lift(restore_cursor=True)
        super().hideEvent(event)

    def _cancel_lift(self, restore_cursor: bool = False) -> None:
        """取消长按抬起：停表、清状态、隐藏副框（可选恢复光标）。"""
        timer = getattr(self, "_lift_timer", None)
        if timer is not None:
            timer.stop()
        self._lift_active = False
        self._lift_names = []
        self._lift_press_pos = None
        card = getattr(self, "_lift_card", None)
        if card is not None:
            try:
                card.hide()
            except RuntimeError:
                pass
        if restore_cursor and getattr(self, "_lift_cursor_owner", False):
            try:
                # 用 unsetCursor 而不是 ArrowCursor：不覆盖应用/主题光标
                self.viewport().unsetCursor()
            except RuntimeError:
                pass
            self._lift_cursor_owner = False

    def _ensure_lift_card(self) -> QLabel:
        """惰性创建副框（挂主窗口，不入 scene）。

        不能挂在 viewport 下：子图只有一两百逻辑像素高，浮卡靠近下边缘时会
        被钳制回子图内，光标就不再落在卡片角上。挂到主窗口后与 QDrag 拖影
        一致 —— 永远浮在最上层，也不会被子图边界裁掉。
        """
        card = getattr(self, "_lift_card", None)
        host = self.window()
        if card is not None:
            try:
                if card.parentWidget() is host:
                    return card
                card.setParent(host)
                return card
            except RuntimeError:
                self._lift_card = None
        card = QLabel(host)
        card.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        card.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        card.hide()
        self._lift_card = card
        return card

    def _render_lift_card(self, names: list[str]) -> QPixmap | None:
        """浮卡与拖拽缩略图同源：都走 ``build_drag_pixmap``。

        QLabel 富文本画不出圆角卡片（QTextDocument 不支持 border-radius），
        改成贴 pixmap 后，条数、色点、提示、圆角与阴影与拖影逐像素一致。
        """
        return build_drag_pixmap(
            self._drag_items(names),
            self.font(),
            hint=transfer_hint(),
        )

    def _drag_items(self, names: list[str]) -> list[DragItem]:
        """拖影条目：裸名 + 来源小字，内部名只留在 MIME 数据里。"""
        loader = getattr(getattr(self, "plot_context", None), "loader", None)
        index = load_source_index(loader) if loader is not None else {}
        return [
            DragItem(
                bare_name(name, loader),
                getattr(self.curves.get(name), "color", None),
                detail=source_short_label(loader, name, index) or None,
            )
            for name in names
        ]

    def _move_lift_card(self, pos: QPoint) -> None:
        """让浮卡的**可见表面**左上角落在光标点上，并钳制在主窗口内。

        ``pos`` 是 viewport 坐标；浮卡挂在主窗口上，所以要换算成窗口坐标。
        """
        card = getattr(self, "_lift_card", None)
        if card is None:
            return
        pixmap = card.pixmap()
        if pixmap is None or pixmap.isNull():
            return
        dpr = float(pixmap.devicePixelRatio() or 1.0)
        width = int(round(pixmap.width() / dpr))
        height = int(round(pixmap.height() / dpr))
        host = card.parentWidget()
        origin = host.mapFromGlobal(self.viewport().mapToGlobal(pos))
        bounds = host.rect()
        # pixmap 四周有 PIXMAP_PAD 的阴影留白，扣掉后可见表面才与光标对齐。
        x = min(max(0, origin.x() - PIXMAP_PAD), max(0, bounds.width() - width))
        y = min(max(0, origin.y() - PIXMAP_PAD), max(0, bounds.height() - height))
        card.setGeometry(x, y, width, height)

    def _curve_grab_names(self, press_pos: QPoint) -> list[str]:
        """按下点决定本次抓取集合；不可抓时返回空列表。

        - 命中**当前选择集成员** → 整个选择集（不带修饰键也允许，长按 300ms）；
        - 未选中但按下时按着 ⌘/Ctrl（抓取许可）→ **选择集 ∪ 按着的这一条**，
          与 ⌘ 单击的「加选」语义一致；选择集为空时即单条；
        - 其余情况（空白、未选中且无修饰键）→ 空。
        """
        if press_pos is None:
            return []
        from src.ui.widgets.multi_curve_manager import hit_test_curve

        # 用当前坐标重算 scene 位置（XLink 联动/区间变化会让 press 时的坐标过期）
        hit = hit_test_curve(self, self.mapToScene(press_pos))
        if hit is None:
            return []
        selection = set(getattr(self, "_legend_selection", ()) or ())
        if hit in selection:
            names = [name for name in self.curves if name in selection]
        elif getattr(self, "_curve_click_ctrl", False):
            # 已选曲线跟着一起走：⌘ 按在未选中曲线上 = 临时并入批次
            names = [name for name in self.curves if name in selection or name == hit]
        else:
            return []
        return [
            name
            for name in names
            if getattr(self.curves.get(name), "curve", None) is not None
        ]

    def _on_lift_timeout(self) -> None:
        """长按到期：出抬框预览（此时才做命中检测）。

        可抬起的两种情况：命中当前选择集成员（整批）、或按下时按着 ⌘/Ctrl
        的「抓取许可」（未选中也能单条抓）。不带修饰键且未选中时取消——
        那种「按下-静止」与慢速拖动平移无法区分，不能抢。
        """
        if self._is_being_destroyed or not self.isVisible():
            self._cancel_lift()
            return
        press_pos = self._lift_press_pos
        if press_pos is None:
            self._cancel_lift()
            return
        names = self._curve_grab_names(press_pos)
        if not names:
            self._cancel_lift()
            return
        self._lift_names = names
        self._lift_active = True
        card = self._ensure_lift_card()
        pixmap = self._render_lift_card(names)
        if pixmap is not None:
            card.setPixmap(pixmap)
            card.adjustSize()
        self._move_lift_card(press_pos)
        card.show()
        card.raise_()
        try:
            self.viewport().setCursor(Qt.CursorShape.DragMoveCursor)
            self._lift_cursor_owner = True
        except RuntimeError:
            pass

    def _start_curve_drag(self, names: list[str]) -> None:
        """抬起后首次越过拖拽阈值：发 QDrag（复用 legend 的 MIME/drop 链路）。"""
        valid = [
            name
            for name in names
            if name in self.curves
            and getattr(self.curves[name], "curve", None) is not None
        ]
        self._cancel_lift(restore_cursor=True)
        self._curve_click_press_pos = None
        if not valid:
            return
        self._suppress_curve_click = True
        drag = QDrag(self)
        drag.setMimeData(build_legend_var_mimedata(valid, self))
        pixmap = build_drag_pixmap(
            self._drag_items(valid),
            self.font(),
            hint=transfer_hint(),
        )
        if pixmap is not None:
            drag.setPixmap(pixmap)
            drag.setHotSpot(drag_hotspot())
        # 曲线来源一律 origin="curve"：即使只有 1 条也走 skip + quiet
        set_active_legend_drag(
            self, valid, batch=len(valid) > 1, origin="curve"
        )
        try:
            drag.exec(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction)
        finally:
            clear_active_legend_drag()
            # P1-6（第 5 轮）：释放 QDrag/QMimeData/缩略图，防长会话累积；
            # exec 期间源控件被销毁时 C++ 对象已亡，静默跳过（评审 N1）
            try:
                drag.deleteLater()
            except RuntimeError:
                pass
            # QDrag 消费 release → pyqtgraph scene 会残留 dragButtons/
            # clickEvents；不清会让下一次点击被当成「结束上一次拖拽」
            self._reset_scene_drag_state()
            self._cancel_lift(restore_cursor=True)
            self._lift_names = []

    def _reset_scene_drag_state(self) -> None:
        """清 pyqtgraph GraphicsScene 的拖拽登记（依赖 0.14 内部字段）。

        0.14.0 的 ``GraphicsScene.mouseReleaseEvent`` 只在 ``not ev.buttons()``
        时清这些字段；``QDrag.exec()`` 会把 release 从源控件手里拿走，于是
        按下时的 ``dragButtons``/``clickEvents`` 一直留着，下一次 release
        会用陈旧的 ``lastDrag`` 算出巨大位移 → 视口跳变 / 吞一次点击。
        """
        scene = self.scene()
        if scene is None:
            return
        try:
            scene.dragButtons = []
            scene.dragItem = None
            scene.lastDrag = None
            scene.clickEvents = []
        except (AttributeError, RuntimeError):
            pass
    
    def add_mark_region(self, min_x, max_x):
        """添加标记区域 → 委托到 MarkRegionManager"""
        self._mark_region_manager.add_mark_region(min_x, max_x)

    def remove_mark_region(self):
        """移除标记区域 → 委托到 MarkRegionManager"""
        self._mark_region_manager.remove_mark_region()

    def get_mark_stats(self, region=None):
        """获取标记区域统计 → 委托到 MarkRegionManager

        ``region`` 可选：隐藏页的 region item 尚未补建时按全局区间直接算。
        """
        return self._mark_region_manager.get_mark_stats(region)

    def _apply_curve_style(self, var_name: str, show_symbols: bool):
        """应用单曲线绘图样式（逐曲线 symbol 判定路径） → 委托到 MultiCurveManager"""
        self._multi_curve_manager._apply_curve_style(var_name, show_symbols)

    def update_plot_style(self, view_box, range, rect=None):
        """更新绘图样式 → 委托到 PlotUIManager"""
        self._plot_ui_manager.update_plot_style(self, view_box, range, rect)


    @safe_callback
    def _on_range_changed(self, view_box, range, changed=None):
        """ViewBox范围变化回调 → 委托到 EventHandler"""
        self._event_handler._on_range_changed(view_box, range, changed)

    def _start_interaction(self):
        """开始交互优化 → 委托到 EventHandler"""
        self._event_handler._start_interaction()

    def _end_interaction(self):
        """结束交互处理 → 委托到 EventHandler"""
        self._event_handler._end_interaction()

    def _schedule_cursor_geometry_update(self):
        """调度光标几何更新 → 委托到 EventHandler"""
        if not hasattr(self, '_event_handler'):
            return
        self._event_handler._schedule_cursor_geometry_update()

    def _refresh_cursor_geometry(self):
        """刷新光标几何 → 委托到 EventHandler"""
        self._event_handler._refresh_cursor_geometry()

    def _connect_viewbox_signals(self):
        """连接 ViewBox 信号 → 委托到 EventHandler"""
        self._event_handler._connect_viewbox_signals()

    def _on_vb_jump(self, pw, ctx_x):
        self._event_handler._on_vb_jump(pw, ctx_x)

    def _on_vb_clear(self, pw):
        self._event_handler._on_vb_clear(pw)

    def _on_vb_auto_y(self, pw):
        self._event_handler._on_vb_auto_y(pw)

    def _on_vb_set_cursor_mode(self, mode, pw, ctx_x):
        self._event_handler._on_vb_set_cursor_mode(mode, pw, ctx_x)

    def _on_vb_show_cursor(self, pw):
        self._event_handler._on_vb_show_cursor(pw)

    def _on_vb_hide_cursor(self, pw):
        self._event_handler._on_vb_hide_cursor(pw)

    def _on_vb_set_row_height(self, pct, pw):
        self._event_handler._on_vb_set_row_height(pct, pw)

    def _on_vb_set_all_row_height(self, pct):
        self._event_handler._on_vb_set_all_row_height(pct)

    def _on_vb_copy_name(self, pw):
        self._event_handler._on_vb_copy_name(pw)

    def _on_vb_var_editor(self, pw):
        self._event_handler._on_vb_var_editor(pw)

