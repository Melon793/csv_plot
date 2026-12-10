"""MainWindow 布局管理器 —— 处理布局、plot 矩阵、mark region 同步等"""

from __future__ import annotations

import math
import os
import sys
import subprocess
import time
from contextlib import contextmanager

import numpy as np

from PySide6.QtCore import QTimer, QEvent, QSignalBlocker, Qt
from PySide6.QtWidgets import QApplication, QWidget, QMessageBox, QDialog

from src.core.config import (
    UI_DEBOUNCE_DELAY_MS,
    VAR_PANE_RAIL_WIDTH,
    compute_global_x_limits,
    widget_alive as _widget_alive,
)
from src.utils.paths import normalize_input_path
from src.core.logger import get_logger
from src.core.settings import AppSettings
from src.ui.main_window_base_manager import MainWindowBaseManager
from src.ui.mark_stats import MarkStatsWindow
from src.ui.dialogs.help import HelpDialog
from src.ui.dialogs.layout_grid_selector import LayoutGridSelector
from src.ui.dialogs.time_correction import TimeCorrectionDialog
from src.ui.widgets.plot_container import PlotContainerWidget

logger = get_logger(__name__)

# 拖动标记区域时统计窗口的节流间隔：60Hz 的 sigRegionChanged 若走纯
# trailing 防抖（每次 start 重启 50ms 倒计时）会全程冻结统计表；
# 拖动起止立即刷 + 拖动中按此间隔节流，兼顾响应感与重算开销。
MARK_STATS_DRAG_THROTTLE_MS = 150


@contextmanager
def _sync_guard(*plot_widgets):
    """程序化改范围期间屏蔽子图的 ``_on_range_changed``。

    少了这层保护，XLink 同步发出的 ``sigRangeChanged`` 会让子图误入「用户交互」
    态（置 ``_is_interacting`` 并起防抖定时器）：既白跑一轮 immediate 刷新 + 兄弟
    广播，又在这段窗口里让真正的交互源被 ``_sibling_is_interaction_source()``
    当成级联结果跳过收尾。退出时按原值复原，嵌套调用拆不掉外层守卫。
    """
    saved = [(pw, getattr(pw, "_is_syncing_range", False)) for pw in plot_widgets]
    for pw, _ in saved:
        pw._is_syncing_range = True
    try:
        yield
    finally:
        for pw, was in saved:
            pw._is_syncing_range = was


# pyqtgraph 的默认 xLimits 是 ±1e307 哨兵（ViewBox.py 初始化），不是 None；
# 超过该量级的值视为“无权威 limits”，不能拿来对齐。
_XLIMIT_ABSOLUTE_MAX = 1e306


def _valid_x_limits(limits) -> tuple[float, float] | None:
    """取出可用于对齐的 xLimits；None / 哨兵 / 非法值一律视为无效。"""
    if not limits or len(limits) < 2:
        return None
    try:
        x_min, x_max = float(limits[0]), float(limits[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x_min) and math.isfinite(x_max)):
        return None
    if abs(x_min) >= _XLIMIT_ABSOLUTE_MAX or abs(x_max) >= _XLIMIT_ABSOLUTE_MAX:
        return None
    if x_max <= x_min:
        return None
    return x_min, x_max


def _x_limits_equal(current, target, *, rel_tol: float = 1e-9) -> bool:
    if current is None or target is None:
        return False
    tol = rel_tol * max(1.0, abs(target[1] - target[0]))
    return abs(current[0] - target[0]) <= tol and abs(current[1] - target[1]) <= tol


def _x_limits_with_min_range(axis_manager, target):
    """按 ``_set_x_limits_with_min_range`` 的规则展开 target。

    写入时会保证 limits 宽度 >= minXRange；比较也必须用同一规则，否则
    minXRange > 数据宽度（如极短文件）时每次同步都会判定不等、重复写 limits。
    """
    if axis_manager is None or target is None:
        return target
    try:
        min_x_range = float(axis_manager._get_min_x_range_value())
    except Exception:
        return target
    if not math.isfinite(min_x_range) or min_x_range <= 0:
        return target
    if target[1] - target[0] < min_x_range:
        center = (target[0] + target[1]) / 2.0
        return (center - min_x_range / 2.0, center + min_x_range / 2.0)
    return target


def apply_page_x_limits(grid, *, master_resolver=None) -> int:
    """把本页各子图的 xLimits 统一到全局 oracle（必要时回退 master 的有效 limits）。

    子图 xLimits 与全局数据域不一致时，``linkedViewChanged`` 里的
    ``setXRange`` 会被其自身 limits 钳制，表现为“XLink 失效”。这里只写
    limits、不写 viewRange，范围对齐仍由 ``sync_linked_x_ranges`` 负责。

    只要发生改写，就对**本页所有存活子图**统一 ``_sync_guard``：``setLimits``
    会同步触发 ``updateViewRange`` 并 emit ``sigRangeChanged``，改 master 时还会
    正推给全部子图，不守卫会让它们误入用户交互态；无改写时完全不进守卫，
    保持现有测试语义。

    Returns:
        实际改写了 limits 的子图数量。
    """
    containers = list(getattr(grid, "plot_widgets", None) or [])
    if not containers:
        return 0
    if master_resolver is not None:
        master_container = master_resolver(containers)
    else:
        master_container = containers[0]

    master_limits = None
    if master_container is not None and _widget_alive(master_container):
        master_pw = getattr(master_container, "plot_widget", None)
        master_vb = getattr(master_pw, "view_box", None)
        if master_vb is not None:
            master_limits = _valid_x_limits(
                master_vb.state.get("limits", {}).get("xLimits")
            )

    # 先收集存活子图及其 oracle：某页里只要有一个子图能算出全局数据域，
    # 没有 oracle 的子图（含无 loader 的 master）也应向它对齐。
    entries: list[tuple[object, object, tuple[float, float, float, float] | None]] = []
    page_oracle_limits = None
    for container in containers:
        if not _widget_alive(container):
            continue
        pw = getattr(container, "plot_widget", None)
        if pw is None or getattr(pw, "_is_being_destroyed", False):
            continue
        vb = getattr(pw, "view_box", None)
        if vb is None:
            continue
        axis_manager = getattr(pw, "_axis_manager", None)
        oracle = None
        if axis_manager is not None and hasattr(axis_manager, "_global_x_limits"):
            oracle = axis_manager._global_x_limits()
        if oracle is not None and page_oracle_limits is None:
            page_oracle_limits = (float(oracle[2]), float(oracle[3]))
        entries.append((pw, vb, oracle))

    changed: list[tuple[object, object, object, tuple[float, float], object]] = []
    live_pws: list[object] = []
    for pw, vb, oracle in entries:
        live_pws.append(pw)
        if oracle is not None:
            raw_target = (float(oracle[2]), float(oracle[3]))
        else:
            raw_target = page_oracle_limits or master_limits
        if raw_target is None:
            continue

        axis_manager = getattr(pw, "_axis_manager", None)
        target = _x_limits_with_min_range(axis_manager, raw_target)
        current = _valid_x_limits(vb.state.get("limits", {}).get("xLimits"))
        if _x_limits_equal(current, target):
            continue
        changed.append((pw, vb, axis_manager, target, current))

    if not changed:
        return 0

    # 改写 master 的 limits 会经 sigXRangeChanged 正推给全部子图；只守被改写
    # 的那个不够——收到推流的子图同样会把程序化变更误判为用户交互。
    with _sync_guard(*live_pws):
        for pw, vb, axis_manager, target, current in changed:
            # 临时断开 link：setLimits 会经 updateViewRange 把新范围推给关联视图，
            # 不隔离会把已对齐的 master 拽到子图的钳制范围上。
            linked = vb.linkedView(0)
            try:
                if linked is not None:
                    vb.setXLink(None)
                if axis_manager is not None and hasattr(
                    axis_manager, "_set_x_limits_with_min_range"
                ):
                    axis_manager._set_x_limits_with_min_range(target[0], target[1])
                else:
                    pw.plot_item.setLimits(xMin=target[0], xMax=target[1])
            except Exception:
                # 单个子图写入失败不能中断整页 range 同步
                logger.warning(
                    "[XLIMITS] apply_page_x_limits failed: plot=%s",
                    getattr(pw, "y_name", "?"), exc_info=True,
                )
            else:
                logger.debug(
                    "[XLIMITS] apply_page_x_limits: plot=%s limits %s -> %s",
                    getattr(pw, "y_name", "?"), current, target,
                )
            finally:
                if linked is not None:
                    try:
                        vb.setXLink(linked)
                    except Exception:
                        logger.warning(
                            "[XLIMITS] restore link failed: plot=%s",
                            getattr(pw, "y_name", "?"), exc_info=True,
                        )
    return len(changed)


def sync_linked_x_ranges(grid, *, master_resolver=None) -> None:
    """对“能提供 plot_widgets 的网格对象”做 XLink 健康检查与范围对齐。

    这是网格级算法，只依赖鸭子类型的 ``plot_widgets`` / ``_pending_xlink_sync``：
    ``PlotPage`` 与旧式 MainWindow 替身都能直接消费（组件测试依赖此兼容性）。

    Args:
        grid: 提供 ``plot_widgets`` 的页或窗口替身。
        master_resolver: 可选，接收容器列表并返回 master 容器。缺省取首个容器，
            保持 LayoutManager 既有行为；PlotPage 传入“首个显式可见容器”。
    """
    containers = list(getattr(grid, "plot_widgets", None) or [])
    if hasattr(grid, "_pending_xlink_sync"):
        grid._pending_xlink_sync = False
    if not containers:
        return

    if master_resolver is not None:
        master_container = master_resolver(containers)
    else:
        master_container = containers[0]
    if master_container is None or not _widget_alive(master_container):
        # 首块都没了 = 整窗正在销毁，后面的同步无从谈起
        return

    master_pw = getattr(master_container, "plot_widget", None)
    if master_pw is None or not hasattr(master_pw, "view_box"):
        return
    master_vb = master_pw.view_box

    # 先统一 xLimits：子图 limits 偏窄/偏移时，下面的 setXRange 会被自身
    # limits 钳制，看起来就像 XLink 失效（同一宽度、整体平移）。
    apply_page_x_limits(grid, master_resolver=master_resolver)

    # === X-link 健康检查：丢失 link 的 plot 自动重建 ===
    for index, container in enumerate(containers):
        if container is master_container or not _widget_alive(container):
            continue
        if not hasattr(container, "plot_widget"):
            continue
        view_box = container.plot_widget.view_box
        # isHidden()：隐藏页里的显式可见单元格不应被误判为「不可见」（R0）
        if view_box.linkedView(0) is None and not container.isHidden():
            logger.warning(
                "[XLINK_SYNC] plot idx=%d lost X-link, re-establishing", index
            )
            # linkView 末尾会用子图自己的 sigRangeChanged 回报新范围，
            # 不守卫就会让该子图入交互态
            with _sync_guard(container.plot_widget):
                view_box.setXLink(master_vb)

    try:
        x_range = master_vb.viewRange()[0]
    except Exception as e:
        logger.debug("[XLINK_SYNC] 获取源视图范围失败: %s", e)
        return

    xmin, xmax = x_range
    if xmin is None or xmax is None:
        return
    if abs(xmin - xmax) < 1e-12:
        return

    # 相对容差：消除 float32 精度导致的误报
    range_width = abs(xmax - xmin)
    tolerance = 1e-4 * range_width

    first_geom = master_container.geometry()
    logger.debug(
        "[XLINK_SYNC] _sync_linked_x_ranges: source range=(%.4f, %.4f) width=%.4f "
        "first_geom=(%d,%d %dx%d)",
        xmin, xmax, xmax - xmin,
        first_geom.x(), first_geom.y(), first_geom.width(), first_geom.height(),
    )

    for container in containers:
        if container is master_container:
            continue
        if not _widget_alive(container) or not hasattr(container, "plot_widget"):
            continue
        pw = container.plot_widget
        if not hasattr(pw, "view_box"):
            continue
        vb = pw.view_box
        try:
            cur_range = vb.viewRange()[0]
            if abs(cur_range[0] - xmin) < 1e-12 and abs(cur_range[1] - xmax) < 1e-12:
                continue
        except Exception:
            logger.debug(
                "[XLINK] viewRange 获取失败，跳过同步",
                exc_info=True,
            )
            continue
        linked = vb.linkedView(0)
        with _sync_guard(pw):
            if linked is not None:
                vb.setXLink(None)
                logger.debug(
                    "[XLINK] plot=%s temp unlink for sync (%.4f, %.4f)",
                    getattr(pw, 'y_name', '?'), xmin, xmax,
                )
            try:
                vb.enableAutoRange(x=False)
                vb.setXRange(xmin, xmax, padding=0)
            finally:
                if linked is not None:
                    vb.setXLink(linked)
                    logger.debug(
                        "[XLINK] plot=%s link restored after sync",
                        getattr(pw, 'y_name', '?'),
                    )

        cur_geom = container.geometry()
        try:
            new_range = vb.viewRange()[0]
            ok = (
                abs(new_range[0] - xmin) < tolerance
                and abs(new_range[1] - xmax) < tolerance
            )
        except Exception:
            logger.debug(
                "[XLINK_SYNC] viewRange 验证失败",
                exc_info=True,
            )
            new_range = (None, None)
            ok = False
        logger.debug(
            "[XLINK_SYNC]   synced plot: was=(%.4f,%.4f) now=(%.4f,%.4f) "
            "geom=(%d,%d %dx%d) verified=%s",
            cur_range[0] if cur_range else -1, cur_range[1] if cur_range else -1,
            new_range[0] if new_range[0] is not None else -1,
            new_range[1] if new_range[1] is not None else -1,
            cur_geom.x(), cur_geom.y(), cur_geom.width(), cur_geom.height(),
            ok,
        )
        if not ok:
            plot_id = getattr(pw, 'y_name', '') or str(list(getattr(pw, 'curves', {}).keys())[:2])
            vb_xlimits = vb.state.get('limits', {}).get('xLimits', [None, None])
            master_xlimits = master_vb.state.get('limits', {}).get('xLimits', [None, None])
            # ViewBox 像素宽度/横向位置不同时，linkedViewChanged 会按几何比例
            # 换算 range，与 master 不同属正常；两者都相同还不同 = 被自身
            # xLimits 钳制，必须告警。
            try:
                same_rect = (
                    abs(master_vb.rect().width() - vb.rect().width()) < 0.5
                    and abs(master_vb.rect().x() - vb.rect().x()) < 0.5
                )
            except Exception:
                same_rect = False
            log_fn = logger.warning if same_rect else logger.debug
            log_fn(
                "[XLINK_SYNC] range mismatch: expected=(%.4f, %.4f) got=(%s, %s) "
                "child_xLimits=%s master_xLimits=%s same_rect=%s plot=%s",
                xmin, xmax, new_range[0], new_range[1],
                vb_xlimits, master_xlimits, same_rect, plot_id,
            )



class LayoutManager(MainWindowBaseManager):
    """布局管理器：splitter 调节、plot 矩阵、mark region 同步、事件过滤等"""

    def _mark_all_plots_being_destroyed(self, page=None):
        """把在架 plot 标成销毁期（默认全部页，兼容既有 e2e 无参调用）。

        deleteLater/setParent(None) 到骨架真正析构之间隔着一轮事件循环，期间
        排着的定时器、防抖回调仍会打到旧 plot；`destroyed` 对 QWidget 派生类
        不会回调 Python，只能在这里显式置位。
        """
        pages = [page] if page is not None else list(getattr(self.mw, "pages", []) or [])
        if pages:
            for target in pages:
                if hasattr(target, "mark_all_plots_being_destroyed"):
                    target.mark_all_plots_being_destroyed()
                else:
                    for container in target.plot_widgets:
                        plot_widget = getattr(container, "plot_widget", None)
                        if plot_widget is not None:
                            plot_widget.mark_being_destroyed()
            return
        # 旧替身（没有 pages）走原路径
        for container in getattr(self.mw, "plot_widgets", []):
            plot_widget = getattr(container, "plot_widget", None)
            if plot_widget is not None:
                plot_widget.mark_being_destroyed()

    def _handle_close(self):
        # D12：退出前把防抖窗口里还没落盘的展开宽度冲掉（崩溃丢宽度可忍，
        # 正常退出不丢）
        timer = getattr(self.mw, "_var_pane_width_save_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
            self._save_var_pane_width()
        self._mark_all_plots_being_destroyed()
        from src.ui.table_dialog import DataTableDialog

        if DataTableDialog._instance is not None:
            DataTableDialog._instance.set_skip_close_confirmation(True)
        self._unregister_global_event_filter()

    def _on_splitter_moved(self, pos, index):
        mw = self.mw
        if getattr(mw, "_var_pane_collapsed", False):
            # 折叠期不写宽度记忆：28 不是用户期望的展开宽度，写进去会让
            # var_table_default_width / 持久化宽度被 rail 宽度污染。
            # 只有真鼠标拖动（左键按住）才算「折叠态拖手柄即展开」——
            # 程序化改宽不带按键，不得触发自动展开
            if not (QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
                return
            sizes = mw.main_splitter.sizes()
            if sizes and sizes[0] > VAR_PANE_RAIL_WIDTH:
                # 预捕获拖动当下宽度（emit 时已被 splitter 钳制，非中间值）：
                # 展开的 setSizes 用它，避免 mid-drag 被拉回旧记忆宽
                mw._var_pane_saved_width = sizes[0]
            self.set_var_pane_collapsed(False, reason="handle_drag")
            # 展开后落入正常分支：单 move 拖动（首 move 即末 move，快速一甩）
            # 也要走宽度记忆＋防抖落盘，否则新宽度下次 resize 被旧默认宽拉回
        mw.var_table_user_adjusted = True
        mw._splitter_ready = True

        sizes = mw.main_splitter.sizes()
        # 只记真展开宽：rail 宽 28 不得进记忆（合成信号/极端钳制的兜底）
        if len(sizes) >= 1 and sizes[0] > VAR_PANE_RAIL_WIDTH:
            mw.var_table_default_width = sizes[0]
            mw._var_pane_saved_width = sizes[0]
            # D12：用户拖出的展开宽度防抖落盘（拖动期间 splitterMoved 连发，
            # 不能每发一次就 sync 一次磁盘）
            self._schedule_var_pane_width_save()
        # 拖分隔条改变绘图区列宽（影响 Y 轴宽度 35% 上限）：静默后重算
        page = getattr(mw, "current_page", None)
        schedule = getattr(page, "schedule_axis_width_sync", None)
        if callable(schedule):
            schedule()

    def _schedule_var_pane_width_save(self):
        """400ms 防抖持久化展开宽度。定时器 parented 到 mw（禁三参
        singleShot：打包 exe 里该重载会 TypeError），窗口销毁随之回收。"""
        mw = self.mw
        timer = getattr(mw, "_var_pane_width_save_timer", None)
        if timer is None:
            timer = QTimer(mw)
            timer.setSingleShot(True)
            timer.setInterval(400)
            timer.timeout.connect(self._save_var_pane_width)
            mw._var_pane_width_save_timer = timer
        timer.start()

    def _save_var_pane_width(self):
        mw = self._mw_ref()
        if mw is None or not _widget_alive(mw):
            return
        if getattr(mw, "_var_pane_collapsed", False):
            return
        if not hasattr(mw, "main_splitter"):
            return
        sizes = mw.main_splitter.sizes()
        if sizes and sizes[0] > VAR_PANE_RAIL_WIDTH:
            AppSettings().set_var_pane_width(int(sizes[0]))

    def restore_var_pane_state(self) -> None:
        """启动恢复变量区展开宽度/折叠态（D12）。

        脏值由 settings 防御口径回退默认；rail 常驻保证折叠态有物理恢复
        入口，才敢恢复折叠态。宽度恢复不置 user_adjusted —— 后续窗口
        resize 仍由 _apply_fixed_splitter_width 按恢复的默认宽维持。
        """
        mw = self.mw
        settings = AppSettings()
        width = settings.get_var_pane_width()
        if width is not None:
            mw.var_table_default_width = width
            mw._var_pane_saved_width = width
            sizes = mw.main_splitter.sizes()
            total = sum(sizes)
            if total > width:
                with QSignalBlocker(mw.main_splitter):
                    mw.main_splitter.setSizes([width, total - width])
        if settings.get_var_pane_collapsed():
            self.set_var_pane_collapsed(True, reason="restore")

    def _ensure_splitter_ready(self):
        mw = self._mw_ref()
        if mw is None:
            return
        if not _widget_alive(mw):
            # 窗口 C++ 侧已销毁：既不能摸 main_splitter，也不该再续排 50ms
            return
        if not hasattr(mw, "main_splitter"):
            return
        sizes = mw.main_splitter.sizes()
        if len(sizes) >= 2 and all(size > 0 for size in sizes):
            mw._splitter_ready = True
        elif getattr(mw, "_plot_area_visible", True):
            QTimer.singleShot(50, self._ensure_splitter_ready)
        #  else: 绘图区被用户主动隐藏时右 pane 恒为 0，这是预期状态而非「还没
        # 布局好」—— 再续排就是整段隐藏期的 20Hz 空转，由 toggle_plot_area
        # 恢复可见时重新起一次

    def _apply_fixed_splitter_width(self):
        mw = self._mw_ref()
        if mw is None or not _widget_alive(mw):
            return
        mw._pending_splitter_adjustment = False
        if (
            mw.var_table_user_adjusted
            or getattr(mw, "_var_pane_collapsed", False)
            or not getattr(mw, "_splitter_ready", False)
            or not hasattr(mw, "main_splitter")
        ):
            return

        sizes = mw.main_splitter.sizes()
        if len(sizes) < 2:
            return

        total_width = sum(sizes)
        if total_width <= 0 or total_width <= mw.var_table_default_width:
            return

        right_width = max(total_width - mw.var_table_default_width, 0)
        if right_width <= 0:
            return

        with QSignalBlocker(mw.main_splitter):
            mw.main_splitter.setSizes([mw.var_table_default_width, right_width])

    def _schedule_xlink_sync(self):
        """节流调度 X-link 健康检查与同步（50ms 防抖，按页隔离）。"""
        mw = self._mw_ref()
        if mw is None or not _widget_alive(mw):
            return
        page = getattr(mw, "current_page", None)
        if page is not None and hasattr(page, "schedule_xlink_sync"):
            page.schedule_xlink_sync(50)
            return
        # 旧替身（只有 plot_widgets/_pending_xlink_sync）走原路径
        if getattr(mw, "_pending_xlink_sync", False):
            return
        mw._pending_xlink_sync = True
        QTimer.singleShot(50, self._sync_linked_x_ranges)

    def _handle_resize(self, _event):
        if (
            not self.mw.var_table_user_adjusted
            and getattr(self.mw, "_splitter_ready", False)
            and hasattr(self.mw, "main_splitter")
        ):
            if not getattr(self.mw, "_pending_splitter_adjustment", False):
                self.mw._pending_splitter_adjustment = True
                QTimer.singleShot(0, self._apply_fixed_splitter_width)
        self._schedule_xlink_sync()
        # 列宽变化影响 Y 轴宽度上限（MAX_RATIO）：静默后按新列宽重算
        page = getattr(self.mw, "current_page", None)
        schedule = getattr(page, "schedule_axis_width_sync", None)
        if callable(schedule):
            schedule()

    def _sync_linked_x_ranges(self):
        mw = self._mw_ref()
        if mw is None or not _widget_alive(mw):
            # 窗口已随事件循环销毁：残留的 plot_widgets 无从同步，静默返回。
            # 注意不能先摸 self.mw —— 弱引用断开时那个 property 本身就抛 RuntimeError。
            return
        page = getattr(mw, "current_page", None)
        if page is not None and hasattr(page, "master_container"):
            sync_linked_x_ranges(
                page, master_resolver=lambda _containers: page.master_container()
            )
            return
        # 旧替身：直接消费 mw.plot_widgets（组件测试路径）
        sync_linked_x_ranges(mw)

    # ------------------------------------------------------------------
    # 变量区细边栏折叠（D1–D4）：«/»/Ctrl+B/手柄双击/拖手柄/Ctrl+F 六入口
    # 全部收口到 set_var_pane_collapsed，播报文案收在 _announce_var_pane_state
    # ------------------------------------------------------------------

    def set_var_pane_collapsed(self, collapsed: bool, *, reason: str) -> None:
        """变量区折叠/展开统一入口。

        只动 splitter sizes 与左栏最小宽，不碰窗口几何/最大化/全屏。
        折叠态必须 ``setMinimumWidth(28)``：内容页 minimumSizeHint（实测
        222）会钳制 setSizes，显式最小宽才能让 28px 落地（探针 P-A）。
        程序化 setSizes 一律 QSignalBlocker（与 _apply_fixed_splitter_width
        先例同口径）。注：本 Qt 版本实测 setSizes 不发射 splitterMoved，
        只有交互式拖动发射；blocker 是防版本/路径差异的保险，不是当前
        行为的必要条件。

        ``reason`` 标记入口（title_button/rail/shortcut/handle_double_click/
        handle_drag/search_focus/restore），供日志与测试区分路径；播报规格
        各入口一致。
        """
        mw = self.mw
        collapsed = bool(collapsed)
        if collapsed == getattr(mw, "_var_pane_collapsed", False):
            return
        if collapsed and not getattr(mw, "_plot_area_visible", True):
            # 折叠×隐藏绘图区矩阵守卫：两区同时收起会把恢复入口全埋掉
            # （隐藏绘图区按钮本身已撤入口）。生产不可达，测试路径可达。
            mw._broadcast("绘图区已隐藏，先显示绘图区再折叠变量区", level="warn")
            return

        splitter = mw.main_splitter
        sizes = splitter.sizes()
        total = sum(sizes)
        if collapsed:
            # 只在布局就绪后信任 sizes[0]：启动恢复期（_splitter_ready 尚为
            # False）构造尺寸还没落地，捕获会把持久化宽度覆盖成钳制初值
            if (
                sizes
                and sizes[0] > VAR_PANE_RAIL_WIDTH
                and getattr(mw, "_splitter_ready", False)
            ):
                mw._var_pane_saved_width = sizes[0]
            mw._var_pane_collapsed = True
            mw.left_widget.setMinimumWidth(VAR_PANE_RAIL_WIDTH)
            mw._var_pane_stack.setCurrentIndex(1)
            with QSignalBlocker(splitter):
                splitter.setSizes(
                    [VAR_PANE_RAIL_WIDTH, max(total - VAR_PANE_RAIL_WIDTH, 0)]
                )
        else:
            width = max(
                int(getattr(mw, "_var_pane_saved_width", mw.var_table_default_width)),
                VAR_PANE_RAIL_WIDTH + 1,
            )
            mw._var_pane_collapsed = False
            mw.left_widget.setMinimumWidth(0)
            mw._var_pane_stack.setCurrentIndex(0)
            with QSignalBlocker(splitter):
                splitter.setSizes([width, max(total - width, 0)])
        logger.info("[LAYOUT] 变量区%s (reason=%s)", "折叠" if collapsed else "展开", reason)
        # D-c：手柄双击语义随态翻转，tooltip 动词同步
        mw.main_splitter.handle(1).setToolTip(
            "双击展开变量区 / 拖动调整宽度" if collapsed else "双击折叠变量区 / 拖动调整宽度"
        )
        # 启动恢复不消耗首次提示：构造期播报可能即刻被 CLI 加载消息覆盖，
        # 用户没看到 Ctrl+O 提示就把本会话额度空耗掉（评审 r1 P2-3）
        self._announce_var_pane_state(collapsed, with_first_hint=(reason != "restore"))
        # D12：折叠态即写即持久化；折叠时连同记住的展开宽度一起落盘
        settings = AppSettings()
        settings.set_var_pane_collapsed(collapsed)
        if collapsed:
            settings.set_var_pane_width(int(mw._var_pane_saved_width))

    def toggle_var_pane(self, *, reason: str) -> None:
        """双态切换（Ctrl+B / 手柄双击共用）。"""
        self.set_var_pane_collapsed(
            not getattr(self.mw, "_var_pane_collapsed", False), reason=reason
        )

    def _announce_var_pane_state(self, collapsed: bool, *, with_first_hint: bool = True) -> None:
        """播报单函数：各入口同规格；首次折叠附带 Ctrl+O 副作用提示。"""
        mw = self.mw
        if collapsed:
            text = "变量区已折叠（Ctrl+B 展开）"
            if with_first_hint and not getattr(mw, "_var_pane_collapse_announced", False):
                text += "；导入文件可用 Ctrl+O"
                mw._var_pane_collapse_announced = True
        else:
            text = "变量区已展开"
        mw._broadcast(text)

    def toggle_plot_area(self, checked):
        if checked:
            if getattr(self.mw, "_var_pane_collapsed", False):
                # 矩阵守卫的另一半：变量区折叠着时隐藏绘图区，会先展开
                # 变量区再藏绘图区，保证任何时刻至少一区可见可恢复
                self.set_var_pane_collapsed(False, reason="plot_area_hide")
            # 记录窗口状态和 splitter 原始尺寸
            self.mw._was_maximized = self.mw.isMaximized()
            self.mw._was_fullscreen = self.mw.isFullScreen()
            self.mw._saved_geometry = self.mw.saveGeometry()
            self.mw._saved_splitter_sizes = self.mw.main_splitter.sizes()
            
            self.mw.plot_widget.hide()
            self.mw.toggle_plot_btn.setText("显示绘图区")
            
            # 通过调整 splitter 将右侧空间压缩为 0
            self.mw.main_splitter.setChildrenCollapsible(True)
            self.mw.main_splitter.setSizes([self.mw.main_splitter.width(), 0])
            self.mw._plot_area_visible = False
        else:
            self.mw.plot_widget.show()
            self.mw.toggle_plot_btn.setText("隐藏绘图区")
            
            # 恢复 splitter 原始尺寸
            if hasattr(self.mw, '_saved_splitter_sizes') and self.mw._saved_splitter_sizes:
                self.mw.main_splitter.setSizes(self.mw._saved_splitter_sizes)
            self.mw.main_splitter.setChildrenCollapsible(False)
            
            # 根据窗口状态恢复
            if self.mw.isFullScreen() or self.mw._was_fullscreen:
                self.mw.showFullScreen()
            elif self.mw.isMaximized() or self.mw._was_maximized:
                self.mw.showMaximized()
            elif self.mw._saved_geometry:
                self.mw.restoreGeometry(self.mw._saved_geometry)
            
            self.mw._was_maximized = False
            self.mw._was_fullscreen = False
            self.mw._plot_area_visible = True
            if not getattr(self.mw, "_splitter_ready", False):
                # 隐藏期间没有续排轮询，这里补起一次；否则「就绪」标记永久
                # 停在 False，_apply_fixed_splitter_width/_handle_resize 再也不工作
                QTimer.singleShot(0, self._ensure_splitter_ready)

    def show_help(self):
        dlg = HelpDialog(self.mw)
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def _get_plot_container(self, plot_widget) -> PlotContainerWidget | None:
        parent = plot_widget.parentWidget()
        if isinstance(parent, PlotContainerWidget):
            return parent
        return None

    def _show_drag_indicator_for_plot(
        self, plot_widget, var_names: list[str], text_override: str | None = None
    ):
        container = self._get_plot_container(plot_widget)
        if not container:
            return
        if (
            self.mw._active_drag_container
            and self.mw._active_drag_container is not container
        ):
            self.mw._active_drag_container.hide_drag_indicator()
        container.show_drag_indicator(var_names, text_override)
        self.mw._active_drag_container = container

    def _hide_drag_indicator_for_plot(self, plot_widget):
        container = self._get_plot_container(plot_widget)
        if not container:
            return
        container.hide_drag_indicator()
        if self.mw._active_drag_container is container:
            self.mw._active_drag_container = None

    def spawn_clone_window(self):
        try:
            if getattr(sys, "frozen", False):
                args = [sys.executable, "--clone-window"]
            else:
                entry_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                entry_script = os.path.join(entry_dir, "csv_plot.py")
                args = [sys.executable, entry_script, "--clone-window"]

            if sys.platform == "win32":
                subprocess.Popen(
                    args,
                    cwd=os.getcwd(),
                    creationflags=(
                        subprocess.CREATE_NEW_PROCESS_GROUP
                        | subprocess.DETACHED_PROCESS
                        | subprocess.CREATE_NO_WINDOW
                    ),
                    close_fds=True,
                )
            else:
                subprocess.Popen(
                    args,
                    cwd=os.getcwd(),
                    start_new_session=True,
                    close_fds=True,
                )
        except (OSError, subprocess.SubprocessError) as e:
            QMessageBox.warning(self.mw, "错误", f"启动独立实例失败: {e}")

    def toggle_mark_region(self, checked):
        if checked:
            # 按钮文案恒为「标记」：勾选态由 accent 字色 + 浅底双通道表达。
            self.mw.mark_region_btn.setChecked(True)
            if len(self.mw.plot_widgets) == 0:
                self.mw.mark_region_btn.setChecked(False)
                return
            current = getattr(self.mw, "current_page", None)
            reference = self._mark_reference_plot(current)
            if reference is None:
                self.mw.mark_region_btn.setChecked(False)
                return
            try:
                view_min, view_max = reference.view_box.viewRange()[0]
            except Exception:
                logger.debug("[MARK] 读取视图范围失败，放弃开启标记区", exc_info=True)
                self.mw.mark_region_btn.setChecked(False)
                return
            if view_min is None or view_max is None:
                self.mw.mark_region_btn.setChecked(False)
                return
            if self.mw.saved_mark_range:
                min_x, max_x = self.mw.saved_mark_range
                # 保存的范围超出当前视图时，重置为视图中间 1/3 区域
                if min_x < view_min or max_x > view_max:
                    width = view_max - view_min
                    min_x = view_min + width / 3
                    max_x = view_min + 2 * width / 3
            else:
                width = view_max - view_min
                min_x = view_min + width / 3
                max_x = view_min + 2 * width / 3
            # 区间是全局量：隐藏页没有 item 时按它补建（§6.4 #2）
            self.mw.saved_mark_range = (min_x, max_x)

            pages = list(getattr(self.mw, "pages", []) or [])
            if pages:
                for page in pages:
                    if page is current:
                        for index, container in enumerate(page.plot_widgets):
                            if not page.cell_visible(index):
                                continue
                            container.plot_widget.add_mark_region(min_x, max_x)
                    else:
                        # 隐藏页只记脏，切过去时 restore_mark_regions 补建
                        page.mark_dirty_for_activation()
            else:
                for container in self.mw.plot_widgets:
                    if container.isVisible():
                        container.plot_widget.add_mark_region(min_x, max_x)

            self.mw.mark_stats_window = MarkStatsWindow.get_instance(self.mw)
            self.mw.mark_stats_window.load_geom()  # 内部完成恢复，无返回值

            self.mw.mark_stats_window.showNormal()
            self.request_mark_stats_refresh(immediate=True)
        else:
            self.mw.mark_region_btn.setChecked(False)
            pages = list(getattr(self.mw, "pages", []) or [])
            current = getattr(self.mw, "current_page", None)
            if pages:
                containers = [
                    container for page in pages for container in page.plot_widgets
                ]
            else:
                containers = list(getattr(self.mw, "plot_widgets", []) or [])
            # 关闭必须全量拆（§7.2 #16）：隐藏页遗留的 region 仍连着全局槽，
            # 会继续响应拖拽并改写他页区间（幽灵 region）。
            saved_range = None
            for container in containers:
                pw = getattr(container, "plot_widget", None)
                mark = getattr(pw, "mark_region", None) if pw is not None else None
                if mark is None:
                    continue
                if saved_range is None or (
                    current is not None and getattr(pw, "page", None) is current
                ):
                    try:
                        saved_range = tuple(mark.getRegion())
                    except Exception:
                        logger.debug("[MARK] 回读区间失败", exc_info=True)
            if saved_range is not None:
                self.mw.saved_mark_range = saved_range
            for container in containers:
                pw = getattr(container, "plot_widget", None)
                if pw is None:
                    continue
                try:
                    pw.remove_mark_region()
                except RuntimeError:
                    pass
            if self.mw.mark_stats_window:
                self.mw.mark_stats_window.save_geom()
                self.mw.mark_stats_window.hide()

    def _mark_reference_plot(self, page=None):
        """标记区默认区间的参考子图：页内首个可见格 → 页内首个格。"""
        target = page if page is not None else getattr(self.mw, "current_page", None)
        if target is not None:
            if hasattr(target, "master_container"):
                master = target.master_container()
                if master is not None:
                    return getattr(master, "plot_widget", None)
            for container in getattr(target, "plot_widgets", []) or []:
                pw = getattr(container, "plot_widget", None)
                if pw is not None:
                    return pw
        return None

    def sync_mark_regions(self, region_item, *, page=None):
        """同步标记区区间（全局量）。

        任一页拖动都广播到全部页（§6.4 #3）；``page`` 仅标识来源页，供诊断
        与后续页作用域扩展使用，不改变广播语义。隐藏页若尚未补建 item
        （``mark_region is None``）自然跳过，切页时由 ``restore_mark_regions``
        按 ``saved_mark_range`` 补建。
        """
        if self.mw._is_syncing_mark_region:
            return
        self.mw._is_syncing_mark_region = True
        try:
            min_x, max_x = region_item.getRegion()
            # 全局区间随拖拽即时更新：隐藏页统计与切页补建都读它
            self.mw.saved_mark_range = (min_x, max_x)
            pages = list(getattr(self.mw, "pages", []) or [])
            if pages:
                containers = [
                    container for target in pages for container in target.plot_widgets
                ]
            else:
                containers = list(getattr(self.mw, "plot_widgets", []) or [])
            for container in containers:
                mark = getattr(container.plot_widget, "mark_region", None)
                if not (mark and mark is not region_item):
                    continue
                # P1-3: 必须用 with —— QSignalBlocker(mark) 作为临时对象语句，
                # 语句结束即析构并解除阻塞，setRegion 照常发射 sigRegionChanged，
                # 阻塞完全无效（同文件 :101 是正确写法）。
                with QSignalBlocker(mark):
                    mark.setRegion([min_x, max_x])
            if page is not None:
                logger.debug(
                    "[MARK] sync from page=%s range=(%.4f, %.4f)",
                    getattr(page, "title", "?"), min_x, max_x,
                )
            # 拖动中（60Hz）：节流立即刷新（首个事件即刷，其后 150ms 合并），
            # 不能走纯 trailing 防抖——事件间隔 < 防抖窗会让统计表全程冻结
            self.request_mark_stats_refresh(immediate=True, allow_throttled=True)
        finally:
            self.mw._is_syncing_mark_region = False

    def revalidate_mark_region_domain(self):
        """数据换源/重载后校验全局标记区间是否仍落在新的 x 域内。

        变量匹配率高时（同名换文件、reload 文件变化）曲线走原位重建，
        mark region item 全程存活且钉在旧数据的 x 坐标——新旧域错位时
        加载收尾立即刷新统计，会算出 count=0 / x1=x2 钳边界的错误统计。
        区间与新数据域完全不相交时按新域中间 1/3 重置（与开启路径的
        默认区间语义一致），并同步全部页的存活 region；部分相交时保留
        用户区间（统计仍有意义，由用户自行拖动调整）。
        """
        if not self.mw.mark_region_btn.isChecked():
            return
        saved = getattr(self.mw, "saved_mark_range", None)
        if not saved:
            return
        limits = compute_global_x_limits(
            getattr(self.mw, "loader", None),
            factor=getattr(self.mw, "factor", 1.0),
            offset=getattr(self.mw, "offset", 0.0),
        )
        if limits is None:
            return
        domain_min, domain_max = limits[0], limits[1]
        min_x, max_x = saved
        if max_x >= domain_min and min_x <= domain_max:
            return
        width = domain_max - domain_min
        new_min = domain_min + width / 3
        new_max = domain_min + 2 * width / 3
        self.mw.saved_mark_range = (new_min, new_max)
        pages = list(getattr(self.mw, "pages", []) or [])
        if pages:
            containers = [
                container for target in pages for container in target.plot_widgets
            ]
        else:
            containers = list(getattr(self.mw, "plot_widgets", []) or [])
        for container in containers:
            mark = getattr(container.plot_widget, "mark_region", None)
            if mark is None:
                continue
            with QSignalBlocker(mark):
                mark.setRegion([new_min, new_max])
        logger.debug(
            "[MARK] 域校验：旧区间 (%.4f, %.4f) 脱离新城 (%.4f, %.4f)，"
            "已重置为 (%.4f, %.4f)",
            min_x, max_x, domain_min, domain_max, new_min, new_max,
        )

    def request_mark_stats_refresh(self, *, immediate: bool = False,
                                   allow_throttled: bool = False):
        """请求刷新统计窗口。

        Args:
            immediate: 立即刷新（跳过防抖定时器）。
            allow_throttled: 允许节流合并——拖动 region 时 60Hz 的
                sigRegionChanged 会让纯 trailing 防抖（每次 start 重启
                倒计时）全程冻结统计表；带此标记的请求按
                ``MARK_STATS_DRAG_THROTTLE_MS`` 节流：距上次实际刷新
                超过间隔就立即刷，否则重启 trailing 定时器兜底。
        """
        if not getattr(self.mw, "mark_stats_window", None):
            return
        if immediate:
            if allow_throttled:
                now = time.monotonic()
                last = getattr(self.mw, "_mark_stats_last_flush", 0.0)
                if now - last < MARK_STATS_DRAG_THROTTLE_MS / 1000.0:
                    self.mw._mark_stats_dirty = True
                    self.mw._mark_stats_timer.start(
                        MARK_STATS_DRAG_THROTTLE_MS
                    )
                    return
                self.mw._mark_stats_last_flush = now
            if self.mw._mark_stats_timer.isActive():
                self.mw._mark_stats_timer.stop()
            self.mw._mark_stats_dirty = False
            self.update_mark_stats()
            return
        self.mw._mark_stats_dirty = True
        self.mw._mark_stats_timer.start(UI_DEBOUNCE_DELAY_MS)

    def _flush_mark_stats_refresh(self):
        if not self.mw._mark_stats_dirty:
            return
        self.mw._mark_stats_dirty = False
        self.mw._mark_stats_last_flush = time.monotonic()
        self.update_mark_stats()

    def update_mark_stats(self):
        """汇总所有页的布局内子图，按页分组交给统计窗口（§6.4 #9）。

        跨页口径用显式行列（``page.cell_visible``），不能用 ``isVisible``
        （R0）。隐藏页尚未补建 region item 时，用全局 ``saved_mark_range``
        直接计算，保证统计覆盖全部页而不是只显示当前页。
        """
        window = getattr(self.mw, "mark_stats_window", None)
        if not window:
            return
        saved = getattr(self.mw, "saved_mark_range", None)
        entries: list[tuple[str, int, object]] = []
        pages = list(getattr(self.mw, "pages", []) or [])
        if pages:
            for page in pages:
                for index, container in enumerate(page.plot_widgets):
                    if hasattr(page, "cell_visible") and not page.cell_visible(index):
                        continue
                    pw = container.plot_widget
                    stats = pw.get_mark_stats()
                    if stats is None and getattr(pw, "mark_region", None) is None:
                        stats = pw.get_mark_stats(saved) if saved else None
                    entries.append((page.title, index, stats))
        else:
            for index, container in enumerate(self.mw.plot_widgets):
                if container.isVisible():
                    entries.append(
                        ("图 1", index, container.plot_widget.get_mark_stats())
                    )
        current = getattr(self.mw, "current_page", None)
        active_page = getattr(current, "title", None) if current is not None else None
        # 活动页名随刷新传入：统计窗口「仅当前页」开关跟随切页
        # （切页链路 restore_mark_regions → request_mark_stats_refresh(immediate)）
        window.update_stats(entries, active_page=active_page)

    def open_layout_dialog(self, page=None, parent=None):
        """调整可见行列；``page`` 为空时作用于当前页（顶栏入口的口径）。

        重排子图对话框内部也会复用本入口（传目标页与自身作为 parent），
        初值与落地都不再依赖 MainWindow 的「当前页」代理属性。
        """
        if self.mw.reject_when_loading("调整行列"):
            return
        target = page if page is not None else getattr(self.mw, "current_page", None)
        if target is None:
            return
        dlg = LayoutGridSelector(
            max_rows=target.rows_max,
            max_cols=target.cols_max,
            cur_rows=target.rows_current,
            cur_cols=target.cols_current,
            parent=parent if parent is not None else self.mw,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted:
            r, c = dlg.values()
            from src.ui.undo_commands import (
                PageVisibilityCommand,
                clear_undo_stack,
                push_undo_command,
                snapshot_page_layout,
            )

            # 行列变更入撤销栈（页级结构命令，需求 v0.7 §5.1 #7）
            before = snapshot_page_layout(target)
            try:
                self.set_plots_visible(r, c, page=target)
            except Exception:
                logger.exception("[LAYOUT] 调整可见行列失败")
                self.mw._broadcast("调整可见行列失败，详见日志", level="warn")
                # 落地中途失败：页面的行列/容器已被改了一部分，栈里的旧快照
                # 与现场已对不上 → 必须清栈（需求 FR8：禁止「既不入栈也不清
                # 栈」），否则后续撤销会恢复到与现场不符的旧状态。
                clear_undo_stack(self.mw, "调整可见行列失败")
                return
            after = snapshot_page_layout(target)
            if before is not None and after is not None and after != before:
                push_undo_command(
                    self.mw,
                    PageVisibilityCommand(
                        f"调整可见行列 {r}×{c}", target, before, after
                    ),
                )
            if hasattr(self.mw, 'plot_config_manager'):
                self.mw.plot_config_manager.save_auto_save(self.mw)
        dlg.deleteLater()

    def open_time_correction_dialog(self):
        self.mw._is_time_correction_active = False
        self.mw._time_correction_pinned_index_values = []
        dialog = TimeCorrectionDialog(self.mw.factor, self.mw.offset, self.mw)
        if dialog.window_geometry:
            dialog.restoreGeometry(dialog.window_geometry)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        # values() 读的是弹窗里的控件，必须在 deleteLater 之前取完
        new_factor, new_offset = dialog.values() if accepted else (None, None)
        dialog.deleteLater()
        self.mw._is_time_correction_active = False
        self.mw._time_correction_pinned_index_values = []
        if not accepted:
            return
        # 校验与落地都在 apply_time_correction 里：状态栏中段的 x 轴抽屉走的是
        # 同一条，对话框这里只负责用模态框报错
        if not self.apply_time_correction(new_factor, new_offset):
            QMessageBox.warning(self.mw, "错误", "Factor 必须是正数")

    def apply_time_correction(self, new_factor: float, new_offset: float) -> bool:
        """把全局 x 轴基准改成 factor/offset，并重画所有已开子图。

        顶部「时间修正」对话框与状态栏中段的 x 轴抽屉**共用这一条**：改基准
        顺带要保住当前可视 x 范围、反算已固定游标的位置、刷新标记区统计，两处
        各写一份必然漂移。返回 False 表示 factor 非法，由调用方按自己的方式提示
        （对话框弹模态、抽屉走状态栏播报）。
        """
        if not np.isfinite(new_factor) or new_factor <= 0:
            return False

        old_factor = self.mw.factor
        old_offset = self.mw.offset
        # D4：时间基准即将改变，冻结的 X 数值失效 → 自动解锁+播报
        # （顶部对话框与 x 轴抽屉共用此路，一处覆盖两入口）。
        # 同值应用不解锁（review m2）：容差取 spinbox 6 位小数的量化往返误差
        # （频率 0.333333 Hz 反推 factor=3.000003，rel≈1e-6；第二轮 m2），
        # 精确相等会让抽屉原值点「应用」误判"基准改变"
        same_base = (
            math.isclose(new_factor, old_factor, rel_tol=1e-5, abs_tol=1e-12)
            and math.isclose(new_offset, old_offset, rel_tol=1e-5, abs_tol=1e-6)
        )
        if not same_base:
            unlock = getattr(self.mw, "set_x_axis_locked", None)
            if unlock is not None:
                unlock(False, reason="时间基准已改变")
            # 时间基准变了，曲线数据域全变：旧命令一律作废（需求 §2.2 / FR8）
            from src.ui.undo_commands import clear_undo_stack

            clear_undo_stack(self.mw, "时间修正")
        self.mw.factor = new_factor
        self.mw.offset = new_offset
        self.mw._is_time_correction_active = True
        self.mw._time_correction_pinned_index_values = []
        try:
            if self.mw.cursor_btn.isChecked():
                mode = getattr(self.mw, "cursor_mode", "1 free cursor")
                if (
                    mode != "1 free cursor"
                    and old_factor != 0
                    and self.mw.pinned_x_values
                ):
                    for x_val in self.mw.pinned_x_values:
                        if x_val is None or not np.isfinite(x_val):
                            continue
                        index_pos = (x_val - old_offset) / old_factor
                        if np.isfinite(index_pos):
                            self.mw._time_correction_pinned_index_values.append(
                                index_pos
                            )
        except Exception:
            logger.warning(
                "时间修正 pin 值反算失败，重置为空列表",
                exc_info=True,
            )
            self.mw._time_correction_pinned_index_values = []

        try:
            if self.mw.plot_widgets:
                curr_min, curr_max = self.mw.plot_widgets[
                    0
                ].plot_widget.view_box.viewRange()[0]
            else:
                curr_min, curr_max = 0, 1

            # 数据层：所有页的曲线都必须按新基准重算；场景层（X limits /
            # vline / 标记区）只对当前页立即执行，隐藏页标脏等切页补建
            # （设计文档 §6.7 时间修正落地顺序）。
            pages = list(getattr(self.mw, "pages", None) or [])
            if pages:
                current_page = getattr(self.mw, "current_page", None)
                for page in pages:
                    scene = page is current_page
                    for container in list(getattr(page, "plot_widgets", [])):
                        widget = getattr(container, "plot_widget", None)
                        if widget is None:
                            continue
                        widget.update_time_correction(
                            new_factor,
                            new_offset,
                            scene=scene,
                            sync_min_xrange=False,
                        )
            else:
                for container in self.mw.plot_widgets:
                    container.plot_widget.update_time_correction(
                        new_factor,
                        new_offset,
                        sync_min_xrange=False,
                    )

            # 所有页的局部密度已按新基准重算：全局只汇总一次；随后按新密度
            # 重写当前页 limits。循环内写的是上一轮全局密度，而
            # _set_min_x_range 只扩不缩，不补这一次会让小样本的 limits 永久超宽。
            # 放在最终 setXRange 之前，保证视窗按新 minXRange 落地。
            cursor_sync = getattr(self.mw, "cursor_sync_manager", None)
            if cursor_sync is not None:
                cursor_sync._sync_min_xrange()
            for container in list(getattr(self.mw, "plot_widgets", [])):
                if getattr(container, "isHidden", lambda: False)():
                    continue
                plot_widget = getattr(container, "plot_widget", None)
                if plot_widget is not None and _widget_alive(plot_widget):
                    plot_widget._refresh_global_x_limits()

            if old_factor != 0:
                index_min = (curr_min - old_offset) / old_factor
                index_max = (curr_max - old_offset) / old_factor
                new_min = new_offset + new_factor * index_min
                new_max = new_offset + new_factor * index_max
            else:
                datalength = (
                    self.mw.loader.datalength
                    if hasattr(self.mw, "loader")
                    else 1
                )
                new_min = new_offset + new_factor * 1
                new_max = new_offset + new_factor * datalength

            if self.mw.plot_widgets:
                first_plot = self.mw.plot_widgets[0].plot_widget
                first_plot.view_box.enableAutoRange(x=False)
                first_plot.view_box.setXRange(new_min, new_max, padding=0)
                self.mw.cursor_sync_manager._realign_pinned_cursor_after_time_correction(
                    old_factor, old_offset, new_factor, new_offset
                )

            self.request_mark_stats_refresh(immediate=True)
        finally:
            self.mw._is_time_correction_active = False
            self.mw._time_correction_pinned_index_values = []

        self.mw._update_axis_segment()
        self.mw._broadcast(
            f"已应用 x 轴基准：系数 {new_factor:g}，偏移 {new_offset:g}"
        )
        return True

    def update_mark_regions_on_layout_change(self, page=None):
        """布局变更后重建标记区（页作用域，设计文档 §6.4 #5）。"""
        target = page if page is not None else getattr(self.mw, "current_page", None)
        if target is not None and hasattr(target, "restore_mark_regions"):
            target.restore_mark_regions()

    def _unregister_global_event_filter(self):
        if not getattr(self.mw, "_drop_event_filter_registered", False):
            return
        app = QApplication.instance()
        if app:
            app.removeEventFilter(self.mw)
        self.mw._drop_event_filter_registered = False

    def _is_supported_drop(self, mime_data) -> bool:
        """检查 MIME 数据是否包含支持的文件类型 URL

        先 normalize 再判后缀：Windows 上拖拽的 UNC 路径经 Qt 会变成
        ``//host/share/x.csv``，不规范化会让判定与后续加载用两种形态。
        """
        if not mime_data.hasUrls():
            return False
        urls = mime_data.urls()
        return any(
            normalize_input_path(u.toLocalFile()).lower().endswith(
                (".csv", ".txt", ".mfile", ".t00", ".t01", ".t10", ".t11", ".xlsx", ".xlsm")
            )
            or self.mw.file_loader_manager._extract_file_extension(
                normalize_input_path(u.toLocalFile())
            )
            is not None
            for u in urls
        )

    def _handle_event_filter(self, obj, event):
        mw = self._mw_ref()
        if mw is None or not isinstance(obj, QWidget):
            return False
        if obj.window() is not mw:
            return False
        etype = event.type()
        if (
            etype == QEvent.Type.MouseButtonDblClick
            and event.button() == Qt.MouseButton.LeftButton
            and hasattr(mw, "main_splitter")
            and obj is mw.main_splitter.handle(1)
        ):
            # D3：splitter 手柄双击切换变量区折叠态（app 级过滤器收到手柄事件）
            self.toggle_var_pane(reason="handle_double_click")
            return True
        if etype == QEvent.Type.DragEnter:
            if event.mimeData().hasUrls():
                if self._is_supported_drop(event.mimeData()):
                    self.show_drop_overlay()
                    self.mw.drop_overlay.adjust_text(file_type_supported=True)
                    event.acceptProposedAction()
                    return True
                else:
                    self.show_drop_overlay()
                    self.mw.drop_overlay.adjust_text(file_type_supported=False)
                    event.ignore()
                    return True
            # 非 URL 拖入（如文本变量拖拽），交由子控件处理
            return False
        elif etype == QEvent.Type.DragLeave:
            self.hide_drop_overlay()
            # 胶囊自己要在 leave 时收掉高亮；其余控件维持既有（吞掉）行为，
            # PlotWidget 指示器残留是另一条既有缺陷，不在本轮 scope（D-A9）
            tabs = getattr(mw, "plot_tabs", None)
            if tabs is not None and obj is getattr(tabs, "shelf_capsule", None):
                return False
            return True
        elif etype == QEvent.Type.DragMove:
            if event.mimeData().hasUrls():
                if self._is_supported_drop(event.mimeData()):
                    event.acceptProposedAction()
                    return True
            # 非 URL 拖入（如文本变量拖拽），交由子控件处理
            return False
        elif etype == QEvent.Type.Drop:
            self.hide_drop_overlay()
            if event.mimeData().hasUrls():
                urls = event.mimeData().urls()
                for u in urls:
                    # 拖拽是本次路径报障的唯一源头：Qt 的 toLocalFile() 在 Windows
                    # 上把 UNC 产出成 "//host/share/x.csv"（正斜杠 + 主机名小写），
                    # 不规范化就会一路原样存进 loader.path 并被用户复制出去
                    path = normalize_input_path(u.toLocalFile())
                    if (
                        path.lower().endswith(
                            (".csv", ".txt", ".mfile", ".t00", ".t01", ".t10", ".t11", ".xlsx", ".xlsm")
                        )
                        or self.mw.file_loader_manager._extract_file_extension(path) is not None
                    ):
                        self.mw.file_loader_manager.load_csv_file(path)
                        event.accept()
                        return True
        return False

    def show_drop_overlay(self):
        """拖拽悬停遮罩：只做视觉反馈。

        遮罩是 centralWidget 的子控件，``activateWindow()`` 会作用到**顶层窗口**
        （Qt 语义：等同点一下标题栏），在别人的拖拽会话里把主窗口抢到前台 ——
        现场表现为"拖动文件经过 csv_plot 时窗口跳到前面、打断移动"。
        沿用 ``_on_shelf_capsule_hover`` 的意图：只 ``show()``，不显式
        raise/activate；遮罩本身不接收键盘输入，不需要焦点。
        （注：该处最小化分支的 ``showNormal()`` 自身会激活窗口，不是完整范本。）
        drop 之后的置前由 ``load_csv_file`` 的 finally 负责，不在这里做。
        """
        self.mw.drop_overlay.setGeometry(self.mw.centralWidget().rect())
        self.mw.drop_overlay.raise_()
        self.mw.drop_overlay.show()

    def hide_drop_overlay(self):
        self.mw.drop_overlay.hide()

    def create_subplots_matrix(self, m: int, n: int):
        """建矩阵门面（默认当前页）：既有 e2e 直接调用，签名保持不变。"""
        page = getattr(self.mw, "current_page", None)
        if page is None or not hasattr(page, "build_matrix"):
            logger.warning("[LAYOUT] create_subplots_matrix: 当前没有可用页，忽略")
            return
        from src.ui.undo_commands import clear_undo_stack

        # 建矩阵改了页级结构：旧命令一律作废（需求 §2.2 / FR8）
        clear_undo_stack(self.mw, "建立子图矩阵")
        page.build_matrix(m, n, deps=getattr(page, "services", None))

    def set_row_height(self, row: int, percentage: int) -> None:
        page = getattr(self.mw, "current_page", None)
        if page is not None:
            page.set_row_height(row, percentage)

    def set_all_row_height(self, percentage: int) -> None:
        page = getattr(self.mw, "current_page", None)
        if page is not None:
            page.set_all_row_height(percentage)

    def get_row_height(self, row: int) -> int:
        page = getattr(self.mw, "current_page", None)
        if page is not None:
            return page.get_row_height(row)
        return 100

    def set_plots_visible(self, row_set: int = 1, col_set: int = 1, page=None):
        """设置可见绘图区（门面，默认当前页）。"""
        target = page if page is not None else getattr(self.mw, "current_page", None)
        if target is None:
            return
        logger.debug(
            "[LAYOUT] set_plots_visible: rows=%d cols=%d (max %dx%d)",
            row_set, col_set, target.rows_max, target.cols_max,
        )
        target.apply_visibility(row_set, col_set)

    def _apply_visibility(self, row_set, col_set, m=None, n=None):
        """兼容旧签名：可见性 + 同步 + stretch 统一由页处理。"""
        page = getattr(self.mw, "current_page", None)
        if page is not None:
            page.apply_visibility(row_set, col_set)

    def _sync_xlink_after_visibility_change(self, row_set, col_set):
        page = getattr(self.mw, "current_page", None)
        if page is not None:
            page.sync_xlink_after_visibility_change(row_set, col_set)

    def _adjust_stretch_and_range(self, row_set, col_set):
        page = getattr(self.mw, "current_page", None)
        if page is not None:
            page.adjust_stretch_and_range(row_set, col_set)
