"""MainWindow 光标同步与图表同步管理器"""

from __future__ import annotations
import numpy as np
from collections import OrderedDict

from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QMessageBox

from src.core.config import (
    MIN_INDEX_LENGTH,
    safe_qt_op,
    is_grouped_loader,
    compute_global_x_limits,
    widget_alive,
)
from src.core.data_types import (
    DRAW_MODE_SOURCE_USER,
    LINE_PRESET_AUTO,
    SYMBOL_POLICY_AUTO,
    step_mode_for,
)
from src.core.curve_transform import reproject
from src.core.logger import get_logger
from src.ui.main_window_base_manager import MainWindowBaseManager

logger = get_logger(__name__)


class CursorSyncManager(MainWindowBaseManager):

    def filter_variables(self):
        if self.mw.var_names is None:
            return

        name_text = self.mw.filter_input.text().lower()
        unit_text = self.mw.unit_filter_input.text().lower()
        name_keywords = name_text.split() if name_text else []
        unit_keywords = unit_text.split() if unit_text else []

        # R5 / S1：来源筛选与关键词是 AND；无关键词但启用来源筛选时
        # 不能走 show_all_rows 短路。
        source_filter = None
        state = getattr(self.mw, "_source_filter_state", None)
        if state is not None and state.has_active():
            source_filter = state.allows

        # 无过滤条件：显示全部行
        if not name_keywords and not unit_keywords and source_filter is None:
            self.mw.list_widget.show_all_rows()
            self._notify_filter_entry_state()
            self._notify_variable_info()
            return

        # 有关键词：通过隐藏行来过滤
        self.mw.list_widget.hide_non_matching(
            name_keywords,
            unit_keywords,
            self.mw.units,
            source_filter=source_filter,
        )
        self._notify_filter_entry_state()
        self._notify_variable_info()

    def _notify_variable_info(self) -> None:
        """过滤后刷新信息条（无匹配提示 / 已筛选计数）。"""
        updater = getattr(self.mw, "_update_variable_info", None)
        if callable(updater):
            updater()

    def _notify_filter_entry_state(self) -> None:
        updater = getattr(self.mw, "_sync_filter_entry_state", None)
        if callable(updater):
            updater()

    def reset_plots_after_loading(
        self, index_xMin, index_xMax, *, reason: str | None = None
    ):
        containers = self._iter_all_containers()
        try:
            # 数据层全量：reload 决定重置时，隐藏页的旧曲线也必须清掉（§7.2 #2）
            for container in containers:
                container.plot_widget.clear_plot_item()
                container.plot_widget.reset_plot(index_xMin, index_xMax)
                container.plot_widget.clear_value_cache()
                container.plot_widget.reset_pin_state()
                if self._defers_scene_write(container.plot_widget):
                    self._mark_dirty(container.plot_widget)

            self.mw.cursor_mode = "1 free cursor"
            self.mw.pinned_x_values = []
            if self.mw.mark_stats_window:
                self.mw.mark_stats_window.hide()
                self.mw.mark_stats_window.clear_stats()

            if self.mw.mark_region_btn.isChecked():
                self.mw.mark_region_btn.setChecked(False)
                self.mw.layout_manager.toggle_mark_region(False)
            # 数据已整体更换：必须在 toggle(False) 之后清——关闭路径会把
            # 幸存 region 的旧域区间回写到 saved_mark_range（供下次开启），
            # 先清会被这段回灌复活成对新数据无意义的死值
            self.mw.saved_mark_range = None

            self.mw._enum_text_maps = {}

        finally:
            for container in containers:
                widget = container.plot_widget
                try:
                    has_data = bool(widget.curves)
                    if has_data and not self._defers_scene_write(widget):
                        widget._queue_ui_refresh(immediate=True, stats=False)
                except Exception:
                    logger.debug("刷新 cursor UI 失败", exc_info=True)

    def _iter_all_containers(self):
        """跨页容器快照（优先 mw.iter_all_plot_widgets，已过滤销毁项）。"""
        iter_all = getattr(self.mw, "iter_all_plot_widgets", None)
        if callable(iter_all):
            return list(iter_all())
        return list(getattr(self.mw, "plot_widgets", []) or [])

    def _defers_scene_write(self, widget) -> bool:
        """非当前页只许写状态：置页脏，切页时由 ``restore_scene`` 补建（§6.3 #3）。"""
        page = getattr(widget, "page", None)
        if page is None:
            return False
        current = getattr(self.mw, "current_page", None)
        return current is not None and page is not current

    @staticmethod
    def _mark_dirty(widget) -> None:
        marker = getattr(widget, "mark_dirty_for_activation", None)
        if callable(marker):
            marker()

    def _get_cursor_source_plot(self, source_plot=None):
        if source_plot is not None and hasattr(source_plot, "view_box"):
            return source_plot
        # 兜底顺序：当前页可见 → 当前页任意 → 全局任意（§6.3 #5）
        current = getattr(self.mw, "current_page", None)
        if current is not None:
            candidates = list(getattr(current, "plot_widgets", []) or [])
        else:
            candidates = list(getattr(self.mw, "plot_widgets", []) or [])
        for container in candidates:
            widget = getattr(container, "plot_widget", None)
            if widget is not None and container.isVisible():
                return widget
        for container in candidates:
            widget = getattr(container, "plot_widget", None)
            if widget is not None:
                return widget
        for container in self._iter_all_containers():
            widget = getattr(container, "plot_widget", None)
            if widget is not None:
                return widget
        return None

    def refresh_cursor_labels(self, page=None) -> None:
        """清节流时间戳并补刷一次标签（切页/模式切换共用收尾）。"""
        if page is not None:
            containers = list(getattr(page, "plot_widgets", []) or [])
        else:
            containers = list(getattr(self.mw, "plot_widgets", []) or [])
        for container in containers:
            widget = getattr(container, "plot_widget", None)
            if widget is None:
                continue
            if hasattr(widget, "_last_cursor_update_time"):
                widget._last_cursor_update_time = 0
            safe_qt_op(widget.update_cursor_label)

    def _get_cursor_view_range(self, source_plot=None):
        plot = self._get_cursor_source_plot(source_plot)
        if plot is None or not hasattr(plot, "view_box"):
            return None, None
        try:
            view_min, view_max = plot.view_box.viewRange()[0]
            return view_min, view_max
        except Exception as e:
            logger.debug("获取视图范围失败: %s", e)
            return None, None

    @staticmethod
    def _clamp_value(value, min_val, max_val):
        return max(min_val, min(max_val, value))

    def _calc_second_cursor_position(self, pinned_x, view_min, view_max):
        if view_min is None or view_max is None:
            return pinned_x
        if view_min > view_max:
            view_min, view_max = view_max, view_min
        clamped = self._clamp_value(pinned_x, view_min, view_max)
        threshold = view_min + 0.6 * (view_max - view_min)
        if clamped <= threshold:
            return clamped + (view_max - clamped) / 2
        return view_min + (clamped - view_min) / 2

    def _select_farthest_cursor_index(self, context_x):
        if not self.mw.pinned_x_values:
            return None
        if context_x is None:
            return len(self.mw.pinned_x_values) - 1
        distances = [abs(x - context_x) for x in self.mw.pinned_x_values]
        return int(np.argmax(distances))

    def _apply_cursor_mode_to_plots(self):
        for container in self._iter_all_containers():
            widget = getattr(container, "plot_widget", None)
            if widget is None:
                continue
            if self._defers_scene_write(widget):
                widget.mark_dirty_for_activation()
                continue
            widget.apply_cursor_mode(self.mw.cursor_mode, self.mw.pinned_x_values)

    def set_cursor_mode(self, mode, *, source_plot=None, context_x=None):
        if mode == "off":
            if self.mw.cursor_btn.isChecked():
                self.toggle_cursor_all(False)
            return
        if mode not in ("1 free cursor", "1 anchored cursor", "2 anchored cursor"):
            return
        if not hasattr(self.mw, "cursor_btn") or not self.mw.cursor_btn.isChecked():
            self.toggle_cursor_all(True)

        self.mw.last_valid_cursor_mode = mode

        prev_mode = getattr(self.mw, "cursor_mode", "1 free cursor")
        view_min, view_max = self._get_cursor_view_range(source_plot)

        if mode == "1 free cursor":
            self.mw.cursor_mode = mode
            self.mw.pinned_x_values = []
        elif mode == "1 anchored cursor":
            if prev_mode == "2 anchored cursor":
                remove_idx = self._select_farthest_cursor_index(context_x)
                if remove_idx is not None:
                    remaining = [
                        x
                        for idx, x in enumerate(self.mw.pinned_x_values)
                        if idx != remove_idx
                    ]
                    self.mw.pinned_x_values = remaining[:1]
            if not self.mw.pinned_x_values:
                pinned = context_x
                if pinned is None and source_plot is not None and hasattr(source_plot, "vline"):
                    pinned = source_plot.vline.value()
                if pinned is not None:
                    self.mw.pinned_x_values = [pinned]
            self.mw.cursor_mode = mode
        elif mode == "2 anchored cursor":
            if prev_mode == "1 free cursor" or not self.mw.pinned_x_values:
                pinned = context_x
                if (
                    pinned is None
                    and source_plot is not None
                    and hasattr(source_plot, "vline")
                ):
                    pinned = source_plot.vline.value()
                if pinned is not None:
                    second = self._calc_second_cursor_position(
                        pinned, view_min, view_max
                    )
                    self.mw.pinned_x_values = [pinned, second]
            elif prev_mode == "1 anchored cursor":
                pinned = self.mw.pinned_x_values[0] if self.mw.pinned_x_values else None
                if (
                    pinned is None
                    and source_plot is not None
                    and hasattr(source_plot, "vline")
                ):
                    pinned = source_plot.vline.value()
                if pinned is not None:
                    second = self._calc_second_cursor_position(
                        pinned, view_min, view_max
                    )
                    self.mw.pinned_x_values = [pinned, second]
            else:
                if len(self.mw.pinned_x_values) == 1:
                    second = self._calc_second_cursor_position(
                        self.mw.pinned_x_values[0], view_min, view_max
                    )
                    self.mw.pinned_x_values = [self.mw.pinned_x_values[0], second]
            self.mw.cursor_mode = mode

        self._apply_cursor_mode_to_plots()
        self.refresh_cursor_labels()

    def set_cursor_enabled(self, enabled: bool) -> None:
        if self.mw.cursor_btn:
            self.mw.cursor_btn.setChecked(enabled)

    def is_cursor_enabled(self) -> bool:
        if self.mw.cursor_btn:
            return self.mw.cursor_btn.isChecked()
        return False

    def toggle_cursor_all(self, checked):
        containers = self._iter_all_containers()
        if not containers:
            return
        for container in containers:
            widget = getattr(container, "plot_widget", None)
            if widget is None:
                continue
            if self._defers_scene_write(widget):
                widget.mark_dirty_for_activation()
                continue
            if checked and self.mw.cursor_values_hidden:
                widget.toggle_cursor(False, hide_values_only=True)
            else:
                widget.toggle_cursor(checked)
        if checked:
            self.mw.cursor_mode = "1 free cursor"
            self.mw.pinned_x_values = []
            self._apply_cursor_mode_to_plots()
        else:
            self.mw.cursor_mode = "1 free cursor"
            self.mw.pinned_x_values = []
        self.mw.cursor_btn.setChecked(checked)
        # 按钮文案恒为「游标」：勾选态由 accent 字色 + 浅底双通道表达，
        # 改文案会让图标条宽度随状态跳动。
        if checked:
            # 须在 setChecked(True) 之后：sync_crosshair 入口检查按钮状态
            self._place_free_cursor_on_open()
            # 落点后立即同步刷标签：toggle_cursor 已把圆点/数值标签画在旧位置，
            # 而 sync_crosshair 的标签刷新走 16ms 定时器——不补这一刀，首帧会渲染
            # "线在新位置、标签在旧位置"的撕裂态（用户可见的"闪一下"）。
            self.refresh_cursor_labels()

    def _place_free_cursor_on_open(self):
        """打开自由游标时的落点（方案 B + 鼠标快照）。

        出生值 x=0 会被 setBounds 钳到数据域左端，红线与 Y 轴/曲线起点
        重叠，用户以为游标没打开。落点规则：
        1. 鼠标在某个可见子图绘图区内 → 落鼠标 X（打开瞬间一次性快照，
           不是持续全局跟随；解决"按 Ctrl+R 时线不在鼠标下"）；
        2. 鼠标在所有绘图区外 → 落源 plot 视图中央。
        均钳进游标域后走 sync_crosshair 同步到所有可见子图。
        固定模式不受影响：右键菜单带 context_x 会立即覆盖此位置。
        """
        under = self._mouse_plot_under_cursor()
        if under is not None:
            x, widget = under
            domain = widget._cursor_x_domain()
            if domain is not None:
                x = self._clamp_value(x, domain[0], domain[1])
            self.sync_crosshair(x, widget)
            return
        source = self._get_cursor_source_plot()
        if source is None or not hasattr(source, "view_box"):
            return
        try:
            view_min, view_max = source.view_box.viewRange()[0]
        except Exception as e:
            logger.debug("打开游标取视图范围失败: %s", e)
            return
        if view_min is None or view_max is None:
            return
        center = (view_min + view_max) / 2
        domain = source._cursor_x_domain()
        if domain is not None:
            center = self._clamp_value(center, domain[0], domain[1])
        self.sync_crosshair(center, source)

    def _mouse_plot_under_cursor(self):
        """一次性快照：鼠标在可见子图绘图区内则返回 (view_x, widget)。

        判定与 mouse_moved 同口径（plot_item.sceneBoundingRect），排除
        legend/坐标轴等区域。不在任何绘图区内返回 None。
        """
        try:
            global_pos = QCursor.pos()
            for container in self.mw.plot_widgets:
                if not container.isVisible():
                    continue
                widget = container.plot_widget
                scene_pos = widget.mapToScene(widget.mapFromGlobal(global_pos))
                if widget.plot_item.sceneBoundingRect().contains(scene_pos):
                    view_x = widget.plot_item.vb.mapSceneToView(scene_pos).x()
                    return view_x, widget
        except Exception as e:
            logger.debug("打开游标读取鼠标位置失败: %s", e)
        return None

    def realign_pinned_cursor_after_time_correction(
        self, old_factor, old_offset, new_factor, new_offset
    ):
        all_containers = self._iter_all_containers()
        if not all_containers:
            return

        if getattr(self.mw, "cursor_mode", "1 free cursor") == "1 free cursor":
            return

        # 时间修正入口已拒绝非正/非有限 factor；realign 被直调时同样自保
        if (
            not np.isfinite(new_factor)
            or new_factor <= 0
            or not np.isfinite(new_offset)
        ):
            return

        pinned_indices = list(
            getattr(self.mw, "_time_correction_pinned_index_values", []) or []
        )
        if not pinned_indices:
            pinned_values = list(getattr(self.mw, "pinned_x_values", []) or [])
            if not pinned_values:
                return
            if old_factor == 0:
                return
            for pinned_value in pinned_values:
                if pinned_value is None or not np.isfinite(pinned_value):
                    continue
                index_pos = (pinned_value - old_offset) / old_factor
                if np.isfinite(index_pos):
                    pinned_indices.append(index_pos)
        if not pinned_indices:
            return

        # loader 类型决定 index_pos 的量纲（R8F-P1-02）：
        # - 分组 loader（MDF/BLF）：original_index 是时间（秒），不是行号。
        #   按新基准线性映射后收敛到权威全局“裸”数据域（compute_global_x_limits
        #   的 min_x/max_x；已套新 factor/offset、含 min==max 扩展、不含 ±5% padding），
        #   绝不能用 datalength（采样点数）当上界。
        # - 非分组（CSV/Excel）：original_index 是 1 基行号，保持既有
        #   [1, datalength] 行索引钳制语义不变。
        loader = getattr(self.mw, "loader", None)
        grouped = is_grouped_loader(loader)

        new_display_values = []
        if grouped:
            limits = compute_global_x_limits(
                loader, factor=new_factor, offset=new_offset
            )
            domain = (limits[0], limits[1]) if limits is not None else None
            for index_pos in pinned_indices:
                if index_pos is None or not np.isfinite(index_pos):
                    continue
                new_display_x = new_offset + new_factor * index_pos
                if not np.isfinite(new_display_x):
                    continue
                if domain is not None:
                    new_display_x = min(max(new_display_x, domain[0]), domain[1])
                new_display_values.append(new_display_x)
        else:
            datalength = 0
            if loader is not None:
                datalength = max(int(getattr(loader, "datalength", 0) or 0), 0)
            elif all_containers:
                first_widget = all_containers[0].plot_widget
                first_ci = next(iter(first_widget.curves.values()), None)
                if first_ci is not None and first_ci.original_index is not None:
                    datalength = len(first_ci.original_index)
            for index_pos in pinned_indices:
                if index_pos is None or not np.isfinite(index_pos):
                    continue
                if datalength > 0:
                    index_pos = min(max(index_pos, 1), datalength)
                new_display_x = new_offset + new_factor * index_pos
                if np.isfinite(new_display_x):
                    new_display_values.append(new_display_x)

        if not new_display_values:
            return

        self.mw.pinned_x_values = new_display_values
        # 与 PlotWidget.pinned_index_values 同口径（最终显示值在新基准下的反算）
        self.mw.pinned_index_values = [
            (value - new_offset) / new_factor for value in new_display_values
        ]

        for container in all_containers:
            widget = getattr(container, "plot_widget", None)
            if widget is None:
                continue
            if self._defers_scene_write(widget):
                # 隐藏页只记脏：pin 值是全局的，切页时 restore_scene 按新基准重建
                widget.mark_dirty_for_activation()
                continue

            previous_suppress = getattr(widget, "_suppress_pin_update", False)
            widget._suppress_pin_update = True
            try:
                # 统一版：有可见曲线时用本图曲线域，否则用全局数据 X 域（唯一权威源，
                # 随当前 factor/offset 现算）。曾经这里手写 offset+factor*1 / datalength，
                # 与 compute_global_x_limits 是同一公式的两份实现，容易漂移。
                x_arrays = widget._collect_visible_curve_arrays('x_data')
                if x_arrays:
                    combined = np.concatenate(x_arrays)
                    widget._set_vline_bounds(
                        [np.nanmin(combined), np.nanmax(combined)]
                    )
                else:
                    # 本图无可见曲线：回落到全局数据 X 域（随当前 factor/offset 现算）；
                    # loader 也无效时内部会写 [None, None]，即放开成无界
                    widget._apply_cursor_x_domain()

                widget.apply_cursor_mode(self.mw.cursor_mode, new_display_values)
                if hasattr(widget.view_box, "is_cursor_pinned"):
                    widget.view_box.is_cursor_pinned = True
                if hasattr(widget, "_last_cursor_update_time"):
                    widget._last_cursor_update_time = 0
                widget.update_cursor_label()
            finally:
                widget._suppress_pin_update = previous_suppress

    def sync_crosshair(self, x, sender_widget):
        if not self.mw.cursor_btn.isChecked():
            return
        if getattr(self.mw, "cursor_mode", "1 free cursor") != "1 free cursor":
            return
        if getattr(self.mw, "_is_loading_new_data", False):
            return
        if self.mw._is_syncing_crosshair:
            return

        if sender_widget and getattr(sender_widget, "_is_interacting", False):
            return

        if self.mw._pending_crosshair_x is not None:
            if abs(x - self.mw._pending_crosshair_x) < 0.0001:
                return

        self.mw._is_syncing_crosshair = True
        try:
            has_pinned_plot = any(
                c.plot_widget.is_cursor_pinned
                for c in self.mw.plot_widgets
                if c.isVisible() and hasattr(c.plot_widget, "is_cursor_pinned")
            )

            if has_pinned_plot:
                return

            for container in self.mw.plot_widgets:
                if not container.isVisible():
                    continue
                w = container.plot_widget
                if getattr(w, "_is_interacting", False):
                    continue
                if getattr(w, "_is_updating_data", False):
                    continue
                w.vline.setVisible(True)
                with QSignalBlocker(w.vline):
                    w.vline.setPos(x)

            self.mw._pending_crosshair_x = x
            if not self.mw._crosshair_update_timer.isActive():
                self.mw._crosshair_update_timer.start(16)

        finally:
            self.mw._is_syncing_crosshair = False

    def _flush_crosshair_updates(self):
        if self.mw._is_loading_new_data:
            self.mw._pending_crosshair_x = None
            return

        self.mw._pending_crosshair_x = None

        for container in self.mw.plot_widgets:
            if not container.isVisible():
                continue
            w = container.plot_widget
            if getattr(w, "_is_interacting", False):
                continue
            if getattr(w, "_is_updating_data", False):
                continue
            safe_qt_op(w.update_cursor_label)

    def reset_all_pin_states(self):
        self.mw.cursor_mode = "1 free cursor"
        self.mw.pinned_x_values = []
        for container in self._iter_all_containers():
            widget = getattr(container, "plot_widget", None)
            if widget is None:
                continue
            if self._defers_scene_write(widget):
                widget.mark_dirty_for_activation()
                continue
            widget.reset_pin_state()

    @staticmethod
    def _page_plot_counts(page) -> tuple[int, int]:
        curves = invalid = 0
        for container in page.plot_widgets:
            widget = container.plot_widget
            curves += len(getattr(widget, "curves", None) or [])
            invalid += len(getattr(widget, "invalid_curves", None) or [])
        return curves, invalid

    def request_clear_current_page(self) -> bool:
        """顶部用户入口：只清当前页，有内容时确认，默认否/取消。"""
        if self.mw.reject_when_loading("清空当前页"):
            return False
        page = self.mw.current_page
        if (
            page is None
            or page not in self.mw.pages
            or not widget_alive(page.widget)
        ):
            return False
        curves, invalid = self._page_plot_counts(page)
        if curves or invalid:
            if curves and invalid:
                detail = f"{curves} 条曲线（另有 {invalid} 个失效占位）"
            elif curves:
                detail = f"{curves} 条曲线"
            else:
                detail = f"{invalid} 个失效占位"
            reply = QMessageBox.question(
                self.mw,
                "清空当前页",
                f"将清空「{page.title}」中的 {detail}，此操作无法撤销，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return False
        if self.mw.reject_when_loading("清空当前页"):
            return False
        if (
            page not in self.mw.pages
            or not widget_alive(page.widget)
        ):
            return False
        return self.clear_current_page(page)

    def clear_current_page(self, page=None) -> bool:
        """无确认清空指定页的全部子图；共享缓存与全局标记区间保持不变。"""
        target = self.mw.current_page if page is None else page
        if (
            target is None
            or target not in self.mw.pages
            or not widget_alive(target.widget)
        ):
            return False
        curves, invalid = self._page_plot_counts(target)
        if not curves and not invalid:
            return False
        from src.ui.plot_add_coordinator import cancel_pending_for_page

        # 整页作废：先取消该页（含隐藏子图）在途异步添加，再清可见资产
        cancel_pending_for_page(self.mw, target)
        if curves:
            self.mw.set_x_axis_locked(False, reason="绘图已清空")
        for container in list(target.plot_widgets):
            widget = container.plot_widget
            widget.clear_plot_item(clear_invalid=True)
            widget.reset_pin_state()
            if self._defers_scene_write(widget):
                self._mark_dirty(widget)
        self.mw.layout_manager.request_mark_stats_refresh(immediate=True)
        # 清页是结构性动作（需求 D3 / FR8）：不入栈，但旧命令一律作废。
        self._clear_undo_stack("清空当前页")
        if curves:
            self.mw._announce_cleared_plots("已清空当前页", curves)
        else:
            self.mw._broadcast(f"已清空当前页 · {invalid} 个失效占位")
        return True

    def _clear_undo_stack(self, reason: str) -> None:
        """清空主窗口的撤销栈（结构性动作之后，幂等）。

        组件测试用的宿主替身没有撤销栈，故按 hasattr 兜底。
        """
        clear = getattr(self.mw, "_clear_undo_stack", None)
        if callable(clear):
            clear(reason)

    def clear_all_plots(self):
        """程序化全局清空，不弹确认框（重选库/关末页/测试等路径）。"""
        if self.mw.reject_when_loading("清空全部页"):
            return
        from src.ui.plot_add_coordinator import cancel_pending_for_all_plots

        cancel_pending_for_all_plots(self.mw)
        # CAN 重选必须跨页清除旧库曲线，否则隐藏页会在 _apply_loader(is_reload=True)
        # 里按同名静默重绑到新数据；顶部用户入口另走 clear_current_page。
        # 隐藏页先清旧场景，再置脏等待激活链补建游标和标记区。
        containers = self._iter_all_containers()
        # 播报里的数目在清之前取（全部子图，含不可见的容器——它们同样被清）
        cleared = sum(len(c.plot_widget.curves) for c in containers)
        for container in containers:
            widget = container.plot_widget
            widget.clear_plot_item(clear_invalid=True)
            widget.clear_value_cache()
            widget.reset_pin_state()
            if self._defers_scene_write(widget):
                self._mark_dirty(widget)
        self.mw.value_cache = OrderedDict()
        self.mw._enum_text_maps = {}
        self.mw.saved_mark_range = None
        self.mw.layout_manager.request_mark_stats_refresh(immediate=True)
        # 全局清空是结构性动作（需求 D3 / FR8）：不入栈，但旧命令一律作废。
        self._clear_undo_stack("清空全部页")
        self.mw._announce_cleared_plots("已清除全部页", cleared)

    def collect_global_x_range(
        self, curves_filter: str = "visible"
    ) -> tuple[float | None, float | None]:
        all_mins: list[float] = []
        all_maxs: list[float] = []

        for container in self.mw.plot_widgets:
            if not container.isVisible():
                continue
            x_min, x_max = container.plot_widget.get_curve_x_limits(curves_filter)
            if x_min is not None and x_max is not None:
                all_mins.append(x_min)
                all_maxs.append(x_max)

        if not all_mins:
            # 回退同样必须套当前 factor/offset：直接返回 index 空间（raw
            # global_time_range / datalength）会让「全部自适应」、布局换行时的
            # X 同步、以及 reload 的 pinned 钳制把视窗/游标钉回未修正的时间轴。
            src = self._get_cursor_source_plot()
            fallback = src._cursor_x_domain() if src is not None else None
            if fallback is not None:
                logger.debug(
                    "[GLOBAL_X] collect_global_x_range: no visible plot data, "
                    "fallback=cursor_x_domain %s",
                    fallback,
                )
                return fallback
            logger.debug("[GLOBAL_X] collect_global_x_range: no data available")
            return (None, None)

        result = (min(all_mins), max(all_maxs))

        if result[0] == result[1]:
            expand_val = 0.5
            result = (result[0] - expand_val, result[1] + expand_val)

        logger.debug(
            "[GLOBAL_X] collect_global_x_range: filter=%s result=(%.4f, %.4f) "
            "from %d visible plots",
            curves_filter, result[0], result[1], len(all_mins),
        )
        return result

    def _compute_baseline_density(self):
        if not self.mw.loader or self.mw.loader.datalength == 0:
            self.mw._baseline_density = 0.0
            return

        if hasattr(self.mw.loader, "global_time_range"):
            t_min, t_max = self.mw.loader.global_time_range
        else:
            t_min, t_max = 1.0, float(self.mw.loader.datalength)

        span = t_max - t_min
        if span > 0:
            self.mw._baseline_density = float(self.mw.loader.datalength) / span
        else:
            self.mw._baseline_density = 0.0

    def _sync_min_xrange(self):
        # 密度是全局量（§7.2 #12/#18）：跨页收集，取所有页显式可见子图的
        # max_point_density；隐藏页的子图不是「不可见单元格」，必须用
        # isHidden() 而不是 isVisible()（R0，否则隐藏页密度被整体漏掉）。
        def _cell_shown(container) -> bool:
            is_hidden = getattr(container, "isHidden", None)
            if callable(is_hidden):
                return not is_hidden()
            # 组件测试的轻量替身只实现了 isVisible()
            is_visible = getattr(container, "isVisible", None)
            return bool(is_visible()) if callable(is_visible) else True

        iter_all = getattr(self.mw, "iter_all_plot_widgets", None)
        if callable(iter_all):
            all_containers = list(iter_all())
        else:
            all_containers = list(self.mw.plot_widgets)
        new_max = max(
            (
                container.plot_widget._max_point_density
                for container in all_containers
                if _cell_shown(container)
                and container.plot_widget._max_point_density > 0
            ),
            default=0.0,
        )

        if new_max == 0.0:
            new_max = self.mw._baseline_density

        if new_max != self.mw._global_max_density and new_max > 0:
            prev = self.mw._global_max_density
            self.mw._global_max_density = new_max
            min_range = MIN_INDEX_LENGTH / new_max
            # 场景写入只落在当前页；隐藏页的 limits 在其激活时由
            # _post_activation 重新应用（S4），此处不跨页碰 ViewBox。
            current_containers = list(self.mw.plot_widgets)
            logger.debug(
                "[MIN_XRANGE] _sync_min_xrange: density %.4f -> %.4f, min_range=%.4f, "
                "syncing to %d visible plots",
                prev, new_max, min_range,
                sum(1 for c in current_containers if _cell_shown(c)),
            )
            for container in current_containers:
                if _cell_shown(container):
                    container.plot_widget._set_min_x_range(min_range)
        else:
            logger.debug(
                "[MIN_XRANGE] _sync_min_xrange: no change, density=%.4f unchanged",
                self.mw._global_max_density,
            )

    def auto_range_page(self, page=None, *, announce: bool = True):
        """按可见曲线自动缩放 XY：只作用于指定页（默认当前页，§6.7）。

        跨页 autoRange 会重算隐藏页几何，且用户看不到结果；保持页作用域。
        announce=False 供程序化路径（模板恢复）静默调用，不播报状态栏。
        """
        if not self.mw.loader or self.mw.loader.datalength == 0:
            return
        if getattr(self.mw, "_x_axis_locked", False):
            # D2 入口守卫：按钮/快捷键之外若有其它调用方也一并挡住；
            # 程序化路径（announce=False，模板恢复）静默跳过
            if announce:
                self.mw._show_status_message("X 轴已锁定，无法全览（按 Ctrl+Shift+X 解锁）")
            return

        target = page if page is not None else getattr(self.mw, "current_page", None)
        if target is not None and hasattr(target, "cell_visible"):
            containers = [
                container
                for index, container in enumerate(target.plot_widgets)
                if target.cell_visible(index)
            ]
        else:
            containers = [
                container for container in self.mw.plot_widgets
                if container.isVisible()
            ]
        if not containers:
            return

        global_min_x, global_max_x = self.collect_global_x_range(
            curves_filter="visible"
        )
        for container in containers:
            container.plot_widget.auto_range(
                external_xmin=global_min_x,
                external_xmax=global_max_x,
            )
        # auto_range 内部按各子图自身数据/limits 落范围，结束后用全局 oracle
        # 统一一次 xLimits，避免个别子图 limits 偏窄导致后续 XLink 被钳制。
        from src.ui.layout_manager import apply_page_x_limits
        if target is not None and hasattr(target, "master_container"):
            apply_page_x_limits(
                target, master_resolver=lambda _containers: target.master_container()
            )
        else:
            apply_page_x_limits(self.mw)
        if announce:
            self.mw._show_status_message("已全览：按全部可见曲线适配 XY 轴")

    def auto_range_all_plots(self):
        """兼容旧名：语义已是「当前页全部子图」。"""
        self.auto_range_page()

    def auto_y_in_x_range(self):
        for container in self.mw.plot_widgets:
            widget = container.plot_widget
            widget.auto_y_in_x_range()
        self.mw._show_status_message("已按当前 x 范围调节各子图 Y 轴")

    def replots_after_loading(
        self,
        skip_pin_reset: bool = False,
        *,
        asset_override: dict | None = None,
        no_revive: dict | None = None,
    ) -> str:
        """按当前 loader 重建各页曲线。

        Args:
            skip_pin_reset: reload 场景保留已恢复的 cursor 状态。
            asset_override: R8 二次重建用 ``{id(widget): (saved_state,
                invalid_snapshot)}``。键为旧资产快照，直接替代从当前
                ``widget.curves`` 采集的状态，避免首次重建结果污染用户映射。
            no_revive: ``{id(widget): {名字}}``；这些占位即使在新数据里有效
                也不复活（D9 矛盾 / 撞名失败的独立集合，§7 / §11.2）。
        """
        # 防止 QGraphicsView 在 items 清空/重建期间处理 paint 事件导致
        # use-after-free 崩溃 (EXC_BAD_ACCESS / SIGSEGV)
        self.mw.setUpdatesEnabled(False)
        # 数据换了：每页曲线都要重建（§5.5 / §7.2 #2）。非活动页只重建数据层，
        # cursor/region 场景 item 由 _scene_dirty 延迟到切页。
        containers = self._iter_all_containers()

        def _asset_names(widget) -> list[str]:
            """R8 二次重建时 widget 已清空，资产名以 override 快照为准。"""
            override = (
                asset_override.get(id(widget)) if asset_override else None
            )
            if override is not None:
                saved_state, invalid_snapshot = override
                return list(saved_state) + list(invalid_snapshot)
            return list(widget.curves) + list(
                getattr(widget, "invalid_curves", None) or {}
            )

        had_assets = any(
            _asset_names(container.plot_widget)
            for container in containers
        )
        total_rebuilt = 0
        total_invalid = 0
        for container in containers:
            container.plot_widget._is_updating_data = True
            if hasattr(container.plot_widget, "_cancel_ui_refresh"):
                container.plot_widget._cancel_ui_refresh()

        try:
            if self.mw.loader.datalength == 0:
                return "restored" if had_assets else "empty"

            # v5.11: reload 场景下跳过 pin 状态重置，因为 _restore_cursor_state_after_reload
            # 已经恢复了正确的 cursor_mode 和 pinned_x_values
            if not skip_pin_reset:
                self.reset_all_pin_states()

            all_y_names = []
            for container in containers:
                widget = container.plot_widget
                # 空态口径（§5.2）：curves ∪ invalid_curves 都算"有资产"。
                # 仅剩占位时 unique_y_names 也必须非空，否则会误入全清 reset，
                # 占位被绕过复活逻辑永久滞留。
                all_y_names.extend(_asset_names(widget))

            from src.ui.table_dialog import DataTableDialog

            if DataTableDialog._instance is not None:
                all_y_names.extend(DataTableDialog._instance.get_column_names())

            is_mdf = is_grouped_loader(self.mw.loader)

            unique_y_names = set(all_y_names)
            skip_var_restore = False

            if not unique_y_names:
                if is_mdf:
                    x_min, x_max = self.mw.loader.global_time_range
                else:
                    x_min, x_max = 1, self.mw.loader.datalength
                self.reset_plots_after_loading(
                    x_min, x_max, reason="no curves or placeholders"
                )
                skip_var_restore = True

            # reload 完成状态栏汇总（§5.6）：取代旧的模态「更新通知」
            if not skip_var_restore:
                self.mw.value_cache = OrderedDict()
                # 与 value_cache 成对失效：两者在 plot_data_manager 中是
                # 同一处代码成对写入的（枚举通道同时写文本表与值缓存），
                # 只清一个会让 cursor 读到旧数据的枚举文本标签。
                self.mw._enum_text_maps = {}

                var_names_set = set(self.mw.loader.var_names)

                def _var_is_plottable(name: str) -> bool:
                    """变量在新数据中可绘制：存在且 df_validity != INVALID(-1)。

                    仅排除已知无效(INVALID=-1)，保留 UNKNOWN(-2)：MDF 懒加载
                    不在加载时扫描全部数据，其 df_validity 统一返回 UNKNOWN(-2)，
                    用 >=0 会把所有 MDF 变量误判为无效。CSV 主动扫描返回
                    VALID(1)/CONST(0)/INVALID(-1)，!= -1 等价旧逻辑 >=0。
                    """
                    exists = (
                        (name in var_names_set)
                        if is_mdf
                        else (name in self.mw.loader.df.columns)
                    )
                    return bool(
                        exists and self.mw.loader.df_validity.get(name, -1) != -1
                    )

                for idx, container in enumerate(containers):
                    widget = container.plot_widget
                    scene = not self._defers_scene_write(widget)

                    # 游标域 / X limits 的唯一权威源：compute_global_x_limits
                    # （内部含 min==max 扩展与 ±5% padding），不再在这里手写
                    # index/时间轴换算，也不在这里重算 padding
                    if scene:
                        domain = widget._apply_cursor_x_domain_and_limits()
                    else:
                        # 隐藏页只算裸数据域供 vline bounds 使用；
                        # X limits 场景写入留到激活时 restore_cursor_scene
                        ctx = getattr(widget, "plot_context", None)
                        limits = compute_global_x_limits(
                            getattr(ctx, "loader", None),
                            factor=widget.factor,
                            offset=widget.offset,
                        )
                        domain = (limits[0], limits[1]) if limits else None
                    min_x, max_x = domain if domain is not None else (None, None)

                    # === 统一 reload 路径：curves 存状态、invalid_curves 取快照 ===
                    # draw_mode 仅在用户显式钉住（source=='user'）时跨 reload
                    # 保留；'auto' 来源让重建按新数据元数据重新判定（枚举通道
                    # 自动 step-post 的自动语义不因 reload 丢失）
                    override = (
                        asset_override.get(id(widget))
                        if asset_override else None
                    )
                    if override is not None:
                        # R8 二次重建：状态来自身份快照，而不是首轮重建结果
                        saved_state, invalid_snapshot = override
                        saved_state = {
                            name: dict(state)
                            for name, state in saved_state.items()
                        }
                        invalid_snapshot = dict(invalid_snapshot)
                    else:
                        saved_state = {
                            var_name: {
                                "color": ci.color,
                                "visible": ci.visible,
                                "symbol_policy": getattr(ci, "symbol_policy", SYMBOL_POLICY_AUTO),
                                "draw_mode": (
                                    ci.draw_mode
                                    if getattr(ci, "draw_mode_source", "auto")
                                    == DRAW_MODE_SOURCE_USER
                                    else None
                                ),
                                "line_preset": (
                                    ci.line_preset
                                    if getattr(ci, "line_preset", LINE_PRESET_AUTO)
                                    != LINE_PRESET_AUTO
                                    else None
                                ),
                                # 编辑器强化轮 D3/D6：显示名/换算跨 reload 接力
                                # （demote 发生在 curves.clear() 之后，拿不到旧 ci）
                                "display_name": ci.display_name,
                                "factor": ci.factor,
                                "offset": ci.offset,
                            }
                            for var_name, ci in widget.curves.items()
                        }
                        # 复活数据来源（§5.4）：进入 reload 时各页 invalid_curves 的快照。
                        # 本轮重建循环内刚 demote 的条目不在此快照中，故不参与复活
                        # （其失效性刚被新数据确认，数据源未变）。
                        invalid_snapshot = dict(getattr(widget, "invalid_curves", {}))
                    revive_blocked = (
                        (no_revive or {}).get(id(widget)) or set()
                    )
                    logger.debug(
                        "[RELOAD] Plot[%d] saved_state=%s invalid_snapshot=%s",
                        idx, list(saved_state.keys()), list(invalid_snapshot.keys()),
                    )

                    # 清空 curves（不动 invalid_curves：占位跨清空存活，
                    # 由下方 demote/复活段重建）
                    widget._clear_cursor_items(hide_only=False)
                    widget._safe_clear_plot_items()
                    widget.curves.clear()
                    widget.current_color_index = 0
                    # 清空后立即归零密度，避免全清场景下 _sync_min_xrange
                    # 读取陈旧 _max_point_density 抬高全局 minXRange
                    widget._recalc_max_point_density()

                    # 逐个重建 + 复活（同一 _batch_adding 窗口，§5.4）
                    curves_added = 0
                    revived = 0
                    # batch 模式：抑制单曲线级别的 Y 轴调整 / vline bounds /
                    # 密度重算，全部重建完成（可见性已恢复）后统一执行一次。
                    # 否则重建中的隐藏曲线以 visible=True 参与自身触发的 Y 轴
                    # 计算，若其为最后一条重建曲线会污染 Y 范围；且每条曲线都
                    # 全量扫描已重建数据，总量 O(N²·L)。复活若放窗口外会走非
                    # batch 路径，逐条触发全量副作用与 _sync_min_xrange（O(N²)）。
                    widget._batch_adding = True
                    try:
                        for var_name, state in saved_state.items():
                            if not _var_is_plottable(var_name):
                                # 失效 → 降级为占位（取代旧的 continue 静默删除）
                                widget.demote_to_invalid(
                                    var_name, state["color"], state["visible"],
                                    display_name=state.get("display_name", ""),
                                    factor=state.get("factor", 1.0),
                                    offset=state.get("offset", 0.0),
                                    symbol_policy=state.get(
                                        "symbol_policy", SYMBOL_POLICY_AUTO
                                    ),
                                    line_preset=state.get("line_preset")
                                    or LINE_PRESET_AUTO,
                                )
                                logger.debug(
                                    "[RELOAD] Plot[%d] 变量 %s 失效，降级为占位",
                                    idx, var_name,
                                )
                                continue
                            success = widget.add_variable_to_plot(
                                var_name,
                                skip_existence_check=True,
                                preferred_color=state["color"],
                                quiet=True,
                            )
                            if success:
                                curves_added += 1
                                if var_name in widget.curves:
                                    # 恢复用户钉住的绘制方式（枚举自动判定
                                    # 只兜 'auto' 来源；不 emit curves_changed，
                                    # reload 循环内逐条 emit 会造成 O(N) 刷新）
                                    pinned_mode = state.get("draw_mode")
                                    if pinned_mode:
                                        ci = widget.curves[var_name]
                                        ci.draw_mode = pinned_mode
                                        ci.draw_mode_source = DRAW_MODE_SOURCE_USER
                                        if ci.curve is not None:
                                            try:
                                                ci.curve.setData(
                                                    ci.x_data, ci.y_data,
                                                    stepMode=step_mode_for(pinned_mode),
                                                )
                                            except Exception:
                                                logger.debug(
                                                    "reload 恢复绘制方式失败: %s",
                                                    var_name, exc_info=True,
                                                )
                                    # 恢复用户钉住的样式预设（只写字段；pen 由
                                    # reload 收尾 _refresh_curve_paint_path 统一
                                    # 刷到，循环内不逐条 emit/刷 pen）
                                    pinned_preset = state.get("line_preset")
                                    if pinned_preset:
                                        widget.curves[var_name].line_preset = pinned_preset
                                    widget.curves[var_name].symbol_policy = state.get(
                                        "symbol_policy", SYMBOL_POLICY_AUTO
                                    )
                                    # 编辑器强化轮 D3/D6：恢复显示名/换算。
                                    # 重投影从 y_raw 出发 + 无条件 setData（不依赖
                                    # pinned_mode 分支）；循环内不逐条 emit
                                    ci_rs = widget.curves[var_name]
                                    ci_rs.display_name = state.get("display_name", "")
                                    rs_f = state.get("factor", 1.0)
                                    rs_o = state.get("offset", 0.0)
                                    if rs_f != 1.0 or rs_o != 0.0:
                                        ci_rs.factor = rs_f
                                        ci_rs.offset = rs_o
                                        reproject(ci_rs)
                                        if ci_rs.curve is not None:
                                            try:
                                                ci_rs.curve.setData(
                                                    ci_rs.x_data, ci_rs.y_data,
                                                    stepMode=step_mode_for(ci_rs.draw_mode),
                                                )
                                            except Exception:
                                                logger.debug(
                                                    "reload 恢复换算失败: %s",
                                                    var_name, exc_info=True,
                                                )
                                    # 恢复可见性
                                    widget.curves[var_name].visible = state["visible"]
                                    if widget.curves[var_name].curve is not None:
                                        try:
                                            widget.curves[var_name].curve.setVisible(
                                                state["visible"]
                                            )
                                        except Exception:
                                            logger.debug("恢复曲线可见性失败", exc_info=True)
                            else:
                                # P1-H：可绘制判定通过（列存在且 df_validity≠-1）
                                # 但备数据失败（如整列 CAN 哨兵值被过滤成全 NaN，
                                # validity=0 的常量列）：与「变量不存在」同归宿，
                                # 降级为占位——不得静默丢失用户的曲线资产。
                                # quiet=True 保证失败不在 reload 中途弹模态框
                                # （半重建状态 + 嵌套事件循环，行为未定义）。
                                widget.demote_to_invalid(
                                    var_name, state["color"], state["visible"],
                                    display_name=state.get("display_name", ""),
                                    factor=state.get("factor", 1.0),
                                    offset=state.get("offset", 0.0),
                                    symbol_policy=state.get(
                                        "symbol_policy", SYMBOL_POLICY_AUTO
                                    ),
                                    line_preset=state.get("line_preset")
                                    or LINE_PRESET_AUTO,
                                )
                                logger.debug(
                                    "[RELOAD] Plot[%d] 变量 %s 重建失败，降级为占位",
                                    idx, var_name,
                                )

                        # 复活 invalid_snapshot（仍在 batch 窗口内）：快照中现在
                        # 有效的变量 → add_variable_to_plot 触发占位查色复活
                        for var_name, ref in invalid_snapshot.items():
                            if var_name in revive_blocked:
                                # D9 矛盾 / 撞名失败：保持占位，禁止复活（§7）
                                continue
                            if not _var_is_plottable(var_name):
                                continue  # 仍失效：占位保持不变
                            success = widget.add_variable_to_plot(
                                var_name,
                                skip_existence_check=True,
                                preferred_color=ref.color,
                                quiet=True,
                            )
                            if success:
                                curves_added += 1
                                revived += 1
                    finally:
                        widget._batch_adding = False

                    # 更新 UI（统一路径，无需归一化）
                    widget._update_header_for_curves()

                    # 占位集合变化 → 补发 curves_changed（§4.5）：驱动编辑器增量
                    # 刷新与搜索栏候选列表（demote 逐条不 emit，纯失效页否则无感知）
                    final_invalid = set(getattr(widget, "invalid_curves", {}).keys())
                    if final_invalid != set(invalid_snapshot.keys()):
                        widget.curves_changed.emit()

                    invalid_count = len(final_invalid)
                    total_rebuilt += curves_added
                    total_invalid += invalid_count
                    logger.debug(
                        "[RELOAD] Plot[%d] 重建完成: curves_added=%d (复活 %d), 占位=%d",
                        idx, curves_added, revived, invalid_count,
                    )

                    if curves_added > 0:
                        # 复用批量添加收尾的权威实现（_finalize_batch_add）：
                        # 补偿 batch 模式跳过的 Y 轴/vline bounds/cursor/密度。
                        # 差异参数：header 上方已单独刷新；全隐藏时回退到
                        # 全局数据范围（与循环前设置的 vline bounds 一致）；
                        # minXRange 在所有 plot 重建后统一同步一次；
                        # 隐藏页 scene=False 只写纯数值并置脏（§5.5）。
                        try:
                            widget._finalize_batch_add(
                                update_header=False,
                                vline_fallback=(min_x, max_x),
                                sync_min_xrange=False,
                                scene=scene,
                            )
                        except Exception:
                            # 补偿失败不中断后续 plot 的重建，
                            # 避免跨 plot 状态不一致（旧实现中这些调用
                            # 位于 add_variable_to_plot 内部 try/except）
                            logger.exception(
                                "[RELOAD] Plot[%d] 补偿失败（Y 轴/vline bounds），跳过",
                                idx,
                            )

            # 所有 plot 重建完成后统一同步 minXRange
            # （原先每条曲线各触发一次全局同步，现收敛为一次）
            self._sync_min_xrange()

            if self.mw.plot_widgets:
                first_plot = self.mw.plot_widgets[0].plot_widget
                curr_min, curr_max = first_plot.view_box.viewRange()[0]
                first_plot.view_box.setXRange(curr_min, curr_max, padding=0)

        except Exception:
            logger.exception("[RELOAD] 曲线重建失败")
            return "failed"
        finally:
            self.mw.setUpdatesEnabled(True)
            for container in containers:
                widget = container.plot_widget
                widget._is_updating_data = False
                widget._batch_adding = False

            for container in containers:
                widget = container.plot_widget
                try:
                    has_data = bool(widget.curves)
                    if has_data and not self._defers_scene_write(widget):
                        widget._queue_ui_refresh(immediate=True, stats=False)
                except Exception:
                    logger.debug("刷新 cursor UI 失败", exc_info=True)

            # reload 期间 _on_range_changed 被 _is_updating_data 挡死：
            # 这里显式补一次左轴宽度重算（update_legend 之外的兜底通道）
            pages = {
                getattr(container.plot_widget, "page", None)
                for container in containers
            }
            for page in pages:
                schedule = getattr(page, "schedule_axis_width_sync", None)
                if callable(schedule):
                    schedule()

        # reload 完成状态栏汇总（§5.6 / §6.4）：取代旧模态「更新通知」。
        # 无失效则保持静默（正常 reload 不刷屏）；processEvents 防护随模态框删除。
        if total_invalid > 0:
            show = getattr(self.mw, "_show_status_message", None)
            if callable(show):
                show(
                    f"已重建 {total_rebuilt} 条曲线，"
                    f"{total_invalid} 条失效保留为占位"
                )

        return "restored" if had_assets else "empty"

    # 兼容别名：跨 manager 调用已统一走公开方法名 realign_pinned_cursor_after_time_correction
    _realign_pinned_cursor_after_time_correction = realign_pinned_cursor_after_time_correction
