"""页控制器（R-16②）：从 `MainWindow` 抽出的页生命周期职责。

职责边界
--------
* **状态仍全部挂在 `MainWindow`（`mw`）上**：`pages` / `_current_page` /
  `_prev_page` / `_pending_activation` / `_page_activation_timer` /
  `_is_switching` / `_bootstrap_state` / `plot_tabs` / `MAX_PLOT_PAGES` /
  `EMPTY_PLOT_WIDGETS` 一个都不搬。
* **跨方法调用一律走 `mw.<method>`**：宿主薄委托是唯一入口，测试对
  `mw._post_activation` / `mw.close_page` / `mw.MAX_PLOT_PAGES` 的 spy 与
  monkeypatch 必须继续命中。
* 顶层不导入 `pandas` / `src.data.loader` / `src.ui.table_dialog` /
  `src.ui.plot_variable_editor` / `src.ui.undo_commands` /
  `src.app.plot_context`（启动惰性导入红线）。
"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QInputDialog, QMessageBox, QWidget

from src.core.config import (
    PLOT_COL_CURRENT_DEFAULT,
    PLOT_COL_MAX_DEFAULT,
    PLOT_ROW_CURRENT_DEFAULT,
    PLOT_ROW_MAX_DEFAULT,
    widget_alive,
)
from src.core.logger import get_logger
from src.ui import action_receipts
from src.ui.main_window_base_manager import MainWindowBaseManager
from src.ui.widgets.plot_page import PlotPage
from src.ui.widgets.plot_tabs import LAST_PAGE_CLOSE_HINT

_widget_logger = get_logger("widget")


def _notify_open_variable_editors() -> None:
    """惰性通知已打开的变量编辑器刷新目标条（零启动导入开销）。"""
    mod = sys.modules.get("src.ui.plot_variable_editor")
    if mod is None:
        return
    fn = getattr(mod, "notify_workspace_changed", None)
    if callable(fn):
        fn()


def iter_all_plot_widgets_for(mw):
    """跨全部页生成 plot 容器；过滤已销毁项（兼容无 page_controller 的裸宿主）。"""
    for page in tuple(mw.pages):
        for container in tuple(page.plot_widgets):
            if widget_alive(container):
                yield container


class PageController(MainWindowBaseManager):
    """页生命周期：建页 / 切页 / 复制 / 关闭 / 重命名 / 重排。"""

    def create_page(
        self,
        *,
        parent: QWidget,
        title: str | None = None,
        rows_max: int | None = None,
        cols_max: int | None = None,
        rows_current: int | None = None,
        cols_current: int | None = None,
        row_height_factors: dict[int, int] | None = None,
        plot_widgets: list | None = None,
        make_current: bool = True,
    ) -> PlotPage:
        """建立一个绘图页并注入页作用域服务。

        不带参数时沿用构造期后备值（首个页）；``new_page`` 显式传入继承的
        行列与行高。``make_current=False`` 供「先建页、加入标签、再激活」。
        """
        mw = self.mw
        bootstrap = mw._bootstrap_state
        page = PlotPage(
            parent=parent,
            title=title or mw._next_page_title(),
            rows_max=int(
                rows_max if rows_max is not None
                else bootstrap.get("_plot_row_max_default", PLOT_ROW_MAX_DEFAULT)
            ),
            cols_max=int(
                cols_max if cols_max is not None
                else bootstrap.get("_plot_col_max_default", PLOT_COL_MAX_DEFAULT)
            ),
            rows_current=int(
                rows_current if rows_current is not None
                else bootstrap.get("_plot_row_current", PLOT_ROW_CURRENT_DEFAULT)
            ),
            cols_current=int(
                cols_current if cols_current is not None
                else bootstrap.get("_plot_col_current", PLOT_COL_CURRENT_DEFAULT)
            ),
            row_height_factors=(
                dict(row_height_factors)
                if row_height_factors is not None
                else dict(bootstrap.get("row_height_factors") or {})
            ),
            plot_widgets=(
                list(plot_widgets)
                if plot_widgets is not None
                else list(bootstrap.get("plot_widgets") or [])
            ),
        )
        mw.pages.append(page)
        if make_current:
            mw._current_page = page
        # 页作用域服务：子图 ctx 拿到的是“自己所在页”，不是“当前页”
        from src.app.plot_context import PageServices

        page.services = PageServices(mw, page)
        return page

    # ------------------------------------------------------------------
    # 标签页：切页 / 新建 / 关闭 / 重命名（设计文档 §5.2-§5.4）
    # ------------------------------------------------------------------
    def page_at_tab(self, index: int) -> PlotPage | None:
        mw = self.mw
        tabs = getattr(mw, "plot_tabs", None)
        if tabs is None or index < 0 or index >= tabs.count():
            return None
        widget = tabs.widget(index)
        for page in mw.pages:
            if page.widget is widget:
                return page
        return None

    def next_page_title(self) -> str:
        """最小的未占用「page N」标题（关闭中间页后不复用重名）。"""
        mw = self.mw
        used = {page.title for page in mw.pages}
        index = 1
        while f"page {index}" in used:
            index += 1
        return f"page {index}"

    def activate_page(self, page: PlotPage | None) -> None:
        """切换当前页（统一入口：新建页、关闭邻居、模板应用）。"""
        mw = self.mw
        if page is None:
            return
        tabs = getattr(mw, "plot_tabs", None)
        if tabs is None:
            return
        index = tabs.indexOf(page.widget)
        if index < 0:
            return
        if page is mw._current_page and tabs.currentIndex() == index:
            mw._schedule_page_activation(page)
            return
        # 屏蔽 currentChanged，避免与 _switch_to_page 重复处理
        tabs.blockSignals(True)
        try:
            tabs.setCurrentIndex(index)
        finally:
            tabs.blockSignals(False)
        mw._switch_to_page(page)

    def on_current_changed(self, index: int) -> None:
        mw = self.mw
        if mw._is_switching:
            return
        mw._switch_to_page(mw.page_at_tab(index))

    def activate_neighbor_page(self, delta: int) -> None:
        """Ctrl+PgUp/Dn 顺序切页（T3）：到边界停住，不循环。"""
        mw = self.mw
        tabs = mw.plot_tabs
        count = tabs.count()
        if count <= 1:
            return
        target = min(max(0, tabs.currentIndex() + delta), count - 1)
        mw.activate_page(mw.page_at_tab(target))

    def toggle_mru_page(self) -> None:
        """Ctrl+Tab 对比翻切（T3）：在最近两页之间来回，无历史则不动。"""
        mw = self.mw
        prev = mw._prev_page
        if prev is not None and prev in mw.pages and prev is not mw._current_page:
            mw.activate_page(prev)

    def switch_to_page(self, new: PlotPage | None) -> None:
        """切页时序（§5.2）：抓旧范围 → 两页 epoch+1 → 取消待办 → 延迟激活。"""
        mw = self.mw
        if new is None:
            return
        if new is mw._current_page:
            mw._schedule_page_activation(new)
            return
        old = mw._current_page
        # 第 6 轮 C1：关当前页后 close_page 置 _current_page=None 再激活邻居，
        # old=None 不得把仍存活的 MRU 历史覆盖掉（否则 Ctrl+Tab 静默失效）
        if old is not None:
            mw._prev_page = old
        old_range = None
        if old is not None:
            old_range = old.grab_master_x_range()
            old.epoch += 1            # 作废旧页已排队的迟到回调（v0.1 漏项）
            old.cancel_pending()
        new.epoch += 1                # 作废新页在本次切页前残留的回调
        # 新页可能带着切页前排队的宽度同步：epoch 一变它就永远不会落地，
        # 必须显式作废并置脏，由本次激活的补算通道重新调度（评审 P0）
        discard_width = getattr(new, "discard_pending_axis_width", None)
        if callable(discard_width):
            discard_width()
        new._follow_x_range_usable = False
        if old_range is not None and mw._x_range_follow_enabled:
            # “跟随”= 新页沿用旧页当前的 X 范围；关闭跟随时各页保留各自范围。
            # 同时记录该范围是否来自有可见真实曲线的源页，供模板懒对齐页
            # “先对齐、再重放 X”判定（invalid_curves 占位不算可用源）。
            new.saved_x_range = old_range
            new._follow_x_range_usable = bool(old.has_visible_curve_data())
        mw._cancel_app_level_pending()
        mw._current_page = new
        mw._schedule_page_activation(new)

    def cancel_app_level_pending(self) -> None:
        """切页时停掉 mw 级单例定时器（交叉线/标记统计/待激活）。"""
        mw = self.mw
        for timer in (
            getattr(mw, "_crosshair_update_timer", None),
            mw.mark_stats_state.timer,
            getattr(mw, "_page_activation_timer", None),
        ):
            if timer is not None and timer.isActive():
                timer.stop()
        mw._pending_crosshair_x = None
        mw.mark_stats_state.dirty = False
        pending = mw._pending_activation
        mw._pending_activation = None
        if pending is not None:
            # 被丢弃的激活不会再消费复制页的 _copy_x_range：就地清掉，
            # 否则之后某次无关激活会把视图拉回复制时的旧范围
            pending_page = pending[0]
            if getattr(pending_page, "_copy_x_range", None) is not None:
                pending_page._copy_x_range = None

    def schedule_page_activation(self, page: PlotPage) -> None:
        """parented 单次定时器承载延迟激活（打包环境不用三参 singleShot）。"""
        mw = self.mw
        mw._pending_activation = (page, page.epoch)
        mw._page_activation_timer.start(0)

    def run_pending_page_activation(self) -> None:
        mw = self.mw
        if mw._startup_constructing:
            return
        pending = mw._pending_activation
        mw._pending_activation = None
        if pending is not None:
            mw._post_activation(*pending)

    def post_activation(self, page: PlotPage, epoch: int) -> None:
        """延迟激活：三重校验后补场景/范围/联动（§5.2）。"""
        mw = self.mw
        if page is None or not widget_alive(page.widget) or page.epoch != epoch:
            return
        if page is not mw._current_page:
            return
        mw.setUpdatesEnabled(False)
        try:
            # 页 1 仍由 _apply_loader 建满（无数据时不建，保住启动占位文案）；
            # 新建页在首次激活时补建继承的可见区网格（D-C）。
            if mw.loader is not None:
                page.ensure_matrix()
            if page._scene_dirty:
                page.restore_scene()
            else:
                # 新页在加载后创建，没走过 replots_after_loading；
                # 激活时补一次全局 X limits（否则可无限缩放）
                page.apply_global_x_limits()
            locked_range = mw._locked_x_range if mw._x_axis_locked else None
            # 1) 快照并消费跟随范围（与现状一致：锁定态也消费，不写回陈旧值）
            follow_range = None
            if page.saved_x_range and mw._x_range_follow_enabled:
                if locked_range is None:
                    follow_range = page.saved_x_range
                page.saved_x_range = None
            follow_usable = bool(
                follow_range is not None
                and getattr(page, "_follow_x_range_usable", False)
            )
            page._follow_x_range_usable = False
            # 2) 模板恢复的懒对齐：模板目标页已由 apply_config 清空跟随范围，
            # 这里只做数据域对齐；其他隐藏页首次激活时先完成完整页作用域对齐
            # （X/Y 范围、全局 X limits、vline bounds），若本次跟随来自有效源页，
            # 再重放跟随 X（只改 X，Y/limits 保持对齐）。
            if getattr(page, "_range_dirty", False):
                page._range_dirty = False
                mw._align_restored_page_range(page)
                if follow_usable:
                    apply_x = getattr(page, "apply_x_range", None)
                    if callable(apply_x) and not apply_x(*follow_range):
                        _widget_logger.debug(
                            "懒对齐页重放跟随 X 失败，保留数据域对齐: %s",
                            follow_range,
                        )
            elif follow_range is not None:
                # 非模板脏页：保持原切页跟随行为
                page.apply_x_range(*follow_range)
            # 3) 复制页遗留 X 范围：必须晚于跟随分支（否则会被当前页范围
            # 覆盖）。放在 sync_cursor_scene 之前，标签随后按新范围补刷
            # （refresh_cursor_labels）。
            copy_range = getattr(page, "_copy_x_range", None)
            if copy_range is not None:
                page._copy_x_range = None
                if locked_range is None:
                    page.apply_x_range(*copy_range)
            if locked_range is not None:
                page.apply_x_range(*locked_range)
            # 非脏页也要按全局游标状态对齐一次：视图跟随后旧 vline 可能落在
            # viewRange 外（指纹未变时内部直接跳过，见 PlotPage.sync_cursor_scene）
            page.sync_cursor_scene()
            page.sync_xlink()
            cursor_sync = getattr(mw, "cursor_sync_manager", None)
            if cursor_sync is not None:
                cursor_sync.sync_min_xrange()
                # 切页收尾：清节流时间戳并补刷一次标签（§6.3 #4）
                cursor_sync.refresh_cursor_labels(page)
            if getattr(mw, "_pending_mark_region_restore", False):
                # P1-J：模板/auto-save 的标记区恢复推迟到视图对齐之后开启
                # （时序论证见 PlotConfigManager.apply_config 的注释）。无论
                # 按钮此前是否已勾选都重走 toggle：已勾选时若不重走，
                # restore_mark_regions 会把既有 region 的旧值回读覆盖模板值。
                mw._pending_mark_region_restore = False
                mw.layout_manager.toggle_mark_region(True)
            if mw.mark_region_btn.isChecked():
                page.restore_mark_regions()
            # 隐藏期间被跳过的 Y 轴宽度自适应：切回后静默补算一次
            if getattr(page, "_axis_width_dirty", False):
                page._axis_width_dirty = False
                page.schedule_axis_width_sync(context=True)
        finally:
            mw.setUpdatesEnabled(True)
            page.widget.update()

        # 页面矩阵已就绪：同步导出按钮等依赖「可见容器」的启用态。
        mw.sync_action_buttons()
        _notify_open_variable_editors()

    def align_restored_page_range(self, page: PlotPage) -> None:
        """消费模板恢复遗留的 _range_dirty：视图对齐恢复后的数据域。

        仅负责完整页作用域对齐（X/Y 范围、全局 limits、vline bounds）；
        懒对齐页若本次跟随来自有效源页，由调用方在此之后重放跟随 X。
        复用 apply_x_range 的 _is_syncing_range 套路，避免 auto_range 的
        程序化 setXRange 触发 _on_range_changed 交互态级联
        （event_handler 排 _end_interaction 定时器）。
        """
        mw = self.mw
        cursor_sync = getattr(mw, "cursor_sync_manager", None)
        if cursor_sync is None:
            return
        sync_flags: dict = {}
        for container in page.plot_widgets:
            candidate = getattr(container, "plot_widget", None)
            if candidate is None:
                continue
            sync_flags[candidate] = getattr(candidate, "_is_syncing_range", False)
            candidate._is_syncing_range = True
        try:
            cursor_sync.auto_range_page(page, announce=False)
        finally:
            for candidate, previous in sync_flags.items():
                try:
                    candidate._is_syncing_range = previous
                except RuntimeError:
                    pass

    def new_page(self) -> PlotPage | None:
        """新建绘图页：继承当前页可见行列，激活时首次建矩阵（§5.3 / D-C）。"""
        mw = self.mw
        if mw.loader is None:
            mw._broadcast("请先导入数据文件后再新建绘图页", "warn")
            return None
        if len(mw.pages) >= mw.MAX_PLOT_PAGES:
            mw._broadcast(f"最多支持 {mw.MAX_PLOT_PAGES} 个绘图页", "warn")
            return None
        current = mw._current_page
        page = mw._create_page(
            parent=mw.plot_tabs,
            rows_max=current.rows_max if current is not None else None,
            cols_max=current.cols_max if current is not None else None,
            rows_current=current.rows_current if current is not None else None,
            cols_current=current.cols_current if current is not None else None,
            row_height_factors=(
                dict(current.row_height_factors) if current is not None else None
            ),
            plot_widgets=[],
            make_current=False,
        )
        page.widget.hide()            # 建矩阵前先隐藏，避免中间态被 paint
        mw.plot_tabs.blockSignals(True)
        try:
            mw.plot_tabs.addTab(page.widget, page.title)
        finally:
            mw.plot_tabs.blockSignals(False)
        mw.activate_page(page)
        # 新建页是结构性动作（需求 D11 / FR8）：不入栈，但旧命令作废。
        mw._clear_undo_stack("新建绘图页")
        mw._broadcast(f"已新建「{page.title}」", "info")
        _notify_open_variable_editors()
        return page

    def on_duplicate_page_requested(self, index: int) -> None:
        """右键「复制绘图页」：复制被右键的页（不一定是当前页）。"""
        mw = self.mw
        mw.duplicate_page(mw.page_at_tab(index))

    def duplicate_page_title(self, base: str) -> str:
        """复制页标题：``<原标题> 副本``，重名追加 `` (N)``。

        页标题是统计窗口分组键（StatRow.key 首段），必须唯一。
        """
        mw = self.mw
        used = {p.title for p in mw.pages}
        candidate = f"{base} 副本"
        if candidate not in used:
            return candidate
        n = 2
        while f"{base} 副本 ({n})" in used:
            n += 1
        return f"{base} 副本 ({n})"

    def duplicate_page(self, page: PlotPage | None) -> PlotPage | None:
        """复制绘图页：布局/行高/曲线与占位/X 视图整体克隆到新页。

        网格按源页“已建规模”建：缩列只隐藏不销毁容器，按可见行列建会让
        隐藏格的曲线错位或丢失。曲线走 ``copy_curves_from`` 的非活动页
        批量路径（scene=False），场景由切页 restore_scene 补建。
        """
        mw = self.mw
        if page is None or page not in mw.pages:
            return None
        if mw.loader is None:
            mw._broadcast("请先导入数据文件后再复制绘图页", "warn")
            return None
        if len(mw.pages) >= mw.MAX_PLOT_PAGES:
            mw._broadcast(f"最多支持 {mw.MAX_PLOT_PAGES} 个绘图页", "warn")
            return None

        src_index = mw.page_index(page)
        src_title = page.title
        # 只读抓取；源页从未建矩阵时为空，交给新页的全局 X limits
        src_x_range = page.peek_master_x_range()
        built_rows, built_cols = page.built_grid_size

        new_page: PlotPage | None = None
        total_curves = 0
        total_invalid = 0
        total_failed = 0
        try:
            new_page = mw._create_page(
                parent=mw.plot_tabs,
                title=mw._duplicate_page_title(src_title),
                rows_max=page.rows_max,
                cols_max=page.cols_max,
                rows_current=page.rows_current,
                cols_current=page.cols_current,
                row_height_factors=dict(page.row_height_factors),
                plot_widgets=[],
                make_current=False,
            )
            # _create_page 会 append 到末尾：挪到源页右侧，保持 pages 与
            # tab 同序（_on_tab_moved 之外 pages 顺序即 tab 顺序）
            mw.pages.remove(new_page)
            mw.pages.insert(src_index + 1, new_page)

            new_page.widget.hide()     # 建矩阵前先隐藏，避免中间态被 paint
            mw.plot_tabs.blockSignals(True)
            try:
                mw.plot_tabs.insertTab(
                    src_index + 1, new_page.widget, new_page.title
                )
            finally:
                mw.plot_tabs.blockSignals(False)

            new_page.ensure_matrix(built_rows, built_cols)
            if len(new_page.plot_widgets) != len(page.plot_widgets):
                # ensure_matrix 会按 rows_max/cols_max 夹取：规模不一致时
                # zip 会静默截断丢曲线，宁可走回滚
                raise RuntimeError(
                    "复制页网格规模不一致: "
                    f"{len(new_page.plot_widgets)} != {len(page.plot_widgets)}"
                )
            for src_container, dst_container in zip(
                page.plot_widgets, new_page.plot_widgets
            ):
                src_pw = getattr(src_container, "plot_widget", None)
                dst_pw = getattr(dst_container, "plot_widget", None)
                if src_pw is None or dst_pw is None:
                    continue
                result = dst_pw.copy_curves_from(src_pw)
                total_curves += len(result.added)
                total_failed += len(result.failed)
                total_invalid += len(
                    getattr(src_pw, "invalid_curves", None) or {}
                )

            # 还原可见区（多余格隐藏；页内 XLink 与行高由既有入口处理）
            new_page.apply_visibility(page.rows_current, page.cols_current)
        except Exception:
            _widget_logger.exception("[DUPLICATE] 复制绘图页失败，回滚新页")
            if new_page is not None:
                try:
                    mw.close_page(new_page, confirm=False)
                except Exception:
                    _widget_logger.exception("[DUPLICATE] 回滚新页失败")
            mw._broadcast("复制绘图页失败，已回滚", "warn")
            return None

        new_page._copy_x_range = src_x_range
        mw.activate_page(new_page)

        # 逐格已抑制 minXRange 同步，这里统一一次；统计窗口按新页补行
        cursor_sync = getattr(mw, "cursor_sync_manager", None)
        if cursor_sync is not None:
            cursor_sync.sync_min_xrange()
        refresh_stats = getattr(
            getattr(mw, "layout_manager", None),
            "request_mark_stats_refresh",
            None,
        )
        if callable(refresh_stats):
            refresh_stats(immediate=True)

        detail_parts: list[str] = []
        if total_curves:
            detail_parts.append(f"{total_curves} 条曲线")
        if total_invalid:
            detail_parts.append(f"{total_invalid} 项占位")
        if total_failed:
            detail_parts.append(f"{total_failed} 条失败")
        detail = "，".join(detail_parts) if detail_parts else "空白布局"
        # 复制页是结构性动作（需求 D11 / FR8）：页级结构命令不入栈，
        # 但旧命令依赖的页状态已变，栈一并清掉。
        mw._clear_undo_stack("复制绘图页")
        mw._broadcast(
            f"已复制「{src_title}」→「{new_page.title}」（{detail}）", "info"
        )
        _notify_open_variable_editors()
        return new_page

    def page_curve_count(self, page: PlotPage) -> int:
        """页内曲线总数（含无效曲线）；tooltip 与关页确认共用同一口径。"""
        return sum(
            len(getattr(container.plot_widget, "curves", None) or [])
            + len(getattr(container.plot_widget, "invalid_curves", None) or [])
            for container in page.plot_widgets
        )

    def tab_tooltip_text(self, index: int) -> str:
        """页签 hover 全名出口：截断后仍可辨识页（T1）。hover 时实时求值。

        单页时追加关闭说明：Qt 禁用控件默认不弹自身 tooltip，× 置灰后
        这句是用户在原地唯一的解释入口（另有右键菜单 tooltip 与中键播报）。
        """
        mw = self.mw
        page = mw.page_at_tab(index)
        if page is None:
            return ""
        count = mw.plot_tabs.count()
        text = (
            f"{page.title}\n"
            f"第 {index + 1}/{count} 页 · "
            f"{page.rows_current}×{page.cols_current} 布局 · "
            f"{mw._page_curve_count(page)} 条曲线"
        )
        if count == 1:
            text += f"\n{LAST_PAGE_CLOSE_HINT}"
        return text

    def page_directory_entries(self) -> list[tuple[str, str, bool]]:
        """页目录数据（T6）：固定页序＋布局角标＋激活标记，打开时实时求值。"""
        mw = self.mw
        return [
            (
                page.title,
                f"{page.rows_current}×{page.cols_current}",
                page is mw._current_page,
            )
            for page in mw.pages
        ]

    def on_tab_close_requested(self, index: int) -> None:
        """UI 关闭入口（×/中键/右键/页目录行）的统一闸门。

        单页不关页：``close_page`` 的单页清空语义只留给程序化路径
        （模板套用 / 复制回滚），交互侧改为置灰 + 播报，避免
        「点 × 以为在关页，实际清空曲线」。

        判据取可见页签数（与 PlotTabsWidget._close_blocked 同口径），
        而不是 ``len(mw.pages)``：死控件页残留 tab 时
        （``close_page`` 的死控件分支只摘 pages 不摘 tab）按 tab 数判
        才不会出现「× 亮着却说仅剩一页」的自相矛盾。
        """
        mw = self.mw
        page = mw.page_at_tab(index)
        if page is None:
            return
        if mw.plot_tabs.count() <= 1:
            mw._broadcast(LAST_PAGE_CLOSE_HINT, "warn")
            return
        title = page.title
        if mw.close_page(page):
            mw._broadcast(action_receipts.page_closed(title))

    def close_other_pages(self, index: int) -> None:
        mw = self.mw
        mw._batch_close_pages([p for i, p in enumerate(mw.pages) if i != index])

    def close_right_pages(self, index: int) -> None:
        mw = self.mw
        mw._batch_close_pages(list(mw.pages[index + 1 :]))

    def batch_close_pages(self, pages: list[PlotPage]) -> None:
        """批量关页（T2）：一次汇总确认，确认后逐页走既有 close_page 销毁链。

        保留的是右键索引页；索引页非当前页时当前页会随批量关闭并走既有
        激活链。索引页恒在，故不会落到最后一页「只清空」分支。
        """
        mw = self.mw
        targets = [p for p in pages if p in mw.pages and widget_alive(p.widget)]
        if not targets:
            return
        with_curves = sum(1 for p in targets if mw._page_curve_count(p) > 0)
        detail = f"（其中 {with_curves} 页含曲线）" if with_curves else ""
        answer = QMessageBox.question(
            mw,
            "批量关闭绘图页",
            f"将关闭 {len(targets)} 个绘图页{detail}，确定？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        # 批量关页是结构性动作（需求 D3 / FR8）：确认后即清栈。
        # 下面的逐页 close_page 也会各清一次——清栈幂等，无副作用。
        mw._clear_undo_stack("批量关闭绘图页")
        closed = 0
        for page in targets:
            if mw.close_page(page, confirm=False):
                closed += 1
        if closed:
            mw._broadcast(action_receipts.pages_closed(closed))

    def close_page(self, page: PlotPage | None, *, confirm: bool = True) -> bool:
        """关闭页；最后一页保留，只清空内容（§5.4）。

        交互入口必须经 ``_on_tab_close_requested``（单页在那里被拦截并
        播报）：本方法的单页清空分支只服务模板套用 / 复制回滚 / 测试等
        程序化路径，不得由控件直连——否则会复现「点 × 静默清空曲线」。

        ``confirm=False`` 供模板套用等程序化路径使用：事务化重建时不能再弹
        「仍有曲线，确定关闭？」。

        Returns:
            真正移除并销毁页签时返回 True；页不存在、死控件、最后一页或
            用户取消确认时返回 False。回执由交互入口据此决定是否播报。
        """
        mw = self.mw
        if page is None or page not in mw.pages:
            return False
        if not widget_alive(page.widget):
            mw.pages.remove(page)
            # 第 6 轮 C5：死控件分支同样清 MRU 引用，防滞留已 dispose 的页
            if mw._prev_page is page:
                mw._prev_page = None
            return False
        if len(mw.pages) == 1:
            mw.activate_page(page)
            coordinator = getattr(mw, "plot_add_coordinator", None)
            if coordinator is not None:
                try:
                    coordinator.purge_page(page)
                except Exception:
                    mw._logger.debug("清理终止页异步添加请求失败", exc_info=True)
            mw.cursor_sync_manager.clear_all_plots()
            return False
        has_curves = mw._page_curve_count(page) > 0
        if confirm and has_curves:
            answer = QMessageBox.question(
                mw,
                "关闭绘图页",
                f"「{page.title}」中仍有曲线，确定关闭？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False

        # 关页是结构性动作（需求 D3 / FR8）：页内的曲线与占位都没了，
        # 栈里的旧命令一律作废。末页分支走 clear_all_plots，那里也会清。
        mw._clear_undo_stack("关闭绘图页")

        is_current = page is mw._current_page
        index = mw.plot_tabs.indexOf(page.widget)
        page.epoch += 1               # 丢弃在途回调
        page.cancel_pending()
        coordinator = getattr(mw, "plot_add_coordinator", None)
        if coordinator is not None:
            try:
                coordinator.purge_page(page)
            except Exception:
                mw._logger.debug("清理关页异步添加请求失败", exc_info=True)
        layout_manager = getattr(mw, "layout_manager", None)
        if layout_manager is not None:
            layout_manager.mark_all_plots_being_destroyed(page)
        mw.plot_tabs.blockSignals(True)
        try:
            if index >= 0:
                mw.plot_tabs.removeTab(index)
        finally:
            mw.plot_tabs.blockSignals(False)
        mw.pages.remove(page)
        if mw._prev_page is page:
            mw._prev_page = None
        page.dispose()

        if is_current:
            mw._current_page = None
            target_index = min(max(0, index - 1 if index > 0 else 0),
                               mw.plot_tabs.count() - 1)
            next_page = mw.page_at_tab(target_index)
            if next_page is None and mw.pages:
                next_page = mw.pages[0]
            mw.activate_page(next_page)
        elif layout_manager is not None:
            # 关非当前页没有激活链兜底（P1-F）：非模态统计窗口会滞留已销毁页
            # 的行与幽灵页筛选项，直到下一次拖动/切页。补一次刷新收口
            # （无统计窗口时 request_mark_stats_refresh 自身 no-op）。
            layout_manager.request_mark_stats_refresh(immediate=True)
        _notify_open_variable_editors()
        return True

    def on_tab_rename_requested(self, index: int) -> None:
        mw = self.mw
        page = mw.page_at_tab(index)
        if page is None:
            return
        title, ok = QInputDialog.getText(
            mw, "重命名绘图页", "标签名称：", text=page.title
        )
        title = (title or "").strip()
        if not ok or not title or title == page.title:
            return
        # 页标题是统计窗口分组键与 StatRow.key 的组成部分：两页重名会让它们的
        # 统计行共用同一个 key，原位刷新（replace_entries）把两条数据写进同一行，
        # 表格静默显示错误数字。故在此拒绝重名。
        if any(other is not page and other.title == title for other in mw.pages):
            QMessageBox.warning(
                mw, "重命名绘图页", f"已存在名为「{title}」的绘图页，请换一个名称"
            )
            return
        old_title = page.title
        page.title = title
        tab_index = mw.plot_tabs.indexOf(page.widget)
        if tab_index >= 0:
            mw.plot_tabs.setTabText(tab_index, title)
        from src.ui.undo_commands import PageRenameCommand, push_undo_command

        push_undo_command(
            mw,
            PageRenameCommand(
                f"重命名为「{title}」", mw, page, old_title, title
            ),
        )
        _notify_open_variable_editors()

    def on_tab_moved(self, from_index: int, to_index: int) -> None:
        """拖动标签后同步 pages 顺序（按页对象搬运，不重排容器）。"""
        mw = self.mw
        if from_index == to_index:
            return
        if not (0 <= from_index < len(mw.pages) and 0 <= to_index < len(mw.pages)):
            return
        before = list(mw.pages)
        page = mw.pages.pop(from_index)
        mw.pages.insert(to_index, page)
        from src.ui.undo_commands import PageReorderCommand, push_undo_command

        push_undo_command(
            mw,
            PageReorderCommand("移动绘图页", mw, before, list(mw.pages)),
        )
        _notify_open_variable_editors()

    def page_index(self, page: PlotPage | None) -> int:
        mw = self.mw
        if page is None:
            return -1
        for index, candidate in enumerate(mw.pages):
            if candidate is page:
                return index
        return -1

    def iter_all_plot_widgets(self):
        return iter_all_plot_widgets_for(self.mw)
