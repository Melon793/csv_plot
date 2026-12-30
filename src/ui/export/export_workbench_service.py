"""应用级导出工作台服务：同一存活源复用会话，关闭后重新捕获。"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QObject,
    QStandardPaths,
    QTimer,
    QUrl,
    Slot,
)
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMessageBox,
    QWidget,
)

from src.core.config import widget_alive
from src.core.export_models import (
    ClipboardCommitResult,
    CommitStatus,
    ExportAction,
    ExportScope,
    OutputFormat,
    OutputSpec,
)
from src.core.settings import AppSettings, ConfigKey

from src.ui.export.export_change_hub import ExportChangeHub
from src.ui.export.export_controller import ExportController
from src.ui.export.snapshot_service import SnapshotCaptureError
from src.ui.export.workbench import ExportWorkbench

#: 忙碌超过该毫秒数才把顶栏主按钮切成「取消」。
#: 定这个阈值是为快速任务里闪一次「取消复制」纯属噪声；1 秒也是用户
#: 开始觉得「在等我」的门槛。数值集中在此，需要时改一处即可；
#: 也可写进设置项 export/cancel_delay_ms（毫秒）免改代码。
CANCEL_AFFORDANCE_DELAY_MS = 1000


def _resolve_cancel_delay_ms(explicit: int | None) -> int:
    """取消入口延迟：显式参数 > 设置项 > 默认常量。"""

    if explicit is not None:
        return max(0, int(explicit))
    try:
        stored = AppSettings().get_value(
            ConfigKey.EXPORT_CANCEL_DELAY_MS,
            CANCEL_AFFORDANCE_DELAY_MS,
            type=int,
        )
    except (TypeError, ValueError):
        return CANCEL_AFFORDANCE_DELAY_MS
    try:
        return max(0, int(stored))
    except (TypeError, ValueError):
        return CANCEL_AFFORDANCE_DELAY_MS


class ExportWorkbenchService(QObject):
    """管理非模态工作台；源与 MainWindow 只持弱引用。"""

    _instance: ClassVar[ExportWorkbenchService | None] = None

    def __init__(
        self,
        *,
        cancel_affordance_delay_ms: int | None = None,
    ) -> None:
        app = QApplication.instance()
        if app is None:
            raise RuntimeError("ExportWorkbenchService 需要 QApplication")
        super().__init__(app)
        self._app = app
        self._workbench = ExportWorkbench()
        self._workbench.refresh_requested.connect(self.refresh)
        self._workbench.close_requested.connect(self._end_session)
        self._workbench.export_requested.connect(self._on_export_requested)
        self._workbench.copy_requested.connect(self._on_copy_requested)
        self._workbench.export_cancel_requested.connect(self.cancel_export)
        self._workbench.open_export_requested.connect(self.open_exported_file)
        self._workbench.export_location_requested.connect(self.open_export_location)
        self._workbench.stale_keep_requested.connect(self.keep_stale_snapshot)
        self._change_hub = ExportChangeHub(self)
        self._change_hub.changed.connect(self._on_source_changed)
        self._export_progress_timer = QTimer(self)
        self._export_progress_timer.setSingleShot(True)
        self._cancel_affordance_delay_ms = _resolve_cancel_delay_ms(
            cancel_affordance_delay_ms
        )
        self._export_progress_timer.setInterval(self._cancel_affordance_delay_ms)
        self._export_progress_timer.timeout.connect(self._show_export_progress)
        self._active_export_format = OutputFormat.PNG
        self._active_export_action = ExportAction.FILE
        self._controller: ExportController | None = None
        self._last_export_path: Path | None = None
        self._source_ref: weakref.ReferenceType | None = None
        self._host_ref: weakref.ReferenceType | None = None
        app.aboutToQuit.connect(self.shutdown)

    @classmethod
    def get_instance(cls) -> ExportWorkbenchService:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def _reset_for_tests(cls) -> None:
        """测试隔离用：停止 worker、解除连接并删除服务与顶层工作台。"""
        if cls._instance is None:
            return
        service = cls._instance
        try:
            service._app.aboutToQuit.disconnect(service.shutdown)
        except (RuntimeError, TypeError):
            pass
        service.shutdown()
        service._workbench.deleteLater()
        service.deleteLater()
        cls._instance = None
        # 不留隐藏顶层窗口到下个用例；只投递 DeferredDelete，不执行普通定时器。
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    @property
    def workbench(self) -> ExportWorkbench:
        return self._workbench

    @property
    def controller(self) -> ExportController | None:
        return self._controller

    @property
    def is_open(self) -> bool:
        return self._controller is not None and self._workbench.isVisible()

    @property
    def last_export_path(self) -> Path | None:
        """本次会话最近一次成功落盘的文件；仅用于主窗口菜单。"""

        return self._last_export_path

    def open(
        self,
        source: QWidget | None,
        *,
        main_window: QWidget | None = None,
        scope: ExportScope | None = None,
    ) -> ExportWorkbench:
        """打开或聚焦同一源的会话；默认捕获当前页可见子图。"""
        current_source = self._source_ref() if self._source_ref is not None else None
        if (
            self._controller is not None
            and not self._controller.closed
            and source is not None
            and current_source is source
            and widget_alive(source)
        ):
            # 同源早返回路径也要更新宿主绑定（宿主可能变化）
            if main_window is not None:
                self._bind_source_window(main_window)
            return self._focus()

        self._end_session()
        # 换源时画布锚标注不会被快照过滤，必须随旧会话一起丢弃；同源刷新
        # 不经过这里（open 命中会直接 focus）。
        # 换源还必须丢掉旧会话的手工版框：否则新页内容会被压进旧页的框里。
        self._workbench.reset_canvas_frame()
        self._workbench.set_snapshot_state(
            "正在准备新的导出会话", revision=None, refresh_enabled=False
        )
        page = self._page_of(source)
        preferred = ExportScope(scope) if scope is not None else (
            ExportScope.VISIBLE_PAGE if page is not None else ExportScope.CURRENT_PLOT
        )
        if source is not None and widget_alive(source):
            self._source_ref = weakref.ref(source)
            source.destroyed.connect(self._on_source_destroyed)
        else:
            self._source_ref = None
        self._bind_source_window(main_window)
        self._controller = ExportController()
        self._connect_export_controller(self._controller)
        self._change_hub.unbind()
        if source is None or not widget_alive(source):
            self._workbench.set_snapshot_state(
                "没有可捕获的可见子图", revision=None, refresh_enabled=False
            )
        else:
            try:
                snapshot = self._controller.capture(source, scope=preferred)
            except SnapshotCaptureError as exc:
                self._workbench.set_snapshot_state(
                    f"快照捕获失败：{exc}", revision=None, refresh_enabled=True
                )
            else:
                self._change_hub.bind(source, snapshot)
                message = f"已捕获第 {snapshot.revision} 版独立快照"
                if page is None:
                    message += "；源子图不属于页面，已按当前子图捕获"
                self._workbench.set_snapshot_state(
                    message,
                    revision=snapshot.revision,
                    snapshot=snapshot,
                )
        return self._focus()

    @staticmethod
    def _page_of(source) -> object | None:
        """返回源所属且仍存活的 PlotPage；没有页时返回 None。"""

        if source is None:
            return None
        plot_widget = getattr(source, "plot_widget", source)
        page = getattr(plot_widget, "page", None)
        if page is None or not widget_alive(getattr(page, "widget", None)):
            return None
        return page

    def _focus(self) -> ExportWorkbench:
        host = self._host_ref() if self._host_ref is not None else None
        live_host = host if host is not None and widget_alive(host) else None
        if live_host is not None:
            live_host.raise_()
            live_host.activateWindow()
        # 最小化窗口 show() 不会恢复（Qt 语义），必须先 showNormal。
        if self._workbench.isMinimized():
            self._workbench.showNormal()
        # 首次显示前按宿主所在屏幕定位（无宿主主屏兜底）；后续保留用户位置并防拔屏离屏
        self._workbench.ensure_initial_placement(live_host)
        self._workbench.show()
        self._workbench.raise_()
        self._workbench.activateWindow()
        return self._workbench

    def _bind_source_window(self, main_window: QWidget | None) -> None:
        old_host = self._host_ref() if self._host_ref is not None else None
        if old_host is not None and widget_alive(old_host):
            old_host.removeEventFilter(self)
        if main_window is None or not widget_alive(main_window):
            self._host_ref = None
            return
        self._host_ref = weakref.ref(main_window)
        main_window.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt 命名
        host = self._host_ref() if self._host_ref is not None else None
        if obj is host and event.type() == QEvent.Type.Resize:
            self._change_hub.notify("窗口尺寸")
        return super().eventFilter(obj, event)

    def _connect_export_controller(self, controller: ExportController) -> None:
        controller.task_started.connect(self._on_export_started)
        # 用默认参数捕获本次控制器身份：迟到信号到来时 self._controller 可能
        # 已被新会话替换，不能只靠当前引用判断。
        controller.task_finished.connect(
            lambda results, c=controller: self._on_export_finished(c, results)
        )

    def _disconnect_export_controller(self, controller: ExportController) -> None:
        try:
            controller.task_started.disconnect(self._on_export_started)
        except (RuntimeError, TypeError):
            pass
        try:
            # task_finished 只连了上面的 lambda：按信号整体断开，避免持有
            # 旧 lambda 引用。
            controller.task_finished.disconnect()
        except (RuntimeError, TypeError):
            pass

    @Slot()
    def _on_export_requested(self) -> None:
        controller = self._controller
        canvas_view = self._workbench.canvas_view
        canvas = self._workbench.canvas_spec
        if (
            controller is None
            or controller.closed
            or controller.busy
            or canvas_view is None
            or canvas is None
        ):
            return
        ranges = canvas_view.current_ranges()
        initial = self._workbench.default_export_name(ranges)
        directory = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        )
        output_format = self._workbench.output_panel.format
        extension = output_format.value
        format_name = output_format.value.upper()
        initial = f"{Path(initial).stem}.{extension}"
        selected, _filter = QFileDialog.getSaveFileName(
            self._workbench,
            f"导出 {format_name}",
            str(Path(directory) / initial) if directory else initial,
            f"{format_name} 图像 (*.{extension})",
        )
        if not selected:
            return
        target = Path(selected)
        if target.suffix.lower() != f".{extension}":
            target = target.with_suffix(f".{extension}")
        target_exists = target.exists()
        if target_exists:
            answer = QMessageBox.question(
                self._workbench,
                "覆盖已有文件",
                f"“{target.name}”已存在，是否覆盖？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        # 保存对话框嵌套事件循环期间可能发生过自动刷新，版框/画布规格
        # 需要重新读取，否则会把旧尺寸套到新快照上。
        canvas = self._workbench.canvas_spec
        canvas_view = self._workbench.canvas_view
        if canvas is None or canvas_view is None:
            self._workbench.status_bar.showMessage(
                "导出已取消：画布状态已变化，请重试"
            )
            return
        output = OutputSpec(
            output_format,
            ExportAction.FILE,
            dpi=self._workbench.output_panel.dpi,
            target_path=target,
            background=canvas.background,
            include_elements=self._workbench.output_panel.include_elements,
            hidden_cursors=self._workbench.output_panel.hidden_cursors,
            hidden_regions=self._workbench.output_panel.hidden_regions,
            budget=self._workbench.output_panel.budget,
            overwrite_existing=target_exists,
        )
        self._workbench.set_export_busy(True)
        self._active_export_format = output_format
        self._active_export_action = output.action
        self._workbench.status_bar.showMessage(f"正在准备 {format_name} 绘制…")
        try:
            # 文件对话框可能经历多轮事件；此刻才读取最终预览范围并冻结到任务。
            controller.start_export(
                canvas,
                output,
                view_ranges=canvas_view.current_ranges(),
            )
        except (RuntimeError, ValueError) as exc:
            self._finish_export_ui()
            self._workbench.status_bar.showMessage(f"导出未开始：{exc}")

    @Slot()
    def _on_copy_requested(self) -> None:
        controller = self._controller
        canvas_view = self._workbench.canvas_view
        canvas = self._workbench.canvas_spec
        if (
            controller is None
            or controller.closed
            or controller.busy
            or canvas_view is None
            or canvas is None
            or not self._workbench.output_panel.can_copy
        ):
            return
        output = OutputSpec(
            OutputFormat.PNG,
            ExportAction.CLIPBOARD,
            dpi=self._workbench.output_panel.dpi,
            background=canvas.background,
            include_elements=self._workbench.output_panel.include_elements,
            hidden_cursors=self._workbench.output_panel.hidden_cursors,
            hidden_regions=self._workbench.output_panel.hidden_regions,
            budget=self._workbench.output_panel.budget,
        )
        self._workbench.set_export_busy(True)
        self._active_export_format = output.format
        self._active_export_action = output.action
        self._workbench.status_bar.showMessage("正在准备高清 PNG 以复制到剪贴板…")
        try:
            controller.start_export(
                canvas,
                output,
                view_ranges=canvas_view.current_ranges(),
            )
        except (RuntimeError, ValueError) as exc:
            self._finish_export_ui()
            self._workbench.status_bar.showMessage(f"复制未开始：{exc}")

    @Slot()
    def cancel_export(self) -> None:
        controller = self._controller
        if controller is None or not controller.busy:
            return
        action = (
            "复制" if self._active_export_action == ExportAction.CLIPBOARD else "导出"
        )
        self._workbench.status_bar.showMessage(f"正在取消{action}…")
        controller.cancel()

    @Slot(object)
    def _on_export_started(self, task) -> None:
        controller = self._controller
        if controller is None or not controller.is_task_active(task):
            return
        self._active_export_format = task.output.format
        self._active_export_action = task.output.action
        self._workbench.set_export_busy(True)
        self._export_progress_timer.start()

    def _show_export_progress(self) -> None:
        controller = self._controller
        if controller is None or not controller.busy:
            return
        action = (
            "复制"
            if self._active_export_action == ExportAction.CLIPBOARD
            else "导出"
        )
        # 取消入口放在顶栏主按钮（原「复制」位）原位切换，不进状态栏：
        # 状态栏里塞按钮会把状态栏顶高约 28px，中心画布被挤小又涨回来。
        self._workbench.set_cancel_action(action)
        message = (
            "高清 PNG 正在编码到剪贴板；可取消"
            if self._active_export_action == ExportAction.CLIPBOARD
            else "SVG 矢量字节已编码，正在写入并校验；可取消"
            if self._active_export_format == OutputFormat.SVG
            else "PNG 正在编码和写入；可取消"
        )
        self._workbench.status_bar.showMessage(message)

    def _on_export_finished(self, controller, results) -> None:
        if controller is not self._controller:
            # 旧会话的迟到结果：不得恢复当前会话的按钮/忙碌态。
            return
        current = self._controller
        if current is not None and current.busy:
            return
        self._export_progress_timer.stop()
        if not results:
            self._finish_export_ui()
            return
        result = results[0]
        succeeded = result.status == CommitStatus.COMMITTED
        self._finish_export_ui()
        if isinstance(result, ClipboardCommitResult):
            if succeeded:
                self._workbench.status_bar.showMessage(
                    "高清 PNG 已复制到剪贴板；可粘贴到目标应用"
                )
            else:
                action = (
                    "复制已取消"
                    if result.status == CommitStatus.CANCELLED
                    else "复制失败"
                )
                self._workbench.status_bar.showMessage(f"{action}：{result.error}")
            return
        self._workbench.set_last_export(str(result.path), succeeded=succeeded)
        if succeeded:
            self._last_export_path = Path(result.path)
            self._workbench.status_bar.showMessage(
                f"{result.format.value.upper()} 已导出：{result.path.name}；"
                "可打开文件或所在位置"
            )
        else:
            self._workbench.status_bar.showMessage(f"导出失败：{result.error}")

    def _finish_export_ui(self) -> None:
        self._export_progress_timer.stop()
        self._workbench.set_cancel_action(None)
        self._workbench.set_export_busy(False)
        self._change_hub.recheck_deferred()

    @Slot(str)
    def open_exported_file(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            QMessageBox.warning(
                self._workbench,
                "打开失败",
                f"系统未能打开刚导出的 {Path(path).suffix.lstrip('.').upper()} 文件",
            )

    @Slot(str)
    def open_export_location(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(path).parent))):
            QMessageBox.warning(
                self._workbench, "打开失败", "系统未能打开导出文件所在位置"
            )

    @Slot()
    def open_last_export_location(self) -> None:
        """打开本次会话最近一次成功导出所在位置（供主窗口菜单调用）。"""

        path = self._last_export_path
        if path is not None:
            self.open_export_location(str(path))

    @Slot(object)
    def change_scope(self, scope) -> None:
        controller = self._controller
        source = self._source_ref() if self._source_ref is not None else None
        try:
            scope = ExportScope(scope)
        except ValueError:
            return
        if (
            controller is None
            or controller.closed
            or source is None
            or not widget_alive(source)
            or controller.snapshot is None
            or controller.snapshot.scope == scope
        ):
            self._restore_scope_selection(controller)
            return
        try:
            snapshot = controller.capture(source, scope=scope)
        except SnapshotCaptureError as exc:
            self._restore_scope_selection(controller)
            self._workbench.set_snapshot_state(
                f"范围切换失败：{exc}",
                revision=controller.snapshot.revision,
                refresh_enabled=controller.source_available,
                snapshot=controller.snapshot,
            )
            return
        self._workbench.set_snapshot_state(
            f"已捕获第 {snapshot.revision} 版独立快照",
            revision=snapshot.revision,
            snapshot=snapshot,
        )
        self._change_hub.update_snapshot(snapshot)

    def _restore_scope_selection(self, controller) -> None:
        snapshot = controller.snapshot if controller is not None else None
        self._workbench.set_scope(
            snapshot.scope if snapshot is not None else ExportScope.CURRENT_PLOT
        )

    @Slot(tuple, bool)
    def _on_source_changed(
        self, reasons: tuple[str, ...], structure_matches: bool
    ) -> None:
        if self._workbench.export_busy:
            self._change_hub.defer_changes()
            return
        if not structure_matches:
            reasons = (*reasons, "快照结构")
        if reasons and set(reasons) <= {"窗口尺寸", "轴宽"}:
            # 纯几何变化（窗口/轴宽）不涉及子图身份，直接静默刷新。
            self.refresh()
            return
        self._workbench.set_stale(reasons)
        self._workbench.status_bar.showMessage(
            f"源视图已变化（{'、'.join(reasons)}）；旧快照尚未刷新"
        )

    @Slot()
    def keep_stale_snapshot(self) -> None:
        self._workbench.keep_stale_snapshot()
        self._workbench.status_bar.showMessage("已保留旧快照，可继续导出")

    @Slot()
    def refresh(self) -> bool:
        controller = self._controller
        if controller is None or controller.closed:
            return False
        page = (
            controller.page()
            if controller.snapshot is not None
            and controller.snapshot.scope == ExportScope.VISIBLE_PAGE
            else None
        )
        self._change_hub.defer_changes()
        try:
            snapshot = controller.refresh(page=page)
        except SnapshotCaptureError as exc:
            if "已取消刷新" in str(exc):
                self._workbench.status_bar.showMessage(str(exc))
                self._change_hub.recheck_deferred()
                return False
            self._workbench.set_refresh_available(controller.source_available)
            self._workbench.status_bar.showMessage(f"快照刷新失败：{exc}")
            self._change_hub.recheck_deferred()
            return False
        self._workbench.set_snapshot_state(
            f"已刷新第 {snapshot.revision} 版独立快照",
            revision=snapshot.revision,
            snapshot=snapshot,
        )
        self._rebind_after_refresh(snapshot, page)
        return True

    def _rebind_after_refresh(self, snapshot, page) -> None:
        """页路径刷新后把源与变更检测挂到新的可见容器上。"""

        if snapshot.scope != ExportScope.VISIBLE_PAGE:
            self._change_hub.update_snapshot(snapshot)
            return
        container = self._first_live_container(page)
        if container is None:
            self._change_hub.unbind()
            return
        current = self._source_ref() if self._source_ref is not None else None
        if container is not current:
            if current is not None:
                try:
                    current.destroyed.disconnect(self._on_source_destroyed)
                except (RuntimeError, TypeError):
                    pass
            self._source_ref = weakref.ref(container)
            container.destroyed.connect(self._on_source_destroyed)
        self._change_hub.bind(container, snapshot)

    @staticmethod
    def _first_live_container(page):
        if page is None:
            return None
        for container in page.visible_containers():
            if widget_alive(container):
                return container
        return None

    @Slot()
    def _on_source_destroyed(self) -> None:
        controller = self._controller
        page_rebuilt = (
            controller is not None
            and controller.snapshot is not None
            and controller.snapshot.scope == ExportScope.VISIBLE_PAGE
            and controller.page_alive()
        )
        self._change_hub.unbind()
        if controller is None:
            return
        if page_rebuilt:
            self._workbench.set_refresh_available(True)
            self._workbench.status_bar.showMessage("源子图已重建；可刷新快照")
            return
        if controller.source_available:
            return
        revision = controller.snapshot.revision if controller.snapshot else None
        self._workbench.set_snapshot_state(
            "源子图已关闭；旧快照保留，但不能再刷新",
            revision=revision,
            refresh_enabled=False,
            snapshot=controller.snapshot,
        )
        if revision is not None:
            self._workbench.annotate_badge("源子图已关闭，不能再刷新", stale=True)

    @Slot()
    def _end_session(self) -> None:
        self._change_hub.unbind()
        source = self._source_ref() if self._source_ref is not None else None
        host = self._host_ref() if self._host_ref is not None else None
        if host is not None and widget_alive(host):
            host.removeEventFilter(self)
        if source is not None:
            try:
                source.destroyed.disconnect(self._on_source_destroyed)
            except (RuntimeError, TypeError):
                pass
        controller = self._controller
        self._finish_export_ui()
        self._controller = None
        self._source_ref = None
        self._host_ref = None
        if controller is not None:
            self._disconnect_export_controller(controller)
            controller.close()

    @Slot()
    def shutdown(self) -> None:
        controller = self._controller
        self._end_session()
        if controller is not None:
            controller.shutdown()
        if widget_alive(self._workbench):
            self._workbench.dispose_preview()
            self._workbench.hide()
