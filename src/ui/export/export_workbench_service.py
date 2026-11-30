"""应用级导出工作台服务：同一存活源复用会话，关闭后重新捕获。"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import ClassVar

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QObject,
    QPoint,
    QSize,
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
    QPushButton,
    QWidget,
)

from src.core.config import widget_alive
from src.core.export_math import step_window_size
from src.core.export_models import (
    ClipboardCommitResult,
    CommitStatus,
    ExportAction,
    ExportScope,
    OutputFormat,
    OutputSpec,
)

from src.ui.export.export_change_hub import ExportChangeHub
from src.ui.export.export_controller import ExportController
from src.ui.export.snapshot_service import SnapshotCaptureError
from src.ui.export.workbench import ExportWorkbench


class ExportWorkbenchService(QObject):
    """管理非模态工作台；源与 MainWindow 只持弱引用。"""

    _instance: ClassVar[ExportWorkbenchService | None] = None

    def __init__(self) -> None:
        app = QApplication.instance()
        if app is None:
            raise RuntimeError("ExportWorkbenchService 需要 QApplication")
        super().__init__(app)
        self._app = app
        self._workbench = ExportWorkbench()
        self._workbench.refresh_requested.connect(self.refresh)
        self._workbench.source_resize_requested.connect(self.resize_source)
        self._workbench.source_restore_requested.connect(self.restore_source)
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
        self._export_progress_timer.setInterval(1000)
        self._export_progress_timer.timeout.connect(self._show_export_progress)
        self._cancel_export_button: QPushButton | None = None
        self._active_export_format = OutputFormat.PNG
        self._active_export_action = ExportAction.FILE
        self._controller: ExportController | None = None
        self._source_ref: weakref.ReferenceType | None = None
        self._host_ref: weakref.ReferenceType | None = None
        self._session_baseline_size: QSize | None = None
        self._resizing_source = False
        self._pending_recenter: tuple[weakref.ReferenceType, QPoint, QSize] | None = (
            None
        )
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
            return self._focus()

        self._end_session()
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
        if host is not None and widget_alive(host):
            host.raise_()
            host.activateWindow()
        self._update_source_controls()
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
            self._session_baseline_size = None
            return
        self._host_ref = weakref.ref(main_window)
        self._session_baseline_size = QSize(main_window.size())
        main_window.installEventFilter(self)

    def _source_limits(self, host: QWidget) -> tuple[QSize, QSize, QSize]:
        screen = host.screen() or QApplication.primaryScreen()
        outer_available = (
            screen.availableGeometry().size()
            if screen is not None
            else QSize(1200, 800)
        )
        frame_delta = host.frameSize() - host.size()
        available = QSize(
            max(1, outer_available.width() - frame_delta.width()),
            max(1, outer_available.height() - frame_delta.height()),
        )
        minimum = QSize(
            max(1, host.minimumSize().width()),
            max(1, host.minimumSize().height()),
        )
        return available, minimum, frame_delta

    @Slot(float)
    def resize_source(self, factor: float) -> None:
        host = self._host_ref() if self._host_ref is not None else None
        if host is None or not widget_alive(host) or self._resizing_source:
            return
        if host.isMaximized() or host.isFullScreen():
            self._workbench.status_bar.showMessage(
                "请先退出最大化或全屏，再调整主窗口尺寸"
            )
            self._update_source_controls()
            return
        available, minimum, _frame_delta = self._source_limits(host)
        current = host.size()
        result = step_window_size(
            (current.width(), current.height()),
            factor,
            available=(available.width(), available.height()),
            minimum=(minimum.width(), minimum.height()),
        )
        if self._apply_source_size(QSize(result.width, result.height)):
            self._refresh_after_source_resize()

    @Slot()
    def restore_source(self) -> None:
        host = self._host_ref() if self._host_ref is not None else None
        baseline = self._session_baseline_size
        if (
            host is None
            or not widget_alive(host)
            or baseline is None
            or self._resizing_source
        ):
            return
        if host.isMaximized() or host.isFullScreen():
            self._workbench.status_bar.showMessage(
                "请先退出最大化或全屏，再恢复主窗口尺寸"
            )
            self._update_source_controls()
            return
        available, minimum, _frame_delta = self._source_limits(host)
        target = self._clamp_source_size(baseline, available, minimum)
        if self._apply_source_size(target):
            self._refresh_after_source_resize()

    def _refresh_after_source_resize(self) -> None:
        if self._workbench.has_report_annotations:
            answer = QMessageBox.question(
                self._workbench,
                "刷新快照",
                "当前快照已有报告标注。刷新会保留标注并按新视图重新定位；是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._workbench.status_bar.showMessage(
                    "已取消刷新；主窗口新尺寸和旧快照均保留"
                )
                return
        self.refresh()

    @staticmethod
    def _clamp_source_size(target: QSize, available: QSize, minimum: QSize) -> QSize:
        lower_width = min(max(1, minimum.width()), available.width())
        lower_height = min(max(1, minimum.height()), available.height())
        return QSize(
            min(max(target.width(), lower_width), available.width()),
            min(max(target.height(), lower_height), available.height()),
        )

    def _apply_source_size(self, target: QSize) -> bool:
        host = self._host_ref() if self._host_ref is not None else None
        if host is None or not widget_alive(host):
            return False
        center = host.frameGeometry().center()
        pending = self._pending_recenter
        if pending is not None and pending[0]() is host:
            # 连续点击时使用上一次的目标中心，不让原生 resize 的中间态累积漂移。
            center = pending[1]
        before = QSize(host.size())
        if host.size() == target:
            self._update_source_controls()
            return False
        self._resizing_source = True
        try:
            host.resize(target)
            self._move_source_frame(host, center)
            self._pending_recenter = (
                weakref.ref(host),
                QPoint(center),
                QSize(host.size()),
            )
            QTimer.singleShot(0, self._settle_source_position)
        finally:
            self._resizing_source = False
            self._update_source_controls()
        return host.size() != before

    def _move_source_frame(self, host: QWidget, center: QPoint) -> None:
        screen = host.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        bounds = screen.availableGeometry()
        frame = host.frameGeometry()
        x = max(
            bounds.left(),
            min(
                bounds.right() - frame.width() + 1,
                round(center.x() - frame.width() / 2),
            ),
        )
        y = max(
            bounds.top(),
            min(
                bounds.bottom() - frame.height() + 1,
                round(center.y() - frame.height() / 2),
            ),
        )
        host.move(frame.topLeft() + QPoint(x - frame.left(), y - frame.top()))

    def _settle_source_position(self) -> None:
        """等原生窗口系统提交 resize 后再校正一次中心，避免逐次像素漂移。"""

        pending = self._pending_recenter
        self._pending_recenter = None
        if pending is None:
            return
        host_ref, center, expected_size = pending
        host = self._host_ref() if self._host_ref is not None else None
        if (
            host is None
            or host_ref() is not host
            or not widget_alive(host)
            or host.isMaximized()
            or host.isFullScreen()
            or host.size() != expected_size
        ):
            return
        self._move_source_frame(host, center)
        self._update_source_controls()

    def _update_source_controls(self) -> None:
        host = self._host_ref() if self._host_ref is not None else None
        if host is None or not widget_alive(host):
            self._workbench.set_source_controls(
                enabled=False,
                minus_enabled=False,
                plus_enabled=False,
                restore_enabled=False,
                reason="源窗口不可用",
            )
            return
        if host.isMaximized() or host.isFullScreen():
            self._workbench.set_source_controls(
                enabled=False,
                minus_enabled=False,
                plus_enabled=False,
                restore_enabled=False,
                reason="请先退出最大化或全屏",
            )
            return
        source_available = (
            self._controller is not None and self._controller.source_available
        )
        available, minimum, _frame_delta = self._source_limits(host)
        current = host.size()
        smaller = step_window_size(
            (current.width(), current.height()),
            0.9,
            available=(available.width(), available.height()),
            minimum=(minimum.width(), minimum.height()),
        )
        larger = step_window_size(
            (current.width(), current.height()),
            1.1,
            available=(available.width(), available.height()),
            minimum=(minimum.width(), minimum.height()),
        )
        baseline = self._session_baseline_size
        restore_target = (
            self._clamp_source_size(baseline, available, minimum)
            if baseline is not None
            else None
        )
        self._workbench.set_source_controls(
            enabled=source_available,
            minus_enabled=(smaller.width, smaller.height)
            != (current.width(), current.height()),
            plus_enabled=(larger.width, larger.height)
            != (current.width(), current.height()),
            restore_enabled=(restore_target is not None and current != restore_target),
            reason="" if source_available else "源子图不可用，不能自动刷新",
        )

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt 命名
        host = self._host_ref() if self._host_ref is not None else None
        if obj is host and event.type() in {
            QEvent.Type.Resize,
            QEvent.Type.WindowStateChange,
        }:
            self._update_source_controls()
            if event.type() == QEvent.Type.Resize and not self._resizing_source:
                self._change_hub.notify("窗口尺寸")
        return super().eventFilter(obj, event)

    def _connect_export_controller(self, controller: ExportController) -> None:
        controller.task_started.connect(self._on_export_started)
        controller.task_finished.connect(self._on_export_finished)

    def _disconnect_export_controller(self, controller: ExportController) -> None:
        for signal, slot in (
            (controller.task_started, self._on_export_started),
            (controller.task_finished, self._on_export_finished),
        ):
            try:
                signal.disconnect(slot)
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
                annotations=canvas_view.annotation_controller.history.items,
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
                annotations=canvas_view.annotation_controller.history.items,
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
        if self._cancel_export_button is None:
            action = (
                "复制"
                if self._active_export_action == ExportAction.CLIPBOARD
                else "导出"
            )
            button = QPushButton(f"取消{action}", self._workbench.status_bar)
            button.clicked.connect(self.cancel_export)
            self._workbench.status_bar.addPermanentWidget(button)
            self._cancel_export_button = button
        message = (
            "高清 PNG 正在编码到剪贴板；可取消"
            if self._active_export_action == ExportAction.CLIPBOARD
            else "SVG 矢量字节已编码，正在写入并校验；可取消"
            if self._active_export_format == OutputFormat.SVG
            else "PNG 正在编码和写入；可取消"
        )
        self._workbench.status_bar.showMessage(message)

    @Slot(object)
    def _on_export_finished(self, results) -> None:
        controller = self._controller
        if controller is not None and controller.busy:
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
                self._workbench.show_office_notice()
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
            self._workbench.show_office_notice()
            self._workbench.status_bar.showMessage(
                f"{result.format.value.upper()} 已导出：{result.path.name}；"
                "可打开文件或所在位置"
            )
        else:
            self._workbench.status_bar.showMessage(f"导出失败：{result.error}")

    def _finish_export_ui(self) -> None:
        self._export_progress_timer.stop()
        button = self._cancel_export_button
        self._cancel_export_button = None
        if button is not None:
            self._workbench.status_bar.removeWidget(button)
            button.deleteLater()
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
        if self._workbench.has_report_annotations:
            answer = QMessageBox.question(
                self._workbench,
                "切换导出范围",
                "切换范围会重新捕获快照；无法匹配的标注不会静默保留。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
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
        self._prune_unmatched_annotations(snapshot)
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
        if self._workbench._export_busy:
            self._change_hub.defer_changes()
            return
        if not structure_matches:
            reasons = (*reasons, "快照结构")
        if not self._workbench.has_report_annotations and reasons == ("窗口尺寸",):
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

    def _confirm_annotation_structure(self, snapshot) -> bool:
        if not self._workbench.has_report_annotations:
            return True
        if self._controller.snapshot.source_signature.structure_digest == (
            snapshot.source_signature.structure_digest
        ):
            return True
        return (
            QMessageBox.question(
                self._workbench,
                "快照结构已变化",
                "子图或曲线身份已变化，旧标注无法全部匹配。刷新将丢弃无法匹配的标注，是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        )

    @Slot()
    def refresh(self) -> None:
        controller = self._controller
        if controller is None or controller.closed:
            return
        page = (
            controller.page()
            if controller.snapshot is not None
            and controller.snapshot.scope == ExportScope.VISIBLE_PAGE
            else None
        )
        check_structure = self._workbench.has_report_annotations
        self._change_hub.defer_changes()
        try:
            snapshot = controller.refresh(
                page=page,
                before_commit=(
                    self._confirm_annotation_structure if check_structure else None
                ),
            )
        except SnapshotCaptureError as exc:
            if "已取消刷新" in str(exc):
                self._workbench.status_bar.showMessage(str(exc))
                self._change_hub.recheck_deferred()
                return
            self._workbench.ribbon.refresh_button.setEnabled(
                controller.source_available
            )
            self._workbench.status_bar.showMessage(f"快照刷新失败：{exc}")
            self._change_hub.recheck_deferred()
            return
        self._prune_unmatched_annotations(snapshot)
        self._workbench.set_snapshot_state(
            f"已刷新第 {snapshot.revision} 版独立快照",
            revision=snapshot.revision,
            snapshot=snapshot,
        )
        self._rebind_after_refresh(snapshot, page)
        self._update_source_controls()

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

    def _prune_unmatched_annotations(self, snapshot) -> None:
        view = self._workbench.canvas_view
        if view is None:
            return
        plot_ids = set(snapshot.layout.plot_ids)
        kept = tuple(
            item
            for item in view.annotation_controller.history.items
            if item.plot_id in plot_ids
        )
        if kept != view.annotation_controller.history.items:
            view.annotation_controller.history = (
                view.annotation_controller.history.replace(kept, record=False)
            )
            view.annotation_controller._sync_items()
            self._workbench.status_bar.showMessage("已刷新；无法匹配旧子图的标注已丢弃")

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
            self._workbench.ribbon.refresh_button.setEnabled(True)
            self._workbench.status_bar.showMessage("源子图已重建；可刷新快照")
            self._update_source_controls()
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
            self._workbench.snapshot_value.setText(
                f"第 {revision} 版快照；源子图已关闭，不能再刷新"
            )
        self._update_source_controls()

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
        self._session_baseline_size = None
        self._pending_recenter = None
        self._update_source_controls()
        if controller is not None:
            self._disconnect_export_controller(controller)
            controller.close()

    @Slot()
    def shutdown(self) -> None:
        controller = self._controller
        self._end_session()
        if controller is not None:
            controller.shutdown()
        self._workbench.hide()
