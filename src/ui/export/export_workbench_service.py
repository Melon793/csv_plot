"""应用级导出工作台服务：同一存活源复用会话，关闭后重新捕获。"""

from __future__ import annotations

import weakref
from typing import ClassVar

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPoint, QSize, QTimer, Slot
from PySide6.QtWidgets import QApplication, QWidget

from src.core.config import widget_alive
from src.core.export_math import step_window_size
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
        self._controller: ExportController | None = None
        self._source_ref: weakref.ReferenceType | None = None
        self._host_ref: weakref.ReferenceType | None = None
        self._session_baseline_size: QSize | None = None
        self._resizing_source = False
        self._pending_recenter: tuple[weakref.ReferenceType, QPoint, QSize] | None = None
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

    def open(self, source: QWidget | None, *, main_window: QWidget | None = None) -> ExportWorkbench:
        """打开或聚焦同一源的会话；换源时关闭旧会话并重新捕获。"""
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
        if source is not None and widget_alive(source):
            self._source_ref = weakref.ref(source)
            source.destroyed.connect(self._on_source_destroyed)
        else:
            self._source_ref = None
        self._bind_source_window(main_window)
        self._controller = ExportController()
        if source is None or not widget_alive(source):
            self._workbench.set_snapshot_state(
                "没有可捕获的可见子图", revision=None, refresh_enabled=False
            )
        else:
            try:
                snapshot = self._controller.capture(source)
            except SnapshotCaptureError as exc:
                self._workbench.set_snapshot_state(
                    f"快照捕获失败：{exc}", revision=None, refresh_enabled=True
                )
            else:
                self._workbench.set_snapshot_state(
                    f"已捕获第 {snapshot.revision} 版独立快照",
                    revision=snapshot.revision,
                    snapshot=snapshot,
                )
        return self._focus()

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
            self._workbench.status_bar.showMessage("请先退出最大化或全屏，再调整主窗口尺寸")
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
            # A4 尚无报告标注；P0-B 接入后，有标注分支必须在这里先询问。
            self.refresh()

    @Slot()
    def restore_source(self) -> None:
        host = self._host_ref() if self._host_ref is not None else None
        baseline = self._session_baseline_size
        if host is None or not widget_alive(host) or baseline is None or self._resizing_source:
            return
        if host.isMaximized() or host.isFullScreen():
            self._workbench.status_bar.showMessage("请先退出最大化或全屏，再恢复主窗口尺寸")
            self._update_source_controls()
            return
        available, minimum, _frame_delta = self._source_limits(host)
        target = self._clamp_source_size(baseline, available, minimum)
        if self._apply_source_size(target):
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
            min(bounds.right() - frame.width() + 1, round(center.x() - frame.width() / 2)),
        )
        y = max(
            bounds.top(),
            min(bounds.bottom() - frame.height() + 1, round(center.y() - frame.height() / 2)),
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
                enabled=False, minus_enabled=False, plus_enabled=False,
                restore_enabled=False, reason="源窗口不可用",
            )
            return
        if host.isMaximized() or host.isFullScreen():
            self._workbench.set_source_controls(
                enabled=False, minus_enabled=False, plus_enabled=False,
                restore_enabled=False, reason="请先退出最大化或全屏",
            )
            return
        source_available = self._controller is not None and self._controller.source_available
        available, minimum, _frame_delta = self._source_limits(host)
        current = host.size()
        smaller = step_window_size(
            (current.width(), current.height()), 0.9,
            available=(available.width(), available.height()),
            minimum=(minimum.width(), minimum.height()),
        )
        larger = step_window_size(
            (current.width(), current.height()), 1.1,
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
            minus_enabled=(smaller.width, smaller.height) != (current.width(), current.height()),
            plus_enabled=(larger.width, larger.height) != (current.width(), current.height()),
            restore_enabled=(
                restore_target is not None
                and current != restore_target
            ),
            reason="" if source_available else "源子图不可用，不能自动刷新",
        )

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt 命名
        host = self._host_ref() if self._host_ref is not None else None
        if obj is host and event.type() in {
            QEvent.Type.Resize,
            QEvent.Type.WindowStateChange,
        }:
            self._update_source_controls()
        return super().eventFilter(obj, event)

    @Slot()
    def refresh(self) -> None:
        controller = self._controller
        if controller is None or controller.closed:
            return
        try:
            snapshot = controller.refresh()
        except SnapshotCaptureError as exc:
            self._workbench.set_snapshot_state(
                f"快照刷新失败：{exc}",
                revision=(controller.snapshot.revision if controller.snapshot else None),
                refresh_enabled=controller.source_available,
                snapshot=controller.snapshot,
            )
            return
        self._workbench.set_snapshot_state(
            f"已刷新第 {snapshot.revision} 版独立快照",
            revision=snapshot.revision,
            snapshot=snapshot,
        )

    @Slot()
    def _on_source_destroyed(self) -> None:
        if self._controller is None or self._controller.source_available:
            return
        revision = self._controller.snapshot.revision if self._controller.snapshot else None
        self._workbench.set_snapshot_state(
            "源子图已关闭；旧快照保留，但不能再刷新",
            revision=revision,
            refresh_enabled=False,
            snapshot=self._controller.snapshot,
        )
        self._update_source_controls()

    @Slot()
    def _end_session(self) -> None:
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
        self._controller = None
        self._source_ref = None
        self._host_ref = None
        self._session_baseline_size = None
        self._pending_recenter = None
        self._update_source_controls()
        if controller is not None:
            controller.close()

    @Slot()
    def shutdown(self) -> None:
        controller = self._controller
        self._end_session()
        if controller is not None:
            controller.shutdown()
        self._workbench.hide()
