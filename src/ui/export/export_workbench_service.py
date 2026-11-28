"""应用级导出工作台服务：同一存活源复用会话，关闭后重新捕获。"""

from __future__ import annotations

import weakref
from typing import ClassVar

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Slot
from PySide6.QtWidgets import QApplication, QWidget

from src.core.config import widget_alive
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
        self._workbench.close_requested.connect(self._end_session)
        self._controller: ExportController | None = None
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
        self._host_ref = weakref.ref(main_window) if main_window is not None else None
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
        self._workbench.show()
        self._workbench.raise_()
        self._workbench.activateWindow()
        return self._workbench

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

    @Slot()
    def _end_session(self) -> None:
        source = self._source_ref() if self._source_ref is not None else None
        if source is not None:
            try:
                source.destroyed.disconnect(self._on_source_destroyed)
            except (RuntimeError, TypeError):
                pass
        controller = self._controller
        self._controller = None
        self._source_ref = None
        self._host_ref = None
        if controller is not None:
            controller.close()

    @Slot()
    def shutdown(self) -> None:
        controller = self._controller
        self._end_session()
        if controller is not None:
            controller.shutdown()
        self._workbench.hide()
