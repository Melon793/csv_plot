"""P0-A 最小导出会话：快照刷新、任务代号与关闭/取消失效。"""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QMimeData,
    QObject,
    QThread,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtWidgets import QApplication
from shiboken6 import isValid

from src.core.config import widget_alive
from src.core.export_math import plot_frames_for_layout
from src.core.export_models import (
    CanvasSpec,
    CaptureReason,
    ClipboardCommitResult,
    CommitStatus,
    ExportAction,
    ExportScope,
    ExportSnapshot,
    ExportTask,
    FileCommitResult,
    OutputFormat,
    OutputSpec,
    normalize_export_view_ranges,
)
from src.ui.export.export_worker import (
    ClipboardExportRequest,
    ClipboardOutput,
    ExportWorker,
    PngExportRequest,
    SvgExportRequest,
    set_worker_cancel_event,
)
from src.ui.export.file_commit import cleanup_temp_best_effort, commit_prepared_many
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene
from src.ui.export.snapshot_service import SnapshotCaptureError, SnapshotService


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ActiveTask:
    task: ExportTask
    # 绘制阶段先占任务号但不创建线程；图像冻结后才启动 worker。
    lifetime: _TaskLifetime | None = None


def _require_gui_thread(action: str) -> None:
    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        raise RuntimeError(f"{action}必须在 GUI 线程执行")


def flush_axis_width_for_capture(page) -> bool:
    """捕获前落定页级挂起的轴宽同步（测试假页/已销毁页安全跳过）。

    轴宽在导出语义指纹内：捕获后迟到落定会被变更中心误判成「源已变更」，
    所以真正读快照之前先让页把宽度收敛。这里只调用页自己的 flush，不直接
    操作图形项；轻量假页没有该方法时直接跳过。

    ``force=True`` 只跳过交互守卫，隐藏页的测量仍被视为不可信。返回是否
    真的改变了轴宽。
    """
    if page is None or not widget_alive(page):
        return False
    flush = getattr(page, "flush_axis_width_sync", None)
    if not callable(flush):
        return False
    try:
        return bool(flush(force=True))
    except RuntimeError:
        # 页/子图在调度与捕获之间销毁：跳过落定，让捕获路径给出明确错误。
        logger.debug("导出捕获前轴宽落定失败", exc_info=True)
        return False


class _ExportThread(QObject):
    """封装 Python 守护线程以替代 QThread，避免退出超时触发 SIGABRT。

    PySide6 在进程收尾（Py_FinalizeEx）时仍会析构运行中的 QThread（即便
    setParent(None) 或保活引用也无法避免 ``QThread: Destroyed while thread
    is still running`` + SIGABRT）。守护线程在超时放弃等待后随进程自然退出。
    """

    finished = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._interrupted = threading.Event()
        self._py_thread: threading.Thread | None = None
        self._running = False

    def requestInterruption(self) -> None:  # noqa: N802 - 兼容旧 QThread 接口
        self._interrupted.set()

    def isInterruptionRequested(self) -> bool:  # noqa: N802 - 兼容旧 QThread 接口
        return self._interrupted.is_set()

    def isRunning(self) -> bool:  # noqa: N802 - 兼容旧 QThread 接口
        return bool(
            self._running
            or (self._py_thread is not None and self._py_thread.is_alive())
        )

    def quit(self) -> None:
        # 守护线程执行完单次 run() 即自然退出，无事件循环需停止。
        return

    def wait(self, msecs: int = -1) -> bool:
        py_thread = self._py_thread
        if py_thread is None:
            return True
        timeout = None if msecs < 0 else msecs / 1000.0
        py_thread.join(timeout=timeout)
        return not py_thread.is_alive()

    def mark_finished(self) -> None:
        self._running = False

    def start_worker(
        self,
        worker: ExportWorker,
        request: PngExportRequest | SvgExportRequest | ClipboardExportRequest,
    ) -> None:
        self._running = True
        self._py_thread = threading.Thread(
            target=self._run_worker,
            args=(worker, request),
            name="export-worker",
            daemon=True,
        )
        self._py_thread.start()

    def _run_worker(
        self,
        worker: ExportWorker,
        request: PngExportRequest | SvgExportRequest | ClipboardExportRequest,
    ) -> None:
        set_worker_cancel_event(self._interrupted)
        try:
            worker.run(request)
        finally:
            set_worker_cancel_event(None)
            if isValid(self):
                try:
                    self.finished.emit()
                except RuntimeError:
                    # 应用退出期间对象已析构：安静结束守护线程。
                    pass


class _TaskLifetime(QObject):
    """应用级线程所有者，控制器提前销毁时仍能取消并清理迟到结果。"""

    def __init__(self, controller: ExportController) -> None:
        super().__init__(QApplication.instance())
        self.controller_ref = weakref.ref(controller)
        self.thread = _ExportThread(self)
        self.worker = ExportWorker(self)
        controller.destroyed.connect(self.abandon)
        self.worker.prepared.connect(
            self._forward_prepared,
            Qt.ConnectionType.QueuedConnection,
        )
        self.worker.clipboard_prepared.connect(
            self._forward_clipboard_prepared,
            Qt.ConnectionType.QueuedConnection,
        )
        self.thread.finished.connect(
            self._on_thread_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        QApplication.instance().aboutToQuit.connect(self.stop)

    @Slot()
    def _on_thread_finished(self) -> None:
        self.thread.mark_finished()
        self.worker.deleteLater()
        self.thread.deleteLater()
        self.deleteLater()

    def start(
        self, request: PngExportRequest | SvgExportRequest | ClipboardExportRequest
    ) -> None:
        self.thread.start_worker(self.worker, request)

    @Slot()
    def abandon(self) -> None:
        """控制器销毁：放弃提交权并请求 worker 协作取消。"""

        self.controller_ref = None
        self.thread.requestInterruption()

    @Slot(object, object, str, bool)
    def _forward_prepared(
        self, task: ExportTask, files: tuple, error: str, cancelled: bool
    ) -> None:
        controller_ref = self.controller_ref
        controller = controller_ref() if controller_ref is not None else None
        if controller is None:
            cleanup_errors = cleanup_temp_best_effort(
                prepared.temp_path for prepared in files
            )
            if cleanup_errors:
                logger.warning("导出临时文件清理失败：%s", "；".join(cleanup_errors))
            self.thread.quit()
            return
        controller._on_worker_prepared(task, files, error, cancelled)

    @Slot(object, object, str, bool)
    def _forward_clipboard_prepared(
        self,
        task: ExportTask,
        output: ClipboardOutput | None,
        error: str,
        cancelled: bool,
    ) -> None:
        controller_ref = self.controller_ref
        controller = controller_ref() if controller_ref is not None else None
        if controller is None:
            self.thread.quit()
            return
        controller._on_clipboard_prepared(task, output, error, cancelled)

    @Slot()
    def stop(self) -> None:
        """应用退出或显式停止：先取消，再等待并清理已排队 prepared。"""

        self.controller_ref = None
        self.thread.requestInterruption()
        self.thread.quit()
        # 有界等待：worker 只在步骤间检查 requestInterruption，fsync / SVG
        # 校验 / PNG 重编码不可中断；文件系统卡住时无超时等待会让 GUI 线程
        # 无限期挂死，用户只能强杀。超时后放弃等待——_forward_prepared 的
        # controller 为 None 分支会清理迟到的临时文件。
        if not self.thread.wait(2000):
            logger.warning("导出工作线程未在 2 秒内退出，放弃等待")
        # 只投递给本生命周期，避免 processEvents 执行其他延迟任务。
        QCoreApplication.sendPostedEvents(self, QEvent.Type.MetaCall)


class ExportController(QObject):
    """持有快照与弱源引用；worker 结果只在 GUI 线程校验和提交。"""

    task_started = Signal(object)
    task_finished = Signal(object)
    task_cleaned = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._source_ref: weakref.ReferenceType | None = None
        self._page_ref: weakref.ReferenceType | None = None
        self._snapshot: ExportSnapshot | None = None
        self._generation = 0
        self._active: _ActiveTask | None = None
        self._lifetimes: list[_TaskLifetime] = []
        self._lifetimes_by_task: dict[str, _TaskLifetime] = {}
        self._capturing = False
        self._committing = False
        self._commit_invalidation_reason: str | None = None
        self._closed = False

    @property
    def snapshot(self) -> ExportSnapshot | None:
        return self._snapshot

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def busy(self) -> bool:
        return self._active is not None or self._committing

    @property
    def source_available(self) -> bool:
        source = self._source_ref() if self._source_ref is not None else None
        if widget_alive(source):
            return True
        if self._snapshot is not None and self._snapshot.scope == (
            ExportScope.VISIBLE_PAGE
        ):
            return self.page_alive()
        return False

    def page(self):
        return self._page_ref() if self._page_ref is not None else None

    def page_alive(self) -> bool:
        return self._page_alive(self.page())

    @staticmethod
    def _page_alive(page) -> bool:
        if page is None or getattr(page, "disposed", False):
            return False
        return widget_alive(getattr(page, "widget", None))

    def is_task_active(self, task: ExportTask) -> bool:
        return self._is_current(task)

    def capture(
        self,
        source,
        *,
        capture_reason: CaptureReason = CaptureReason.OPENED,
        scope: ExportScope = ExportScope.CURRENT_PLOT,
        page=None,
        before_commit=None,
    ) -> ExportSnapshot:
        """捕获新快照；刷新先作废旧任务，捕获失败则保留旧快照。"""

        _require_gui_thread("导出会话捕获")
        if self._closed:
            raise SnapshotCaptureError("导出会话已关闭")
        if self._capturing:
            raise SnapshotCaptureError("正在刷新导出快照")
        if source is not None and widget_alive(source):
            self._source_ref = weakref.ref(source)
        self._capturing = True
        try:
            self._generation += 1
            generation = self._generation
            # task_finished 的监听槽可能重入；_capturing 会阻止此时启动新任务。
            self._invalidate_active("快照已刷新")
            if self._closed:
                raise SnapshotCaptureError("导出会话已关闭")
            revision = self._snapshot.revision + 1 if self._snapshot is not None else 1
            if scope == ExportScope.CURRENT_PLOT:
                if source is None or not widget_alive(source):
                    raise SnapshotCaptureError("源子图已不可用")
                _pw = getattr(source, "plot_widget", source)
                flush_axis_width_for_capture(getattr(_pw, "page", None))
                snapshot = SnapshotService.capture_single(
                    source,
                    revision=revision,
                    capture_reason=capture_reason,
                )
                # 捕获成功后才丢弃页引用：失败时旧快照（可能仍是整页范围）
                # 仍需要原页引用才能刷新。
                self._page_ref = None
            elif scope == ExportScope.VISIBLE_PAGE:
                if page is None and source is not None:
                    pw = getattr(source, "plot_widget", source)
                    page = getattr(pw, "page", None)
                if page is None:
                    raise SnapshotCaptureError("无法确定子图所属页面")
                if not self._page_alive(page):
                    raise SnapshotCaptureError("当前页已关闭")
                if not getattr(page, "visible_containers", lambda: [])():
                    raise SnapshotCaptureError("当前页没有可见子图")
                self._page_ref = weakref.ref(page)
                flush_axis_width_for_capture(page)
                snapshot = SnapshotService.capture_page(
                    page,
                    revision=revision,
                    capture_reason=capture_reason,
                )
            else:
                raise ValueError("不支持的导出范围")
            if before_commit is not None and not before_commit(snapshot):
                raise SnapshotCaptureError("已取消刷新；旧快照与标注保留")
            if self._closed or self._generation != generation:
                raise SnapshotCaptureError("快照刷新已取消")
            self._snapshot = snapshot
            return snapshot
        except SnapshotCaptureError:
            raise
        except Exception as exc:
            # 非预期异常（如快照 DTO 校验失败）统一收口为可展示的捕获错误，
            # 避免逃逸出 Qt 槽后表现为“点击无反应”且会话半初始化。
            raise SnapshotCaptureError(f"导出快照捕获失败：{exc}") from exc
        finally:
            self._capturing = False

    def refresh(self, *, page=None, before_commit=None) -> ExportSnapshot:
        """重新捕获当前源；整页关闭后才禁止刷新。"""

        _require_gui_thread("导出快照刷新")
        if self._closed:
            raise SnapshotCaptureError("导出会话已关闭")
        if self._capturing:
            raise SnapshotCaptureError("正在刷新导出快照")
        source = self._source_ref() if self._source_ref is not None else None
        scope = (
            self._snapshot.scope
            if self._snapshot is not None
            else ExportScope.CURRENT_PLOT
        )
        if scope == ExportScope.VISIBLE_PAGE:
            page = page if page is not None else self.page()
            if page is None and widget_alive(source):
                # 旧页引用可能因一次失败的切范围捕获而丢失；只要源仍存活，
                # 就从源子图所属页恢复，避免刷新永久失效。
                pw = getattr(source, "plot_widget", source)
                page = getattr(pw, "page", None)
            if not self._page_alive(page):
                raise SnapshotCaptureError("当前页已关闭，无法刷新；旧快照仍可导出")
            return self.capture(
                source if widget_alive(source) else None,
                capture_reason=CaptureReason.MANUAL_REFRESH,
                scope=scope,
                page=page,
                before_commit=before_commit,
            )
        if not widget_alive(source):
            raise SnapshotCaptureError("源子图已不可用，无法刷新；旧快照仍可导出")
        return self.capture(
            source,
            capture_reason=CaptureReason.MANUAL_REFRESH,
            scope=scope,
            before_commit=before_commit,
        )

    def start_export(
        self,
        canvas: CanvasSpec,
        output: OutputSpec,
        *,
        view_ranges: Mapping[str, tuple[float, float, float, float]] | None = None,
    ) -> ExportTask:
        """GUI 绘制后启动 worker；只允许一个当前任务，retired 任务仍会清理。"""

        _require_gui_thread("导出任务启动")
        if self._closed:
            raise RuntimeError("导出会话已关闭")
        if self._capturing:
            raise RuntimeError("正在刷新导出快照，请稍后再导出")
        if self._committing:
            raise RuntimeError("正在提交导出结果，请稍后再导出")
        if self._snapshot is None:
            raise RuntimeError("尚未捕获导出快照")
        if self._active is not None:
            raise RuntimeError("已有导出任务正在进行")
        if output.action == ExportAction.CLIPBOARD:
            if output.format != OutputFormat.PNG or output.target_path is not None:
                raise ValueError("剪贴板只支持无目标路径的 PNG 输出")
        elif output.action == ExportAction.FILE:
            if output.format not in {OutputFormat.PNG, OutputFormat.SVG}:
                raise ValueError("当前只支持 PNG 或 SVG 文件导出")
            if output.target_path is None:
                raise ValueError("文件导出必须指定目标路径")
        else:
            raise ValueError("不支持的导出动作")

        normalized_ranges = normalize_export_view_ranges(
            tuple(plot.plot_id for plot in self._snapshot.plots), view_ranges
        )
        task = ExportTask(
            task_id=uuid4().hex,
            generation=self._generation,
            snapshot_id=self._snapshot.snapshot_id,
            canvas=canvas,
            output=output,
            view_ranges=normalized_ranges,
        )
        # 先占任务号，场景布局和分带绘制期间的取消/刷新/关窗才能立即作废任务。
        self._active = _ActiveTask(task)
        controller_ref = weakref.ref(self)

        def is_current() -> bool:
            controller = controller_ref()
            return widget_alive(controller) and controller._is_current(task)

        lifetime: _TaskLifetime | None = None
        try:
            self.task_started.emit(task)
            if not is_current():
                return task
            scene = SnapshotScene(
                self._snapshot,
                canvas,
                include_elements=output.include_elements,
                hidden_cursors=output.hidden_cursors,
                hidden_regions=output.hidden_regions,
                view_ranges=view_ranges,
                plot_frames=plot_frames_for_layout(
                    self._snapshot.layout, canvas.plot_frame
                ),
            )
            painter = CanvasPainter(scene, canvas, output)
            try:
                if output.format == OutputFormat.SVG:
                    svg_data = painter.render_svg_bytes(is_current=is_current)
                    request = (
                        SvgExportRequest(
                            task, svg_data, canvas, output, Path(output.target_path)
                        )
                        if svg_data is not None and is_current()
                        else None
                    )
                else:
                    image = painter.render_png_image(is_current=is_current)
                    if image is not None and is_current():
                        if output.action == ExportAction.CLIPBOARD:
                            request = ClipboardExportRequest(task, image, output)
                        else:
                            request = PngExportRequest(
                                task, image, output, Path(output.target_path)
                            )
                    else:
                        request = None
            finally:
                # 规避 Windows 上已复现的快照场景与 worker 并发析构 abort。
                scene.dispose()
            if request is None:
                # 渲染未产出图像（如 QImage 分配失败）：必须释放任务占位并
                # 通知 UI，否则工作台会一直停在忙碌态。
                if is_current():
                    self._invalidate_active("渲染未产出图像")
                return task
            if not is_current():
                return task

            lifetime = _TaskLifetime(self)
            active = self._active
            if active is None or active.task.task_id != task.task_id:
                lifetime.deleteLater()
                return task
            active.lifetime = lifetime
            self._lifetimes.append(lifetime)
            self._lifetimes_by_task[task.task_id] = lifetime
            lifetime.start(request)
            return task
        except BaseException as exc:
            failed_current = False
            if widget_alive(self):
                active = self._active
                if active is not None and active.task.task_id == task.task_id:
                    failed_current = True
                    self._active = None
            if lifetime is not None:
                self._lifetimes_by_task.pop(task.task_id, None)
                if lifetime in self._lifetimes:
                    self._lifetimes.remove(lifetime)
                lifetime.stop()
            if failed_current and widget_alive(self):
                error = f"{exc.__class__.__name__}: {exc}"
                if task.output.action == ExportAction.CLIPBOARD:
                    result = ClipboardCommitResult(
                        task.output.format, CommitStatus.FAILED, error
                    )
                else:
                    result = FileCommitResult(
                        task.output.format,
                        Path(task.output.target_path),
                        CommitStatus.FAILED,
                        error,
                    )
                self.task_finished.emit((result,))
            if not isinstance(exc, Exception):
                raise
            return task

    def cancel(self) -> None:
        """立即作废当前任务；迟到的临时文件仍由回调清理。"""

        _require_gui_thread("导出任务取消")
        self._generation += 1
        self._invalidate_active("任务已取消")

    def close(self) -> None:
        """关闭会话并取消在途任务，不等待 worker，也不修改主窗口尺寸。"""

        _require_gui_thread("导出会话关闭")
        if self._closed:
            return
        self._closed = True
        self._generation += 1
        self._invalidate_active("导出会话已关闭")

    def shutdown(self) -> None:
        """应用退出时停止并等待 worker；正常关窗使用非阻塞 close()。"""

        _require_gui_thread("导出会话停止")
        self.close()
        for lifetime in tuple(self._lifetimes):
            lifetime.stop()
        self._lifetimes.clear()
        self._lifetimes_by_task.clear()

    def _is_current(self, task: ExportTask) -> bool:
        active = self._active
        snapshot = self._snapshot
        return (
            not self._closed
            and not self._capturing
            and active is not None
            and snapshot is not None
            and active.task.task_id == task.task_id
            and active.task.generation == task.generation
            and active.task.snapshot_id == task.snapshot_id == snapshot.snapshot_id
            and self._generation == task.generation
        )

    def _invalidate_active(self, reason: str) -> None:
        active = self._active
        if active is None:
            return
        if active.lifetime is not None:
            active.lifetime.thread.requestInterruption()
        if self._committing:
            self._commit_invalidation_reason = reason
            return
        self._active = None
        self.task_finished.emit((self._cancelled_result(active.task, reason),))

    @staticmethod
    def _cancelled_result(
        task: ExportTask, reason: str
    ) -> FileCommitResult | ClipboardCommitResult:
        if task.output.action == ExportAction.CLIPBOARD:
            return ClipboardCommitResult(
                task.output.format, CommitStatus.CANCELLED, reason
            )
        return FileCommitResult(
            task.output.format,
            Path(task.output.target_path),
            CommitStatus.CANCELLED,
            reason,
        )

    def _on_worker_prepared(
        self, task: ExportTask, files: tuple, error: str, cancelled: bool
    ) -> None:
        # 生命周期把 Qt 信号排队到 GUI；即使会话已关闭，也必须清理迟到临时文件。
        _require_gui_thread("导出任务结果处理")
        lifetime = self._lifetimes_by_task.pop(task.task_id, None)
        stale = not self._is_current(task)
        try:
            if stale:
                return
            if error:
                results = (
                    FileCommitResult(
                        task.output.format,
                        Path(task.output.target_path),
                        CommitStatus.CANCELLED if cancelled else CommitStatus.FAILED,
                        error,
                    ),
                )
            else:
                results = tuple(
                    commit_prepared_many(
                        list(files),
                        is_current=lambda: self._is_current(task),
                    )
                )
            self._active = None
            self.task_finished.emit(results)
        finally:
            cleanup_errors = cleanup_temp_best_effort(
                prepared.temp_path for prepared in files
            )
            if cleanup_errors:
                logger.warning("导出临时文件清理失败：%s", "；".join(cleanup_errors))
            elif stale:
                self.task_cleaned.emit(task)
            if lifetime in self._lifetimes:
                self._lifetimes.remove(lifetime)
            if lifetime is not None:
                lifetime.thread.quit()

    def _on_clipboard_prepared(
        self,
        task: ExportTask,
        output: ClipboardOutput | None,
        error: str,
        cancelled: bool,
    ) -> None:
        _require_gui_thread("剪贴板结果处理")
        lifetime = self._lifetimes_by_task.pop(task.task_id, None)
        stale = not self._is_current(task)
        try:
            if stale:
                self.task_cleaned.emit(task)
                return
            if error:
                result = ClipboardCommitResult(
                    task.output.format,
                    CommitStatus.CANCELLED if cancelled else CommitStatus.FAILED,
                    error,
                )
            else:
                commit_error = ""
                self._committing = True
                self._commit_invalidation_reason = None
                try:
                    mime = QMimeData()
                    mime.setImageData(output.image)
                    mime.setData("image/png", output.png_data)
                    QApplication.instance().clipboard().setMimeData(mime)
                except Exception as exc:
                    commit_error = f"{exc.__class__.__name__}: {exc}"
                finally:
                    self._committing = False
                if not self._is_current(task):
                    result = ClipboardCommitResult(
                        task.output.format,
                        CommitStatus.CANCELLED,
                        self._commit_invalidation_reason or "任务已取消",
                    )
                elif commit_error:
                    result = ClipboardCommitResult(
                        task.output.format,
                        CommitStatus.FAILED,
                        commit_error,
                    )
                else:
                    result = ClipboardCommitResult(
                        task.output.format, CommitStatus.COMMITTED
                    )
            self._active = None
            self.task_finished.emit((result,))
        finally:
            if lifetime in self._lifetimes:
                self._lifetimes.remove(lifetime)
            if lifetime is not None:
                lifetime.thread.quit()
