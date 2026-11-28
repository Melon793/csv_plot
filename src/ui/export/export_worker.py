"""导出 worker：只编码已冻结图像、写同目录临时文件和校验。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QObject, QThread, Signal, Slot
from PySide6.QtGui import QImage

from src.core.export_models import ExportTask, OutputFormat, OutputSpec
from src.core.export_png import canonicalize_png, parse_png
from src.ui.export.file_commit import (
    PreparedFile,
    cleanup_temp_best_effort,
    create_temp_file,
    write_temp_bytes,
)


class ExportCancelled(RuntimeError):
    """worker 在编码、写盘或校验前观察到取消。"""


@dataclass(frozen=True, slots=True)
class PngExportRequest:
    """GUI 绘制完成后交给 worker 的只读请求，不包含任何 QGraphicsItem。"""

    task: ExportTask
    image: QImage
    output: OutputSpec
    target_path: Path


def _validate_png(path: Path) -> None:
    parse_png(path.read_bytes())


class ExportWorker(QObject):
    """在独立 QThread 中完成 PNG 编码和临时文件准备。"""

    started = Signal(object)
    prepared = Signal(object, object, str)

    @Slot(object)
    def run(self, request: PngExportRequest) -> None:
        task = request.task
        pending: list[PreparedFile] = []
        emitted = False
        try:
            self._raise_if_cancelled()
            if request.output.format != OutputFormat.PNG:
                raise ValueError("当前 worker 只支持 PNG")
            buffer = QBuffer()
            if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
                raise RuntimeError("无法创建 PNG 编码缓冲区")
            try:
                if not request.image.save(buffer, "PNG"):
                    raise RuntimeError("PNG 编码失败")
            finally:
                buffer.close()

            data = canonicalize_png(
                bytes(buffer.data()),
                expected_width=request.image.width(),
                expected_height=request.image.height(),
                dpi=request.output.dpi,
            )
            self._raise_if_cancelled()
            temp_path = create_temp_file(request.target_path)
            pending.append(
                PreparedFile(
                    request.output.format,
                    request.target_path,
                    temp_path,
                    _validate_png,
                    request.output.overwrite_existing,
                )
            )
            write_temp_bytes(temp_path, data)
            self._raise_if_cancelled()
            _validate_png(temp_path)
            self._raise_if_cancelled()
            self.prepared.emit(task, tuple(pending), "")
            emitted = True
        except ExportCancelled:
            self._emit_failure(task, pending, "任务已取消")
            emitted = True
        except Exception as exc:
            self._emit_failure(task, pending, f"{exc.__class__.__name__}: {exc}")
            emitted = True
        except BaseException as exc:
            # KeyboardInterrupt/SystemExit 等也必须结束任务，避免 busy 与线程泄漏。
            self._emit_failure(
                task,
                pending,
                f"{exc.__class__.__name__}: 导出任务异常终止",
            )
            emitted = True
        finally:
            # 成功时临时文件所有权移交给 GUI；BaseException 也必须清理。
            if not emitted:
                self._cleanup_pending(pending)

    def _emit_failure(
        self,
        task: ExportTask,
        pending: list[PreparedFile],
        error: str,
    ) -> None:
        cleanup_errors = self._cleanup_pending(pending)
        if cleanup_errors:
            error = f"{error}；临时文件清理失败：{'；'.join(cleanup_errors)}"
        self.prepared.emit(task, (), error)

    @staticmethod
    def _cleanup_pending(pending: list[PreparedFile]) -> tuple[str, ...]:
        return cleanup_temp_best_effort(item.temp_path for item in pending)

    @staticmethod
    def _raise_if_cancelled() -> None:
        thread = QThread.currentThread()
        if thread is not None and thread.isInterruptionRequested():
            raise ExportCancelled("任务已取消")
