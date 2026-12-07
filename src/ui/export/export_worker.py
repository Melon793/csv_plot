"""导出 worker：只编码已冻结图像、写同目录临时文件和校验。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, QObject, QThread, Signal, Slot
from PySide6.QtGui import QImage

from src.core.export_models import (
    CanvasSpec,
    ExportAction,
    ExportTask,
    OutputFormat,
    OutputSpec,
)
from src.core.export_png import canonicalize_png, parse_png
from src.core.export_svg import validate_svg_file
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


@dataclass(frozen=True, slots=True)
class SvgExportRequest:
    task: ExportTask
    svg_data: bytes
    canvas: CanvasSpec
    output: OutputSpec
    target_path: Path


@dataclass(frozen=True, slots=True)
class ClipboardExportRequest:
    task: ExportTask
    image: QImage
    output: OutputSpec


@dataclass(frozen=True, slots=True)
class ClipboardOutput:
    image: QImage
    png_data: bytes


def _validate_png(path: Path) -> None:
    parse_png(path.read_bytes())


class ExportWorker(QObject):
    """在独立 QThread 中编码或写入成品、校验同目录临时文件。"""

    started = Signal(object)
    # 第四个参数显式标记取消，避免控制器再靠错误字符串判断取消态。
    prepared = Signal(object, object, str, bool)
    clipboard_prepared = Signal(object, object, str, bool)

    @Slot(object)
    def run(
        self, request: PngExportRequest | SvgExportRequest | ClipboardExportRequest
    ) -> None:
        task = request.task
        pending: list[PreparedFile] = []
        emitted = False
        try:
            self._raise_if_cancelled()
            if isinstance(request, ClipboardExportRequest):
                if request.output.format != OutputFormat.PNG:
                    raise ValueError("剪贴板请求格式不正确")
                data, _validator = self._encode_png(request)
                parse_png(data)
                self._raise_if_cancelled()
                self.clipboard_prepared.emit(
                    task, ClipboardOutput(request.image, data), "", False
                )
                emitted = True
                return
            if isinstance(request, PngExportRequest):
                data, validator = self._encode_png(request)
            elif isinstance(request, SvgExportRequest):
                if request.output.format != OutputFormat.SVG:
                    raise ValueError("SVG 请求格式不正确")
                data = request.svg_data
                validator = partial(validate_svg_file, canvas=request.canvas)
            else:
                raise ValueError("不支持的导出请求")
            self._raise_if_cancelled()
            temp_path = create_temp_file(request.target_path)
            pending.append(
                PreparedFile(
                    request.output.format,
                    request.target_path,
                    temp_path,
                    validator,
                    overwrite_existing=request.output.overwrite_existing,
                )
            )
            write_temp_bytes(temp_path, data)
            self._raise_if_cancelled()
            validator(temp_path)
            pending[-1] = replace(pending[-1], validated=True)
            self._raise_if_cancelled()
            self.prepared.emit(task, tuple(pending), "", False)
            emitted = True
        except ExportCancelled:
            self._emit_failure(task, pending, "任务已取消", cancelled=True)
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

    @staticmethod
    def _encode_png(
        request: PngExportRequest | ClipboardExportRequest,
    ) -> tuple[bytes, Callable[[Path], None]]:
        if request.output.format != OutputFormat.PNG:
            raise ValueError("PNG 请求格式不正确")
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
        return data, _validate_png

    def _emit_failure(
        self,
        task: ExportTask,
        pending: list[PreparedFile],
        error: str,
        *,
        cancelled: bool = False,
    ) -> None:
        cleanup_errors = self._cleanup_pending(pending)
        if cleanup_errors:
            error = f"{error}；临时文件清理失败：{'；'.join(cleanup_errors)}"
        if task.output.action == ExportAction.CLIPBOARD:
            self.clipboard_prepared.emit(task, None, error, cancelled)
        else:
            self.prepared.emit(task, (), error, cancelled)

    @staticmethod
    def _cleanup_pending(pending: list[PreparedFile]) -> tuple[str, ...]:
        return cleanup_temp_best_effort(item.temp_path for item in pending)

    @staticmethod
    def _raise_if_cancelled() -> None:
        thread = QThread.currentThread()
        if thread is not None and thread.isInterruptionRequested():
            raise ExportCancelled("任务已取消")
