"""当前页快速复制：按工作台保存的偏好生成 PNG 并写入剪贴板。

独立于 ExportWorkbenchService，避免一次快捷键就创建隐藏的工作台窗口。
只创建 ExportController，完成或失败后立即释放。
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from src.core.export_canvas import canvas_spec_from_preferences
from src.core.export_math import estimate_raster
from src.core.export_models import (
    CommitStatus,
    ExportAction,
    ExportScope,
    OutputFormat,
    OutputSpec,
)
from src.core.export_settings import parse_export_preferences
from src.core.settings import AppSettings, ConfigKey
from src.ui.export.canvas_panel import BACKGROUND_LABELS
from src.ui.export.export_controller import ExportController
from src.ui.export.snapshot_service import SnapshotCaptureError


def _background_text(mode) -> str:
    """把背景枚举转成回执文案；THEME 的标签本身已含「背景」。"""

    label = BACKGROUND_LABELS.get(mode, "")
    return label if label.endswith("背景") else f"{label}背景"


class QuickPageCopy(QObject):
    """一次性的当前页 PNG 复制通道，不打开工作台、不落盘。"""

    started = Signal(str)
    finished = Signal(bool, str, bool)  # 成功、文案、是否用户取消

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._controller: ExportController | None = None
        self._estimate = None
        self._preferences = None
        self._used_defaults = False
        self._started_for_task = False

    @property
    def busy(self) -> bool:
        return self._controller is not None

    def start(self, source) -> bool:
        """启动一次复制；已有任务在途时返回 False。"""

        if self._controller is not None:
            return False

        raw = AppSettings().get_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, "")
        preferences = parse_export_preferences(raw)
        used_defaults = not raw

        controller = ExportController(self)
        controller.task_started.connect(self._on_task_started)
        controller.task_finished.connect(self._on_finished)
        self._controller = controller

        try:
            snapshot = controller.capture(source, scope=ExportScope.VISIBLE_PAGE)
        except (SnapshotCaptureError, RuntimeError) as exc:
            self._dispose_controller()
            self.finished.emit(False, f"复制失败：{exc}", False)
            return True

        canvas = canvas_spec_from_preferences(snapshot, preferences)
        estimate = estimate_raster(
            canvas.size,
            preferences.dpi,
            preferences.budget,
        )
        if not estimate.within_budget:
            self._dispose_controller()
            self.finished.emit(
                False,
                "复制失败：当前画布与 DPI 超出像素预算，"
                "请在导出工作台降低 DPI 或画布尺寸",
                False,
            )
            return True

        output = OutputSpec(
            OutputFormat.PNG,  # 剪贴板固定位图，忽略偏好里的 SVG
            ExportAction.CLIPBOARD,
            dpi=preferences.dpi,
            background=preferences.background,
            include_elements=preferences.include_elements,
            budget=preferences.budget,
        )

        # start_export 可能同步失败并在返回前触发 task_finished，
        # 回执字段必须先就位。
        self._estimate = estimate
        self._preferences = preferences
        self._used_defaults = used_defaults
        self._started_for_task = False
        try:
            controller.start_export(canvas, output)
        except (RuntimeError, ValueError) as exc:
            self._dispose_controller()
            self.finished.emit(False, f"复制失败：{exc}", False)
        return True

    def cancel(self) -> None:
        controller = self._controller
        if controller is not None:
            controller.cancel()

    def shutdown(self) -> None:
        """关窗/退出：先断开信号再等待 worker，避免关闭期播报。"""

        controller = self._controller
        self._controller = None
        if controller is None:
            return
        self._disconnect(controller)
        controller.shutdown()
        controller.deleteLater()

    def _on_task_started(self, _task) -> None:
        if self._controller is None or self._started_for_task:
            return
        self._started_for_task = True
        dpi = self._preferences.dpi if self._preferences is not None else 0.0
        self.started.emit(
            f"正在按上次导出参数生成当前页 PNG（{dpi:g} DPI）…"
        )

    def _on_finished(self, results) -> None:
        result = results[0] if results else None
        estimate = self._estimate
        preferences = self._preferences
        used_defaults = self._used_defaults
        self._dispose_controller()

        if result is None or preferences is None or estimate is None:
            self.finished.emit(False, "复制失败：没有返回结果", False)
            return
        if result.status == CommitStatus.COMMITTED:
            message = (
                f"已复制当前页 PNG（{preferences.dpi:g} DPI · "
                f"{estimate.width_px}×{estimate.height_px} · "
                f"{_background_text(preferences.background)}）到剪贴板"
            )
            if used_defaults:
                message += "；使用默认参数，可在导出工作台调整"
            self.finished.emit(True, message, False)
        elif result.status == CommitStatus.CANCELLED:
            self.finished.emit(False, "复制已取消", True)
        else:
            self.finished.emit(False, f"复制失败：{result.error}", False)

    def _dispose_controller(self) -> None:
        controller = self._controller
        self._controller = None
        if controller is None:
            return
        self._disconnect(controller)
        controller.close()
        controller.deleteLater()

    def _disconnect(self, controller: ExportController) -> None:
        for signal, slot in (
            (controller.task_started, self._on_task_started),
            (controller.task_finished, self._on_finished),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
