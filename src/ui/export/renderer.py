"""预览、PNG 与后续矢量输出共用的场景绘制器。"""

from __future__ import annotations

from PySide6.QtCore import QRectF, QThread, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from src.core.export_math import estimate_raster
from src.core.export_models import BackgroundMode, CanvasSpec, OutputSpec
from src.ui.export.snapshot_scene import SnapshotScene


def _require_gui_thread(action: str) -> None:
    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        raise RuntimeError(f"{action}必须在 GUI 线程执行")


def canvas_background_color(canvas: CanvasSpec, background: BackgroundMode) -> QColor | None:
    """预览与成品共用的背景映射；透明返回 None，由设备保留 alpha。"""

    if background == BackgroundMode.TRANSPARENT:
        return None
    if background == BackgroundMode.WHITE:
        return QColor("#FFFFFF")
    return QColor(canvas.background_color)


class CanvasPainter:
    """把同一个快照场景绘制到任意 Qt 绘图设备。"""

    def __init__(
        self,
        scene: SnapshotScene,
        canvas: CanvasSpec,
        output: OutputSpec,
    ) -> None:
        if scene.include_elements != frozenset(output.include_elements):
            raise ValueError("快照场景包含元素必须与输出规格一致")
        self.scene = scene
        self.canvas = canvas
        self.output = output

    @property
    def source_rect(self) -> QRectF:
        return QRectF(
            0.0, 0.0, self.canvas.size.width_mm, self.canvas.size.height_mm
        )

    def paint(self, painter: QPainter, scale_x: float, scale_y: float | None = None) -> None:
        """先填背景，再按画布物理尺寸绘制；调用方负责恢复 painter 状态。"""

        _require_gui_thread("导出场景绘制")
        if scale_y is None:
            scale_y = scale_x
        self.scene.prepare_device(scale_x, scale_y)
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            color = self._background_color()
            painter.scale(scale_x, scale_y)
            if color is not None:
                painter.fillRect(self.source_rect, color)
            self.scene.render(painter, self.source_rect, self.source_rect)
        finally:
            painter.restore()

    def _background_color(self) -> QColor | None:
        return canvas_background_color(self.canvas, self.output.background)

    def render_png_image(self) -> QImage:
        _require_gui_thread("PNG 图像渲染")
        estimate = estimate_raster(self.canvas.size, self.output.dpi, self.output.budget)
        if not estimate.within_budget:
            raise ValueError(
                f"输出像素数 {estimate.pixels} 超过预算 {self.output.budget.pixel_limit}"
            )
        image = QImage(
            estimate.width_px,
            estimate.height_px,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            self.paint(
                painter,
                estimate.width_px / self.canvas.size.width_mm,
                estimate.height_px / self.canvas.size.height_mm,
            )
        finally:
            painter.end()
        return image.convertToFormat(QImage.Format.Format_ARGB32)

    def render_preview_image(self, width_px: int, height_px: int) -> QImage:
        """生成预览图像；棋盘格等 UI 覆盖层不属于此成品层。"""

        _require_gui_thread("预览图像渲染")
        if width_px < 1 or height_px < 1:
            raise ValueError("预览尺寸必须为正")
        image = QImage(width_px, height_px, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        scale_x = width_px / self.canvas.size.width_mm
        scale_y = height_px / self.canvas.size.height_mm
        scale = min(scale_x, scale_y)
        offset_x = (width_px - self.canvas.size.width_mm * scale) / 2.0
        offset_y = (height_px - self.canvas.size.height_mm * scale) / 2.0
        painter = QPainter(image)
        try:
            painter.translate(offset_x, offset_y)
            self.paint(painter, scale)
        finally:
            painter.end()
        return image
