"""预览、PNG 与后续矢量输出共用的场景绘制器。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import (
    QBuffer,
    QCoreApplication,
    QIODevice,
    QRectF,
    QSize,
    QThread,
    Qt,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPicture
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QApplication

from src.core.export_math import dpi_to_pixels_per_meter, estimate_raster
from src.core.export_models import BackgroundMode, CanvasSpec, OutputSpec
from src.core.export_svg import normalize_svg_root, parse_svg
from src.ui.export.snapshot_scene import SnapshotScene


PNG_RENDER_TILE_PX = 512
PNG_RENDER_TILE_PIXELS = 1_000_000
PNG_RENDER_OVERLAP_PX = 2


def _require_gui_thread(action: str) -> None:
    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        raise RuntimeError(f"{action}必须在 GUI 线程执行")


def canvas_background_color(
    canvas: CanvasSpec, background: BackgroundMode
) -> QColor | None:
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
        if scene.hidden_cursors != frozenset(output.hidden_cursors):
            raise ValueError("快照场景游标显隐必须与输出规格一致")
        if scene.hidden_regions != frozenset(output.hidden_regions):
            raise ValueError("快照场景区域显隐必须与输出规格一致")
        self.scene = scene
        self.canvas = canvas
        self.output = output

    @property
    def source_rect(self) -> QRectF:
        return QRectF(0.0, 0.0, self.canvas.size.width_mm, self.canvas.size.height_mm)

    def paint(
        self,
        painter: QPainter,
        scale_x: float,
        scale_y: float | None = None,
        *,
        vector_device: bool = False,
    ) -> None:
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
            render = self.scene.render_vector if vector_device else self.scene.render
            render(painter, self.source_rect, self.source_rect)
        finally:
            painter.restore()

    def _background_color(self) -> QColor | None:
        return canvas_background_color(self.canvas, self.output.background)

    def render_png_image(
        self,
        *,
        is_current: Callable[[], bool] | None = None,
    ) -> QImage | None:
        """绘制 PNG 图像；协作模式按设备像素分带并让出 GUI 事件循环。"""

        _require_gui_thread("PNG 图像渲染")
        estimate = estimate_raster(
            self.canvas.size, self.output.dpi, self.output.budget
        )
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
        scale_x = estimate.width_px / self.canvas.size.width_mm
        scale_y = estimate.height_px / self.canvas.size.height_mm
        self.scene.prepare_device(scale_x, scale_y)
        if is_current is None:
            painter = QPainter(image)
            try:
                self.paint(painter, scale_x, scale_y)
            finally:
                painter.end()
        else:
            self._paint_cooperative(image, scale_x, scale_y, is_current)
            if image.isNull() or not is_current():
                return None
        image = image.convertToFormat(QImage.Format.Format_ARGB32)
        pixels_per_meter = dpi_to_pixels_per_meter(self.output.dpi)
        image.setDotsPerMeterX(pixels_per_meter)
        image.setDotsPerMeterY(pixels_per_meter)
        return image

    def _paint_cooperative(
        self,
        image: QImage,
        scale_x: float,
        scale_y: float,
        is_current: Callable[[], bool],
    ) -> None:
        """按设备像素分带；目标矩形保留全局坐标，避免虚线相位随带平移。"""

        width, height = image.width(), image.height()
        strip_height = max(1, min(PNG_RENDER_TILE_PX, PNG_RENDER_TILE_PIXELS // width))
        color = self._background_color()
        source_width = self.canvas.size.width_mm
        units = self.scene.cooperative_units()
        foreground_roots = tuple(
            self.scene.cooperative_foreground_roots(unit) for unit in units
        )
        # 先在完整设备坐标中录制每个 stacking unit 的前景。顶层 PlotItem
        # 子树之间必须保持原生 BSP 顺序，不能把所有子图标题统一提到最后。
        # 窄 clip 下重新生成 AxisItem 的 QPicture 会改变边缘抗锯齿，因此
        # 每棵子图只录制一次；QPicture 不保存曲线，内存不随输出尺寸增长。
        foreground_pictures: list[QPicture] = []
        for roots in foreground_roots:
            picture = QPicture()
            if roots:
                picture_painter = QPainter(picture)
                try:
                    picture_painter.setRenderHint(
                        QPainter.RenderHint.Antialiasing, True
                    )
                    picture_painter.setRenderHint(
                        QPainter.RenderHint.TextAntialiasing, True
                    )
                    picture_painter.scale(scale_x, scale_y)
                    self.scene.render_foreground(
                        picture_painter,
                        self.source_rect,
                        self.source_rect,
                        roots,
                    )
                finally:
                    picture_painter.end()
            foreground_pictures.append(picture)

        # 所有带复用同一张窄设备，避免下一带先分配、上一带才释放造成
        # 瞬时两张带图。每带从透明底重建，再按 unit 顺序绘制内容与前景。
        band = QImage(
            width,
            min(height, strip_height + 2 * PNG_RENDER_OVERLAP_PX),
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        for top in range(0, height, strip_height):
            if not is_current():
                return
            core_bottom = min(top + strip_height, height)
            tile_top = max(0, top - PNG_RENDER_OVERLAP_PX)
            tile_bottom = min(height, core_bottom + PNG_RENDER_OVERLAP_PX)
            tile_height = tile_bottom - tile_top
            tile_height_mm = tile_height / scale_y
            tile_top_mm = tile_top / scale_y
            target = QRectF(0.0, tile_top_mm, source_width, tile_height_mm)

            # 内容层直接绘在完整设备上，保持既有分带抗锯齿语义；每个
            # unit 的前景再借用窄设备回放，并在下一棵子树绘制前合成回去。
            painter = QPainter(image)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                painter.scale(scale_x, scale_y)
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_Source
                )
                painter.fillRect(target, Qt.GlobalColor.transparent)
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_SourceOver
                )
                if color is not None:
                    painter.fillRect(target, color)
            finally:
                painter.end()
            for unit, roots, picture in zip(
                units, foreground_roots, foreground_pictures, strict=True
            ):
                painter = QPainter(image)
                try:
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                    painter.scale(scale_x, scale_y)
                    self.scene.render_content(painter, target, target, unit, roots)
                finally:
                    painter.end()
                if not roots:
                    continue
                # 先把当前目标带原样复制进窄设备，再在同一设备上回放
                # 前景；不经过“透明前景图再 SourceOver”的二次预乘舍入。
                band.fill(Qt.GlobalColor.transparent)
                painter = QPainter(band)
                try:
                    painter.setCompositionMode(
                        QPainter.CompositionMode.CompositionMode_Source
                    )
                    painter.drawImage(0, 0, image, 0, tile_top, width, tile_height)
                finally:
                    painter.end()
                painter = QPainter(band)
                try:
                    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                    painter.drawPicture(0.0, -tile_top, picture)
                finally:
                    painter.end()
                painter = QPainter(image)
                try:
                    painter.setCompositionMode(
                        QPainter.CompositionMode.CompositionMode_Source
                    )
                    painter.drawImage(0, tile_top, band, 0, 0, width, tile_height)
                finally:
                    painter.end()
            # 取消、刷新、关窗和延迟进度都只能在这里得到处理机会。
            QCoreApplication.processEvents()

    def render_svg_bytes(
        self, *, is_current: Callable[[], bool] | None = None
    ) -> bytes | None:
        """用同一场景与 painter 生成 SVG，并独立校验最终字节。"""

        _require_gui_thread("SVG 渲染")
        if is_current is not None and not is_current():
            return None
        logical_dpi = 96.0
        width_units = max(1, round(self.canvas.size.width_mm))
        height_units = max(1, round(self.canvas.size.height_mm))
        buffer = QBuffer()
        if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
            raise RuntimeError("无法打开 SVG 编码缓冲区")
        generator = QSvgGenerator()
        generator.setOutputDevice(buffer)
        generator.setSize(QSize(width_units, height_units))
        generator.setViewBox(self.source_rect)
        generator.setResolution(logical_dpi)
        try:
            painter = QPainter(generator)
            try:
                self.paint(painter, 1.0, vector_device=True)
            finally:
                painter.end()
        finally:
            buffer.close()
        QCoreApplication.processEvents()
        if is_current is not None and not is_current():
            return None
        normalized = normalize_svg_root(bytes(buffer.data()), self.canvas)
        parse_svg(normalized, self.canvas)
        return normalized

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
