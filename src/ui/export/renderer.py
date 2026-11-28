"""预览、PNG 与后续矢量输出共用的场景绘制器。"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QCoreApplication, QRectF, QThread, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPicture
from PySide6.QtWidgets import QApplication, QGraphicsItem

from src.core.export_math import estimate_raster
from src.core.export_models import BackgroundMode, CanvasSpec, OutputSpec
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
        self.scene = scene
        self.canvas = canvas
        self.output = output

    @property
    def source_rect(self) -> QRectF:
        return QRectF(0.0, 0.0, self.canvas.size.width_mm, self.canvas.size.height_mm)

    def paint(
        self, painter: QPainter, scale_x: float, scale_y: float | None = None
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
            self.scene.render(painter, self.source_rect, self.source_rect)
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
        return image.convertToFormat(QImage.Format.Format_ARGB32)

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
        axes = self.scene.cooperative_axes()
        visible_axes = tuple(axis for axis in axes if axis.isVisible())
        overlays = self.scene.cooperative_overlays()
        no_contents = QGraphicsItem.GraphicsItemFlag.ItemHasNoContents
        foreground_item_states = [
            (item, bool(item.flags() & no_contents))
            for item in self.scene.cooperative_foreground_items()
        ]
        # 轴/网格实际位于 ViewBox 内容之上，图例、标题和游标标签再位于
        # 轴层之上。先在完整设备坐标中录制这三层，再平移到各带回放；
        # 窄 clip 下重新生成 AxisItem 的 QPicture 会改变网格与轴字边的
        # 抗锯齿。QPicture 只保存前景层，内存不随输出尺寸增长。
        foreground_picture = QPicture()
        if visible_axes or overlays:
            picture_painter = QPainter(foreground_picture)
            try:
                picture_painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                picture_painter.setRenderHint(
                    QPainter.RenderHint.TextAntialiasing, True
                )
                picture_painter.scale(scale_x, scale_y)
                self.scene.render_axes(
                    picture_painter,
                    self.source_rect,
                    self.source_rect,
                    visible_axes,
                )
                self.scene.render_overlays(
                    picture_painter,
                    self.source_rect,
                    self.source_rect,
                    overlays,
                )
            finally:
                picture_painter.end()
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

            painter = QPainter(image)
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
                painter.scale(scale_x, scale_y)
                # 相邻带重叠区先清空再绘制，保证半透明图元只合成一次。
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_Source
                )
                painter.fillRect(target, Qt.GlobalColor.transparent)
                painter.setCompositionMode(
                    QPainter.CompositionMode.CompositionMode_SourceOver
                )
                if color is not None:
                    painter.fillRect(target, color)
                # 先画 ViewBox 内容与背景；轴/网格和图例等前景层随后
                # 按完整设备坐标回放，保持场景真实的父子层叠顺序。
                for item, _disabled in foreground_item_states:
                    item.setFlag(no_contents, True)
                try:
                    self.scene.render(painter, target, target)
                finally:
                    for item, disabled in foreground_item_states:
                        item.setFlag(no_contents, disabled)
            finally:
                painter.end()
            if visible_axes or overlays:
                # 每条带只保留一张窄小的前景设备。先把目标带原样复制
                # 进去，再直接回放前景；网格与曲线因此在同一设备上按真实
                # 顺序合成，不经过“透明前景图再 SourceOver”的二次舍入。
                band = QImage(
                    width, tile_height, QImage.Format.Format_ARGB32_Premultiplied
                )
                band.fill(Qt.GlobalColor.transparent)
                copy_painter = QPainter(band)
                try:
                    copy_painter.setCompositionMode(
                        QPainter.CompositionMode.CompositionMode_Source
                    )
                    copy_painter.drawImage(0, 0, image, 0, tile_top, width, tile_height)
                finally:
                    copy_painter.end()
                foreground_painter = QPainter(band)
                try:
                    foreground_painter.setRenderHint(
                        QPainter.RenderHint.Antialiasing, True
                    )
                    foreground_painter.setRenderHint(
                        QPainter.RenderHint.TextAntialiasing, True
                    )
                    foreground_painter.drawPicture(0, -tile_top, foreground_picture)
                finally:
                    foreground_painter.end()
                painter = QPainter(image)
                try:
                    painter.setCompositionMode(
                        QPainter.CompositionMode.CompositionMode_Source
                    )
                    painter.drawImage(0, tile_top, band)
                finally:
                    painter.end()
            # 取消、刷新、关窗和延迟进度都只能在这里得到处理机会。
            QCoreApplication.processEvents()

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
