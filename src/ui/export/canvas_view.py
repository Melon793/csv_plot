"""独立快照的预览视图；棋盘格、页面实线与留白点阵均为视图覆盖层。"""

from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)
from PySide6.QtWidgets import QGraphicsView

from src.core.export_math import (
    DEFAULT_DPI,
    MM_PER_INCH,
    POINTS_PER_INCH,
    plot_frames_for_layout,
)
from src.core.export_models import (
    DEFAULT_EXPORT_ELEMENTS,
    BackgroundMode,
    CanvasLayoutMode,
    CanvasSpec,
    ExportSnapshot,
    PlotFrame,
)
from src.core.report_annotation import DEFAULT_MARKER_SIZE_PT
from src.ui.export.annotation_controller import AnnotationController
from src.ui.export.renderer import canvas_background_color
from src.ui.export.snapshot_scene import SnapshotScene
from src.ui.theme import ACCENT


_CORNER_OPPOSITE = {"tl": "br", "tr": "bl", "br": "tl", "bl": "tr"}
_CORNER_CURSORS = {
    "tl": Qt.CursorShape.SizeFDiagCursor,
    "br": Qt.CursorShape.SizeFDiagCursor,
    "tr": Qt.CursorShape.SizeBDiagCursor,
    "bl": Qt.CursorShape.SizeBDiagCursor,
}

# “适应”时页面四周保留的视觉边距：否则画布左右边会贴在视口边界上，
# 用户看不出页面在哪里结束。
FIT_MARGIN_PX = 14.0
PAGE_BORDER_COLOR = "#20252C"
DARK_PAGE_BORDER_COLOR = "#8A93A0"
BLANK_DOT_COLOR = "#C3C9D2"
BLANK_DOT_TILE_PX = 6.0
_DOT_TILES: dict[float, QPixmap] = {}


def _blank_dot_brush(dpr: float) -> QBrush:
    """稀疏点阵的纹理刷；Qt 的 Dense 图案过密，这里自建 6px 瓦片。"""

    ratio = max(1.0, float(dpr))
    tile = _DOT_TILES.get(ratio)
    if tile is None:
        tile = QPixmap(
            int(round(BLANK_DOT_TILE_PX * ratio)),
            int(round(BLANK_DOT_TILE_PX * ratio)),
        )
        tile.setDevicePixelRatio(ratio)
        tile.fill(Qt.GlobalColor.transparent)
        painter = QPainter(tile)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(BLANK_DOT_COLOR))
            painter.drawEllipse(
                QPointF(BLANK_DOT_TILE_PX / 2.0, BLANK_DOT_TILE_PX / 2.0), 1.0, 1.0
            )
        finally:
            painter.end()
        _DOT_TILES[ratio] = tile
    return QBrush(tile)


def _distance_to_segment(point: QPointF, start: QPointF, end: QPointF) -> float:
    dx = end.x() - start.x()
    dy = end.y() - start.y()
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-12:
        return math.hypot(point.x() - start.x(), point.y() - start.y())
    t = max(
        0.0,
        min(
            1.0,
            ((point.x() - start.x()) * dx + (point.y() - start.y()) * dy) / length_sq,
        ),
    )
    return math.hypot(
        point.x() - (start.x() + t * dx), point.y() - (start.y() + t * dy)
    )


class CanvasView(QGraphicsView):
    """预览只改 view transform；输出仍由 SnapshotScene + CanvasPainter 完成。"""

    frame_edited = Signal(object)
    zoom_changed = Signal(str)

    ZOOM_MIN_PERCENT = 10.0
    ZOOM_MAX_PERCENT = 400.0
    ZOOM_STEP = 1.25

    def __init__(
        self, snapshot: ExportSnapshot, canvas: CanvasSpec, parent=None
    ) -> None:
        super().__init__(parent)
        self.snapshot = snapshot
        self.canvas = canvas
        self.scene_model: SnapshotScene | None = None
        self.include_elements = DEFAULT_EXPORT_ELEMENTS
        self.hidden_cursors: frozenset[tuple[str, str]] = frozenset()
        self.hidden_regions: frozenset[tuple[str, int]] = frozenset()
        self.checker_enabled = True
        self.dark_preview = False
        self.zoom_mode = "fit"
        self._drag_mode: str | None = None
        self._drag_corner: str | None = None
        self._drag_start_scene = QPointF()
        self._drag_start_frame = canvas.plot_frame
        self.annotation_controller = AnnotationController(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setAccessibleName("快照成品预览；透明背景使用棋盘格查看底")
        self._rebuild_scene(preserve_ranges=False)
        self.fit_canvas()

    @property
    def plot_frame(self) -> PlotFrame:
        return self.canvas.plot_frame

    @property
    def crop_warning(self) -> bool:
        frame = self.canvas.plot_frame
        size = self.canvas.size
        return (
            frame.x_mm < -1e-9
            or frame.y_mm < -1e-9
            or frame.x_mm + frame.width_mm > size.width_mm + 1e-9
            or frame.y_mm + frame.height_mm > size.height_mm + 1e-9
        )

    def set_canvas(self, canvas: CanvasSpec) -> None:
        """几何变化才重建场景；单位和背景变化不重置用户当前视图范围。"""

        geometry_changed = (
            canvas.size != self.canvas.size
            or canvas.plot_frame != self.canvas.plot_frame
            or canvas.layout_mode != self.canvas.layout_mode
        )
        # 样式开关只改变字号/线宽，场景矩形不变；重建但不重置用户缩放。
        style_changed = (
            canvas.scale_styles != self.canvas.scale_styles
            or canvas.text_scale != self.canvas.text_scale
        )
        rebuild = geometry_changed or style_changed
        ranges = self.current_ranges() if rebuild else None
        self.canvas = canvas
        if rebuild:
            self._rebuild_scene(preserve_ranges=True)
            if ranges is not None:
                self._restore_ranges(ranges)
            if geometry_changed:
                self.fit_canvas()
        else:
            if self.scene_model is not None:
                self.scene_model.canvas = canvas
        self.viewport().update()

    def replace_snapshot(self, snapshot: ExportSnapshot, canvas: CanvasSpec) -> None:
        self.snapshot = snapshot
        self.canvas = canvas
        self._rebuild_scene(preserve_ranges=False)
        self.fit_canvas()

    def set_element_visibility(
        self,
        include_elements: frozenset[str],
        hidden_cursors: frozenset[tuple[str, str]],
        hidden_regions: frozenset[tuple[str, int]],
    ) -> None:
        include_elements = frozenset(include_elements)
        hidden_cursors = frozenset(hidden_cursors)
        hidden_regions = frozenset(hidden_regions)
        if (
            include_elements == self.include_elements
            and hidden_cursors == self.hidden_cursors
            and hidden_regions == self.hidden_regions
        ):
            return
        ranges = self.current_ranges()
        self.include_elements = include_elements
        self.hidden_cursors = hidden_cursors
        self.hidden_regions = hidden_regions
        self._rebuild_scene(preserve_ranges=True)
        self._restore_ranges(ranges)
        self._prepare_preview_device()
        self.viewport().update()

    def current_ranges(self) -> dict[str, tuple[float, float, float, float]]:
        if self.scene_model is None:
            return {}
        return {
            # 源快照也把反向轴范围规范为升序；任务契约不把“反向显示”
            # 误判成逆序范围，重建场景时仍会按 axis.*_inverted 恢复方向。
            plot_id: (
                *sorted(item.getViewBox().viewRange()[0]),
                *sorted(item.getViewBox().viewRange()[1]),
            )
            for plot_id, item in self.scene_model.plot_items.items()
        }

    def set_checker(self, enabled: bool) -> None:
        self.checker_enabled = enabled
        self.viewport().update()

    def set_dark_preview(self, enabled: bool) -> None:
        self.dark_preview = enabled
        self.viewport().update()

    def fit_canvas(self) -> None:
        self.zoom_mode = "fit"
        self.fitInView(self._fit_rect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._prepare_preview_device()
        self.viewport().update()
        self._emit_zoom()

    def _fit_rect(self) -> QRectF:
        """画布矩形四周外扩 FIT_MARGIN_PX 的视觉边距（场景单位）。"""

        rect = self.canvas_scene_rect()
        viewport = self.viewport().rect()
        if viewport.width() <= 0 or viewport.height() <= 0:
            return rect
        scale = min(
            viewport.width() / rect.width(), viewport.height() / rect.height()
        )
        margin_mm = FIT_MARGIN_PX / max(scale, 1e-9)
        return rect.adjusted(-margin_mm, -margin_mm, margin_mm, margin_mm)

    def actual_size(self) -> None:
        # 100% 必须与历史语义一致：以画布中心定视口，避免高 DPR 下
        # 因视口中心与画布中心不重合而改变可见范围（虚线周期用例守护）。
        self.zoom_mode = "actual"
        scale = DEFAULT_DPI / MM_PER_INCH
        transform = QTransform()
        transform.scale(scale, scale)
        self.setTransform(transform)
        self.centerOn(self.canvas_scene_rect().center())
        self._prepare_preview_device()
        self.viewport().update()
        self._emit_zoom()

    def zoom_label(self) -> str:
        if self.zoom_mode == "fit":
            return "适应"
        return f"{round(self.current_percent())}%"

    def current_percent(self) -> float:
        base = DEFAULT_DPI / MM_PER_INCH
        return self.transform().m11() / base * 100.0

    def zoom_by(self, factor: float) -> None:
        self.set_zoom_percent(self.current_percent() * factor)

    def set_zoom_percent(self, percent: float) -> None:
        percent = max(
            self.ZOOM_MIN_PERCENT, min(self.ZOOM_MAX_PERCENT, float(percent))
        )
        center_scene = self.mapToScene(self.viewport().rect().center())
        scale = percent / 100.0 * DEFAULT_DPI / MM_PER_INCH
        self.setTransform(QTransform().scale(scale, scale))
        self.centerOn(center_scene)
        self.zoom_mode = "custom"
        self._prepare_preview_device()
        self.viewport().update()
        self._emit_zoom()

    def _emit_zoom(self) -> None:
        self.zoom_changed.emit(self.zoom_label())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.zoom_mode == "fit":
            self.fitInView(self._fit_rect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._prepare_preview_device()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        # 丢失 release 的兜底：焦点走了就取消 sketch 手势，否则滚轮会被永久吞掉。
        self._cancel_sketch_gesture()
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._cancel_sketch_gesture()
        super().hideEvent(event)

    def _cancel_sketch_gesture(self) -> None:
        controller = self.annotation_controller
        gesture = controller._gesture if controller is not None else None
        if gesture is not None and gesture.mode == "sketch":
            controller.cancel_gesture()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        controller = self.annotation_controller
        gesture = controller._gesture if controller is not None else None
        if gesture is not None and gesture.mode == "sketch":
            # 预览点列是在当前 viewportTransform 下采样的：缩放和滚动都会
            # 让松手时的逆映射错位，手势期间两种滚轮一律忽略。
            event.accept()
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            delta = event.angleDelta().y()
            if delta:
                factor = self.ZOOM_STEP if delta > 0 else 1.0 / self.ZOOM_STEP
                self.zoom_by(factor)
            event.accept()
            return
        super().wheelEvent(event)

    def _prepare_preview_device(self) -> None:
        if self.scene_model is not None:
            # viewport 映射使用逻辑像素；Qt 绘制非 cosmetic 笔时才应用 DPR。
            # 提前乘 DPR 会让高 DPI 屏幕上的线宽和符号边框翻倍。
            scale = self.transform().m11()
            self.scene_model.prepare_preview_device(
                self.viewportTransform(),
                max(scale, 1e-6),
                self.viewport().devicePixelRatioF(),
            )

    def paintEvent(self, event) -> None:  # noqa: N802
        # 导出会临时把画笔切回 cosmetic 输出语义；每次重绘都恢复预览
        # 语义，且范围/平移改变后按完整子项变换重新反算物理宽度。
        self._prepare_preview_device()
        super().paintEvent(event)

    def center_frame(self) -> None:
        frame = self.canvas.plot_frame
        moved = PlotFrame(
            (self.canvas.size.width_mm - frame.width_mm) / 2.0,
            (self.canvas.size.height_mm - frame.height_mm) / 2.0,
            frame.width_mm,
            frame.height_mm,
        )
        self.canvas = replace(self.canvas, plot_frame=moved)
        self.frame_edited.emit(moved)

    def restore_opened_view(self) -> None:
        ranges = {
            plot.plot_id: (*plot.x_range, *plot.y_range) for plot in self.snapshot.plots
        }
        self._restore_ranges(ranges)
        self.fit_canvas()

    def canvas_scene_rect(self) -> QRectF:
        return QRectF(0.0, 0.0, self.canvas.size.width_mm, self.canvas.size.height_mm)

    def _rebuild_scene(self, *, preserve_ranges: bool) -> None:
        old_scene = self.scene() if self.scene_model is not None else None
        self.scene_model = SnapshotScene(
            self.snapshot,
            self.canvas,
            include_elements=self.include_elements,
            hidden_cursors=self.hidden_cursors,
            hidden_regions=self.hidden_regions,
            plot_frames=plot_frames_for_layout(
                self.snapshot.layout, self.canvas.plot_frame
            ),
        )
        self.setScene(self.scene_model.scene)
        if old_scene is not None:
            old_scene.deleteLater()
        self._apply_mouse_axes()
        self.annotation_controller.attach_scene(self.scene_model)

    def _apply_mouse_axes(self) -> None:
        """R2：预览两轴恒等于快照，鼠标不参与数据范围缩放/平移。"""

        if self.scene_model is None:
            return
        for item in self.scene_model.plot_items.values():
            item.getViewBox().setMouseEnabled(x=False, y=False)

    def _restore_ranges(
        self, ranges: dict[str, tuple[float, float, float, float]]
    ) -> None:
        if self.scene_model is None:
            return
        for plot_id, values in ranges.items():
            item = self.scene_model.plot_items.get(plot_id)
            if item is None:
                continue
            view = item.getViewBox()
            view.blockSignals(True)
            try:
                view.setXRange(values[0], values[1], padding=0.0)
                view.setYRange(values[2], values[3], padding=0.0)
                view.updateMatrix()
            finally:
                view.blockSignals(False)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        painter.save()
        try:
            # drawBackground/drawForeground 的 painter 已带场景变换；覆盖层
            # 统一按视口坐标绘制，否则棋盘格/背景会被再乘一次视图缩放。
            painter.setTransform(QTransform())
            viewport_rect = self.mapFromScene(rect).boundingRect()
            painter.fillRect(
                viewport_rect,
                QColor("#20252D" if self.dark_preview else "#E9EDF2"),
            )
            if self.checker_enabled:
                cell = 12
                first_col = max(0, viewport_rect.left() // cell)
                last_col = viewport_rect.right() // cell + 1
                first_row = max(0, viewport_rect.top() // cell)
                last_row = viewport_rect.bottom() // cell + 1
                color = "#303844" if self.dark_preview else "#DDE2E9"
                for row in range(first_row, last_row + 1):
                    for col in range(first_col, last_col + 1):
                        if (row + col) % 2 == 0:
                            continue
                        painter.fillRect(
                            QRectF(col * cell, row * cell, cell, cell), QColor(color)
                        )
            canvas_poly = QPolygonF(
                [
                    self.mapFromScene(self.canvas_scene_rect().topLeft()),
                    self.mapFromScene(self.canvas_scene_rect().topRight()),
                    self.mapFromScene(self.canvas_scene_rect().bottomRight()),
                    self.mapFromScene(self.canvas_scene_rect().bottomLeft()),
                ]
            )
            color = canvas_background_color(self.canvas, self.canvas.background)
            if color is not None:
                painter.setBrush(color)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(canvas_poly)
            self._draw_blank_bands(painter)
        finally:
            painter.restore()

    def _draw_blank_bands(self, painter: QPainter) -> None:
        """保持比例时标出会输出空白底的带区；拉伸填满没有留白。

        只在预览层绘制，不进入导出；透明背景不画（空白是透明的，不是白底）。
        """

        if (
            self.canvas.layout_mode != CanvasLayoutMode.CONTAIN
            or self.canvas.background == BackgroundMode.TRANSPARENT
        ):
            return
        frame = self.canvas.plot_frame
        size = self.canvas.size
        bands = (
            (0.0, 0.0, size.width_mm, frame.y_mm),
            (
                0.0,
                frame.y_mm + frame.height_mm,
                size.width_mm,
                size.height_mm - frame.y_mm - frame.height_mm,
            ),
            (0.0, frame.y_mm, frame.x_mm, frame.height_mm),
            (
                frame.x_mm + frame.width_mm,
                frame.y_mm,
                size.width_mm - frame.x_mm - frame.width_mm,
                frame.height_mm,
            ),
        )
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_blank_dot_brush(self.viewport().devicePixelRatioF()))
        for x_mm, y_mm, width_mm, height_mm in bands:
            if width_mm <= 0.01 or height_mm <= 0.01:
                continue
            rect = QRectF(
                self.mapFromScene(QPointF(x_mm, y_mm)),
                self.mapFromScene(QPointF(x_mm + width_mm, y_mm + height_mm)),
            ).normalized()
            painter.drawRect(rect)

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802
        painter.save()
        try:
            # 下列图元全部以视口坐标计算（mapFromScene），painter 自带的
            # 场景变换必须清掉，否则会被再缩放一次。
            painter.setTransform(QTransform())
            # 成品边界：页面矩形实线。两档布局都由画布推导版框、不会越界，
            # 版框虚线/手柄已随“保持比例/拉伸填满”两档一起移除。
            canvas = self.canvas_scene_rect()
            # 深色查看底下 #20252C 与底色几乎同色，换成中灰才看得见页面边界。
            border_color = (
                DARK_PAGE_BORDER_COLOR if self.dark_preview else PAGE_BORDER_COLOR
            )
            painter.setPen(QPen(QColor(border_color), 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(
                QPolygonF(
                    [
                        self.mapFromScene(canvas.topLeft()),
                        self.mapFromScene(canvas.topRight()),
                        self.mapFromScene(canvas.bottomRight()),
                        self.mapFromScene(canvas.bottomLeft()),
                    ]
                )
            )
            controller = self.annotation_controller
            selected = controller.selected
            if selected is not None:
                rect = self.mapFromScene(
                    controller._item_scene_rect(selected)
                ).boundingRect()
                painter.setPen(QPen(QColor(ACCENT), 1.0, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(rect)
                # 绘制工具激活时拖动只会画出新图形，手柄不可用就不该出现。
                if controller.tool == "select":
                    for handle in controller.handle_rects().values():
                        painter.setPen(QPen(QColor(ACCENT), 1.0))
                        painter.setBrush(QColor("#FFFFFF"))
                        painter.drawRect(handle)
            sketch = controller.sketch_points
            if len(sketch) >= 2:
                # 实线只表达「松手一定会生成」；配色沿用 ACCENT，不套当前样式。
                path = QPainterPath(sketch[0])
                for point in sketch[1:]:
                    path.lineTo(point)
                painter.setPen(
                    QPen(
                        QColor(ACCENT),
                        1.5,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
            polyline = controller.polyline_preview_points
            if len(polyline) >= 2:
                path = QPainterPath(self.mapFromScene(polyline[0]))
                for point in polyline[1:]:
                    path.lineTo(self.mapFromScene(point))
                painter.setPen(QPen(QColor(ACCENT), 1.5, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
            if controller.draft is not None:
                kind, _start, _end = controller.draft
                scene_points: tuple[QPointF, ...] = ()
                if controller.draft_space == "canvas":
                    width = self.canvas.size.width_mm
                    height = self.canvas.size.height_mm
                    scene_points = tuple(
                        QPointF(point.x() * width, point.y() * height)
                        for point in controller._draft_points
                    )
                elif controller._gesture is not None:
                    plot = self.scene_model.plot_items.get(
                        controller._gesture.plot_id
                    )
                    if plot is not None and controller._draft_points:
                        view_box = plot.getViewBox()
                        scene_points = tuple(
                            view_box.mapViewToScene(point)
                            for point in controller._draft_points
                        )
                if scene_points:
                    points = tuple(
                        QPointF(self.mapFromScene(point))
                        for point in scene_points
                    )
                    painter.setPen(QPen(QColor(ACCENT), 1.5, Qt.PenStyle.DashLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    if kind == "rect":
                        painter.drawRect(QRectF(points[0], points[-1]).normalized())
                    elif kind == "ellipse":
                        painter.drawEllipse(QRectF(points[0], points[-1]).normalized())
                    elif kind == "target":
                        radius = (
                            DEFAULT_MARKER_SIZE_PT
                            / 2.0
                            * MM_PER_INCH
                            / POINTS_PER_INCH
                            * max(self.transform().m11(), 1e-6)
                        )
                        painter.drawEllipse(points[0], radius, radius)
                    else:
                        painter.drawLine(points[0], points[-1])
        finally:
            painter.restore()

    def _handle_rects(self) -> dict[str, QRectF]:
        frame = self.canvas.plot_frame
        points = {
            "tl": QPointF(frame.x_mm, frame.y_mm),
            "tr": QPointF(frame.x_mm + frame.width_mm, frame.y_mm),
            "br": QPointF(frame.x_mm + frame.width_mm, frame.y_mm + frame.height_mm),
            "bl": QPointF(frame.x_mm, frame.y_mm + frame.height_mm),
        }
        size = 10.0
        return {
            name: QRectF(
                self.mapFromScene(point).x() - size / 2,
                self.mapFromScene(point).y() - size / 2,
                size,
                size,
            )
            for name, point in points.items()
        }

    def _frame_edges(self) -> tuple[QPointF, QPointF, QPointF, QPointF]:
        frame = self.canvas.plot_frame
        return (
            self.mapFromScene(QPointF(frame.x_mm, frame.y_mm)),
            self.mapFromScene(QPointF(frame.x_mm + frame.width_mm, frame.y_mm)),
            self.mapFromScene(
                QPointF(frame.x_mm + frame.width_mm, frame.y_mm + frame.height_mm)
            ),
            self.mapFromScene(QPointF(frame.x_mm, frame.y_mm + frame.height_mm)),
        )

    def _hit_frame(self, position: QPointF) -> tuple[str | None, str | None]:
        # 两档布局都由画布推导版框；拖拽会把内容推出画布，入口已移除。
        return None, None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        editor = self.annotation_controller._editor
        if editor is not None and not editor.geometry().contains(
            event.position().toPoint()
        ):
            self.annotation_controller._commit_editor()
            event.accept()
            return
        if self.annotation_controller.handle_press(event):
            event.accept()
            return
        mode, corner = self._hit_frame(event.position())
        if mode is None or event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._drag_mode = mode
        self._drag_corner = corner
        self._drag_start_scene = self.mapToScene(event.position().toPoint())
        self._drag_start_frame = self.canvas.plot_frame
        self.viewport().setCursor(
            _CORNER_CURSORS[corner] if corner else Qt.CursorShape.SizeAllCursor
        )
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if self.annotation_controller.handle_double_click(event):
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self.annotation_controller.handle_move(event):
            event.accept()
            return
        if self._drag_mode is None:
            mode, corner = self._hit_frame(event.position())
            cursor = (
                _CORNER_CURSORS[corner]
                if corner
                else (
                    Qt.CursorShape.SizeAllCursor if mode else Qt.CursorShape.ArrowCursor
                )
            )
            self.viewport().setCursor(cursor)
            super().mouseMoveEvent(event)
            return
        point = self.mapToScene(event.position().toPoint())
        if self._drag_mode == "move":
            frame = self._moved_frame(point - self._drag_start_scene)
        else:
            frame = self._resized_frame(point)
        self.canvas = replace(self.canvas, plot_frame=frame)
        self.frame_edited.emit(frame)
        self.viewport().update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self.annotation_controller.handle_release(event):
            event.accept()
            return
        if self._drag_mode is None:
            super().mouseReleaseEvent(event)
            return
        ranges = self.current_ranges()
        self._drag_mode = None
        self._drag_corner = None
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        # 拖动期间 self.canvas 已先行更新，set_canvas() 会误判为无几何变化；
        # 松手时显式重建，确保 PlotItem、数据锚和成品布局都与新版框一致。
        self._rebuild_scene(preserve_ranges=True)
        self._restore_ranges(ranges)
        self.fit_canvas()
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self.annotation_controller.key_press(event):
            event.accept()
            return
        super().keyPressEvent(event)

    def _moved_frame(self, delta: QPointF) -> PlotFrame:
        frame = self._drag_start_frame
        size = self.canvas.size
        min_x = min(0.0, size.width_mm - frame.width_mm)
        max_x = max(0.0, size.width_mm - frame.width_mm)
        min_y = min(0.0, size.height_mm - frame.height_mm)
        max_y = max(0.0, size.height_mm - frame.height_mm)
        return PlotFrame(
            max(min_x, min(max_x, frame.x_mm + delta.x())),
            max(min_y, min(max_y, frame.y_mm + delta.y())),
            frame.width_mm,
            frame.height_mm,
        )

    def _resized_frame(self, point: QPointF) -> PlotFrame:
        start = self._drag_start_frame
        corner = self._drag_corner or "br"
        opposite = _CORNER_OPPOSITE[corner]
        anchor = {
            "tl": QPointF(start.x_mm, start.y_mm),
            "tr": QPointF(start.x_mm + start.width_mm, start.y_mm),
            "br": QPointF(start.x_mm + start.width_mm, start.y_mm + start.height_mm),
            "bl": QPointF(start.x_mm, start.y_mm + start.height_mm),
        }[opposite]
        dx = point.x() - anchor.x()
        dy = point.y() - anchor.y()
        denominator = (
            start.width_mm * start.width_mm + start.height_mm * start.height_mm
        )
        scale = (dx * start.width_mm + dy * start.height_mm) / denominator
        minimum_scale = max(10.0 / start.width_mm, 10.0 / start.height_mm)
        maximum_scale = 4.0
        size = self.canvas.size
        starts_inside = (
            start.x_mm >= -1e-9
            and start.y_mm >= -1e-9
            and start.x_mm + start.width_mm <= size.width_mm + 1e-9
            and start.y_mm + start.height_mm <= size.height_mm + 1e-9
        )
        if starts_inside:
            # 普通版框以对角点为固定锚，按拖动方向计算不越界的最大比例。
            # cover 允许负坐标裁切，保留单独的越界规则。
            if dx > 1e-9:
                maximum_scale = min(maximum_scale, (size.width_mm - anchor.x()) / dx)
            elif dx < -1e-9:
                maximum_scale = min(maximum_scale, -anchor.x() / dx)
            if dy > 1e-9:
                maximum_scale = min(maximum_scale, (size.height_mm - anchor.y()) / dy)
            elif dy < -1e-9:
                maximum_scale = min(maximum_scale, -anchor.y() / dy)
        scale = max(minimum_scale, min(maximum_scale, scale))
        width = start.width_mm * scale
        height = start.height_mm * scale
        to_right = corner in {"tr", "br"}
        to_bottom = corner in {"bl", "br"}
        return PlotFrame(
            anchor.x() if to_right else anchor.x() - width,
            anchor.y() if to_bottom else anchor.y() - height,
            width,
            height,
        )
