"""报告标注的独立图形项；只消费冻结 DTO，不引用源图或交互控制器。"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import QGraphicsItem

from src.core.export_math import MM_PER_INCH, POINTS_PER_INCH
from src.core.report_annotation import ReportAnnotation


PT_TO_MM = MM_PER_INCH / POINTS_PER_INCH
PX_TO_MM = MM_PER_INCH / 96.0


def annotation_text_layout(
    annotation: ReportAnnotation,
) -> tuple[tuple[str, ...], float, float, float, float, float]:
    """返回文字行、左/上边界、宽/高和行距，单位均为场景 mm。"""
    font = QFont()
    font.setPointSizeF(annotation.font_size_pt)
    metrics = QFontMetricsF(font)
    lines = tuple(annotation.text.splitlines() or [""])
    line_height = annotation.font_size_pt * PT_TO_MM * 1.25
    boxes = [
        metrics.tightBoundingRect(line).translated(0.0, index * line_height / PX_TO_MM)
        for index, line in enumerate(lines)
    ]
    left = min(box.left() for box in boxes) * PX_TO_MM
    top = min(box.top() for box in boxes) * PX_TO_MM
    right = max(box.right() for box in boxes) * PX_TO_MM
    bottom = max(box.bottom() for box in boxes) * PX_TO_MM
    return lines, left, top, right - left, bottom - top, line_height


class CanvasAnnotationGroup(QGraphicsItem):
    """把画布锚标注裁剪在成品画布内；预览与输出共享同一父层。"""

    def __init__(self, size_mm: tuple[float, float]):
        super().__init__()
        self._size_mm = size_mm
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape, True)
        self.setZValue(100.0)

    def boundingRect(self) -> QRectF:
        return QRectF(0.0, 0.0, *self._size_mm)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.boundingRect())
        return path

    def paint(self, _painter, _option, _widget=None) -> None:
        """父层只负责裁剪，不自行绘制。"""


class AnnotationItem(QGraphicsItem):
    """文字/矩形/箭头的统一绘制层；选中装饰由 CanvasView 单独绘制。"""

    def __init__(
        self,
        annotation: ReportAnnotation,
        parent: QGraphicsItem | None = None,
        *,
        canvas_size_mm: tuple[float, float] | None = None,
    ):
        super().__init__(parent)
        self.annotation = annotation
        self.canvas_size_mm = canvas_size_mm
        self.device_px_per_mm: float | None = None
        self.setZValue(100.0 + annotation.z_order / 10000.0)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, False)
        self.setAcceptHoverEvents(False)

    def set_annotation(self, annotation: ReportAnnotation) -> None:
        self.prepareGeometryChange()
        self.annotation = annotation
        self.setVisible(annotation.visible)
        self.setZValue(100.0 + annotation.z_order / 10000.0)
        self.update()

    def text_padding_mm(self) -> float:
        """像素字体的 hinting/取整误差按当前设备比例留 4 px。"""
        if self.device_px_per_mm is not None and self.device_px_per_mm > 0.0:
            return max(1.0, 4.0 / self.device_px_per_mm)
        return 2.0

    def _points(self) -> tuple[QPointF, ...]:
        if self.annotation.anchor.value == "canvas" and self.canvas_size_mm is not None:
            width, height = self.canvas_size_mm
            return tuple(
                QPointF(x * width, y * height) for x, y in self.annotation.points
            )
        return tuple(QPointF(*point) for point in self.annotation.points)

    def boundingRect(self) -> QRectF:
        points = self._points()
        rect = QRectF(points[0], points[-1]).normalized()
        for point in points[1:-1]:
            rect = rect.united(QRectF(point, point))
        if self.annotation.kind == "text":
            _lines, left, top, width, height, _line_height = annotation_text_layout(
                self.annotation
            )
            rect = QRectF(
                points[0].x() + left,
                points[0].y() + top,
                width,
                height,
            )
        # 文字按真实字体度量并补偿像素取整误差；其余图元只留笔宽与 5 pt 箭头头。
        extra = (
            self.text_padding_mm()
            if self.annotation.kind == "text"
            else max(
                1.0,
                self.annotation.stroke_width_pt * PT_TO_MM + 2.0 * PT_TO_MM,
            )
        )
        local = self.mapFromScene(self.mapToScene(rect.topLeft()))
        local_end = self.mapFromScene(self.mapToScene(rect.bottomRight()))
        return (
            QRectF(local, local_end).normalized().adjusted(-extra, -extra, extra, extra)
        )

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        path.addRect(self.boundingRect())
        return path

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        annotation = self.annotation
        if not annotation.visible:
            return
        # QPainter 的世界变换已包含 ViewBox/childGroup 与设备缩放；几何点
        # 先映射到设备，再重置变换。样式尺寸另由 SnapshotScene 按画布
        # mm→设备 px 设置，不能从数据轴的非均匀变换推导。
        transform = painter.worldTransform()
        points = tuple(transform.map(point) for point in self._points())
        fallback_scale = max(math.hypot(transform.m11(), transform.m21()), 1e-9)
        px_per_mm = self.device_px_per_mm or fallback_scale
        width = max(0.0, annotation.stroke_width_pt * px_per_mm * PT_TO_MM)
        color = QColor(annotation.stroke_color)
        painter.save()
        try:
            painter.setTransform(QTransform())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pen = QPen(color, max(width, 0.01))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            if annotation.kind == "text":
                font = QFont(painter.font())
                font.setPixelSize(
                    max(1, round(annotation.font_size_pt * px_per_mm * PT_TO_MM))
                )
                painter.setFont(font)
                painter.setPen(color)
                lines = annotation.text.splitlines() or [""]
                line_height = annotation.font_size_pt * px_per_mm * PT_TO_MM * 1.25
                for index, line in enumerate(lines):
                    painter.drawText(
                        QPointF(points[0].x(), points[0].y() + index * line_height),
                        line,
                    )
            elif annotation.kind == "rect":
                fill = (
                    QColor(annotation.fill_color) if annotation.fill_color else QColor()
                )
                if annotation.fill_color:
                    fill.setAlpha(annotation.fill_alpha)
                painter.setBrush(
                    fill if annotation.fill_color else Qt.BrushStyle.NoBrush
                )
                painter.drawRect(QRectF(points[0], points[1]).normalized())
            elif annotation.kind == "arrow":
                start, end = points
                delta = end - start
                length = math.hypot(delta.x(), delta.y())
                if length > 1e-9:
                    direction = delta / length
                    normal = QPointF(-direction.y(), direction.x())
                    head_length = max(width * 4.0, 5.0 * px_per_mm * PT_TO_MM)
                    head_width = head_length * 0.45
                    base = end - direction * head_length
                    head = QPainterPath(base + normal * head_width)
                    head.lineTo(end)
                    head.lineTo(base - normal * head_width)
                    head.closeSubpath()
                    painter.drawLine(start, end)
                    painter.setBrush(color)
                    painter.drawPath(head)
            else:
                raise ValueError(f"B2 标注图元不支持 {annotation.kind}")
        finally:
            painter.restore()
