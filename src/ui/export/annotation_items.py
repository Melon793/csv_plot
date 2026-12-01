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
    QPainterPathStroker,
    QPen,
    QTransform,
)
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import QGraphicsItem

from src.core.export_math import MM_PER_INCH, POINTS_PER_INCH
from src.core.report_annotation import ReportAnnotation
from src.ui.export.style_options import DASH_PATTERNS


PT_TO_MM = MM_PER_INCH / POINTS_PER_INCH
PX_TO_MM = MM_PER_INCH / 96.0


def annotation_font(annotation: ReportAnnotation, px_per_mm: float) -> QFont:
    """排版、绘制与命中共用的文字字体；粗体必须三处一致。"""

    font = QFont()
    font.setPixelSize(
        max(1, round(annotation.font_size_pt * px_per_mm * PT_TO_MM))
    )
    if annotation.font_bold:
        font.setBold(True)
    return font


def annotation_text_device_layout(
    annotation: ReportAnnotation,
    px_per_mm: float,
) -> tuple[tuple[str, ...], float, float, float, float, float]:
    """返回文字行、左/上边界、宽/高和行距，单位均为逻辑设备 px。"""

    font = annotation_font(annotation, px_per_mm)
    font_px = font.pixelSize()
    metrics = QFontMetricsF(font)
    lines = tuple(annotation.text.splitlines() or [""])
    line_height = font_px * 1.25
    boxes = [
        metrics.tightBoundingRect(line).translated(0.0, index * line_height)
        for index, line in enumerate(lines)
    ]
    left = min(box.left() for box in boxes)
    top = min(box.top() for box in boxes)
    right = max(box.right() for box in boxes)
    bottom = max(box.bottom() for box in boxes)
    return lines, left, top, right - left, bottom - top, line_height


def annotation_text_layout(
    annotation: ReportAnnotation,
    px_per_mm: float | None = None,
) -> tuple[tuple[str, ...], float, float, float, float, float]:
    """返回文字行、左/上边界、宽/高和行距，单位均为场景 mm。"""
    device_px_per_mm = (
        px_per_mm if px_per_mm is not None and px_per_mm > 0.0 else 1.0 / PX_TO_MM
    )
    lines, left, top, width, height, line_height = annotation_text_device_layout(
        annotation,
        device_px_per_mm,
    )
    return (
        lines,
        left / device_px_per_mm,
        top / device_px_per_mm,
        width / device_px_per_mm,
        height / device_px_per_mm,
        line_height / device_px_per_mm,
    )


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
    """七类报告标注的统一绘制层；选中装饰由 CanvasView 单独绘制。"""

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
        self.device_transform: QTransform | None = None
        self.physical_device_transform: QTransform | None = None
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
        """像素字体的 hinting/抗锯齿误差按当前设备比例留 2 px。"""
        if self.device_px_per_mm is not None and self.device_px_per_mm > 0.0:
            return max(1.0, 2.0 / self.device_px_per_mm)
        return 2.0

    def geometry_padding_mm(self) -> float:
        """覆盖半笔宽与当前设备比例下的抗锯齿像素。"""
        padding_pt = self.annotation.stroke_width_pt + 2.0
        padding_mm = max(1.0, padding_pt * PT_TO_MM)
        if self.device_px_per_mm is not None and self.device_px_per_mm > 0.0:
            padding_mm = max(padding_mm, 2.0 / self.device_px_per_mm)
        return padding_mm

    @staticmethod
    def _transform_key(transform: QTransform | None) -> tuple[float, ...] | None:
        if transform is None:
            return None
        return (
            transform.m11(),
            transform.m12(),
            transform.m21(),
            transform.m22(),
            transform.dx(),
            transform.dy(),
        )

    def set_device_transform(
        self,
        px_per_mm: float,
        device_transform: QTransform,
        physical_device_transform: QTransform | None = None,
    ) -> None:
        """缓存逻辑绘制与含 DPR 的物理设备变换，供边界和命中共用。"""

        physical = physical_device_transform or device_transform
        changed = (
            self._transform_key(self.device_transform)
            != self._transform_key(device_transform)
            or self._transform_key(self.physical_device_transform)
            != self._transform_key(physical)
            or self.device_px_per_mm is None
            or not math.isclose(
                self.device_px_per_mm, px_per_mm, rel_tol=1e-7, abs_tol=1e-7
            )
        )
        if changed:
            self.prepareGeometryChange()
        self.device_px_per_mm = px_per_mm
        self.device_transform = QTransform(device_transform)
        self.physical_device_transform = QTransform(physical)
        if changed:
            self.update()

    def _geometry_device_transform(self) -> QTransform:
        if self.device_transform is not None:
            return self.device_transform
        # 未准备时不猜设备缩放：identity 只用于给出确定的本地保守边界；
        # 正式场景查询前由 SnapshotScene/AnnotationController 完成设备准备。
        return QTransform()

    def _style_px_per_mm(self, transform: QTransform) -> float:
        if self.device_px_per_mm is not None and self.device_px_per_mm > 0.0:
            return self.device_px_per_mm
        return max(math.hypot(transform.m11(), transform.m21()), 1e-9)

    @staticmethod
    def _arrow_has_device_ink(device_points: tuple[QPointF, ...]) -> bool:
        start, end = device_points[0], device_points[-1]
        delta = end - start
        return math.hypot(delta.x(), delta.y()) > 1e-9

    @staticmethod
    def _polyline_has_device_ink(device_points: tuple[QPointF, ...]) -> bool:
        return any(
            math.hypot((end - start).x(), (end - start).y()) > 1e-9
            for start, end in zip(device_points, device_points[1:], strict=False)
        )

    @staticmethod
    def _ellipse_has_device_ink(device_points: tuple[QPointF, ...]) -> bool:
        start, end = device_points[0], device_points[-1]
        return abs(end.x() - start.x()) > 1e-9 or abs(end.y() - start.y()) > 1e-9

    def _arrow_has_ink(self) -> bool:
        points = self._points()
        if self.physical_device_transform is None:
            # 未准备时只排除数学上的零长箭头；非零箭头先保守保留，
            # 首次设备准备后再按真实物理设备距离收口。
            return points[0] != points[-1]
        device_points = tuple(
            self.physical_device_transform.map(point) for point in points
        )
        return self._arrow_has_device_ink(device_points)

    def _geometry_has_ink(self) -> bool:
        points = self._points()
        if self.physical_device_transform is None:
            if self.annotation.kind == "ellipse":
                return points[0] != points[1]
            return any(start != end for start, end in zip(points, points[1:]))
        device_points = tuple(
            self.physical_device_transform.map(point) for point in points
        )
        if self.annotation.kind == "ellipse":
            return self._ellipse_has_device_ink(device_points)
        return self._polyline_has_device_ink(device_points)

    def has_visible_ink(self) -> bool:
        """绘制、shape 与控制器命中共用同一可见性判定。"""
        if not self.annotation.visible:
            return False
        if self.annotation.kind == "arrow":
            return self._arrow_has_ink()
        if self.annotation.kind in {"ellipse", "line", "polyline"}:
            return self._geometry_has_ink()
        return True

    def _points(self) -> tuple[QPointF, ...]:
        if self.annotation.anchor.value == "canvas" and self.canvas_size_mm is not None:
            width, height = self.canvas_size_mm
            return tuple(
                QPointF(x * width, y * height) for x, y in self.annotation.points
            )
        return tuple(QPointF(*point) for point in self.annotation.points)

    def boundingRect(self) -> QRectF:
        if not self.has_visible_ink():
            return QRectF()
        local_points = self._points()
        transform = self._geometry_device_transform()
        device_points = tuple(transform.map(point) for point in local_points)
        px_per_mm = self._style_px_per_mm(transform)
        stroke_px = max(0.0, self.annotation.stroke_width_pt * px_per_mm * PT_TO_MM)
        device_xs = [point.x() for point in device_points]
        device_ys = [point.y() for point in device_points]
        rect = QRectF(
            min(device_xs),
            min(device_ys),
            max(device_xs) - min(device_xs),
            max(device_ys) - min(device_ys),
        )
        if self.annotation.kind == "text":
            _lines, left, top, width, height, _line_height = (
                annotation_text_device_layout(self.annotation, px_per_mm)
            )
            rect = QRectF(
                device_points[0].x() + left,
                device_points[0].y() + top,
                width,
                height,
            )
            padding_px = 2.0
        else:
            padding_px = max(px_per_mm, stroke_px + 2.0)
            if self.annotation.kind == "arrow":
                start, end = device_points[0], device_points[-1]
                delta = end - start
                length = math.hypot(delta.x(), delta.y())
                if length > 0.0:
                    direction = delta / length
                    normal = QPointF(-direction.y(), direction.x())
                    head_length = max(
                        stroke_px * 4.0,
                        5.0 * px_per_mm * PT_TO_MM,
                    )
                    head_width = head_length * 0.45
                    base = end - direction * head_length
                    vertices = (
                        start,
                        end,
                        base + normal * head_width,
                        base - normal * head_width,
                    )
                    xs = [point.x() for point in vertices]
                    ys = [point.y() for point in vertices]
                    rect = QRectF(
                        min(xs),
                        min(ys),
                        max(xs) - min(xs),
                        max(ys) - min(ys),
                    )
            elif self.annotation.kind in {"ellipse", "line", "polyline", "target"}:
                # 这四类的设备墨迹只扩展到半笔宽和抗锯齿像素；不再套用
                # B2 矩形/箭头按整设备像素预留的宽松边界。
                padding_px = max(stroke_px, 0.01) / 2.0 + 2.0
                if self.annotation.kind == "target":
                    center = device_points[0]
                    radius = self.annotation.marker_size_pt * px_per_mm * PT_TO_MM / 2.0
                    rect = QRectF(
                        center.x() - radius,
                        center.y() - radius,
                        radius * 2.0,
                        radius * 2.0,
                    )
        # 绘制会重置 painter 变换，因此边界必须先在逻辑设备坐标生成，
        # 再经完整 item→device 逆变换回到本地；不能先在场景 mm 中构造。
        device_rect = rect.adjusted(
            -padding_px,
            -padding_px,
            padding_px,
            padding_px,
        )
        inverse, ok = transform.inverted()
        if ok:
            return inverse.map(device_rect).boundingRect()
        local_rect = QRectF(local_points[0], local_points[-1]).normalized()
        if self.annotation.kind in {"ellipse", "line", "polyline", "target"}:
            local_xs = [point.x() for point in local_points]
            local_ys = [point.y() for point in local_points]
            local_rect = QRectF(
                min(local_xs),
                min(local_ys),
                max(local_xs) - min(local_xs),
                max(local_ys) - min(local_ys),
            )
            # 奇异视图没有可用的完整逆矩阵；按设备范围与最大轴缩放给出
            # 局部保守边界，仍不能让 target 等固定尺寸图元退化成单点。
            scale = max(
                math.hypot(transform.m11(), transform.m21()),
                math.hypot(transform.m12(), transform.m22()),
                1e-9,
            )
            padding = max(device_rect.width(), device_rect.height()) / scale
            return local_rect.adjusted(-padding, -padding, padding, padding)
        return local_rect.adjusted(-1.0, -1.0, 1.0, 1.0)

    def contains(self, point: QPointF) -> bool:
        """覆盖 QGraphicsItem 默认按 boundingRect 命中的行为。"""
        return self.shape().contains(point)

    def shape(self) -> QPainterPath:
        path = QPainterPath()
        if not self.has_visible_ink():
            return path
        if self.annotation.kind not in {"ellipse", "line", "polyline", "target"}:
            path.addRect(self.boundingRect())
            return path

        # 命中路径与实际设备墨迹一致：线段/椭圆只覆盖笔迹附近，填充椭圆
        # 才包含内部；额外 2 px 容差兼顾细线与抗锯齿，不把整块 AABB 算作命中。
        transform = self._geometry_device_transform()
        points = tuple(transform.map(point) for point in self._points())
        px_per_mm = self._style_px_per_mm(transform)
        stroke_px = max(0.01, self.annotation.stroke_width_pt * px_per_mm * PT_TO_MM)
        hit_width = stroke_px + 4.0
        if self.annotation.kind in {"line", "polyline"}:
            device_path = QPainterPath(points[0])
            for point in points[1:]:
                device_path.lineTo(point)
        elif self.annotation.kind == "ellipse":
            device_path = QPainterPath()
            device_path.addEllipse(QRectF(points[0], points[1]).normalized())
        else:
            center = points[0]
            radius = self.annotation.marker_size_pt * px_per_mm * PT_TO_MM / 2.0
            device_path = QPainterPath()
            device_path.addEllipse(
                QRectF(
                    center.x() - radius,
                    center.y() - radius,
                    radius * 2.0,
                    radius * 2.0,
                )
            )
            device_path.moveTo(center - QPointF(radius, 0.0))
            device_path.lineTo(center + QPointF(radius, 0.0))
            device_path.moveTo(center - QPointF(0.0, radius))
            device_path.lineTo(center + QPointF(0.0, radius))

        stroker = QPainterPathStroker()
        stroker.setWidth(hit_width)
        stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
        stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        stroke_path = stroker.createStroke(device_path)
        if (
            self.annotation.kind == "ellipse"
            and self.annotation.fill_color
            and self.annotation.fill_alpha > 0
        ):
            stroke_path.addPath(device_path)
        inverse, ok = transform.inverted()
        if ok:
            return inverse.map(stroke_path)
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
        local_points = self._points()
        points = tuple(transform.map(point) for point in local_points)
        physical_points = tuple(
            painter.deviceTransform().map(point) for point in local_points
        )
        px_per_mm = self._style_px_per_mm(transform)
        width = max(0.0, annotation.stroke_width_pt * px_per_mm * PT_TO_MM)
        color = QColor(annotation.stroke_color)
        color.setAlpha(annotation.stroke_alpha)
        painter.save()
        try:
            painter.setTransform(QTransform())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pen = QPen(color, max(width, 0.01))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            dash_pattern = DASH_PATTERNS.get(annotation.stroke_dash)
            if dash_pattern is not None:
                pattern = list(dash_pattern)
                # QSvgGenerator 对宽度 < 0.5 用户单位的笔不按笔宽展开
                # dash 模式（实测 0.49→"5,3"、0.5→"2.5,1.5"）；预乘笔宽
                # 才能让 SVG 的虚线周期与预览/PNG 一致。
                if isinstance(painter.device(), QSvgGenerator) and pen.widthF() < 0.5:
                    pattern = [value * pen.widthF() for value in pattern]
                pen.setDashPattern(pattern)
            painter.setPen(pen)
            if annotation.kind == "text":
                font = annotation_font(annotation, px_per_mm)
                lines, _left, _top, _width, _height, line_height = (
                    annotation_text_device_layout(annotation, px_per_mm)
                )
                painter.setFont(font)
                painter.setPen(color)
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
            elif annotation.kind == "ellipse":
                if not self._ellipse_has_device_ink(physical_points):
                    return
                fill = (
                    QColor(annotation.fill_color) if annotation.fill_color else QColor()
                )
                if annotation.fill_color:
                    fill.setAlpha(annotation.fill_alpha)
                painter.setBrush(
                    fill if annotation.fill_color else Qt.BrushStyle.NoBrush
                )
                painter.drawEllipse(QRectF(points[0], points[1]).normalized())
            elif annotation.kind in {"line", "polyline"}:
                if not self._polyline_has_device_ink(physical_points):
                    return
                painter.drawPolyline(points)
            elif annotation.kind == "target":
                center = points[0]
                radius = annotation.marker_size_pt * px_per_mm * PT_TO_MM / 2.0
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(
                    QRectF(
                        center.x() - radius,
                        center.y() - radius,
                        radius * 2.0,
                        radius * 2.0,
                    )
                )
                painter.drawLine(
                    center - QPointF(radius, 0.0),
                    center + QPointF(radius, 0.0),
                )
                painter.drawLine(
                    center - QPointF(0.0, radius),
                    center + QPointF(0.0, radius),
                )
            elif annotation.kind == "arrow":
                start, end = points
                if not self._arrow_has_device_ink(physical_points):
                    return
                delta = end - start
                length = math.hypot(delta.x(), delta.y())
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
                raise ValueError(f"报告标注图元不支持 {annotation.kind}")
        finally:
            painter.restore()
