"""报告标注手势、就地文字编辑、属性命令与 50 步撤销。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QGraphicsItem, QPlainTextEdit

from src.core.report_annotation import (
    AnnotationStyle,
    MAX_ANNOTATIONS_PER_PLOT,
    MAX_POLYLINE_POINTS,
    ReportAnnotation,
    ReportAnnotationHistory,
)
from src.core.sketch_recognition import SketchResult, recognize_sketch
from src.ui.export.annotation_items import annotation_text_layout


PRESETS: tuple[tuple[str, dict], ...] = (
    ("结论", {"text": "结论", "font_size_pt": 18.0, "stroke_color": "#D62728"}),
    ("峰值", {"text": "峰值", "font_size_pt": 12.0, "stroke_color": "#1658DB"}),
    ("重点", {"text": "重点", "stroke_width_pt": 1.5, "stroke_color": "#E69F00"}),
    (
        "允差",
        {
            "text": "允差",
            "stroke_width_pt": 1.0,
            "stroke_color": "#009E73",
            "fill_color": "#009E73",
            "fill_alpha": 32,
        },
    ),
    ("目标", {"text": "目标", "stroke_width_pt": 1.2, "stroke_color": "#6A3D9A"}),
)
PRESET_BY_ID = {
    f"preset-{index}": values for index, (_label, values) in enumerate(PRESETS, 1)
}

TOOL_LABELS = {
    "select": "选择",
    "text": "文字",
    "arrow": "箭头",
    "rect": "矩形",
    "ellipse": "椭圆",
    "line": "直线",
    "polyline": "折线",
    "target": "标靶",
    "sketch": "自由标记",
}
DRAW_TOOLS = frozenset({"arrow", "rect", "ellipse", "line", "target"})
SKETCH_MAX_POINTS = 2000
TOOL_KEYS = {
    Qt.Key.Key_V: "select",
    Qt.Key.Key_T: "text",
    Qt.Key.Key_A: "arrow",
    Qt.Key.Key_R: "rect",
    Qt.Key.Key_E: "ellipse",
    Qt.Key.Key_L: "line",
    Qt.Key.Key_P: "polyline",
    Qt.Key.Key_G: "target",
    Qt.Key.Key_K: "sketch",
}


def _xy(point: QPointF) -> tuple[float, float]:
    return (point.x(), point.y())


def _constrain_point(
    kind: str, start: QPointF, end: QPointF, *, shift: bool
) -> QPointF:
    """Shift 将矩形约束为正方形、直线吸附到最近的 45° 方向。"""
    if not shift:
        return QPointF(end)
    delta = end - start
    if kind in {"rect", "ellipse"}:
        side = max(abs(delta.x()), abs(delta.y()))
        return start + QPointF(
            side if delta.x() >= 0 else -side, side if delta.y() >= 0 else -side
        )
    if kind in {"line", "arrow", "polyline"}:
        angle = math.atan2(delta.y(), delta.x())
        snapped = round(angle / (math.pi / 4.0)) * (math.pi / 4.0)
        length = math.hypot(delta.x(), delta.y())
        return start + QPointF(math.cos(snapped) * length, math.sin(snapped) * length)
    return QPointF(end)


@dataclass
class _Gesture:
    mode: str
    annotation_id: str = ""
    kind: str = ""
    start_scene: QPointF = field(default_factory=QPointF)
    start_position: QPointF = field(default_factory=QPointF)
    start_points: tuple[tuple[float, float], ...] = ()
    plot_id: str = ""
    corner: str = ""
    # 起点决定的坐标空间；越出宿主子图后整条手势降级为画布锚。
    space: str = "data"
    degraded: bool = False


class AnnotationController(QObject):
    """只持有工作台自己的场景、图元与不可变历史，不接触源图。"""

    changed = Signal()
    selection_changed = Signal(object)
    message = Signal(str)

    def __init__(self, view, parent: QObject | None = None):
        super().__init__(parent)
        self.view = view
        self.history = ReportAnnotationHistory()
        self.style = AnnotationStyle()
        self.tool = "select"
        # 默认单次；双击工具按钮可锁定连续绘制，换工具即失效。
        self.continuous = False
        self.selected_id = ""
        self.scene_model = None
        self.items: dict[str, object] = {}
        self._gesture: _Gesture | None = None
        self.draft: tuple[str, QPointF, QPointF] | None = None
        self._draft_points: tuple[QPointF, ...] = ()
        self._draft_space = "data"
        self._draft_end_scene: QPointF | None = None
        # 自由标记的预览缓冲用视口逻辑 px，和 _draft_points（局部坐标）严格分开。
        self._sketch_points: tuple[QPointF, ...] = ()
        self._sketch_space = "data"
        self._sketch_plot_id = ""
        self._sketch_degraded = False
        # 折线顶点一律记场景 mm；提交时按空间换算，跨图无需二次转换。
        self._polyline_points: tuple[QPointF, ...] = ()
        self._polyline_plot_id = ""
        self._polyline_space = "data"
        self._polyline_degraded = False
        self._preview_tail: QPointF | None = None
        self._editor: QPlainTextEdit | None = None
        self._editor_id = ""
        self._editor_new = False
        self._editor_point = QPointF()
        self._editor_plot_id = ""
        self._editor_closing = False

    @property
    def selected(self) -> ReportAnnotation | None:
        return next(
            (item for item in self.history.items if item.id == self.selected_id), None
        )

    @property
    def draft_space(self) -> str:
        """当前草稿的坐标空间：data 记数据坐标，canvas 记画布归一化坐标。"""

        return self._draft_space

    @property
    def sketch_points(self) -> tuple[QPointF, ...]:
        """自由标记的预览点列（视口逻辑 px），松手后立即清空。"""

        return self._sketch_points

    @property
    def polyline_preview_points(self) -> tuple[QPointF, ...]:
        """折线预览点列（场景 mm），包含尚未落点的指针尾巴。"""

        if not self._polyline_points:
            return ()
        tail = self._preview_tail
        if tail is not None and tail != self._polyline_points[-1]:
            return (*self._polyline_points, tail)
        return self._polyline_points

    def attach_scene(self, scene_model) -> None:
        self.cancel_gesture()
        self.scene_model = scene_model
        for plot in scene_model.plot_items.values():
            # setRange 先发轴向范围信号；invert 也只发轴向信号。
            # updateMatrix 后另有 TransformChanged，三条路径都要刷新标注。
            view_box = plot.getViewBox()
            view_box.sigXRangeChanged.connect(self._axis_range_changed)
            view_box.sigYRangeChanged.connect(self._axis_range_changed)
            view_box.sigTransformChanged.connect(self._transform_changed)
        self._sync_items()

    def _axis_range_changed(self, view_box, *_args) -> None:
        # 轴向信号先只提交矩阵；真正的几何准备统一由 TransformChanged
        # 执行一次，避免一次 setRange 重复遍历全部绘制项。
        view_box.updateMatrix()

    def _transform_changed(self, *_args) -> None:
        self._prepare_devices()
        selected = self.selected
        if selected is not None and selected.anchor.value == "data":
            view_box = self.scene_model.plot_items[selected.plot_id].getViewBox()
            bounds = view_box.sceneBoundingRect()
            if any(
                not bounds.contains(self._scene_point(selected, point))
                for point in selected.points
            ):
                self.message.emit(
                    "数据锚标注已超出当前视图；画布锚位置不受范围变化影响"
                )
        self.view.viewport().update()

    def _prepare_devices(self) -> None:
        if self.scene_model is not None:
            # 范围回调与首次命中之间可能没有 paint；必须同步 ViewBox
            # 父子矩阵并立即重算标注缓存，不能依赖“稍后自然会重绘”。
            self.scene_model.prepare_preview_device(
                self.view.viewportTransform(),
                max(self.view.transform().m11(), 1e-6),
                self.view.viewport().devicePixelRatioF(),
            )

    def set_continuous(self, enabled: bool) -> None:
        self.continuous = bool(enabled)
        self.message.emit(
            "连续绘制已锁定" if self.continuous else "单次绘制：完成后回到选择"
        )

    def set_tool(self, tool: str) -> None:
        if tool not in TOOL_LABELS:
            raise ValueError(f"不支持工具 {tool}")
        # 每次激活/切换工具都从单次开始；锁定由工作台在 set_tool 后显式开启。
        self.continuous = False
        if self._editor is not None:
            self._commit_editor()
        if self.tool == "polyline" and self._polyline_points:
            self._finish_polyline()
        # 先落 tool 再 cancel：cancel 内的 changed 信号会让工作台按新工具
        # 回勾按钮；反过来会把旧工具按钮重新点亮。
        self.tool = tool
        self.cancel_gesture()
        self.message.emit(f"当前工具：{TOOL_LABELS[tool]}")
        self.view.viewport().update()

    def _sync_items(self) -> None:
        if self.scene_model is not None:
            self.scene_model.set_annotations(self.history.items)
        self.items = {
            item.annotation.id: item
            for item in getattr(self.scene_model, "_annotation_items", ())
        }
        self._prepare_devices()
        if self.selected_id and self.selected_id not in self.items:
            self.selected_id = ""
            self.selection_changed.emit(None)
        self.changed.emit()

    def _viewport_to_scene(self, position: QPointF) -> QPointF:
        """保留鼠标事件的亚像素坐标；QGraphicsView.mapToScene 只接受整数 QPoint。"""
        inverse, ok = self.view.viewportTransform().inverted()
        if ok:
            return inverse.map(position)
        return QPointF(self.view.mapToScene(position.toPoint()))

    def _canvas_size(self) -> tuple[float, float]:
        return (
            self.view.canvas.size.width_mm,
            self.view.canvas.size.height_mm,
        )

    def _scene_in_canvas(self, scene_point: QPointF) -> bool:
        width, height = self._canvas_size()
        return (
            -1e-9 <= scene_point.x() <= width + 1e-9
            and -1e-9 <= scene_point.y() <= height + 1e-9
        )

    def _in_plot(self, plot_id: str, scene_point: QPointF) -> bool:
        return (
            self.scene_model.plot_items[plot_id]
            .getViewBox()
            .sceneBoundingRect()
            .contains(scene_point)
        )

    def _start_point(self, position: QPointF) -> tuple[str, str, QPointF] | None:
        """起点归属：子图内为数据空间，页内空白为画布空间。"""

        data = self._data_point(position)
        scene_point = self._viewport_to_scene(position)
        if data is not None:
            return "data", data[0], scene_point
        if self._scene_in_canvas(scene_point):
            return "canvas", "", scene_point
        return None

    def _local_point(self, space: str, plot_id: str, scene_point: QPointF) -> QPointF:
        """场景 mm 按手势空间换算成数据坐标或画布归一化坐标。"""

        if space == "canvas":
            return self._canvas_local(scene_point)
        view_box = self.scene_model.plot_items[plot_id].getViewBox()
        return view_box.mapSceneToView(scene_point)

    def _canvas_local(self, scene_point: QPointF) -> QPointF:
        """场景 mm → 画布归一化坐标；越界按页面边界收敛。"""

        width, height = self._canvas_size()
        return QPointF(
            min(1.0, max(0.0, scene_point.x() / width)),
            min(1.0, max(0.0, scene_point.y() / height)),
        )

    def _annotation_count(self, plot_id: str) -> int:
        return sum(1 for item in self.history.items if item.plot_id == plot_id)

    def _limit_message(self, plot_id: str) -> str:
        if plot_id:
            return f"每个子图最多 {MAX_ANNOTATIONS_PER_PLOT} 条标注"
        return f"画布最多 {MAX_ANNOTATIONS_PER_PLOT} 条标注"

    def _limit_reached(self, plot_id: str) -> bool:
        """新增标注前统一预检，避免 history.add 抛异常打断 Qt 事件。"""
        if self._annotation_count(plot_id) < MAX_ANNOTATIONS_PER_PLOT:
            return False
        self.message.emit(self._limit_message(plot_id))
        return True

    def _announce_degraded(self) -> None:
        self.message.emit("已跨出子图，整条标注按画布锚创建")

    def _constrained_scene_point(
        self,
        kind: str,
        start_scene: QPointF,
        end_scene: QPointF,
        *,
        shift: bool,
    ) -> QPointF:
        """在屏幕空间约束方向/比例，再逆映射回场景 mm；两个空间共用。"""

        if not shift:
            return QPointF(end_scene)
        viewport_transform = self.view.viewportTransform()
        constrained = _constrain_point(
            kind,
            viewport_transform.map(start_scene),
            viewport_transform.map(end_scene),
            shift=True,
        )
        return self._viewport_to_scene(constrained)

    def _data_point(self, position: QPointF) -> tuple[str, QPointF] | None:
        if self.scene_model is None:
            return None
        scene_point = self._viewport_to_scene(position)
        for plot_id, item in self.scene_model.plot_items.items():
            if item.getViewBox().sceneBoundingRect().contains(scene_point):
                return plot_id, item.getViewBox().mapSceneToView(scene_point)
        return None

    def _scene_point(
        self, item: ReportAnnotation, point: tuple[float, float]
    ) -> QPointF:
        value = QPointF(*point)
        if item.anchor.value == "canvas":
            return QPointF(
                value.x() * self.view.canvas.size.width_mm,
                value.y() * self.view.canvas.size.height_mm,
            )
        view = self.scene_model.plot_items[item.plot_id].getViewBox()
        return view.mapViewToScene(value)

    def _converted_anchor_points(
        self, item: ReportAnnotation, anchor: str
    ) -> tuple[tuple[tuple[float, float], ...] | None, str]:
        """预检锚转换；目标裁剪会隐藏标注时拒绝且不写历史。"""

        graphics = self.items.get(item.id)
        bounds = (
            graphics.sceneBoundingRect()
            if graphics is not None
            else self._item_scene_rect(item)
        )
        if anchor == "canvas":
            width = self.view.canvas.size.width_mm
            height = self.view.canvas.size.height_mm
            target = QRectF(0.0, 0.0, width, height)
            points: list[tuple[float, float]] = []
            for point in item.points:
                scene = self._scene_point(item, point)
                x, y = scene.x() / width, scene.y() / height
                if not (-1e-9 <= x <= 1.0 + 1e-9 and -1e-9 <= y <= 1.0 + 1e-9):
                    return None, "数据锚标注超出画布，不能切换为画布锚；请先调整视图"
                points.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
        else:
            if not item.plot_id:
                return None, "画布标注不绑定子图，不能切换为数据锚"
            plot = self.scene_model.plot_items.get(item.plot_id)
            if plot is None:
                return None, "目标子图不在当前快照中，不能切换为数据锚"
            view_box = plot.getViewBox()
            target = view_box.sceneBoundingRect()
            points = [
                _xy(view_box.mapSceneToView(self._scene_point(item, point)))
                for point in item.points
            ]
        if not target.adjusted(-1e-7, -1e-7, 1e-7, 1e-7).contains(bounds):
            return (
                None,
                "目标锚定区域会裁剪当前标注，不能切换；请先调整视图或版框",
            )
        return tuple(points), ""

    def switch_anchor(self, anchor: str) -> bool:
        """按当前画面位置切换锚定；整个点集只提交一步，失败不改历史。"""

        item = self.selected
        if item is None or anchor not in {"data", "canvas"}:
            return False
        if item.anchor.value == anchor:
            if self._editor is not None:
                self._commit_editor()
            return True
        points, reason = self._converted_anchor_points(item, anchor)
        if points is None:
            self.message.emit(reason)
            self.selection_changed.emit(item)
            return False
        if self._editor is not None:
            # 先确认目标裁剪不会隐藏标注，失败时保留未提交文字和全部历史。
            self._commit_editor()
            item = self.selected
            if item is None:
                return False
        self.history = self.history.update(
            item.id,
            coordinate_space=anchor,
            anchor=anchor,
            points=points,
        )
        self._sync_items()
        self.selection_changed.emit(self.selected)
        self.message.emit(
            "已切换为数据锚：跟随数据点"
            if anchor == "data"
            else "已切换为画布锚：固定在画布"
        )
        return True

    def _item_scene_rect(self, item: ReportAnnotation) -> QRectF:
        points = tuple(self._scene_point(item, point) for point in item.points)
        if item.kind == "text":
            graphics = self.items.get(item.id)
            px_per_mm = (
                graphics.device_px_per_mm
                if graphics is not None and graphics.device_px_per_mm is not None
                else max(self.view.transform().m11(), 1e-6)
            )
            _lines, left, top, width, height, _line_height = annotation_text_layout(
                item,
                px_per_mm,
            )
            padding = (
                graphics.text_padding_mm()
                if graphics is not None and graphics.device_px_per_mm is not None
                else max(1.0, 2.0 / px_per_mm)
            )
            return QRectF(
                points[0].x() + left,
                points[0].y() + top,
                width,
                height,
            ).adjusted(-padding, -padding, padding, padding)
        rect = QRectF(points[0], points[-1]).normalized()
        for point in points[1:-1]:
            rect = rect.united(QRectF(point, point))
        return rect

    def _is_clipped(self, graphics, scene_point: QPointF) -> bool:
        """控制器命中也必须服从所有 ItemClipsChildrenToShape 祖先。"""
        viewport = self.view.viewportTransform()
        tolerance_x = 0.5 / max(abs(viewport.m11()), 1e-9)
        tolerance_y = 0.5 / max(abs(viewport.m22()), 1e-9)
        parent = graphics.parentItem()
        while parent is not None:
            if parent.flags() & QGraphicsItem.GraphicsItemFlag.ItemClipsChildrenToShape:
                # 鼠标位置是整数视口像素；逆映射可能落在可见像素中心之外
                # 半个像素，裁剪边界需保留这一量化容差。
                clip_rect = (
                    parent.mapToScene(parent.shape())
                    .boundingRect()
                    .adjusted(-tolerance_x, -tolerance_y, tolerance_x, tolerance_y)
                )
                if not clip_rect.contains(scene_point):
                    return True
            parent = parent.parentItem()
        return False

    def hit_item(self, position: QPointF) -> ReportAnnotation | None:
        scene_point = self._viewport_to_scene(position)
        # 后创建的标注优先；同一位置也优先命中文字。
        for item in reversed(self.history.items):
            if not item.visible:
                continue
            graphics = self.items.get(item.id)
            if graphics is not None and not graphics.has_visible_ink():
                continue
            rect = (
                graphics.sceneBoundingRect()
                if graphics is not None
                else self._item_scene_rect(item)
            )
            if not rect.contains(scene_point):
                continue
            if graphics is not None and self._is_clipped(graphics, scene_point):
                continue
            if (
                item.kind in {"ellipse", "line", "polyline", "target"}
                and graphics is not None
            ):
                if not graphics.mapToScene(graphics.shape()).contains(scene_point):
                    continue
            return item
        return None

    def handle_rects(self) -> dict[str, QRectF]:
        item = self.selected
        if item is None or item.kind in {"text", "target"}:
            return {}
        rect = self.view.mapFromScene(self._item_scene_rect(item)).boundingRect()
        size = 9.0
        points = (
            {
                f"vertex-{index}": self.view.mapFromScene(
                    self._scene_point(item, point)
                )
                for index, point in enumerate(item.points)
            }
            if item.kind == "polyline"
            else {
                "tl": rect.topLeft(),
                "tr": rect.topRight(),
                "br": rect.bottomRight(),
                "bl": rect.bottomLeft(),
            }
        )
        return {
            name: QRectF(point.x() - size / 2, point.y() - size / 2, size, size)
            for name, point in points.items()
        }

    def hit_handle(self, position: QPointF) -> str:
        for name, rect in self.handle_rects().items():
            if rect.contains(position):
                return name
        return ""

    def handle_press(self, event) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        position = event.position()
        if self.tool == "text":
            hit = self.hit_item(position)
            if hit is not None and hit.kind == "text":
                self._show_editor(hit, hit.points[0], existing=True)
            else:
                plan = self._start_point(position)
                if plan is None:
                    return False
                space, plot_id, scene_point = plan
                if space == "data":
                    self._show_editor(
                        None,
                        self._local_point("data", plot_id, scene_point),
                        existing=False,
                        plot_id=plot_id,
                    )
                else:
                    self._show_editor(
                        None,
                        None,
                        existing=False,
                        plot_id="",
                        scene_point=scene_point,
                    )
            return True
        if self.tool == "polyline":
            plan = self._start_point(position)
            if plan is None:
                return False
            space, plot_id, scene_point = plan
            if self._polyline_points:
                # 跨到其它子图或空白：整条折线改记画布坐标，宿主保留起点子图。
                if self._polyline_space == "data" and (
                    space == "canvas" or plot_id != self._polyline_plot_id
                ):
                    self._polyline_space = "canvas"
                    self._polyline_degraded = True
            else:
                self._polyline_space = space
                self._polyline_plot_id = plot_id
            self._preview_tail = scene_point
            self._gesture = _Gesture(
                "polyline-add",
                kind="polyline",
                start_scene=scene_point,
                start_position=scene_point,
                plot_id=self._polyline_plot_id,
                space=self._polyline_space,
            )
            self._polyline_points = (*self._polyline_points, scene_point)
            return True
        if self.tool == "sketch":
            plan = self._start_point(position)
            if plan is None:
                return False
            space, plot_id, scene_point = plan
            self._gesture = _Gesture(
                "sketch",
                kind="sketch",
                start_scene=scene_point,
                start_position=scene_point,
                plot_id=plot_id,
                space=space,
            )
            self._sketch_plot_id = plot_id
            self._sketch_space = space
            self._sketch_degraded = False
            self._sketch_points = (QPointF(position),)
            self.view.viewport().update()
            return True
        if self.tool in DRAW_TOOLS:
            plan = self._start_point(position)
            if plan is None:
                return False
            space, plot_id, start_scene = plan
            start_local = self._local_point(space, plot_id, start_scene)
            self._gesture = _Gesture(
                "draw",
                kind=self.tool,
                start_scene=start_scene,
                start_position=start_local,
                plot_id=plot_id,
                space=space,
            )
            self._draft_points = (start_local, start_local)
            self.draft = (self.tool, start_local, start_local)
            self._draft_space = space
            return True
        if self.tool != "select":
            return False
        if self.selected is not None:
            corner = self.hit_handle(position)
            if corner:
                hit = self.selected
                if (
                    hit.kind == "polyline"
                    and corner.startswith("vertex-")
                    and event.modifiers() & Qt.KeyboardModifier.AltModifier
                ):
                    index = int(corner.removeprefix("vertex-"))
                    if len(hit.points) > 2:
                        points = (*hit.points[:index], *hit.points[index + 1 :])
                        self.history = self.history.update(hit.id, points=points)
                        self._sync_items()
                        self.selection_changed.emit(self.selected)
                        self.message.emit("已删除折线顶点")
                    else:
                        self.message.emit("折线至少保留两个顶点")
                    return True
                self._gesture = _Gesture(
                    "vertex" if corner.startswith("vertex-") else "resize",
                    annotation_id=hit.id,
                    corner=corner,
                    start_scene=self._viewport_to_scene(position),
                    start_points=hit.points,
                    plot_id=hit.plot_id,
                )
                return True
        hit = self.hit_item(position)
        if hit is None:
            if self.selected_id:
                self.selected_id = ""
                self.selection_changed.emit(None)
                self.view.viewport().update()
            return False
        if hit.id != self.selected_id:
            self.selected_id = hit.id
            self.selection_changed.emit(hit)
            self.view.viewport().update()
            return True
        corner = self.hit_handle(position)
        self._gesture = _Gesture(
            "resize" if corner else "move",
            annotation_id=hit.id,
            corner=corner,
            start_scene=self._viewport_to_scene(position),
            start_points=hit.points,
            plot_id=hit.plot_id,
        )
        return True

    def handle_double_click(self, event) -> bool:
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if self.tool == "polyline":
            self._drop_duplicate_tail()
            if len(self._polyline_points) >= 2:
                self._finish_polyline()
                return True
            # 0/1 点：本次双击首击留下的无效单点。命中已有折线时按
            # 「双击加点」处理，保住粘性模式下完成折线后立即加点的入口。
            hit = self.hit_item(event.position())
            if hit is not None and hit.kind == "polyline":
                self.cancel_gesture()
                points = self._insert_polyline_vertex(hit, event.position())
                if points is not None:
                    self.history = self.history.update(hit.id, points=points)
                    self.selected_id = hit.id
                    self._sync_items()
                    self.selection_changed.emit(self.selected)
                    self.message.emit("已在最近线段插入折线顶点")
                return True
            self._finish_polyline()
            self.view.viewport().update()
            return True
        hit = self.hit_item(event.position())
        if hit is None:
            return False
        if hit.kind == "polyline":
            if self.tool != "select":
                return False
            points = self._insert_polyline_vertex(hit, event.position())
            if points is not None:
                self.history = self.history.update(hit.id, points=points)
                self.selected_id = hit.id
                self._sync_items()
                self.selection_changed.emit(self.selected)
                self.message.emit("已在最近线段插入折线顶点")
                return True
            return False
        if hit.kind != "text":
            return False
        self.cancel_gesture()
        self.selected_id = hit.id
        self.selection_changed.emit(hit)
        self._show_editor(hit, hit.points[0], existing=True)
        self.view.viewport().update()
        return True

    def _drop_duplicate_tail(self) -> None:
        """双击首击的 press/release 会在同一位置落下两枚顶点；按视口 2px 去重。"""

        transform = self.view.viewportTransform()
        points = list(self._polyline_points)
        while len(points) >= 2:
            tail = transform.map(points[-1])
            previous = transform.map(points[-2])
            if math.hypot(tail.x() - previous.x(), tail.y() - previous.y()) > 2.0:
                break
            points.pop()
        self._polyline_points = tuple(points)

    def _insert_polyline_vertex(
        self, item: ReportAnnotation, position: QPointF
    ) -> tuple[tuple[float, float], ...] | None:
        if len(item.points) >= MAX_POLYLINE_POINTS:
            self.message.emit(f"折线最多 {MAX_POLYLINE_POINTS} 个顶点，无法继续插入")
            return None
        scene_point = self._viewport_to_scene(position)
        if item.anchor.value == "canvas":
            current = self._canvas_local(scene_point)
            width, height = self._canvas_size()
            local = [QPointF(*point) for point in item.points]

            def to_scene(point: QPointF) -> QPointF:
                return QPointF(point.x() * width, point.y() * height)

        else:
            view = self.scene_model.plot_items[item.plot_id].getViewBox()
            current = view.mapSceneToView(scene_point)
            local = [QPointF(*point) for point in item.points]
            to_scene = view.mapViewToScene
        best: tuple[float, int, QPointF] | None = None
        for index, (start, end) in enumerate(zip(local, local[1:], strict=False)):
            delta = end - start
            length_sq = delta.x() ** 2 + delta.y() ** 2
            ratio = (
                0.0
                if length_sq <= 1e-18
                else (
                    (current - start).x() * delta.x()
                    + (current - start).y() * delta.y()
                )
                / length_sq
            )
            ratio = min(1.0, max(0.0, ratio))
            local_nearest = start + delta * ratio
            nearest = to_scene(local_nearest)
            distance = (
                QPointF(self.view.mapFromScene(nearest)) - position
            ).manhattanLength()
            if best is None or distance < best[0]:
                best = (distance, index, local_nearest)
        if best is None or best[0] > 8.0:
            return None
        _distance, index, point = best
        return (*item.points[: index + 1], _xy(point), *item.points[index + 1 :])

    def handle_move(self, event) -> bool:
        if self._gesture is None:
            return False
        gesture = self._gesture
        scene_point = self._viewport_to_scene(event.position())
        item = next(
            (item for item in self.history.items if item.id == gesture.annotation_id),
            None,
        )
        if gesture.mode == "polyline-add":
            scene_point = self._viewport_to_scene(event.position())
            if not self._scene_in_canvas(scene_point):
                return True
            if self._polyline_space == "data" and not self._in_plot(
                self._polyline_plot_id, scene_point
            ):
                self._polyline_space = "canvas"
                self._polyline_degraded = True
            self._preview_tail = scene_point
        elif gesture.mode == "draw":
            scene_point = self._viewport_to_scene(event.position())
            if not self._scene_in_canvas(scene_point):
                return True
            if gesture.space == "data" and not self._in_plot(
                gesture.plot_id, scene_point
            ):
                gesture.space = "canvas"
                gesture.degraded = True
            end_scene = self._constrained_scene_point(
                gesture.kind,
                gesture.start_scene,
                scene_point,
                shift=bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier),
            )
            start_local = self._local_point(
                gesture.space, gesture.plot_id, gesture.start_scene
            )
            end_local = self._local_point(gesture.space, gesture.plot_id, end_scene)
            self._draft_end_scene = end_scene
            self._draft_points = (start_local, end_local)
            self.draft = (gesture.kind, start_local, end_local)
            self._draft_space = gesture.space
        elif gesture.mode == "sketch":
            scene_point = self._viewport_to_scene(event.position())
            if not self._scene_in_canvas(scene_point):
                # 页外不采样也不冻结；回到页内可以继续接笔。
                return True
            if gesture.space == "data" and not self._in_plot(
                gesture.plot_id, scene_point
            ):
                gesture.space = "canvas"
                self._sketch_degraded = True
            point = QPointF(event.position())
            last = (
                self._sketch_points[-1]
                if self._sketch_points
                else QPointF(event.position())
            )
            if math.hypot(point.x() - last.x(), point.y() - last.y()) >= 2.0:
                if len(self._sketch_points) < SKETCH_MAX_POINTS:
                    self._sketch_points = (*self._sketch_points, point)
                self.view.viewport().update()
        elif item is not None:
            points = self._gesture_points(item, gesture, scene_point)
            if points is not None:
                self.history = self.history.begin_batch().update(item.id, points=points)
                self._sync_items()
        self.view.viewport().update()
        return True

    def _gesture_points(self, item, gesture: _Gesture, scene_point: QPointF):
        start = gesture.start_points
        if gesture.mode in {"resize", "vertex"}:
            if gesture.corner.startswith("vertex-"):
                index = int(gesture.corner.removeprefix("vertex-"))
            else:
                index = {"tl": 0, "tr": 1, "br": 1, "bl": 0}[gesture.corner]
            if item.anchor.value == "canvas":
                # 与整体拖动同一套裁剪：越界点会被 DTO 校验拒绝，
                # 而该异常会被 Qt 虚函数吞掉，表现为手势静默失效。
                point = self._canvas_local(scene_point)
            else:
                view = self.scene_model.plot_items.get(item.plot_id)
                if view is None:
                    return None
                point = view.getViewBox().mapSceneToView(scene_point)
            if (
                gesture.corner in {"tl", "tr", "br", "bl"}
                and item.kind in {"rect", "ellipse"}
                and len(start) >= 2
            ):
                # 视觉角与两个存储端点解耦：tr/bl 必须同时改左右与上下两个
                # 端点，否则拖右上角只移动一个点，矩形会塌成零高。方向随
                # 坐标空间变化（数据锚 y 向上，画布锚 y 向下）。
                xs = [start[0][0], start[1][0]]
                ys = [start[0][1], start[1][1]]
                left = 0 if xs[0] <= xs[1] else 1
                right = 1 - left
                if item.anchor.value == "canvas":
                    top = 0 if ys[0] <= ys[1] else 1
                else:
                    top = 0 if ys[0] >= ys[1] else 1
                bottom = 1 - top
                x_slot = right if gesture.corner in {"tr", "br"} else left
                y_slot = top if gesture.corner in {"tl", "tr"} else bottom
                moved = [[xs[0], ys[0]], [xs[1], ys[1]]]
                moved[x_slot][0] = point.x()
                moved[y_slot][1] = point.y()
                # 不重排存储顺序：渲染/命中都按 AABB 归一化，保留原始
                # 拖拽方向可避免既有“越界收敛到页面边界”语义变化。
                return ((moved[0][0], moved[0][1]), (moved[1][0], moved[1][1]))
            changed = list(start)
            changed[index] = (point.x(), point.y())
            return tuple(changed)
        if item.anchor.value == "canvas":
            delta = (
                (scene_point.x() - gesture.start_scene.x())
                / self.view.canvas.size.width_mm,
                (scene_point.y() - gesture.start_scene.y())
                / self.view.canvas.size.height_mm,
            )
        else:
            view = self.scene_model.plot_items[item.plot_id].getViewBox()
            current = view.mapSceneToView(scene_point)
            origin = view.mapSceneToView(gesture.start_scene)
            delta = (current.x() - origin.x(), current.y() - origin.y())
        points = tuple((x + delta[0], y + delta[1]) for x, y in start)
        # 画布锚不允许移出 [0,1]；整组平移碰到边界时保持原手势，不产生非法 DTO。
        if item.anchor.value == "canvas" and any(
            not (0 <= x <= 1 and 0 <= y <= 1) for x, y in points
        ):
            return None
        return points

    def handle_release(self, event) -> bool:
        gesture = self._gesture
        if gesture is None:
            return False
        self._gesture = None
        if gesture.mode in {"move", "resize", "vertex"}:
            self.history = self.history.end_batch()
        elif gesture.mode == "polyline-add":
            scene_point = self._viewport_to_scene(event.position())
            if self._scene_in_canvas(scene_point):
                if self._polyline_space == "data" and not self._in_plot(
                    self._polyline_plot_id, scene_point
                ):
                    self._polyline_space = "canvas"
                    self._polyline_degraded = True
                if (
                    not self._polyline_points
                    or (scene_point - self._polyline_points[-1]).manhattanLength()
                    > 1e-9
                ):
                    if len(self._polyline_points) >= MAX_POLYLINE_POINTS:
                        self.message.emit(
                            f"折线最多 {MAX_POLYLINE_POINTS} 个顶点，已结束"
                        )
                        self._finish_polyline()
                        self._sync_items()
                        return True
                    self._polyline_points = (*self._polyline_points, scene_point)
        elif gesture.mode == "draw":
            scene_point = self._viewport_to_scene(event.position())
            if self._scene_in_canvas(scene_point):
                if gesture.space == "data" and not self._in_plot(
                    gesture.plot_id, scene_point
                ):
                    gesture.space = "canvas"
                    gesture.degraded = True
                end_scene = self._constrained_scene_point(
                    gesture.kind,
                    gesture.start_scene,
                    scene_point,
                    shift=bool(
                        event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                    ),
                )
            else:
                # 松手在页面外：沿用最后一次页内草稿，避免整笔作废。
                end_scene = (
                    self._draft_end_scene
                    if self._draft_end_scene is not None
                    else gesture.start_scene
                )
            start_local = self._local_point(
                gesture.space, gesture.plot_id, gesture.start_scene
            )
            end_local = self._local_point(gesture.space, gesture.plot_id, end_scene)
            self.draft = None
            self._draft_points = ()
            self._draft_end_scene = None
            delta = end_scene - gesture.start_scene
            is_target = gesture.kind == "target"
            viewport_transform = self.view.viewportTransform()
            moved = (
                viewport_transform.map(end_scene)
                - viewport_transform.map(gesture.start_scene)
            ).manhattanLength() >= 3.0
            valid_area = abs(delta.x()) > 1e-9 and abs(delta.y()) > 1e-9
            if is_target or (
                moved and (valid_area or gesture.kind in {"arrow", "line"})
            ):
                if self._limit_reached(gesture.plot_id):
                    self._sync_items()
                    return True
                annotation = ReportAnnotation.create(
                    gesture.kind,
                    (_xy(start_local),)
                    if is_target
                    else (_xy(start_local), _xy(end_local)),
                    plot_id=gesture.plot_id,
                    coordinate_space=gesture.space,
                    anchor=gesture.space,
                    **self.style.for_kind(gesture.kind),
                )
                self.history = self.history.add(annotation)
                self.selected_id = annotation.id
                self.selection_changed.emit(annotation)
                if not self.continuous:
                    self.tool = "select"
                if gesture.degraded:
                    self._announce_degraded()
        elif gesture.mode == "sketch":
            points = self._sketch_points
            self._sketch_points = ()
            self.view.viewport().update()
            scene_point = self._viewport_to_scene(event.position())
            if self._scene_in_canvas(scene_point):
                if gesture.space == "data" and not self._in_plot(
                    gesture.plot_id, scene_point
                ):
                    gesture.space = "canvas"
                    self._sketch_degraded = True
                end = QPointF(event.position())
                if (
                    not points
                    or math.hypot(
                        end.x() - points[-1].x(), end.y() - points[-1].y()
                    )
                    >= 1.0
                ):
                    points = (*points, end)
            result = recognize_sketch([(point.x(), point.y()) for point in points])
            if result.kind == "none":
                self.message.emit(result.reason or "未生成标注")
                self._sync_items()
                return True
            if self._limit_reached(gesture.plot_id):
                self._sync_items()
                return True
            if gesture.space == "data":
                view_box = self.scene_model.plot_items[
                    gesture.plot_id
                ].getViewBox()
                mapped = tuple(
                    _xy(
                        view_box.mapSceneToView(
                            self._viewport_to_scene(QPointF(x, y))
                        )
                    )
                    for x, y in result.points
                )
            else:
                mapped = tuple(
                    _xy(
                        self._canvas_local(
                            self._viewport_to_scene(QPointF(x, y))
                        )
                    )
                    for x, y in result.points
                )
            annotation = ReportAnnotation.create(
                result.kind,
                mapped,
                plot_id=gesture.plot_id,
                coordinate_space=gesture.space,
                anchor=gesture.space,
                **self.style.for_kind(result.kind),
            )
            self.history = self.history.add(annotation)
            self.selected_id = annotation.id
            self.selection_changed.emit(annotation)
            self.message.emit(self._sketch_message(result))
            if self._sketch_degraded:
                self._announce_degraded()
            if not self.continuous:
                self.tool = "select"
        self._sync_items()
        return True

    def _sketch_message(self, result: SketchResult) -> str:
        """自由标记的唯一播报文案；P0 不承诺「可转换」。"""

        if result.kind == "polyline":
            return "未识别为标准形状，已保留为折线"
        return f"已识别：{result.label}"

    def _finish_polyline(self) -> bool:
        if len(self._polyline_points) < 2:
            self.message.emit("折线至少需要两个顶点")
            return False
        space = self._polyline_space
        plot_id = self._polyline_plot_id
        if self._limit_reached(plot_id):
            self.cancel_gesture()
            return False
        points = tuple(
            _xy(self._local_point(space, plot_id, point))
            for point in self._polyline_points
        )
        annotation = ReportAnnotation.create(
            "polyline",
            points,
            plot_id=plot_id,
            coordinate_space=space,
            anchor=space,
            **self.style.for_kind("polyline"),
        )
        self.history = self.history.add(annotation)
        self.selected_id = annotation.id
        self.selection_changed.emit(annotation)
        if not self.continuous:
            self.tool = "select"
        degraded = self._polyline_degraded
        self._polyline_points = ()
        self._polyline_plot_id = ""
        self._polyline_space = "data"
        self._polyline_degraded = False
        self._preview_tail = None
        self.draft = None
        self._draft_points = ()
        self._sync_items()
        self.message.emit("折线已完成")
        if degraded:
            self._announce_degraded()
        return True

    def _scene_point_for_draft(self, plot_id: str, point: QPointF) -> QPointF:
        return self.scene_model.plot_items[plot_id].getViewBox().mapViewToScene(point)

    def cancel_gesture(self) -> None:
        if self._gesture is not None:
            if self._gesture.mode in {"move", "resize", "vertex"}:
                self.history = self.history.cancel_batch()
            self._gesture = None
        self.draft = None
        self._draft_points = ()
        self._draft_space = "data"
        self._draft_end_scene = None
        self._sketch_points = ()
        self._sketch_space = "data"
        self._sketch_plot_id = ""
        self._sketch_degraded = False
        self._polyline_points = ()
        self._polyline_plot_id = ""
        self._polyline_space = "data"
        self._polyline_degraded = False
        self._preview_tail = None
        self._sync_items()

    def _show_editor(
        self,
        item: ReportAnnotation | None,
        point,
        *,
        existing: bool,
        plot_id: str = "",
        scene_point: QPointF | None = None,
    ) -> None:
        if self._editor is not None:
            self._commit_editor()
        self._editor_new = not existing
        self._editor_id = item.id if item is not None else ""
        self._editor_plot_id = plot_id or (item.plot_id if item is not None else "")
        if item is not None:
            editor_scene = self._scene_point(item, point)
        elif scene_point is not None:
            editor_scene = scene_point
        else:
            editor_scene = self._scene_point_for_draft(plot_id, point)
        self._editor_point = editor_scene
        editor = QPlainTextEdit(self.view.viewport())
        editor.setMaximumHeight(90)
        editor.setTabChangesFocus(True)
        editor.setPlaceholderText(
            "输入标注文字；Enter 提交，Shift+Enter 换行，Esc 取消"
        )
        editor.setPlainText(item.text if item is not None else "")
        editor.setAccessibleName("标注文字就地输入")
        position = self.view.mapFromScene(self._editor_point)
        editor.move(round(position.x()) + 4, round(position.y()) - 18)
        editor.resize(260, 58)
        editor.installEventFilter(self)
        self._editor = editor
        editor.show()
        editor.setFocus()
        editor.selectAll()

    def eventFilter(self, obj, event) -> bool:
        if obj is not self._editor:
            return False
        if event.type() == QEvent.Type.ShortcutOverride:
            key = event.key()
            if key in {*TOOL_KEYS, Qt.Key.Key_Delete} and not event.modifiers():
                event.accept()
                return True
        if event.type() == QEvent.Type.FocusOut:
            self._commit_editor()
            return False
        if event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                event.accept()
                self._cancel_editor()
                return True
            if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}:
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    return False
                event.accept()
                self._commit_editor()
                return True
            # Del 在编辑器中只删除字符，不得级联删除整条标注。
            if event.key() == Qt.Key.Key_Delete and not event.modifiers():
                self._editor.keyPressEvent(event)
                return True
        return False

    def _close_editor(self) -> None:
        editor = self._editor
        self._editor = None
        if editor is not None:
            editor.hide()
            editor.deleteLater()
        self.view.setFocus()

    def _cancel_editor(self) -> None:
        if self._editor is None:
            return
        self._editor_closing = True
        try:
            self._close_editor()
        finally:
            self._editor_closing = False
        self.message.emit("已取消文字输入")

    def _commit_editor(self) -> None:
        editor = self._editor
        if editor is None or self._editor_closing:
            return
        text = editor.toPlainText().strip()
        old_id, new, plot_id, point = (
            self._editor_id,
            self._editor_new,
            self._editor_plot_id,
            self._editor_point,
        )
        self._editor_closing = True
        try:
            self._close_editor()
        finally:
            self._editor_closing = False
        if text:
            if new:
                if self._limit_reached(plot_id):
                    self._editor_new = False
                    self._editor_id = ""
                    self._sync_items()
                    return
                annotation = ReportAnnotation.create(
                    "text",
                    (
                        (
                            point.x() / self.view.canvas.size.width_mm,
                            point.y() / self.view.canvas.size.height_mm,
                        ),
                    ),
                    plot_id=plot_id,
                    coordinate_space="canvas",
                    text=text,
                    **self.style.for_kind("text"),
                )
                self.history = self.history.add(annotation)
                self.selected_id = annotation.id
            else:
                self.history = self.history.update(old_id, text=text)
            self.selection_changed.emit(self.selected)
            self.continuous = False
            self.tool = "select"
        elif not new and old_id:
            self.history = self.history.remove(old_id)
            self.selected_id = ""
            self.selection_changed.emit(None)
        self._editor_new = False
        self._editor_id = ""
        self._sync_items()
        self.message.emit("文字已提交" if text else "空文字未生成标注")

    def update_selected(self, **changes) -> None:
        if self.selected is None:
            return
        self.history = self.history.update(self.selected_id, **changes)
        self._sync_items()
        self.selection_changed.emit(self.selected)

    def apply_preset(self, preset_id: str) -> None:
        if self.selected is None or preset_id not in PRESET_BY_ID:
            return
        values = dict(PRESET_BY_ID[preset_id])
        # 预设只改样式；文字内容只能通过就地输入或属性框修改。
        values.pop("text", None)
        if self.selected.kind not in {"rect", "ellipse"}:
            values.pop("fill_color", None)
            values.pop("fill_alpha", None)
        self.update_selected(**values, preset_id=preset_id)

    def delete_selected(self) -> bool:
        if self.selected is None:
            return False
        self.history = self.history.remove(self.selected_id)
        self.selected_id = ""
        self.selection_changed.emit(None)
        self._sync_items()
        return True

    def undo(self) -> None:
        if self._editor is not None:
            self._cancel_editor()
        self.cancel_gesture()
        self.history = self.history.undo()
        self._sync_items()
        self.selection_changed.emit(self.selected)

    def redo(self) -> None:
        if self._editor is not None:
            self._cancel_editor()
        self.cancel_gesture()
        self.history = self.history.redo()
        self._sync_items()
        self.selection_changed.emit(self.selected)

    def key_press(self, event: QKeyEvent) -> bool:
        if self._editor is not None:
            return False
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers == Qt.KeyboardModifier.ControlModifier:
            if event.key() == Qt.Key.Key_Z:
                self.undo()
                return True
            if event.key() == Qt.Key.Key_Y:
                self.redo()
                return True
        if (
            modifiers
            == (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
            and event.key() == Qt.Key.Key_Z
        ):
            self.redo()
            return True
        if modifiers == Qt.KeyboardModifier.NoModifier:
            if event.key() == Qt.Key.Key_Delete or event.key() == Qt.Key.Key_Backspace:
                if self.delete_selected():
                    return True
            tools = TOOL_KEYS
            if event.key() in tools:
                self.set_tool(tools[event.key()])
                return True
            if (
                event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}
                and self.tool == "polyline"
                and self._polyline_points
            ):
                self._finish_polyline()
                return True
            if event.key() == Qt.Key.Key_Escape:
                # 先切工具再取消：cancel 发出的 changed 让工作台按新工具
                # 回勾按钮，否则旧工具按钮会保持点亮。
                was_locked = self.continuous
                self.continuous = False
                self.tool = "select"
                self.cancel_gesture()
                if was_locked:
                    self.message.emit("连续绘制已解除")
                return True
            if (
                event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}
                and self.selected
                and self.selected.kind == "text"
            ):
                self._show_editor(self.selected, self.selected.points[0], existing=True)
                return True
        return False
