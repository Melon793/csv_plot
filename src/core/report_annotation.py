"""导出工作台的报告标注模型与命令历史（零 Qt 依赖）。

数据锚点使用子图数据坐标；画布锚点使用整张导出画布的归一化坐标。
两种点集由 ``coordinate_space`` 明确区分，并与 ``anchor`` 强制一致。
几何和样式均为不可变值；一次手势可通过批量事务只生成一条历史记录。
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Any

ANNOTATION_KINDS = ("text", "rect", "ellipse", "line", "arrow", "polyline", "target")
MAX_ANNOTATIONS_PER_PLOT = 200
MAX_POLYLINE_POINTS = 64
MAX_TEXT_LENGTH = 500
MAX_UNDO_STEPS = 50

DEFAULT_STROKE_COLOR = "#1658DB"
DEFAULT_STROKE_WIDTH_PT = 1.0
DEFAULT_STROKE_ALPHA = 255
DEFAULT_FONT_SIZE_PT = 12.0
DEFAULT_FILL_ALPHA = 64
DEFAULT_MARKER_SIZE_PT = 8.0

STROKE_WIDTH_RANGE_PT = (0.0, 8.0)
FONT_SIZE_RANGE_PT = (8.0, 48.0)
MARKER_SIZE_RANGE_PT = (2.0, 32.0)
ALPHA_RANGE = (0, 255)

# 「当前样式」允许同步的字段；几何、可见性与 preset_id 一律不在其中。
STYLE_FIELDS = frozenset(
    {
        "stroke_color",
        "stroke_width_pt",
        "stroke_dash",
        "stroke_alpha",
        "fill_color",
        "fill_alpha",
        "font_size_pt",
        "font_bold",
    }
)

_MIN_POINTS = {
    "text": 1,
    "target": 1,
    "rect": 2,
    "ellipse": 2,
    "line": 2,
    "arrow": 2,
    "polyline": 2,
}
_MAX_POINTS = {
    "text": 1,
    "target": 1,
    "rect": 2,
    "ellipse": 2,
    "line": 2,
    "arrow": 2,
    "polyline": MAX_POLYLINE_POINTS,
}
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_STROKE_DASHES = frozenset({"solid", "dash", "dot"})


class CoordinateSpace(StrEnum):
    DATA = "data"
    CANVAS = "canvas"


class AnnotationAnchor(StrEnum):
    DATA = "data"
    CANVAS = "canvas"


def new_annotation_id() -> str:
    return uuid.uuid4().hex[:16]


def minimum_points(kind: str) -> int:
    return _MIN_POINTS.get(kind, 1)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限数")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} 必须是有限数") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数")
    return number


def _bounded_number(value: object, name: str, limits: tuple[float, float]) -> float:
    return min(max(_number(value, name), limits[0]), limits[1])


def _safe_number(value: object, fallback: float, limits: tuple[float, float]) -> float:
    try:
        return _bounded_number(value, "", limits)
    except ValueError:
        return fallback


def _safe_int(value: object, fallback: int, limits: tuple[int, int]) -> int:
    try:
        return int(_bounded_number(value, "", (float(limits[0]), float(limits[1]))))
    except ValueError:
        return fallback


def safe_color(value: object, fallback: str = DEFAULT_STROKE_COLOR) -> str:
    if isinstance(value, str) and _HEX_COLOR_RE.fullmatch(value.strip()):
        return value.strip()
    return fallback


def _required_color(value: object, name: str) -> str:
    color = safe_color(value, "")
    if not color:
        raise ValueError(f"{name} 必须是十六进制色值")
    return color


def _clean_points(
    raw: object, kind: str, space: CoordinateSpace
) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, (list, tuple)):
        raise ValueError("标注点集必须是列表")
    points: list[tuple[float, float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("标注点必须是二元坐标")
        x = _number(item[0], "标注 X")
        y = _number(item[1], "标注 Y")
        if space is CoordinateSpace.CANVAS and not (
            0.0 <= x <= 1.0 and 0.0 <= y <= 1.0
        ):
            raise ValueError("画布锚坐标必须位于 [0, 1]")
        points.append((x, y))
    low = _MIN_POINTS.get(kind, 1)
    high = _MAX_POINTS.get(kind)
    if len(points) < low or (high is not None and len(points) > high):
        raise ValueError(f"{kind} 的点数不符合要求")
    return tuple(points)


def _bounded_text(value: object) -> str:
    return value[:MAX_TEXT_LENGTH] if isinstance(value, str) else ""


@dataclass(frozen=True, slots=True)
class ReportAnnotation:
    """一条报告标注；所有坐标与样式均不持有 Qt 或源图对象引用。"""

    id: str
    plot_id: str
    kind: str
    coordinate_space: CoordinateSpace | str
    anchor: AnnotationAnchor | str
    points: tuple[tuple[float, float], ...]
    text: str = ""
    stroke_color: str = DEFAULT_STROKE_COLOR
    stroke_width_pt: float = DEFAULT_STROKE_WIDTH_PT
    stroke_dash: str = "solid"
    stroke_alpha: int = DEFAULT_STROKE_ALPHA
    font_size_pt: float = DEFAULT_FONT_SIZE_PT
    fill_color: str | None = None
    fill_alpha: int = DEFAULT_FILL_ALPHA
    font_bold: bool = False
    marker_size_pt: float = DEFAULT_MARKER_SIZE_PT
    visible: bool = True
    z_order: int = 0
    preset_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip() or len(self.id) > 128:
            raise ValueError("标注 id 必须是非空短字符串")
        object.__setattr__(self, "id", self.id.strip())
        if self.kind not in ANNOTATION_KINDS:
            raise ValueError("未知标注类型")
        try:
            space = CoordinateSpace(self.coordinate_space)
            anchor = AnnotationAnchor(self.anchor)
        except ValueError as exc:
            raise ValueError("未知标注坐标空间或锚定方式") from exc
        if space.value != anchor.value:
            raise ValueError("坐标空间与锚定方式必须一致")
        object.__setattr__(self, "coordinate_space", space)
        object.__setattr__(self, "anchor", anchor)
        if not isinstance(self.plot_id, str) or len(self.plot_id) > 256:
            raise ValueError("标注 plot_id 必须是不超过 256 字符的字符串")
        plot_id = self.plot_id.strip()
        # 画布锚覆盖整页，可以不属于任何子图；数据锚必须有宿主子图。
        if space is CoordinateSpace.DATA and not plot_id:
            raise ValueError("数据锚标注必须显式记录有效 plot_id")
        object.__setattr__(self, "plot_id", plot_id)
        object.__setattr__(self, "points", _clean_points(self.points, self.kind, space))
        object.__setattr__(self, "text", _bounded_text(self.text))
        object.__setattr__(
            self, "stroke_color", _required_color(self.stroke_color, "描边色")
        )
        object.__setattr__(
            self,
            "stroke_width_pt",
            _bounded_number(self.stroke_width_pt, "线宽", STROKE_WIDTH_RANGE_PT),
        )
        dash = self.stroke_dash if isinstance(self.stroke_dash, str) else "solid"
        object.__setattr__(
            self, "stroke_dash", dash if dash in _STROKE_DASHES else "solid"
        )
        object.__setattr__(
            self,
            "stroke_alpha",
            _safe_int(self.stroke_alpha, DEFAULT_STROKE_ALPHA, ALPHA_RANGE),
        )
        object.__setattr__(
            self,
            "font_size_pt",
            _bounded_number(self.font_size_pt, "字号", FONT_SIZE_RANGE_PT),
        )
        if self.fill_color is not None:
            object.__setattr__(
                self, "fill_color", _required_color(self.fill_color, "填充色")
            )
        alpha = _safe_int(self.fill_alpha, DEFAULT_FILL_ALPHA, ALPHA_RANGE)
        object.__setattr__(self, "fill_alpha", alpha)
        if not isinstance(self.font_bold, bool):
            raise ValueError("font_bold 必须是布尔值")
        object.__setattr__(
            self,
            "marker_size_pt",
            _bounded_number(self.marker_size_pt, "标靶尺寸", MARKER_SIZE_RANGE_PT),
        )
        if not isinstance(self.visible, bool):
            raise ValueError("visible 必须是布尔值")
        if (
            isinstance(self.z_order, bool)
            or not isinstance(self.z_order, int)
            or not 0 <= self.z_order <= 10000
        ):
            raise ValueError("z_order 必须是 0–10000 的整数")
        if not isinstance(self.preset_id, str) or len(self.preset_id) > 64:
            raise ValueError("preset_id 必须是短字符串")

    @classmethod
    def create(
        cls,
        kind: str,
        points: Iterable[tuple[float, float]],
        *,
        plot_id: str = "",
        coordinate_space: CoordinateSpace | str | None = None,
        **style: Any,
    ) -> ReportAnnotation:
        """按工具默认锚创建新标注；文字默认画布锚，其余默认数据锚。"""

        if kind not in ANNOTATION_KINDS:
            raise ValueError("未知标注类型")
        space = (
            ("canvas" if kind == "text" else "data")
            if coordinate_space is None
            else coordinate_space
        )
        anchor = style.pop("anchor", space)
        return cls(
            id=style.pop("id", new_annotation_id()),
            plot_id=plot_id,
            kind=kind,
            coordinate_space=space,
            anchor=anchor,
            points=tuple(points),
            **style,
        )

    def with_new_id(self) -> ReportAnnotation:
        return replace(self, id=new_annotation_id())

    def to_dict(self) -> dict[str, Any]:
        """返回只含 JSON 原生类型的字典，不导出枚举对象。"""

        return {
            "id": self.id,
            "plot_id": self.plot_id,
            "kind": self.kind,
            "coordinate_space": self.coordinate_space.value,
            "anchor": self.anchor.value,
            "points": [[float(x), float(y)] for x, y in self.points],
            "text": self.text,
            "stroke_color": self.stroke_color,
            "stroke_width_pt": float(self.stroke_width_pt),
            "stroke_dash": self.stroke_dash,
            "stroke_alpha": int(self.stroke_alpha),
            "font_size_pt": float(self.font_size_pt),
            "fill_color": self.fill_color,
            "fill_alpha": int(self.fill_alpha),
            "font_bold": bool(self.font_bold),
            "marker_size_pt": float(self.marker_size_pt),
            "visible": bool(self.visible),
            "z_order": int(self.z_order),
            "preset_id": self.preset_id,
        }

    @classmethod
    def from_dict(cls, raw: object) -> ReportAnnotation | None:
        """防御性解析：几何/身份/锚冲突丢弃，样式脏值收拢，绝不抛异常。"""

        if not isinstance(raw, Mapping):
            return None
        try:
            kind = raw.get("kind")
            space = CoordinateSpace(raw.get("coordinate_space"))
            anchor = AnnotationAnchor(raw.get("anchor"))
            if space.value != anchor.value:
                return None
            raw_points = raw.get("points")
            if not isinstance(raw_points, (list, tuple)):
                return None
            points: list[tuple[float, float]] = []
            for item in raw_points:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    return None
                points.append((_number(item[0], "标注 X"), _number(item[1], "标注 Y")))
            high = _MAX_POINTS.get(kind)
            if high is not None and len(points) > high:
                points = points[:high]
            raw_id = raw.get("id")
            annotation_id = (
                raw_id.strip()
                if isinstance(raw_id, str) and raw_id.strip() and len(raw_id) <= 128
                else new_annotation_id()
            )
            raw_fill = raw.get("fill_color")
            fill = (
                safe_color(raw_fill)
                if isinstance(raw_fill, str) and raw_fill.strip()
                else None
            )
            preset_id = raw.get("preset_id", "")
            if not isinstance(preset_id, str) or len(preset_id) > 64:
                preset_id = ""
            raw_dash = raw.get("stroke_dash")
            stroke_dash = (
                raw_dash
                if isinstance(raw_dash, str) and raw_dash in _STROKE_DASHES
                else "solid"
            )
            return cls(
                id=annotation_id,
                plot_id=raw.get("plot_id"),
                kind=kind,
                coordinate_space=space,
                anchor=anchor,
                points=tuple(points),
                text=_bounded_text(raw.get("text")),
                stroke_color=safe_color(raw.get("stroke_color")),
                stroke_width_pt=_safe_number(
                    raw.get("stroke_width_pt"),
                    DEFAULT_STROKE_WIDTH_PT,
                    STROKE_WIDTH_RANGE_PT,
                ),
                stroke_dash=stroke_dash,
                stroke_alpha=_safe_int(
                    raw.get("stroke_alpha"), DEFAULT_STROKE_ALPHA, ALPHA_RANGE
                ),
                font_size_pt=_safe_number(
                    raw.get("font_size_pt"), DEFAULT_FONT_SIZE_PT, FONT_SIZE_RANGE_PT
                ),
                fill_color=fill,
                fill_alpha=_safe_int(
                    raw.get("fill_alpha"), DEFAULT_FILL_ALPHA, ALPHA_RANGE
                ),
                font_bold=raw.get("font_bold")
                if isinstance(raw.get("font_bold"), bool)
                else False,
                marker_size_pt=_safe_number(
                    raw.get("marker_size_pt"),
                    DEFAULT_MARKER_SIZE_PT,
                    MARKER_SIZE_RANGE_PT,
                ),
                visible=raw.get("visible")
                if isinstance(raw.get("visible"), bool)
                else True,
                z_order=_safe_int(raw.get("z_order"), 0, (0, 10000)),
                preset_id=preset_id,
            )
        except (TypeError, ValueError):
            return None


@dataclass(frozen=True, slots=True)
class AnnotationStyle:
    """「当前样式」值对象：无选中时控件读写的就是它。"""

    stroke_color: str = DEFAULT_STROKE_COLOR
    stroke_width_pt: float = DEFAULT_STROKE_WIDTH_PT
    stroke_dash: str = "solid"
    stroke_alpha: int = DEFAULT_STROKE_ALPHA
    fill_color: str | None = None
    fill_alpha: int = DEFAULT_FILL_ALPHA
    font_size_pt: float = DEFAULT_FONT_SIZE_PT
    font_bold: bool = False

    def for_kind(self, kind: str) -> dict[str, Any]:
        """建新标注时的样式键；按 kind 去掉无意义的字段。"""

        values: dict[str, Any] = {
            "stroke_color": self.stroke_color,
            "stroke_width_pt": self.stroke_width_pt,
            "stroke_dash": self.stroke_dash,
            "stroke_alpha": self.stroke_alpha,
        }
        if kind in {"rect", "ellipse"}:
            values["fill_color"] = self.fill_color
            values["fill_alpha"] = self.fill_alpha
        if kind == "text":
            values["font_size_pt"] = self.font_size_pt
            values["font_bold"] = self.font_bold
        return values

    @classmethod
    def from_annotation(cls, item: ReportAnnotation) -> AnnotationStyle:
        # 反射读取：以后给 dataclass 加字段时回显自动跟上。
        return cls(**{field.name: getattr(item, field.name) for field in fields(cls)})


def parse_report_annotations(raw: object) -> tuple[ReportAnnotation, ...]:
    """逐条解析并限制每图数量；重复 id 重新分配，避免覆盖已有对象。"""

    if not isinstance(raw, (list, tuple)):
        return ()
    result: list[ReportAnnotation] = []
    used_ids: set[str] = set()
    per_plot: dict[str, int] = {}
    for entry in raw:
        item = ReportAnnotation.from_dict(entry)
        if item is None:
            continue
        if per_plot.get(item.plot_id, 0) >= MAX_ANNOTATIONS_PER_PLOT:
            continue
        if item.id in used_ids:
            item = item.with_new_id()
        used_ids.add(item.id)
        per_plot[item.plot_id] = per_plot.get(item.plot_id, 0) + 1
        result.append(item)
    return tuple(result)


def _validate_items(items: Iterable[ReportAnnotation]) -> tuple[ReportAnnotation, ...]:
    result = tuple(items)
    ids: set[str] = set()
    per_plot: dict[str, int] = {}
    for item in result:
        if not isinstance(item, ReportAnnotation):
            raise ValueError("历史只能保存 ReportAnnotation")
        if item.id in ids:
            raise ValueError("标注 id 不能重复")
        ids.add(item.id)
        per_plot[item.plot_id] = per_plot.get(item.plot_id, 0) + 1
        if per_plot[item.plot_id] > MAX_ANNOTATIONS_PER_PLOT:
            raise ValueError(f"每个子图最多 {MAX_ANNOTATIONS_PER_PLOT} 条标注")
    return result


@dataclass(frozen=True, slots=True)
class ReportAnnotationHistory:
    """不可变快照命令栈；深度 50 表示可实际撤销和重做各 50 次。"""

    items: tuple[ReportAnnotation, ...] = ()
    _undo: tuple[tuple[ReportAnnotation, ...], ...] = field(default=(), repr=False)
    _redo: tuple[tuple[ReportAnnotation, ...], ...] = field(default=(), repr=False)
    _batch_depth: int = field(default=0, repr=False, compare=False)
    _batch_baseline: tuple[ReportAnnotation, ...] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "items", _validate_items(self.items))
        object.__setattr__(self, "_undo", tuple(self._undo))
        object.__setattr__(self, "_redo", tuple(self._redo))

    @property
    def undo_steps(self) -> int:
        return len(self._undo)

    @property
    def redo_steps(self) -> int:
        return len(self._redo)

    def _set(self, items: Iterable[ReportAnnotation]) -> ReportAnnotationHistory:
        return replace(self, items=_validate_items(items))

    def _commit(self, candidate: ReportAnnotationHistory) -> ReportAnnotationHistory:
        if self._batch_depth:
            return candidate
        return self._commit_now(candidate)

    def _commit_now(
        self,
        candidate: ReportAnnotationHistory,
        previous: tuple[ReportAnnotation, ...] | None = None,
    ) -> ReportAnnotationHistory:
        baseline = self.items if previous is None else previous
        if candidate.items == baseline:
            return candidate if previous is not None else self
        return replace(
            candidate,
            _undo=(*self._undo, baseline)[-MAX_UNDO_STEPS:],
            _redo=(),
        )

    def add(self, item: ReportAnnotation) -> ReportAnnotationHistory:
        if any(current.id == item.id for current in self.items):
            return self
        return self._commit(self._set((*self.items, item)))

    def update(self, annotation_id: str, **changes: Any) -> ReportAnnotationHistory:
        allowed = {item.name for item in fields(ReportAnnotation)} - {"id"}
        if set(changes) - allowed:
            raise ValueError("更新包含不可修改字段")
        items = tuple(
            replace(item, **changes) if item.id == annotation_id else item
            for item in self.items
        )
        return self._commit(self._set(items))

    def remove(self, annotation_id: str) -> ReportAnnotationHistory:
        return self.remove_many((annotation_id,))

    def remove_many(self, annotation_ids: Iterable[str]) -> ReportAnnotationHistory:
        removed = set(annotation_ids)
        return self._commit(
            self._set(item for item in self.items if item.id not in removed)
        )

    def replace(
        self, items: Iterable[ReportAnnotation], *, record: bool = True
    ) -> ReportAnnotationHistory:
        if not record and self._batch_depth:
            raise ValueError("批量手势中不能重置历史基线")
        candidate = self._set(items)
        return (
            self._commit(candidate)
            if record
            else replace(candidate, _undo=(), _redo=())
        )

    def load(
        self, raw: object, *, append: bool = False, record: bool = True
    ) -> ReportAnnotationHistory:
        parsed = parse_report_annotations(raw)
        if append:
            used_ids = {item.id for item in self.items}
            per_plot: dict[str, int] = {}
            for item in self.items:
                per_plot[item.plot_id] = per_plot.get(item.plot_id, 0) + 1
            appended: list[ReportAnnotation] = []
            for item in parsed:
                if per_plot.get(item.plot_id, 0) >= MAX_ANNOTATIONS_PER_PLOT:
                    continue
                if item.id in used_ids:
                    item = item.with_new_id()
                used_ids.add(item.id)
                per_plot[item.plot_id] = per_plot.get(item.plot_id, 0) + 1
                appended.append(item)
            parsed = tuple(appended)
        items = parsed if not append else (*self.items, *parsed)
        return self.replace(items, record=record)

    def begin_batch(self) -> ReportAnnotationHistory:
        """开始一次手势；期间所有修改先暂存，不写入命令栈。"""

        if self._batch_depth:
            return self
        return replace(self, _batch_depth=1, _batch_baseline=self.items)

    def end_batch(self) -> ReportAnnotationHistory:
        """结束手势并提交为一条记录；无实际变化时不产生撤销垃圾。"""

        if not self._batch_depth:
            return self
        candidate = replace(self, _batch_depth=0, _batch_baseline=None)
        return self._commit_now(candidate, self._batch_baseline)

    def cancel_batch(self) -> ReportAnnotationHistory:
        """取消整个手势并恢复开始前的现场；异常/取消路径应调用此方法。"""

        if not self._batch_depth:
            return self
        baseline = self._batch_baseline
        return replace(
            self,
            items=baseline if baseline is not None else (),
            _batch_depth=0,
            _batch_baseline=None,
        )

    def undo(self) -> ReportAnnotationHistory:
        if self._batch_depth or not self._undo:
            return self
        previous = self._undo[-1]
        return replace(
            self, items=previous, _undo=self._undo[:-1], _redo=(*self._redo, self.items)
        )

    def redo(self) -> ReportAnnotationHistory:
        if self._batch_depth or not self._redo:
            return self
        following = self._redo[-1]
        return replace(
            self,
            items=following,
            _undo=(*self._undo, self.items),
            _redo=self._redo[:-1],
        )

    def to_dicts(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.items]
