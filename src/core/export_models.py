"""导出工作台的纯数据模型。

画布和标注的权威物理单位是 mm；模型层不依赖 Qt，也不持有源
QGraphicsItem、ViewBox、PlotPage、manager 或定时器。
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np


class LengthUnit(StrEnum):
    MM = "mm"
    CM = "cm"
    INCH = "inch"
    PX = "px"


class CanvasPreset(StrEnum):
    CURRENT = "current"
    PPT_16_9 = "ppt_16_9"
    PPT_16_9_PLOT = "ppt_16_9_plot"
    PPT_4_3 = "ppt_4_3"
    DOC_3_2 = "doc_3_2"
    A4_LANDSCAPE = "a4_landscape"
    CUSTOM = "custom"


class CanvasLayoutMode(StrEnum):
    # 保持比例：等比装进画布，可能留白；拉伸填满：X/Y 独立倍率，不留白。
    CONTAIN = "contain"
    STRETCH = "stretch"


class BackgroundMode(StrEnum):
    TRANSPARENT = "transparent"
    WHITE = "white"
    THEME = "theme"


class OutputFormat(StrEnum):
    PNG = "png"
    SVG = "svg"
    PDF = "pdf"
    JPEG = "jpeg"
    TIFF = "tiff"


class ExportAction(StrEnum):
    FILE = "file"
    CLIPBOARD = "clipboard"


class ExportScope(StrEnum):
    CURRENT_PLOT = "current_plot"
    VISIBLE_PAGE = "visible_page"


class CaptureReason(StrEnum):
    OPENED = "opened"
    SOURCE_RESIZED = "source_resized"
    MANUAL_REFRESH = "manual_refresh"
    SCOPE_CHANGED = "scope_changed"


class CommitStatus(StrEnum):
    PREPARED = "prepared"
    COMMITTED = "committed"
    FAILED = "failed"
    CANCELLED = "cancelled"


DEFAULT_EXPORT_ELEMENTS = frozenset(
    {"curves", "legend", "title", "axes", "grid", "cursors", "regions"}
)


def _finite_number(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数")
    return number


def _positive(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} 必须是有限正数")
    return number


def _nonnegative(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} 必须是有限非负数")
    return number


def _immutable_sequence(value):
    """递归冻结列表/元组，避免外层 tuple 内仍残留可变 list。"""

    if isinstance(value, (list, tuple)):
        return tuple(_immutable_sequence(item) for item in value)
    return value


def _frozen_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.array(values, copy=True, order="C")
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} 必须是非空一维数组")
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} 必须是实数数组")
    # 自身拥有内存的 ndarray 可用 setflags(write=True) 重新解锁；改为只读
    # 字节缓冲视图，调用方无法解锁，同时保留原 dtype/一维形状和零拷贝读取。
    immutable = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype)
    immutable.setflags(write=False)
    return immutable


@dataclass(frozen=True, slots=True)
class Size2D:
    width_mm: float
    height_mm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "width_mm", _positive(self.width_mm, "宽度"))
        object.__setattr__(self, "height_mm", _positive(self.height_mm, "高度"))

    @property
    def aspect(self) -> float:
        return self.width_mm / self.height_mm


@dataclass(frozen=True, slots=True)
class PlotFrame:
    """绘图区在画布中的版框，单位均为 mm。"""

    x_mm: float
    y_mm: float
    width_mm: float
    height_mm: float

    def __post_init__(self) -> None:
        for name in ("x_mm", "y_mm"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} 必须是有限数")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "width_mm", _positive(self.width_mm, "版框宽度"))
        object.__setattr__(self, "height_mm", _positive(self.height_mm, "版框高度"))

    @property
    def aspect(self) -> float:
        return self.width_mm / self.height_mm


@dataclass(frozen=True, slots=True)
class PenSnapshot:
    """源 Qt / pyqtgraph 线型的纯数据描述；宽度保留源逻辑像素。"""

    color: str = "#FF000000"
    width_px: float = 1.0
    style: str = "solid"
    visible: bool = True
    dash_pattern: tuple[float, ...] = ()
    cap: str = "flat"
    join: str = "bevel"
    dash_offset: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "width_px", _nonnegative(self.width_px, "线宽"))
        object.__setattr__(
            self,
            "dash_pattern",
            tuple(float(value) for value in self.dash_pattern),
        )
        if self.style not in {
            "solid",
            "dash",
            "dot",
            "dash_dot",
            "dash_dot_dot",
            "custom",
            "none",
        }:
            raise ValueError("画笔线型非法")
        if self.cap not in {"flat", "square", "round"}:
            raise ValueError("画笔端点样式非法")
        if self.join not in {"bevel", "miter", "round"}:
            raise ValueError("画笔连接样式非法")
        object.__setattr__(
            self, "dash_offset", _finite_number(self.dash_offset, "虚线偏移")
        )


@dataclass(frozen=True, slots=True)
class BrushSnapshot:
    """纯色或线性渐变填充；不持有 QBrush。"""

    style: str = "solid"
    color: str = "#00000000"
    gradient_start_px: tuple[float, float] = (0.0, 0.0)
    gradient_end_px: tuple[float, float] = (1.0, 0.0)
    gradient_stops: tuple[tuple[float, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "gradient_start_px", _immutable_sequence(self.gradient_start_px)
        )
        object.__setattr__(
            self, "gradient_end_px", _immutable_sequence(self.gradient_end_px)
        )
        object.__setattr__(
            self, "gradient_stops", _immutable_sequence(self.gradient_stops)
        )
        if self.style not in {"none", "solid", "gradient"}:
            raise ValueError("填充样式非法")


@dataclass(frozen=True, slots=True)
class TextStyleSnapshot:
    """游标等 TextItem 的完整样式；字号以 pt 保存。"""

    font_family: str = ""
    font_size_pt: float = 9.0
    color: str = "#FF000000"
    fill: BrushSnapshot = field(default_factory=BrushSnapshot)
    border: PenSnapshot = field(default_factory=PenSnapshot)
    anchor: tuple[float, float] = (0.0, 0.5)
    opacity: float = 1.0
    angle: float = 0.0
    document_left_margin_px: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "font_size_pt", _positive(self.font_size_pt, "文字字号")
        )
        object.__setattr__(self, "anchor", _immutable_sequence(self.anchor))
        opacity = float(self.opacity)
        if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
            raise ValueError("文字不透明度必须在 0 到 1 之间")
        object.__setattr__(self, "opacity", opacity)
        object.__setattr__(
            self,
            "document_left_margin_px",
            _nonnegative(self.document_left_margin_px, "文字左边距"),
        )


@dataclass(frozen=True, slots=True)
class CurveSnapshot:
    curve_id: str
    var_name: str
    x_data: np.ndarray
    y_data: np.ndarray
    color: str = "#1658DB"
    line_width: float = 1.0
    line_style: str = "solid"
    step_mode: str | None = None
    connect: str = "finite"
    symbol: str | None = None
    symbol_size: float = 5.0
    visible: bool = True
    display_name: str = ""
    unit: str = ""
    has_pen: bool = True
    symbol_pen: PenSnapshot = field(default_factory=PenSnapshot)
    symbol_brush: BrushSnapshot = field(
        default_factory=lambda: BrushSnapshot(color="#00000000")
    )
    # pxMode 只控制散点尺寸/坐标空间；主线宽始终按源逻辑像素捕获。
    px_mode: bool = True
    scatter_use_cache: bool = True
    dash_pattern: tuple[float, ...] = ()
    pen_cap: str = "flat"
    pen_join: str = "bevel"
    dash_offset: float = 0.0
    z_value: float = 0.0
    curve_visible: bool = True
    scatter_visible: bool = True
    curve_z_value: float = 0.0
    scatter_z_value: float = 0.0

    transform_factor: float = 1.0

    transform_offset: float = 0.0

    def __post_init__(self) -> None:
        if not self.curve_id or not self.var_name:
            raise ValueError("曲线身份和变量名不能为空")
        x_data = _frozen_array(self.x_data, "x_data")
        y_data = _frozen_array(self.y_data, "y_data")
        if x_data.shape != y_data.shape:
            raise ValueError("x_data 与 y_data 长度必须一致")
        object.__setattr__(self, "x_data", x_data)
        object.__setattr__(self, "y_data", y_data)
        object.__setattr__(self, "line_width", _positive(self.line_width, "线宽"))
        object.__setattr__(self, "symbol_size", _positive(self.symbol_size, "点大小"))
        object.__setattr__(
            self,
            "dash_pattern",
            tuple(float(value) for value in self.dash_pattern),
        )
        if self.line_style not in {
            "solid",
            "dash",
            "dot",
            "dash_dot",
            "dash_dot_dot",
            "custom",
            "none",
        }:
            raise ValueError("曲线线型非法")
        if self.pen_cap not in {"flat", "square", "round"}:
            raise ValueError("曲线画笔端点样式非法")
        if self.pen_join not in {"bevel", "miter", "round"}:
            raise ValueError("曲线画笔连接样式非法")
        if self.step_mode not in {None, "left", "right"}:
            raise ValueError("曲线阶梯模式非法")
        if self.connect not in {"auto", "finite", "all", "pairs"}:
            raise ValueError("曲线连接模式非法")
        if self.symbol is not None and not isinstance(self.symbol, str):
            raise ValueError("曲线符号必须是受支持名称")
        object.__setattr__(
            self, "dash_offset", _finite_number(self.dash_offset, "虚线偏移")
        )
        object.__setattr__(self, "z_value", _finite_number(self.z_value, "曲线层序"))
        object.__setattr__(
            self, "curve_z_value", _finite_number(self.curve_z_value, "主线层序")
        )
        object.__setattr__(
            self, "scatter_z_value", _finite_number(self.scatter_z_value, "散点层序")
        )


@dataclass(frozen=True, slots=True)
class LegendEntrySnapshot:
    curve_id: str
    label: str
    color: str
    line_style: str = "solid"
    symbol: str | None = None
    visible: bool = True
    line_width: float = 1.0
    symbol_size: float = 5.0


@dataclass(frozen=True, slots=True)
class LegendSnapshot:
    entries: tuple[LegendEntrySnapshot, ...] = ()
    visible: bool = True
    position: str = "bottom-left"
    font_family: str = ""
    font_size_pt: float = 9.0
    wrap_width_px: float = 0.0
    wrap_width_ratio: float = 0.0
    line_height_px: float = 0.0
    text_alignment: str = "left"
    html: str = ""
    rect_normalized: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 0.12)
    document_margin_px: float = 1.0
    scroll_value_px: float = 0.0
    scroll_value_ratio: float = 0.0
    font_weight: int = 400
    #: 源图例是否与 viewbox 左右边界对齐（导出的横向锚点据此选择）
    align_to_viewbox: bool = False
    #: 源图例 label 盒底 - 文档内容底(px);文字与盒底之间的固定内边距
    bottom_padding_px: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", _immutable_sequence(self.entries))
        object.__setattr__(
            self, "font_size_pt", _positive(self.font_size_pt, "图例字号")
        )
        object.__setattr__(
            self, "wrap_width_px", _nonnegative(self.wrap_width_px, "图例换行宽度")
        )
        object.__setattr__(
            self,
            "wrap_width_ratio",
            _nonnegative(self.wrap_width_ratio, "图例相对换行宽度"),
        )
        if self.wrap_width_ratio > 1.0 + 1e-9:
            raise ValueError("图例相对换行宽度不能超过内容框")
        object.__setattr__(
            self, "line_height_px", _nonnegative(self.line_height_px, "图例行高")
        )
        object.__setattr__(
            self, "rect_normalized", _immutable_sequence(self.rect_normalized)
        )
        if len(self.rect_normalized) != 4 or any(
            not math.isfinite(float(value)) for value in self.rect_normalized
        ):
            raise ValueError("图例矩形必须是四个有限数")
        object.__setattr__(
            self,
            "document_margin_px",
            _nonnegative(self.document_margin_px, "图例文档边距"),
        )
        object.__setattr__(
            self,
            "scroll_value_px",
            _nonnegative(self.scroll_value_px, "图例滚动位置"),
        )
        object.__setattr__(
            self,
            "scroll_value_ratio",
            _nonnegative(self.scroll_value_ratio, "图例相对滚动位置"),
        )
        object.__setattr__(
            self,
            "bottom_padding_px",
            _nonnegative(self.bottom_padding_px, "图例底部内边距"),
        )
        if self.text_alignment not in {"left", "center", "right"}:
            raise ValueError("图例对齐方式非法")


@dataclass(frozen=True, slots=True)
class AxisStyleSnapshot:
    visible: bool = True
    show_label: bool = True
    show_values: bool = True
    tick_length_px: float = 5.0
    tick_text_offset_px: tuple[float, float] = (5.0, 2.0)
    font_family: str = ""
    font_size_pt: float = 9.0
    pen: PenSnapshot = field(default_factory=PenSnapshot)
    text_pen: PenSnapshot = field(default_factory=PenSnapshot)
    tick_pen: PenSnapshot = field(default_factory=PenSnapshot)
    label_font_family: str = ""
    label_font_size_pt: float = 9.0
    label_angle: float = 0.0
    label_style: tuple[tuple[str, str], ...] = ()
    fixed_width_px: float | None = None
    fixed_height_px: float | None = None
    width_ratio: float | None = None
    height_ratio: float | None = None
    # 源轴在 PlotItem 中的真实像素尺寸；拉伸态用它保持轴条物理尺寸。
    source_width_px: float | None = None
    source_height_px: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tick_length_px", _finite_number(self.tick_length_px, "刻度长度")
        )
        offset = tuple(
            _nonnegative(value, "刻度文字偏移") for value in self.tick_text_offset_px
        )
        if len(offset) != 2:
            raise ValueError("刻度文字偏移必须包含两个数")
        object.__setattr__(self, "tick_text_offset_px", offset)
        object.__setattr__(
            self, "font_size_pt", _positive(self.font_size_pt, "轴刻度字号")
        )
        object.__setattr__(
            self, "label_font_size_pt", _positive(self.label_font_size_pt, "轴标题字号")
        )
        object.__setattr__(self, "label_style", _immutable_sequence(self.label_style))
        for name in ("width_ratio", "height_ratio"):
            value = getattr(self, name)
            if value is not None:
                number = _nonnegative(value, "轴尺寸比例")
                if number > 1.0 + 1e-9:
                    raise ValueError("轴尺寸比例不能大于 1")
                object.__setattr__(self, name, number)
        for name in ("source_width_px", "source_height_px"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonnegative(value, "轴源尺寸"))


@dataclass(frozen=True, slots=True)
class AxisSnapshot:
    x_label: str = ""
    y_label: str = ""
    x_unit: str = ""
    y_unit: str = ""
    font_family: str = ""
    font_size_pt: float = 9.0
    x_log: bool = False
    y_log: bool = False
    x_inverted: bool = False
    y_inverted: bool = False
    show_grid: bool = True
    grid_alpha: float = 0.25
    x_show_grid: bool | None = None
    y_show_grid: bool | None = None
    grid_alpha_x: float | None = None
    grid_alpha_y: float | None = None
    x_auto_si_prefix: bool = True
    y_auto_si_prefix: bool = True
    x_tick_levels: tuple[tuple[tuple[float, str], ...], ...] = ()
    y_tick_levels: tuple[tuple[tuple[float, str], ...], ...] = ()
    bottom: AxisStyleSnapshot = field(default_factory=AxisStyleSnapshot)
    left: AxisStyleSnapshot = field(default_factory=AxisStyleSnapshot)
    top: AxisStyleSnapshot = field(
        default_factory=lambda: AxisStyleSnapshot(
            show_label=False, show_values=False, tick_length_px=0.0
        )
    )
    right: AxisStyleSnapshot = field(
        default_factory=lambda: AxisStyleSnapshot(
            show_label=False, show_values=False, tick_length_px=0.0
        )
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "font_size_pt", _positive(self.font_size_pt, "轴字号"))
        alpha = float(self.grid_alpha)
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("网格透明度必须在 0 到 1 之间")
        object.__setattr__(self, "grid_alpha", alpha)
        for name in ("grid_alpha_x", "grid_alpha_y"):
            value = getattr(self, name)
            if value is not None:
                value = float(value)
                if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                    raise ValueError("分轴网格透明度必须在 0 到 1 之间")
                object.__setattr__(self, name, value)
        object.__setattr__(
            self, "x_tick_levels", _immutable_sequence(self.x_tick_levels)
        )
        object.__setattr__(
            self, "y_tick_levels", _immutable_sequence(self.y_tick_levels)
        )


@dataclass(frozen=True, slots=True)
class CursorLabelSnapshot:
    curve_id: str
    text: str
    x_value: float
    y_value: float
    color: str = "#FF000000"
    style: TextStyleSnapshot = field(default_factory=TextStyleSnapshot)


@dataclass(frozen=True, slots=True)
class CursorTextSnapshot:
    text: str
    x_value: float
    y_value: float
    space: str = "plot"
    style: TextStyleSnapshot = field(default_factory=TextStyleSnapshot)


@dataclass(frozen=True, slots=True)
class CursorPointSnapshot:
    curve_id: str
    x_value: float
    y_value: float
    symbol: str = "o"
    size_px: float = 8.0
    px_mode: bool = True
    pen: PenSnapshot = field(default_factory=PenSnapshot)
    brush: BrushSnapshot = field(default_factory=BrushSnapshot)


@dataclass(frozen=True, slots=True)
class CursorLeaderSnapshot:
    curve_id: str
    points: tuple[tuple[float, float], ...]
    pen: PenSnapshot = field(default_factory=PenSnapshot)

    def __post_init__(self) -> None:
        points = tuple(tuple(float(value) for value in point) for point in self.points)
        if any(
            len(point) != 2 or not all(math.isfinite(value) for value in point)
            for point in points
        ):
            raise ValueError("游标引导线坐标必须是有限的二维点")
        object.__setattr__(self, "points", points)


@dataclass(frozen=True, slots=True)
class CursorSnapshot:
    slot: str
    x_value: float
    y_value: float = 0.0
    x_label: str = ""
    labels: tuple[CursorLabelSnapshot, ...] = ()
    color: str = "#C62828"
    visible: bool = True
    line_width: float = 1.0
    line_style: str = "solid"
    dash_pattern: tuple[float, ...] = ()
    line_cap: str = "flat"
    line_join: str = "bevel"
    dash_offset: float = 0.0
    layer_order: tuple[str, ...] = ("line", "point", "leader", "label", "x_label")
    x_label_item: CursorTextSnapshot | None = None
    points: tuple[CursorPointSnapshot, ...] = ()
    leaders: tuple[CursorLeaderSnapshot, ...] = ()

    def __post_init__(self) -> None:
        if not self.slot:
            raise ValueError("游标槽位不能为空")
        if not math.isfinite(float(self.x_value)) or not math.isfinite(
            float(self.y_value)
        ):
            raise ValueError("游标坐标必须是有限数")
        if any(
            not math.isfinite(float(label.x_value))
            or not math.isfinite(float(label.y_value))
            for label in self.labels
        ):
            raise ValueError("游标标签坐标必须是有限数")
        object.__setattr__(self, "labels", _immutable_sequence(self.labels))
        object.__setattr__(self, "points", _immutable_sequence(self.points))
        object.__setattr__(self, "leaders", _immutable_sequence(self.leaders))
        object.__setattr__(self, "line_width", _positive(self.line_width, "游标线宽"))
        object.__setattr__(
            self,
            "dash_pattern",
            tuple(float(value) for value in self.dash_pattern),
        )
        if self.line_style not in {
            "solid",
            "dash",
            "dot",
            "dash_dot",
            "dash_dot_dot",
            "custom",
            "none",
        }:
            raise ValueError("游标线型非法")
        if self.line_cap not in {"flat", "square", "round"}:
            raise ValueError("游标画笔端点样式非法")
        if self.line_join not in {"bevel", "miter", "round"}:
            raise ValueError("游标画笔连接样式非法")
        if len(self.layer_order) != len(set(self.layer_order)):
            raise ValueError("游标层序角色重复")
        if not set(self.layer_order).issubset(
            {"line", "point", "leader", "label", "x_label"}
        ):
            raise ValueError("游标层序包含未知角色")
        object.__setattr__(
            self, "dash_offset", _finite_number(self.dash_offset, "游标虚线偏移")
        )


@dataclass(frozen=True, slots=True)
class RegionSnapshot:
    x_min: float
    x_max: float
    color: str = "#F9A825"
    alpha: float = 0.18
    visible: bool = True
    pen: PenSnapshot = field(default_factory=PenSnapshot)

    def __post_init__(self) -> None:
        if not all(math.isfinite(float(v)) for v in (self.x_min, self.x_max)):
            raise ValueError("标记区域坐标必须是有限数")
        if self.x_max <= self.x_min:
            raise ValueError("标记区域终点必须大于起点")
        alpha = float(self.alpha)
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("标记区域透明度必须在 0 到 1 之间")
        object.__setattr__(self, "alpha", alpha)


@dataclass(frozen=True, slots=True)
class PlotSnapshot:
    plot_id: str
    curves: tuple[CurveSnapshot, ...]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    axis: AxisSnapshot = field(default_factory=AxisSnapshot)
    legend: LegendSnapshot = field(default_factory=LegendSnapshot)
    cursors: tuple[CursorSnapshot, ...] = ()
    regions: tuple[RegionSnapshot, ...] = ()
    title: str = ""
    master_plot_id: str | None = None
    x_linked: bool = False
    show_title: bool = True
    show_axis_labels: bool = True
    x_show_axis_label: bool = True
    y_show_axis_label: bool = True
    show_legend: bool = True
    show_grid: bool = True
    show_cursors: bool = True
    show_regions: bool = True
    title_font_family: str = ""
    title_font_size_pt: float = 11.0
    title_color: str = "#FF000000"
    # PlotItem 在“全部可见内容”框中的归一化位置；默认手工快照无外溢内容。
    plot_rect_normalized: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        if not self.plot_id:
            raise ValueError("plot_id 不能为空")
        object.__setattr__(self, "curves", _immutable_sequence(self.curves))
        object.__setattr__(self, "cursors", _immutable_sequence(self.cursors))
        object.__setattr__(self, "regions", _immutable_sequence(self.regions))
        object.__setattr__(
            self,
            "plot_rect_normalized",
            tuple(float(value) for value in self.plot_rect_normalized),
        )
        if len(self.plot_rect_normalized) != 4 or any(
            not math.isfinite(value) for value in self.plot_rect_normalized
        ):
            raise ValueError("子图版框必须是四个有限数")
        x, y, width, height = self.plot_rect_normalized
        if x < 0.0 or y < 0.0 or width <= 0.0 or height <= 0.0:
            raise ValueError("子图版框必须具有正尺寸")
        if x + width > 1.000001 or y + height > 1.000001:
            raise ValueError("子图版框不能超出全部可见内容框")
        object.__setattr__(
            self, "title_font_size_pt", _positive(self.title_font_size_pt, "标题字号")
        )
        for name in ("x_range", "y_range"):
            values = tuple(float(value) for value in getattr(self, name))
            object.__setattr__(self, name, values)
            if len(values) != 2 or not all(math.isfinite(value) for value in values):
                raise ValueError(f"{name} 必须是两个有限数")
            if values[1] <= values[0]:
                raise ValueError(f"{name} 终点必须大于起点")
        if not self.curves:
            raise ValueError("空子图不能进入导出快照")


@dataclass(frozen=True, slots=True)
class LayoutSnapshot:
    rows: int
    cols: int
    row_weights: tuple[float, ...]
    plot_ids: tuple[str, ...]
    source_width_px: float = 0.0
    source_height_px: float = 0.0
    grid_positions: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("布局行列必须至少为 1")
        if len(self.row_weights) != self.rows:
            raise ValueError("行高权重数量必须与行数一致")
        if any(not math.isfinite(float(v)) or float(v) <= 0 for v in self.row_weights):
            raise ValueError("行高权重必须是有限正数")
        object.__setattr__(
            self, "row_weights", tuple(float(v) for v in self.row_weights)
        )
        object.__setattr__(self, "plot_ids", _immutable_sequence(self.plot_ids))
        if not self.plot_ids:
            raise ValueError("布局至少需要一个子图")
        positions = (
            tuple(
                (index // self.cols, index % self.cols)
                for index in range(len(self.plot_ids))
            )
            if not self.grid_positions
            else tuple(
                tuple(int(value) for value in item) for item in self.grid_positions
            )
        )
        if len(positions) != len(self.plot_ids) or any(
            len(item) != 2
            or item[0] < 0
            or item[1] < 0
            or item[0] >= self.rows
            or item[1] >= self.cols
            for item in positions
        ):
            raise ValueError("子图格位必须与 plot_ids 一一对应且位于布局内")
        if len(set(positions)) != len(positions):
            raise ValueError("子图格位不能重复")
        object.__setattr__(
            self, "grid_positions", tuple(positions) if self.grid_positions else ()
        )

    @property
    def positions(self) -> tuple[tuple[int, int], ...]:
        return self.grid_positions or tuple(
            (index // self.cols, index % self.cols)
            for index in range(len(self.plot_ids))
        )


@dataclass(frozen=True, slots=True)
class SourceSignature:
    data_version: int
    curve_tokens: tuple[str, ...]
    view_ranges: tuple[tuple[str, float, float, float, float], ...]
    layout: tuple[int, int, tuple[float, ...]]
    window_size: tuple[int, int]
    content_fingerprint: str = ""

    semantic_digest: str = ""

    structure_digest: str = ""

    # 捕获时的设备像素比：cosmetic 笔宽的折算基准；换屏后据此判快照过期。
    source_dpr: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "curve_tokens", _immutable_sequence(self.curve_tokens))
        object.__setattr__(self, "view_ranges", _immutable_sequence(self.view_ranges))
        object.__setattr__(self, "layout", _immutable_sequence(self.layout))
        ratio = float(self.source_dpr)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError("源设备像素比必须为正")
        object.__setattr__(self, "source_dpr", ratio)
        window_size = tuple(int(value) for value in self.window_size)
        if len(window_size) != 2 or any(value < 0 for value in window_size):
            raise ValueError("源窗口尺寸必须是非负宽高")
        object.__setattr__(self, "window_size", window_size)
        for entry in self.view_ranges:
            if len(entry) != 5 or not entry[0]:
                raise ValueError("视图范围必须包含 plot_id 和四个坐标")
            if not all(math.isfinite(float(value)) for value in entry[1:]):
                raise ValueError("视图范围必须是有限数")


def _feed_fingerprint(digest, value, *, ignore_data_fields: bool = False) -> None:
    """把纯 DTO 稳定写入 SHA-256；数组不复制额外字节。"""

    if is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            if item.name == "content_fingerprint" or (
                ignore_data_fields and item.name in {"x_data", "y_data", "y_value"}
            ):
                continue
            digest.update(item.name.encode("utf-8"))
            _feed_fingerprint(
                digest, getattr(value, item.name), ignore_data_fields=ignore_data_fields
            )
    elif isinstance(value, np.ndarray):
        digest.update(b"ndarray")
        digest.update(repr(value.dtype.str).encode("ascii"))
        digest.update(repr(value.shape).encode("ascii"))
        digest.update(memoryview(value).cast("B"))
    elif isinstance(value, dict):
        for key in sorted(value, key=lambda item: repr(item)):
            _feed_fingerprint(digest, key)
            _feed_fingerprint(digest, value[key], ignore_data_fields=ignore_data_fields)
    elif isinstance(value, (set, frozenset)):
        for item in sorted(value, key=lambda item: repr(item)):
            _feed_fingerprint(digest, item, ignore_data_fields=ignore_data_fields)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _feed_fingerprint(digest, item, ignore_data_fields=ignore_data_fields)
    elif isinstance(value, StrEnum):
        digest.update(value.value.encode("utf-8"))
    elif isinstance(value, (float, np.floating)):
        digest.update(repr(round(float(value), 12)).encode("utf-8"))
    elif isinstance(value, Path):
        digest.update(str(value).encode("utf-8"))
    elif isinstance(value, (bytes, bytearray, memoryview)):
        digest.update(bytes(value))
    else:
        digest.update(repr(value).encode("utf-8"))
    digest.update(b"\x1f")


def compute_source_digests(
    *,
    data_version: int,
    plots: tuple[PlotSnapshot, ...],
    layout: LayoutSnapshot,
    window_size: tuple[int, int],
    source_dpr: float = 1.0,
) -> tuple[str, str]:
    semantic = hashlib.sha256()
    for value in (
        data_version,
        plots,
        layout.rows,
        layout.cols,
        layout.row_weights,
        layout.grid_positions,
        window_size,
        source_dpr,
    ):
        _feed_fingerprint(semantic, value, ignore_data_fields=True)
    structure = hashlib.sha256()
    for value in (
        tuple((plot.plot_id, tuple(c.curve_id for c in plot.curves)) for plot in plots),
        layout.grid_positions,
    ):
        _feed_fingerprint(structure, value)
    return semantic.hexdigest(), structure.hexdigest()


def compute_export_fingerprint(
    *,
    data_version: int,
    scope: ExportScope,
    plots: tuple[PlotSnapshot, ...],
    layout: LayoutSnapshot,
    source_signature: SourceSignature,
) -> str:
    digest = hashlib.sha256()
    _feed_fingerprint(digest, data_version)
    _feed_fingerprint(digest, scope)
    _feed_fingerprint(digest, tuple(plots))
    _feed_fingerprint(digest, layout)
    _feed_fingerprint(digest, source_signature)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ExportSnapshot:
    snapshot_id: str
    revision: int
    data_version: int
    scope: ExportScope
    plots: tuple[PlotSnapshot, ...]
    layout: LayoutSnapshot
    source_signature: SourceSignature
    capture_reason: CaptureReason = CaptureReason.OPENED
    content_fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.revision < 1 or self.data_version < 0:
            raise ValueError("快照版本非法")
        object.__setattr__(self, "plots", _immutable_sequence(self.plots))
        ids = [plot.plot_id for plot in self.plots]
        if len(ids) != len(set(ids)):
            raise ValueError("快照中的 plot_id 不能重复")
        if tuple(ids) != self.layout.plot_ids:
            raise ValueError("布局顺序必须与快照子图顺序一致")
        # 指纹是内容派生值，不信任调用方缓存的旧值；dataclasses.replace
        # 修改任一语义字段后也必须自动重算。签名另建副本，避免反向修改
        # 调用方传入的 frozen SourceSignature。
        fingerprint = compute_export_fingerprint(
            data_version=self.data_version,
            scope=self.scope,
            plots=self.plots,
            layout=self.layout,
            source_signature=self.source_signature,
        )
        object.__setattr__(self, "content_fingerprint", fingerprint)
        object.__setattr__(
            self,
            "source_signature",
            replace(self.source_signature, content_fingerprint=fingerprint),
        )


TEXT_SCALE_MIN = 0.8
TEXT_SCALE_MAX = 1.3
TEXT_SCALE_STEP = 0.1
TEXT_SCALE_DEFAULT = 1.0

# 线宽倍率：与字号倍率解耦的独立系数，只作用于描边宽度。范围留出余量，
# 界面只给三档（细/标准/粗），倍率取自真实 UI 实测（预览 2/3/5 px 肉眼可辨）。
LINE_WIDTH_SCALE_MIN = 0.6
LINE_WIDTH_SCALE_MAX = 1.5
LINE_WIDTH_SCALE_DEFAULT = 1.0
LINE_WIDTH_TIERS: tuple[float, ...] = (0.7, 1.0, 1.4)


def quantize_line_width_scale(value: float) -> float:
    """把任意倍率吸附到最近的一档线宽；越界先钳回允许区间。

    档位是产品决定（细/标准/粗），模型层只保证落点合法：脏值与越界值
    一律回到最近档，不让界面与持久化出现第四种线宽。
    """

    try:
        number = float(value)
    except (TypeError, ValueError):
        number = LINE_WIDTH_SCALE_DEFAULT
    if not math.isfinite(number):
        number = LINE_WIDTH_SCALE_DEFAULT
    clamped = min(LINE_WIDTH_SCALE_MAX, max(LINE_WIDTH_SCALE_MIN, number))
    # 距离相同时取较小的一档：1.05 这类中点值不因四舍五入跳到更粗的一侧。
    return min(LINE_WIDTH_TIERS, key=lambda tier: (abs(tier - clamped), tier))


@dataclass(frozen=True, slots=True)
class CanvasSpec:
    size: Size2D
    preset: CanvasPreset
    unit: LengthUnit
    ratio_locked: bool
    plot_frame: PlotFrame
    margin_mm: float = 0.0
    background: BackgroundMode = BackgroundMode.TRANSPARENT
    background_color: str = "#FFFFFF"
    # 画布面板的默认档位是“拉伸填满”；DTO 缺省仍保持“保持比例”，
    # 避免非 UI 调用方（测试夹具/旧快照）被静默改变导出几何。
    layout_mode: CanvasLayoutMode = CanvasLayoutMode.CONTAIN
    # 字号/线宽是否随版框缩放（所见即所得）；关闭时按 96DPI 物理尺寸出图。
    scale_styles: bool = True
    # 导出图文的相对大小；随画布缩放开启时乘在样式倍率上。
    text_scale: float = TEXT_SCALE_DEFAULT
    # 线宽倍率：只作用于描边宽度，与字号倍率彼此独立（两者不互相牵制）。
    line_width_scale: float = LINE_WIDTH_SCALE_DEFAULT

    def __post_init__(self) -> None:
        # Qt 的 QComboBox.currentData() 可能把 StrEnum 返回为普通字符串；
        # 在 DTO 边界恢复枚举，避免后续按 .value 持久化时崩溃。
        object.__setattr__(self, "unit", LengthUnit(self.unit))
        object.__setattr__(self, "preset", CanvasPreset(self.preset))
        object.__setattr__(self, "background", BackgroundMode(self.background))
        object.__setattr__(self, "layout_mode", CanvasLayoutMode(self.layout_mode))
        object.__setattr__(self, "scale_styles", bool(self.scale_styles))
        value = self.text_scale
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("文字倍率必须是 0.8–1.3 的数字")
        scale = float(value)
        if not math.isfinite(scale) or not (TEXT_SCALE_MIN <= scale <= TEXT_SCALE_MAX):
            raise ValueError("文字倍率必须在 0.8–1.3 之间")
        object.__setattr__(self, "text_scale", scale)
        width_value = self.line_width_scale
        if isinstance(width_value, bool) or not isinstance(
            width_value, (int, float)
        ):
            raise ValueError("线宽倍率必须是 0.6–1.5 的数字")
        width_scale = float(width_value)
        if not math.isfinite(width_scale) or not (
            LINE_WIDTH_SCALE_MIN <= width_scale <= LINE_WIDTH_SCALE_MAX
        ):
            raise ValueError("线宽倍率必须在 0.6–1.5 之间")
        object.__setattr__(self, "line_width_scale", width_scale)
        # 两档布局都由布局算法保证版框在画布内；模型层不再重复限制，
        # 也允许旧调用传入手工版框（保留能力，无 UI 入口）。
        object.__setattr__(self, "margin_mm", _nonnegative(self.margin_mm, "画布边距"))


@dataclass(frozen=True, slots=True)
class RasterBudget:
    pixel_limit: int = 40_000_000
    bytes_per_pixel: int = 4
    headroom_ratio: float = 1.35

    def __post_init__(self) -> None:
        if self.pixel_limit < 1 or self.bytes_per_pixel < 1:
            raise ValueError("像素和字节预算必须为正")
        ratio = float(self.headroom_ratio)
        if not math.isfinite(ratio) or ratio < 1.0:
            raise ValueError("预算余量倍数必须至少为 1")
        object.__setattr__(self, "headroom_ratio", ratio)


@dataclass(frozen=True, slots=True)
class OutputSpec:
    format: OutputFormat
    action: ExportAction
    dpi: float = 300.0
    background: BackgroundMode = BackgroundMode.TRANSPARENT
    include_elements: frozenset[str] = field(
        default_factory=lambda: DEFAULT_EXPORT_ELEMENTS
    )
    hidden_cursors: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    hidden_regions: frozenset[tuple[str, int]] = field(default_factory=frozenset)
    budget: RasterBudget = field(default_factory=RasterBudget)
    target_path: Path | None = None
    # 仅确认覆盖已存在目标时为真；否则提交必须原子地拒绝并发新目标。
    overwrite_existing: bool = True

    def __post_init__(self) -> None:
        dpi = _positive(self.dpi, "DPI")
        if dpi > 2400:
            raise ValueError("DPI 不能超过 2400")
        object.__setattr__(self, "dpi", dpi)
        object.__setattr__(self, "include_elements", frozenset(self.include_elements))
        object.__setattr__(
            self,
            "hidden_cursors",
            frozenset(tuple(item) for item in self.hidden_cursors),
        )
        object.__setattr__(
            self,
            "hidden_regions",
            frozenset(tuple(item) for item in self.hidden_regions),
        )
        object.__setattr__(self, "overwrite_existing", bool(self.overwrite_existing))
        if self.action == ExportAction.CLIPBOARD and self.format != OutputFormat.PNG:
            raise ValueError("剪贴板动作固定使用 PNG")
        if (
            self.format == OutputFormat.JPEG
            and self.background == BackgroundMode.TRANSPARENT
        ):
            raise ValueError("JPEG 不支持透明背景")


def normalize_export_view_ranges(
    plot_ids: tuple[str, ...],
    view_ranges: Mapping[str, tuple[float, float, float, float]] | None,
) -> tuple[tuple[str, float, float, float, float], ...]:
    """按快照顺序冻结预览范围；拒绝缺项/多项，避免静默导错视图。"""

    if view_ranges is None:
        return ()
    if len(set(plot_ids)) != len(plot_ids) or set(view_ranges) != set(plot_ids):
        raise ValueError("预览范围必须与快照子图一一对应")
    normalized: list[tuple[str, float, float, float, float]] = []
    for plot_id in plot_ids:
        values = tuple(float(value) for value in view_ranges[plot_id])
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            raise ValueError("预览范围必须是四个有限数")
        if values[1] <= values[0] or values[3] <= values[2]:
            raise ValueError("预览范围终点必须大于起点")
        normalized.append((plot_id, *values))
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class ExportTask:
    task_id: str
    generation: int
    snapshot_id: str
    canvas: CanvasSpec
    output: OutputSpec
    # 本次成品实际使用的预览范围；空值表示沿用快照打开时范围。
    view_ranges: tuple[tuple[str, float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        normalized: list[tuple[str, float, float, float, float]] = []
        seen: set[str] = set()
        for entry in self.view_ranges:
            if len(entry) != 5 or not entry[0] or entry[0] in seen:
                raise ValueError("导出视图范围必须包含唯一 plot_id 和四个坐标")
            values = tuple(float(value) for value in entry[1:])
            if not all(math.isfinite(value) for value in values):
                raise ValueError("导出视图范围必须是有限数")
            if values[1] <= values[0] or values[3] <= values[2]:
                raise ValueError("导出视图范围终点必须大于起点")
            seen.add(entry[0])
            normalized.append((entry[0], *values))
        object.__setattr__(self, "view_ranges", tuple(normalized))


@dataclass(frozen=True, slots=True)
class FileCommitResult:
    format: OutputFormat
    path: Path
    status: CommitStatus
    error: str = ""


@dataclass(frozen=True, slots=True)
class ClipboardCommitResult:
    format: OutputFormat
    status: CommitStatus
    error: str = ""
