"""导出工作台的纯数据模型。

画布和标注的权威物理单位是 mm；模型层不依赖 Qt，也不持有源
QGraphicsItem、ViewBox、PlotPage、manager 或定时器。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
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
    PPT_4_3 = "ppt_4_3"
    DOC_3_2 = "doc_3_2"
    A4_LANDSCAPE = "a4_landscape"
    CUSTOM = "custom"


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


def _frozen_array(values: np.ndarray, name: str) -> np.ndarray:
    array = np.array(values, copy=True, order="C")
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} 必须是非空一维数组")
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} 必须是实数数组")
    array.setflags(write=False)
    return array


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
class CurveSnapshot:
    curve_id: str
    var_name: str
    x_data: np.ndarray
    y_data: np.ndarray
    color: str = "#1658DB"
    line_width: float = 1.0
    line_style: str = "solid"
    symbol: str | None = None
    symbol_size: float = 5.0
    visible: bool = True
    display_name: str = ""
    unit: str = ""
    original_index: int = 0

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


@dataclass(frozen=True, slots=True)
class LegendEntrySnapshot:
    curve_id: str
    label: str
    color: str
    line_style: str = "solid"
    symbol: str | None = None


@dataclass(frozen=True, slots=True)
class LegendSnapshot:
    entries: tuple[LegendEntrySnapshot, ...] = ()
    visible: bool = True
    position: str = "top-left"
    font_family: str = ""
    font_size_pt: float = 9.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(
            self, "font_size_pt", _positive(self.font_size_pt, "图例字号")
        )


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

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "font_size_pt", _positive(self.font_size_pt, "轴字号")
        )
        alpha = float(self.grid_alpha)
        if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError("网格透明度必须在 0 到 1 之间")
        object.__setattr__(self, "grid_alpha", alpha)


@dataclass(frozen=True, slots=True)
class CursorSnapshot:
    x_value: float
    y_value: float
    label: str = ""
    color: str = "#C62828"
    visible: bool = True
    line_width: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.x_value)) or not math.isfinite(
            float(self.y_value)
        ):
            raise ValueError("游标坐标必须是有限数")
        object.__setattr__(self, "line_width", _positive(self.line_width, "游标线宽"))


@dataclass(frozen=True, slots=True)
class RegionSnapshot:
    x_min: float
    x_max: float
    color: str = "#F9A825"
    alpha: float = 0.18
    visible: bool = True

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
    show_legend: bool = True
    show_grid: bool = True
    show_cursors: bool = True
    show_regions: bool = True

    def __post_init__(self) -> None:
        if not self.plot_id:
            raise ValueError("plot_id 不能为空")
        object.__setattr__(self, "curves", tuple(self.curves))
        object.__setattr__(self, "cursors", tuple(self.cursors))
        object.__setattr__(self, "regions", tuple(self.regions))
        for name, values in (("x_range", self.x_range), ("y_range", self.y_range)):
            if len(values) != 2 or not all(math.isfinite(float(v)) for v in values):
                raise ValueError(f"{name} 必须是两个有限数")
            if float(values[1]) <= float(values[0]):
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

    def __post_init__(self) -> None:
        if self.rows < 1 or self.cols < 1:
            raise ValueError("布局行列必须至少为 1")
        if len(self.row_weights) != self.rows:
            raise ValueError("行高权重数量必须与行数一致")
        if any(not math.isfinite(float(v)) or float(v) <= 0 for v in self.row_weights):
            raise ValueError("行高权重必须是有限正数")
        object.__setattr__(self, "row_weights", tuple(float(v) for v in self.row_weights))
        object.__setattr__(self, "plot_ids", tuple(self.plot_ids))
        if not self.plot_ids:
            raise ValueError("布局至少需要一个子图")


@dataclass(frozen=True, slots=True)
class SourceSignature:
    data_version: int
    curve_tokens: tuple[str, ...]
    view_ranges: tuple[tuple[float, float, float, float], ...]
    layout: tuple[int, int, tuple[float, ...]]
    window_size: tuple[int, int]

    def __post_init__(self) -> None:
        object.__setattr__(self, "curve_tokens", tuple(self.curve_tokens))
        object.__setattr__(self, "view_ranges", tuple(self.view_ranges))
        object.__setattr__(self, "layout", tuple(self.layout))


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
        object.__setattr__(self, "plots", tuple(self.plots))
        ids = [plot.plot_id for plot in self.plots]
        if len(ids) != len(set(ids)):
            raise ValueError("快照中的 plot_id 不能重复")
        if tuple(ids) != self.layout.plot_ids:
            raise ValueError("布局顺序必须与快照子图顺序一致")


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

    def __post_init__(self) -> None:
        # 铺满画布允许版框超出边界并由渲染器裁切；含入/居中模式由布局算法
        # 保证版框在画布内。模型层不再重复限制，避免拒绝合法的铺满态。
        object.__setattr__(
            self, "margin_mm", _nonnegative(self.margin_mm, "画布边距")
        )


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
        default_factory=lambda: frozenset(
            {"curves", "legend", "title", "axes", "grid", "cursors", "regions"}
        )
    )
    budget: RasterBudget = field(default_factory=RasterBudget)
    target_path: Path | None = None

    def __post_init__(self) -> None:
        dpi = _positive(self.dpi, "DPI")
        if dpi > 2400:
            raise ValueError("DPI 不能超过 2400")
        object.__setattr__(self, "dpi", dpi)
        object.__setattr__(self, "include_elements", frozenset(self.include_elements))
        if self.action == ExportAction.CLIPBOARD and self.format != OutputFormat.PNG:
            raise ValueError("剪贴板动作固定使用 PNG")
        if self.format == OutputFormat.JPEG and self.background == BackgroundMode.TRANSPARENT:
            raise ValueError("JPEG 不支持透明背景")


@dataclass(frozen=True, slots=True)
class ExportTask:
    task_id: str
    generation: int
    snapshot_id: str
    canvas: CanvasSpec
    output: OutputSpec


@dataclass(frozen=True, slots=True)
class FileCommitResult:
    format: OutputFormat
    path: Path
    status: CommitStatus
    error: str = ""
