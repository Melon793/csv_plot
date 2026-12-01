"""导出工作台的单位、画布、版框与资源预算计算。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.core.export_models import (
    CanvasPreset,
    LayoutSnapshot,
    LengthUnit,
    PlotFrame,
    RasterBudget,
    Size2D,
)

MM_PER_INCH = 25.4
POINTS_PER_INCH = 72.0
DEFAULT_DPI = 300.0

# 13⅓ × 7.5 inch：常见 16:9 宽屏演示文稿；内部保留精确比例。
PPT_16_9_SIZE_MM = Size2D(40.0 / 3.0 * MM_PER_INCH, 7.5 * MM_PER_INCH)
# 20:9：16:9 页面去掉标题带与底栏色标后的贴图区；与 16:9 预设同宽。
PPT_16_9_PLOT_SIZE_MM = Size2D(40.0 / 3.0 * MM_PER_INCH, 6.0 * MM_PER_INCH)
PPT_4_3_SIZE_MM = Size2D(10.0 * MM_PER_INCH, 7.5 * MM_PER_INCH)
DOC_3_2_LONG_EDGE_MM = 3200.0 / DEFAULT_DPI * MM_PER_INCH
DOC_3_2_SIZE_MM = Size2D(DOC_3_2_LONG_EDGE_MM, DOC_3_2_LONG_EDGE_MM * 2.0 / 3.0)
A4_LANDSCAPE_SIZE_MM = Size2D(297.0, 210.0)


def _finite(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限数")
    return number


def _positive(value: float, name: str) -> float:
    number = _finite(value, name)
    if number <= 0:
        raise ValueError(f"{name} 必须是正数")
    return number


def round_half_up(value: float) -> int:
    """非负尺寸四舍五入；0.5 明确向上，不使用 Python 的银行家舍入。"""

    number = _finite(value, "取整值")
    if number < 0:
        raise ValueError("尺寸取整值不能为负")
    return int(math.floor(number + 0.5))


def to_mm(value: float, unit: LengthUnit, *, dpi: float = DEFAULT_DPI) -> float:
    number = _finite(value, "尺寸")
    if unit == LengthUnit.MM:
        return number
    if unit == LengthUnit.CM:
        return number * 10.0
    if unit == LengthUnit.INCH:
        return number * MM_PER_INCH
    if unit == LengthUnit.PX:
        return number * MM_PER_INCH / _positive(dpi, "DPI")
    raise ValueError(f"未知长度单位：{unit}")


def from_mm(value_mm: float, unit: LengthUnit, *, dpi: float = DEFAULT_DPI) -> float:
    number = _finite(value_mm, "尺寸")
    if unit == LengthUnit.MM:
        return number
    if unit == LengthUnit.CM:
        return number / 10.0
    if unit == LengthUnit.INCH:
        return number / MM_PER_INCH
    if unit == LengthUnit.PX:
        return number / MM_PER_INCH * _positive(dpi, "DPI")
    raise ValueError(f"未知长度单位：{unit}")


def mm_to_points(value_mm: float) -> float:
    return _finite(value_mm, "尺寸") * POINTS_PER_INCH / MM_PER_INCH


def points_to_mm(value_pt: float) -> float:
    return _finite(value_pt, "pt 尺寸") * MM_PER_INCH / POINTS_PER_INCH


def points_to_pixels(value_pt: float, dpi: float) -> float:
    return _finite(value_pt, "pt 尺寸") * _positive(dpi, "DPI") / POINTS_PER_INCH


def physical_to_pixels(size: Size2D, dpi: float) -> tuple[int, int]:
    resolution = _positive(dpi, "DPI")
    return (
        max(1, round_half_up(size.width_mm / MM_PER_INCH * resolution)),
        max(1, round_half_up(size.height_mm / MM_PER_INCH * resolution)),
    )


def pixels_to_physical(width_px: int, height_px: int, dpi: float) -> Size2D:
    resolution = _positive(dpi, "DPI")
    if width_px < 1 or height_px < 1:
        raise ValueError("像素尺寸必须至少为 1")
    return Size2D(
        width_px * MM_PER_INCH / resolution,
        height_px * MM_PER_INCH / resolution,
    )


def dpi_to_pixels_per_meter(dpi: float) -> int:
    return max(1, round_half_up(_positive(dpi, "DPI") / 0.0254))


def pixels_per_meter_to_dpi(ppm: int) -> float:
    if ppm < 1:
        raise ValueError("像素/米必须至少为 1")
    return ppm * 0.0254


def preset_size(
    preset: CanvasPreset,
    *,
    current: Size2D | None = None,
    custom: Size2D | None = None,
) -> Size2D:
    if preset == CanvasPreset.CURRENT:
        if current is None:
            raise ValueError("当前图预设缺少源尺寸")
        return current
    if preset == CanvasPreset.PPT_16_9:
        return PPT_16_9_SIZE_MM
    if preset == CanvasPreset.PPT_16_9_PLOT:
        return PPT_16_9_PLOT_SIZE_MM
    if preset == CanvasPreset.PPT_4_3:
        return PPT_4_3_SIZE_MM
    if preset == CanvasPreset.DOC_3_2:
        return DOC_3_2_SIZE_MM
    if preset == CanvasPreset.A4_LANDSCAPE:
        return A4_LANDSCAPE_SIZE_MM
    if preset == CanvasPreset.CUSTOM:
        if custom is None:
            raise ValueError("自定义预设缺少尺寸")
        return custom
    raise ValueError(f"未知画布预设：{preset}")


def contain_frame(
    canvas: Size2D, content_aspect: float, margin_mm: float = 0.0
) -> PlotFrame:
    """含入内容，不裁切。"""

    aspect = _positive(content_aspect, "内容纵横比")
    margin = _finite(margin_mm, "边距")
    if margin < 0 or margin * 2.0 >= min(canvas.width_mm, canvas.height_mm):
        raise ValueError("边距过大")
    available_width = canvas.width_mm - margin * 2.0
    available_height = canvas.height_mm - margin * 2.0
    width = min(available_width, available_height * aspect)
    height = width / aspect
    return PlotFrame(
        (canvas.width_mm - width) / 2.0,
        (canvas.height_mm - height) / 2.0,
        width,
        height,
    )


def cover_frame(
    canvas: Size2D, content_aspect: float, margin_mm: float = 0.0
) -> PlotFrame:
    """铺满内容，允许超出画布并裁切。"""

    aspect = _positive(content_aspect, "内容纵横比")
    margin = _finite(margin_mm, "边距")
    if margin < 0 or margin * 2.0 >= min(canvas.width_mm, canvas.height_mm):
        raise ValueError("边距过大")
    available_width = canvas.width_mm - margin * 2.0
    available_height = canvas.height_mm - margin * 2.0
    width = max(available_width, available_height * aspect)
    height = width / aspect
    return PlotFrame(
        (canvas.width_mm - width) / 2.0,
        (canvas.height_mm - height) / 2.0,
        width,
        height,
    )


def stretch_frame(canvas: Size2D, margin_mm: float = 0.0) -> PlotFrame:
    """拉伸填满：版框恒为画布内缩边距的矩形，X/Y 各自映射，不留白不裁切。"""

    margin = _finite(margin_mm, "边距")
    if margin < 0 or margin * 2.0 >= min(canvas.width_mm, canvas.height_mm):
        raise ValueError("边距过大")
    return PlotFrame(
        margin,
        margin,
        canvas.width_mm - margin * 2.0,
        canvas.height_mm - margin * 2.0,
    )


def plot_frames_for_layout(
    layout: LayoutSnapshot, plot_frame: PlotFrame
) -> dict[str, PlotFrame]:
    total_weight = sum(layout.row_weights)
    frames: dict[str, PlotFrame] = {}
    y_mm = plot_frame.y_mm
    for row, weight in enumerate(layout.row_weights):
        height_mm = plot_frame.height_mm * weight / total_weight
        width_mm = plot_frame.width_mm / layout.cols
        for plot_id, (position_row, col) in zip(
            layout.plot_ids, layout.positions, strict=True
        ):
            if position_row == row:
                frames[plot_id] = PlotFrame(
                    plot_frame.x_mm + col * width_mm,
                    y_mm,
                    width_mm,
                    height_mm,
                )
        y_mm += height_mm
    return frames


def clamp_frame(frame: PlotFrame, canvas: Size2D) -> PlotFrame:
    """把不大于画布的版框限制在画布内；支持负坐标的铺满裁切版框。"""

    if (
        frame.width_mm > canvas.width_mm + 1e-9
        or frame.height_mm > canvas.height_mm + 1e-9
    ):
        raise ValueError("版框尺寸不能大于画布")
    width = min(frame.width_mm, canvas.width_mm)
    height = min(frame.height_mm, canvas.height_mm)
    x = min(max(frame.x_mm, 0.0), canvas.width_mm - width)
    y = min(max(frame.y_mm, 0.0), canvas.height_mm - height)
    return PlotFrame(x, y, width, height)


def resize_canvas_side(
    size: Size2D,
    *,
    width_mm: float | None = None,
    height_mm: float | None = None,
    ratio_locked: bool,
) -> Size2D:
    """按一个主尺寸更新画布；比例锁开启时另一边自动联动。"""

    if (width_mm is None) == (height_mm is None):
        raise ValueError("必须且只能提供一个主尺寸")
    if width_mm is not None:
        width = _positive(width_mm, "画布宽度")
        height = width / size.aspect if ratio_locked else size.height_mm
    else:
        height = _positive(height_mm, "画布高度")
        width = height * size.aspect if ratio_locked else size.width_mm
    return Size2D(width, height)


@dataclass(frozen=True, slots=True)
class WindowResizeResult:
    width: int
    height: int
    at_available_boundary: bool = False
    at_minimum_boundary: bool = False


def step_window_size(
    current: tuple[int, int],
    factor: float,
    *,
    available: tuple[int, int],
    minimum: tuple[int, int],
) -> WindowResizeResult:
    """按当前尺寸步进，并钳制到屏幕可用区和应用最小尺寸。"""

    if current[0] < 1 or current[1] < 1:
        raise ValueError("当前窗口尺寸非法")
    if available[0] < 1 or available[1] < 1:
        raise ValueError("屏幕可用区非法")
    if minimum[0] < 1 or minimum[1] < 1:
        raise ValueError("应用最小尺寸非法")
    scale = _positive(factor, "窗口缩放倍数")
    target_width = max(1, round_half_up(current[0] * scale))
    target_height = max(1, round_half_up(current[1] * scale))
    lower_width = min(max(1, minimum[0]), available[0])
    lower_height = min(max(1, minimum[1]), available[1])
    width = min(max(target_width, lower_width), available[0])
    height = min(max(target_height, lower_height), available[1])
    return WindowResizeResult(
        width,
        height,
        at_available_boundary=(width == available[0] or height == available[1]),
        at_minimum_boundary=(width == lower_width or height == lower_height),
    )


@dataclass(frozen=True, slots=True)
class RasterEstimate:
    width_px: int
    height_px: int
    pixels: int
    image_bytes: int
    planned_bytes: int
    within_pixel_limit: bool

    @property
    def within_budget(self) -> bool:
        return self.within_pixel_limit


def estimate_raster(
    size: Size2D, dpi: float, budget: RasterBudget = RasterBudget()
) -> RasterEstimate:
    width, height = physical_to_pixels(size, dpi)
    pixels = width * height
    image_bytes = pixels * budget.bytes_per_pixel
    planned_bytes = math.ceil(image_bytes * budget.headroom_ratio)
    return RasterEstimate(
        width,
        height,
        pixels,
        image_bytes,
        planned_bytes,
        pixels <= budget.pixel_limit,
    )
