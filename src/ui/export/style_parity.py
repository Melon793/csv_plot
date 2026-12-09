"""导出图元样式捕获、规范化与逐字段等价校验。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QApplication
from pyqtgraph.graphicsItems.PlotCurveItem import PlotCurveItem
from pyqtgraph.graphicsItems.ScatterPlotItem import ScatterPlotItem

from src.core.export_models import (
    BrushSnapshot,
    CurveSnapshot,
    PenSnapshot,
    TextStyleSnapshot,
)


class StyleParityError(RuntimeError):
    """源样式与导出成品图元不一致。"""


class CaptureStyleError(ValueError):
    """源样式超出导出闭合域。"""


_LINE_STYLES = {
    Qt.PenStyle.SolidLine: "solid",
    Qt.PenStyle.DashLine: "dash",
    Qt.PenStyle.DotLine: "dot",
    Qt.PenStyle.DashDotLine: "dash_dot",
    Qt.PenStyle.DashDotDotLine: "dash_dot_dot",
    Qt.PenStyle.CustomDashLine: "custom",
    Qt.PenStyle.NoPen: "none",
}
_PEN_CAPS = {
    Qt.PenCapStyle.FlatCap: "flat",
    Qt.PenCapStyle.SquareCap: "square",
    Qt.PenCapStyle.RoundCap: "round",
}
_PEN_JOINS = {
    Qt.PenJoinStyle.BevelJoin: "bevel",
    Qt.PenJoinStyle.MiterJoin: "miter",
    Qt.PenJoinStyle.RoundJoin: "round",
}
_DEFAULT_DASH_PATTERNS = {
    "dash": (4.0, 2.0),
    "dot": (1.0, 2.0),
    "dash_dot": (4.0, 2.0, 1.0, 2.0),
    "dash_dot_dot": (4.0, 2.0, 1.0, 2.0, 1.0, 2.0),
}
_SUPPORTED_SYMBOLS = frozenset(
    {
        "o",
        "s",
        "t",
        "t1",
        "t2",
        "t3",
        "d",
        "+",
        "x",
        "p",
        "h",
        "star",
        "|",
        "_",
        "arrow_up",
        "arrow_right",
        "arrow_down",
        "arrow_left",
        "crosshair",
    }
)


def color_name(value: Any) -> str:
    if isinstance(value, QColor):
        return value.name(QColor.NameFormat.HexArgb).upper()
    if isinstance(value, (tuple, list)) and len(value) in (3, 4):
        return QColor(*value).name(QColor.NameFormat.HexArgb).upper()
    return QColor(str(value)).name(QColor.NameFormat.HexArgb).upper()


def as_pen(value: Any) -> QPen | None:
    if value is None or isinstance(value, QPen):
        return value
    try:
        return pg.mkPen(value)
    except Exception as exc:
        raise CaptureStyleError("画笔格式无法解析") from exc


def as_brush(value: Any) -> QBrush | None:
    if value is None or isinstance(value, QBrush):
        return value
    try:
        return pg.mkBrush(value)
    except Exception as exc:
        raise CaptureStyleError("填充格式无法解析") from exc


def pen_style(pen: QPen | None) -> str:
    if pen is None:
        return "solid"
    try:
        return _LINE_STYLES[pen.style()]
    except KeyError as exc:
        raise CaptureStyleError(f"未知画笔线型: {pen.style()}") from exc


def logical_cosmetic_width(pen: QPen, dpr: float) -> float:
    """把 cosmetic 笔宽折回 96DPI 逻辑像素。

    pyqtgraph 的 mkPen 默认 cosmetic，笔宽按设备像素绘制。抓取侧若直接把 widthF
    当逻辑像素，Retina 上所有笔画会粗一倍。下限 0.5 只兜底 DPR>=3 的极细笔，且保持
    单调（1→0.5、1.25→0.5、2→0.667），不会让细线比粗线更细。
    """

    width = float(pen.widthF())
    if not pen.isCosmetic():
        return width
    ratio = float(dpr)
    if not math.isfinite(ratio) or ratio <= 0.0:
        ratio = 1.0
    # 下限只兜“被 DPR 除细”的笔：1× 屏原样返回，3× 屏 1px 不再低于 0.5。
    return max(width / ratio, min(width, 0.5))


def pen_snapshot(
    pen: Any, *, width_fallback: float = 1.0, dpr: float | None = None
) -> PenSnapshot:
    """规范化画笔；dpr 仅由捕获侧传入，提取/校验路径必须保持 None（原样 widthF）。"""

    normalized = as_pen(pen)
    if normalized is None:
        return PenSnapshot(width_px=width_fallback, visible=False)
    width = (
        float(normalized.widthF())
        if dpr is None
        else logical_cosmetic_width(normalized, dpr)
    )
    return PenSnapshot(
        color=color_name(normalized.color()),
        width_px=width,
        style=pen_style(normalized),
        visible=normalized.style() != Qt.PenStyle.NoPen,
        dash_pattern=tuple(float(value) for value in normalized.dashPattern()),
        cap=_PEN_CAPS[normalized.capStyle()],
        join=_PEN_JOINS[normalized.joinStyle()],
        dash_offset=float(normalized.dashOffset()),
    )


def brush_snapshot(brush: Any) -> BrushSnapshot:
    normalized = as_brush(brush)
    if normalized is None or normalized.style() == Qt.BrushStyle.NoBrush:
        return BrushSnapshot(style="none")
    gradient = normalized.gradient()
    if normalized.style() == Qt.BrushStyle.LinearGradientPattern and isinstance(
        gradient, QLinearGradient
    ):
        return BrushSnapshot(
            style="gradient",
            gradient_start_px=(gradient.start().x(), gradient.start().y()),
            gradient_end_px=(gradient.finalStop().x(), gradient.finalStop().y()),
            gradient_stops=tuple(
                (float(position), color_name(color))
                for position, color in gradient.stops()
            ),
        )
    if normalized.style() != Qt.BrushStyle.SolidPattern:
        raise CaptureStyleError(f"未知填充样式: {normalized.style()}")
    return BrushSnapshot(color=color_name(normalized.color()))


def _reject_per_point(value: Any, field: str) -> None:
    if isinstance(value, (list, np.ndarray)):
        raise CaptureStyleError(f"逐点 {field} 曲线暂不支持导出")


def _validate_pen_domain(pen: QPen | None, field: str) -> None:
    if pen is None or pen.style() == Qt.PenStyle.NoPen:
        return
    if not math.isfinite(pen.widthF()) or pen.widthF() <= 0.0:
        raise CaptureStyleError(f"{field} 零宽或非有限线宽超出闭合域")
    if pen.brush().style() not in (Qt.BrushStyle.NoBrush, Qt.BrushStyle.SolidPattern):
        raise CaptureStyleError(f"{field} 渐变或纹理超出闭合域")


def validate_curve_domain(
    item: pg.PlotDataItem,
    *,
    curve_type: type[PlotCurveItem] = PlotCurveItem,
) -> tuple[QPen | None, Any, Any]:
    curve = getattr(item, "curve", None)
    scatter = getattr(item, "scatter", None)
    if type(item) is not pg.PlotDataItem:
        raise CaptureStyleError("曲线使用自定义数据项类，暂不支持导出")
    if type(curve) is not curve_type:
        raise CaptureStyleError("曲线使用自定义绘制子类，暂不支持导出")
    if type(scatter) is not ScatterPlotItem:
        raise CaptureStyleError("曲线使用自定义散点绘制子类，暂不支持导出")
    curve_opts = curve.opts
    scatter_opts = scatter.opts
    connect = curve_opts.get("connect", "finite")
    step_mode = curve_opts.get("stepMode")
    symbol = scatter_opts.get("symbol")
    if not isinstance(connect, str) or connect not in {
        "auto",
        "finite",
        "all",
        "pairs",
    }:
        raise CaptureStyleError("曲线 connect 模式超出闭合域")
    if step_mode not in {None, "left", "right"}:
        raise CaptureStyleError("曲线 stepMode 超出闭合域")
    if not item.transform().isIdentity() or item.graphicsEffect() is not None:
        raise CaptureStyleError("曲线父项变换或效果超出闭合域")
    for owner, opts in ((curve, curve_opts), (scatter, scatter_opts)):
        if not owner.transform().isIdentity():
            raise CaptureStyleError("曲线图元变换超出闭合域")
        if owner.graphicsEffect() is not None:
            raise CaptureStyleError("曲线图元效果超出闭合域")
        if getattr(owner, "_exportOpts", False) not in (False, None):
            raise CaptureStyleError("曲线包含导出专用绘制覆盖，暂不支持导出")
        if opts.get("antialias") != pg.getConfigOption("antialias"):
            raise CaptureStyleError("曲线抗锯齿样式超出闭合域")
        if opts.get("compositionMode") not in (
            None,
            QPainter.CompositionMode_SourceOver,
        ):
            raise CaptureStyleError("曲线合成模式超出闭合域")
        if not math.isclose(float(owner.opacity()), 1.0, abs_tol=1e-9):
            raise CaptureStyleError("曲线透明度超出闭合域")
    if not math.isclose(float(item.opacity()), 1.0, abs_tol=1e-9):
        raise CaptureStyleError("曲线父项透明度超出闭合域")
    if curve_opts.get("fillLevel") is not None or curve_opts.get("fillOutline"):
        raise CaptureStyleError("曲线填充超出闭合域")
    fill_brush = as_brush(curve_opts.get("brush"))
    if fill_brush is not None and fill_brush.style() != Qt.BrushStyle.NoBrush:
        raise CaptureStyleError("曲线填充超出闭合域")
    shadow_pen = as_pen(curve_opts.get("shadowPen"))
    if shadow_pen is not None and shadow_pen.style() != Qt.PenStyle.NoPen:
        raise CaptureStyleError("曲线阴影超出闭合域")
    if curve_opts.get("segmentedLineMode") != pg.getConfigOption("segmentedLineMode"):
        raise CaptureStyleError("曲线分段绘制模式超出闭合域")
    if symbol is not None and (
        not isinstance(symbol, str) or symbol not in _SUPPORTED_SYMBOLS
    ):
        raise CaptureStyleError("曲线 symbol 必须是受支持名称")
    for field in ("size", "pen", "brush"):
        _reject_per_point(scatter_opts.get(field), field)
    data = scatter.data
    if "size" in data.dtype.names and np.any(data["size"] != -1):
        raise CaptureStyleError("逐点 symbolSize 曲线暂不支持导出")
    if "symbol" in data.dtype.names and any(
        value not in (None, "") for value in data["symbol"]
    ):
        raise CaptureStyleError("逐点 symbol 曲线暂不支持导出")
    for field in ("pen", "brush"):
        if field in data.dtype.names and any(
            value is not None for value in data[field]
        ):
            raise CaptureStyleError(f"逐点 symbol{field.title()} 曲线暂不支持导出")
    if "visible" in data.dtype.names and not np.all(data["visible"]):
        raise CaptureStyleError("逐点 visible 曲线暂不支持导出")
    pen = as_pen(curve_opts.get("pen"))
    pen_style(pen)
    _validate_pen_domain(pen, "主线画笔")
    if pen is not None and pen.style() != Qt.PenStyle.NoPen and not pen.isCosmetic():
        raise CaptureStyleError("非 cosmetic 主线宽暂不支持导出")
    symbol_pen = as_pen(scatter_opts.get("pen"))
    pen_style(symbol_pen)
    _validate_pen_domain(symbol_pen, "散点画笔")
    if (
        symbol_pen is not None
        and symbol_pen.style() != Qt.PenStyle.NoPen
        and symbol_pen.isCosmetic() != bool(scatter_opts.get("pxMode", True))
    ):
        raise CaptureStyleError("散点画笔坐标空间超出闭合域")
    symbol_brush = as_brush(scatter_opts.get("brush"))
    if symbol_brush is not None:
        brush_snapshot(symbol_brush)
    return pen, symbol_pen, symbol_brush


def uses_custom_dash(style: str, pattern: tuple[float, ...]) -> bool:
    return bool(pattern) and (
        style not in _DEFAULT_DASH_PATTERNS
        or tuple(pattern) != _DEFAULT_DASH_PATTERNS[style]
    )


def pen_style_dict(
    spec: PenSnapshot | QPen | None, *, logical_scale: float = 1.0
) -> dict:
    normalized = spec if isinstance(spec, PenSnapshot) else pen_snapshot(spec)
    if not normalized.visible:
        return {
            "color": color_name("#FF000000"),
            "line_width": 1.0,
            "line_style": "none",
            "visible": False,
            "dash_pattern": (),
            "cap": "flat",
            "join": "bevel",
            "dash_offset": 0.0,
        }
    dash_pattern = tuple(float(value) for value in normalized.dash_pattern)
    if not dash_pattern:
        dash_pattern = _DEFAULT_DASH_PATTERNS.get(normalized.style, ())
    return {
        "color": color_name(normalized.color),
        "line_width": float(normalized.width_px) / logical_scale,
        "line_style": (
            "custom"
            if normalized.visible and uses_custom_dash(normalized.style, dash_pattern)
            else normalized.style
        ),
        "visible": bool(normalized.visible),
        "dash_pattern": dash_pattern,
        "cap": normalized.cap,
        "join": normalized.join,
        "dash_offset": float(normalized.dash_offset),
    }


def brush_style_dict(
    spec: BrushSnapshot | QBrush | None, *, logical_scale: float = 1.0
) -> dict:
    normalized = spec if isinstance(spec, BrushSnapshot) else brush_snapshot(spec)
    gradient_scale = logical_scale if normalized.style == "gradient" else 1.0
    return {
        "style": normalized.style,
        "color": color_name(normalized.color),
        "gradient_start_px": tuple(
            float(value) / gradient_scale for value in normalized.gradient_start_px
        ),
        "gradient_end_px": tuple(
            float(value) / gradient_scale for value in normalized.gradient_end_px
        ),
        "gradient_stops": tuple(
            (float(position), color) for position, color in normalized.gradient_stops
        ),
    }


def effective_connect(connect: str, x_data: np.ndarray, y_data: np.ndarray) -> str:
    if connect != "auto":
        return connect
    return (
        "all" if np.isfinite(x_data).all() and np.isfinite(y_data).all() else "finite"
    )


def curve_style_from_snapshot(curve: CurveSnapshot) -> dict:
    pen = (
        PenSnapshot(
            color=curve.color,
            width_px=curve.line_width,
            style=curve.line_style,
            visible=curve.has_pen,
            dash_pattern=curve.dash_pattern,
            cap=curve.pen_cap,
            join=curve.pen_join,
            dash_offset=curve.dash_offset,
        )
        if curve.has_pen and curve.visible and curve.curve_visible
        else PenSnapshot(style="none", visible=False)
    )
    symbol = (
        curve.symbol
        if curve.visible
        and curve.scatter_visible
        and bool(curve.symbol)
        and curve.symbol != "None"
        else None
    )
    line_visible = bool(curve.visible and curve.curve_visible and curve.has_pen)
    if symbol is None:
        symbol_size = 0.0
        symbol_pen = PenSnapshot(visible=False)
        symbol_brush = BrushSnapshot(style="none")
    else:
        symbol_size = float(curve.symbol_size)
        symbol_pen = curve.symbol_pen
        symbol_brush = curve.symbol_brush
    return {
        "px_mode": bool(curve.px_mode),
        "use_cache": bool(curve.scatter_use_cache),
        "pen": pen_style_dict(pen),
        "symbol": symbol,
        "symbol_size": symbol_size,
        "symbol_pen": pen_style_dict(symbol_pen),
        "symbol_brush": brush_style_dict(symbol_brush),
        "step_mode": curve.step_mode if line_visible else None,
        "connect": (
            effective_connect(curve.connect, curve.x_data, curve.y_data)
            if line_visible
            else None
        ),
        "z_value": float(curve.z_value),
        "curve_visible": bool(curve.visible and curve.curve_visible),
        "scatter_visible": bool(curve.visible and curve.scatter_visible),
        "curve_z_value": float(curve.curve_z_value),
        "scatter_z_value": float(curve.scatter_z_value),
    }


def extract_curve_style(
    item: pg.PlotDataItem,
    *,
    logical_scale: float = 1.0,
    symbol_scale: float | None = None,
    symbol_size_scale: float | None = None,
    line_factor: float = 1.0,
) -> dict:
    """从成品图元反推样式。

    line_factor 是线宽档位系数：data-space 图元的笔宽落在数据单位里
    （不经过 mm 换算），档位只能直接乘在源宽度上，归一化时要用同一个系数
    除回去，否则成品比源宽一个档位。
    """
    if symbol_scale is None:
        symbol_scale = logical_scale
    if symbol_size_scale is None:
        symbol_size_scale = symbol_scale
    curve = item.curve
    scatter = item.scatter
    curve_opts = curve.opts
    scatter_opts = scatter.opts
    parent_visible = bool(item.isVisible())
    curve_visible = bool(parent_visible and curve.isVisible())
    scatter_visible = bool(parent_visible and scatter.isVisible())
    curve_pen = as_pen(curve_opts.get("pen")) if curve_visible else None
    line_visible = bool(
        curve_pen is not None and curve_pen.style() != Qt.PenStyle.NoPen
    )
    x_data, y_data = curve.getData()
    connect = (
        effective_connect(curve_opts.get("connect", "finite"), x_data, y_data)
        if line_visible and x_data is not None and y_data is not None
        else None
    )
    step_mode = curve_opts.get("stepMode") if line_visible else None
    symbol = scatter_opts.get("symbol") if scatter_visible else None
    if not symbol or symbol == "None":
        symbol = None
    if symbol is None:
        symbol_size = 0.0
        symbol_pen = PenSnapshot(visible=False)
        symbol_brush = BrushSnapshot(style="none")
    else:
        symbol_size = float(scatter_opts.get("size", 0.0)) / symbol_size_scale
        symbol_pen = pen_snapshot(scatter_opts.get("pen"))
        symbol_brush = brush_snapshot(scatter_opts.get("brush"))
    return {
        "px_mode": bool(scatter_opts.get("pxMode", True)),
        "use_cache": bool(scatter_opts.get("useCache", True)),
        "pen": pen_style_dict(curve_pen, logical_scale=logical_scale),
        "symbol": symbol,
        "symbol_size": symbol_size,
        "symbol_pen": pen_style_dict(
            symbol_pen,
            logical_scale=(
                logical_scale
                if scatter_opts.get("pxMode", True)
                else line_factor
            ),
        ),
        "symbol_brush": brush_style_dict(symbol_brush, logical_scale=symbol_scale),
        "step_mode": step_mode,
        "connect": connect,
        "z_value": float(item.zValue()),
        "curve_visible": curve_visible,
        "scatter_visible": scatter_visible,
        "curve_z_value": float(curve.zValue()),
        "scatter_z_value": float(scatter.zValue()),
    }


def text_style_from_snapshot(
    style: TextStyleSnapshot, *, logical_scale: float = 1.0
) -> dict:
    return {
        "font_family": style.font_family or QApplication.font().family(),
        "font_size_pt": float(style.font_size_pt),
        "color": color_name(style.color),
        "fill": brush_style_dict(style.fill, logical_scale=logical_scale),
        "border": pen_style_dict(style.border, logical_scale=logical_scale),
        "anchor": tuple(float(value) for value in style.anchor),
        "opacity": float(style.opacity),
        "angle": float(style.angle),
        "document_left_margin_px": float(style.document_left_margin_px),
    }


def extract_text_style(item: pg.TextItem, *, logical_scale: float = 1.0) -> dict:
    text_item = item.textItem
    font = text_item.font()
    size = font.pointSizeF()
    if size <= 0:
        size = float(font.pointSize())
    if size <= 0:
        pixels = font.pixelSize()
        size = max(1.0, pixels * 72.0 / 96.0) if pixels > 0 else 9.0
    frame = text_item.document().rootFrame()
    # px 语义文本项（游标标签）把 96DPI pt 与文档边距原样存进图元，
    # 填充/边框仍是 mm 场景单位；其余文本项整体按 mm 场景换算。
    px_units = bool(getattr(item, "_export_px_units", False))
    return {
        "font_family": font.family(),
        "font_size_pt": size if px_units else size * 96.0 / 25.4,
        "color": color_name(text_item.defaultTextColor()),
        "fill": brush_style_dict(item.fill, logical_scale=logical_scale),
        "border": pen_style_dict(item.border, logical_scale=logical_scale),
        "anchor": tuple(float(value) for value in item.anchor),
        "opacity": float(item.opacity()),
        "angle": float(item.rotation()),
        "document_left_margin_px": (
            float(frame.frameFormat().leftMargin())
            if px_units
            else float(frame.frameFormat().leftMargin()) / logical_scale
        ),
    }


def assert_style_equal(expected: Any, actual: Any, context: str) -> None:
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise StyleParityError(f"{context}: 样式结构不一致")
        for key, expected_value in expected.items():
            if key not in actual:
                raise StyleParityError(f"{context}: 字段 {key} 缺失")
            assert_style_equal(expected_value, actual[key], f"{context}.{key}")
        for key in actual.keys() - expected.keys():
            raise StyleParityError(f"{context}: 成品多出字段 {key}")
        return
    if isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(expected) != len(actual):
            raise StyleParityError(f"{context}: 序列长度不一致")
        for index, (expected_value, actual_value) in enumerate(zip(expected, actual)):
            assert_style_equal(expected_value, actual_value, f"{context}[{index}]")
        return
    if isinstance(expected, (float, int)) and isinstance(actual, (float, int)):
        if not math.isclose(float(expected), float(actual), rel_tol=1e-7, abs_tol=1e-7):
            raise StyleParityError(f"{context}: 源值 {expected!r}，成品值 {actual!r}")
        return
    if expected != actual:
        raise StyleParityError(f"{context}: 源值 {expected!r}，成品值 {actual!r}")
