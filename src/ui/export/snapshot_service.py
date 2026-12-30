"""GUI 线程内的单子图快照捕获。

只读取当前可见状态并复制成纯数据；不缓存源控件，也不修改源对象。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QRectF, QThread, Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import QApplication

from src.core.config import widget_alive
from src.core.data_types import name_with_unit

from src.core.export_models import (
    AxisSnapshot,
    AxisStyleSnapshot,
    BrushSnapshot,
    CaptureReason,
    CursorLabelSnapshot,
    CursorLeaderSnapshot,
    CursorPointSnapshot,
    CursorSnapshot,
    CursorTextSnapshot,
    CurveSnapshot,
    ExportScope,
    ExportSnapshot,
    LayoutSnapshot,
    LegendEntrySnapshot,
    LegendSnapshot,
    PenSnapshot,
    PlotSnapshot,
    RegionSnapshot,
    SourceSignature,
    TextStyleSnapshot,
    compute_source_digests,
)
from src.ui.export.style_parity import (
    CaptureStyleError,
    brush_snapshot as _normalize_brush_snapshot,
    color_name,
    pen_snapshot as _normalize_pen_snapshot,
    pen_style as _normalize_pen_style,
    validate_curve_domain,
)
from src.ui.widgets.plot_arrange_commit import page_layout_metrics


class SnapshotCaptureError(RuntimeError):
    """源状态不适合生成导出快照。"""


class SnapshotEmptyPlotError(SnapshotCaptureError):
    """单个子图没有可导出的曲线；整页捕获可跳过它而不是整页失败。"""


@dataclass(frozen=True, slots=True)
class _CaptureSource:
    pw: object
    source_window: object
    plot_item: object
    view_box: object
    data_version: int
    dpr: float
    plot_id: str


def _font_size_pt(font: QFont | None) -> float:
    if font is None:
        return 9.0
    size = font.pointSizeF()
    if size > 0:
        return size
    size = font.pointSize()
    if size > 0:
        return float(size)
    pixels = font.pixelSize()
    return max(1.0, pixels * 72.0 / 96.0) if pixels > 0 else 9.0


def _color_name(value) -> str:
    return color_name(value)


def _pen_style(pen) -> str:
    try:
        return _normalize_pen_style(pen)
    except CaptureStyleError as exc:
        raise SnapshotCaptureError(str(exc)) from exc


def _source_dpr(widget) -> float:
    """取被捕获控件的设备像素比；取不到按 1 处理，保证捕获不因控件状态中断。"""

    getter = getattr(widget, "devicePixelRatioF", None)
    try:
        ratio = float(getter()) if callable(getter) else 1.0
    except (RuntimeError, TypeError, ValueError):
        ratio = 1.0
    return ratio if math.isfinite(ratio) and ratio > 0.0 else 1.0


def _pen_snapshot(pen, *, dpr: float, width_fallback: float = 1.0) -> PenSnapshot:
    try:
        return _normalize_pen_snapshot(pen, width_fallback=width_fallback, dpr=dpr)
    except CaptureStyleError as exc:
        raise SnapshotCaptureError(str(exc)) from exc


def _brush_snapshot(brush) -> BrushSnapshot:
    try:
        return _normalize_brush_snapshot(brush)
    except CaptureStyleError as exc:
        raise SnapshotCaptureError(str(exc)) from exc


def _text_style_snapshot(
    item, fallback_color: str = "#FF000000", *, dpr: float
) -> TextStyleSnapshot:
    text_item = item.textItem
    document = text_item.document()
    frame = document.rootFrame()
    return TextStyleSnapshot(
        font_family=text_item.font().family(),
        font_size_pt=_font_size_pt(text_item.font()),
        color=_color_name(getattr(item, "color", fallback_color)),
        fill=_brush_snapshot(getattr(item, "fill", None)),
        border=_pen_snapshot(getattr(item, "border", None), dpr=dpr),
        anchor=tuple(float(value) for value in getattr(item, "anchor", (0.0, 0.5))),
        opacity=float(item.opacity()),
        angle=float(item.rotation()),
        document_left_margin_px=float(frame.frameFormat().leftMargin()),
    )


def _axis_style_snapshot(axis, plot_item, *, dpr: float) -> AxisStyleSnapshot:
    style = axis.style
    # sceneBoundingRect 包含旋转标签等子项，不能代表布局分配给轴的空间；
    # 左轴旋转后尤其会把整图高度误算成轴宽，重建布局时撑爆画布。
    plot_size = plot_item.geometry().size()
    axis_size = axis.geometry().size()
    width_ratio = (
        axis_size.width() / plot_size.width() if plot_size.width() > 0 else None
    )
    height_ratio = (
        axis_size.height() / plot_size.height() if plot_size.height() > 0 else None
    )
    label_font = axis.label.font()
    tick_text_offset = style.get("tickTextOffset", (5.0, 2.0))
    if not isinstance(tick_text_offset, (tuple, list)) or len(tick_text_offset) != 2:
        tick_text_offset = (5.0, 2.0)
    return AxisStyleSnapshot(
        visible=bool(axis.isVisible()),
        show_label=bool(axis.label.isVisible()),
        show_values=bool(style.get("showValues", True)),
        tick_length_px=float(style.get("tickLength", 5.0)),
        tick_text_offset_px=(float(tick_text_offset[0]), float(tick_text_offset[1])),
        font_family=(style.get("tickFont") or axis.font()).family(),
        font_size_pt=_font_size_pt(style.get("tickFont") or axis.font()),
        pen=_pen_snapshot(axis.pen(), dpr=dpr),
        text_pen=_pen_snapshot(axis.textPen(), dpr=dpr),
        tick_pen=_pen_snapshot(axis.tickPen(), dpr=dpr),
        label_font_family=label_font.family(),
        label_font_size_pt=_font_size_pt(label_font),
        label_angle=float(axis.label.rotation()),
        label_style=tuple(
            (str(key), str(value))
            for key, value in style.items()
            # tickFont 的 repr 含对象地址且已由独立字体字段捕获，不能进入
            # 语义签名；其余允许项均为可稳定序列化的纯样式值。
            if key != "tickFont"
        ),
        fixed_width_px=float(axis.fixedWidth) if axis.fixedWidth else None,
        fixed_height_px=float(axis.fixedHeight) if axis.fixedHeight else None,
        width_ratio=width_ratio,
        height_ratio=height_ratio,
        # 轴条按源像素尺寸记录；是否随画布放大由场景的样式倍率决定。
        source_width_px=float(axis_size.width()),
        source_height_px=float(axis_size.height()),
    )


def _normal_range(values: tuple[float, float] | list[float]) -> tuple[float, float]:
    low, high = (float(values[0]), float(values[1]))
    return (low, high) if low <= high else (high, low)


def _cursor_y(curve_item, x_value: float) -> float:
    x_data, y_data = curve_item.getData()
    finite = np.isfinite(x_data) & np.isfinite(y_data)
    if not finite.any():
        return 0.0
    xs = x_data[finite]
    ys = y_data[finite]
    index = int(np.searchsorted(xs, x_value))
    if index <= 0:
        return float(ys[0])
    if index >= len(xs):
        return float(ys[-1])
    left, right = xs[index - 1], xs[index]
    if right <= left:
        return float(ys[index])
    ratio = (x_value - left) / (right - left)
    return float(ys[index - 1] + (ys[index] - ys[index - 1]) * ratio)


def _grid_alpha(axis) -> float:
    value = axis.grid
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return min(1.0, max(0.0, float(value) / 255.0))
    return 0.25


def _tick_levels(axis) -> tuple[tuple[tuple[float, str], ...], ...]:
    levels: list[tuple[tuple[float, str], ...]] = []
    for level in getattr(axis, "_tickLevels", ()) or ():
        ticks: list[tuple[float, str]] = []
        for tick in level:
            if len(tick) < 2 or not math.isfinite(float(tick[0])):
                continue
            ticks.append((float(tick[0]), str(tick[1])))
        levels.append(tuple(ticks))
    return tuple(levels)


def _text_alignment(value) -> str:
    alignment = int(value) & int(Qt.AlignmentFlag.AlignHorizontal_Mask)
    if alignment == int(Qt.AlignmentFlag.AlignHCenter):
        return "center"
    if alignment == int(Qt.AlignmentFlag.AlignRight):
        return "right"
    return "left"


def _plot_layout_rect(plot_item) -> QRectF:
    # geometry() 是父坐标系矩形，再交给自身 mapRectToScene() 会重复叠加
    # 自身 pos；sceneBoundingRect() 只含控件自身、不含外溢子项，正是版框。
    return plot_item.sceneBoundingRect()


def _viewbox_layout_rect(view_box) -> QRectF:
    """ViewBox 自身几何矩形，不含 boundingRect 的 0.5 描边外扩。

    游标 x 值标签锚定在 ViewBox 底边（x 随数据坐标映射）。捕获与重建必须
    使用同一定义：若按整图归一化，字号倍率加宽轴带后标签会被推离游标线。
    """
    return view_box.mapRectToScene(view_box.mapRectFromParent(view_box.geometry()))


def _normalized_rect(
    rect: QRectF, base_rect: QRectF
) -> tuple[float, float, float, float]:
    if base_rect.width() <= 0.0 or base_rect.height() <= 0.0:
        return (0.0, 0.0, 1.0, 0.12)
    x = (rect.left() - base_rect.left()) / base_rect.width()
    y = (rect.top() - base_rect.top()) / base_rect.height()
    return (
        x,
        y,
        rect.width() / base_rect.width(),
        rect.height() / base_rect.height(),
    )


def _item_text(item) -> str:
    to_plain_text = getattr(item, "toPlainText", None)
    if to_plain_text is not None:
        return str(to_plain_text())
    return str(getattr(item, "text", "") or "")


def _curve_id(plot_id: str, var_name: str) -> str:
    return f"{plot_id}::{var_name}"


def _curve_by_var(curves: list[CurveSnapshot]) -> dict[str, CurveSnapshot]:
    return {curve.var_name: curve for curve in curves}


def _cursor_points(
    pool, cursor_index: int, plot_id: str, curves, *, dpr: float
) -> tuple[CursorPointSnapshot, ...]:
    points: list[CursorPointSnapshot] = []
    known = _curve_by_var(curves)
    for item in pool.get("circles", ()):
        if (
            not item.isVisible()
            or item.scene() is None
            or int(getattr(item, "_export_cursor_id", -1)) != cursor_index
        ):
            continue
        var_name = getattr(item, "_export_var_name", "")
        if var_name not in known:
            continue
        x_data, y_data = item.getData()
        opts = item.opts
        points.append(
            CursorPointSnapshot(
                curve_id=_curve_id(plot_id, var_name),
                x_value=float(x_data[0]),
                y_value=float(y_data[0]),
                symbol=str(opts.get("symbol") or "o"),
                size_px=float(opts.get("size") or 8.0),
                px_mode=bool(opts.get("pxMode", True)),
                pen=_pen_snapshot(opts.get("pen"), dpr=dpr),
                brush=_brush_snapshot(opts.get("brush")),
            )
        )
    return tuple(points)


def _cursor_leaders(
    pool, cursor_index: int, plot_id: str, curves, *, dpr: float
) -> tuple:
    leaders = []
    known = _curve_by_var(curves)
    for item in pool.get("leaders", ()):
        if (
            not item.isVisible()
            or item.scene() is None
            or int(getattr(item, "_export_cursor_id", -1)) != cursor_index
        ):
            continue
        var_name = getattr(item, "_export_var_name", "")
        if var_name not in known:
            continue
        x_data, y_data = item.getData()
        leaders.append(
            CursorLeaderSnapshot(
                curve_id=_curve_id(plot_id, var_name),
                points=tuple(
                    (float(x), float(y)) for x, y in zip(x_data, y_data, strict=True)
                ),
                pen=_pen_snapshot(item.opts.get("pen"), dpr=dpr),
            )
        )
    return tuple(leaders)


def _data_version_for_container(container, source_window) -> int:
    pw = getattr(container, "plot_widget", None)
    value = getattr(getattr(pw, "plot_context", None), "_data_version", None)
    if value is None:
        value = getattr(source_window, "_data_version", None)
    if value is None:
        raise SnapshotCaptureError("源数据版本不可用")
    return int(value)


def _validate_capture_source(container, data_version: int | None) -> _CaptureSource:
    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        raise SnapshotCaptureError("导出快照必须在 GUI 线程捕获")
    pw = getattr(container, "plot_widget", None)
    if pw is None or not widget_alive(pw):
        raise SnapshotCaptureError("源子图已不可用")
    if getattr(pw, "_is_being_destroyed", False) or getattr(
        pw, "_is_updating_data", False
    ):
        raise SnapshotCaptureError("源子图正在更新或销毁")
    source_window = container.window()
    if getattr(source_window, "_reload_in_progress", False) or getattr(
        source_window, "_is_loading_new_data", False
    ):
        raise SnapshotCaptureError("数据正在重载，请稍后再捕获")
    if data_version is None:
        data_version = _data_version_for_container(container, source_window)
    data_version = int(data_version)

    plot_item = getattr(pw, "plot_item", None)
    view_box = getattr(pw, "view_box", None)
    if plot_item is None or view_box is None:
        raise SnapshotCaptureError("源子图缺少绘图对象")
    if not getattr(pw, "curves", None):
        raise SnapshotCaptureError("当前子图没有可导出的曲线")
    # cosmetic 笔宽按设备像素绘制；统一在这里折回 96DPI 逻辑像素。
    dpr = _source_dpr(pw)

    plot_id = str(
        getattr(container, "export_plot_id", "") or f"container-{id(container):x}"
    )
    return _CaptureSource(
        pw=pw,
        source_window=source_window,
        plot_item=plot_item,
        view_box=view_box,
        data_version=data_version,
        dpr=dpr,
        plot_id=plot_id,
    )


def _capture_curves_snapshot(
    pw, plot_id: str, *, dpr: float, include_data: bool
) -> tuple[list[CurveSnapshot], dict[str, str]]:
    """构造曲线快照；无可见曲线或无有限点抛 `SnapshotEmptyPlotError`。"""
    units = getattr(pw, "units", {}) or {}
    curves: list[CurveSnapshot] = []
    curve_ids: dict[str, str] = {}
    for var_name, info in pw.curves.items():
        curve_item = info.curve
        curve_opts = curve_item.curve.opts
        scatter_opts = curve_item.scatter.opts
        source_visible = bool(
            getattr(info, "visible", True) and curve_item.isVisible()
        )
        curve_visible = bool(source_visible and curve_item.curve.isVisible())
        scatter_visible = bool(source_visible and curve_item.scatter.isVisible())
        symbol = scatter_opts.get("symbol") if scatter_visible else None
        if not symbol or symbol == "None":
            symbol = None
        visible = bool(scatter_visible and symbol is not None)
        px_mode = bool(scatter_opts.get("pxMode", True))
        scatter_use_cache = bool(scatter_opts.get("useCache", True))
        symbol_size = float(scatter_opts.get("size") or 5.0)
        step_mode = curve_opts.get("stepMode")
        connect = curve_opts.get("connect", "finite")
        skip_finite_check = bool(curve_opts.get("skipFiniteCheck"))
        z_value = float(curve_item.zValue())
        curve_z_value = float(curve_item.curve.zValue())
        scatter_z_value = float(curve_item.scatter.zValue())
        try:
            pen, symbol_pen, symbol_brush = validate_curve_domain(curve_item)
        except CaptureStyleError as exc:
            raise SnapshotCaptureError(str(exc)) from exc
        has_pen = bool(
            curve_visible and pen is not None and pen.style() != Qt.PenStyle.NoPen
        )
        visible = bool(has_pen or visible)
        try:
            x_display, y_display = curve_item.getData()
        except (RuntimeError, ValueError, TypeError) as exc:
            raise SnapshotCaptureError("曲线显示数据不可用") from exc
        if x_display is None or y_display is None:
            raise SnapshotCaptureError("曲线显示数据为空")
        if skip_finite_check and not (
            np.isfinite(x_display).all() and np.isfinite(y_display).all()
        ):
            raise SnapshotCaptureError("曲线跳过非有限值检查，暂不支持导出")
        unit = str(units.get(var_name, ""))
        display_name = str(getattr(info, "display_name", "") or "")
        if not display_name:
            display_name = name_with_unit(var_name, unit)
        curve_id = _curve_id(plot_id, var_name)
        curve_ids[var_name] = curve_id
        pen_spec = _pen_snapshot(pen, dpr=dpr)
        curves.append(
            CurveSnapshot(
                curve_id=curve_id,
                var_name=str(var_name),
                x_data=np.asarray(x_display) if include_data else np.array([0.0]),
                y_data=np.asarray(y_display) if include_data else np.array([0.0]),
                color=_color_name(
                    pen.color()
                    if pen is not None
                    else getattr(info, "color", "blue")
                ),
                has_pen=has_pen,
                line_width=(
                    pen_spec.width_px if pen_spec.width_px > 0 else 1.0
                ),
                line_style=_pen_style(pen),
                dash_pattern=tuple(float(value) for value in pen.dashPattern())
                if pen is not None
                else (),
                pen_cap=pen_spec.cap,
                pen_join=pen_spec.join,
                dash_offset=pen_spec.dash_offset,
                z_value=z_value,
                curve_visible=curve_visible,
                scatter_visible=scatter_visible,
                curve_z_value=curve_z_value,
                scatter_z_value=scatter_z_value,
                transform_factor=float(getattr(info, "factor", 1.0)),
                transform_offset=float(getattr(info, "offset", 0.0)),
                px_mode=px_mode,
                scatter_use_cache=scatter_use_cache,
                symbol_pen=_pen_snapshot(symbol_pen, dpr=dpr),
                symbol_brush=_brush_snapshot(symbol_brush),
                step_mode=step_mode,
                connect=connect,
                symbol=symbol,
                symbol_size=symbol_size,
                visible=visible,
                display_name=display_name,
                unit=unit,
            )
        )
    if not any(curve.visible for curve in curves):
        raise SnapshotEmptyPlotError("当前子图没有可见曲线")
    if include_data and not any(
        curve.visible
        and bool((np.isfinite(curve.x_data) & np.isfinite(curve.y_data)).any())
        for curve in curves
    ):
        raise SnapshotEmptyPlotError("可见曲线没有有效的有限坐标点")
    return curves, curve_ids


def _capture_legend_snapshot(
    pw, plot_item, curves: list[CurveSnapshot]
) -> tuple[LegendSnapshot, tuple[float, float, float, float]]:
    legend_label = getattr(pw, "legend_label", None)
    legend_proxy = getattr(pw, "_legend_proxy", None)
    legend_font = (
        legend_label.document().defaultFont()
        if legend_label is not None and widget_alive(legend_label)
        else None
    )
    document = legend_label.document() if legend_font is not None else None
    wrap_width = 0.0
    line_height = 0.0
    alignment = "left"
    if document is not None:
        wrap_width = max(0.0, float(document.textWidth()))
        if wrap_width <= 0.0:
            wrap_width = max(0.0, float(legend_label.viewport().width()))
        block = document.firstBlock()
        if block.isValid():
            line_height = max(0.0, float(block.layout().lineAt(0).height()))
        if line_height <= 0.0 and legend_font is not None:
            line_height = float(QFontMetrics(legend_font).height())
        alignment = _text_alignment(document.defaultTextOption().alignment())
    legend_visible = bool(
        (legend_proxy is None or legend_proxy.isVisible()) and curves
    )
    layout_rect = _plot_layout_rect(plot_item)
    legend_scene_rect = (
        legend_proxy.sceneBoundingRect()
        if legend_proxy is not None and legend_visible
        else layout_rect
    )
    view_rect = plot_item.getViewBox().sceneBoundingRect()
    legend_aligned = bool(
        legend_visible
        and legend_proxy is not None
        and abs(legend_scene_rect.left() - view_rect.left()) <= 1.0
        and abs(legend_scene_rect.right() - view_rect.right()) <= 1.0
    )
    # 默认图例位于 PlotItem 版框外。以两者并集为“全部可见内容”，
    # 同时记录 PlotItem 在其中的位置；重建时为外溢图例预留真实空间。
    content_rect = layout_rect.united(legend_scene_rect)
    # 源 PlotWidget 自带内边距（右 10px、下 5px）；并入内容框，
    # 成品右侧/底部才有与源视图一致的留白，不会正好贴边。
    central = getattr(pw, "ci", None)
    if central is not None and widget_alive(central):
        content_rect = content_rect.united(central.sceneBoundingRect())
    legend_rect = _normalized_rect(legend_scene_rect, content_rect)
    plot_rect_normalized = _normalized_rect(layout_rect, content_rect)
    scrollbar = getattr(legend_label, "verticalScrollBar", lambda: None)()
    scroll_value = float(scrollbar.value()) if scrollbar is not None else 0.0
    wrap_width_ratio = (
        wrap_width / content_rect.width() if content_rect.width() > 0 else 0.0
    )
    scroll_value_ratio = (
        scroll_value / legend_scene_rect.height()
        if legend_scene_rect.height() > 0
        else 0.0
    )
    doc_height = (
        float(document.size().height()) if document is not None else 0.0
    )
    # label 盒底与文档底的差值就是文字下方的固定内边距；proxy 缺失时
    # legend_scene_rect 会退化为 PlotItem 版框，必须显式排除。
    # 上限取一行高：文档未按 viewport 重排时差值会虚高。
    bottom_padding_px = (
        min(
            max(0.0, float(legend_scene_rect.height()) - doc_height),
            max(0.0, float(line_height)),
        )
        if legend_visible and legend_proxy is not None and doc_height > 0.0
        else 0.0
    )
    legend = LegendSnapshot(
        entries=tuple(
            LegendEntrySnapshot(
                curve.curve_id,
                curve.display_name,
                curve.color,
                curve.line_style,
                curve.symbol,
                curve.visible,
                curve.line_width,
                curve.symbol_size,
            )
            for curve in curves
        ),
        visible=legend_visible,
        html=str(legend_label.toHtml()) if document is not None else "",
        rect_normalized=legend_rect,
        align_to_viewbox=legend_aligned,
        document_margin_px=(
            float(document.rootFrame().frameFormat().leftMargin())
            if document is not None
            else 1.0
        ),
        scroll_value_px=scroll_value,
        scroll_value_ratio=scroll_value_ratio,
        font_family=legend_font.family() if legend_font is not None else "",
        font_size_pt=_font_size_pt(legend_font),
        font_weight=int(legend_font.weight()) if legend_font is not None else 400,
        wrap_width_px=wrap_width,
        wrap_width_ratio=wrap_width_ratio,
        line_height_px=line_height,
        text_alignment=alignment,
        bottom_padding_px=bottom_padding_px,
    )
    return legend, plot_rect_normalized


def _capture_axis_snapshot(
    plot_item, view_box, *, dpr: float
) -> tuple[AxisSnapshot, tuple[float, float], tuple[float, float]]:
    x_range = _normal_range(view_box.viewRange()[0])
    y_range = _normal_range(view_box.viewRange()[1])
    state = view_box.state
    bottom = plot_item.getAxis("bottom")
    left = plot_item.getAxis("left")
    axis_font = bottom.style.get("tickFont") or bottom.label.font()
    axis = AxisSnapshot(
        x_label=str(bottom.labelText or ""),
        y_label=str(left.labelText or ""),
        x_unit=str(bottom.labelUnits or ""),
        y_unit=str(left.labelUnits or ""),
        font_family=axis_font.family(),
        font_size_pt=_font_size_pt(axis_font),
        bottom=_axis_style_snapshot(bottom, plot_item, dpr=dpr),
        left=_axis_style_snapshot(left, plot_item, dpr=dpr),
        top=_axis_style_snapshot(plot_item.getAxis("top"), plot_item, dpr=dpr),
        right=_axis_style_snapshot(plot_item.getAxis("right"), plot_item, dpr=dpr),
        x_log=bool(state["logMode"][0]),
        y_log=bool(state["logMode"][1]),
        x_inverted=bool(state["xInverted"]),
        y_inverted=bool(state["yInverted"]),
        show_grid=bottom.grid is not False or left.grid is not False,
        grid_alpha=min(_grid_alpha(bottom), _grid_alpha(left)),
        x_show_grid=bottom.grid is not False,
        y_show_grid=left.grid is not False,
        grid_alpha_x=_grid_alpha(bottom),
        grid_alpha_y=_grid_alpha(left),
        x_auto_si_prefix=bool(bottom.autoSIPrefix),
        y_auto_si_prefix=bool(left.autoSIPrefix),
        x_tick_levels=_tick_levels(bottom),
        y_tick_levels=_tick_levels(left),
    )
    return axis, x_range, y_range


def _capture_cursors_snapshot(
    pw,
    plot_item,
    plot_id: str,
    curves: list[CurveSnapshot],
    curve_ids: dict[str, str],
    *,
    dpr: float,
) -> list[CursorSnapshot]:
    """构造游标快照；前置条件：`curves` 至少含一条可见曲线。"""
    pool = getattr(pw, "_cursor_item_pool", {}) or {}
    cursor_view_rect = _viewbox_layout_rect(plot_item.getViewBox())
    visible_labels = [
        item
        for item in pool.get("labels", ())
        if item.isVisible() and item.scene() is not None
    ]
    visible_x_labels = [
        item
        for item in pool.get("x_labels", ())
        if item.isVisible() and item.scene() is not None
    ]
    visible_circles = [
        item
        for item in pool.get("circles", ())
        if item.isVisible() and item.scene() is not None
    ]
    visible_leaders = [
        item
        for item in pool.get("leaders", ())
        if item.isVisible() and item.scene() is not None
    ]
    visible_curves = [curve for curve in curves if curve.visible]
    known_curves = _curve_by_var(curves)
    cursors: list[CursorSnapshot] = []
    for cursor_index, line_name in enumerate(("vline", "vline2")):
        line = getattr(pw, line_name, None)
        if line is None or not line.isVisible():
            continue
        x_value = float(line.value())
        pen = line.pen
        labels = tuple(
            CursorLabelSnapshot(
                curve_id=curve_ids[var_name],
                text=_item_text(item),
                x_value=float(item.pos().x()),
                y_value=float(item.pos().y()),
                color=known_curves[var_name].color,
                style=_text_style_snapshot(item, known_curves[var_name].color, dpr=dpr),
            )
            for item in visible_labels
            if int(getattr(item, "_export_cursor_id", -1)) == cursor_index
            and (var_name := getattr(item, "_export_var_name", "")) in curve_ids
            and known_curves[var_name].visible
        )
        x_label_item = next(
            (
                CursorTextSnapshot(
                    text=_item_text(item),
                    # 相对 ViewBox 归一化：标签随轴带变宽/变窄时仍钉在游标线
                    # 与轴底上，而不会被整图比例推偏。
                    x_value=(item.pos().x() - cursor_view_rect.left())
                    / cursor_view_rect.width(),
                    y_value=(item.pos().y() - cursor_view_rect.top())
                    / cursor_view_rect.height(),
                    space="viewbox",
                    style=_text_style_snapshot(item, "#FFFFFFFF", dpr=dpr),
                )
                for item in visible_x_labels
                if int(getattr(item, "_export_cursor_id", -1)) == cursor_index
            ),
            None,
        )
        points = _cursor_points(pool, cursor_index, plot_id, curves, dpr=dpr)
        leaders = _cursor_leaders(pool, cursor_index, plot_id, curves, dpr=dpr)
        if labels:
            primary_y = labels[0].y_value
        else:
            primary_curve_id = _curve_id(plot_id, visible_curves[0].var_name)
            primary_y = next(
                (
                    point.y_value
                    for point in points
                    if point.curve_id == primary_curve_id
                ),
                _cursor_y(pw.curves[visible_curves[0].var_name].curve, x_value),
            )
        role_items = {
            "line": [line],
            "label": [
                item
                for item in visible_labels
                if int(getattr(item, "_export_cursor_id", -1)) == cursor_index
            ],
            "point": [
                item
                for item in visible_circles
                if int(getattr(item, "_export_cursor_id", -1)) == cursor_index
            ],
            "leader": [
                item
                for item in visible_leaders
                if int(getattr(item, "_export_cursor_id", -1)) == cursor_index
            ],
            "x_label": [
                item
                for item in visible_x_labels
                if int(getattr(item, "_export_cursor_id", -1)) == cursor_index
            ],
        }
        role_items = {role: items for role, items in role_items.items() if items}
        layer_order = tuple(
            sorted(
                role_items,
                key=lambda role: (
                    min(float(item.zValue()) for item in role_items[role]),
                    ("line", "point", "leader", "label", "x_label").index(role),
                ),
            )
        )
        pen_spec = _pen_snapshot(pen, dpr=dpr)
        cursors.append(
            CursorSnapshot(
                slot=line_name,
                x_value=x_value,
                y_value=primary_y,
                x_label=x_label_item.text if x_label_item is not None else "",
                labels=labels,
                color=_color_name(pen.color()),
                line_width=max(0.01, pen_spec.width_px),
                line_style=_pen_style(pen),
                dash_pattern=pen_spec.dash_pattern,
                line_cap=pen_spec.cap,
                line_join=pen_spec.join,
                dash_offset=pen_spec.dash_offset,
                layer_order=layer_order,
                x_label_item=x_label_item,
                points=points,
                leaders=leaders,
            )
        )
    return cursors


def _capture_regions_snapshot(pw, *, dpr: float) -> list[RegionSnapshot]:
    regions: list[RegionSnapshot] = []
    region = getattr(pw, "mark_region", None)
    if region is not None and region.isVisible():
        low, high = _normal_range(region.getRegion())
        color = region.brush.color()
        regions.append(
            RegionSnapshot(
                x_min=low,
                x_max=high,
                color=_color_name(color),
                alpha=color.alphaF(),
                pen=_pen_snapshot(region.lines[0].pen, dpr=dpr)
                if region.lines
                else PenSnapshot(visible=False),
            )
        )
    return regions


def _assemble_single_export_snapshot(
    source: _CaptureSource,
    *,
    revision: int,
    capture_reason: CaptureReason,
    curves: list[CurveSnapshot],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    axis: AxisSnapshot,
    legend: LegendSnapshot,
    plot_rect_normalized: tuple[float, float, float, float],
    cursors: list[CursorSnapshot],
    regions: list[RegionSnapshot],
) -> ExportSnapshot:
    plot_item = source.plot_item
    plot_id = source.plot_id
    data_version = source.data_version
    title_label = getattr(plot_item, "titleLabel", None)
    title = str(getattr(title_label, "text", "") or "")
    plot = PlotSnapshot(
        plot_id=plot_id,
        curves=tuple(curves),
        x_range=x_range,
        y_range=y_range,
        axis=axis,
        legend=legend,
        cursors=tuple(cursors),
        regions=tuple(regions),
        title=title,
        show_title=title_label is not None and title_label.isVisible(),
        x_show_axis_label=axis.bottom.show_label,
        y_show_axis_label=axis.left.show_label,
        show_axis_labels=axis.bottom.show_label or axis.left.show_label,
        title_font_family=title_label.font().family()
        if title_label is not None
        else "",
        title_font_size_pt=(
            _font_size_pt(title_label.font()) if title_label is not None else 11.0
        ),
        title_color=(
            _color_name(title_label.opts.get("color") or "#000000")
            if title_label is not None
            else "#FF000000"
        ),
        plot_rect_normalized=plot_rect_normalized,
        show_legend=legend.visible,
        show_grid=axis.show_grid,
        show_cursors=bool(cursors),
        show_regions=bool(regions),
    )
    layout = LayoutSnapshot(
        rows=1,
        cols=1,
        row_weights=(1.0,),
        plot_ids=(plot_id,),
        source_width_px=float(source.pw.width()),
        source_height_px=float(source.pw.height()),
    )
    window_size = (
        int(source.source_window.width()),
        int(source.source_window.height()),
    )
    semantic_digest, structure_digest = compute_source_digests(
        data_version=data_version,
        plots=(plot,),
        layout=layout,
        window_size=window_size,
        source_dpr=source.dpr,
    )
    signature = SourceSignature(
        data_version=data_version,
        curve_tokens=tuple(curve.curve_id for curve in curves),
        view_ranges=((plot_id, *x_range, *y_range),),
        layout=(1, 1, (1.0,)),
        window_size=window_size,
        semantic_digest=semantic_digest,
        structure_digest=structure_digest,
        source_dpr=source.dpr,
    )
    return ExportSnapshot(
        snapshot_id=uuid4().hex,
        revision=int(revision),
        data_version=data_version,
        scope=ExportScope.CURRENT_PLOT,
        plots=(plot,),
        layout=layout,
        source_signature=signature,
        capture_reason=capture_reason,
    )


class SnapshotService:
    """无状态捕获服务；不缓存源控件，也不修改源对象。"""

    @staticmethod
    def capture_page(
        page,
        *,
        data_version: int | None = None,
        revision: int = 1,
        capture_reason: CaptureReason = CaptureReason.OPENED,
        include_data: bool = True,
    ) -> ExportSnapshot:
        app = QApplication.instance()
        if app is None or QThread.currentThread() is not app.thread():
            raise SnapshotCaptureError("导出快照必须在 GUI 线程捕获")
        if page is None:
            raise SnapshotCaptureError("当前页不可用，无法捕获可见子图")
        try:
            metrics = page_layout_metrics(page)
        except RuntimeError as exc:
            raise SnapshotCaptureError("页面布局正在销毁，无法捕获") from exc
        if metrics is None:
            raise SnapshotCaptureError("当前页尚未建立可导出的网格")
        visible_positions = sorted(
            (
                (int(row), int(col), container)
                for row, col, container in metrics["positions"]
                if row < metrics["vis_rows"] and col < metrics["vis_cols"]
            ),
            key=lambda item: (item[0], item[1]),
        )
        def _has_visible_curve(container) -> bool:
            """整页导出时跳过曲线全部隐藏的子图，而不是让整页失败。"""
            pw = getattr(container, "plot_widget", None)
            for info in (getattr(pw, "curves", None) or {}).values():
                if not getattr(info, "visible", True):
                    continue
                curve_item = getattr(info, "curve", None)
                try:
                    if curve_item is not None and curve_item.isVisible():
                        return True
                except RuntimeError:
                    continue
            return False

        populated = [
            (row, col, container)
            for row, col, container in visible_positions
            if _has_visible_curve(container)
        ]
        if not populated:
            raise SnapshotCaptureError("当前页没有可导出的曲线")
        first_source_window = populated[0][2].window()
        if data_version is None:
            data_version = _data_version_for_container(
                populated[0][2], first_source_window
            )
        single_snapshots: list[tuple[tuple[int, int], object, ExportSnapshot]] = []
        for row, col, container in populated:
            try:
                single = SnapshotService.capture_single(
                    container,
                    data_version=data_version,
                    capture_reason=capture_reason,
                    include_data=include_data,
                )
            except SnapshotEmptyPlotError:
                # 曲线全隐藏/无有限点：该格按空位保留，不拖垮整页导出。
                continue
            single_snapshots.append(((row, col), container, single))
        if not single_snapshots:
            raise SnapshotCaptureError("当前页没有可导出的曲线")
        source_window = first_source_window
        if getattr(source_window, "_reload_in_progress", False) or getattr(
            source_window, "_is_loading_new_data", False
        ):
            raise SnapshotCaptureError("数据正在重载，请稍后再捕获")

        view_ids = {
            id(getattr(getattr(container, "plot_widget", None), "view_box", None)): (
                single.plots[0].plot_id
            )
            for _position, container, single in single_snapshots
        }
        plots: list[PlotSnapshot] = []
        positions: list[tuple[int, int]] = []
        for position, container, single in single_snapshots:
            plot = single.plots[0]
            view_box = getattr(
                getattr(container, "plot_widget", None), "view_box", None
            )
            linked_view = view_box.linkedView(0) if view_box is not None else None
            master_plot_id = view_ids.get(id(linked_view))
            if master_plot_id == plot.plot_id:
                master_plot_id = None
            plots.append(
                replace(
                    plot,
                    x_linked=master_plot_id is not None
                    and master_plot_id != plot.plot_id,
                    master_plot_id=master_plot_id,
                )
            )
            positions.append(position)
        plot_ids = tuple(plot.plot_id for plot in plots)
        rows = max(1, int(metrics["vis_rows"]))
        cols = max(1, int(metrics["vis_cols"]))
        row_weights = tuple(float(value) for value in metrics["row_heights"][:rows])
        if len(row_weights) != rows:
            raise SnapshotCaptureError("页面行高测量结果不完整")
        source_widget = getattr(page, "widget", source_window)
        dpr = _source_dpr(source_widget)
        source_size = source_widget.size()
        layout = LayoutSnapshot(
            rows=rows,
            cols=cols,
            row_weights=row_weights,
            plot_ids=plot_ids,
            source_width_px=float(source_size.width()),
            source_height_px=float(source_size.height()),
            grid_positions=tuple(positions),
        )
        semantic_digest, structure_digest = compute_source_digests(
            data_version=int(data_version),
            plots=tuple(plots),
            layout=layout,
            window_size=(int(source_window.width()), int(source_window.height())),
            source_dpr=dpr,
        )
        signature = SourceSignature(
            data_version=int(data_version),
            curve_tokens=tuple(
                curve.curve_id for plot in plots for curve in plot.curves
            ),
            view_ranges=tuple(
                (plot.plot_id, *plot.x_range, *plot.y_range) for plot in plots
            ),
            layout=(rows, cols, row_weights),
            window_size=(int(source_window.width()), int(source_window.height())),
            semantic_digest=semantic_digest,
            structure_digest=structure_digest,
            source_dpr=dpr,
        )
        return ExportSnapshot(
            snapshot_id=uuid4().hex,
            revision=int(revision),
            data_version=int(data_version),
            scope=ExportScope.VISIBLE_PAGE,
            plots=tuple(plots),
            layout=layout,
            source_signature=signature,
            capture_reason=capture_reason,
        )

    @staticmethod
    def capture_single(
        container,
        *,
        data_version: int | None = None,
        revision: int = 1,
        capture_reason: CaptureReason = CaptureReason.OPENED,
        include_data: bool = True,
    ) -> ExportSnapshot:
        source = _validate_capture_source(container, data_version)
        curves, curve_ids = _capture_curves_snapshot(
            source.pw,
            source.plot_id,
            dpr=source.dpr,
            include_data=include_data,
        )
        legend, plot_rect_normalized = _capture_legend_snapshot(
            source.pw, source.plot_item, curves
        )
        axis, x_range, y_range = _capture_axis_snapshot(
            source.plot_item, source.view_box, dpr=source.dpr
        )
        cursors = _capture_cursors_snapshot(
            source.pw,
            source.plot_item,
            source.plot_id,
            curves,
            curve_ids,
            dpr=source.dpr,
        )
        regions = _capture_regions_snapshot(source.pw, dpr=source.dpr)
        return _assemble_single_export_snapshot(
            source,
            revision=revision,
            capture_reason=capture_reason,
            curves=curves,
            x_range=x_range,
            y_range=y_range,
            axis=axis,
            legend=legend,
            plot_rect_normalized=plot_rect_normalized,
            cursors=cursors,
            regions=regions,
        )
