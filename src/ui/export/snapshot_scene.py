"""由不可变导出快照重建的独立图形场景。

场景逻辑坐标统一使用 mm。这里只创建新的 PlotItem/ViewBox/图元，
不持有源 QGraphicsItem、PlotPage、manager 或定时器。
"""

from __future__ import annotations

import ast
import html
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.PlotCurveItem import PlotCurveItem
from PySide6.QtCore import QLineF, QPointF, QRectF, QThread, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
    QGraphicsTextItem,
    QGraphicsWidget,
)

from src.core.export_math import MM_PER_INCH, POINTS_PER_INCH
from src.core.export_models import (
    BrushSnapshot,
    CanvasLayoutMode,
    CanvasSpec,
    CursorSnapshot,
    CursorTextSnapshot,
    CurveSnapshot,
    DEFAULT_EXPORT_ELEMENTS,
    LINE_WIDTH_SCALE_DEFAULT,
    TEXT_SCALE_DEFAULT,
    ExportSnapshot,
    LegendEntrySnapshot,
    PenSnapshot,
    PlotFrame,
    PlotSnapshot,
    RegionSnapshot,
    TextStyleSnapshot,
    normalize_export_view_ranges,
)

from src.ui.export.style_parity import (
    CaptureStyleError,
    StyleParityError,
    assert_style_equal,
    brush_style_dict,
    curve_style_from_snapshot,
    extract_curve_style,
    extract_text_style,
    pen_style_dict,
    text_style_from_snapshot,
    uses_custom_dash,
    validate_curve_domain,
)

_LINE_STYLES = {
    "solid": Qt.PenStyle.SolidLine,
    "dash": Qt.PenStyle.DashLine,
    "dot": Qt.PenStyle.DotLine,
    "dash_dot": Qt.PenStyle.DashDotLine,
    "dashdot": Qt.PenStyle.DashDotLine,
    "dash_dot_dot": Qt.PenStyle.DashDotDotLine,
    "dashdotdot": Qt.PenStyle.DashDotDotLine,
    "custom": Qt.PenStyle.SolidLine,
    "dashed": Qt.PenStyle.DashLine,
    "dotted": Qt.PenStyle.DotLine,
    "none": Qt.PenStyle.NoPen,
}
_PX_TO_MM = MM_PER_INCH / 96.0
# QPen.setWidthF 会拒收超过 1e4 的宽度并保留旧值（Qt 硬上限），补偿值必须先夹住，
# 否则极端数据范围下会静默沿用上一帧宽度。夹到上限后，线宽与源 plot 的
# 数据空间笔宽一样随极端缩放自然变细，而不是画成异常宽窄。
_PEN_WIDTH_LIMIT = 1e4
# 预览描边代价代理（量纲近似 px²）的进入/退出阈值：高密度曲线先用设备列
# 再抽样 + drawLines 快速描边，稀疏时回到宽笔 + AA 的精确档。两者留出滞回，
# 避免缩放临界点反复切换导致闪烁。
_PREVIEW_FAST_STROKE_WORKLOAD = 20_000.0
_PREVIEW_PRECISE_STROKE_WORKLOAD = 15_000.0


def physical_font(size_pt: float, family: str = "") -> QFont:
    """把 pt 字号换算为 mm 场景中的浮点 QFont 字号，不在 mm 阶段取整。"""

    font = QFont(family or QApplication.font().family())
    # QFont 在 Qt 图形场景中按 96 DPI 解释 pt。把 mm 先换算成 96 DPI
    # 对应的 pt，即可保留浮点场景字号：9pt = 3.175mm = 300 DPI 下 37.5px。
    font.setPointSizeF(size_pt * MM_PER_INCH / 96.0)
    return font


def _title_height_mm(plot: PlotSnapshot, font_pt_scale: float) -> float:
    font = physical_font(
        plot.title_font_size_pt * font_pt_scale, plot.title_font_family
    )
    return float(QFontMetricsF(font).height())


def _pen(spec: PenSnapshot, *, coordinate_scale: float) -> QPen:
    if not spec.visible or spec.style == "none":
        return QPen(Qt.PenStyle.NoPen)
    pen = QPen(
        QColor(spec.color),
        max(0.0, spec.width_px * coordinate_scale),
        _LINE_STYLES.get(spec.style, Qt.PenStyle.SolidLine),
    )
    if spec.dash_pattern and (
        spec.style == "custom" or uses_custom_dash(spec.style, spec.dash_pattern)
    ):
        # QPen 的 dashPattern 是笔宽倍数，不是设备像素长度；线宽缩放后
        # 保留倍数，才能让成品中的实线段/空白段按同一物理比例放大。
        pen.setDashPattern(list(spec.dash_pattern))
    pen.setCapStyle(
        {
            "flat": Qt.PenCapStyle.FlatCap,
            "square": Qt.PenCapStyle.SquareCap,
            "round": Qt.PenCapStyle.RoundCap,
        }[spec.cap]
    )
    pen.setJoinStyle(
        {
            "bevel": Qt.PenJoinStyle.BevelJoin,
            "miter": Qt.PenJoinStyle.MiterJoin,
            "round": Qt.PenJoinStyle.RoundJoin,
        }[spec.join]
    )
    pen.setDashOffset(spec.dash_offset)
    return pen


def _restore_pen_style(pen: QPen, spec: PenSnapshot) -> bool:
    before = (
        pen.style(),
        tuple(pen.dashPattern()),
        pen.capStyle(),
        pen.joinStyle(),
        pen.dashOffset(),
    )
    pen.setCapStyle(
        {
            "flat": Qt.PenCapStyle.FlatCap,
            "square": Qt.PenCapStyle.SquareCap,
            "round": Qt.PenCapStyle.RoundCap,
        }[spec.cap]
    )
    pen.setJoinStyle(
        {
            "bevel": Qt.PenJoinStyle.BevelJoin,
            "miter": Qt.PenJoinStyle.MiterJoin,
            "round": Qt.PenJoinStyle.RoundJoin,
        }[spec.join]
    )
    pen.setDashOffset(spec.dash_offset)
    if not spec.visible or spec.style == "none":
        pen.setDashPattern(())
        pen.setStyle(Qt.PenStyle.NoPen)
    elif spec.dash_pattern and (
        spec.style == "custom" or uses_custom_dash(spec.style, spec.dash_pattern)
    ):
        pen.setDashPattern(list(spec.dash_pattern))
    else:
        pen.setDashPattern(())
        pen.setStyle(_LINE_STYLES[spec.style])
    after = (
        pen.style(),
        tuple(pen.dashPattern()),
        pen.capStyle(),
        pen.joinStyle(),
        pen.dashOffset(),
    )
    return before != after


def _scaled_pen(spec: PenSnapshot, factor: float) -> PenSnapshot:
    """按线宽档位放大笔宽；其余字段原样保留。

    data-space 图元的笔宽落在数据单位里（不经过 mm 换算），档位只能直接
    乘在源宽度上；px-mode 与轴/框线走 _line_px_to_mm 换算，无需在这里乘。
    """

    if factor == 1.0:
        return spec
    return replace(spec, width_px=spec.width_px * factor)


def _data_pen(spec: PenSnapshot, *, coordinate_scale: float) -> QPen:
    pen = _pen(spec, coordinate_scale=coordinate_scale)
    pen.setCosmetic(True)
    return pen


def _preview_pen(
    base: QPen,
    *,
    fast: bool,
    width_px: float,
    pixel_dpr: float,
    dash_pattern: tuple[float, ...],
) -> QPen:
    """按预览档位构造画笔：快速档 cosmetic 且宽度乘 DPR，精确档保持逻辑像素。"""

    pen = QPen(base)
    if fast:
        pen.setCosmetic(True)
        # 与精确档同下限：不再把亚像素细线放大到 1 物理像素，否则快速档
        # 会明显比成品粗。
        pen.setWidthF(max(0.01, width_px * pixel_dpr))
        return pen
    pen.setCosmetic(False)
    pen.setWidthF(width_px)
    if dash_pattern:
        pen.setDashPattern(list(dash_pattern))
    return pen


class _SnapshotCurveItem(PlotCurveItem):
    """预览时把路径映射到逻辑设备坐标，保证非均匀缩放下笔画等粗。"""

    preview_width_px: float | None = None
    preview_dash_pattern: tuple[float, ...] = ()
    preview_pixel_dpr: float = 1.0
    _preview_fast: bool = False
    _mean_abs_dy_cache: float | None = None

    def setData(self, *args, **kwargs) -> None:  # noqa: N802
        self._mean_abs_dy_cache = None
        self._preview_fast = False
        super().setData(*args, **kwargs)

    def _preview_workload(self, transform: QTransform) -> float:
        """估算当前几何 + 线宽下的描边代价，用于选择预览档位。"""

        try:
            data = self.getData()
            if data is None or len(data) < 2:
                return 0.0
            x, y = data
            if x is None or y is None:
                return 0.0
            n = int(min(len(x), len(y)))
            if n < 2:
                return 0.0
            if self._mean_abs_dy_cache is None:
                ys = np.asarray(y[:n], dtype=np.float64)
                dy = np.abs(np.diff(ys))
                dy = dy[np.isfinite(dy)]
                self._mean_abs_dy_cache = float(dy.mean()) if dy.size else 0.0
            mean_abs_dy = self._mean_abs_dy_cache
            if not math.isfinite(mean_abs_dy):
                return 0.0
            width = max(
                # 这是“描边代价代理”的成本下限，不是绘制线宽；细线密集曲线
                # 若按亚像素成本估算会错误退回精确档，反而丢失快速档性能。
                float(self.preview_width_px) * float(self.preview_pixel_dpr),
                1.0,
            )
            return (
                (n - 1)
                * mean_abs_dy
                * math.hypot(transform.m21(), transform.m22())
                * width
            )
        except Exception:
            return 0.0

    def _fast_eligible(self) -> bool:
        """快速档只处理实线、不透明、无自定义虚线、非 step/非 pairs 的曲线。"""

        pen = self.opts.get("pen")
        if pen is None or pen.style() != Qt.PenStyle.SolidLine or not pen.isSolid():
            return False
        if pen.color().alphaF() != 1.0:
            return False
        if self.preview_dash_pattern:
            return False
        if self.opts.get("stepMode"):
            return False
        # 快速档只画描边；带填充的曲线必须回退精确档，避免丢失填充。
        if (
            self.opts.get("fillLevel") is not None
            or self.opts.get("brush") is not None
        ):
            return False
        return self.opts.get("connect") in ("all", "finite")

    def _fast_device_segments(self, transform: QTransform) -> list[QLineF] | None:
        """把数据映射到设备像素并按列取 min/max，生成 drawLines 线段。

        任一条件不满足（数据类型、单调性、退化结果、numpy/Qt 异常）都返回
        None，由调用方回退精确档。
        """

        try:
            if not self._fast_eligible():
                return None
            data = self.getData()
            if data is None or len(data) < 2:
                return None
            x, y = data
            if x is None or y is None:
                return None
            n = int(min(len(x), len(y)))
            if n < 2:
                return None
            xs = np.asarray(x[:n], dtype=np.float64)
            ys = np.asarray(y[:n], dtype=np.float64)
            finite = np.isfinite(xs) & np.isfinite(ys)
            if not finite.any():
                return None
            m11, m12 = transform.m11(), transform.m12()
            m21, m22 = transform.m21(), transform.m22()
            dx, dy = transform.dx(), transform.dy()
            segments: list[QLineF] = []
            # 连续有限段之间是数据缺口：分别抽样，不生成跨 gap 的连接线。
            bounds = np.r_[
                0,
                np.flatnonzero(finite[1:] != finite[:-1]) + 1,
                n,
            ]
            for start, end in zip(bounds[:-1], bounds[1:]):
                if not finite[start] or end - start < 2:
                    continue
                xd = xs[start:end] * m11 + ys[start:end] * m21 + dx
                yd = xs[start:end] * m12 + ys[start:end] * m22 + dy
                step = np.diff(xd)
                if step.size and (step >= 0.0).all():
                    pass
                elif step.size and (step <= 0.0).all():
                    xd = xd[::-1]
                    yd = yd[::-1]
                else:
                    return None
                cols = np.floor(xd).astype(np.int64)
                starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
                ends = np.r_[starts[1:], len(xd)]
                y_min = np.minimum.reduceat(yd, starts)
                y_max = np.maximum.reduceat(yd, starts)
                # 列内真实首末点：跨列连线必须延续真实折线方向
                # （last[i] → first[i+1]），不能用包络端点 min/max 拼接。
                y_first = yd[starts]
                y_last = yd[ends - 1]
                # 用列内真实 x 均值代表该列，而非固定列中心：非均匀映射下
                # 后者会偏离数据实际落点。
                x_col = np.add.reduceat(xd, starts) / (ends - starts)
                count = len(x_col)
                for i in range(count):
                    segments.append(
                        QLineF(
                            float(x_col[i]),
                            float(y_min[i]),
                            float(x_col[i]),
                            float(y_max[i]),
                        )
                    )
                for i in range(count - 1):
                    segments.append(
                        QLineF(
                            float(x_col[i]),
                            float(y_last[i]),
                            float(x_col[i + 1]),
                            float(y_first[i + 1]),
                        )
                    )
            return segments or None
        except Exception:
            return None

    def paint(self, painter: QPainter, _option, _widget=None) -> None:
        if self.preview_width_px is None:
            super().paint(painter, _option, _widget)
            return
        pen = self.opts.get("pen")
        if pen is None or pen.style() == Qt.PenStyle.NoPen:
            return
        # QGraphicsView 给 item 的 painter 已含 ViewBox 数据变换。先把路径
        # 映射到逻辑设备坐标，再重置 painter 变换；X/Y 缩放差异不会侵入
        # 笔画。不能用 deviceTransform：它已含 DPR，重置后 Qt 会再乘一次。
        logical_transform = painter.worldTransform()
        workload = self._preview_workload(logical_transform)
        threshold = (
            _PREVIEW_PRECISE_STROKE_WORKLOAD
            if self._preview_fast
            else _PREVIEW_FAST_STROKE_WORKLOAD
        )
        self._preview_fast = workload >= threshold
        segments = (
            self._fast_device_segments(logical_transform)
            if self._preview_fast
            else None
        )
        if not segments:
            self._preview_fast = False
            segments = None
        painter.save()
        try:
            painter.setTransform(QTransform())
            fast_pen = _preview_pen(
                pen,
                fast=segments is not None,
                width_px=self.preview_width_px,
                pixel_dpr=self.preview_pixel_dpr,
                dash_pattern=self.preview_dash_pattern,
            )
            if segments is not None:
                # 快速档同样开启抗锯齿：细线（尤其 <1 物理像素）不开启会
                # 直接消失或呈阶梯状，与精确档观感差异明显。
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setPen(fast_pen)
                painter.drawLines(segments)
                return
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(fast_pen)
            painter.drawPath(logical_transform.map(self.getPath()))
        finally:
            painter.restore()


class _SnapshotTextItem(pg.TextItem):
    """在 mm 场景里按当前绘制变换画标签盒。

    pg.TextItem.paint 会用 sceneTransform 重置画笔来画填充/边框；场景单位
    是 mm 时会把 mm 当设备像素，盒子落到错误位置。这里改用 Qt 提供的
    当前变换补画盒，再屏蔽父类自带的盒绘制，文字仍由子项绘制。
    """

    def paint(self, painter: QPainter, *args) -> None:
        rect = self.textItem.mapRectToParent(self.textItem.boundingRect())
        if (
            self.border.style() != Qt.PenStyle.NoPen
            or self.fill.style() != Qt.BrushStyle.NoBrush
        ):
            painter.save()
            try:
                painter.setPen(self.border)
                painter.setBrush(self.fill)
                painter.drawRect(rect)
            finally:
                painter.restore()
        fill, border = self.fill, self.border
        self.fill = QBrush(Qt.BrushStyle.NoBrush)
        self.border = QPen(Qt.PenStyle.NoPen)
        try:
            super().paint(painter, *args)
        finally:
            self.fill, self.border = fill, border


def _brush(spec: BrushSnapshot, *, gradient_scale: float) -> QBrush:
    if spec.style == "none":
        return QBrush(Qt.BrushStyle.NoBrush)
    if spec.style == "gradient" and spec.gradient_stops:
        gradient = QLinearGradient(
            QPointF(*spec.gradient_start_px) * gradient_scale,
            QPointF(*spec.gradient_end_px) * gradient_scale,
        )
        for position, color in spec.gradient_stops:
            gradient.setColorAt(position, QColor(color))
        return QBrush(gradient)
    return QBrush(QColor(spec.color))


def _physical_html(value: str, *, px_to_mm: float) -> str:
    """把源 QTextBrowser 的 CSS 字号缩放到 mm 图形场景。"""

    def replace_size(match: re.Match[str]) -> str:
        size = float(match.group(2))
        unit = match.group(3).lower()
        scale = px_to_mm
        if unit == "px":
            scale *= POINTS_PER_INCH / 96.0
        return f"{match.group(1)}{size * scale:g}pt"

    return re.sub(
        r"(font-size\s*:\s*)(-?(?:\d+(?:\.\d*)?|\.\d+))(pt|px)",
        replace_size,
        value,
        flags=re.IGNORECASE,
    )


def _require_gui_thread(action: str) -> None:
    app = QApplication.instance()
    if app is None or QThread.currentThread() is not app.thread():
        raise RuntimeError(f"{action}必须在 GUI 线程执行")


def _restore_axis_style(axis: pg.AxisItem, entries) -> None:
    """安全恢复 pyqtgraph 0.14 未通过 setStyle 暴露的纯样式键。"""

    allowed = {
        "tickTextWidth",
        "tickTextHeight",
        "autoExpandTextSpace",
        "autoReduceTextSpace",
        "hideOverlappingLabels",
        "stopAxisAtTick",
        "textFillLimits",
        "maxTickLevel",
        "maxTextLevel",
        "tickAlpha",
    }
    for key, raw in entries:
        if key not in allowed:
            continue
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"轴样式 {key} 无法解析") from exc
        if key in {"tickTextWidth", "tickTextHeight", "maxTickLevel", "maxTextLevel"}:
            valid = (
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
            )
        elif key in {"autoExpandTextSpace", "autoReduceTextSpace"}:
            valid = isinstance(value, bool)
        elif key == "hideOverlappingLabels":
            # pyqtgraph 0.14 同时接受 bool 与以像素计的非负整数容差。
            valid = isinstance(value, bool) or (
                isinstance(value, int) and not isinstance(value, bool) and value >= 0
            )
        elif key == "stopAxisAtTick":
            valid = (
                isinstance(value, (tuple, list))
                and len(value) == 2
                and all(isinstance(item, bool) for item in value)
            )
        elif key == "textFillLimits":
            valid = isinstance(value, (tuple, list)) and all(
                isinstance(pair, (tuple, list))
                and len(pair) == 2
                and all(
                    isinstance(item, (int, float)) and not isinstance(item, bool)
                    for item in pair
                )
                for pair in value
            )
        else:  # tickAlpha: None、0..255 整数或 0..1 浮点。
            valid = value is None or (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and 0.0 <= float(value) <= (255.0 if isinstance(value, int) else 1.0)
            )
        if not valid:
            raise ValueError(f"轴样式 {key} 取值非法")
        axis.style[key] = value


class _SnapshotAxisItem(pg.AxisItem):
    """不依赖 QGraphicsView、且保持刻度密度与 DPI 无关的 AxisItem。

    pyqtgraph 0.14 的 AxisItem.generateDrawSpecs() 通过 deviceTransform_()
    把轴长换算为设备像素；普通 QGraphicsScene.render() 不提供
    QGraphicsView，默认实现会返回 None，使整个 QPicture 为空。

    设备缩放还必须与 QPicture 中 QFontMetrics 的单位一致：成品字体和
    几何都记录在场景 mm 坐标，因此这里使用单位变换，让轴长和文字尺寸
    都在 mm 空间参与密度判断。最终设备缩放只由 CanvasPainter 应用一次。
    """

    def __init__(
        self,
        *args,
        px_to_mm: float = _PX_TO_MM,
        text_scale: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._px_to_mm = float(px_to_mm)
        # 刻度密度的参考字号倍率：拥挤度判定按 100% 字号算，字号变化不再
        # 改刻度间隔与标签数量（见 generateDrawSpecs）。
        self._text_scale = float(text_scale) if text_scale > 1e-9 else 1.0

    def generateDrawSpecs(self, painter):
        """按参考字号决定刻度密度，字号放大不再挤掉更细一级的刻度标签。

        pyqtgraph 用「标签总高 ÷ 轴长」估算拥挤度：字号一大，标签变高，
        就判定「塞不下」并整级丢掉更细的刻度（实测 130% 时 Y 轴从 1 单位
        一格退化成 5 单位一格，读数粒度被字号改掉）。这里把测量用的字号
        换成 100% 的参考字号，密度只由数据范围与轴长决定；绘制仍用真实
        字号（pyqtgraph 的 drawPicture 会重新设字体），字照样变大。
        """

        font = self.style["tickFont"]
        if font is None or abs(self._text_scale - 1.0) < 1e-9:
            return super().generateDrawSpecs(painter)
        reference = QFont(font)
        reference.setPointSizeF(font.pointSizeF() / self._text_scale)
        self.style["tickFont"] = reference
        try:
            return super().generateDrawSpecs(painter)
        finally:
            self.style["tickFont"] = font

    def set_device_scale(self, scale_x: float, scale_y: float) -> None:
        # QPicture 仍须在预览、PNG、SVG 或不同 DPI 之间失效；设备参数
        # 不参与逻辑刻度选择，避免同一快照出现不同刻度/文字集合。
        self.picture = None
        self.update()

    def deviceTransform_(self):
        return QTransform()

    def boundingRect(self) -> QRectF:
        """与 pyqtgraph 0.14 一致地扩展标签边界，但像素容差先换算为 mm。"""

        overlap = self.style["hideOverlappingLabels"]
        if overlap is True:
            margin = 0.0
        elif overlap is False:
            # pyqtgraph 对 False 使用隐式 15px，不能直接当成 15mm。
            margin = 15.0 * self._px_to_mm
        else:
            margin = int(overlap) * self._px_to_mm

        linked_view = self.linkedView()
        if linked_view is not None and self.grid is not False:
            return self.mapRectFromParent(self.geometry()) | linked_view.mapRectToItem(
                self, linked_view.boundingRect()
            )
        rect = self.mapRectFromParent(self.geometry())
        tick_length = self.style["tickLength"]
        if self.orientation == "left":
            return rect.adjusted(0, -margin, -min(0, tick_length), margin)
        if self.orientation == "right":
            return rect.adjusted(min(0, tick_length), -margin, 0, margin)
        if self.orientation == "top":
            return rect.adjusted(-margin, 0, margin, -min(0, tick_length))
        return rect.adjusted(-margin, min(0, tick_length), margin, 0)


class SnapshotScene:
    """一次快照对应的独立成品场景。"""

    def __init__(
        self,
        snapshot: ExportSnapshot,
        canvas: CanvasSpec,
        *,
        include_elements: frozenset[str] | None = None,
        hidden_cursors: frozenset[tuple[str, str]] = frozenset(),
        hidden_regions: frozenset[tuple[str, int]] = frozenset(),
        plot_frames: Mapping[str, PlotFrame] | None = None,
        view_ranges: Mapping[str, tuple[float, float, float, float]] | None = None,
    ) -> None:
        _require_gui_thread("导出快照场景构造")
        normalized_ranges = normalize_export_view_ranges(
            tuple(plot.plot_id for plot in snapshot.plots), view_ranges
        )
        self._view_ranges = {
            plot_id: (x_min, x_max, y_min, y_max)
            for plot_id, x_min, x_max, y_min, y_max in normalized_ranges
        }
        # pyqtgraph 的 TextItem/InfiniteLine 依赖 GraphicsScene 的绘制生命周期
        # 信号；这里仍是完全独立的新场景，不复用源场景。
        self.scene = pg.GraphicsScene()
        self.snapshot = snapshot
        self.canvas = canvas
        self.include_elements = (
            DEFAULT_EXPORT_ELEMENTS
            if include_elements is None
            else frozenset(include_elements)
        )
        self.hidden_cursors = frozenset(hidden_cursors)
        self.hidden_regions = frozenset(hidden_regions)
        self.scene.setSceneRect(
            QRectF(0.0, 0.0, canvas.size.width_mm, canvas.size.height_mm)
        )
        self.scene.setBackgroundBrush(Qt.BrushStyle.NoBrush)
        style_on = bool(getattr(canvas, "scale_styles", True))
        value = (
            float(getattr(canvas, "text_scale", TEXT_SCALE_DEFAULT))
            if style_on
            else 1.0
        )
        if abs(value - 1.0) < 1e-9:
            value = 1.0
        self._text_scale = value
        # 线宽档位：只作用于描边，不进字号链路（字号倍率与线宽互不牵制）。
        self._line_width_factor = float(
            getattr(canvas, "line_width_scale", LINE_WIDTH_SCALE_DEFAULT)
        )
        # 版框相对源控件放大的比例；开关关闭时为 1，拉伸态取两轴几何均值。
        self._frame_scale = self._compute_frame_scale()
        self._style_scale = self._compute_style_scale()
        self._px_to_mm = _PX_TO_MM * self._style_scale
        # 描边系数：笔宽单独一条换算线。字号倍率不再乘在描边上（两者解耦），
        # 这里只乘画布放大比与线宽档位。
        self._line_px_to_mm = (
            _PX_TO_MM
            * min(4.0, max(0.05, self._frame_scale))
            * self._line_width_factor
        )
        self.plot_items: dict[str, pg.PlotItem] = {}
        self.curve_items: dict[str, pg.PlotDataItem] = {}
        self.legend_items: dict[str, QGraphicsWidget] = {}
        # 显式框线按 (plot_id, 边) 登记，便于一致性测试读取实际笔。
        self.frame_lines: dict[tuple[str, str], QGraphicsLineItem] = {}
        self.cursor_items: dict[tuple[str, str], dict[str, list[object]]] = {}
        self.cursor_x_items: dict[tuple[str, str], pg.TextItem] = {}
        self.plot_frames: dict[str, PlotFrame] = {}
        # PySide 下部分直接挂在 ItemGroup 上的文本包装器需要 Python 强引用。
        self._owned_graphics_items: list[object] = []
        # data-space 图元用 cosmetic pen/pxMode symbol，绘制前按设备
        # px/mm 换算；不能把源 px 宽度当 data 或 mm 后受 ViewBox 缩放。
        self._device_pens: list[
            tuple[object, PenSnapshot, Callable[[], QPen | None], bool]
        ] = []
        self._axis_device_scale: tuple[float, float] | None = None
        # 笔宽归一化除数走描边系数，符号尺寸/渐变除数走文本系数：线宽档位
        # 只该影响笔宽，符号大小仍随字号与画布倍率。
        self._device_style_scale = self._line_px_to_mm
        self._device_symbol_scale = self._px_to_mm
        self._device_prepared = False
        self._symbol_device_scale: tuple[float, float, float] | None = None
        self._device_symbols: list[tuple[object, float, Callable[[float], None]]] = []
        self._device_symbol_brushes: list[
            tuple[object, BrushSnapshot, Callable[[QBrush], None]]
        ] = []
        self._overlay_items: list[QGraphicsItem] = []

        try:
            if plot_frames is None:
                if len(snapshot.plots) != 1:
                    raise ValueError("多子图必须提供独立版框")
                plot_frames = {snapshot.plots[0].plot_id: canvas.plot_frame}

            for plot in snapshot.plots:
                content_frame = plot_frames[plot.plot_id]
                self.plot_frames[plot.plot_id] = content_frame
                base_frame, frame = self._plot_frame_for(
                    content_frame, plot.plot_rect_normalized
                )
                item = self._create_plot(plot, frame, content_frame, base_frame)
                self.plot_items[plot.plot_id] = item

            self._apply_xlinks()
            self._restore_curve_child_state()
            self.verify_style_parity()
        except BaseException:
            # 构造中途失败时同样不能把有内容的独立场景直接留给 GC；
            # Windows 上已复现 detached 场景回收触发原生堆损坏。
            self.scene.clear()
            raise

    def dispose(self) -> None:
        """同步清空场景与 Python 侧包装引用。

        QGraphicsScene.setScene 后旧场景仍持有全部子项；只 deleteLater 会让
        detached 场景在事件循环回收时触发 Windows 原生崩溃。调用方必须先
        解除标注控制器对旧模型的引用，再调用本方法，最后 deleteLater 场景。
        """

        self.scene.clear()
        self.plot_items.clear()
        self.curve_items.clear()
        self.legend_items.clear()
        self.frame_lines.clear()
        self.cursor_items.clear()
        self.cursor_x_items.clear()
        self._owned_graphics_items.clear()
        self._device_pens.clear()
        self._device_symbols.clear()
        self._device_symbol_brushes.clear()
        self._overlay_items.clear()
        self._device_prepared = False

    def _compute_frame_scale(self) -> float:
        """版框相对源控件放大的倍率（不含文字倍率）；关闭开关时返回 1。

        源控件整块（含轴标签/图例）对应内容框，`plot_rect_normalized` 在同一坐标系下
        切分子图，因此内容框 ÷ 源尺寸就是样式该跟随的倍率。含入/手动框保比例，两轴
        倍率一致；拉伸填满会把内容压成页面比例，取两轴倍率的几何均值做各向同性折中。
        """

        if not bool(getattr(self.canvas, "scale_styles", True)):
            return 1.0
        layout = self.snapshot.layout
        frame = self.canvas.plot_frame
        ratios: list[float] = []
        for source_px, target_mm in (
            (getattr(layout, "source_width_px", 0.0), frame.width_mm),
            (getattr(layout, "source_height_px", 0.0), frame.height_mm),
        ):
            source_px = float(source_px or 0.0)
            target_mm = float(target_mm or 0.0)
            if not math.isfinite(source_px) or source_px <= 0.0 or target_mm <= 0.0:
                continue
            ratio = target_mm / (source_px * _PX_TO_MM)
            if math.isfinite(ratio) and ratio > 0.0:
                ratios.append(ratio)
        if not ratios:
            return 1.0
        return math.sqrt(ratios[0] * ratios[1]) if len(ratios) == 2 else ratios[0]

    def _compute_style_scale(self) -> float:
        """字号/几何倍率＝版框放大比 × 文字倍率（钳在 0.05–4.0）。

        文字倍率只作用在这一侧；描边那一侧由 _line_px_to_mm 单独计算，
        两者互不影响。
        """

        return min(4.0, max(0.05, self._frame_scale * self._text_scale))

    def _plot_frame_for(
        self, content_frame: PlotFrame, normalized: tuple[float, float, float, float]
    ) -> tuple[PlotFrame, PlotFrame]:
        """返回 (base_frame, frame)；frame 只把顶部内缩按文字倍率缩放。"""

        x, y, width, height = normalized
        base = PlotFrame(
            content_frame.x_mm + x * content_frame.width_mm,
            content_frame.y_mm + y * content_frame.height_mm,
            width * content_frame.width_mm,
            height * content_frame.height_mm,
        )
        if self._text_scale == 1.0 or y <= 0.0:
            return base, base
        top = content_frame.y_mm + y * content_frame.height_mm * self._text_scale
        bottom = content_frame.y_mm + (y + height) * content_frame.height_mm
        if bottom - top <= 0.0:
            return base, base
        return base, PlotFrame(base.x_mm, top, base.width_mm, bottom - top)

    def _font(self, size_pt: float, family: str = "") -> QFont:
        return physical_font(float(size_pt) * self._style_scale, family)

    def verify_style_parity(self) -> None:
        """从实际绘制子项反向提取样式，并与不可变源快照逐字段比较。"""

        _require_gui_thread("导出样式一致性校验")
        if "curves" in self.include_elements:
            for plot in self.snapshot.plots:
                for curve in plot.curves:
                    item = self.curve_items.get(curve.curve_id)
                    if item is None:
                        raise StyleParityError(f"曲线 {curve.var_name}: 成品图元缺失")
                    try:
                        validate_curve_domain(item, curve_type=_SnapshotCurveItem)
                    except CaptureStyleError as exc:
                        raise StyleParityError(
                            f"曲线 {curve.var_name}: 成品样式超出闭合域：{exc}"
                        ) from exc
                    symbol_scale = (
                        self._device_symbol_scale
                        if curve.px_mode and self._device_prepared
                        else 1.0
                    )
                    actual = extract_curve_style(
                        item,
                        logical_scale=self._device_style_scale,
                        symbol_scale=(
                            self._device_symbol_scale if curve.px_mode else 1.0
                        ),
                        symbol_size_scale=symbol_scale,
                        line_factor=self._line_width_factor,
                    )
                    assert_style_equal(
                        curve_style_from_snapshot(curve),
                        actual,
                        f"曲线 {curve.var_name}",
                    )
        if "cursors" not in self.include_elements:
            return
        role_priority = ("line", "point", "leader", "label", "x_label")
        for plot in self.snapshot.plots:
            for cursor in plot.cursors:
                if (
                    not cursor.visible
                    or not plot.show_cursors
                    or (plot.plot_id, cursor.slot) in self.hidden_cursors
                ):
                    continue
                self._verify_cursor_style(plot.plot_id, cursor, role_priority)

    def _verify_cursor_style(
        self,
        plot_id: str,
        cursor: CursorSnapshot,
        role_priority: tuple[str, ...],
    ) -> None:
        key = (plot_id, cursor.slot)
        roles = self.cursor_items.get(key)
        if roles is None:
            raise StyleParityError(f"游标 {cursor.slot}: 成品图元缺失")
        x_label = self.cursor_x_items.get(key)
        expected_counts = {
            "line": 1,
            "point": len(cursor.points),
            "leader": len(cursor.leaders),
            "label": len(cursor.labels),
            "x_label": int(cursor.x_label_item is not None or bool(cursor.x_label)),
        }
        for role, count in expected_counts.items():
            actual_count = (
                1 if role == "x_label" and x_label is not None else len(roles[role])
            )
            if actual_count != count:
                raise StyleParityError(
                    f"游标 {cursor.slot}.{role}: 源数量 {count}，成品数量 {actual_count}"
                )
        expected_order = [
            role for role in cursor.layer_order if expected_counts[role] > 0
        ]
        expected_order.extend(
            role
            for role in role_priority
            if expected_counts[role] > 0 and role not in expected_order
        )
        actual_roles = [role for role in role_priority if expected_counts[role] > 0]
        actual_order = sorted(
            actual_roles,
            key=lambda role: (
                float(x_label.zValue())
                if role == "x_label" and x_label is not None
                else min(float(item.zValue()) for item in roles[role]),
                role_priority.index(role),
            ),
        )
        assert_style_equal(
            tuple(expected_order),
            tuple(actual_order),
            f"游标 {cursor.slot}.layer_order",
        )
        line_spec = PenSnapshot(
            color=cursor.color,
            width_px=cursor.line_width,
            style=cursor.line_style,
            visible=cursor.line_style != "none",
            dash_pattern=cursor.dash_pattern,
            cap=cursor.line_cap,
            join=cursor.line_join,
            dash_offset=cursor.dash_offset,
        )
        assert_style_equal(
            pen_style_dict(line_spec),
            pen_style_dict(
                roles["line"][0].pen, logical_scale=self._device_style_scale
            ),
            f"游标 {cursor.slot}.line",
        )
        for index, (expected, actual) in enumerate(zip(cursor.points, roles["point"])):
            symbol_scale = (
                self._device_symbol_scale
                if expected.px_mode and self._device_prepared
                else 1.0
            )
            assert_style_equal(
                {
                    "symbol": expected.symbol,
                    "size_px": float(expected.size_px),
                    "px_mode": bool(expected.px_mode),
                    "pen": pen_style_dict(expected.pen),
                    "brush": brush_style_dict(expected.brush),
                },
                {
                    "symbol": actual.opts.get("symbol"),
                    "size_px": float(actual.opts.get("size", 0.0)) / symbol_scale,
                    "px_mode": bool(actual.opts.get("pxMode", True)),
                    "pen": pen_style_dict(
                        actual.opts.get("pen"),
                        logical_scale=self._device_style_scale
                        if expected.px_mode
                        else self._line_width_factor,
                    ),
                    "brush": brush_style_dict(
                        actual.opts.get("brush"),
                        logical_scale=(
                            self._device_symbol_scale if expected.px_mode else 1.0
                        ),
                    ),
                },
                f"游标 {cursor.slot}.point[{index}]",
            )
        for index, (expected, actual) in enumerate(
            zip(cursor.leaders, roles["leader"])
        ):
            assert_style_equal(
                pen_style_dict(expected.pen),
                pen_style_dict(
                    actual.opts.get("pen"), logical_scale=self._device_style_scale
                ),
                f"游标 {cursor.slot}.leader[{index}]",
            )
        for index, (expected, actual) in enumerate(zip(cursor.labels, roles["label"])):
            assert_style_equal(
                text_style_from_snapshot(expected.style),
                extract_text_style(actual, logical_scale=self._px_to_mm),
                f"游标 {cursor.slot}.label[{index}]",
            )
        if cursor.x_label_item is not None and x_label is not None:
            assert_style_equal(
                text_style_from_snapshot(cursor.x_label_item.style),
                extract_text_style(x_label, logical_scale=self._px_to_mm),
                f"游标 {cursor.slot}.x_label",
            )

    def _track_pen(
        self,
        item,
        spec: PenSnapshot,
        get_pen: Callable[[], QPen | None],
        *,
        px_mode: bool = False,
    ) -> None:
        # 挂入 ViewBox 后 pyqtgraph 可能替换子项 opts 中的 QPen；绘制前
        # 读取当前值，不能长期持有构造阶段的旧副本。
        self._device_pens.append((item, spec, get_pen, px_mode))

    def _track_symbol(
        self, item, size_px: float, setter: Callable[[float], None]
    ) -> None:
        self._device_symbols.append((item, size_px, setter))

    def cooperative_axes(self) -> tuple[_SnapshotAxisItem, ...]:
        """返回快照重建的坐标轴。"""

        return tuple(
            axis
            for plot_item in self.plot_items.values()
            for name in ("bottom", "left", "top", "right")
            if isinstance(axis := plot_item.getAxis(name), _SnapshotAxisItem)
        )

    def cooperative_units(self) -> tuple[QGraphicsItem, ...]:
        """按原生 stacking order 返回参与分带的顶层图元子树。"""

        roots = tuple(
            item
            for item in self.scene.items()
            if item.parentItem() is None and item.isVisible()
        )
        # QGraphicsScene.items() 对同 Z 值返回自上而下顺序；绘制顺序相反。
        return tuple(sorted(reversed(roots), key=lambda item: item.zValue()))

    def cooperative_foreground_roots(
        self, unit: QGraphicsItem
    ) -> tuple[QGraphicsItem, ...]:
        """返回一个 stacking unit 内位于内容之上的轴、标题或覆盖层。"""

        return tuple(
            root
            for root in (
                *self.cooperative_axes(),
                *self._overlay_items,
            )
            if root.isVisible() and self._belongs_to(root, unit)
        )

    @classmethod
    def _belongs_to(cls, item: QGraphicsItem, unit: QGraphicsItem) -> bool:
        while item is not None:
            if item is unit:
                return True
            item = item.parentItem()
        return False

    @staticmethod
    def _item_family(item: QGraphicsItem) -> set[QGraphicsItem]:
        family = {item}
        for child in item.childItems():
            family.update(SnapshotScene._item_family(child))
        return family

    def _render_selected(
        self,
        painter: QPainter,
        source: QRectF,
        target: QRectF,
        roots: tuple[QGraphicsItem, ...],
        excluded: frozenset[QGraphicsItem] = frozenset(),
    ) -> None:
        """只绘制指定图层；保留其父子项参与 BSP、裁剪和坐标变换。"""

        if not roots:
            return
        protected: set[QGraphicsItem] = set()
        for root in roots:
            protected.update(self._item_family(root))
            parent = root.parentItem()
            while parent is not None:
                protected.add(parent)
                parent = parent.parentItem()
        protected.difference_update(excluded)
        no_contents = QGraphicsItem.GraphicsItemFlag.ItemHasNoContents
        states = [(item, item.flags() & no_contents) for item in self.scene.items()]
        painter.save()
        try:
            for item, _disabled in states:
                if item not in protected:
                    item.setFlag(no_contents, True)
            self.render(painter, source, target)
        finally:
            painter.restore()
            for item, disabled in states:
                item.setFlag(no_contents, bool(disabled))

    def render_content(
        self,
        painter: QPainter,
        source: QRectF,
        target: QRectF,
        unit: QGraphicsItem,
        foreground: tuple[QGraphicsItem, ...],
    ) -> None:
        """绘制一个 stacking unit 的内容层，排除稍后回放的前景层。"""

        excluded = {item for root in foreground for item in self._item_family(root)}
        roots = tuple(item for item in self._item_family(unit) if item not in excluded)
        self._render_selected(painter, source, target, roots, frozenset(excluded))

    def render_foreground(
        self,
        painter: QPainter,
        source: QRectF,
        target: QRectF,
        roots: tuple[QGraphicsItem, ...],
    ) -> None:
        """用原生场景绘制一个 unit 的前景层，保留父子 BSP 与裁剪。"""

        if not roots:
            return
        for root in roots:
            if isinstance(root, _SnapshotAxisItem):
                # QPicture 的首次回放与缓存回放存在 clip 边缘差异；轴层每次
                # 都重新生成，确保与整幅渲染走相同的“生成后立即回放”路径。
                root.picture = None
        self._render_selected(painter, source, target, roots)

    def prepare_device(self, scale_x: float, scale_y: float | None = None) -> None:
        """把 data-space 线宽和符号尺寸换算为当前设备的固定像素。"""

        _require_gui_thread("导出场景设备准备")
        if scale_y is None:
            scale_y = scale_x
        if not (scale_x > 0.0 and scale_y > 0.0):
            raise ValueError("设备缩放必须为正")
        self._device_style_scale = self._line_px_to_mm * scale_x
        self._device_symbol_scale = self._px_to_mm * scale_x
        self._device_prepared = True
        self._axis_device_scale = None
        self._prepare_scaled_symbols(scale_x, scale_y)
        self._restore_curve_child_state()
        for item, spec, get_pen, px_mode in self._device_pens:
            current_pen = get_pen()
            if current_pen is None:
                continue
            # SymbolAtlas 以 QPen 对象身份缓存位图；设备缩放必须换一个新对象，
            # 原地改宽会让缓存继续回放准备阶段生成的旧符号。
            pen = QPen(current_pen)
            # 源线宽/符号边框均按 96 DPI 逻辑像素捕获；pxMode 只改变散点
            # 坐标与尺寸空间，不豁免输出 DPI 换算。
            coordinate_scale = self._line_px_to_mm * scale_x
            item.prepareGeometryChange()
            if isinstance(item, _SnapshotCurveItem):
                item.preview_width_px = None
                item.preview_dash_pattern = ()
                item.preview_pixel_dpr = 1.0
                item._preview_fast = False
            # prepare_device 已把源 px 换算成当前设备宽度；QGraphicsScene.render
            # 不应对 cosmetic 笔再乘一次输出 scale。直接改成非 cosmetic 则会被
            # ViewBox 的数据变换再次缩放，导致 PNG 线宽随数据范围变化。
            pen.setCosmetic(True)
            pen.setWidthF(max(0.01, spec.width_px * coordinate_scale))
            # dashPattern/dashOffset 以线宽为单位；线宽已按设备缩放。
            _restore_pen_style(pen, spec)
            item.setPen(pen)
            item.update()
        for item in self.scene.items():
            if (
                isinstance(item, pg.ScatterPlotItem)
                and item.opts.get("pxMode")
                and item.opts.get("useCache")
            ):
                # QGraphicsScene.render 不传 widget，pyqtgraph 不会把预览留下
                # 的高 DPR 图集恢复成输出设备的 DPR1。
                item.fragmentAtlas.setDevicePixelRatio(1.0)
                item.fragmentAtlas.clear()
                item.data["sourceRect"] = 0
                item.updateSpots()
        self.verify_style_parity()

    def prepare_preview_device(
        self, viewport_transform: QTransform, scale: float, pixel_dpr: float = 1.0
    ) -> None:
        """让屏幕预览呈现成品的物理线宽，不改变统一输出路径。

        QGraphicsView 会把 cosmetic 笔强制画成 1 个屏幕像素。曲线预览改为
        先把路径映射到设备坐标，再以逻辑像素宽度绘制，避免 X/Y 非均匀
        缩放侵入笔画。pxMode 散点的尺寸与渐变按逻辑像素换算（pyqtgraph
        的 size/brush 语义），符号边框是 cosmetic 笔、按物理像素换算。
        """

        _require_gui_thread("预览场景设备准备")
        if not scale > 0.0 or not pixel_dpr > 0.0:
            raise ValueError("设备缩放必须为正")
        px_to_device = self._line_px_to_mm * scale
        # 范围刚变化（尤其信号被阻断的 setRange）时子层矩阵可能还没落地，
        # 先同步再读 deviceTransform，否则首帧的笔宽补偿用的是旧缩放。
        self._sync_view_matrices()
        self._prepare_scaled_symbols(scale, scale, pixel_dpr)
        self._restore_curve_child_state()
        for item, spec, get_pen, px_mode in self._device_pens:
            current_pen = get_pen()
            if current_pen is None:
                continue
            pen = QPen(current_pen)
            width = max(0.01, spec.width_px * px_to_device)
            style_changed = _restore_pen_style(pen, spec)
            if isinstance(item, _SnapshotCurveItem):
                changed = (
                    style_changed
                    or item.preview_width_px is None
                    or not math.isclose(
                        item.preview_width_px, width, rel_tol=1e-7, abs_tol=1e-7
                    )
                    or item.preview_dash_pattern != tuple(spec.dash_pattern)
                    or not math.isclose(
                        item.preview_pixel_dpr, pixel_dpr, rel_tol=1e-7, abs_tol=1e-7
                    )
                )
                item.preview_width_px = width
                item.preview_dash_pattern = tuple(spec.dash_pattern)
                item.preview_pixel_dpr = pixel_dpr
                if changed:
                    item.update()
                continue
            changed = style_changed
            if px_mode:
                # 符号边框是 cosmetic 笔：宽度按物理像素生效（不受变换缩放）。
                # 导出侧 1 device px 对应预览 1 物理 px，故这里要乘 DPR；
                # 符号与本项尺寸/渐变则在 _prepare_scaled_symbols 里按逻辑像素。
                width = max(0.01, spec.width_px * px_to_device * pixel_dpr)
                changed = (
                    changed
                    or not pen.isCosmetic()
                    or not math.isclose(pen.widthF(), width, rel_tol=1e-7, abs_tol=1e-7)
                )
                pen.setCosmetic(True)
                pen.setWidthF(width)
            else:
                transform = item.deviceTransform(viewport_transform)
                # 行向量长度 = 图元局部轴的设备缩放：hypot(m11,m12) 为局部 x，
                # hypot(m21,m22) 为局部 y。
                local_x_scale = math.hypot(transform.m11(), transform.m12())
                local_y_scale = math.hypot(transform.m21(), transform.m22())
                if isinstance(item, pg.InfiniteLine):
                    # InfiniteLine.paint 恒沿局部 x 画线，笔宽落在局部 y
                    # （rotate(90) 后局部 y 才是屏幕水平方向）。补偿必须除
                    # 厚度轴；除线长轴会让竖线变成亚像素，并随 Y 范围变粗细。
                    effective_scale = local_y_scale
                else:
                    effective_scale = max(local_x_scale, local_y_scale)
                if effective_scale < 1e-12:
                    continue
                width = min(
                    spec.width_px * px_to_device / effective_scale,
                    _PEN_WIDTH_LIMIT,
                )
                width = max(0.01, width)
                changed = (
                    changed
                    or pen.isCosmetic()
                    or not math.isclose(pen.widthF(), width, rel_tol=1e-7, abs_tol=1e-7)
                )
                pen.setCosmetic(False)
                pen.setWidthF(width)
            if changed:
                item.setPen(pen)
                item.update()

    def _sync_view_matrices(self) -> None:
        """把待更新的 ViewBox 子层矩阵落地，供 deviceTransform 读取。"""
        for plot_item in self.plot_items.values():
            view_box = plot_item.getViewBox()
            view_box.updateMatrix()
            view_box.mapViewToScene(QPointF())

    def _prepare_scaled_symbols(
        self, scale_x: float, scale_y: float, pixel_dpr: float = 1.0
    ) -> None:
        device_scale = (scale_x, scale_y, pixel_dpr)
        if self._symbol_device_scale != device_scale:
            self._symbol_device_scale = device_scale
            # pxMode 的 size 与 brush 渐变同在逻辑像素空间（导出侧
            # test_symbol_gradient_uses_its_actual_coordinate_space 已钉住）。
            # 预览按 96DPI→mm→视图缩放换算即可；多乘 DPR 会让 Retina 上
            # 符号大一倍，并与导出 PNG 不一致。
            px_to_size = self._px_to_mm * scale_x
            for item, size_px, set_size in self._device_symbols:
                item.prepareGeometryChange()
                set_size(size_px * px_to_size)
            for item, spec, set_brush in self._device_symbol_brushes:
                # pxMode 散点在 paint 中重置变换，渐变坐标与尺寸同空间；
                # data-space 散点则保留原始坐标，由 ViewBox 正常缩放。
                set_brush(_brush(spec, gradient_scale=px_to_size))
                item.update()
        # AxisItem 把按设备像素计算的刻度/文字缓存为 QPicture；同一快照
        # 从预览切到 PNG/SVG 或切换 DPI 时必须重算，不能复用旧设备结果。
        axis_device_scale = (scale_x, scale_y)
        if self._axis_device_scale == axis_device_scale:
            return
        self._axis_device_scale = axis_device_scale
        for plot_item in self.plot_items.values():
            for name in ("bottom", "left", "top", "right"):
                axis = plot_item.getAxis(name)
                axis.set_device_scale(scale_x, scale_y)
                axis.update()

    def _create_plot(
        self,
        plot: PlotSnapshot,
        frame: PlotFrame,
        content_frame: PlotFrame,
        base_frame: PlotFrame,
    ) -> pg.PlotItem:
        item = pg.PlotItem(
            axisItems={
                name: _SnapshotAxisItem(
                    orientation=name,
                    px_to_mm=self._px_to_mm,
                    text_scale=self._text_scale,
                )
                for name in ("bottom", "left", "top", "right")
            }
        )
        item.hideButtons()
        item.setGeometry(QRectF(0.0, 0.0, frame.width_mm, frame.height_mm))
        item.setPos(frame.x_mm, frame.y_mm)
        # QGraphicsLinearLayout 的隐式边距会按 px 解释，在 mm 场景里
        # 会把轴推离版框；成品布局必须显式清零。
        item.layout.setContentsMargins(0.0, 0.0, 0.0, 0.0)
        item.layout.setSpacing(0.0)
        self.scene.addItem(item)
        view = item.getViewBox()
        view.setMouseEnabled(x=False, y=False)
        view.setMenuEnabled(False)
        view.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        view.disableAutoRange()

        axis_visible = self._configure_axes(plot, item, frame, base_frame)
        item.layout.activate()
        if "curves" in self.include_elements:
            for curve in plot.curves:
                curve_item = self._create_curve(curve)
                self.curve_items[curve.curve_id] = curve_item
                item.addItem(curve_item)
        # 新 PlotItem 先保持线性态添加全部曲线；随后才设 log，
        # 最后应用 post-map 范围。禁止调用 PlotItem.setLogMode()。
        item.getAxis("bottom").setLogMode(plot.axis.x_log)
        item.getAxis("left").setLogMode(plot.axis.y_log)
        view.setLogMode("x", plot.axis.x_log)
        view.setLogMode("y", plot.axis.y_log)
        view.invertX(plot.axis.x_inverted)
        view.invertY(plot.axis.y_inverted)
        current_ranges = self._view_ranges.get(plot.plot_id)
        x_range = current_ranges[:2] if current_ranges is not None else plot.x_range
        y_range = current_ranges[2:] if current_ranges is not None else plot.y_range
        view.setXRange(*x_range, padding=0.0)
        view.setYRange(*y_range, padding=0.0)
        view.updateMatrix()

        show_grid = "grid" in self.include_elements and plot.show_grid
        show_x_grid = show_grid and (
            plot.axis.x_show_grid
            if plot.axis.x_show_grid is not None
            else plot.axis.show_grid
        )
        show_y_grid = show_grid and (
            plot.axis.y_show_grid
            if plot.axis.y_show_grid is not None
            else plot.axis.show_grid
        )

        def grid_alpha(value: float | None) -> int | bool:
            if value is None:
                return False
            # AxisItem.setGrid 把 float 当 0..1 再乘 255；这里先换算成
            # 整数 alpha，避免 0.098*255 这类二次缩放触发截断/夹紧。
            return min(255, max(0, int(round(float(value) * 255))))

        item.getAxis("bottom").setGrid(
            grid_alpha(
                plot.axis.grid_alpha_x
                if plot.axis.grid_alpha_x is not None
                else plot.axis.grid_alpha
            )
            if show_x_grid
            else False
        )
        item.getAxis("left").setGrid(
            grid_alpha(
                plot.axis.grid_alpha_y
                if plot.axis.grid_alpha_y is not None
                else plot.axis.grid_alpha
            )
            if show_y_grid
            else False
        )
        # 源视图 top/right 轴没有刻度，不会被网格开关写入；显式关闭，
        # 避免自动刻度处出现源里没有的网格线。
        item.getAxis("top").setGrid(False)
        item.getAxis("right").setGrid(False)
        if plot.title and plot.show_title and "title" in self.include_elements:
            title_height = _title_height_mm(plot, self._style_scale)
            # LabelItem 默认带 11pt CSS，会覆盖 QFont；先移除再直接设置
            # 图形场景字体，避免不同 Qt 版本对 CSS 小数字号的解释差异。
            item.titleLabel.opts.pop("size", None)
            item.setTitle(html.escape(plot.title), color=plot.title_color)
            # QTextDocument 的 CSS 小数字号不稳定，直接设置图形场景字体，
            # 使用与轴/游标相同的 96 DPI 物理字号换算。
            title_label = item.titleLabel
            self._overlay_items.append(title_label)
            title_label.item.setPlainText(plot.title)
            title_label.item.document().setDocumentMargin(0.0)
            title_label.item.setDefaultTextColor(QColor(plot.title_color))
            title_label.item.setFont(
                self._font(plot.title_font_size_pt, plot.title_font_family)
            )
            title_label.updateMin()
            title_height = max(
                title_height, float(title_label.item.boundingRect().height())
            )
            title_label.resizeEvent(None)
            title_label.updateGeometry()
            item.layout.setRowFixedHeight(0, title_height)
            item.titleLabel.setMaximumHeight(title_height)

        if "legend" in self.include_elements and plot.show_legend:
            self._create_legend(plot, item, content_frame, frame)
        if "regions" in self.include_elements and plot.show_regions:
            for index, region in enumerate(plot.regions):
                if region.visible and (plot.plot_id, index) not in self.hidden_regions:
                    region_item = self._create_region(region)
                    # LinearRegionItem.boundingRect() 依赖 ViewBox；先建立父子
                    # 关系，避免 ViewBox.addItem 的 Qt 兼容分支在未挂载时查询。
                    region_item.setParentItem(view.childGroup)
                    item.addItem(region_item, ignoreBounds=True)
        item.layout.activate()
        # 版框是权威几何；QGraphicsGridLayout 的 preferred/minimum 会把
        # 10mm 小框悄悄撑大。最后固定 PlotItem 尺寸并恢复请求 geometry。
        # 轴刻度文字自身仍有最小尺寸，必须由版框裁切，不能溢出到画布。
        item.setFlag(QGraphicsWidget.GraphicsItemFlag.ItemClipsChildrenToShape, True)
        item.setFixedWidth(frame.width_mm)
        item.setFixedHeight(frame.height_mm)
        item.setGeometry(
            QRectF(frame.x_mm, frame.y_mm, frame.width_mm, frame.height_mm)
        )
        item.getViewBox().updateMatrix()
        if item.titleLabel.isVisible():
            item.titleLabel.resizeEvent(None)
        self._create_frame_lines(plot, item, axis_visible)
        # 游标 x 值标签按 ViewBox 实际几何定位，必须等最终布局（标题行高、
        # 固定尺寸、版框几何）全部落定后再建，否则字号/标题会把标签推离轴底。
        if "cursors" in self.include_elements and plot.show_cursors:
            for cursor in plot.cursors:
                if (
                    cursor.visible
                    and (plot.plot_id, cursor.slot) not in self.hidden_cursors
                ):
                    self._create_cursor(cursor, item, plot.plot_id)
                    x_label = self._create_cursor_x_label(cursor, item, frame)
                    if x_label is not None:
                        self.cursor_x_items[(plot.plot_id, cursor.slot)] = x_label
        return item

    def _create_frame_lines(
        self,
        plot: PlotSnapshot,
        item: pg.PlotItem,
        axis_visible: dict[str, bool],
    ) -> None:
        """按捕获的轴笔显式画四边框线。

        pyqtgraph 的轴线相对轴矩形外扩 1 个场景单位；成品场景单位是 mm，
        零尺寸的 top/right 轴会把线画到 PlotItem 边界外并被裁剪标志吃掉。
        这里改为在 ViewBox 边缘画场景级线条，不依赖轴的尺寸。
        """

        item.layout.activate()
        view = item.getViewBox()
        view.updateMatrix()
        # ViewBox.boundingRect() 在右下各外扩 0.5 场景单位；那是像素场景的
        # 描边余量，在 mm 场景里会变成 0.5mm，框线会伸出内容框。取真实几何。
        rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))
        if rect.width() <= 0.0 or rect.height() <= 0.0:
            return
        lines = {
            "left": QLineF(rect.left(), rect.top(), rect.left(), rect.bottom()),
            "right": QLineF(rect.right(), rect.top(), rect.right(), rect.bottom()),
            "top": QLineF(rect.left(), rect.top(), rect.right(), rect.top()),
            "bottom": QLineF(rect.left(), rect.bottom(), rect.right(), rect.bottom()),
        }
        group = QGraphicsItemGroup()
        group.setZValue(12)
        for name, line in lines.items():
            if not axis_visible.get(name, False):
                continue
            pen = _pen(
                getattr(plot.axis, name).pen, coordinate_scale=self._line_px_to_mm
            )
            if pen.style() == Qt.PenStyle.NoPen:
                continue
            line_item = QGraphicsLineItem(line)
            line_item.setPen(pen)
            group.addToGroup(line_item)
            self.frame_lines[(plot.plot_id, name)] = line_item
        if group.childItems():
            self.scene.addItem(group)
            self._owned_graphics_items.append(group)

    def _configure_axes(
        self,
        plot: PlotSnapshot,
        item: pg.PlotItem,
        frame: PlotFrame,
        base_frame: PlotFrame,
    ) -> dict[str, bool]:
        axes_visible = "axes" in self.include_elements
        visible_map: dict[str, bool] = {}
        title_height_mm = (
            _title_height_mm(plot, self._style_scale)
            if plot.title and plot.show_title and "title" in self.include_elements
            else 0.0
        )
        # 源轴尺寸按整个 PlotItem 布局归一化。水平轴宽度不能再次占满
        # frame.width，否则左右轴宽度会被叠加，重建后版框横向膨胀。
        # 拉伸态按源轴绝对尺寸还原再乘样式倍率：轴条不随画布宽度同比变粗，
        # 只随字号/几何倍率等比放大（描边另有线宽档位），其余空间交给 ViewBox。
        stretch = self.canvas.layout_mode == CanvasLayoutMode.STRETCH
        axis_widths: dict[str, float] = {}
        for name in ("left", "right"):
            style = getattr(plot.axis, name)
            if style.fixed_width_px is not None:
                axis_widths[name] = style.fixed_width_px * self._px_to_mm
            elif stretch and style.source_width_px is not None:
                axis_widths[name] = style.source_width_px * self._px_to_mm
            elif style.width_ratio is not None:
                axis_widths[name] = (
                    style.width_ratio * base_frame.width_mm * self._text_scale
                )
            else:
                has_extent = (
                    style.show_values or style.show_label or style.tick_length_px != 0
                )
                axis_widths[name] = base_frame.width_mm * (
                    0.08 if has_extent else 0.0
                ) * self._text_scale
        axis_heights: dict[str, float] = {}
        for name in ("top", "bottom"):
            style = getattr(plot.axis, name)
            if style.fixed_height_px is not None:
                axis_heights[name] = style.fixed_height_px * self._px_to_mm
            elif stretch and style.source_height_px is not None:
                axis_heights[name] = style.source_height_px * self._px_to_mm
            elif style.height_ratio is not None:
                axis_heights[name] = (
                    style.height_ratio * base_frame.height_mm * self._text_scale
                )
            else:
                has_extent = (
                    style.show_values or style.show_label or style.tick_length_px != 0
                )
                axis_heights[name] = base_frame.height_mm * (
                    0.12 if has_extent else 0.0
                ) * self._text_scale
        for name in ("bottom", "left", "top", "right"):
            style = getattr(plot.axis, name)
            axis = item.getAxis(name)
            visible = axes_visible and style.visible
            visible_map[name] = visible
            item.showAxis(name, visible)
            axis.setVisible(visible)
            axis.setFont(self._font(style.font_size_pt, style.font_family))
            axis.setTickFont(self._font(style.font_size_pt, style.font_family))
            # 轴线由 _create_frame_lines 按同一支笔显式绘制；轴自身不画线，
            # 否则会多出一条落在 PlotItem 边界外（1mm 外扩）的重复线。
            axis.setPen(QPen(Qt.PenStyle.NoPen))
            axis.setTextPen(_pen(style.text_pen, coordinate_scale=self._line_px_to_mm))
            axis.setTickPen(_pen(style.tick_pen, coordinate_scale=self._line_px_to_mm))
            axis.setStyle(
                showValues=visible and style.show_values,
                tickLength=int(round(style.tick_length_px * self._px_to_mm)),
                tickTextOffset=max(
                    0, int(round(style.tick_text_offset_px[0] * self._px_to_mm))
                ),
            )
            # pyqtgraph 0.14 setStyle 只接受整数 px；成品坐标是 mm，先通过
            # 类型检查再恢复浮点物理值，避免 5px 被错误当成 5mm。
            axis.style["tickLength"] = style.tick_length_px * self._px_to_mm
            axis.style["tickTextOffset"] = [
                style.tick_text_offset_px[0] * self._px_to_mm,
                style.tick_text_offset_px[1] * self._px_to_mm,
            ]
            _restore_axis_style(axis, style.label_style)
            axis.updateGeometry()
            horizontal = name in {"bottom", "top"}
            if style.fixed_width_px is not None:
                axis.setWidth(style.fixed_width_px * self._px_to_mm)
            elif horizontal:
                axis.setWidth(
                    max(
                        0.0,
                        frame.width_mm - axis_widths["left"] - axis_widths["right"],
                    )
                )
            else:
                axis.setWidth(axis_widths[name])
            if style.fixed_height_px is not None:
                axis.setHeight(style.fixed_height_px * self._px_to_mm)
            elif horizontal:
                axis.setHeight(axis_heights[name])
            else:
                axis.setHeight(
                    max(
                        0.0,
                        frame.height_mm
                        - title_height_mm
                        - axis_heights["top"]
                        - axis_heights["bottom"],
                    )
                )

            show_label = visible and style.show_label
            if name == "bottom":
                show_label = show_label and plot.x_show_axis_label
                text, units, levels = (
                    plot.axis.x_label,
                    plot.axis.x_unit,
                    plot.axis.x_tick_levels,
                )
            elif name == "left":
                show_label = show_label and plot.y_show_axis_label
                text, units, levels = (
                    plot.axis.y_label,
                    plot.axis.y_unit,
                    plot.axis.y_tick_levels,
                )
            else:
                text, units, levels = "", "", ()
            if levels:
                axis.setTicks([list(level) for level in levels])
            elif name in {"top", "right"}:
                # 源视图对 top/right 调用过 setTicks([])；不镜像会生成
                # 自动刻度，与网格开关组合时产生额外网格线。
                axis.setTicks([])
                axis.style["stopAxisAtTick"] = (False, False)
            label_style = {
                key: value
                for key, value in style.label_style
                if key not in {"font-family", "font-size"}
            }
            if text or units:
                axis.setLabel(text=text, units=units, **label_style)
            else:
                axis.setLabel("")
            axis.showLabel(show_label)
            axis.label.setFont(
                self._font(style.label_font_size_pt, style.label_font_family)
            )
            axis.label.setRotation(style.label_angle)
            if name == "bottom":
                axis.enableAutoSIPrefix(plot.axis.x_auto_si_prefix)
            elif name == "left":
                axis.enableAutoSIPrefix(plot.axis.y_auto_si_prefix)

        if not axes_visible:
            # PlotItem 的布局可能重新显示 AxisItem；关闭所有绘制元素，
            # 保证即使可见性标志被布局改写，成品中也不出现轴线/刻度/文字。
            no_pen = QPen(Qt.PenStyle.NoPen)
            for name in ("bottom", "left", "top", "right"):
                axis = item.getAxis(name)
                axis.showLabel(False)
                axis.setTicks([])
                axis.setStyle(showValues=False, tickLength=0)
                axis.setPen(no_pen)
                axis.setTextPen(no_pen)
                axis.setTickPen(no_pen)
                axis.setVisible(False)
        return visible_map

    def _restore_curve_child_state(self) -> None:
        for plot in self.snapshot.plots:
            for curve in plot.curves:
                item = self.curve_items.get(curve.curve_id)
                if item is None:
                    continue
                if curve.symbol is None or curve.symbol == "None":
                    item.scatter.setSymbol(None, update=False)
                item.curve.setVisible(curve.curve_visible)
                item.scatter.setVisible(curve.scatter_visible)
                item.curve.setZValue(curve.curve_z_value)
                item.scatter.setZValue(curve.scatter_z_value)

    def _create_curve(self, curve: CurveSnapshot) -> pg.PlotDataItem:
        symbol = curve.symbol if curve.symbol and curve.symbol != "None" else None
        pen_spec = PenSnapshot(
            color=curve.color,
            width_px=curve.line_width,
            style=curve.line_style,
            visible=curve.has_pen,
            dash_pattern=curve.dash_pattern,
            cap=curve.pen_cap,
            join=curve.pen_join,
            dash_offset=curve.dash_offset,
        )
        pen = (
            _data_pen(pen_spec, coordinate_scale=self._line_px_to_mm)
            if curve.has_pen or curve.curve_visible
            else None
        )
        symbol_brush = _brush(
            curve.symbol_brush,
            gradient_scale=1.0 if not curve.px_mode else self._px_to_mm,
        )
        item = pg.PlotDataItem()
        default_curve = item.curve
        item.curve = _SnapshotCurveItem()
        item.curve.setParentItem(item)
        item.curve.sigClicked.connect(item.sigClicked)
        if default_curve.parentItem() is item:
            default_curve.setParentItem(None)
        default_curve.deleteLater()
        default_scatter = item.scatter
        item.scatter = pg.ScatterPlotItem()
        item.scatter.setParentItem(item)
        item.scatter.sigClicked.connect(item.scatterClicked)
        item.scatter.sigHovered.connect(item.sigPointsHovered)
        if default_scatter.parentItem() is item:
            default_scatter.setParentItem(None)
        default_scatter.deleteLater()
        item.setData(
            curve.x_data,
            curve.y_data,
            pen=pen,
            symbol=symbol,
            symbolSize=curve.symbol_size,
            symbolPen=_data_pen(curve.symbol_pen, coordinate_scale=self._line_px_to_mm)
            if curve.px_mode
            else _pen(
                _scaled_pen(curve.symbol_pen, self._line_width_factor),
                coordinate_scale=1.0,
            ),
            symbolBrush=symbol_brush,
            pxMode=curve.px_mode,
            useCache=curve.scatter_use_cache,
            connect=curve.connect,
            stepMode=curve.step_mode,
            autoDownsample=False,
        )
        # PlotDataItem 的 opts 与真正绘制的 curve/scatter 子项各自持有
        # QPen 副本；必须跟踪实际绘制对象的 pen，否则 prepare_device 只会
        # 改到未参与绘制的副本。
        self._track_pen(item.curve, pen_spec, lambda: item.curve.opts.get("pen"))
        if curve.px_mode:
            self._track_pen(
                item.scatter,
                curve.symbol_pen,
                lambda: item.scatter.opts.get("pen"),
                px_mode=True,
            )
        if symbol is not None and curve.px_mode:
            self._track_symbol(item, curve.symbol_size, item.setSymbolSize)
            self._device_symbol_brushes.append(
                (item.scatter, curve.symbol_brush, item.scatter.setBrush)
            )
        if symbol is None:
            item.scatter.setSymbol(None, update=False)
        item.curve.setVisible(curve.curve_visible)
        item.scatter.setVisible(curve.scatter_visible)
        item.curve.setZValue(curve.curve_z_value)
        item.scatter.setZValue(curve.scatter_z_value)
        item.setVisible(curve.visible)
        item.setCurveClickable(False)
        item.setZValue(curve.z_value)
        return item

    def _legend_hugs_plot(
        self,
        plot: PlotSnapshot,
        legend_bottom_norm: float,
        content_frame: PlotFrame,
    ) -> bool:
        """源图例底边是否就是 PlotItem 顶边（header 图例）。"""

        plot_top = plot.plot_rect_normalized[1]
        if plot_top <= 0.0:
            return False
        tolerance_mm = 3.0 * self._px_to_mm
        return (
            abs(legend_bottom_norm - plot_top) * content_frame.height_mm
            <= tolerance_mm
        )

    def _create_legend(
        self,
        plot: PlotSnapshot,
        item: pg.PlotItem,
        content_frame: PlotFrame,
        plot_frame: PlotFrame,
    ) -> None:
        legend = plot.legend
        if not legend.entries or not legend.visible:
            return
        x_norm, y_norm, width_norm, height_norm = legend.rect_normalized
        width = max(0.1, width_norm * content_frame.width_mm)
        height = max(0.1, height_norm * content_frame.height_mm)
        clip_y = content_frame.y_mm + y_norm * content_frame.height_mm
        if self._text_scale != 1.0 and legend.align_to_viewbox:
            band = plot_frame.y_mm - clip_y
            if band > 1e-6:
                height = max(0.1, min(height * self._text_scale, band))
        # 源图例按设计恒定与 viewbox 左右边界对齐（header 左右 spacer 维护）；
        # 重建后轴宽随字体/尺寸重排，冻结的源比例会让图例相对轴线漂移，
        # 所以横向锚点改读重建后的 viewbox，纵向仍沿用源比例。
        view = item.getViewBox()
        view_rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))
        clip_x = content_frame.x_mm + x_norm * content_frame.width_mm
        clip_width = width
        if legend.align_to_viewbox and view_rect.width() > 0.0:
            clip_x = view_rect.left()
            clip_width = view_rect.width()
        clip = QGraphicsWidget()
        clip.setGeometry(
            QRectF(
                clip_x,
                clip_y,
                clip_width,
                height,
            )
        )
        clip.setFlag(QGraphicsWidget.GraphicsItemFlag.ItemClipsChildrenToShape, True)
        clip.setZValue(20)
        self.scene.addItem(clip)
        self._owned_graphics_items.append(clip)
        self._overlay_items.append(clip)
        self.legend_items[plot.plot_id] = clip

        font = self._font(legend.font_size_pt, legend.font_family)
        font.setWeight(
            QFont.Weight.Bold if legend.font_weight >= 600 else QFont.Weight.Normal
        )
        if legend.html:
            text = QGraphicsTextItem(clip)
            self._owned_graphics_items.append(text)
            # 源 QTextBrowser 不画锚点下划线；导出文档要关掉 <a> 的默认下划线，
            # 否则图例文字会多出奇怪的横线。
            text.document().setDefaultStyleSheet("a { text-decoration: none; }")
            text.setHtml(_physical_html(legend.html, px_to_mm=self._px_to_mm))
            text.setFont(font)
            text.document().setDocumentMargin(legend.document_margin_px * self._px_to_mm)
            # 换行宽度按内容框比例捕获，避免源窗口/画布缩放比改变断行；
            # document.textWidth() 已扣除滚动条槽位，不能用 proxy 总宽度。
            text_width = (
                content_frame.width_mm * legend.wrap_width_ratio
                if legend.wrap_width_ratio > 0
                else legend.wrap_width_px * self._px_to_mm
            )
            text.setTextWidth(min(width, text_width) if text_width > 0 else width)
            option = text.document().defaultTextOption()
            option.setAlignment(
                {
                    "left": Qt.AlignmentFlag.AlignLeft,
                    "center": Qt.AlignmentFlag.AlignHCenter,
                    "right": Qt.AlignmentFlag.AlignRight,
                }[legend.text_alignment]
            )
            text.document().setDefaultTextOption(option)
            scroll_offset = (
                height * legend.scroll_value_ratio
                if legend.scroll_value_ratio > 0
                else legend.scroll_value_px * self._px_to_mm
            )
            text.setPos(0.0, -scroll_offset)
            if (
                self._text_scale != 1.0
                and legend.bottom_padding_px > 0.0
                and self._legend_hugs_plot(
                    plot, y_norm + height_norm, content_frame
                )
            ):
                # 文字倍率放大的是整条 header band，文字却顶对齐在 clip 内，
                # 余量会落在图例与图框之间；这里以 PlotItem 顶为锚，
                # 高度贴合实际文本并保留源底部内边距。
                bottom = plot_frame.y_mm
                avail = bottom - content_frame.y_mm
                text_height = float(text.boundingRect().height())
                if avail + 1e-9 >= text_height:
                    pad = legend.bottom_padding_px * self._px_to_mm
                    fit = min(max(0.1, text_height + pad), avail)
                    clip.setGeometry(
                        QRectF(clip_x, bottom - fit, clip_width, fit)
                    )
            return

        # 无 HTML 的手工快照保留逐项图元，便于独立测试和旧快照回放；
        # 真实捕获路径优先使用上面的源 HTML，缺失/隐藏样式不丢失。
        x = 0.0
        y = 0.0
        line_height = max(1.0, legend.line_height_px * self._px_to_mm)
        rows: list[tuple[list[QGraphicsTextItem], float]] = []
        row_items: list[QGraphicsTextItem] = []
        row_width = 0.0
        for entry in legend.entries:
            glyph = QGraphicsTextItem(clip)
            label = QGraphicsTextItem(clip)
            self._owned_graphics_items.extend((glyph, label))
            glyph.setFont(font)
            label.setFont(font)
            glyph.setPlainText("■" if entry.visible else "□")
            glyph.setDefaultTextColor(QColor(entry.color))
            glyph.setOpacity(1.0 if entry.visible else 0.5)
            label.setPlainText(entry.label)
            label.setDefaultTextColor(
                QColor(entry.color if entry.visible else "#FF808080")
            )
            glyph_width = glyph.boundingRect().width()
            label_width = label.boundingRect().width()
            entry_width = glyph_width + label_width + line_height
            if row_items and x + entry_width > width:
                rows.append((row_items, row_width))
                row_items = []
                x = 0.0
                y += line_height
                row_width = 0.0
            glyph.setPos(x, y)
            label.setPos(x + glyph_width, y)
            row_items.extend((glyph, label))
            x += entry_width
            row_width = max(0.0, x - line_height)
        if row_items:
            rows.append((row_items, row_width))
        offset_width = clip_width
        for row_items, row_width in rows:
            if legend.text_alignment == "center":
                offset = max(0.0, (offset_width - row_width) / 2.0)
            elif legend.text_alignment == "right":
                offset = max(0.0, offset_width - row_width)
            else:
                offset = 0.0
            for row_item in row_items:
                row_item.setPos(row_item.pos() + QPointF(offset, 0.0))

    @staticmethod
    def _legend_html(entries: tuple[LegendEntrySnapshot, ...]) -> str:
        parts: list[str] = []
        for entry in entries:
            label = html.escape(entry.label)
            color = html.escape(entry.color, quote=True)
            if entry.visible:
                parts.append(
                    f"<span style='color: {color}; font-weight: bold;'>■</span>"
                    f"&nbsp;<span style='color: {color};'>{label}</span>"
                )
            else:
                parts.append(
                    f"<span style='color: {color}; opacity: 0.5;'>□</span>"
                    f"&nbsp;<span style='color: gray;'>{label}</span>"
                )
        return " | ".join(parts)

    def _create_cursor(
        self, cursor: CursorSnapshot, item: pg.PlotItem, plot_id: str
    ) -> None:
        view = item.getViewBox()
        roles: dict[str, list[object]] = {
            "line": [],
            "label": [],
            "point": [],
            "leader": [],
            "x_label": [],
        }
        self.cursor_items[(plot_id, cursor.slot)] = roles
        z_values = {
            role: 30.0 + index * 0.1 for index, role in enumerate(cursor.layer_order)
        }

        def attach(child, role: str) -> None:
            # 这些图元的 boundingRect 依赖 ViewBox。先建立父子关系，再走
            # PlotItem.addItem，避免 Qt 兼容分支在未挂载时缓存空边界。
            child.setParentItem(view.childGroup)
            child.setZValue(z_values.get(role, 30.0))
            item.addItem(child, ignoreBounds=True)
            roles[role].append(child)
            return child

        line_spec = PenSnapshot(
            color=cursor.color,
            width_px=cursor.line_width,
            style=cursor.line_style,
            visible=cursor.line_style != "none",
            dash_pattern=cursor.dash_pattern,
            cap=cursor.line_cap,
            join=cursor.line_join,
            dash_offset=cursor.dash_offset,
        )
        line = pg.InfiniteLine(
            pos=cursor.x_value,
            angle=90.0,
            movable=False,
            pen=_data_pen(line_spec, coordinate_scale=self._line_px_to_mm),
        )
        attach(line, "line")
        self._track_pen(line, line_spec, lambda: line.pen)
        for label in cursor.labels:
            text = self._create_text_item(label.text, label.style)
            text.setPos(label.x_value, label.y_value)
            attach(text, "label")
        for point in cursor.points:
            point_brush = _brush(
                point.brush,
                gradient_scale=1.0 if not point.px_mode else self._px_to_mm,
            )
            point_item = pg.ScatterPlotItem(
                [point.x_value],
                [point.y_value],
                symbol=point.symbol,
                size=point.size_px,
                pxMode=point.px_mode,
                pen=_data_pen(point.pen, coordinate_scale=self._line_px_to_mm)
                if point.px_mode
                else _pen(
                    _scaled_pen(point.pen, self._line_width_factor),
                    coordinate_scale=1.0,
                ),
                brush=point_brush,
                useCache=False,
            )
            attach(point_item, "point")
            if point.px_mode:
                self._track_pen(
                    point_item,
                    point.pen,
                    lambda item=point_item: item.opts.get("pen"),
                    px_mode=True,
                )
                self._track_symbol(point_item, point.size_px, point_item.setSize)
                self._device_symbol_brushes.append(
                    (point_item, point.brush, point_item.setBrush)
                )
        for leader in cursor.leaders:
            leader_item = _SnapshotCurveItem(
                [point[0] for point in leader.points],
                [point[1] for point in leader.points],
                pen=_data_pen(leader.pen, coordinate_scale=self._line_px_to_mm),
                connect="finite",
            )
            attach(leader_item, "leader")
            self._track_pen(
                leader_item, leader.pen, lambda item=leader_item: item.opts.get("pen")
            )

    def _create_cursor_x_label(
        self,
        cursor: CursorSnapshot,
        item: pg.PlotItem,
        frame: PlotFrame,
    ) -> pg.TextItem | None:
        spec = cursor.x_label_item
        if spec is None:
            if not cursor.x_label:
                return
            view = item.getViewBox()
            point = view.mapViewToScene(QPointF(cursor.x_value, cursor.y_value))
            spec = CursorTextSnapshot(
                text=cursor.x_label,
                x_value=point.x(),
                y_value=point.y(),
                style=TextStyleSnapshot(
                    color="#FFFFFFFF",
                    fill=BrushSnapshot(color="#FF404040"),
                    border=PenSnapshot(color="#FF808080", width_px=1.0),
                    anchor=(0.5, 0.0),
                ),
            )
        text = self._create_text_item(spec.text, spec.style)
        if spec.space == "plot":
            # 与捕获侧同一定义（控件自身场景矩形），否则比例无法对应。
            plot_rect = item.sceneBoundingRect()
            text.setPos(
                plot_rect.left() + spec.x_value * plot_rect.width(),
                plot_rect.top() + spec.y_value * plot_rect.height(),
            )
        elif spec.space == "viewbox":
            # 标签锚定 ViewBox：字号倍率加宽轴带后，用成品 ViewBox 的实际
            # 几何还原，标签才继续与游标线共线并贴住轴底。
            view = item.getViewBox()
            view_rect = view.mapRectToScene(view.mapRectFromParent(view.geometry()))
            text.setPos(
                view_rect.left() + spec.x_value * view_rect.width(),
                view_rect.top() + spec.y_value * view_rect.height(),
            )
        else:
            text.setPos(spec.x_value, spec.y_value)
        x_label_rank = (
            cursor.layer_order.index("x_label")
            if "x_label" in cursor.layer_order
            else len(cursor.layer_order)
        )
        text.setZValue(30.0 + x_label_rank * 0.1)
        self.scene.addItem(text)
        self._overlay_items.append(text)
        return text

    def _create_text_item(
        self, text_value: str, style: TextStyleSnapshot
    ) -> pg.TextItem:
        text = _SnapshotTextItem(
            html=html.escape(text_value),
            color=QColor(style.color),
            fill=_brush(style.fill, gradient_scale=self._px_to_mm),
            border=_pen(style.border, coordinate_scale=self._px_to_mm),
            anchor=style.anchor,
        )
        self._owned_graphics_items.append(text)
        text.textItem.setDefaultTextColor(QColor(style.color))
        # 游标文字沿用源侧 96DPI 语义：文档按捕获 pt 排版，子项按 px→mm
        # 缩放，盒子与文字才落在正确的物理尺寸上（否则文档 px 被当作 mm）。
        font = QFont(style.font_family or QApplication.font().family())
        font.setPointSizeF(style.font_size_pt)
        text.setFont(font)
        text.textItem.setTransform(QTransform.fromScale(self._px_to_mm, self._px_to_mm))
        # 子项缩放后必须按新映射重算锚点，否则盒子停在旧锚点位置。
        text.updateTextPos()
        text._export_px_units = True
        text.setOpacity(style.opacity)
        text.setRotation(style.angle)
        margin = float(style.document_left_margin_px)
        document = text.textItem.document()
        frame_format = document.rootFrame().frameFormat()
        frame_format.setLeftMargin(margin)
        document.rootFrame().setFrameFormat(frame_format)
        return text

    def _create_region(self, region: RegionSnapshot) -> pg.LinearRegionItem:
        color = QColor(region.color)
        if color.alpha() == 255:
            color.setAlphaF(region.alpha)
        item = pg.LinearRegionItem(
            values=(region.x_min, region.x_max),
            orientation=pg.LinearRegionItem.Vertical,
            movable=False,
            brush=QBrush(color),
            pen=_data_pen(region.pen, coordinate_scale=self._line_px_to_mm),
        )
        for line in item.lines:
            line.setMovable(False)
            self._track_pen(line, region.pen, lambda item=line: item.pen)
        item.setZValue(1)
        return item

    def items(self, *args, **kwargs):
        _require_gui_thread("导出场景查询")
        return self.scene.items(*args, **kwargs)

    def render(self, *args, **kwargs) -> None:
        _require_gui_thread("导出场景绘制")
        self.scene.render(*args, **kwargs)

    def render_vector(self, *args, **kwargs) -> None:
        """矢量设备禁用符号图集，绘制后恢复源缓存语义并复核样式。"""

        cached_items = [
            item
            for item in self.scene.items()
            if isinstance(item, pg.ScatterPlotItem) and item.opts.get("useCache")
        ]
        for item in cached_items:
            item.opts["useCache"] = False
        try:
            self.scene.render(*args, **kwargs)
        finally:
            for item in cached_items:
                item.opts["useCache"] = True
        self.verify_style_parity()

    def _apply_xlinks(self) -> None:
        for plot in self.snapshot.plots:
            if not plot.x_linked or not plot.master_plot_id:
                continue
            if plot.master_plot_id == plot.plot_id:
                raise ValueError("XLink master 不能指向自身")
            master = self.plot_items.get(plot.master_plot_id)
            if master is None:
                raise ValueError("XLink master 不在当前快照中")
            self.plot_items[plot.plot_id].setXLink(master)
        for item in self.plot_items.values():
            item.getViewBox().updateMatrix()
        for plot in self.snapshot.plots:
            actual = self.plot_items[plot.plot_id].getViewBox().viewRange()
            frozen = self._view_ranges.get(plot.plot_id)
            expected = (
                (frozen[:2], frozen[2:])
                if frozen is not None
                else (plot.x_range, plot.y_range)
            )
            if any(
                not math.isclose(
                    float(value), float(target), rel_tol=1e-9, abs_tol=1e-12
                )
                for axis_actual, axis_expected in zip(actual, expected, strict=True)
                for value, target in zip(axis_actual, axis_expected, strict=True)
            ):
                raise ValueError(f"子图 {plot.plot_id}: XLink 重建后范围发生变化")
