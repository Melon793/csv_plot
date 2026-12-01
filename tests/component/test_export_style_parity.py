"""B4.5 样式闭合域、重建指纹与标题度量门。"""

from __future__ import annotations

import html
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import QApplication, QGraphicsBlurEffect

from src.core.export_math import MM_PER_INCH, POINTS_PER_INCH
from src.core.export_models import (
    AxisSnapshot,
    AxisStyleSnapshot,
    BackgroundMode,
    BrushSnapshot,
    CanvasPreset,
    CanvasSpec,
    CursorLabelSnapshot,
    CursorLeaderSnapshot,
    CursorPointSnapshot,
    CursorSnapshot,
    CursorTextSnapshot,
    CurveSnapshot,
    ExportAction,
    ExportScope,
    ExportSnapshot,
    LayoutSnapshot,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PenSnapshot,
    PlotFrame,
    PlotSnapshot,
    Size2D,
    SourceSignature,
    TextStyleSnapshot,
)
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene, physical_font
from src.ui.export.snapshot_service import SnapshotCaptureError, SnapshotService
from src.ui.export.style_parity import (
    StyleParityError,
    assert_style_equal,
    curve_style_from_snapshot,
    uses_custom_dash,
)
from src.ui.widgets.plot_container import PlotContainerWidget
from tests.fixtures.data_factory import make_timeseries
from tests.fixtures.waits import settle

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def source_container(plot_factory):
    x, y = make_timeseries(n=80)
    pw = plot_factory(pd.DataFrame({"speed": y}))
    assert pw.add_variable_to_plot("speed", x_values=x, y_values=y)
    container = PlotContainerWidget(pw)
    container.resize(800, 600)
    container._data_version = 7
    container.show()
    settle()
    yield container, pw, x, y
    container.close()
    settle()


def _canvas() -> CanvasSpec:
    return CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(120.0, 90.0),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 120.0, 90.0),
        background=BackgroundMode.TRANSPARENT,
    )


_PEN_STYLES = {
    "solid": Qt.PenStyle.SolidLine,
    "dash": Qt.PenStyle.DashLine,
    "dot": Qt.PenStyle.DotLine,
    "dash_dot": Qt.PenStyle.DashDotLine,
    "dash_dot_dot": Qt.PenStyle.DashDotDotLine,
    "custom": Qt.PenStyle.SolidLine,
    "none": Qt.PenStyle.NoPen,
}
_CAP_STYLES = {
    "flat": Qt.PenCapStyle.FlatCap,
    "square": Qt.PenCapStyle.SquareCap,
    "round": Qt.PenCapStyle.RoundCap,
}
_JOIN_STYLES = {
    "bevel": Qt.PenJoinStyle.BevelJoin,
    "miter": Qt.PenJoinStyle.MiterJoin,
    "round": Qt.PenJoinStyle.RoundJoin,
}


def _source_pen(spec: PenSnapshot, *, dpr: float = 1.0, cosmetic: bool = True) -> QPen:
    pen = QPen(QColor(spec.color), spec.width_px * dpr, _PEN_STYLES[spec.style])
    pen.setCosmetic(cosmetic)
    pen.setCapStyle(_CAP_STYLES[spec.cap])
    pen.setJoinStyle(_JOIN_STYLES[spec.join])
    pen.setDashOffset(spec.dash_offset)
    if spec.dash_pattern and uses_custom_dash(spec.style, spec.dash_pattern):
        pen.setDashPattern(list(spec.dash_pattern))
    return pen


def _source_brush(spec: BrushSnapshot) -> QBrush:
    if spec.style == "none" or QColor(spec.color).alpha() == 0:
        return QBrush(Qt.BrushStyle.NoBrush)
    return QBrush(QColor(spec.color))


def _curve_snapshot(
    curve: CurveSnapshot, *, x_inverted: bool, y_inverted: bool
) -> ExportSnapshot:
    hidden_axis = AxisStyleSnapshot(visible=False, show_label=False, show_values=False)
    axis = AxisSnapshot(
        show_grid=False,
        x_inverted=x_inverted,
        y_inverted=y_inverted,
        bottom=hidden_axis,
        left=hidden_axis,
        top=hidden_axis,
        right=hidden_axis,
    )
    plot = PlotSnapshot(
        plot_id="plot-demo",
        curves=(curve,),
        x_range=(0.0, 100.0),
        y_range=(40.0, 60.0),
        axis=axis,
        show_title=False,
        show_legend=False,
        show_cursors=False,
        plot_rect_normalized=(0.0, 0.0, 1.0, 1.0),
    )
    return ExportSnapshot(
        snapshot_id="snapshot-pixels",
        revision=1,
        data_version=0,
        scope=ExportScope.CURRENT_PLOT,
        plots=(plot,),
        layout=LayoutSnapshot(1, 1, (1.0,), ("plot-demo",), 800.0, 600.0),
        source_signature=SourceSignature(
            0,
            (curve.curve_id,),
            (("plot-demo", 0.0, 100.0, 40.0, 60.0),),
            (1, 1, (1.0,)),
            (800, 600),
        ),
    )


def _source_plot() -> tuple[pg.GraphicsScene, pg.PlotItem]:
    px_to_mm = MM_PER_INCH / 96.0
    width = 800.0 * px_to_mm
    height = 600.0 * px_to_mm
    scene = pg.GraphicsScene()
    scene.setSceneRect(QRectF(0.0, 0.0, width, height))
    plot = pg.PlotItem()
    scene.addItem(plot)
    plot.hideButtons()
    plot.layout.setContentsMargins(0.0, 0.0, 0.0, 0.0)
    plot.layout.setSpacing(0.0)
    for name in ("bottom", "left", "top", "right"):
        axis = plot.getAxis(name)
        axis.setVisible(False)
        axis.setWidth(0.0)
        axis.setHeight(0.0)
        axis.setStyle(showValues=False, tickLength=0)
        axis.showLabel(False)
    plot.setGeometry(QRectF(0.0, 0.0, width, height))
    return scene, plot


def _finish_source_plot(
    scene: pg.GraphicsScene,
    plot: pg.PlotItem,
    *,
    x_inverted: bool,
    y_inverted: bool,
    dpr: float,
    curve_state: tuple[pg.PlotDataItem, CurveSnapshot] | None = None,
) -> QImage:
    px_to_mm = MM_PER_INCH / 96.0
    width = 800.0 * px_to_mm
    height = 600.0 * px_to_mm
    plot.showGrid(x=False, y=False)
    plot.getViewBox().disableAutoRange()
    plot.getViewBox().invertX(x_inverted)
    plot.getViewBox().invertY(y_inverted)
    plot.setXRange(0.0, 100.0, padding=0.0)
    plot.setYRange(40.0, 60.0, padding=0.0)
    plot.layout.activate()
    plot.setGeometry(QRectF(0.0, 0.0, width, height))
    plot.getViewBox().updateMatrix()
    if curve_state is not None:
        curve_item, curve = curve_state
        curve_item.curve.setVisible(curve.curve_visible)
        curve_item.scatter.setVisible(curve.scatter_visible)
        curve_item.curve.setZValue(curve.curve_z_value)
        curve_item.scatter.setZValue(curve.scatter_z_value)
        curve_item.setVisible(curve.visible)
    image = QImage(
        int(800 * dpr),
        int(600 * dpr),
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.scale(dpr / px_to_mm, dpr / px_to_mm)
        scene.render(
            painter,
            QRectF(0.0, 0.0, width, height),
            QRectF(0.0, 0.0, width, height),
        )
    finally:
        painter.end()
        # Clear Qt-owned graphics items before Python drops the detached scene (Windows heap corruption).
        scene.clear()
    return image.convertToFormat(QImage.Format.Format_ARGB32)


def _render_source_curve(
    curve: CurveSnapshot,
    *,
    x_inverted: bool,
    y_inverted: bool,
    dpr: float,
) -> QImage:
    scene, plot = _source_plot()
    pen = _source_pen(
        PenSnapshot(
            color=curve.color,
            width_px=curve.line_width,
            style=curve.line_style,
            visible=curve.has_pen,
            dash_pattern=curve.dash_pattern,
            cap=curve.pen_cap,
            join=curve.pen_join,
            dash_offset=curve.dash_offset,
        ),
        dpr=dpr,
    )
    curve_item = pg.PlotDataItem(
        curve.x_data,
        curve.y_data,
        pen=pen if curve.has_pen else None,
        connect=curve.connect,
        stepMode=curve.step_mode,
        symbol=curve.symbol,
        symbolSize=curve.symbol_size * (dpr if curve.px_mode else 1.0),
        symbolPen=_source_pen(
            curve.symbol_pen,
            dpr=dpr if curve.px_mode else 1.0,
            cosmetic=curve.px_mode,
        ),
        symbolBrush=_source_brush(curve.symbol_brush),
        pxMode=curve.px_mode,
        useCache=curve.scatter_use_cache,
    )
    curve_item.setZValue(curve.z_value)
    curve_item.curve.setZValue(curve.curve_z_value)
    curve_item.scatter.setZValue(curve.scatter_z_value)
    plot.addItem(curve_item)
    curve_item.curve.setVisible(curve.curve_visible)
    curve_item.scatter.setVisible(curve.scatter_visible)
    curve_item.setVisible(curve.visible)
    return _finish_source_plot(
        scene,
        plot,
        x_inverted=x_inverted,
        y_inverted=y_inverted,
        dpr=dpr,
        curve_state=(curve_item, curve),
    )


def _render_snapshot(
    snapshot: ExportSnapshot, include_elements: frozenset[str], dpr: float
) -> QImage:
    px_to_mm = MM_PER_INCH / 96.0
    canvas = CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(800.0 * px_to_mm, 600.0 * px_to_mm),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 800.0 * px_to_mm, 600.0 * px_to_mm),
        background=BackgroundMode.TRANSPARENT,
    )
    scene = SnapshotScene(snapshot, canvas, include_elements=include_elements)
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=96.0,
        include_elements=include_elements,
    )
    image = QImage(
        int(800 * dpr),
        int(600 * dpr),
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        CanvasPainter(scene, canvas, output).paint(painter, 1.0 / px_to_mm * dpr)
    finally:
        painter.end()
    return image.convertToFormat(QImage.Format.Format_ARGB32)


def _render_snapshot_curve(
    curve: CurveSnapshot,
    *,
    x_inverted: bool,
    y_inverted: bool,
    dpr: float,
) -> QImage:
    snapshot = _curve_snapshot(curve, x_inverted=x_inverted, y_inverted=y_inverted)
    return _render_snapshot(snapshot, frozenset({"curves"}), dpr)


class _SourceTextItem(pg.TextItem):
    """测源模型里的标签。

    真实源视图是 px 场景，pg.TextItem 用 sceneTransform 重置画笔画盒等价于
    当前变换；本模型的场景单位是 mm，这里按当前变换补画盒以保持同一物理
    语义，避免把"mm 当像素"的绘制缺陷带进参照。
    """

    def paint(self, painter, *args) -> None:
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
            pg.TextItem.paint(self, painter, *args)
        finally:
            self.fill, self.border = fill, border


def _source_text(value: str, style, dpr: float) -> pg.TextItem:
    text = _SourceTextItem(
        html=html.escape(value),
        color=QColor(style.color),
        fill=_source_brush(style.fill),
        border=_source_pen(style.border, dpr=MM_PER_INCH / 96.0, cosmetic=False),
        anchor=style.anchor,
    )
    text.textItem.setDefaultTextColor(QColor(style.color))
    # 源侧标签是 96DPI 像素语义：字号与文档边距按 px 布局，再按 px→mm
    # 缩放到 mm 场景；物理尺寸与真实视图中 8.25pt 标签一致。
    font = QFont(style.font_family or QApplication.font().family())
    font.setPointSizeF(style.font_size_pt)
    text.setFont(font)
    text.textItem.setTransform(QTransform.fromScale(MM_PER_INCH / 96.0, MM_PER_INCH / 96.0))
    text.updateTextPos()
    text.setOpacity(style.opacity)
    text.setRotation(style.angle)
    margin = style.document_left_margin_px
    document = text.textItem.document()
    frame_format = document.rootFrame().frameFormat()
    frame_format.setLeftMargin(margin)
    document.rootFrame().setFrameFormat(frame_format)
    return text


def _render_source_cursors(
    cursors: tuple[CursorSnapshot, ...], *, dpr: float
) -> QImage:
    scene, plot = _source_plot()
    view = plot.getViewBox()
    px_to_mm = MM_PER_INCH / 96.0
    owned = []
    for cursor in cursors:
        ranks = {
            role: 30.0 + index * 0.1 for index, role in enumerate(cursor.layer_order)
        }

        def attach(child, role: str):
            owned.append(child)
            child.setParentItem(view.childGroup)
            child.setZValue(ranks.get(role, 30.0))
            plot.addItem(child, ignoreBounds=True)

        line_spec = PenSnapshot(
            color=cursor.color,
            width_px=cursor.line_width,
            style=cursor.line_style,
            dash_pattern=cursor.dash_pattern,
            cap=cursor.line_cap,
            join=cursor.line_join,
            dash_offset=cursor.dash_offset,
        )
        attach(
            pg.InfiniteLine(
                pos=cursor.x_value,
                angle=90.0,
                movable=False,
                pen=_source_pen(line_spec, dpr=dpr),
            ),
            "line",
        )
        for label in cursor.labels:
            text = _source_text(label.text, label.style, dpr)
            text.setPos(label.x_value, label.y_value)
            attach(text, "label")
        for point in cursor.points:
            attach(
                pg.ScatterPlotItem(
                    [point.x_value],
                    [point.y_value],
                    symbol=point.symbol,
                    size=point.size_px * (dpr if point.px_mode else 1.0),
                    pxMode=point.px_mode,
                    pen=_source_pen(
                        point.pen,
                        dpr=dpr if point.px_mode else 1.0,
                        cosmetic=point.px_mode,
                    ),
                    brush=_source_brush(point.brush),
                    useCache=False,
                ),
                "point",
            )
        for leader in cursor.leaders:
            attach(
                pg.PlotCurveItem(
                    [point[0] for point in leader.points],
                    [point[1] for point in leader.points],
                    pen=_source_pen(leader.pen, dpr=dpr),
                    connect="finite",
                ),
                "leader",
            )
        if cursor.x_label_item is not None:
            spec = cursor.x_label_item
            text = _source_text(spec.text, spec.style, dpr)
            if spec.space == "plot":
                text.setPos(
                    spec.x_value * 800.0 * px_to_mm,
                    spec.y_value * 600.0 * px_to_mm,
                )
            else:
                text.setPos(spec.x_value, spec.y_value)
            text.setZValue(ranks.get("x_label", 30.0))
            owned.append(text)
            scene.addItem(text)
    return _finish_source_plot(
        scene,
        plot,
        x_inverted=False,
        y_inverted=False,
        dpr=dpr,
    )


def _assert_same_pixels(
    expected: QImage, actual: QImage, *, max_diff_pixels: int = 0
) -> None:
    assert expected.size() == actual.size()
    expected_bytes = bytes(expected.bits())
    actual_bytes = bytes(actual.bits())
    if expected_bytes == actual_bytes:
        return
    expected_pixels = np.frombuffer(expected_bytes, dtype=np.uint8).reshape(
        expected.height(), expected.width(), 4
    )
    actual_pixels = np.frombuffer(actual_bytes, dtype=np.uint8).reshape(
        actual.height(), actual.width(), 4
    )
    mismatch = np.any(expected_pixels != actual_pixels, axis=2)
    ys, xs = np.nonzero(mismatch)
    alpha_expected = expected_pixels[..., 3] > 0
    alpha_actual = actual_pixels[..., 3] > 0
    alpha_mismatch = np.count_nonzero(alpha_expected != alpha_actual)
    if alpha_mismatch == 0 and mismatch.sum() <= max_diff_pixels:
        return
    raise AssertionError(
        f"像素不一致: {mismatch.sum()} 个 RGBA 像素, "
        f"{alpha_mismatch} 个可见性像素, "
        f"差异边界=({xs.min()},{ys.min()})..({xs.max()},{ys.max()})"
    )


@pytest.mark.parametrize(
    ("case", "x_inverted", "y_inverted", "dpr"),
    [
        pytest.param(
            {
                "color": "#80123456",
                "line_width": 2.5,
                "line_style": "custom",
                "dash_pattern": (1.0, 2.0, 3.0, 4.0),
                "dash_offset": 0.75,
                "pen_cap": "round",
                "pen_join": "miter",
                "symbol": "s",
                "symbol_size": 7.0,
                "symbol_pen": PenSnapshot(
                    color="#FF102030", width_px=1.25, cap="round", join="round"
                ),
                "symbol_brush": BrushSnapshot(color="#80F0A020"),
            },
            False,
            False,
            1.0,
            id="custom-dash-symbol",
        ),
        pytest.param(
            {"line_style": "dash", "dash_pattern": (4.0, 2.0)},
            False,
            False,
            1.0,
            id="named-dash",
        ),
        pytest.param(
            {
                "line_width": 1.75,
                "step_mode": "right",
                "symbol": "t",
                "symbol_size": 6.0,
                "symbol_brush": BrushSnapshot(color="#FF1658DB"),
            },
            False,
            False,
            1.0,
            id="step-px-mode",
        ),
        pytest.param(
            {
                "symbol": "d",
                "symbol_size": 0.8,
                "px_mode": False,
                "symbol_pen": PenSnapshot(color="#FF008060", width_px=0.4),
                "symbol_brush": BrushSnapshot(color="#FFFFC857"),
            },
            False,
            False,
            1.0,
            id="data-space-symbol",
        ),
        pytest.param(
            {"color": "#FF7B1FA2", "line_width": 3.0, "symbol": "o"},
            True,
            True,
            1.0,
            id="inverted-axes",
        ),
        pytest.param(
            {
                "line_style": "dot",
                "dash_pattern": (1.0, 2.0),
                "line_width": 2.0,
                "symbol": "s",
                "symbol_size": 8.0,
                "symbol_brush": BrushSnapshot(color="#FFFFB300"),
            },
            False,
            False,
            2.0,
            id="dpr2",
        ),
        pytest.param(
            {
                "has_pen": False,
                "symbol": "o",
                "symbol_size": 7.0,
                "symbol_pen": PenSnapshot(color="#FF000000"),
                "symbol_brush": BrushSnapshot(color="#FF00ACC1"),
            },
            False,
            False,
            1.0,
            id="symbol-without-pen",
        ),
        pytest.param(
            {
                "line_width": 3.0,
                "symbol": "o",
                "symbol_size": 12.0,
                "scatter_z_value": -1.0,
                "symbol_brush": BrushSnapshot(color="#FFFFB300"),
            },
            False,
            False,
            1.0,
            id="scatter-below-curve",
        ),
        pytest.param(
            {
                "symbol": "o",
                "symbol_size": 8.0,
                "scatter_use_cache": False,
                "symbol_brush": BrushSnapshot(color="#FFFFB300"),
            },
            False,
            False,
            2.0,
            id="scatter-cache-disabled",
        ),
        pytest.param(
            {"scatter_visible": False, "symbol": "o", "symbol_size": 12.0},
            False,
            False,
            1.0,
            id="scatter-independently-hidden",
        ),
        pytest.param(
            {
                "curve_visible": False,
                "symbol": "o",
                "symbol_size": 9.0,
                "scatter_z_value": 2.0,
                "symbol_brush": BrushSnapshot(color="#FF008060"),
            },
            False,
            False,
            2.0,
            id="curve-independently-hidden",
        ),
    ],
)
def test_isolated_curve_pixels_match_source_one_to_one(
    case, x_inverted, y_inverted, dpr
) -> None:
    x, y = make_timeseries(n=80)
    curve = replace(CurveSnapshot("curve-pixels", "speed", x, y), **case)

    expected = _render_source_curve(
        curve,
        x_inverted=x_inverted,
        y_inverted=y_inverted,
        dpr=dpr,
    )
    actual = _render_snapshot_curve(
        curve,
        x_inverted=x_inverted,
        y_inverted=y_inverted,
        dpr=dpr,
    )

    assert np.any(np.frombuffer(bytes(expected.bits()), dtype=np.uint8) != 0)
    _assert_same_pixels(expected, actual)


@pytest.mark.parametrize(
    ("data_space_point", "dpr"), [(False, 1.0), (False, 2.0), (True, 1.0)]
)
def test_isolated_cursor_pixels_match_source_one_to_one(data_space_point, dpr) -> None:
    x, y = make_timeseries(n=80)
    label_style = TextStyleSnapshot(
        font_size_pt=9.0,
        color="#FF102030",
        fill=BrushSnapshot(color="#80F0A020"),
        border=PenSnapshot(color="#FF204060", width_px=1.0, cap="round"),
        anchor=(0.0, 0.5),
        document_left_margin_px=1.0,
    )
    x_style = TextStyleSnapshot(
        font_size_pt=8.0,
        color="#FFFFFFFF",
        fill=BrushSnapshot(color="#FF404040"),
        border=PenSnapshot(color="#FF808080", width_px=1.0),
        anchor=(0.5, 0.0),
    )
    cursors = (
        CursorSnapshot(
            "cursor-a",
            35.0,
            line_style="none",
            labels=(
                CursorLabelSnapshot(
                    "plot-demo::speed", "A 50.0", 35.8, 52.0, style=label_style
                ),
            ),
            x_label_item=CursorTextSnapshot("35.0", 0.35, 0.94, style=x_style),
            points=(
                CursorPointSnapshot(
                    "plot-demo::speed",
                    35.0,
                    50.0,
                    symbol="s",
                    size_px=8.0,
                    pen=PenSnapshot(color="#FFC62828", width_px=1.5),
                    brush=BrushSnapshot(color="#FFFFB300"),
                ),
            ),
            leaders=(
                CursorLeaderSnapshot(
                    "plot-demo::speed",
                    ((35.0, 50.0), (35.8, 51.4)),
                    pen=PenSnapshot(color="#FFC62828", width_px=1.0, style="dot"),
                ),
            ),
        ),
        CursorSnapshot(
            "cursor-b",
            62.0,
            color="#FF7B1FA2",
            line_width=1.75,
            line_style="custom",
            dash_pattern=(2.0, 1.0, 3.0, 1.0),
            dash_offset=0.5,
            line_cap="round",
            layer_order=("label", "leader", "point", "line", "x_label"),
            labels=(
                CursorLabelSnapshot(
                    "plot-demo::speed", "B 47.5", 40.0, 48.0, style=label_style
                ),
            ),
            x_label_item=CursorTextSnapshot("62.0", 0.62, 0.94, style=x_style),
            points=(
                CursorPointSnapshot(
                    "plot-demo::speed",
                    62.0,
                    47.5,
                    symbol="d",
                    size_px=0.8 if data_space_point else 7.0,
                    px_mode=not data_space_point,
                    pen=PenSnapshot(color="#FF008060", width_px=0.4),
                    brush=BrushSnapshot(color="#FFFFC857"),
                ),
            ),
            leaders=(
                CursorLeaderSnapshot(
                    "plot-demo::speed",
                    ((62.0, 47.5), (55.0, 46.0), (40.0, 47.4)),
                    pen=PenSnapshot(color="#FF7B1FA2", width_px=1.0),
                ),
            ),
        ),
    )
    curve = CurveSnapshot("plot-demo::speed", "speed", x, y)
    base = _curve_snapshot(curve, x_inverted=False, y_inverted=False)
    snapshot = replace(
        base,
        plots=(replace(base.plots[0], cursors=cursors, show_cursors=True),),
    )

    expected = _render_source_cursors(cursors, dpr=dpr)
    actual = _render_snapshot(snapshot, frozenset({"cursors"}), dpr)

    assert np.any(np.frombuffer(bytes(expected.bits()), dtype=np.uint8) != 0)
    # 标签盒边缘在 2x 下存在不足 100 px 的抗锯齿相位差；可见性必须完全一致。
    _assert_same_pixels(expected, actual, max_diff_pixels=200)


def test_capture_and_rebuild_preserve_pen_cap_join_and_dash_offset(
    source_container,
) -> None:
    container, pw, x, y = source_container
    pen = QPen(QColor(18, 52, 86, 180), 2.5, Qt.PenStyle.DashDotLine)
    pen.setCosmetic(True)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    pen.setDashOffset(1.25)
    pen.setDashPattern([1.0, 2.0, 3.0, 4.0])
    pw.curves["speed"].curve.setData(x, y, pen=pen, symbol="s", symbolSize=7)
    settle()

    snapshot = SnapshotService.capture_single(container)
    curve = snapshot.plots[0].curves[0]
    assert curve.pen_cap == "round"
    assert curve.pen_join == "miter"
    assert curve.dash_offset == 1.25
    assert curve.z_value == pw.curves["speed"].curve.zValue()

    scene = SnapshotScene(snapshot, _canvas())
    scene.verify_style_parity()
    rebuilt = scene.curve_items[curve.curve_id].curve
    assert rebuilt.opts["pen"].capStyle() == Qt.PenCapStyle.RoundCap
    assert rebuilt.opts["pen"].joinStyle() == Qt.PenJoinStyle.MiterJoin
    assert rebuilt.opts["pen"].dashOffset() == 1.25


def test_captured_style_survives_repeated_dpr2_device_roundtrip(
    source_container,
) -> None:
    container, pw, x, y = source_container
    pen = QPen(QColor("#FF123456"), 2.5, Qt.PenStyle.CustomDashLine)
    pen.setCosmetic(True)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setDashPattern([2.0, 1.0, 3.0, 1.0])
    pen.setDashOffset(0.75)
    pw.curves["speed"].curve.setData(
        x, y, pen=pen, symbol="s", symbolSize=8.0, useCache=True
    )
    settle()
    snapshot = SnapshotService.capture_single(container)
    scene = SnapshotScene(snapshot, _canvas(), include_elements=frozenset({"curves"}))
    output = OutputSpec(
        OutputFormat.PNG,
        ExportAction.FILE,
        dpi=192.0,
        include_elements=frozenset({"curves"}),
    )

    def render() -> QImage:
        image = QImage(1600, 1200, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        try:
            CanvasPainter(scene, _canvas(), output).paint(
                painter, 2.0 / (MM_PER_INCH / 96.0)
            )
        finally:
            painter.end()
        return image.convertToFormat(QImage.Format.Format_ARGB32)

    scale = 2.0 / (MM_PER_INCH / 96.0)
    scene.prepare_preview_device(QTransform(), scale, pixel_dpr=2.0)
    scene.prepare_device(scale)
    first = render()
    scene.prepare_device(scale)
    second = render()
    scene.prepare_preview_device(QTransform(), scale, pixel_dpr=2.0)

    assert np.any(np.frombuffer(bytes(first.bits()), dtype=np.uint8) != 0)
    _assert_same_pixels(first, second)


def test_capture_rejects_per_point_scatter_styles(source_container) -> None:
    container, pw, x, y = source_container
    pw.curves["speed"].curve.setData(
        x,
        y,
        symbol=["o", "s"] * (len(x) // 2),
        symbolSize=[5.0, 7.0] * (len(x) // 2),
        symbolPen=[pg.mkPen("r"), pg.mkPen("b")] * (len(x) // 2),
        symbolBrush=[pg.mkBrush("r"), pg.mkBrush("b")] * (len(x) // 2),
    )
    settle()

    with pytest.raises(SnapshotCaptureError, match="逐点"):
        SnapshotService.capture_single(container)


def test_capture_rejects_custom_parent_and_scatter_subclasses(source_container) -> None:
    container, pw, _x, _y = source_container

    class CustomDataItem(pg.PlotDataItem):
        pass

    class CustomScatterItem(pg.ScatterPlotItem):
        pass

    original = pw.curves["speed"].curve
    custom_parent = CustomDataItem()
    custom_parent.setData(*original.getData())
    custom_parent.setParentItem(original.parentItem())
    pw.curves["speed"].curve = custom_parent
    with pytest.raises(SnapshotCaptureError, match="自定义数据项"):
        SnapshotService.capture_single(container)
    pw.curves["speed"].curve = original

    custom_scatter = CustomScatterItem()
    custom_scatter.setParentItem(original)
    custom_scatter.setData(*original.scatter.getData())
    original.scatter = custom_scatter
    with pytest.raises(SnapshotCaptureError, match="自定义散点"):
        SnapshotService.capture_single(container)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("shadow_pen", "阴影"),
        ("fill_level", "填充"),
        ("fill_outline", "填充"),
        ("fill_brush", "填充"),
        ("composition", "合成"),
        ("opacity", "透明度"),
        ("parent_opacity", "父项透明度"),
        ("antialias", "抗锯齿"),
        ("segmented", "分段"),
        ("export_opts", "导出专用"),
        ("empty_export_opts", "导出专用"),
        ("zero_width_pen", "零宽"),
        ("zero_width_symbol_pen", "零宽"),
        ("non_cosmetic_pen", "非 cosmetic"),
        ("center_step", "stepMode"),
        ("array_connect", "connect"),
        ("unknown_brush", "填充"),
        ("gradient_pen", "渐变或纹理"),
        ("textured_pen", "渐变或纹理"),
        ("gradient_symbol_pen", "渐变或纹理"),
        ("unknown_symbol", "symbol"),
        ("curve_transform", "变换"),
        ("parent_transform", "变换"),
        ("graphics_effect", "效果"),
    ],
)
def test_capture_rejects_out_of_domain_curve_styles(
    source_container, field: str, message: str
) -> None:
    container, pw, _x, _y = source_container
    item = pw.curves["speed"].curve
    curve_opts = item.curve.opts
    scatter_opts = item.scatter.opts
    if field == "shadow_pen":
        curve_opts["shadowPen"] = pg.mkPen("r")
    elif field == "fill_level":
        curve_opts["fillLevel"] = 0.0
    elif field == "fill_outline":
        curve_opts["fillOutline"] = True
    elif field == "fill_brush":
        curve_opts["brush"] = pg.mkBrush("r")
    elif field == "composition":
        curve_opts["compositionMode"] = (
            QPainter.CompositionMode.CompositionMode_Multiply
        )
    elif field == "opacity":
        item.curve.setOpacity(0.5)
    elif field == "parent_opacity":
        item.setOpacity(0.5)
    elif field == "antialias":
        curve_opts["antialias"] = not pg.getConfigOption("antialias")
    elif field == "segmented":
        curve_opts["segmentedLineMode"] = not pg.getConfigOption("segmentedLineMode")
    elif field == "export_opts":
        item.curve._exportOpts = {"pen": pg.mkPen("r")}
    elif field == "empty_export_opts":
        item.curve._exportOpts = {}
    elif field == "zero_width_pen":
        pen = QPen(curve_opts["pen"])
        pen.setWidthF(0.0)
        curve_opts["pen"] = pen
    elif field == "zero_width_symbol_pen":
        pen = QPen(scatter_opts["pen"])
        pen.setWidthF(0.0)
        scatter_opts["pen"] = pen
    elif field == "non_cosmetic_pen":
        pen = QPen(curve_opts["pen"])
        pen.setCosmetic(False)
        curve_opts["pen"] = pen
    elif field == "center_step":
        curve_opts["stepMode"] = "center"
    elif field == "array_connect":
        curve_opts["connect"] = np.ones(len(_x), dtype=bool)
    elif field == "gradient_pen":
        gradient = QLinearGradient(QPointF(0, 0), QPointF(10, 10))
        gradient.setColorAt(0.0, QColor("red"))
        gradient.setColorAt(1.0, QColor("blue"))
        pen = QPen(gradient, 2.0)
        pen.setCosmetic(True)
        curve_opts["pen"] = pen
    elif field == "textured_pen":
        pen = QPen(curve_opts["pen"])
        brush = QBrush(QColor("red"))
        brush.setStyle(Qt.BrushStyle.Dense1Pattern)
        pen.setBrush(brush)
        curve_opts["pen"] = pen
    elif field == "gradient_symbol_pen":
        gradient = QLinearGradient(QPointF(0, 0), QPointF(10, 10))
        gradient.setColorAt(0.0, QColor("red"))
        gradient.setColorAt(1.0, QColor("blue"))
        pen = QPen(gradient, 1.0)
        pen.setCosmetic(True)
        scatter_opts["pen"] = pen
    elif field == "unknown_symbol":
        scatter_opts["symbol"] = "not-a-built-in-symbol"
    elif field == "curve_transform":
        item.curve.setTransform(QTransform().scale(0.5, 0.5))
    elif field == "parent_transform":
        item.setTransform(QTransform().scale(0.5, 0.5))
    elif field == "graphics_effect":
        item.curve.setGraphicsEffect(QGraphicsBlurEffect())
    else:
        brush = QBrush(QColor("#FF102030"))
        brush.setStyle(Qt.BrushStyle.Dense1Pattern)
        scatter_opts["brush"] = brush

    with pytest.raises(SnapshotCaptureError, match=message):
        SnapshotService.capture_single(container)


def test_capture_uses_actual_child_connect_with_nonfinite_gap(source_container) -> None:
    container, pw, x, y = source_container
    y = y.copy()
    y[10] = np.nan
    item = pw.curves["speed"].curve
    item.setData(x, y, connect="all")
    item.curve.setData(x, y, connect="finite", skipFiniteCheck=False)
    settle()

    snapshot = SnapshotService.capture_single(container)

    assert item.opts["connect"] == "all"
    assert item.curve.opts["connect"] == "finite"
    assert snapshot.plots[0].curves[0].connect == "finite"


def test_capture_preserves_independent_child_visibility_and_z(source_container) -> None:
    container, pw, _x, _y = source_container
    item = pw.curves["speed"].curve
    item.setData(item.getData()[0], item.getData()[1], symbol="o")
    settle()
    item.curve.setVisible(False)
    item.scatter.setVisible(True)
    item.curve.setZValue(3.5)
    item.scatter.setZValue(-2.25)
    item.scatter.opts["useCache"] = False

    snapshot = SnapshotService.capture_single(container)
    curve = snapshot.plots[0].curves[0]
    assert curve.curve_visible is False
    assert curve.scatter_visible is True
    assert curve.visible is True
    assert curve.curve_z_value == 3.5
    assert curve.scatter_z_value == -2.25
    assert curve.scatter_use_cache is False

    scene = SnapshotScene(snapshot, _canvas())
    rebuilt = scene.curve_items[curve.curve_id]
    assert rebuilt.curve.isVisible() is False
    assert rebuilt.scatter.isVisible() is True
    assert rebuilt.curve.zValue() == 3.5
    assert rebuilt.scatter.zValue() == -2.25
    assert rebuilt.scatter.opts["useCache"] is False
    scene.verify_style_parity()


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("size", "逐点.*Size"),
        ("symbol", "逐点.*symbol"),
        ("pen", "逐点.*Pen"),
        ("brush", "逐点.*Brush"),
        ("visible", "逐点.*visible"),
    ],
)
def test_capture_rejects_per_point_scatter_data(
    source_container, field: str, message: str
) -> None:
    container, pw, x, y = source_container
    item = pw.curves["speed"].curve
    item.scatter.setData(x, y)
    if field == "visible":
        item.scatter.data["visible"] = False
    else:
        item.scatter.setData(
            x,
            y,
            **{
                field: {
                    "size": [5.0] * len(x),
                    "symbol": ["o"] * len(x),
                    "pen": [pg.mkPen("r")] * len(x),
                    "brush": [pg.mkBrush("r")] * len(x),
                }[field]
            },
        )
    with pytest.raises(SnapshotCaptureError, match=message):
        SnapshotService.capture_single(container)


def test_capture_rejects_custom_curve_subclass(source_container) -> None:
    container, pw, _x, _y = source_container
    item = pw.curves["speed"].curve

    class CustomCurveItem(pg.PlotCurveItem):
        pass

    custom = CustomCurveItem()
    custom.setParentItem(item)
    custom.setData(*item.getData(), pen=item.curve.opts["pen"])
    item.curve = custom
    settle()

    with pytest.raises(SnapshotCaptureError, match="自定义.*曲线|曲线.*自定义"):
        SnapshotService.capture_single(container)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("color", "#FF010203"),
        ("line_width", 4.0),
        ("line_style", "dot"),
        ("dash_pattern", (2.0, 2.0)),
        ("pen_cap", "square"),
        ("pen_join", "round"),
        ("dash_offset", 2.0),
        ("symbol", "o"),
        ("symbol_size", 9.0),
        ("px_mode", False),
        ("use_cache", False),
        ("step_mode", "right"),
        ("connect", "finite"),
        ("z_value", 9.0),
        ("curve_visible", False),
        ("scatter_visible", False),
        ("curve_z_value", 9.0),
        ("scatter_z_value", 9.0),
        ("curve_transform", "变换"),
        ("parent_transform", "变换"),
        ("graphics_effect", "效果"),
        ("empty_export_opts", "导出专用"),
    ],
)
def test_verify_rejects_tampered_rebuilt_curve_style(
    source_container, field, value
) -> None:
    container, _pw, _x, _y = source_container
    snapshot = SnapshotService.capture_single(container)
    curve = snapshot.plots[0].curves[0]
    scene = SnapshotScene(snapshot, _canvas())
    item = scene.curve_items[curve.curve_id]
    if field in {
        "color",
        "line_width",
        "line_style",
        "dash_pattern",
        "pen_cap",
        "pen_join",
        "dash_offset",
    }:
        pen = QPen(item.curve.opts["pen"])
        if field == "color":
            pen.setColor(QColor(value))
        elif field == "line_width":
            pen.setWidthF(value)
        elif field == "line_style":
            pen.setStyle(Qt.PenStyle.DotLine)
        elif field == "dash_pattern":
            pen.setDashPattern(list(value))
        elif field == "pen_cap":
            pen.setCapStyle(
                Qt.PenCapStyle.FlatCap
                if curve.pen_cap == "square"
                else Qt.PenCapStyle.SquareCap
            )
        elif field == "pen_join":
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        else:
            pen.setDashOffset(value)
        item.curve.setPen(pen)
    elif field == "symbol":
        item.scatter.setSymbol("s" if curve.symbol == "o" else "o")
    elif field == "symbol_size":
        item.scatter.setSize(curve.symbol_size + 2.0)
    elif field == "px_mode":
        item.scatter.setPxMode(not curve.px_mode)
    elif field == "use_cache":
        item.scatter.opts["useCache"] = not curve.scatter_use_cache
    elif field == "step_mode":
        item.curve.opts["stepMode"] = value
    elif field == "connect":
        item.curve.opts["connect"] = value
    elif field == "curve_visible":
        item.curve.setVisible(value)
    elif field == "scatter_visible":
        item.scatter.setVisible(value)
    elif field == "curve_z_value":
        item.curve.setZValue(value)
    elif field == "scatter_z_value":
        item.scatter.setZValue(value)
    elif field == "curve_transform":
        item.curve.setTransform(QTransform().scale(0.5, 0.5))
    elif field == "parent_transform":
        item.setTransform(QTransform().scale(0.5, 0.5))
    elif field == "graphics_effect":
        item.scatter.setGraphicsEffect(QGraphicsBlurEffect())
    elif field == "empty_export_opts":
        item.scatter._exportOpts = {}
    else:
        item.setZValue(curve.z_value + 1.0)

    error_field = {
        "pen_join": "join",
        "pen_cap": "cap",
        "dash_pattern": "dash_pattern|line_style",
        "dash_offset": "dash_offset|line_style",
        "curve_visible": "curve_visible|pen",
        "scatter_visible": "scatter_visible|symbol",
        "px_mode": "px_mode|坐标空间",
        "curve_transform": "变换",
        "parent_transform": "变换",
        "graphics_effect": "效果",
        "empty_export_opts": "导出专用",
    }.get(field, field)
    with pytest.raises(StyleParityError, match=error_field):
        scene.verify_style_parity()


def test_style_comparison_rejects_missing_field(source_container) -> None:
    container, _pw, _x, _y = source_container
    curve = SnapshotService.capture_single(container).plots[0].curves[0]
    expected = curve_style_from_snapshot(curve)
    actual = deepcopy(expected)
    del actual["pen"]["cap"]

    with pytest.raises(StyleParityError, match="cap.*缺失|缺失.*cap"):
        assert_style_equal(expected, actual, "曲线 speed")


def test_title_row_contains_real_font_ink_without_clipping() -> None:
    x, y = make_timeseries(n=20)
    curve = CurveSnapshot("curve-demo", "speed", x, y)
    from src.core.export_models import (
        ExportScope,
        ExportSnapshot,
        LayoutSnapshot,
        PlotSnapshot,
        SourceSignature,
    )

    snapshot = ExportSnapshot(
        snapshot_id="snapshot-title",
        revision=1,
        data_version=0,
        scope=ExportScope.CURRENT_PLOT,
        plots=(
            PlotSnapshot(
                plot_id="plot-demo",
                curves=(curve,),
                x_range=(0.0, 100.0),
                y_range=(40.0, 60.0),
                title="真实字体度量标题",
                title_font_size_pt=11.0,
                plot_rect_normalized=(0.0, 0.0, 1.0, 1.0),
            ),
        ),
        layout=LayoutSnapshot(1, 1, (1.0,), ("plot-demo",), 800.0, 600.0),
        source_signature=SourceSignature(
            0,
            ("curve-demo",),
            (("plot-demo", 0.0, 100.0, 40.0, 60.0),),
            (1, 1, (1.0,)),
            (800, 600),
        ),
    )
    scene = SnapshotScene(snapshot, _canvas())
    plot_item = next(iter(scene.plot_items.values()))
    title = plot_item.titleLabel
    font = physical_font(11.0)
    metrics_height = QFontMetricsF(font).height()
    row_height = title.height()

    assert row_height >= metrics_height
    assert title.item.boundingRect().height() <= row_height + 1e-6
    assert title.item.boundingRect().top() >= -1e-6
    assert title.item.boundingRect().bottom() <= row_height + 1e-6
    assert title.item.boundingRect().height() > 11.0 * MM_PER_INCH / POINTS_PER_INCH
