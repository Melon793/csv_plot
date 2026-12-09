"""线宽三档：档位只改描边宽度，不动字号；闭合校验与预览仍然成立。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from PySide6.QtGui import QTransform

from src.core.export_models import (
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    LengthUnit,
    PlotFrame,
    Size2D,
    quantize_line_width_scale,
)
from src.ui.export.snapshot_scene import SnapshotScene
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


def _canvas(
    width_mm: float,
    *,
    height_mm: float | None = None,
    text_scale: float = 1.0,
    line_width_scale: float = 1.0,
    scale_styles: bool = True,
) -> CanvasSpec:
    height = width_mm * 0.75 if height_mm is None else height_mm
    return CanvasSpec(
        size=Size2D(width_mm, height),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, width_mm, height),
        layout_mode=CanvasLayoutMode.CONTAIN,
        scale_styles=scale_styles,
        text_scale=text_scale,
        line_width_scale=line_width_scale,
    )


@pytest.fixture()
def demo_snapshot():
    return make_export_snapshot(source_width_px=800.0, source_height_px=600.0)


def _stroke_width(scene, snapshot) -> float:
    curve = snapshot.plots[0].curves[0]
    item = scene.curve_items[curve.curve_id]
    return float(item.curve.opts.get("pen").widthF())


def _tick_font_size(scene, snapshot) -> float:
    plot_id = snapshot.plots[0].plot_id
    return float(
        scene.plot_items[plot_id].getAxis("bottom").style["tickFont"].pointSizeF()
    )


def test_line_width_tier_scales_stroke_width(demo_snapshot) -> None:
    base = SnapshotScene(demo_snapshot, _canvas(200.0))
    thick = SnapshotScene(demo_snapshot, _canvas(200.0, line_width_scale=1.4))
    thin = SnapshotScene(demo_snapshot, _canvas(200.0, line_width_scale=0.7))

    assert _stroke_width(thick, demo_snapshot) == pytest.approx(
        _stroke_width(base, demo_snapshot) * 1.4
    )
    assert _stroke_width(thin, demo_snapshot) == pytest.approx(
        _stroke_width(base, demo_snapshot) * 0.7
    )


def test_line_width_tier_leaves_font_untouched(demo_snapshot) -> None:
    base = SnapshotScene(demo_snapshot, _canvas(200.0))
    thick = SnapshotScene(demo_snapshot, _canvas(200.0, line_width_scale=1.4))

    assert _tick_font_size(thick, demo_snapshot) == pytest.approx(
        _tick_font_size(base, demo_snapshot)
    )


def test_text_scale_no_longer_changes_stroke_width(demo_snapshot) -> None:
    """字号倍率与线宽解耦：步进字号不再连带把线宽拉粗。"""

    base = SnapshotScene(demo_snapshot, _canvas(200.0, text_scale=1.0))
    scaled = SnapshotScene(demo_snapshot, _canvas(200.0, text_scale=1.3))

    assert _stroke_width(scaled, demo_snapshot) == pytest.approx(
        _stroke_width(base, demo_snapshot)
    )
    assert _tick_font_size(scaled, demo_snapshot) == pytest.approx(
        _tick_font_size(base, demo_snapshot) * 1.3
    )


def test_line_width_tier_keeps_style_parity(demo_snapshot) -> None:
    """档位生效后成品与源仍逐字段一致（除数吸收档位系数）。"""

    scene = SnapshotScene(demo_snapshot, _canvas(200.0, line_width_scale=1.4))
    scene.verify_style_parity()


def test_line_width_tier_survives_fixed_96dpi_mode(demo_snapshot) -> None:
    """固定 96DPI 模式：线宽档位仍然生效（它与画布缩放无关）。"""

    scene = SnapshotScene(
        demo_snapshot,
        _canvas(200.0, line_width_scale=1.4, scale_styles=False),
    )
    base = SnapshotScene(
        demo_snapshot, _canvas(200.0, scale_styles=False)
    )

    assert _stroke_width(scene, demo_snapshot) == pytest.approx(
        _stroke_width(base, demo_snapshot) * 1.4
    )


def test_preview_stroke_width_follows_tier(demo_snapshot) -> None:
    """预览走同一条描边系数：切档后预览立刻变粗/变细。"""

    base = SnapshotScene(demo_snapshot, _canvas(200.0))
    thick = SnapshotScene(demo_snapshot, _canvas(200.0, line_width_scale=1.4))
    base.prepare_preview_device(QTransform(), 1.0)
    thick.prepare_preview_device(QTransform(), 1.0)
    curve_id = demo_snapshot.plots[0].curves[0].curve_id
    base_width = base.curve_items[curve_id].curve.preview_width_px
    thick_width = thick.curve_items[curve_id].curve.preview_width_px

    assert base_width is not None and thick_width is not None
    assert thick_width == pytest.approx(base_width * 1.4)


def test_data_space_pen_follows_tier(demo_snapshot) -> None:
    """data-space 图元（px_mode=False）的笔宽落在数据单位里，档位同样生效。

    这条路径的归一化除数不是 1.0 而是档位系数，闭合校验必须照样通过。
    """

    curve = demo_snapshot.plots[0].curves[0]
    # 必须带符号：pyqtgraph 对无符号的散点不转发 pxMode（散点根本不更新），
    # 成品会停在默认的 pxMode=True，闭合校验会以 px_mode 不一致拒收——
    # 那是既有行为，与线宽档位无关。
    data_space = replace(curve, px_mode=False, symbol="o")
    snapshot = replace(
        demo_snapshot,
        plots=(replace(demo_snapshot.plots[0], curves=(data_space,)),),
    )
    base = SnapshotScene(snapshot, _canvas(200.0))
    thick = SnapshotScene(snapshot, _canvas(200.0, line_width_scale=1.4))

    base_width = float(
        base.curve_items[data_space.curve_id].scatter.opts["pen"].widthF()
    )
    thick_width = float(
        thick.curve_items[data_space.curve_id].scatter.opts["pen"].widthF()
    )
    assert thick_width == pytest.approx(base_width * 1.4)


def test_quantize_line_width_scale_snaps_to_tiers() -> None:
    assert quantize_line_width_scale(0.7) == pytest.approx(0.7)
    assert quantize_line_width_scale(1.0) == pytest.approx(1.0)
    assert quantize_line_width_scale(1.4) == pytest.approx(1.4)
    # 中点值取较小的一档，不因四舍五入跳到更粗的一侧。
    assert quantize_line_width_scale(1.05) == pytest.approx(1.0)
    assert quantize_line_width_scale(0.0) == pytest.approx(0.7)
    assert quantize_line_width_scale(9.0) == pytest.approx(1.4)
