"""cosmetic 画笔宽度的 DPR 归一：捕获侧折回逻辑像素，提取路径保持原样。"""

from __future__ import annotations

import pandas as pd
import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPen

from src.core.export_models import compute_source_digests
from src.ui.export.snapshot_service import SnapshotService
from src.ui.export.style_parity import logical_cosmetic_width, pen_snapshot
from src.ui.widgets.plot_container import PlotContainerWidget
from tests.fixtures.data_factory import make_timeseries
from tests.fixtures.waits import settle


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0, 3.0])
def test_cosmetic_width_is_device_pixels(dpr: float) -> None:
    pen = pg.mkPen("#1658DB", width=2)
    assert pen.isCosmetic()
    # cosmetic 笔宽按设备像素绘制：2 设备px / DPR = 逻辑px，下限 0.5 兜底极细笔。
    assert logical_cosmetic_width(pen, dpr) == pytest.approx(
        max(2.0 / dpr, min(2.0, 0.5))
    )


def test_non_cosmetic_width_untouched() -> None:
    pen = pg.mkPen("#1658DB", width=2, cosmetic=False)
    assert logical_cosmetic_width(pen, 2.0) == pytest.approx(2.0)


@pytest.mark.parametrize("dpr", [1.0, 1.5, 2.0, 3.0])
def test_normalized_widths_stay_monotonic(dpr: float) -> None:
    widths = [1.0, 1.25, 1.5, 2.0, 2.5, 4.0]
    normalized = [logical_cosmetic_width(pg.mkPen(width=w), dpr) for w in widths]
    assert normalized == sorted(normalized)


@pytest.mark.parametrize("bad", [0.0, -2.0, float("inf"), float("nan")])
def test_bad_dpr_falls_back_to_one(bad: float) -> None:
    assert logical_cosmetic_width(pg.mkPen(width=2), bad) == pytest.approx(2.0)


def test_pen_snapshot_without_dpr_returns_raw_width() -> None:
    """提取/校验路径必须原样返回 widthF，否则 0.5 下限会污染 verify 并抛错。"""

    scene_pen = QPen(Qt.GlobalColor.blue)
    scene_pen.setWidthF(0.33)
    scene_pen.setCosmetic(True)
    assert pen_snapshot(scene_pen).width_px == pytest.approx(0.33)
    # 1× 屏没有“被 DPR 除细”的问题，原样返回（保证 Windows 输出不变）。
    assert pen_snapshot(scene_pen, dpr=1.0).width_px == pytest.approx(0.33)
    # 亚半像素笔不会被“抬高”，规则只做向下归一。
    assert pen_snapshot(scene_pen, dpr=2.0).width_px == pytest.approx(0.33)


@pytest.fixture()
def dpr_container(plot_factory):
    x, y = make_timeseries(n=40)
    pw = plot_factory(pd.DataFrame({"speed": y}))
    pw.units["speed"] = "km/h"
    assert pw.add_variable_to_plot("speed", x_values=x, y_values=y)
    container = PlotContainerWidget(pw)
    container.resize(800, 600)
    container._data_version = 7
    container.show()
    settle()
    yield container, pw
    container.close()
    settle()


def test_capture_normalizes_cosmetic_pen_widths(dpr_container, monkeypatch) -> None:
    container, pw = dpr_container
    info = pw.curves["speed"]
    info.curve.setPen(pg.mkPen("#1658DB", width=2))
    monkeypatch.setattr(pw, "devicePixelRatioF", lambda: 2.0, raising=False)

    snapshot = SnapshotService.capture_single(container, data_version=7)
    plot = snapshot.plots[0]
    assert plot.curves[0].line_width == pytest.approx(1.0)
    # 轴框笔是非 cosmetic（1 逻辑px），不受归一影响。
    assert plot.axis.bottom.pen.width_px == pytest.approx(1.0)
    assert snapshot.source_signature.source_dpr == pytest.approx(2.0)


def test_source_dpr_only_touches_semantic_digest(dpr_container, monkeypatch) -> None:
    container, pw = dpr_container
    monkeypatch.setattr(pw, "devicePixelRatioF", lambda: 1.0, raising=False)
    one = SnapshotService.capture_single(container, data_version=7).source_signature
    monkeypatch.setattr(pw, "devicePixelRatioF", lambda: 2.0, raising=False)
    two = SnapshotService.capture_single(container, data_version=7).source_signature

    # 结构签名只表达子图/曲线身份，跨屏不应触发“丢弃标注”确认。
    assert one.structure_digest == two.structure_digest
    assert one.semantic_digest != two.semantic_digest


def test_compute_source_digests_dpr_is_semantic_only() -> None:
    from dataclasses import replace

    from tests.fixtures.data_factory import make_export_snapshot

    snapshot = make_export_snapshot()
    digests = []
    for dpr in (1.0, 2.0):
        signature = replace(snapshot.source_signature, source_dpr=dpr)
        digests.append(
            compute_source_digests(
                data_version=0,
                plots=snapshot.plots,
                layout=snapshot.layout,
                window_size=snapshot.source_signature.window_size,
                source_dpr=signature.source_dpr,
            )
        )
    low, high = digests
    assert low[0] != high[0]
    assert low[1] == high[1]