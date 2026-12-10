"""从导出快照与已保存偏好构建画布几何（不依赖 Qt）。

工作台的 ``CanvasPanel`` 是 QWidget，几何结果依赖控件状态；快速复制与
无 UI 调用方需要一份等价的纯函数，避免为了构建 CanvasSpec 临时创建
Qt 控件。两条路径的一致性由 tests/component/test_export_canvas_spec.py
锁定。
"""

from __future__ import annotations

from src.core.export_math import (
    contain_frame,
    pixels_to_physical,
    preset_size,
    stretch_frame,
)
from src.core.export_models import (
    TEXT_SCALE_MAX,
    TEXT_SCALE_MIN,
    TEXT_SCALE_STEP,
    quantize_line_width_scale,
    CanvasLayoutMode,
    CanvasPreset,
    CanvasSpec,
    ExportSnapshot,
    Size2D,
)
from src.core.export_settings import ExportPreferences


def _quantize_text_scale(value: float) -> float:
    """按 0.1 步进量化到 0.8–1.3，与 CanvasPanel 保持一致。"""

    steps = round(float(value) / TEXT_SCALE_STEP)
    clamped = min(TEXT_SCALE_MAX, max(TEXT_SCALE_MIN, steps * TEXT_SCALE_STEP))
    return round(clamped, 2)


def canvas_spec_from_preferences(
    snapshot: ExportSnapshot,
    preferences: ExportPreferences,
) -> CanvasSpec:
    """复刻 CanvasPanel.sync_snapshot + apply_export_preferences 的几何结果。

    - 源尺寸固定按 96 DPI 从快照像素换算（与工作台一致）；
    - CUSTOM 使用偏好里保存的宽高；
    - 边距过大时归零，避免 contain/stretch 抛「边距过大」；
    - 布局模式只区分 STRETCH 与其余（对应工作台的 stretch/contain）。
    """

    source_size = pixels_to_physical(
        max(1, int(snapshot.layout.source_width_px)),
        max(1, int(snapshot.layout.source_height_px)),
        dpi=96.0,
    )
    content_aspect = source_size.aspect

    if preferences.preset == CanvasPreset.CUSTOM:
        size = Size2D(
            preferences.canvas_width_mm,
            preferences.canvas_height_mm,
        )
    else:
        size = preset_size(preferences.preset, current=source_size)

    margin = preferences.margin_mm
    if margin < 0.0 or margin * 2.0 >= min(size.width_mm, size.height_mm):
        margin = 0.0

    if preferences.layout_mode == CanvasLayoutMode.STRETCH:
        frame = stretch_frame(size, margin)
    else:
        frame = contain_frame(size, content_aspect, margin)

    return CanvasSpec(
        size=size,
        preset=preferences.preset,
        unit=preferences.unit,
        ratio_locked=preferences.ratio_locked,
        plot_frame=frame,
        margin_mm=margin,
        background=preferences.background,
        layout_mode=preferences.layout_mode,
        scale_styles=preferences.scale_styles,
        text_scale=_quantize_text_scale(preferences.text_scale),
        line_width_scale=quantize_line_width_scale(preferences.line_width_scale),
    )
