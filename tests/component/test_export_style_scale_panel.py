"""画布面板的“字号/线宽随画布缩放”开关与拉伸态约束。"""

from __future__ import annotations

import pytest

from src.core.export_models import CanvasLayoutMode
from src.ui.export.canvas_panel import CanvasPanel
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def demo_snapshot():
    return make_export_snapshot(source_width_px=800.0, source_height_px=600.0)


def test_panel_toggle_updates_spec_and_reflects_state(demo_snapshot) -> None:
    panel = CanvasPanel()
    try:
        panel.sync_snapshot(demo_snapshot)
        seen = []
        panel.spec_changed.connect(seen.append)
        panel.scale_styles_check.setChecked(True)
        panel.scale_styles_check.setChecked(False)
        assert seen and seen[-1].scale_styles is False
        panel._sync_controls()
        assert panel.canvas_spec.scale_styles is False
        assert panel.scale_styles_check.isChecked() is False
    finally:
        panel.deleteLater()


def test_panel_switch_applies_in_stretch_mode(demo_snapshot) -> None:
    """拉伸填满是面板默认档位：开关必须同样生效，不能显示开却实际关。"""

    panel = CanvasPanel()
    try:
        panel.sync_snapshot(demo_snapshot)
        panel._on_layout_action("stretch")
        assert panel.canvas_spec.layout_mode is CanvasLayoutMode.STRETCH
        assert panel.scale_styles_check.isEnabled() is True
        assert panel.canvas_spec.scale_styles is True
        panel.scale_styles_check.setChecked(False)
        assert panel.canvas_spec.scale_styles is False
    finally:
        panel.deleteLater()
