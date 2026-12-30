"""共享 ElidedLabel 组件测试：全文保留、窄宽省略、最小尺寸、对齐与 tooltip。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from src.ui.widgets.elided_label import ElidedLabel


def test_default_empty_and_full_text_sync(qtbot):
    label = ElidedLabel()
    qtbot.addWidget(label)
    assert label.full_text == ""
    assert label.text() == ""
    assert label.toolTip() == ""

    long_text = "vehicle_speed_sensor_front_left_channel_001_extended_label"
    label.setText(long_text)
    assert label.full_text == long_text
    assert label.text() == long_text
    assert label.toolTip() == long_text

    # 外部覆盖 tooltip（如 main_window.var_info_label 选中变量时）后再 setText 会恢复同步
    label.setToolTip("自定义详细提示")
    assert label.toolTip() == "自定义详细提示"
    label.setText("短提示")
    assert label.toolTip() == "短提示"


def test_elided_text_truncates_narrow_width_and_handles_zero_width(qtbot):
    long_text = "A" * 120
    label = ElidedLabel(long_text, min_width=0)
    qtbot.addWidget(label)

    label.resize(0, 24)
    assert label._elided_text() != long_text

    label.resize(60, 24)
    elided = label._elided_text()
    assert elided != long_text
    assert "…" in elided
    assert label.text() == long_text
    assert label.full_text == long_text


def test_minimum_size_hint_respects_min_width_and_padding_height(qtbot):
    zero_min = ElidedLabel("示例文本", min_width=0)
    default_min = ElidedLabel("示例文本")
    qtbot.addWidget(zero_min)
    qtbot.addWidget(default_min)

    assert zero_min.minimumSizeHint().width() == 0
    assert default_min.minimumSizeHint().width() == 160

    zero_min.setStyleSheet("QLabel { padding: 6px 4px; }")
    plain = QLabel("示例文本")
    plain.setStyleSheet("QLabel { padding: 6px 4px; }")
    qtbot.addWidget(plain)

    assert zero_min.minimumSizeHint().height() == plain.minimumSizeHint().height()
    assert zero_min.minimumSizeHint().height() > zero_min.fontMetrics().height()


def test_paint_event_elided_and_unelided_with_alignment(qtbot):
    text = "very_long_channel_summary_text_that_requires_elision"
    label = ElidedLabel(text, min_width=0)
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    qtbot.addWidget(label)

    # 省略分支绘制不崩溃且有墨迹
    label.resize(80, 24)
    label.show()
    qtbot.waitExposed(label)
    elided_pix = label.grab()
    assert not elided_pix.isNull()
    assert elided_pix.width() == 80

    # 未省略分支（宽于全文）正常走 super().paintEvent
    label.setText("短文本")
    label.resize(240, 24)
    full_pix = label.grab()
    assert not full_pix.isNull()
    assert label._elided_text() == "短文本"
