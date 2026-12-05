"""来源筛选浮层（R5 / S1）component 测试。"""

from __future__ import annotations

import time

import pytest
from PySide6.QtWidgets import QLabel, QPushButton

from src.ui.widgets.source_filter_popup import (
    TOP_VALUES,
    SourceFilterPopup,
    SourceFilterState,
    source_counts,
)


def _index(count: int) -> dict:
    return {
        f"Var_{i}_G{i % 7}": {
            "device": f"Dev{i % 10}",
            "ecu": f"ECU_{i % 8}",
        }
        for i in range(count)
    }


@pytest.fixture()
def popup(qapp):
    state = SourceFilterState()
    widget = SourceFilterPopup(state)
    yield widget, state
    widget.hide()
    widget.deleteLater()


def test_refresh_is_fast_and_creates_only_top_values(popup):
    widget, _state = popup
    index = _index(5950)
    anchor = QPushButton("anchor")

    started = time.perf_counter()
    widget.refresh(index)
    widget.show_below(anchor)
    elapsed = time.perf_counter() - started

    assert elapsed < 0.2, f"5950 通道打开耗时 {elapsed:.3f}s"
    assert [section.key for section in widget.sections()] == ["device", "ecu"]
    counts = source_counts(index)
    for section in widget.sections():
        assert len(section.value_rows()) == min(
            TOP_VALUES, len(counts[section.key])
        )
    widget.hide()
    anchor.deleteLater()


def test_value_toggle_updates_state_and_emits(popup):
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    emitted: list[int] = []
    widget.filter_changed.connect(lambda: emitted.append(1))

    device_section = widget.sections()[0]
    check = device_section.value_check("Dev2")
    assert check is not None
    check.setChecked(False)

    assert state.enabled["device"] is True
    assert "Dev2" in state.excluded["device"]
    assert emitted
    assert state.allows({"device": "Dev1"})
    assert not state.allows({"device": "Dev2"})


def test_click_value_in_disabled_dimension_auto_enables(popup):
    widget, state = popup
    widget.refresh(
        {"a": {"device": "Dev1"}, "b": {"device": "Dev2"}}
    )
    state.set_enabled("device", False)

    check = widget.sections()[0].value_check("Dev2")
    check.setChecked(False)

    assert state.enabled["device"] is True
    assert "Dev2" in state.excluded["device"]


def test_search_filters_values_and_shows_matched_count(popup):
    widget, _state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )

    widget.search_input.setText("ECU_A")

    ecu_section = widget.sections()[1]
    assert [row.text() for row in ecu_section.value_rows()] == ["ECU_A  (1)"]
    assert widget.search_hint.text() == "仅保留匹配的 1 项"
    assert widget.search_hint.isHidden() is False


def test_popup_chrome_square_and_native_footer(popup):
    """浮层壳改直角，底部动作全部回归原生按钮。"""
    widget, _state = popup

    assert "border-radius: 8px" not in widget.styleSheet()
    assert "border-radius: 4px" in widget.styleSheet()

    titles = [label.text() for label in widget.findChildren(QLabel)]
    assert "筛选" in titles
    assert "来源筛选" not in titles

    expected = {"全选", "反选", "全不选", "重置", "完成"}
    buttons = [
        button
        for button in widget.findChildren(QPushButton)
        if button.text() in expected
    ]
    assert {button.text() for button in buttons} == expected
    assert all(not button.isFlat() for button in buttons)
    assert all(button.styleSheet() == "" for button in buttons)


def test_footer_select_none_clears_everything(popup):
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )

    widget._select_none()

    assert state.enabled["device"] and state.enabled["ecu"]
    assert state.excluded["device"] == {"Dev1", "Dev2", ""}
    # 缺失来源也要排除
    assert not state.allows({})
    assert not state.allows({"device": "Dev1", "ecu": "ECU_A"})

    widget._reset()
    assert not state.has_active()
    assert state.allows({})


def test_empty_source_index_shows_degrade_hint(popup):
    widget, state = popup
    widget.refresh({})

    assert widget._empty_hint.isHidden() is False
    assert not state.has_active()
    assert all(not section.value_rows() for section in widget.sections())
    # 不抛异常即满足「降级为空，不报错」
    assert source_counts({})["device"] == {}
