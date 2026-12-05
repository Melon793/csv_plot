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
def popup(qapp, app_settings):
    from src.core.settings import ConfigKey

    app_settings.set_value(ConfigKey.SOURCE_FILTER_POPUP_SIZE, "")
    app_settings.sync()
    state = SourceFilterState()
    widget = SourceFilterPopup(state)
    yield widget, state
    widget.hide()
    widget.deleteLater()
    app_settings.set_value(ConfigKey.SOURCE_FILTER_POPUP_SIZE, "")
    app_settings.sync()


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


def test_grip_click_does_not_persist_size(popup):
    """原地按下再松开不应写入尺寸存档。"""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from src.core.settings import AppSettings

    widget, _state = popup
    widget.show_below(QPushButton("anchor"))
    grip = widget._grip
    center = grip.rect().center()

    QTest.mousePress(
        grip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center
    )
    QTest.mouseRelease(
        grip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center
    )

    assert AppSettings().get_source_filter_popup_size() is None


def test_grip_drag_resizes_and_persists(popup):
    """拖动自绘 grip 应改变浮层尺寸并在松手后写入存档。"""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from src.core.settings import AppSettings

    widget, _state = popup
    widget.show_below(QPushButton("anchor"))
    grip = widget._grip
    before = widget.size()
    start = grip.rect().center()
    end = start + QPoint(36, 24)

    QTest.mousePress(
        grip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start
    )
    QTest.mouseMove(grip, end)
    QTest.mouseRelease(
        grip, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end
    )

    assert widget.width() == before.width() + 36
    assert widget.height() == before.height() + 24
    assert AppSettings().get_source_filter_popup_size() == (
        widget.width(),
        widget.height(),
    )


def test_popup_restores_saved_size(qapp, app_settings):
    from src.core.settings import ConfigKey

    app_settings.set_source_filter_popup_size(520, 380)
    widget = SourceFilterPopup(SourceFilterState())
    assert widget.width() == max(520, widget.minimumWidth())
    assert widget.height() == 380
    widget.deleteLater()
    app_settings.set_value(ConfigKey.SOURCE_FILTER_POPUP_SIZE, "")
    app_settings.sync()


def test_popup_first_open_fits_footer_minimum(popup):
    widget, _state = popup
    widget.refresh(_index(20))
    widget.show_below(QPushButton("anchor"))

    assert widget.width() >= 380
    for button in widget.findChildren(QPushButton):
        if button.text() in {"全选", "反选", "全不选", "重置", "完成"}:
            assert button.width() >= button.minimumSizeHint().width()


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


def test_search_no_source_matches_empty_source_rows(popup):
    widget, _state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "", "ecu": ""},
        }
    )
    device, ecu = widget.sections()

    widget.search_input.setText("无来源")

    assert device.isHidden() is False
    assert ecu.isHidden() is False
    assert [row.text() for row in device.value_rows()] == ["（无来源）  (1)"]
    assert [row.text() for row in ecu.value_rows()] == ["（无来源）  (1)"]
    assert widget.search_hint.text() == "仅保留匹配的 1 项"
    assert widget.search_hint.isHidden() is False


def test_section_hidden_when_dimension_has_no_values(popup):
    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}})

    device, ecu = widget.sections()
    assert device.isHidden() is False
    assert ecu.isHidden() is True

    widget.refresh({"a": {"device": "Dev1", "ecu": "ECU_A"}})
    assert device.isHidden() is False
    assert ecu.isHidden() is False


def test_search_hides_unmatched_sections_and_reports_no_match(popup):
    widget, _state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    device, ecu = widget.sections()

    widget.search_input.setText("Dev1")
    assert device.isHidden() is False
    assert ecu.isHidden() is True
    assert widget.search_hint.text() == "仅保留匹配的 1 项"

    widget.search_input.setText("zzz")
    assert device.isHidden() is True
    assert ecu.isHidden() is True
    assert widget.search_hint.text() == "没有匹配的来源"

    widget.search_input.setText("")
    assert device.isHidden() is False
    assert ecu.isHidden() is False
    assert widget.search_hint.isHidden() is True


def test_empty_source_index_shows_degrade_hint(popup):
    widget, state = popup
    widget.search_input.setText("Dev")
    widget.refresh({})

    assert widget._empty_hint.isHidden() is False
    assert widget.search_hint.isHidden() is True
    assert all(section.isHidden() for section in widget.sections())
    assert not state.has_active()
    assert all(not section.value_rows() for section in widget.sections())
    # 不抛异常即满足「降级为空，不报错」
    assert source_counts({})["device"] == {}
