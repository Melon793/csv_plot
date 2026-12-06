"""来源筛选浮层（R5 / S1）component 测试。"""

from __future__ import annotations

import time

import pytest
from PySide6.QtWidgets import QLabel, QPushButton

from src.ui import theme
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


def _counts(section) -> list[str]:
    """当前行内右侧计数文本（只取仍在布局里的行，避开 deleteLater 残留）。"""
    out = []
    layout = section.body_layout
    for i in range(layout.count()):
        row = layout.itemAt(i).widget()
        if row is None or row.objectName() != "sourceRow":
            continue
        label = row.findChild(QLabel, "sourceCount")
        out.append(label.text() if label is not None else "")
    return out


@pytest.fixture()
def popup(qapp, app_settings):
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
    assert [section.key for section in widget.sections()] == [
        "device", "ecu", "message",
    ]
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
    assert [row.text() for row in ecu_section.value_rows()] == ["ECU_A"]
    assert _counts(ecu_section) == ["1"]
    assert widget.search_hint.text() == "仅保留匹配的 1 项"
    assert widget.search_hint.isHidden() is False


def test_popup_chrome_is_self_drawn_panel_with_ghost_toolbar(popup):
    """浮层壳自绘圆角投影；批量操作走 ghost 工具条，「完成」为主色实心。"""
    from PySide6.QtCore import Qt

    widget, _state = popup

    assert widget.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert widget.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert widget.search_input.placeholderText() == "搜索设备 / ECU / 报文…"

    qss = widget.styleSheet()
    assert "QPushButton#ghostSmall" in qss
    assert "QPushButton#primaryAction" in qss

    titles = [label.text() for label in widget.findChildren(QLabel)]
    assert "筛选" in titles
    assert "来源筛选" not in titles

    expected = {"全选", "反选", "全不选", "重置", "完成"}
    buttons = {
        button.text(): button
        for button in widget.findChildren(QPushButton)
        if button.text() in expected
    }
    assert set(buttons) == expected
    assert buttons["完成"].objectName() == "primaryAction"
    assert {
        buttons[text].objectName()
        for text in ("全选", "反选", "全不选", "重置")
    } == {"ghostSmall"}


def test_popup_has_no_resize_grip(popup):
    """V3+ 去掉右下角拖拽柄：尺寸完全由内容决定。"""
    widget, _state = popup
    assert not hasattr(widget, "_grip")


def test_paused_dimension_only_dims_header(popup):
    """未启用只弱化标题行，值保持正常可读（未参与筛选 ≠ 不可用）。"""
    widget, state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    section = widget.sections()[0]

    state.set_enabled("device", False)
    section.sync()

    assert section.body.styleSheet() == ""
    assert theme.TEXT_MUTED in section.enable_check.styleSheet()

    state.set_enabled("device", True)
    section.sync()
    assert theme.TEXT_PRIMARY in section.enable_check.styleSheet()


def test_first_open_height_fits_content(popup):
    """首次打开按内容定高：列表内容不被裁、不冒滚动条。"""
    widget, _state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    widget.show_below(QPushButton("anchor"))

    content = sum(
        section.sizeHint().height()
        for section in widget.sections()
        if not section.isHidden()
    )
    assert widget._scroll.height() >= content
    assert widget.height() >= content


def test_tall_content_is_capped_by_screen(popup):
    """内容超高时封顶到 0.6 屏高，超出部分滚动。"""
    widget, _state = popup
    widget.refresh(_index(200))
    widget.show_below(QPushButton("anchor"))

    assert widget.height() <= widget.maximumHeight()


def test_show_below_focuses_search_input(popup, qapp):
    """打开即接管键盘焦点，避免打字跑到主窗口「变量名关键词」。"""
    from PySide6.QtWidgets import QApplication

    widget, _state = popup
    widget.refresh(_index(20))
    widget.show_below(QPushButton("anchor"))
    qapp.processEvents()

    assert QApplication.focusWidget() is widget.search_input
    assert widget.isActiveWindow()


def test_escape_closes_popup(popup, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    widget, _state = popup
    widget.refresh(_index(20))
    widget.show_below(QPushButton("anchor"))
    qapp.processEvents()

    QTest.keyClick(widget.search_input, Qt.Key.Key_Escape)
    qapp.processEvents()

    assert not widget.isVisible()


def test_first_open_toolbar_buttons_not_clipped(popup):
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


def test_select_none_does_not_enable_hidden_dimension(popup):
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1"},
            "b": {"device": "Dev2"},
            "c": {"device": ""},
        }
    )
    device, ecu, message = widget.sections()
    assert ecu.isHidden() is True
    assert message.isHidden() is True

    widget._select_none()
    assert state.enabled["device"] is True
    assert state.enabled["ecu"] is False
    assert state.excluded["ecu"] == set()
    assert state.enabled["message"] is False
    assert state.excluded["message"] == set()

    device.value_check("Dev1").setChecked(True)
    assert state.allows({"device": "Dev1", "ecu": ""})
    assert not state.allows({"device": "Dev2", "ecu": ""})


def test_search_no_source_matches_empty_source_rows(popup):
    widget, _state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "", "ecu": ""},
        }
    )
    device, ecu, message = widget.sections()

    widget.search_input.setText("无来源")

    assert device.isHidden() is False
    assert ecu.isHidden() is False
    assert message.isHidden() is True
    assert [row.text() for row in device.value_rows()] == ["（无来源）"]
    assert _counts(device) == ["1"]
    assert [row.text() for row in ecu.value_rows()] == ["（无来源）"]
    assert _counts(ecu) == ["1"]
    assert widget.search_hint.text() == "仅保留匹配的 1 项"
    assert widget.search_hint.isHidden() is False


def test_message_dimension_values_and_search(popup):
    widget, state = popup
    widget.refresh({
        "a": {"device": "Dev1", "ecu": "ECU_A", "message": "0x100 MsgA"},
        "b": {"device": "Dev1", "ecu": "ECU_A", "message": "0x100 MsgA"},
        "c": {"device": "Dev2", "ecu": "ECU_B", "message": "0x200 MsgB"},
    })
    message = widget.sections()[2]
    assert message.isHidden() is False
    assert [row.text() for row in message.value_rows()] == [
        "0x100 MsgA", "0x200 MsgB",
    ]
    assert _counts(message) == ["2", "1"]

    widget.search_input.setText("MsgB")
    assert message.isHidden() is False
    assert [row.text() for row in message.value_rows()] == ["0x200 MsgB"]
    assert widget.search_hint.text() == "仅保留匹配的 1 项"

    message.value_check("0x200 MsgB").setChecked(False)
    assert state.enabled["message"] is True
    assert "0x200 MsgB" in state.excluded["message"]


def test_search_no_source_ignores_missing_message(popup):
    """MDF 形索引没有 message：隐藏段不得把“无来源”算成命中（R1/R2 回归）。"""
    widget, _state = popup
    widget.refresh({
        "a": {"device": "Dev1", "ecu": "ECU_A"},
        "b": {"device": "Dev2", "ecu": "ECU_B"},
    })

    widget.search_input.setText("无来源")

    assert widget.search_hint.text() == "没有匹配的来源"


def test_search_only_message_dimension_counts_message_rows(popup):
    """device/ecu 全空被隐藏；计数与早退只看可见的报文段。"""
    widget, _state = popup
    widget.refresh({
        "a": {"device": "", "ecu": "", "message": "0x100 MsgA"},
        "b": {"device": "", "ecu": "", "message": "0x200 MsgB"},
    })
    device, ecu, message = widget.sections()
    assert device.isHidden() is True
    assert ecu.isHidden() is True
    assert message.isHidden() is False

    widget.search_input.setText("0x100")
    assert widget.search_hint.text() == "仅保留匹配的 1 项"
    assert [row.text() for row in message.value_rows()] == ["0x100 MsgA"]

    widget.search_input.setText("无来源")
    assert widget.search_hint.text() == "没有匹配的来源"


def test_section_hidden_when_dimension_has_no_values(popup):
    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}})

    device, ecu, message = widget.sections()
    assert device.isHidden() is False
    assert ecu.isHidden() is True
    assert message.isHidden() is True

    widget.refresh({"a": {"device": "Dev1", "ecu": "ECU_A"}})
    assert device.isHidden() is False
    assert ecu.isHidden() is False
    assert message.isHidden() is True

    widget.refresh({
        "a": {"device": "Dev1", "ecu": "ECU_A", "message": "0x100 MsgA"}
    })
    assert message.isHidden() is False


def test_search_hides_unmatched_sections_and_reports_no_match(popup):
    widget, _state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    device, ecu, message = widget.sections()

    widget.search_input.setText("Dev1")
    assert device.isHidden() is False
    assert ecu.isHidden() is True
    assert message.isHidden() is True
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
    assert widget._empty_hint.text() == "当前数据没有来源信息（CSV / Excel）"
    assert widget.search_hint.isHidden() is True
    assert all(section.isHidden() for section in widget.sections())
    assert not state.has_active()
    assert all(not section.value_rows() for section in widget.sections())
    # 不抛异常即满足「降级为空，不报错」
    assert source_counts({})["device"] == {}


# ---------------------------------------------------------------- 定高回归
# 背景：在可见父窗口里新建的子控件默认 hidden，布局会按空项计；
# 重建行后同帧量高会把浮层量矮。以下用例锁住「高度不缩水」。


def _open(widget, qapp, index) -> int:
    widget.refresh(index)
    widget.show_below(QPushButton("anchor"))
    qapp.processEvents()
    return widget.maximumHeight()


def test_show_all_does_not_shrink_popup(popup, qapp):
    """点「显示全部」后高度不得变小；另一维取小值，避免封顶掩盖回归。"""
    widget, _state = popup
    index = {
        f"v{i}": {"device": f"Dev_{i % 3}", "ecu": f"ECU_{i % 20:02d}"}
        for i in range(60)
    }
    max_h = _open(widget, qapp, index)

    ecu = widget.sections()[1]
    before = widget.height()
    more = ecu.body.findChild(QPushButton, "moreAction")
    assert more is not None
    more.click()
    qapp.processEvents()

    assert len(ecu.value_rows()) == 20
    assert widget.height() >= before
    assert widget.height() == widget._preferred_size(max_h)[1]


def test_search_typing_fits_content(popup, qapp):
    widget, _state = popup
    max_h = _open(widget, qapp, _index(200))

    widget.search_input.setText("Dev1")
    qapp.processEvents()

    assert widget.height() == widget._preferred_size(max_h)[1]


def test_refresh_while_visible_keeps_height(popup, qapp):
    widget, _state = popup
    small = {f"e{i}": {"ecu": f"E{i}"} for i in range(3)}
    max_h = _open(widget, qapp, small)
    before = widget.height()

    big = {f"e{i}": {"ecu": f"E{i}"} for i in range(30)}
    widget.refresh(big)
    qapp.processEvents()

    assert widget.height() >= before
    assert widget.height() == widget._preferred_size(max_h)[1]


def test_collapse_toggle_refits_height(popup, qapp):
    widget, _state = popup
    max_h = _open(widget, qapp, _index(200))

    device = widget.sections()[0]
    device.collapse_btn.setChecked(False)
    qapp.processEvents()
    assert widget.height() == widget._preferred_size(max_h)[1]

    device.collapse_btn.setChecked(True)
    qapp.processEvents()
    assert widget.height() == widget._preferred_size(max_h)[1]
