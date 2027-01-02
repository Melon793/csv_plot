"""来源筛选浮层（R5 / S1）component 测试。"""

from __future__ import annotations

import time

import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QPushButton

from src.ui import theme
from src.ui.widgets.source_filter_popup import (
    _PAUSED_OPACITY,
    TOP_VALUES,
    SourceFilterPopup,
    SourceFilterState,
    source_counts,
)


def _rgb(color: str) -> tuple[int, int, int]:
    c = QColor(color)
    return (c.red(), c.green(), c.blue())


def _mix_over_bg(fg: str, bg: str, alpha: float) -> tuple[int, int, int]:
    """按 alpha 把前景色混到背景色上（QGraphicsOpacityEffect 的混色口径）。"""
    f, b = _rgb(fg), _rgb(bg)
    return tuple(
        round(f[i] * alpha + b[i] * (1 - alpha)) for i in range(3)
    )


def _relative_luminance(rgb) -> float:
    def _channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (_channel(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast_ratio(fg, bg) -> float:
    """WCAG 2.x 对比度。"""
    l1, l2 = _relative_luminance(fg), _relative_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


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
    state.set_enabled("device", True)
    widget.sections()[0].sync()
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


def test_click_value_in_paused_dimension_keeps_paused(popup):
    """D8：暂停时点子项只改勾选，不自动启用（开关是唯一启停入口）。"""
    widget, state = popup
    widget.refresh(
        {"a": {"device": "Dev1"}, "b": {"device": "Dev2"}}
    )

    check = widget.sections()[0].value_check("Dev2")
    check.setChecked(False)

    assert state.enabled["device"] is False
    assert "Dev2" in state.excluded["device"]
    # 未启用维度不参与筛选：勾选只被保存
    assert state.allows({"device": "Dev2"})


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
    """浮层壳走 QSS（不透明直角 + 1px 描边，无投影）；批量操作走 ghost 工具条。

    旧实现自绘 10 层方形投影，在浅底色上形成一圈深灰环，被误读为
    「黑色边框」；现与页签目录浮层一致：不透明窗 + 1px 描边。
    """
    from PySide6.QtCore import Qt

    widget, _state = popup

    assert widget.testAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    assert not widget.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert widget.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert widget.search_input.placeholderText() == "搜索设备 / ECU / 报文…"

    qss = widget.styleSheet()
    assert "#sourceFilterPopup" in qss
    assert "QPushButton#ghostSmall" in qss
    assert "QPushButton#primaryAction" in qss

    titles = [label.text() for label in widget.findChildren(QLabel)]
    assert "筛选" in titles
    assert "来源筛选" not in titles

    expected = {"清除筛选", "完成"}
    buttons = {
        button.text(): button
        for button in widget.findChildren(QPushButton)
        if button.text() in expected
    }
    assert set(buttons) == expected
    assert buttons["完成"].objectName() == "primaryAction"
    assert buttons["清除筛选"].objectName() == "ghostSmall"


def test_popup_has_no_resize_grip(popup):
    """V3+ 去掉右下角拖拽柄：尺寸完全由内容决定。"""
    widget, _state = popup
    assert not hasattr(widget, "_grip")


def test_paused_dimension_dims_body_and_keeps_selection(popup):
    """未启用：整组降透明 + 摘要标注，勾选保留（未参与筛选 ≠ 不可用）。"""
    from PySide6.QtWidgets import QGraphicsOpacityEffect

    widget, state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    section = widget.sections()[0]

    state.set_enabled("device", False)
    section.sync()

    effect = section.body.graphicsEffect()
    assert isinstance(effect, QGraphicsOpacityEffect)
    assert abs(effect.opacity() - _PAUSED_OPACITY) < 1e-6
    assert section.summary.text() == "未启用 · 保留 2 / 2"
    assert theme.TEXT_SECONDARY in section.title_label.styleSheet()
    assert section.enable_switch.isChecked() is False

    state.set_enabled("device", True)
    section.sync()
    assert section.body.graphicsEffect() is None
    assert section.summary.text() == "保留 2 / 2"
    assert theme.TEXT_PRIMARY in section.title_label.styleSheet()
    assert section.enable_switch.isChecked() is True


def test_paused_body_keeps_wcag_aa_text_contrast(popup):
    """P1-01：暂停维度的正文不得跌破 WCAG AA（4.5:1）。

    旧实现整组挂 0.45 透明度：正文 #1F2329 在白底上原对比度 15.8:1，
    混色后只剩 2.75:1 —— 首开三个维度全暂停，整片正文发灰，
    用户会误以为面板不可用。0.80 混色后仍有 8.2:1。
    """
    from PySide6.QtWidgets import QGraphicsOpacityEffect

    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    section = widget.sections()[0]

    effect = section.body.graphicsEffect()
    assert isinstance(effect, QGraphicsOpacityEffect)
    mixed = _mix_over_bg(
        theme.TEXT_PRIMARY, theme.BG, effect.opacity()
    )
    assert _contrast_ratio(mixed, _rgb(theme.BG)) >= 4.5


def test_pause_dim_is_per_section_not_shared_container(popup):
    """降透明只作用在单个维度的行区，不落在所有维度共用的容器上。

    报告里的「共同容器整体降透明」在实现上不成立（每个维度各有自己的
    行区），这里锁住这个结构：启用一个维度不得把兄弟维度一起点亮，
    共用容器上也不许挂效果。
    """
    from PySide6.QtWidgets import QGraphicsOpacityEffect

    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    device, ecu, _message = widget.sections()

    assert widget._scroll.widget().graphicsEffect() is None

    state.set_enabled("device", True)
    device.sync()

    assert device.body.graphicsEffect() is None
    effect = ecu.body.graphicsEffect()
    assert isinstance(effect, QGraphicsOpacityEffect)
    assert ecu.body.graphicsEffect() is not device.body.graphicsEffect()


def test_group_title_and_switch_toggle_dimension(popup):
    """组头开关是唯一启停入口；点组名等价于拨开关。"""
    widget, state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    section = widget.sections()[0]

    section.enable_switch.setChecked(True)
    assert state.enabled["device"] is True
    assert section.summary.text() == "保留 2 / 2"

    section.title_label.clicked.emit()
    assert state.enabled["device"] is False
    assert section.enable_switch.isChecked() is False


def test_excluded_value_uses_strikethrough_and_muted_color(popup):
    """未勾选 = 次要色 + 删除线；勾选 = 主文字色（不靠勾形单独承载）。

    删除线是「已排除」的语义标记，只在排除**真的生效**（维度已启用）
    时才画。
    """
    widget, state = popup
    widget.refresh(
        {"a": {"device": "Dev1"}, "b": {"device": "Dev2"}}
    )
    section = widget.sections()[0]
    state.set_enabled("device", True)
    section.sync()
    kept = section.value_check("Dev1")
    dropped = section.value_check("Dev2")

    dropped.setChecked(False)

    assert dropped.font().strikeOut() is True
    assert "text-decoration: line-through" in dropped.styleSheet()
    assert theme.TEXT_SECONDARY in dropped.styleSheet()
    assert kept.font().strikeOut() is False
    assert "text-decoration" not in kept.styleSheet()
    assert theme.TEXT_PRIMARY in kept.styleSheet()

    dropped.setChecked(True)
    assert dropped.font().strikeOut() is False
    assert "text-decoration" not in dropped.styleSheet()


def test_no_match_keeps_search_field_natural_height(popup):
    """无匹配时浮层缩到最小高度，但搜索框不得被压矮。

    浮层最小高度 160 比布局自身最小高度还矮；旧实现直接缩到 160，
    布局把搜索框从 29px 压到 18px，输入文字上下被裁。
    """

    widget, _state = popup
    widget.refresh(_index(200))
    widget.show_below(QPushButton("anchor"))
    widget.search_input.setText("绝不会命中的关键词")

    natural = widget.search_input.sizeHint().height()
    assert widget.search_input.height() >= natural, "搜索框被挤矮，文字会被裁"
    assert (
        widget.height() >= widget.layout().minimumSize().height()
    ), "浮层高度低于布局最小高度，chrome 会被压缩"


def test_scrollbar_is_self_drawn_with_content_gap(popup):
    """滚动条自绘细条（无箭头），内容右缘与滚动条留出间距。

    保留自绘细条以匹配本浮层内部的自绘扁平控件语言（自绘勾选框/开关/
    幽灵按钮）；计数值右缘另留 8px 内边距避免贴条。QSS 接管后：
    宽不超过 12px、箭头行高归零、列表 body 右内边距 8px。
    """

    widget, _state = popup
    widget.refresh(_index(200))
    widget.show_below(QPushButton("anchor"))

    bar = widget._scroll.verticalScrollBar()
    assert bar.width() <= 12, "滚动条仍是原生宽条"
    style = widget.styleSheet()
    assert "QScrollBar::add-line:vertical" in style
    assert "height: 0" in style
    margins = widget._scroll.widget().layout().contentsMargins()
    assert margins.right() >= 8, "计数值与滚动条之间没有留白"


def test_value_checkbox_indicator_is_self_drawn(popup):
    """值行指示器自绘：左缘描边必须是实墨。

    原生 macOS 指示器只有 1 物理像素且颜色极浅，左缘发虚似被裁；
    Windows 3D 凹凸边左右深浅不一。改为自绘后跨平台一致。
    """

    from src.ui.widgets.source_filter_popup import _ValueCheckBox

    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}})
    widget.show_below(QPushButton("anchor"))
    check = widget.sections()[0].value_check("Dev1")
    assert isinstance(check, _ValueCheckBox)

    image = check.grab().toImage()
    darkest = 255
    for y in range(image.height()):
        for x in range(min(4, image.width())):
            darkest = min(darkest, image.pixelColor(x, y).lightness())
    assert darkest < 160, f"勾选框左缘描边太浅/缺失（最暗 {darkest}）"


def test_paused_exclusion_is_pending_not_applied(popup):
    """P1-02：维度未启用时点掉的子项只是**待排除**，不得画成已排除。

    未启用维度不参与筛选（allows 跳过未启用维度），实际一项都没被排除；
    旧实现照画删除线 + 摘要报「保留 N 项」，用户以为已经排除，直到拨动
    维度开关结果才突然变化。
    """
    widget, state = popup
    widget.refresh(
        {"a": {"device": "Dev1"}, "b": {"device": "Dev2"}}
    )
    section = widget.sections()[0]
    dropped = section.value_check("Dev2")

    dropped.setChecked(False)

    # 实际结果：一个都没排除
    assert state.allows({"device": "Dev2"})
    assert widget._result_label.text() == "筛选后 2 / 2 个变量"
    # 可见状态不得宣称「已排除」：无删除线，且明说暂不生效
    assert "text-decoration" not in dropped.styleSheet()
    assert "暂不生效" in dropped.toolTip()
    # 摘要如实报实际结果 + 待排除数
    assert section.summary.text() == "未启用 · 保留 2 / 2（1 项待排除）"

    # 启用维度后排除才生效，删除线与摘要同步跟上
    section.enable_switch.setChecked(True)
    assert not state.allows({"device": "Dev2"})
    assert "text-decoration: line-through" in dropped.styleSheet()
    assert section.summary.text() == "保留 1 / 2"
    assert widget._result_label.text() == "筛选后 1 / 2 个变量"


def test_footer_previews_filtered_variable_count(popup):
    """底部实时计数：任何勾选/开关变化的后果立即可见。"""
    widget, _state = popup
    widget.refresh(
        {"a": {"device": "Dev1"}, "b": {"device": "Dev2"}}
    )
    assert widget._result_label.text() == "筛选后 2 / 2 个变量"
    assert widget._result_label.isHidden() is False

    section = widget.sections()[0]
    section.enable_switch.setChecked(True)
    section.value_check("Dev2").setChecked(False)

    assert widget._result_label.text() == "筛选后 1 / 2 个变量"

    section.enable_switch.setChecked(False)
    assert widget._result_label.text() == "筛选后 2 / 2 个变量"


def test_excluded_value_beyond_top_limit_stays_visible(popup):
    """稳定排序不置顶；已排除值仍补进已加载行，保证可回勾。"""
    widget, state = popup
    index = {
        f"v{i:02d}": {"device": f"Dev{i:02d}"}
        for i in range(20)
    }
    state.excluded["device"] = {"Dev19"}
    state.set_enabled("device", True)
    widget.refresh(index)

    section = widget.sections()[0]
    assert len(section.value_rows()) == TOP_VALUES + 1
    assert section.value_check("Dev19") is not None
    assert section.value_check("Dev19").isChecked() is False


def test_enable_switch_is_not_a_checkbox(popup):
    """父级语义与行勾选分离：组头是开关，不再被误读成全选。"""
    from PySide6.QtWidgets import QCheckBox

    from src.ui.widgets.source_filter_popup import _Switch

    widget, _state = popup
    section = widget.sections()[0]
    assert isinstance(section.enable_switch, _Switch)
    assert not isinstance(section.enable_switch, QCheckBox)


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
        if button.text() in {"清除筛选", "完成"}:
            assert button.width() >= button.minimumSizeHint().width()


def test_clear_filter_resets_all_dimensions(popup):
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    state.set_enabled("device", True)
    state.excluded["device"] = {"Dev1"}
    state.set_enabled("ecu", True)
    state.excluded["ecu"] = {"ECU_A"}
    widget._sync_all()
    widget._sync_clear_state()

    assert widget._clear_btn.isEnabled()

    widget._clear_btn.click()

    assert not state.has_active()
    assert not any(state.enabled.values())
    assert not any(state.excluded.values())
    assert state.allows({})
    assert not widget._clear_btn.isEnabled()


def test_clear_filter_disabled_when_neutral(popup):
    widget, state = popup
    widget.refresh(
        {"a": {"device": "Dev1"}, "b": {"device": "Dev2"}}
    )
    assert not widget._clear_btn.isEnabled()

    widget.sections()[0].value_check("Dev2").setChecked(False)
    assert widget._clear_btn.isEnabled()

    widget._clear_btn.click()
    assert not widget._clear_btn.isEnabled()
    assert all(
        check.isChecked() for check in widget.sections()[0].value_rows()
    )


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
    assert state.enabled["message"] is False
    assert "0x200 MsgB" in state.excluded["message"]

    message.enable_switch.setChecked(True)
    assert state.enabled["message"] is True
    assert not state.allows({"message": "0x200 MsgB"})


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
    assert widget._result_label.isHidden() is True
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

# ---------- 分组级「全选 / 反选」（dev/filter-popup-group-actions）----------


def test_section_header_has_group_action_links(popup):
    """每组组头带「全选」「反选」文字链接（对标参考工具的 Select All /
    Invert Selection），放在组头行内右侧。
    """
    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1", "ecu": "ECU_A"}})
    section = widget.sections()[0]

    assert section.select_all_btn.text() == "全选"
    assert section.invert_btn.text() == "反选"
    # 两个互斥动作贴成一个视觉组：左按钮只圆左侧、右按钮只圆右侧
    assert section.select_all_btn.objectName() == "groupActionLead"
    assert section.invert_btn.objectName() == "groupActionTail"
    qss = widget.styleSheet()
    assert "QPushButton#groupActionLead" in qss
    assert "QPushButton#groupActionTail" in qss


def test_group_invert_flips_only_that_dimension(popup):
    """反选只翻转本维度，其他维度不受影响。"""
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    state.set_enabled("device", True)
    state.toggle_value("device", "Dev2", included=False)
    state.set_enabled("ecu", True)
    state.toggle_value("ecu", "ECU_B", included=False)

    widget.sections()[0].invert_btn.click()

    assert state.excluded["device"] == {"Dev1"}
    assert state.excluded["ecu"] == {"ECU_B"}


def test_group_select_all_clears_only_that_dimension(popup):
    """全选只清本维度排除项。"""
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1", "ecu": "ECU_A"},
            "b": {"device": "Dev2", "ecu": "ECU_B"},
        }
    )
    state.set_enabled("device", True)
    state.toggle_value("device", "Dev2", included=False)
    state.set_enabled("ecu", True)
    state.toggle_value("ecu", "ECU_B", included=False)

    widget.sections()[0].select_all_btn.click()

    assert state.excluded["device"] == set()
    assert state.excluded["ecu"] == {"ECU_B"}


def test_group_actions_do_not_change_enabled_state(popup):
    """分组批量动作不自动启用维度（与点单个子项同口径）。"""
    widget, state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    section = widget.sections()[0]

    assert state.enabled["device"] is False

    section.invert_btn.click()
    assert state.enabled["device"] is False
    # 排除项已记录为「待排除」，维度未启用时不参与筛选
    assert state.excluded["device"] == {"Dev1", "Dev2"}
    assert state.allows({"device": "Dev1"})


def test_group_invert_applies_to_whole_group_not_search_subset(popup):
    """搜索只用于定位：分组动作作用于整组全部值。"""
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1"},
            "b": {"device": "Dev2"},
            "c": {"device": "Other"},
        }
    )
    state.set_enabled("device", True)
    widget.search_input.setText("Dev2")

    widget.sections()[0].invert_btn.click()

    # 整组三个值全部被排除，而不是只排除搜索命中的 Dev2
    assert state.excluded["device"] == {"Dev1", "Dev2", "Other"}


def test_group_action_tooltip_states_whole_group_scope(popup):
    """tooltip 写清作用范围是整组、不受搜索影响。"""
    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    section = widget.sections()[0]

    assert "本组全部 2 个来源" in section.select_all_btn.toolTip()
    assert "整组生效" in section.invert_btn.toolTip()


def test_group_invert_rebuilds_rows_so_excluded_values_stay_reachable(popup):
    """反选后行区重建：被排除的值仍出现在行里（可回勾）。"""
    widget, state = popup
    widget.refresh(
        {
            "a": {"device": "Dev1"},
            "b": {"device": "Dev2"},
        }
    )
    state.set_enabled("device", True)
    section = widget.sections()[0]

    section.invert_btn.click()

    assert section.value_check("Dev1") is not None
    assert section.value_check("Dev1").isChecked() is False
    assert section.value_check("Dev2") is not None
    assert section.value_check("Dev2").isChecked() is False


def test_group_action_buttons_do_not_break_chrome_button_set(popup):
    """分组动作按钮与底部「清除筛选 / 完成」并存，互不混淆。"""
    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}})

    bottom = {
        button.text(): button
        for button in widget.findChildren(QPushButton)
        if button.objectName() in {"ghostSmall", "primaryAction"}
    }
    assert set(bottom) == {"清除筛选", "完成"}


def test_group_invert_does_not_explode_row_count_for_large_group(popup):
    """大维度反选：行区行数受上限约束，不把几千个已排除值塞进列表。"""
    from src.ui.widgets.source_filter_popup import (
        MAX_EXTRA_EXCLUDED_ROWS,
        TOP_VALUES,
    )

    widget, state = popup
    index = {f"v{i}": {"device": f"Dev{i}"} for i in range(400)}
    widget.refresh(index)
    state.set_enabled("device", True)
    section = widget.sections()[0]

    section.invert_btn.click()

    rows = len(section.value_rows())
    assert rows <= TOP_VALUES + MAX_EXTRA_EXCLUDED_ROWS
    # 状态层仍是全量正确的：400 个全部排除
    assert len(state.excluded["device"]) == 400

def test_backfill_cap_reports_hidden_excluded_values(popup):
    """补进被上限截断时必须明说，不能静默吞掉已排除值。

    反选等批量动作会把整组一次性翻成「排除」，若不设限会创建上千控件；
    但截断后被折叠的项必须在界面上有交代，否则用户以为排除项凭空消失。
    """
    from PySide6.QtWidgets import QLabel

    widget, state = popup
    index = {f"v{i}": {"device": f"Dev{i:02d}"} for i in range(40)}
    widget.refresh(index)
    state.set_enabled("device", True)
    section = widget.sections()[0]

    # 逐个搜索定位到非前 12 行的值并取消勾选（造出 20 个「靠后」的排除项）
    for i in range(12, 32):
        value = f"Dev{i:02d}"
        widget.search_input.setText(value)
        check = section.value_check(value)
        assert check is not None
        if check.isChecked():
            check.setChecked(False)

    widget.search_input.setText("")

    assert len(state.excluded["device"]) == 20
    texts = [
        label.text()
        for label in section.body.findChildren(QLabel)
        if label.parent() is section.body
    ]
    hints = [text for text in texts if "已排除" in text]
    assert hints, "被截断的已排除值没有提示行，属于静默吞行"
    assert "显示全部" in hints[0]

def test_group_action_buttons_stay_visible_with_long_summary(popup):
    """摘要被拉长时，组级动作按钮不得被挤出浮层右缘。

    摘要最长形态是「未启用 · 保留 14 / 14（14 项待排除）」；摘要若不
    省略，会把「全选 / 反选」推出可视区，按钮不可见 = 功能不可达。
    """
    widget, state = popup
    ecus = ["BMe", "MCU", "LDCU", "CDCU", "OCDC", "BMS", "VCU", "ECU",
            "ESP", "TCU", "GATE", "BCM", "IC", "EPS"]
    devices = ["CAN-Monitoring:1", "VCU", "ECU", "CAN-Monitoring:2", "CalcDev"]
    index = {}
    for i, dev in enumerate(devices):
        for j, ecu in enumerate(ecus):
            index["v%d_%d" % (i, j)] = {"device": dev, "ecu": ecu}
    widget.refresh(index)
    widget.show_below(QPushButton("anchor"))

    # 制造最坏摘要：暂停 + 全部待排除
    for section in widget.sections():
        if not section.isHidden():
            section.invert_btn.click()

    for section in widget.sections():
        if section.isHidden():
            continue
        assert "待排除" in section.summary.text()
        # 摘要文本比可用空间长：标签宽度必须小于全文宽度（真的走了省略），
        # 且不能靠撑宽把按钮挤出浮层
        full = section.summary.full_text
        needed = section.summary.fontMetrics().horizontalAdvance(full)
        assert section.summary.width() < needed, (
            "摘要未走省略：标签宽 %d >= 全文宽 %d" % (section.summary.width(), needed)
        )
        for button in (section.select_all_btn, section.invert_btn):
            assert button.isVisible()
            right = button.geometry().right()
            assert right <= section.width(), f"按钮被挤出浮层右缘: {right}"

def test_group_action_buttons_are_grouped_tightly(popup):
    """「全选 / 反选」互斥成对，应贴成一个视觉组而非两个散开的入口。

    默认 6px 布局间距 + 双方各 4px 内边距会让两段文字隔开 15px，
    看着像互不相关的两个按钮；贴合成组后文字间距应显著收紧。
    """
    widget, _state = popup
    widget.refresh({"a": {"device": "Dev1"}, "b": {"device": "Dev2"}})
    widget.show_below(QPushButton("anchor"))
    section = widget.sections()[0]

    select_all = section.select_all_btn
    invert = section.invert_btn

    # 两按钮同属一个零间距子容器
    assert select_all.parentWidget() is invert.parentWidget()
    row_layout = select_all.parentWidget().layout()
    assert row_layout.spacing() == 0

    # 文字视觉间距（扣掉双方内边距）必须明显小于原先的 15px
    gap = invert.geometry().x() - select_all.geometry().right()
    visual = gap - 6
    assert visual <= 4, f"两按钮仍然偏散：视觉间距 {visual}px"
