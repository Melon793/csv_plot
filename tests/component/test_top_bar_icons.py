"""主窗口顶部条：8 枚图标按钮 / 撤销重做按钮 / 清空当前页撤出 / 窄窗折叠。"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QPushButton

from src.ui.widgets.ribbon_button import COMPACT_WIDTH, RibbonButton


@pytest.fixture()
def main_window(qapp, app_settings, monkeypatch, qtbot):
    """真实 MainWindow（离屏）：顶部条在 MainWindow 里建，须真窗口才量得到。"""

    from tests.e2e.conftest import _build_main_window, _teardown_main_window

    mw = _build_main_window(monkeypatch, qtbot, ["csv_plot_component"])
    mw.resize(1440, 900)
    qapp.processEvents()
    yield mw
    _teardown_main_window(mw, qapp, qtbot, monkeypatch)


def _buttons(main_window) -> list:
    return list(main_window._top_bar_buttons)


def test_icon_buttons_exist_with_labels(main_window):
    """8 枚图标按钮，标签依次 行列 / 重排 / 模板 / 游标 / 标记 / 调Y / 全览 / 导出。"""

    labels = [b.text() for b in _buttons(main_window)]
    assert labels == ["行列", "重排", "模板", "游标", "标记", "调Y", "全览", "导出"]
    for button in _buttons(main_window):
        assert isinstance(button, RibbonButton)


def test_arrange_button_follows_data_availability(main_window):
    """「重排」与「行列」同闸门：没数据时禁用，数据可用后放行。"""

    arrange = main_window.arrange_btn
    grid = main_window.grid_layout_btn
    assert arrange.isEnabled() == grid.isEnabled(), "起态应与「行列」一致"

    main_window.set_action_availability(False)
    assert arrange.isEnabled() is False, "无数据时「重排」不得可点"
    assert grid.isEnabled() is False

    main_window.set_action_availability(True)
    assert arrange.isEnabled() is True, "数据可用后「重排」应放行"
    assert grid.isEnabled() is True


def test_arrange_button_opens_arrange_dialog(main_window, monkeypatch):
    """「重排」按钮与右键菜单同源：点它走 open_plot_arrange_dialog。"""

    calls = []
    monkeypatch.setattr(
        main_window,
        "open_plot_arrange_dialog",
        lambda plot_widget=None: calls.append(plot_widget),
    )
    main_window.set_action_availability(True)
    main_window.arrange_btn.click()
    assert calls == [main_window.plot_widget]


def test_each_button_tooltip_mentions_shortcut(main_window):
    """每枚按钮 tooltip 含对应快捷键。"""

    expected = {
        "行列": "Ctrl+L",
        "游标": "Ctrl+R",
        "标记": "Ctrl+T",
        "调Y": "Ctrl+Y",
        "全览": "Ctrl+Shift+Y",
    }
    by_label = {b.text(): b for b in _buttons(main_window)}
    for label, shortcut in expected.items():
        assert shortcut in by_label[label].toolTip(), f"{label} 的 tooltip 缺 {shortcut}"
    assert by_label["模板"].toolTip(), "模板按钮必须有 tooltip"


def test_undo_redo_buttons_are_real_and_disabled_when_stack_empty(main_window):
    """撤销 / 重做按钮：真实可用入口；栈空时禁用但保持可见。"""

    for button in (main_window._undo_btn, main_window._redo_btn):
        assert isinstance(button, RibbonButton)
        assert button.text() == "", "无文字：走固定宽，不参与标签折叠"
        assert button.width() == COMPACT_WIDTH
        assert button.isEnabled() is False, "栈空时两枚按钮都应禁用"
        assert button.isVisible() is True, "禁用不等于隐藏"
        assert button.toolTip() in ("没有可撤销的操作", "没有可重做的操作")
        # 不参与窄窗标签折叠（_top_bar_buttons 只收带文字的 8 枚）
        assert button not in main_window._top_bar_buttons


def test_clear_current_page_button_is_hidden_but_kept(main_window):
    """「清空当前页」撤出顶栏，但控件与文案保留（既有 e2e 仍点它）。"""

    button = main_window.clear_all_plots_btn
    assert button.isHidden() is True
    assert isinstance(button, QPushButton)
    assert button.text() == "清空当前页"
    assert "当前页" in button.toolTip()


def test_no_plain_text_button_remains_in_top_bar(main_window):
    """顶栏可见区域内无纯文本按钮（1px 发丝线不算按钮）。"""

    layout = main_window._top_bar_layout
    for index in range(layout.count()):
        widget = layout.itemAt(index).widget()
        if widget is None or isinstance(widget, RibbonButton):
            continue
        if isinstance(widget, QPushButton):
            assert widget.isHidden(), f"顶栏仍有可见的文本按钮：{widget}"
        else:
            # 允许的只有 1px 发丝线这类无文字装饰
            assert widget.text() if hasattr(widget, "text") else True
            assert widget.width() <= 2, f"顶栏出现未知控件：{widget}"


def test_narrow_window_folds_labels_to_icons(main_window):
    """绘图区不够宽时标签收起为图标态，宽度恢复后文字态回来。"""

    buttons = _buttons(main_window)
    main_window.plot_widget.resize(1400, 800)
    main_window._sync_top_bar_compact()
    expanded = [b.width() for b in buttons]
    assert all(w > COMPACT_WIDTH for w in expanded), "宽窗应为文字态"

    main_window.plot_widget.resize(360, 800)
    main_window._sync_top_bar_compact()
    assert all(b.is_compact() for b in buttons)
    assert all(b.width() == COMPACT_WIDTH for b in buttons)
    # 折叠只收标签，tooltip 与无障碍名保持不变
    for button in buttons:
        assert button.toolTip()
        assert button.accessibleName()

    main_window.plot_widget.resize(1400, 800)
    main_window._sync_top_bar_compact()
    assert not any(b.is_compact() for b in buttons)
    assert [b.width() for b in buttons] == expanded


def test_top_bar_keeps_32px_row_with_clearance(main_window):
    """顶栏行高保持 32px：按钮缩到 28px ＋ 上下各 2px 留白，绘图区不缩水。

    留白是为页签「当前页强调线」让路——那条线画在页签顶边，间距为 0 时
    会被读成按钮边框的一部分。
    """

    layout = main_window._top_bar_layout
    margins = layout.contentsMargins()
    assert margins.top() == 2 and margins.bottom() == 2, "顶栏上下应各留 2px"
    assert all(b.height() == 28 for b in _buttons(main_window))
    assert main_window._undo_btn.height() == 28, "撤销按钮会顶高顶栏行"
    assert main_window._redo_btn.height() == 28, "重做按钮会顶高顶栏行"
    assert layout.sizeHint().height() == 32, "顶栏行高必须仍是 32px"


def test_top_bar_button_gap_is_tight(main_window):
    """顶栏按钮间距 2px：自绘壳内缩 2px，视觉白就是 6px（原 4px 间距看着有 8px）。"""

    assert main_window._top_bar_layout.spacing() == 2


def test_template_button_carries_no_auto_restore_badge(main_window):
    """模板按钮不再挂「自动恢复」小勾（作者 2026-12-07 定）。

    那个小勾与下拉三角挤在同一条右缘窄带里打架；状态改由模板菜单里的
    可勾选项承担，故按钮上不再有任何角标。
    """

    assert main_window._template_menu_btn.indicator is False


def test_auto_restore_state_lives_in_template_menu(main_window):
    """「自动恢复」菜单项可勾选，且勾选状态 = 设置里的开关状态。"""

    action = main_window._template_menu_act_auto_restore
    assert action.isCheckable() is True
    manager = main_window.plot_config_manager.auto_save_manager
    original = manager.is_auto_save_enabled()
    try:
        manager.set_auto_save_enabled(True)
        main_window._refresh_auto_restore_state()
        assert action.isChecked() is True
        assert "自动恢复已开启" in main_window._template_menu_btn.toolTip()

        manager.set_auto_save_enabled(False)
        main_window._refresh_auto_restore_state()
        assert action.isChecked() is False
        assert "自动恢复已关闭" in main_window._template_menu_btn.toolTip()
    finally:
        manager.set_auto_save_enabled(original)
