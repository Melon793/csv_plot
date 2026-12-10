"""页签右键菜单「清空当前页」清的是当前页（§4 A 的误删防线）。"""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox


def test_menu_item_clears_current_page_not_right_clicked_page(
    loaded_window, monkeypatch, qtbot
):
    """右键非当前页时，清的仍是当前页。"""

    mw = loaded_window
    first = mw.current_page
    second = mw.new_page()
    assert second is not None
    qtbot.waitUntil(lambda: len(second.plot_widgets) > 0, timeout=3000)
    second.plot_widgets[0].plot_widget.plot_variable("rpm")
    mw.activate_page(first)
    qtbot.waitUntil(lambda: mw.current_page is first, timeout=3000)
    first.plot_widgets[0].plot_widget.plot_variable("speed")

    current_pw = first.plot_widgets[0].plot_widget
    other_pw = second.plot_widgets[0].plot_widget
    assert current_pw.curves and other_pw.curves

    answered = []

    def question(parent, title, text, buttons=None, defaultButton=None):
        answered.append((title, text, buttons, defaultButton))
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))

    # 右键「第二页」，但请求清的是当前页（第一页）
    menu = mw.plot_tabs._build_tab_menu(1)
    action = next(a for a in menu.actions() if a.text() == "清空当前页")
    action.trigger()
    menu.deleteLater()

    assert answered, "应弹出清空确认框"
    assert not current_pw.curves, "当前页应被清空"
    assert other_pw.curves, "非当前页不得被清空"
