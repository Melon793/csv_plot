"""减法方案 1 组件测试：顶部原生菜单切换目标、保留搜索词、主画布聚焦框与单关闭。"""

from __future__ import annotations

import types

import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QWidget

import src.ui.plot_variable_editor as ed_mod
from src.core.settings import ConfigKey
from src.ui.plot_variable_editor import PlotVariableEditorDialog
from src.ui.widgets.plot_container import PlotContainerWidget


class _FakePage:
    def __init__(
        self, title: str, rows_current: int, cols_current: int, parent=None
    ):
        self.title = title
        self.disposed = False
        self.widget = QWidget(parent)
        self.plot_layout = QGridLayout(self.widget)
        self.plot_widgets: list[PlotContainerWidget] = []
        self.rows_current = rows_current
        self.cols_current = cols_current

    def add_plot(self, pw, row: int, col: int) -> PlotContainerWidget:
        container = PlotContainerWidget(pw, parent=self.widget)
        self.plot_layout.addWidget(container, row, col)
        self.plot_widgets.append(container)
        pw.page = self
        return container


class _CaptureAction:
    def __init__(self, text: str):
        self.text = text
        self.enabled = True

    def setEnabled(self, v: bool) -> None:
        self.enabled = bool(v)


class _MenuCapture:
    last = None
    chooser = None

    def __init__(self, parent=None):
        self.actions_list: list[_CaptureAction] = []
        self.submenus: dict[str, _MenuCapture] = {}
        if not isinstance(parent, _MenuCapture):
            _MenuCapture.last = self

    def addAction(self, text: str):
        act = _CaptureAction(text)
        self.actions_list.append(act)
        return act

    def addMenu(self, title: str):
        sub = _MenuCapture(self)
        self.submenus[title] = sub
        return sub

    def addSeparator(self):
        pass

    def exec(self, _pos=None):
        if callable(_MenuCapture.chooser):
            return _MenuCapture.chooser(self)
        return None

    def deleteLater(self):
        pass


def _make_df():
    return pd.DataFrame(
        {
            "alpha": [1.0, 2.0, 3.0],
            "beta": [4.0, 5.0, 6.0],
            "gamma": [7.0, 8.0, 9.0],
        }
    )


def _clear_editor_settings(app_settings):
    for key in (
        ConfigKey.PLOT_VARIABLE_EDITOR_COLUMN_WIDTHS,
        ConfigKey.PLOT_VARIABLE_EDITOR_FIXED_COLS,
        ConfigKey.PLOT_VARIABLE_EDITOR_GEOMETRY,
    ):
        app_settings.set_value(key, "")
    app_settings.sync()


def _attach_pages(host, pages: list[_FakePage], current_page: _FakePage):
    host.pages = pages
    host._current_page = current_page
    host.page_index = lambda p: pages.index(p) if p in pages else -1
    activated: list[_FakePage] = []

    def _activate(p):
        host._current_page = p
        activated.append(p)

    host.activate_page = _activate
    return activated


@pytest.fixture()
def env(plot_factory, qapp, app_settings):
    _clear_editor_settings(app_settings)
    created: list[PlotVariableEditorDialog] = []

    def _make_plot():
        df = _make_df()
        pw = plot_factory(df)
        host = pw.window()
        host.loader = types.SimpleNamespace(var_names=list(df.columns), units={})
        host.data_validity = {}
        return pw

    def _open(pw):
        dlg = pw.open_variable_editor()
        if dlg not in created:
            created.append(dlg)
        qapp.processEvents()
        return dlg

    yield _make_plot, _open, created
    _MenuCapture.chooser = None
    for dlg in created:
        try:
            dlg._width_save_timer.stop()
            if dlg.isVisible():
                dlg.close()
            dlg.deleteLater()
        except RuntimeError:
            pass
    _clear_editor_settings(app_settings)


def test_identity_switch_button_visibility_and_native_menu(env, monkeypatch):
    make_plot, open_editor, _created = env
    pw1 = make_plot()
    pw2 = make_plot()
    host = pw1.window()

    # 单页 1×1：胶囊退回无描边纯文字，箭头隐藏
    p1 = _FakePage("page 1", 1, 1, parent=host)
    p1.add_plot(pw1, 0, 0)
    _attach_pages(host, [p1], p1)
    dlg = open_editor(pw1)
    assert not dlg.target_switch_pill.is_switchable()
    assert dlg.target_switch_pill.arrow_label.isHidden()

    # 扩展到 2 行：切换为白底描边下拉胶囊，点击弹出原生 QMenu 并切换
    p2_grid = _FakePage("page 1", 2, 1, parent=host)
    p2_grid.add_plot(pw1, 0, 0)
    p2_grid.add_plot(pw2, 1, 0)
    _attach_pages(host, [p2_grid], p2_grid)
    dlg.on_workspace_layout_changed()
    assert dlg.target_switch_pill.is_switchable()
    assert not dlg.target_switch_pill.arrow_label.isHidden()
    assert "border: 1px solid" in dlg.target_switch_pill.styleSheet()

    monkeypatch.setattr(ed_mod, "QMenu", _MenuCapture)
    _MenuCapture.chooser = lambda m: m.actions_list[0]
    dlg.target_switch_pill.click()
    assert dlg.plot_widget is pw2


def test_menu_switch_rebinds_preserving_search_commits_edit_and_activates_page(
    env, qapp, monkeypatch
):
    make_plot, open_editor, _created = env
    pw1 = make_plot()
    pw2 = make_plot()
    host = pw1.window()
    p1 = _FakePage("page 1", 1, 1, parent=host)
    p1.add_plot(pw1, 0, 0)
    p2 = _FakePage("page 2", 1, 1, parent=host)
    p2.add_plot(pw2, 0, 0)
    activated = _attach_pages(host, [p1, p2], p1)

    assert pw1.add_variable_to_plot("alpha")
    assert pw2.add_variable_to_plot("beta")

    dlg = open_editor(pw1)
    dlg.search_bar.search_edit.setText("alpha")
    dlg.search_bar._refresh_list()
    qapp.processEvents()

    # 切绑前未回车提交的 Legend 编辑自动落盘
    edit = dlg.var_table.cellWidget(0, 2)
    edit.setText("已自动提交")
    edit.setFocus()
    qapp.processEvents()

    monkeypatch.setattr(ed_mod, "QMenu", _MenuCapture)
    _MenuCapture.chooser = lambda m: m.actions_list[0]
    dlg.target_switch_pill.click()

    assert pw1.curves["alpha"].display_name == "已自动提交"
    assert dlg.plot_widget is pw2
    assert dlg.search_bar.search_edit.text() == "alpha"
    assert activated == [p2]
    assert [
        dlg.var_table.item(r, 1).data(Qt.ItemDataRole.UserRole)
        for r in range(dlg.var_table.rowCount())
    ] == ["beta"]

    # 旧 plot 变化不再串刷新
    assert pw1.add_variable_to_plot("gamma")
    qapp.processEvents()
    assert [
        dlg.var_table.item(r, 1).data(Qt.ItemDataRole.UserRole)
        for r in range(dlg.var_table.rowCount())
    ] == ["beta"]


def test_menu_switch_activates_existing_editor_for_target(env, qapp, monkeypatch):
    make_plot, open_editor, _created = env
    pw1 = make_plot()
    pw2 = make_plot()
    host = pw1.window()
    p1 = _FakePage("page 1", 2, 1, parent=host)
    p1.add_plot(pw1, 0, 0)
    p1.add_plot(pw2, 1, 0)
    _attach_pages(host, [p1], p1)

    dlg1 = open_editor(pw1)
    dlg2 = open_editor(pw2)
    assert dlg2 is not dlg1

    raised: list[int] = []
    monkeypatch.setattr(dlg2, "activateWindow", lambda: raised.append(1))
    monkeypatch.setattr(ed_mod, "QMenu", _MenuCapture)
    _MenuCapture.chooser = lambda m: m.actions_list[0]
    dlg1.target_switch_pill.click()

    # 不把 dlg1 抢改成 pw2，而是直接置前激活已有 dlg2
    assert dlg1.plot_widget is pw1
    assert dlg2.plot_widget is pw2
    assert raised == [1]


def test_rebind_syncs_pending_vars_per_plot(env, monkeypatch):
    make_plot, open_editor, _created = env
    pw1 = make_plot()
    pw2 = make_plot()
    host = pw1.window()
    p1 = _FakePage("page 1", 2, 1, parent=host)
    p1.add_plot(pw1, 0, 0)
    p1.add_plot(pw2, 1, 0)
    _attach_pages(host, [p1], p1)

    import src.ui.plot_add_coordinator as coord_mod

    fake_coord = types.SimpleNamespace(
        pending_vars_for_plot=lambda pw: {"alpha"} if pw is pw2 else {"beta"}
    )
    monkeypatch.setattr(
        coord_mod, "resolve_async_coordinator", lambda _mw, _pw: fake_coord
    )

    dlg = open_editor(pw1)
    dlg.search_bar.mark_pending("beta")
    dlg.rebind_plot(pw2)
    assert not dlg.search_bar.is_pending("beta")
    assert dlg.search_bar.is_pending("alpha")


def test_multi_window_focus_overlays_and_page_close(env, qapp):
    make_plot, open_editor, _created = env
    pw1 = make_plot()
    pw2 = make_plot()
    host = pw1.window()
    p1 = _FakePage("page 1", 2, 1, parent=host)
    c1 = p1.add_plot(pw1, 0, 0)
    c2 = p1.add_plot(pw2, 1, 0)
    _attach_pages(host, [p1], p1)

    dlg1 = open_editor(pw1)
    dlg2 = open_editor(pw2)
    assert dlg1 is not dlg2
    assert c1.is_editor_focused() is True
    assert c2.is_editor_focused() is True

    dlg2.close()
    qapp.processEvents()
    assert c1.is_editor_focused() is True
    assert c2.is_editor_focused() is False

    # 目标页 disposed → 自动关闭不留僵尸窗
    p1.disposed = True
    dlg1.on_workspace_layout_changed()
    qapp.processEvents()
    assert not dlg1.isVisible()


def test_close_button_only(env, qapp):
    make_plot, open_editor, _created = env
    pw = make_plot()
    dlg = open_editor(pw)
    assert dlg.close_btn.text() == "关闭"
    assert not hasattr(dlg, "ok_btn")
    assert not hasattr(dlg, "cancel_btn")
    dlg.close_btn.click()
    qapp.processEvents()
    assert not dlg.isVisible()
