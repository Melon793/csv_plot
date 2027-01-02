"""绘图变量编辑器 D 方案止血组件测试（去重/级联/标题/拖出拖入/右键搬运）。"""

from __future__ import annotations

import types

import pandas as pd
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QGridLayout, QLineEdit, QMessageBox, QWidget

import src.ui.plot_variable_editor as ed_mod
import src.ui.widgets.plot_widget as pw_mod
from src.core.data_types import InvalidCurveRef
from src.core.settings import ConfigKey
from src.ui.drag_drop import (
    SHELF_MIME_FORMAT,
    build_legend_var_mimedata,
    clear_active_legend_drag,
    set_active_legend_drag,
)
from src.ui.plot_variable_editor import PlotVariableEditorDialog
from src.ui.table_selection import select_table_row


class _Container(QWidget):
    def __init__(self, plot_widget):
        super().__init__()
        self.plot_widget = plot_widget


class _FakePage:
    def __init__(self, title: str, rows_current: int, cols_current: int):
        self.title = title
        self.disposed = False
        self.widget = QWidget()
        self.plot_layout = QGridLayout(self.widget)
        self.plot_widgets: list[_Container] = []
        self.rows_current = rows_current
        self.cols_current = cols_current

    def add_plot(self, pw, row: int, col: int) -> _Container:
        container = _Container(pw)
        self.plot_layout.addWidget(container, row, col)
        self.plot_widgets.append(container)
        pw.page = self
        return container


class _FakeDropEvent:
    """轻量 drop/drag 事件替身：避开 QDropEvent 平台构造差异。"""

    def __init__(self, mime_data, modifiers=Qt.KeyboardModifier.NoModifier):
        self._mime = mime_data
        self._modifiers = modifiers
        self.accepted = False
        self.ignored = False

    def mimeData(self):
        return self._mime

    def keyboardModifiers(self):
        return self._modifiers

    def acceptProposedAction(self):
        self.accepted = True

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.ignored = True

    def isAccepted(self):
        return self.accepted and not self.ignored


class _CaptureAction:
    def __init__(self, text: str):
        self.text = text
        self.enabled = True
        self._data = None
        self.triggered = types.SimpleNamespace(connect=lambda fn: None)

    def setEnabled(self, value: bool) -> None:
        self.enabled = bool(value)

    def setData(self, value) -> None:
        self._data = value

    def data(self):
        return self._data


class _MenuCapture:
    """捕获 addMenu / addAction 以验证 D4 右键菜单结构（无需弹真实菜单）。"""

    last = None
    chooser = None

    def __init__(self, parent=None):
        self.actions_list = []
        self.submenus: dict[str, _MenuCapture] = {}
        self.choose = None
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

    def actions(self):
        return list(self.actions_list)

    def exec(self, _pos=None):
        if callable(_MenuCapture.chooser):
            return _MenuCapture.chooser(self)
        return self.choose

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


def _styled_add(pw, name: str, *, color: str, display_name: str, factor: float, offset: float):
    assert pw.add_variable_to_plot(name)
    ci = pw.curves[name]
    ci.color = color
    ci.display_name = display_name
    ci.factor = factor
    ci.offset = offset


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

    def _open_direct(pw):
        dlg = PlotVariableEditorDialog(pw)
        created.append(dlg)
        qapp.processEvents()
        return dlg

    yield _make_plot, _open_direct, created
    clear_active_legend_drag()
    for dlg in created:
        try:
            dlg._width_save_timer.stop()
            if dlg.isVisible():
                dlg.close()
            dlg.deleteLater()
        except RuntimeError:
            pass
    _clear_editor_settings(app_settings)


# ---------------------------------------------------------------------------
# D1: 去重激活 + 多窗错位级联
# ---------------------------------------------------------------------------


def test_open_variable_editor_dedup_and_reopen(env, qapp):
    make_plot, _open_direct, created = env
    pw = make_plot()
    dlg1 = pw.open_variable_editor()
    created.append(dlg1)
    qapp.processEvents()
    dlg2 = pw.open_variable_editor()
    assert dlg2 is dlg1

    dlg1.close()
    qapp.processEvents()
    dlg3 = pw.open_variable_editor()
    created.append(dlg3)
    assert dlg3 is not dlg1


def test_open_variable_editor_respects_monkeypatched_fake(env, monkeypatch):
    make_plot, _open_direct, _created = env
    pw = make_plot()
    instances = []

    class _FakeDlg:
        def __init__(self, target, parent=None):
            self.target = target
            self.shown = False
            instances.append(self)

        def show_initial(self):
            self.shown = True

    monkeypatch.setattr(pw_mod, "PlotVariableEditorDialog", _FakeDlg)
    d1 = pw.open_variable_editor()
    d2 = pw.open_variable_editor()
    assert d1 is not d2
    assert len(instances) == 2
    assert d1.shown and d2.shown


def test_cascade_offsets_when_peer_visible_only(env, qapp):
    """多窗并排模型：dlg2 可见时打开 pw3 错位新开不抢占；dlg1 隐藏时不级联。"""
    make_plot, _open_direct, created = env
    pw1 = make_plot()
    host = pw1.window()
    pw2 = make_plot()
    pw3 = make_plot()
    for p in (pw2, pw3):
        p.setParent(host)

    dlg1 = pw1.open_variable_editor()
    created.append(dlg1)
    dlg1.show()
    dlg1.move(100, 100)
    dlg1.close()
    qapp.processEvents()

    # dlg1 已关闭（不可见）→ dlg2 不触发级联
    dlg2 = pw2.open_variable_editor()
    created.append(dlg2)
    qapp.processEvents()
    pos2 = dlg2.frameGeometry().topLeft()
    assert abs(pos2.x() - 100) <= 6 and abs(pos2.y() - 100) <= 6

    # dlg2 当前可见 → 打开 pw3 新开窗口且与 dlg2 错开
    dlg3 = pw3.open_variable_editor()
    created.append(dlg3)
    qapp.processEvents()
    assert dlg3 is not dlg2
    pos3 = dlg3.frameGeometry().topLeft()
    assert (
        abs(pos3.x() - pos2.x()) >= ed_mod._CASCADE_COLLISION_PX
        or abs(pos3.y() - pos2.y()) >= ed_mod._CASCADE_COLLISION_PX
    )


# ---------------------------------------------------------------------------
# D2: 窗口标题同步身份
# ---------------------------------------------------------------------------


def test_window_title_follows_identity_and_rename(env):
    make_plot, open_direct, _created = env
    pw1 = make_plot()
    page = _FakePage("page 1", rows_current=2, cols_current=1)
    page.add_plot(pw1, 0, 0)
    page.add_plot(make_plot(), 1, 0)
    _attach_pages(pw1.window(), [page], page)

    dlg = open_direct(pw1)
    assert dlg.windowTitle() == "绘图变量编辑器 — page 1 · 第 1 行"

    page.title = "扭矩测试"
    dlg.refresh_data_source()
    assert dlg.windowTitle() == "绘图变量编辑器 — 扭矩测试 · 第 1 行"

    # 无法解析身份时回退默认标题
    pw_orphan = make_plot()
    dlg_orphan = open_direct(pw_orphan)
    assert dlg_orphan.windowTitle() == "绘图变量编辑器"


# ---------------------------------------------------------------------------
# D3: 表格行拖出 + 编辑器接收 Legend / Shelf 拖入
# ---------------------------------------------------------------------------


def test_collect_drag_var_names_excludes_invalid_and_handles_multi(env):
    make_plot, open_direct, _created = env
    pw = make_plot()
    assert pw.add_variable_to_plot("alpha")
    assert pw.add_variable_to_plot("beta")
    pw.invalid_curves = {
        "missing_sig": InvalidCurveRef(var_name="missing_sig", color="#999999")
    }
    dlg = open_direct(pw)

    assert dlg._collect_drag_var_names(0) == (["alpha"], False)
    assert dlg._collect_drag_var_names(2) == ([], False)  # 占位行不可拖

    # 选中 alpha + beta（及占位行）→ 仅拖出有效曲线，batch=True
    from PySide6.QtCore import QItemSelectionModel

    sel_model = dlg.var_table.selectionModel()
    model = dlg.var_table.model()
    for r in (0, 1, 2):
        sel_model.select(
            model.index(r, 0),
            QItemSelectionModel.SelectionFlag.Select
            | QItemSelectionModel.SelectionFlag.Rows,
        )
    assert dlg._collect_drag_var_names(0) == (["alpha", "beta"], True)
    assert dlg._collect_drag_var_names(2) == ([], False)


def test_line_edit_does_not_arm_table_drag(env):
    make_plot, open_direct, _created = env
    pw = make_plot()
    assert pw.add_variable_to_plot("alpha")
    dlg = open_direct(pw)

    # 第 2 列是 Legend 名输入框，点击/移动不应武装表格拖出
    edit = dlg.var_table.cellWidget(0, 2)
    assert isinstance(edit, QLineEdit)
    col2_pos = dlg.var_table.visualItemRect(dlg.var_table.item(0, 1)).center()
    col2_pos = QPoint(dlg.var_table.columnViewportPosition(2) + 10, col2_pos.y())
    ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(col2_pos),
        QPointF(dlg.var_table.mapToGlobal(col2_pos)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    dlg.var_table.mousePressEvent(ev)
    assert dlg.var_table._drag_press_pos is None


def test_multi_select_click_without_drag_collapses_on_release(env):
    make_plot, open_direct, _created = env
    pw = make_plot()
    assert pw.add_variable_to_plot("alpha")
    assert pw.add_variable_to_plot("beta")
    dlg = open_direct(pw)

    from PySide6.QtCore import QItemSelectionModel

    model = dlg.var_table.model()
    sel = dlg.var_table.selectionModel()
    for r in (0, 1):
        sel.select(
            model.index(r, 0),
            QItemSelectionModel.SelectionFlag.Select
            | QItemSelectionModel.SelectionFlag.Rows,
        )
    pos = dlg.var_table.visualItemRect(dlg.var_table.item(0, 1)).center()
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(pos),
        QPointF(dlg.var_table.mapToGlobal(pos)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    dlg.var_table.mousePressEvent(press)
    # 按下瞬间未塌缩，便于紧接着拖出整批
    assert len(dlg._selected_valid_var_names_ordered()) == 2

    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(pos),
        QPointF(dlg.var_table.mapToGlobal(pos)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    dlg.var_table.mouseReleaseEvent(release)
    assert dlg._selected_valid_var_names_ordered() == ["alpha"]


def test_editor_to_editor_drop_move_and_alt_copy_and_self_ignore(env, qapp, monkeypatch):
    make_plot, open_direct, _created = env
    pw_src = make_plot()
    pw_dst = make_plot()
    _styled_add(
        pw_src,
        "alpha",
        color="#112233",
        display_name="自定义甲",
        factor=2.5,
        offset=-1.0,
    )
    _styled_add(
        pw_src,
        "beta",
        color="#445566",
        display_name="自定义乙",
        factor=0.5,
        offset=3.0,
    )
    dlg_src = open_direct(pw_src)
    dlg_dst = open_direct(pw_dst)

    # 禁止自拖弹窗兜底（自拖必须提前 ignore）
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("自拖不得弹窗")),
    )
    mime_self = build_legend_var_mimedata(["alpha"], pw_src)
    set_active_legend_drag(pw_src, ["alpha"], batch=False, origin="editor")
    ev_self = _FakeDropEvent(mime_self)
    dlg_src.dropEvent(ev_self)
    assert ev_self.ignored is True
    assert "alpha" in pw_src.curves
    clear_active_legend_drag()

    # Alt 复制：alpha 从 src → dst，保留完整样式且 src 保留
    mime_copy = build_legend_var_mimedata(["alpha"], pw_src)
    set_active_legend_drag(pw_src, ["alpha"], batch=False, origin="editor")
    ev_copy = _FakeDropEvent(mime_copy, modifiers=Qt.KeyboardModifier.AltModifier)
    dlg_dst.dropEvent(ev_copy)
    qapp.processEvents()
    clear_active_legend_drag()
    assert ev_copy.accepted is True
    assert "alpha" in pw_src.curves
    assert "alpha" in pw_dst.curves
    dst_alpha = pw_dst.curves["alpha"]
    assert dst_alpha.color == "#112233"
    assert dst_alpha.display_name == "自定义甲"
    assert dst_alpha.factor == pytest.approx(2.5)
    assert dst_alpha.offset == pytest.approx(-1.0)

    # 默认移动：beta 从 src → dst，src 删除（singleShot 0），dst 保留样式
    mime_move = build_legend_var_mimedata(["beta"], pw_src)
    set_active_legend_drag(pw_src, ["beta"], batch=False, origin="editor")
    ev_move = _FakeDropEvent(mime_move, modifiers=Qt.KeyboardModifier.NoModifier)
    dlg_dst.dropEvent(ev_move)
    qapp.processEvents()
    clear_active_legend_drag()
    assert ev_move.accepted is True
    assert "beta" not in pw_src.curves
    assert "beta" in pw_dst.curves
    dst_beta = pw_dst.curves["beta"]
    assert dst_beta.color == "#445566"
    assert dst_beta.display_name == "自定义乙"
    assert dst_beta.factor == pytest.approx(0.5)
    assert dst_beta.offset == pytest.approx(3.0)


def test_editor_drag_to_plot_widget_transfers(env, qapp):
    make_plot, open_direct, _created = env
    pw_src = make_plot()
    pw_dst = make_plot()
    _styled_add(
        pw_src,
        "alpha",
        color="#aa00bb",
        display_name="来自编辑器",
        factor=3.0,
        offset=1.5,
    )
    _ = open_direct(pw_src)
    mime = build_legend_var_mimedata(["alpha"], pw_src)
    set_active_legend_drag(pw_src, ["alpha"], batch=False, origin="editor")
    ev = _FakeDropEvent(mime)
    pw_dst._handle_legend_drop(ev, ["alpha"])
    qapp.processEvents()
    clear_active_legend_drag()
    assert "alpha" not in pw_src.curves
    assert "alpha" in pw_dst.curves
    ci = pw_dst.curves["alpha"]
    assert ci.color == "#aa00bb"
    assert ci.display_name == "来自编辑器"
    assert ci.factor == pytest.approx(3.0)
    assert ci.offset == pytest.approx(1.5)


def test_editor_drop_delegates_shelf_mime(env, monkeypatch):
    make_plot, open_direct, _created = env
    pw = make_plot()
    dlg = open_direct(pw)
    called = []
    monkeypatch.setattr(
        pw, "_handle_shelf_drop", lambda ev, names: called.append(list(names))
    )
    from PySide6.QtCore import QMimeData

    mime = QMimeData()
    mime.setText("alpha")
    mime.setData(SHELF_MIME_FORMAT, b'{"id": 1, "keys": ["k1"]}')
    ev = _FakeDropEvent(mime)
    dlg.dropEvent(ev)
    assert called == [["alpha"]]


# ---------------------------------------------------------------------------
# D4: 行右键「移动到子图 / 复制到子图」
# ---------------------------------------------------------------------------


def test_list_transfer_targets_includes_inactive_page_excludes_hidden(env):
    make_plot, open_direct, _created = env
    pw_a = make_plot()
    pw_b = make_plot()
    pw_hidden = make_plot()
    pw_p2 = make_plot()
    page1 = _FakePage("page 1", rows_current=2, cols_current=1)
    page1.add_plot(pw_a, 0, 0)
    page1.add_plot(pw_b, 1, 0)
    page1.add_plot(pw_hidden, 1, 1)  # col=1 >= cols_current=1 → 布局隐藏
    page2 = _FakePage("page 2", rows_current=1, cols_current=1)
    page2.add_plot(pw_p2, 0, 0)
    # 模拟非活动页隐藏状态（父页未 show）
    page2.widget.hide()
    _attach_pages(pw_a.window(), [page1, page2], page1)

    dlg = open_direct(pw_a)
    targets = dlg._list_transfer_targets()
    target_pws = [t.plot_widget for t in targets]
    assert pw_a not in target_pws
    assert pw_hidden not in target_pws
    assert pw_b in target_pws
    assert pw_p2 in target_pws


def test_large_multi_page_transfer_menu_folds_other_pages(env, monkeypatch):
    """15 页极限规模：当前页置顶平铺，其他多图页按页折叠，1×1 页直出免折叠。"""
    make_plot, open_direct, _created = env
    host = None
    pages: list[_FakePage] = []
    pw_src = None
    pw_target = None

    # page 1..14 各 4×2 = 8 格；page 15 为 1×1 单图页 → 总目标数 112 > 12
    for p_idx in range(1, 15):
        page = _FakePage(f"page {p_idx}", rows_current=4, cols_current=2)
        for r in range(4):
            for c in range(2):
                pw = make_plot()
                if host is None:
                    host = pw.window()
                else:
                    pw.setParent(host)
                page.add_plot(pw, r, c)
                if p_idx == 1 and r == 0 and c == 0:
                    pw_src = pw
                if p_idx == 2 and r == 1 and c == 1:
                    pw_target = pw
        if p_idx > 1:
            page.widget.hide()
        pages.append(page)

    page15 = _FakePage("page 15", rows_current=1, cols_current=1)
    pw_single = make_plot()
    pw_single.setParent(host)
    page15.add_plot(pw_single, 0, 0)
    page15.widget.hide()
    pages.append(page15)

    _attach_pages(host, pages, pages[0])
    _styled_add(
        pw_src,
        "alpha",
        color="#334455",
        display_name="折叠跨页",
        factor=2.0,
        offset=5.0,
    )
    dlg = open_direct(pw_src)
    monkeypatch.setattr(ed_mod, "QMenu", _MenuCapture)

    # 1) 验证折叠结构：顶层 = 7（本页）+ 1（page 15 直出）= 8 条动作 + 13 个页子菜单
    _MenuCapture.chooser = None
    select_table_row(dlg.var_table, dlg._row_of_var("alpha"))
    pos = dlg.var_table.visualItemRect(
        dlg.var_table.item(dlg._row_of_var("alpha"), 1)
    ).center()
    dlg._on_row_context_menu(pos)

    move_menu = _MenuCapture.last.submenus["移动到子图"]
    assert len(move_menu.actions_list) == 8
    assert all(a.text.startswith("page 1 ·") for a in move_menu.actions_list[:7])
    assert move_menu.actions_list[7].text == "page 15（空）"
    assert len(move_menu.submenus) == 13
    p2_menu = move_menu.submenus["page 2（8 格）"]
    assert len(p2_menu.actions_list) == 8
    assert all("page 2" not in a.text for a in p2_menu.actions_list)
    assert p2_menu.actions_list[3].text == "第 2 行 第 2 列（空）"

    # 2) 模拟点击三级子菜单中的 page 2 · (2, 2) 动作 → 实际完成搬运且样式保真
    def _pick_p2_cell(root_menu: _MenuCapture):
        return (
            root_menu.submenus["移动到子图"]
            .submenus["page 2（8 格）"]
            .actions_list[3]
        )

    _MenuCapture.chooser = _pick_p2_cell
    try:
        dlg._on_row_context_menu(pos)
    finally:
        _MenuCapture.chooser = None

    assert "alpha" not in pw_src.curves
    assert "alpha" in pw_target.curves
    ci = pw_target.curves["alpha"]
    assert ci.color == "#334455"
    assert ci.display_name == "折叠跨页"
    assert ci.factor == pytest.approx(2.0)
    assert ci.offset == pytest.approx(5.0)

    # 3) 小规模（2 页 ≤ 12 目标）仍保持平铺模式不折叠
    page2_small = _FakePage("page 2", rows_current=2, cols_current=1)
    pw_s1 = make_plot()
    pw_s2 = make_plot()
    pw_s1.setParent(host)
    pw_s2.setParent(host)
    page2_small.add_plot(pw_s1, 0, 0)
    page2_small.add_plot(pw_s2, 1, 0)
    page2_small.widget.hide()
    _attach_pages(host, [pages[0], page2_small], pages[0])
    assert pw_src.add_variable_to_plot("beta")
    dlg.load_current_curves()
    select_table_row(dlg.var_table, dlg._row_of_var("beta"))
    pos_beta = dlg.var_table.visualItemRect(
        dlg.var_table.item(dlg._row_of_var("beta"), 1)
    ).center()
    dlg._on_row_context_menu(pos_beta)
    small_move = _MenuCapture.last.submenus["移动到子图"]
    assert not small_move.submenus
    assert len(small_move.actions_list) == 9


def test_context_menu_transfer_same_page_and_cross_page(env, monkeypatch):
    make_plot, open_direct, _created = env
    pw_a = make_plot()
    pw_b = make_plot()
    pw_p2 = make_plot()
    host = pw_a.window()
    pw_b.setParent(host)
    pw_p2.setParent(host)
    page1 = _FakePage("page 1", rows_current=2, cols_current=1)
    page1.add_plot(pw_a, 0, 0)
    page1.add_plot(pw_b, 1, 0)
    page2 = _FakePage("page 2", rows_current=1, cols_current=1)
    page2.add_plot(pw_p2, 0, 0)
    _attach_pages(host, [page1, page2], page1)

    _styled_add(
        pw_a,
        "alpha",
        color="#223344",
        display_name="同页搬运",
        factor=4.0,
        offset=-2.0,
    )
    _styled_add(
        pw_a,
        "beta",
        color="#556677",
        display_name="跨页搬运",
        factor=0.25,
        offset=10.0,
    )
    dlg = open_direct(pw_a)

    # 1) 单条同页移动：alpha -> pw_b
    dlg._transfer_vars_to_plot(["alpha"], pw_b, copy=False)
    assert "alpha" not in pw_a.curves
    assert "alpha" in pw_b.curves
    assert pw_b.curves["alpha"].color == "#223344"
    assert pw_b.curves["alpha"].display_name == "同页搬运"
    assert pw_b.curves["alpha"].factor == pytest.approx(4.0)
    assert pw_b.curves["alpha"].offset == pytest.approx(-2.0)

    # 2) 跨页复制（非活动页 scene=False）：beta -> pw_p2
    dlg._transfer_vars_to_plot(["beta"], pw_p2, copy=True)
    assert "beta" in pw_a.curves
    assert "beta" in pw_p2.curves
    assert pw_p2.curves["beta"].color == "#556677"
    assert pw_p2.curves["beta"].display_name == "跨页搬运"
    assert pw_p2.curves["beta"].factor == pytest.approx(0.25)
    assert pw_p2.curves["beta"].offset == pytest.approx(10.0)

    # 3) 验证右键菜单在有效行含「移动到子图 / 复制到子图」，占位行不含
    pw_a.invalid_curves = {
        "missing_x": InvalidCurveRef(var_name="missing_x", color="#999999")
    }
    dlg.load_current_curves()
    monkeypatch.setattr(ed_mod, "QMenu", _MenuCapture)

    select_table_row(dlg.var_table, dlg._row_of_var("beta"))
    dlg._on_row_context_menu(
        dlg.var_table.visualItemRect(
            dlg.var_table.item(dlg._row_of_var("beta"), 1)
        ).center()
    )
    assert "移动到子图" in _MenuCapture.last.submenus
    assert "复制到子图" in _MenuCapture.last.submenus
    action_texts = [a.text for a in _MenuCapture.last.actions_list]
    assert "重置换算" in action_texts
    assert not any("factor=1" in t for t in action_texts)

    invalid_row = dlg._row_of_var("missing_x")
    dlg._on_row_context_menu(
        dlg.var_table.visualItemRect(dlg.var_table.item(invalid_row, 1)).center()
    )
    assert not _MenuCapture.last.submenus


def test_new_page_default_hidden_containers_still_listed(env):
    """新建页子容器在 Qt 下默认 isHidden()==True，仍须按 R0 显式行列完整列出。"""
    make_plot, open_direct, _created = env
    pw_a = make_plot()
    pw_new1 = make_plot()
    pw_new2 = make_plot()
    host = pw_a.window()
    pw_new1.setParent(host)
    pw_new2.setParent(host)

    page1 = _FakePage("page 1", rows_current=1, cols_current=1)
    page1.add_plot(pw_a, 0, 0)
    _attach_pages(host, [page1], page1)
    dlg = open_direct(pw_a)
    assert dlg._list_transfer_targets() == []

    # 模拟 new_page() 刚建完容器：尚未 show，isHidden() 均为 True
    page2 = _FakePage("page 2", rows_current=2, cols_current=1)
    c1 = page2.add_plot(pw_new1, 0, 0)
    c2 = page2.add_plot(pw_new2, 1, 0)
    c1.hide()
    c2.hide()
    assert c1.isHidden() and c2.isHidden()
    _attach_pages(host, [page1, page2], page1)

    target_pws = [t.plot_widget for t in dlg._list_transfer_targets()]
    assert target_pws == [pw_new1, pw_new2]


def test_lazy_unbuilt_page_listed_without_eager_build_and_materialized_on_pick(
    env, monkeypatch
):
    """惰性未建矩阵页：打开菜单不触发 ensure_matrix，点击搬运时按需物化。"""
    make_plot, open_direct, _created = env
    pw_a = make_plot()
    host = pw_a.window()
    page1 = _FakePage("page 1", rows_current=1, cols_current=1)
    page1.add_plot(pw_a, 0, 0)

    lazy_page = _FakePage("page 2", rows_current=2, cols_current=1)
    built_calls: list[int] = []
    lazy_pws: list[object] = []

    def _ensure_matrix():
        built_calls.append(1)
        if lazy_page.plot_widgets:
            return False
        for r in range(lazy_page.rows_current):
            pw = make_plot()
            pw.setParent(host)
            lazy_page.add_plot(pw, r, 0)
            lazy_pws.append(pw)
        return True

    def _container_at(row: int, col: int):
        if row < 0 or col < 0 or col >= lazy_page.cols_current:
            return None
        idx = row * lazy_page.cols_current + col
        return lazy_page.plot_widgets[idx] if idx < len(lazy_page.plot_widgets) else None

    lazy_page.ensure_matrix = _ensure_matrix
    lazy_page.container_at = _container_at
    _attach_pages(host, [page1, lazy_page], page1)

    _styled_add(
        pw_a,
        "alpha",
        color="#663399",
        display_name="惰性跨页",
        factor=1.5,
        offset=2.0,
    )
    dlg = open_direct(pw_a)
    monkeypatch.setattr(ed_mod, "QMenu", _MenuCapture)
    select_table_row(dlg.var_table, dlg._row_of_var("alpha"))
    pos = dlg.var_table.visualItemRect(
        dlg.var_table.item(dlg._row_of_var("alpha"), 1)
    ).center()

    # 1) 仅打开菜单：列出 2 个格位且不触发 ensure_matrix
    _MenuCapture.chooser = None
    dlg._on_row_context_menu(pos)
    assert built_calls == []
    move_menu = _MenuCapture.last.submenus["移动到子图"]
    assert [a.text for a in move_menu.actions_list] == [
        "page 2 · 第 1 行（空）",
        "page 2 · 第 2 行（空）",
    ]

    # 2) 点击第 2 行 → 按需建矩阵并完成样式保真搬运
    _MenuCapture.chooser = (
        lambda root: root.submenus["移动到子图"].actions_list[1]
    )
    try:
        dlg._on_row_context_menu(pos)
    finally:
        _MenuCapture.chooser = None

    assert built_calls == [1]
    assert len(lazy_pws) == 2
    assert "alpha" not in pw_a.curves
    target_pw = lazy_pws[1]
    assert "alpha" in target_pw.curves
    ci = target_pw.curves["alpha"]
    assert ci.color == "#663399"
    assert ci.display_name == "惰性跨页"
    assert ci.factor == pytest.approx(1.5)
    assert ci.offset == pytest.approx(2.0)
