"""变量列表双击打开数值表时的延迟定位定时器生命周期测试（B-10）。"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QTableWidgetItem, QWidget

from src.ui.variable_list import MyTableWidget
from tests.fixtures.waits import flush_deferred_deletes


class _FakeTableDialog(QWidget):
    def __init__(self):
        super().__init__()
        self.scrolled: list[str] = []

    def scroll_to_column(self, var_name: str):
        self.scrolled.append(var_name)


class _FakeHost(QWidget):
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self.loader = SimpleNamespace(df=df)


def _setup_table_and_event(qtbot, monkeypatch):
    import src.ui.table_dialog as table_dialog_mod

    df = pd.DataFrame({"speed": [1.0, 2.0, 3.0]})
    host = _FakeHost(df)
    table = MyTableWidget(host)
    table.setRowCount(1)
    table.setColumnCount(1)
    item = QTableWidgetItem("speed")
    item.setData(Qt.ItemDataRole.UserRole + 1, "speed")
    table.setItem(0, 0, item)
    table.resize(200, 120)
    host.show()
    qtbot.addWidget(host)

    created: list[_FakeTableDialog] = []

    def fake_popup(var_name, series, parent=None):
        dlg = _FakeTableDialog()
        created.append(dlg)
        return dlg

    monkeypatch.setattr(table_dialog_mod.DataTableDialog, "popup", staticmethod(fake_popup))
    pos = table.visualItemRect(item).center()
    event = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        QPointF(pos),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    return host, table, event, created


def test_double_click_scrolls_alive_table_dialog(qtbot, monkeypatch):
    _host, table, event, created = _setup_table_and_event(qtbot, monkeypatch)
    table.mouseDoubleClickEvent(event)
    assert len(created) == 1
    dlg = created[0]
    qtbot.addWidget(dlg)

    qtbot.waitUntil(lambda: dlg.scrolled == ["speed"], timeout=500)


def test_double_click_cancels_scroll_when_dialog_destroyed(qtbot, monkeypatch):
    _host, table, event, created = _setup_table_and_event(qtbot, monkeypatch)
    table.mouseDoubleClickEvent(event)
    assert len(created) == 1
    dlg = created[0]
    called: list[str] = []
    orig = dlg.scroll_to_column

    def spy(var_name):
        called.append(var_name)
        return orig(var_name)

    dlg.scroll_to_column = spy
    dlg.deleteLater()
    flush_deferred_deletes()

    qtbot.wait(160)
    assert called == []
