"""R6：绘图变量编辑器裸名 + 同名来源徽标 + 底部来源提示。

口径（需求 §9.1 / §9.2）：
- 变量名列显示 `裸名 (单位)`，不泄漏 `_G`；
- 仅同名兄弟追加 `·来源` 徽标；非同名不追加；
- tooltip 给完整来源与 group，不给内部名；
- 底部提示随选择更新；Legend 占位保持默认名；
- 右键“复制内部变量名”仅进剪贴板，不改界面文本。
"""

import types

import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

import src.ui.plot_variable_editor as ed_mod
from src.core.settings import ConfigKey
from src.ui.plot_variable_editor import PlotVariableEditorDialog

NAMES = ["Press_G0", "Press_G1", "Speed_G0"]
ORIGINAL = {"Press_G0": "Press", "Press_G1": "Press", "Speed_G0": "Speed"}
UNITS = {"Press_G0": "bar", "Press_G1": "bar", "Speed_G0": "km/h"}
SOURCE = {
    "Press_G0": {"device": "DevA", "ecu": "EcuA", "group": "100ms"},
    "Press_G1": {"device": "DevB", "ecu": "EcuB", "group": "10ms"},
    "Speed_G0": {"device": "DevA", "ecu": "EcuA", "group": "100ms"},
}


class _Meta:
    def __init__(self, original_name: str, unit: str):
        self.original_name = original_name
        self.unit = unit
        self.sample_count = 428_000
        self.effective_rate_hz = 100.0


class _Loader:
    """最小身份 loader：metadata + 来源索引（接口与 MDFLazyLoader 同名）。"""

    def __init__(self):
        self.var_names = list(NAMES)
        self.units = dict(UNITS)
        self._meta = {name: _Meta(ORIGINAL[name], UNITS[name]) for name in NAMES}

    def get_metadata(self, name):
        return self._meta.get(name)

    def get_source_index(self):
        return {name: dict(info) for name, info in SOURCE.items()}


@pytest.fixture()
def editor_env(plot_factory, qapp, app_settings):
    app_settings.set_value(ConfigKey.PLOT_VARIABLE_EDITOR_COLUMN_WIDTHS, "")
    app_settings.set_value(ConfigKey.PLOT_VARIABLE_EDITOR_FIXED_COLS, "")
    app_settings.set_value(ConfigKey.PLOT_VARIABLE_EDITOR_GEOMETRY, "")
    df = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in NAMES})
    pw = plot_factory(df)
    host = pw.window()
    host.loader = _Loader()
    host.data_validity = {}
    pw.units = dict(UNITS)
    for name in NAMES:
        assert pw.add_variable_to_plot(name)
    dlg = PlotVariableEditorDialog(pw)
    qapp.processEvents()
    yield dlg, pw
    dlg._width_save_timer.stop()
    if dlg.isVisible():
        dlg.close()
    dlg.deleteLater()


def _row(dlg, var_name: str) -> int:
    row = dlg._row_of_var(var_name)
    assert row is not None
    return row


def _name_text(dlg, var_name: str) -> str:
    return dlg.var_table.item(_row(dlg, var_name), 1).text()


class _FakeAction:
    def __init__(self, text: str):
        self.text = text
        self._data = None
        self.triggered = types.SimpleNamespace(connect=lambda fn: None)

    def setData(self, value):
        self._data = value

    def data(self):
        return self._data

    def setEnabled(self, _enabled):
        pass


class _CopyMenu:
    """右键菜单替身：exec 直接返回“复制内部变量名”动作。"""

    def __init__(self, parent=None):
        self._acts = []

    def addAction(self, text: str):
        action = _FakeAction(text)
        self._acts.append(action)
        return action

    def addSeparator(self):
        pass

    def actions(self):
        return list(self._acts)

    def exec(self, _pos=None):
        return next(a for a in self._acts if a.text == "复制内部变量名")

    def deleteLater(self):
        pass


def test_same_name_rows_show_distinct_source_badges(editor_env):
    dlg, _pw = editor_env
    text0 = _name_text(dlg, "Press_G0")
    text1 = _name_text(dlg, "Press_G1")

    assert text0.startswith("Press (bar)")
    assert text1.startswith("Press (bar)")
    assert " ·EcuA" in text0 and " ·EcuB" in text1
    assert text0 != text1
    assert "_G" not in text0 + text1


def test_unique_name_has_no_source_badge(editor_env):
    dlg, _pw = editor_env
    text = _name_text(dlg, "Speed_G0")
    assert text == "Speed (km/h)"


def test_tooltip_has_source_but_no_internal_name(editor_env):
    dlg, _pw = editor_env
    tip = dlg.var_table.item(_row(dlg, "Press_G1"), 1).toolTip()
    assert "Press" in tip
    assert "EcuB" in tip
    assert "10ms" in tip
    assert "_G" not in tip


def test_legend_placeholder_uses_bare_default_name(editor_env):
    dlg, _pw = editor_env
    edit = dlg.var_table.cellWidget(_row(dlg, "Press_G0"), 2)
    assert edit.placeholderText() == "Press (bar)"
    assert "_G" not in edit.placeholderText()
    # tooltip 追加来源行，同样不含内部名
    assert "EcuA" in edit.toolTip()
    assert "_G" not in edit.toolTip()


def test_selection_info_reports_full_source(editor_env):
    dlg, _pw = editor_env
    dlg.var_table.selectRow(_row(dlg, "Press_G0"))
    dlg.on_selection_changed()

    text = dlg.info_label.text()
    assert text.startswith("Press")
    for expected in ("EcuA", "100ms", "100 Hz", "428k 点"):
        assert expected in text
    assert "_G" not in text
    assert dlg.info_label.toolTip() == text


def test_selection_info_clears_to_hint(editor_env):
    dlg, _pw = editor_env
    dlg.var_table.selectRow(_row(dlg, "Press_G0"))
    dlg.on_selection_changed()
    dlg.var_table.clearSelection()
    dlg.on_selection_changed()
    assert dlg.info_label.text() == dlg._info_hint


def test_copy_internal_name_goes_to_clipboard_only(editor_env, monkeypatch):
    dlg, _pw = editor_env
    monkeypatch.setattr(ed_mod, "QMenu", _CopyMenu)
    row = _row(dlg, "Press_G0")
    dlg._on_row_context_menu(
        dlg.var_table.visualItemRect(dlg.var_table.item(row, 1)).center()
    )

    assert QApplication.clipboard().text() == "Press_G0"
    # 界面仍显示裸名，不因复制变成内部名
    assert "_G" not in _name_text(dlg, "Press_G0")


def test_operations_still_use_internal_key(editor_env):
    dlg, pw = editor_env
    row = _row(dlg, "Press_G0")
    item = dlg.var_table.item(row, 1)
    assert item.data(Qt.ItemDataRole.UserRole) == "Press_G0"

    edit = dlg.var_table.cellWidget(row, 2)
    edit.setText("我的压力")
    dlg._on_legend_name_changed("Press_G0", edit)
    assert pw.curves["Press_G0"].display_name == "我的压力"
    assert pw.curves["Press_G1"].display_name == ""
