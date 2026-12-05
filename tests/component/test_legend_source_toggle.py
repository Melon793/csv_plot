"""R7：图例来源标签开关。

口径（需求 §10 / 施工计划 C8）：
- 默认图例显示 `裸名 (单位)`，不追加来源；
- 开关开启后仅“同名兄弟”（裸名计数 > 1）追加来源短标签；
- 手动 display_name 整串替换，不受来源开关影响；
- 失效占位显示 `裸名（缺失）`，任何状态下都不泄漏 `_G`；
- 菜单入口为可勾选动作，切换即持久化并重绘图例。
"""

import re
import types

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from src.core.data_types import InvalidCurveRef
from src.core.settings import ConfigKey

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
        self.sample_count = 1000
        self.effective_rate_hz = 100.0


class _Loader:
    def __init__(self):
        self.var_names = list(NAMES)
        self.units = dict(UNITS)
        self._meta = {name: _Meta(ORIGINAL[name], UNITS[name]) for name in NAMES}

    def get_metadata(self, name):
        return self._meta.get(name)

    def get_source_index(self):
        return {name: dict(info) for name, info in SOURCE.items()}


@pytest.fixture()
def legend_env(plot_factory, qapp):
    df = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in NAMES})
    pw = plot_factory(df)
    host = pw.window()
    host.loader = _Loader()
    host._legend_append_source = False
    pw.units = dict(UNITS)
    for name in NAMES:
        assert pw.add_variable_to_plot(name)
    return pw, host


def _html(pw) -> str:
    return pw._multi_curve_manager._build_legend_html()


def _visible_text(html: str) -> str:
    """去掉标签与锚点属性：``_G`` 只允许出现在 href 内部键里。"""
    return re.sub(r"<[^>]+>", "", html)


def test_default_legend_has_bare_name_without_source(legend_env):
    pw, _host = legend_env
    html = _html(pw)
    assert "Press (bar)" in html
    assert "Speed (km/h)" in html
    assert "EcuA" not in _visible_text(html)
    assert "EcuB" not in _visible_text(html)
    assert "_G" not in _visible_text(html)


def test_toggle_appends_source_for_same_name_only(legend_env):
    pw, host = legend_env
    host._legend_append_source = True
    html = _html(pw)
    visible = _visible_text(html)
    assert "Press (bar) ·EcuA · DevA" in visible
    assert "Press (bar) ·EcuB · DevB" in visible
    assert "Speed (km/h) ·" not in visible
    assert "_G" not in visible


def test_manual_display_name_is_verbatim(legend_env):
    pw, host = legend_env
    host._legend_append_source = True
    pw.curves["Press_G0"].display_name = "我的压力"
    html = _html(pw)
    assert "我的压力" in html
    assert "我的压力 ·" not in html


def test_invalid_placeholder_never_leaks_internal_name(legend_env):
    pw, host = legend_env
    host._legend_append_source = True
    pw.invalid_curves["Ghost_G0"] = InvalidCurveRef(
        var_name="Ghost_G0", display_name="", color="#123456"
    )
    visible = _visible_text(_html(pw))
    assert "Ghost（缺失）" in visible
    assert "_G" not in visible


@pytest.fixture()
def isolated_settings(qapp, app_settings, monkeypatch, tmp_path):
    monkeypatch.setenv("CSV_PLOT_CONFIG_DIR", str(tmp_path / "config"))
    from src.core.settings import AppSettings

    AppSettings._reset_for_tests()
    settings = AppSettings()
    settings.set_legend_append_source_enabled(False)
    settings.sync()
    yield settings
    AppSettings._reset_for_tests()


def test_menu_action_toggles_and_persists(isolated_settings, monkeypatch, qapp):
    import src.ui.main_window as main_window_mod

    for name in (
        "PLOT_ROW_MAX_DEFAULT",
        "PLOT_COL_MAX_DEFAULT",
        "PLOT_ROW_CURRENT_DEFAULT",
        "PLOT_COL_CURRENT_DEFAULT",
    ):
        monkeypatch.setattr(main_window_mod, name, 1)
    monkeypatch.setattr("sys.argv", ["csv_plot_legend_source_test"])
    mw = main_window_mod.MainWindow()
    try:
        action = mw._template_menu_act_legend_source
        assert action.text() == "图例附加来源标签"
        assert action.isCheckable()
        assert not action.isChecked()
        assert not mw._legend_append_source

        action.trigger()
        assert action.isChecked()
        assert mw._legend_append_source
        assert isolated_settings.is_legend_append_source_enabled()

        action.trigger()
        assert not mw._legend_append_source
        assert not isolated_settings.is_legend_append_source_enabled()
    finally:
        mw.close()
        QApplication.processEvents()


def test_setting_default_is_off(app_settings):
    assert not app_settings.get_value(ConfigKey.LEGEND_APPEND_SOURCE, False, type=bool)
