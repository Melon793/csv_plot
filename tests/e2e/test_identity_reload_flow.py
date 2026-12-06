"""R4 换数据 / 重载身份跟随 e2e（C5）。

复用 announce 模块的 R8 自动确认桩：
- 组序对调后 ``Press_G0`` 的身份指向 ``Press_G1``，曲线应跟随且保留颜色；
- 再换回原文件应回到 ``Press_G0``，不得留下占位。
"""

from __future__ import annotations

import re

import pytest
from PySide6.QtCore import Qt

from tests.e2e.test_template_identity_announce import (
    _pw,
    auto_accept_identity_dialog,  # noqa: F401 - fixture
    mdf_files,  # noqa: F401 - fixture (mdf_window 依赖)
    mdf_window,  # noqa: F401 - fixture
)
from tests.fixtures.data_factory import write_mdf


@pytest.fixture()
def reload_files(tmp_path):
    common = dict(
        version="4.10",
        n=10,
        with_enum=True,
        with_string=False,
        with_dup_group=True,
        press_si=True,
    )
    a = write_mdf(tmp_path / "syn_a.dat", **common)
    b = write_mdf(tmp_path / "syn_b.dat", dup_group_first=True, **common)
    return a, b


def test_display_layers_show_bare_names_without_internal_suffix(
    mdf_window, mdf_files, qapp  # noqa: F811 - fixture
):
    """V5/V13：同名组加载后，变量列表与图例都显示裸名，不出现 _G。"""
    mw, load = mdf_window
    load(mdf_files[0])
    plot = _pw(mw)
    assert plot.plot_variable("Press_G0")
    assert plot.plot_variable("Press_G1")
    qapp.processEvents()

    shown = [
        mw.list_widget.item(row, 0).data(Qt.ItemDataRole.UserRole + 3)
        for row in range(mw.list_widget.rowCount())
    ]
    assert "Press" in shown
    assert not any("_G" in str(name) for name in shown)

    html = plot._multi_curve_manager._build_legend_html()
    visible = re.sub(r"<[^>]+>", "", html)
    assert visible.count("Press") >= 2
    assert "_G" not in visible


def test_reload_follows_identity_and_preserves_style(
    mdf_window, reload_files, auto_accept_identity_dialog, qapp  # noqa: F811 - fixture
):
    mw, load = mdf_window
    a, b = reload_files

    load(a)
    plot = _pw(mw)
    assert plot.plot_variable("Press_G0")
    assert plot.plot_variable("State")
    plot.curves["Press_G0"].color = "#123456"

    load(b)
    qapp.processEvents()
    plot = _pw(mw)
    assert "Press_G1" in plot.curves, "reload 后应按身份重映射到 Press_G1"
    assert "State" in plot.curves
    assert plot.curves["Press_G1"].color == "#123456", "颜色必须随键迁移"
    assert "Press_G0" not in plot.invalid_curves
    assert not (set(plot.curves) & set(plot.invalid_curves))

    load(a)
    qapp.processEvents()
    plot = _pw(mw)
    assert "Press_G0" in plot.curves, "换回原文件应回到原显示名"
    assert plot.curves["Press_G0"].color == "#123456"
    assert "Press_G1" not in plot.invalid_curves
    assert not (set(plot.curves) & set(plot.invalid_curves))
