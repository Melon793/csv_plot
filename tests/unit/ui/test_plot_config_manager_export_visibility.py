"""P1-9 回归：导出端可见性判据不得把「瞬时隐藏」当成「该格无资产」。

根因（既有偶发，基线 e2daeeb 同样复现）：新建页的子图容器「出生即隐藏」
——Qt 的**瞬时** widget 隐藏态（容器创建时父控件是可见的），要到下一个
事件循环轮次才自愈。导出端曾用 ``container.isHidden()`` 判「该格无资产」，
于是该页被**整页导成空**：曲线仍在 ``pw.curves`` 里，却整页从模板 /
auto-save 产物里静默消失（无报错、无提示）。

修复口径：页面提供 ``cell_visible``（显式行列）时**以它为唯一判据**；
页面不提供该能力（旧式替身）时才回退 ``isHidden()``。
"""
from __future__ import annotations

import types

from src.ui.plot_config_manager import PlotConfigManager


class _ManagerStub:
    """只提供 export_current_config 用到的静态成员，避免实例化 QObject。"""

    _collect_curve_identities = staticmethod(
        PlotConfigManager._collect_curve_identities
    )


def _container(var_names=(), hidden=False, invalid=()):
    return types.SimpleNamespace(
        isHidden=lambda: hidden,
        plot_widget=types.SimpleNamespace(
            curve_strategy=types.SimpleNamespace(
                get_curve_names=lambda: list(var_names),
                get_invalid_curve_names=lambda: list(invalid),
            )
        ),
    )


def _page(containers, visible_cells=(), with_cell_visible=True):
    page = types.SimpleNamespace(
        title="p",
        rows_current=1,
        cols_current=len(containers),
        grid_cols=len(containers),
        row_height_factors={},
        plot_widgets=list(containers),
    )
    if with_cell_visible:
        page.cell_visible = lambda index: index in set(visible_cells)
    return page


def _legacy_main_window(container, current_page):
    return types.SimpleNamespace(
        factor=1.0,
        offset=0.0,
        pages=[],
        current_page=current_page,
        plot_widgets=[container],
        _plot_row_current=1,
        _plot_col_current=1,
        loader=None,
    )


def test_transient_hidden_cell_is_still_exported():
    """容器处于瞬时隐藏态（isHidden=True）时，该格曲线不得被丢弃。

    修复前：``_export_page`` 见 isHidden() 即跳过 → 该页 plots 为空。
    """
    page = _page([_container(["speed"], hidden=True)], visible_cells={0})
    page_cfg = PlotConfigManager._export_page(page)
    assert [plot.curves for plot in page_cfg.plots] == [["speed"]]


def test_explicitly_invisible_cell_is_excluded():
    """反向断言：显式行列之外的格必须排除（防止把修复做成「什么都不隐藏」）。"""
    page = _page(
        [_container(["speed"]), _container(["rpm"])],
        visible_cells={0},
    )
    page_cfg = PlotConfigManager._export_page(page)
    assert [plot.curves for plot in page_cfg.plots] == [["speed"]]


def test_hidden_cell_outside_visible_grid_is_excluded():
    """既隐藏又在可见行列之外的格：同样排除（两个判据同时命中）。"""
    page = _page(
        [_container(["speed"]), _container(["rpm"], hidden=True)],
        visible_cells={0},
    )
    page_cfg = PlotConfigManager._export_page(page)
    assert [plot.curves for plot in page_cfg.plots] == [["speed"]]


def test_page_without_cell_visible_falls_back_to_is_hidden():
    """旧式替身没有 cell_visible：回退到 isHidden 口径（隐藏格仍排除）。"""
    page = _page(
        [_container(["speed"], hidden=True), _container(["rpm"])],
        with_cell_visible=False,
    )
    page_cfg = PlotConfigManager._export_page(page)
    assert [plot.curves for plot in page_cfg.plots] == [["rpm"]]


def test_legacy_export_path_prefers_cell_visible():
    """旧式替身导出分支：宿主有 current_page 时按显式行列判可见性。"""
    container = _container(["speed"], hidden=True)
    page = _page([container], visible_cells={0})
    config = PlotConfigManager.export_current_config(
        _ManagerStub(), _legacy_main_window(container, page)
    )
    assert [plot.curves for plot in config.plots] == [["speed"]]


def test_legacy_apply_path_visible_containers_follow_cell_visible():
    """旧式替身应用路径的可见容器口径同样按显式行列判（与导出端一致）。"""
    container = _container(["speed"], hidden=True)
    page = _page([container], visible_cells={0})
    mw = _legacy_main_window(container, page)
    assert PlotConfigManager._visible_containers(mw) == [container]


def test_legacy_apply_path_without_page_falls_back_to_is_hidden():
    """旧式替身应用路径：宿主没有 current_page 时回退 isHidden 口径。"""
    hidden_container = _container(["speed"], hidden=True)
    visible_container = _container(["rpm"])
    mw = _legacy_main_window(hidden_container, None)
    mw.plot_widgets = [hidden_container, visible_container]
    assert PlotConfigManager._visible_containers(mw) == [visible_container]


def test_legacy_export_path_without_page_falls_back_to_is_hidden():
    """旧式替身导出分支：宿主没有 current_page 时回退到 isHidden 口径。"""
    container = _container(["speed"], hidden=True)
    config = PlotConfigManager.export_current_config(
        _ManagerStub(), _legacy_main_window(container, None)
    )
    assert config.plots == []
