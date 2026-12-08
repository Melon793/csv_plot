"""多绘图页 P3：重载全页解锁（R15）与模板 v2 往返（真实 MainWindow）。

设计文档 §5.5 / §6.5 / §9.2：
- reload 的拆卸/重建/解锁必须遍历所有页；隐藏页只要 ``_is_updating_data``
  或 ``updatesEnabled`` 漏复位，切过去就是白屏/冻结（显示页看不出问题）。
- 模板 v2 导出两页后必须有 ``pages`` 键，顶层 plot 字段仍保留第 1 页
  （旧版软件回退视图）；再导入后页数 / 每页曲线 / 行高 / 当前页一致。
"""

from __future__ import annotations

import json

import pytest

from PySide6.QtWidgets import QInputDialog

from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig


def _add_page_with_curve(mw, qtbot, var_name: str):
    """新建一页并画一条曲线；返回该页（仍为当前页）。"""
    page = mw.new_page()
    assert page is not None
    qtbot.waitUntil(lambda: len(page.plot_widgets) > 0, timeout=3000)
    assert page.plot_widgets[0].plot_widget.plot_variable(var_name)
    return page


def test_reload_unlocks_hidden_page_and_keeps_curves(loaded_window, qtbot):
    """R15：reload 后隐藏页也要解锁，曲线与场景保持可用。"""
    mw = loaded_window
    first = mw.current_page
    first_pw = first.plot_widgets[0].plot_widget
    assert first_pw.plot_variable("speed")

    second = _add_page_with_curve(mw, qtbot, "rpm")
    second_pw = second.plot_widgets[0].plot_widget

    # 切回第一页，让第二页在 reload 时处于隐藏态（缺陷只在隐藏页暴露）
    mw.activate_page(first)
    qtbot.waitUntil(lambda: mw.current_page is first, timeout=3000)
    assert second.widget.isHidden()
    assert second._scene_dirty is False

    # 初次加载的 50ms 收尾若还没落地，reload_data 会被入口守卫静默吃掉
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    version_before = mw._data_version
    mw.file_loader_manager.reload_data()
    qtbot.waitUntil(lambda: mw._data_version > version_before, timeout=5000)
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    # 等 _post_reload_ui_refresh 的 50ms 延迟 + 尾部 cursor 回调落地
    qtbot.wait(150)

    # 两页都必须解锁：旧实现只遍历当前页，隐藏页会永久停在 updating/禁更新
    for page in mw.pages:
        for container in page.plot_widgets:
            widget = container.plot_widget
            assert widget._is_updating_data is False, f"{page.title} 未解锁"
            assert widget.updatesEnabled() is True, f"{page.title} 未恢复更新"

    # 隐藏页的数据层也重建了：曲线存在且仍挂在场景上（白屏的前置条件）
    assert "rpm" in second_pw.curves
    assert second_pw.curves["rpm"].curve is not None
    assert second_pw.curves["rpm"].curve.scene() is not None
    assert "speed" in first_pw.curves

    # reload 期间隐藏页的 cursor/region 场景写入被推迟：这里应已置脏
    assert second._scene_dirty is True

    # 切到隐藏页：补建场景后不得再冻结
    mw.activate_page(second)
    qtbot.waitUntil(lambda: not second._scene_dirty, timeout=3000)
    assert second_pw._is_updating_data is False
    assert second_pw.updatesEnabled() is True
    assert second_pw.curves["rpm"].curve.isVisible() is True


def test_template_v2_export_apply_roundtrip(loaded_window, qtbot, monkeypatch):
    """模板 v2：两页导出有 pages 键，重新导入还原页/曲线/行高/当前页。"""
    mw = loaded_window
    first = mw.current_page
    assert first.plot_widgets[0].plot_widget.plot_variable("speed")
    first.set_row_height(0, 40)

    second = _add_page_with_curve(mw, qtbot, "rpm")
    monkeypatch.setattr(
        QInputDialog,
        "getText",
        staticmethod(lambda *args, **kwargs: ("对比页", True)),
    )
    mw._on_tab_rename_requested(mw.plot_tabs.indexOf(second.widget))
    assert second.title == "对比页"
    assert mw.current_page is second

    manager = mw.plot_config_manager
    config = manager.export_current_config(mw)
    assert len(config.pages) == 2
    assert config.active_page == 1
    assert [page_cfg.title for page_cfg in config.pages] == ["page 1", "对比页"]
    assert config.pages[0].plots[0].curves == ["speed"]
    assert config.pages[1].plots[0].curves == ["rpm"]
    assert config.pages[0].row_height_factors[0] == 40
    # 顶层 v1 字段是第 1 页的回退视图
    assert config.plots == config.pages[0].plots
    assert config.layout_rows == config.pages[0].layout_rows

    # 走一次 JSON 往返：存储层会把 int 行号键写成字符串
    payload = json.loads(json.dumps(config.to_dict()))
    assert len(payload["pages"]) == 2
    restored = PlotSessionConfig.from_dict(payload)
    assert len(restored.pages) == 2
    assert restored.active_page == 1
    assert restored.pages[0].row_height_factors == {0: 40}

    # 打乱现状：删掉第二页、清空第一页曲线、行高复原
    mw.close_page(second, confirm=False)
    assert len(mw.pages) == 1
    first.plot_widgets[0].plot_widget.clear_plot_item()
    first.set_row_height(0, 100)
    assert not first.plot_widgets[0].plot_widget.curves

    assert manager.apply_config(mw, restored) is True
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=3000)

    assert [page.title for page in mw.pages] == ["page 1", "对比页"]
    assert mw.plot_tabs.tabText(0) == "page 1"
    assert mw.plot_tabs.tabText(1) == "对比页"
    assert mw.current_page is mw.pages[1], "active_page=1 应回到第二页"
    assert mw.pages[0].get_row_height(0) == 40
    assert set(mw.pages[0].plot_widgets[0].plot_widget.curves) == {"speed"}
    # 新建页（scene=True）的曲线应直接建好
    assert set(mw.pages[1].plot_widgets[0].plot_widget.curves) == {"rpm"}

    # 隐藏页（第 1 页）只写数据层：切过去后场景补齐、曲线可见
    mw.activate_page(mw.pages[0])
    qtbot.waitUntil(lambda: not mw.pages[0]._scene_dirty, timeout=3000)
    first_pw = mw.pages[0].plot_widgets[0].plot_widget
    assert first_pw.curves["speed"].curve.isVisible() is True


def test_editor_save_preserves_all_pages(loaded_window, qtbot, tmp_path):
    """真实导出 → 编辑器保存：两页/当前页/曲线都必须落盘。"""
    from src.core.template_manager import TemplateManager
    from src.ui.dialogs.template_editor_dialog import TemplateEditorDialog

    mw = loaded_window
    first = mw.current_page
    assert first.plot_widgets[0].plot_widget.plot_variable("speed")
    second = _add_page_with_curve(mw, qtbot, "rpm")
    second.title = "对比页"
    mw.plot_tabs.setTabText(mw.plot_tabs.indexOf(second.widget), "对比页")
    assert mw.current_page is second

    config = mw.plot_config_manager.export_current_config(mw)
    manager = TemplateManager(storage_path=tmp_path / "templates")
    dialog = TemplateEditorDialog(manager, current_config=config)
    try:
        assert dialog._page_combo.count() == 2
        assert dialog._page_combo.currentIndex() == 1
        dialog._name_edit.setText("two-page-e2e")
        dialog._save_btn.click()
    finally:
        dialog.deleteLater()

    saved = next(
        template
        for template in manager.get_all_templates()
        if template.metadata.name == "two-page-e2e"
    )
    assert len(saved.config["pages"]) == 2
    assert [page["title"] for page in saved.config["pages"]] == [
        "page 1",
        "对比页",
    ]
    assert saved.config["active_page"] == 1
    assert saved.config["pages"][0]["plots"][0]["curves"] == ["speed"]
    assert saved.config["pages"][1]["plots"][0]["curves"] == ["rpm"]
    # 顶层 v1 回退视图仍保留第 1 页
    assert saved.config["plots"][0]["curves"] == ["speed"]


def test_transient_hidden_container_export_keeps_curves(loaded_window, qtbot):
    """P1-9（真实控件）：容器处于显式隐藏态时，导出不得丢该页曲线。

    新建页的子图容器「出生即隐藏」（Qt 的瞬时 widget 隐藏态，容器创建时
    父控件是可见的），要到下一个事件循环轮次才自愈。旧口径把
    ``container.isHidden()`` 当成「该格无资产」→ 该页被整页导成空，曲线从
    模板产物里静默消失（无报错、无提示）。这里用真实容器复现该瞬时态：
    曲线画好后手动 ``hide()`` 容器，导出仍须带上该页曲线。
    """
    mw = loaded_window
    first = mw.current_page
    assert first.plot_widgets[0].plot_widget.plot_variable("speed")
    second = _add_page_with_curve(mw, qtbot, "rpm")

    container = second.plot_widgets[0]
    container.hide()
    assert container.isHidden() is True

    config = mw.plot_config_manager.export_current_config(mw)
    assert len(config.pages) == 2
    assert [plot.curves for plot in config.pages[1].plots] == [["rpm"]]


def test_v1_template_still_applies_as_single_page(loaded_window, qtbot):
    """v1 旧模板（只有顶层 plots）→ 单页恢复，多开的页被收敛掉。"""
    mw = loaded_window
    first = mw.current_page
    assert first.plot_widgets[0].plot_widget.plot_variable("speed")
    _add_page_with_curve(mw, qtbot, "rpm")
    assert len(mw.pages) == 2

    payload = {
        "created_at": "2026-01-01T00:00:00",
        "layout_rows": 1,
        "layout_cols": 1,
        "time_factor": 2.0,
        "time_offset": 1.0,
        "plots": [{"curves": ["rpm"]}],
    }
    assert PlotSessionConfig.is_v2(payload) is False
    config = PlotSessionConfig.from_dict(payload)

    assert mw.plot_config_manager.apply_config(mw, config) is True
    qtbot.waitUntil(lambda: len(mw.pages) == 1, timeout=3000)
    assert mw.pages[0] is first
    assert mw.current_page is first
    assert set(first.plot_widgets[0].plot_widget.curves) == {"rpm"}
    assert mw.factor == pytest.approx(2.0)
    assert mw.offset == pytest.approx(1.0)
    # 模板的时间基准落地后，局部/全局密度必须一起刷新（50 行、index 1..50）
    expected_density = 50 / ((50 - 1) * 2.0)
    assert first.plot_widgets[0].plot_widget._max_point_density == pytest.approx(
        expected_density
    )
    assert mw._global_max_density == pytest.approx(expected_density)
    # 收敛回单页后 × 必须置灰（程序化 close_page 也走 tabRemoved 同步）
    assert not mw.plot_tabs.close_button(0).isEnabled()


@pytest.mark.full_matrix
def test_export_apply_keeps_curve_in_its_cell_when_first_cell_empty(
    loaded_window, qtbot
):
    """P1-L（上轮 P1-10）：空格子不得让模板曲线套用时前移错位。

    1×2 布局只在第 2 格画曲线，导出的 plots[0] 必须带 cell_index=1；
    清场重套后曲线应回到第 2 格、第 1 格保持为空（旧实现按 enumerate
    对位，会把曲线画进第 1 格）。

    full_matrix：e2e 默认替身把页容量钳成 1×1，撑不开 1×2 布局。
    """
    mw = loaded_window
    page = mw.current_page
    for container in page.plot_widgets:
        container.plot_widget.clear_plot_item()
    mw.layout_manager.set_plots_visible(1, 2)
    qtbot.waitUntil(lambda: len(page.plot_widgets) >= 2, timeout=3000)
    qtbot.waitUntil(lambda: page.cell_visible(1), timeout=3000)
    assert not page.plot_widgets[0].plot_widget.curves
    assert page.plot_widgets[1].plot_widget.plot_variable("speed")

    manager = mw.plot_config_manager
    config = manager.export_current_config(mw)
    page_cfg = config.pages[0]
    assert (page_cfg.layout_rows, page_cfg.layout_cols) == (1, 2)
    assert len(page_cfg.plots) == 1
    assert page_cfg.plots[0].curves == ["speed"]
    assert page_cfg.plots[0].cell_index == 1

    # JSON 往返：cell_index 必须能过序列化
    restored = PlotSessionConfig.from_dict(
        json.loads(json.dumps(config.to_dict()))
    )
    assert restored.pages[0].plots[0].cell_index == 1

    # 打乱现状：两格全清
    for container in page.plot_widgets[:2]:
        container.plot_widget.clear_plot_item()

    assert manager.apply_config(mw, restored) is True
    qtbot.waitUntil(
        lambda: bool(page.plot_widgets[1].plot_widget.curves), timeout=3000
    )
    assert set(page.plot_widgets[1].plot_widget.curves) == {"speed"}
    assert not page.plot_widgets[0].plot_widget.curves, "曲线被错位到第 1 格"


def _two_page_restore_config() -> PlotSessionConfig:
    """R7 合成模板：与现状页数/曲线均不同，便于识别静默截断和清场。"""
    config = PlotSessionConfig(time_factor=2.0, time_offset=3.0, active_page=0)
    for index in (1, 2):
        config.pages.append(
            PlotPageConfig(
                title=f"restored page {index}",
                layout_rows=1,
                layout_cols=1,
                plots=[PlotConfig(curves=["rpm"], cell_index=0)],
            )
        )
    return config


@pytest.mark.parametrize("failure_kind", ["over-limit", "new-page-failure"])
def test_r7_apply_config_reports_page_creation_failure_without_clearing_old_plot(
    loaded_window, monkeypatch, failure_kind
):
    """R7：超页数上限或 new_page 失败必须返回 False，不得截断后假成功。"""
    mw = loaded_window
    first = mw.current_page
    first_pw = first.plot_widgets[0].plot_widget
    assert first_pw.plot_variable("speed")
    assert set(first_pw.curves) == {"speed"}
    original_title = first.title
    original_factor = mw.factor
    original_offset = mw.offset

    if failure_kind == "over-limit":
        monkeypatch.setattr(mw, "MAX_PLOT_PAGES", 1)
    else:
        monkeypatch.setattr(mw, "new_page", lambda: None)

    result = mw.plot_config_manager.apply_config(mw, _two_page_restore_config())

    assert result is False
    assert mw.pages == [first]
    assert mw.current_page is first
    assert first.title == original_title
    assert set(first_pw.curves) == {"speed"}, "失败路径不得提前清掉旧图资产"
    assert mw.factor == pytest.approx(original_factor)
    assert mw.offset == pytest.approx(original_offset)


def test_template_reset_to_default_factor_recomputes_existing_pages(
    loaded_window, qtbot
):
    """模板/auto-save 从 0.1 恢复默认基准时，所有页（含新建页）都要重算。

    旧实现只在模板 factor/offset 非默认时进入重算分支；模板值恰好为 1/0 时
    整段跳过，既有页停在 0.1、复用的新页按建图时的旧基准继承，曲线 X 与
    mw.factor 永久不一致。
    """
    mw = loaded_window
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    assert mw.layout_manager.apply_time_correction(0.1, 0.0) is True

    config = PlotSessionConfig(
        time_factor=1.0,
        time_offset=0.0,
        active_page=1,
    )
    for title in ("page 1", "page 2"):
        config.pages.append(
            PlotPageConfig(
                title=title,
                layout_rows=1,
                layout_cols=1,
                plots=[PlotConfig(curves=["speed"], cell_index=0)],
            )
        )

    assert mw.plot_config_manager.apply_config(mw, config) is True
    qtbot.waitUntil(lambda: len(mw.pages) == 2, timeout=3000)
    qtbot.waitUntil(lambda: mw.current_page is mw.pages[1], timeout=3000)
    qtbot.waitUntil(lambda: mw._pending_activation is None, timeout=3000)

    assert mw.factor == pytest.approx(1.0)
    assert mw.offset == pytest.approx(0.0)
    for page in mw.pages:
        for container in page.visible_containers():
            plot_widget = container.plot_widget
            assert plot_widget.factor == pytest.approx(1.0)
            assert plot_widget.offset == pytest.approx(0.0)
            curve_info = plot_widget.curves.get("speed")
            if curve_info is not None:
                assert curve_info.x_data[-1] == pytest.approx(
                    float(mw.loader.datalength), rel=1e-6
                )
