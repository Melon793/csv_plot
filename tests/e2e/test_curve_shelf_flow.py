"""曲线暂存区端到端闭环（真实 MainWindow，offscreen）。

用户场景验收锚点：
开窗 → tab1 图里的变量入区（剪切）→ 切到 tab2 → 从暂存区拖出到目标图
→ 样式保真落地 + 状态栏播报。全程无模态。

关键隔离点由 e2e conftest 提供（sys.argv 重置 / app_settings 每例归零 /
QMessageBox 替身），本文件只补真实链路。
"""

import pytest

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QApplication

from src.ui.drag_drop import (
    build_legend_var_mimedata,
    build_shelf_mimedata,
    build_var_mimedata,
    clear_active_legend_drag,
    clear_active_shelf_drag,
    set_active_legend_drag,
    set_active_shelf_drag,
)
from tests.fixtures.data_factory import write_csv

# offscreen 手工 QDropEvent 的 mime 保活（陷阱 #2）
_keep_alive: list = []


@pytest.fixture(autouse=True)
def _guard_app_exit(monkeypatch):
    """防毒化：任何路径若调用 QApplication.exit，同进程后续用例会被 quitNow 拖死。"""
    monkeypatch.setattr(QApplication, "exit", staticmethod(lambda *a, **k: None))


def _drop(widget, mime, *, copy=False):
    _keep_alive.append(mime)
    mods = (
        Qt.KeyboardModifier.AltModifier
        if copy
        else Qt.KeyboardModifier.NoModifier
    )
    event = QDropEvent(
        QPointF(10.0, 10.0),
        Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
        mime,
        Qt.MouseButton.LeftButton,
        mods,
    )
    widget.dropEvent(event)


def test_shelf_button_gate_before_load(main_window):
    """未加载数据：暂存区按钮与胶囊同步禁用（D-A7 同一闸门）。"""
    assert main_window.curve_shelf_btn.isEnabled() is False
    capsule = main_window.plot_tabs.shelf_capsule
    assert capsule is not None
    assert capsule.isEnabled() is False


def test_open_shelf_button_shows_tool_window(loaded_window, qapp, qtbot):
    mw = loaded_window
    assert mw.curve_shelf_btn.isEnabled() is True

    capsule = mw.plot_tabs.shelf_capsule
    assert capsule.isVisible() is True
    qtbot.mouseClick(capsule, Qt.MouseButton.LeftButton)
    qapp.processEvents()

    dialog = mw.curve_shelf_if_open()
    assert dialog is not None and dialog.isVisible()
    assert mw.curve_shelf_btn.isChecked() is True
    assert capsule.isChecked() is True
    # D11：首次开窗给一次状态栏提示
    assert "暂存区已打开" in mw._message_text
    assert mw._curve_shelf_hint_shown is True
    # 非模态 + Qt.Tool：不阻塞主窗口操作
    assert dialog.isModal() is False
    assert dialog.windowFlags() & Qt.WindowType.Tool

    # 收起按钮：隐藏浮窗 + 按钮勾选态同步
    dialog.close_btn.click()
    qapp.processEvents()
    assert dialog.isVisible() is False
    assert mw.curve_shelf_btn.isChecked() is False

    # 标题栏关闭 = 隐藏单例（条目保留），不得销毁
    from src.ui.widgets.curve_shelf import ShelfEntry

    dialog.shelf.add_entry(ShelfEntry.from_name("kept"))
    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    assert dialog.isVisible() is True
    dialog.close()
    qapp.processEvents()
    assert dialog.isVisible() is False
    assert mw.curve_shelf_if_open() is dialog
    assert dialog.shelf.entry_for_name("kept") is not None


def test_minimized_shelf_restores_from_capsule(loaded_window, qapp, qtbot):
    """最小化后点胶囊必须恢复，不能停在"勾着但看不见"的死循环。"""
    mw = loaded_window
    mw.toggle_curve_shelf(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None and dialog.isVisible() is True

    dialog.showMinimized()
    qapp.processEvents()
    assert dialog.isMinimized() is True
    # 最小化即视为关：胶囊取消勾选，下一次点击语义是"打开"
    assert mw.plot_tabs.shelf_capsule.isChecked() is False

    qtbot.mouseClick(mw.plot_tabs.shelf_capsule, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert dialog.isMinimized() is False
    assert dialog.isVisible() is True
    assert mw.plot_tabs.shelf_capsule.isChecked() is True


def test_cross_page_transfer_end_to_end(loaded_window, qapp):
    mw = loaded_window
    page1 = mw.pages[0]
    pw1 = page1.plot_widgets[0].plot_widget
    assert pw1.plot_variable("speed")
    assert pw1.plot_variable("rpm")
    snapshot_color = pw1.curves["speed"].color
    assert pw1._multi_curve_manager.apply_curve_draw_mode("speed", "step-pre")
    # 模拟枚举通道自动判定的阶梯：来源应为 'auto'（经编辑器/菜单改则钉 'user'），
    # 用于验证搬运后不会被 apply 入口误钉
    pw1.curves["speed"].draw_mode_source = "auto"
    assert pw1._multi_curve_manager.apply_curve_symbol_policy("speed", "on")

    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    shelf_dialog = mw.curve_shelf_if_open()
    assert shelf_dialog is not None and shelf_dialog.isVisible()

    # 1) tab1 图内：legend → 暂存区（无修饰=剪切）
    mime = build_legend_var_mimedata(["speed"], pw1)
    set_active_legend_drag(pw1, ["speed"])
    try:
        _drop(shelf_dialog.shelf, mime)
    finally:
        clear_active_legend_drag()
    qapp.processEvents()

    assert "speed" not in pw1.curves  # 剪切：源端延迟删除已落地
    assert "rpm" in pw1.curves
    entry = shelf_dialog.shelf.entry_for_name("speed")
    assert entry is not None
    assert "已剪切 speed" in mw._message_text

    # 2) 正常点击 tab2（浮窗非模态，不阻切页）
    page2 = mw.new_page()
    assert page2 is not None
    qapp.processEvents()
    assert mw.current_page is page2
    pw2 = page2.plot_widgets[0].plot_widget

    # 3) 暂存区 → tab2 目标图（无修饰=移出）
    shelf = shelf_dialog.shelf
    keys = [entry.key]
    shelf_mime = build_shelf_mimedata(keys, ["speed"], shelf)
    set_active_shelf_drag(shelf, keys)
    try:
        _drop(pw2, shelf_mime)
    finally:
        clear_active_shelf_drag()
    qapp.processEvents()

    assert "speed" in pw2.curves
    ci = pw2.curves["speed"]
    assert ci.color == snapshot_color
    assert ci.draw_mode == "step-pre"
    assert ci.symbol_policy == "on"
    # apply 入口不会把快照来源误钉成 'user'
    assert ci.draw_mode_source == "auto"
    assert shelf.count() == 0  # 移出：条目消失
    assert "已移动 speed：暂存区 → 页2·图1" in mw._message_text


def test_return_to_origin_across_pages(loaded_window, qapp, dialog_stubs):
    """剪空原图 → 切页 → 一键退回：样式保真、不切页、空图首绘不写场景。"""
    mw = loaded_window
    page1 = mw.pages[0]
    pw1 = page1.plot_widgets[0].plot_widget
    assert pw1.plot_variable("speed")
    assert pw1.plot_variable("rpm")
    snapshot_color = pw1.curves["speed"].color
    assert pw1._multi_curve_manager.apply_curve_draw_mode("speed", "step-pre")
    pw1.curves["speed"].draw_mode_source = "auto"
    assert pw1._multi_curve_manager.apply_curve_symbol_policy("speed", "on")

    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None and dialog.isVisible()

    for name in ("speed", "rpm"):
        mime = build_legend_var_mimedata([name], pw1)
        set_active_legend_drag(pw1, [name])
        try:
            _drop(dialog.shelf, mime)
        finally:
            clear_active_legend_drag()
    qapp.processEvents()
    assert pw1.curves == {}  # 原图被剪空：退回必定走空图首绘分支
    assert dialog.shelf.count() == 2

    page2 = mw.new_page()
    qapp.processEvents()
    assert page2 is not None and mw.current_page is page2

    for row in range(dialog.shelf.count()):
        dialog.shelf.item(row).setSelected(True)
    qapp.processEvents()
    assert dialog.return_btn.isEnabled() is True

    dialog.return_btn.click()
    qapp.processEvents()

    assert set(pw1.curves) == {"speed", "rpm"}
    ci = pw1.curves["speed"]
    assert ci.color == snapshot_color
    assert ci.draw_mode == "step-pre"
    assert ci.symbol_policy == "on"
    assert ci.draw_mode_source == "auto"
    assert mw.current_page is page2  # 静默落回：不切页
    assert dialog.shelf.count() == 0
    assert "已退回 speed、rpm：暂存区 → 页1·图1" in mw._message_text
    assert not dialog_stubs["question"]
    assert not dialog_stubs["warning"]
    assert not dialog_stubs["critical"]


def test_return_after_origin_page_closed_keeps_entry(loaded_window, qapp):
    """原页关闭后退回不可执行：条目保留、按钮禁用，仍可手动拖出。"""
    mw = loaded_window
    page1 = mw.pages[0]
    pw1 = page1.plot_widgets[0].plot_widget
    assert pw1.plot_variable("speed")

    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    mime = build_legend_var_mimedata(["speed"], pw1)
    set_active_legend_drag(pw1, ["speed"])
    try:
        _drop(dialog.shelf, mime)
    finally:
        clear_active_legend_drag()
    qapp.processEvents()

    assert mw.new_page() is not None
    qapp.processEvents()
    mw.close_page(page1, confirm=False)  # e2e 的 question 替身恒为 No
    qapp.processEvents()

    entry = dialog.shelf.entry_for_name("speed")
    assert entry is not None
    assert dialog.shelf.returnable_entries() == []
    dialog.shelf.item(0).setSelected(True)
    qapp.processEvents()
    assert dialog.return_btn.isEnabled() is False
    assert dialog.shelf.count() == 1  # 不可退回不等于删条目


def test_blf_abort_restore_skips_shelf_revalidate(loaded_window, qapp):
    """BLF 取消恢复路径（_restore_curves_after_abort）数据未变，不得触发置灰。"""
    mw = loaded_window
    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None
    called = []
    dialog.revalidate_against_loader = lambda loader: called.append(1) or []

    mw.file_loader_manager._restore_curves_after_abort()
    qapp.processEvents()

    assert called == []


def _two_col_rows(n: int = 50) -> list[list]:
    return [[f"{i * 0.1:.1f}", f"{10.0 + i * 0.5:.2f}"] for i in range(n)]


def test_reload_marks_missing_shelf_entry_stale(
    loaded_window, qapp, qtbot, tmp_path, monkeypatch
):
    """reload 后：变量不在新数据 → 暂存条目置灰并播报。"""
    mw = loaded_window
    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None

    _drop(dialog.shelf, build_var_mimedata(["rpm", "speed"]))
    qapp.processEvents()
    assert dialog.shelf.entry_for_name("rpm").stale is False

    broadcasts: list[str] = []
    original_show = mw._show_status_message
    monkeypatch.setattr(
        mw,
        "_show_status_message",
        lambda message: (broadcasts.append(message), original_show(message))[1],
    )

    # 新数据只保留 time/speed：rpm 应置灰
    csv_path = tmp_path / "e2e_demo.csv"
    write_csv(
        csv_path,
        header=["time", "speed"],
        units=["s", "km/h"],
        rows=_two_col_rows(),
    )
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    version_before = mw._data_version
    mw.file_loader_manager.reload_data()
    qtbot.waitUntil(lambda: mw._data_version > version_before, timeout=5000)
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)

    assert dialog.shelf.entry_for_name("rpm").stale is True
    assert dialog.shelf.entry_for_name("speed").stale is False
    assert any("rpm 在当前数据中不存在，已置灰" in m for m in broadcasts)
    # 置灰不删条目：徽章条数必须在 reload 后保持
    assert mw.plot_tabs.shelf_capsule.count() == 2


def test_reload_empty_data_marks_all_stale(
    loaded_window, qapp, qtbot, tmp_path, monkeypatch
):
    """空数据 reload：replots_after_loading 早退，钩子仍须把全部条目置灰。

    这条用例锁定 reload 钩子必须挂在调用方（file_loader_manager），
    不能挂进 replots_after_loading 方法内部。
    """
    mw = loaded_window
    mw.curve_shelf_btn.setChecked(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    _drop(dialog.shelf, build_var_mimedata(["speed", "rpm"]))
    qapp.processEvents()

    broadcasts: list[str] = []
    original_show = mw._show_status_message
    monkeypatch.setattr(
        mw,
        "_show_status_message",
        lambda message: (broadcasts.append(message), original_show(message))[1],
    )

    # 仅表头 + 单位行：0 数据行（datalength == 0），且变量集不含暂存条目
    csv_path = tmp_path / "e2e_demo.csv"
    write_csv(
        csv_path,
        header=["time", "other"],
        units=["s", "-"],
        rows=[],
    )
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)
    version_before = mw._data_version
    mw.file_loader_manager.reload_data()
    qtbot.waitUntil(lambda: mw._data_version > version_before, timeout=5000)
    qtbot.waitUntil(lambda: not mw._is_loading_new_data, timeout=5000)

    assert dialog.shelf.entry_for_name("speed").stale is True
    assert dialog.shelf.entry_for_name("rpm").stale is True


# ---------------------------------------------------------------------------
# 入口迁移：页签栏右端胶囊（方案 A / T2）
# ---------------------------------------------------------------------------


def test_top_bar_shelf_button_is_replaced_by_capsule(loaded_window):
    from PySide6.QtWidgets import QPushButton

    mw = loaded_window
    assert mw.curve_shelf_btn is not None  # 撤入口不撤实现（回滚/兼容）
    assert mw.curve_shelf_btn.isVisible() is False
    capsule = mw.plot_tabs.shelf_capsule
    assert capsule is not None and capsule.isVisible() is True
    assert capsule.isEnabled() is True
    # top_bar 可见按钮 8 → 7（撤下的正是「暂存区」）；排除导出簇容器
    # （QPushButton 家族，仅用于布局 hint 对齐，不是用户按钮）
    visible_buttons = [
        b
        for b in mw.plot_widget.findChildren(QPushButton)
        if b.isVisible() and b is not mw._export_cluster
    ]
    assert len(visible_buttons) == 7


def test_capsule_click_toggles_window_and_state(loaded_window, qapp, qtbot):
    mw = loaded_window
    capsule = mw.plot_tabs.shelf_capsule

    qtbot.mouseClick(capsule, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None and dialog.isVisible()
    assert capsule.isChecked() is True

    qtbot.mouseClick(capsule, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert dialog.isVisible() is False
    assert capsule.isChecked() is False


def test_capsule_badge_keeps_count_when_window_closed(loaded_window, qapp):
    mw = loaded_window
    capsule = mw.plot_tabs.shelf_capsule
    mw._show_curve_shelf()
    qapp.processEvents()
    shelf = mw.curve_shelf_if_open().shelf
    _drop(shelf, build_var_mimedata(["speed", "rpm"]))
    qapp.processEvents()
    assert capsule.count() == 2

    mw.hide_curve_shelf()
    qapp.processEvents()
    # 关窗不丢计数：正是本次改造要解决的「关窗即丢」
    assert capsule.count() == 2
    assert capsule.isChecked() is False


def test_capsule_drop_forwards_without_opening(loaded_window, qapp):
    mw = loaded_window
    capsule = mw.plot_tabs.shelf_capsule
    assert mw.curve_shelf_if_open() is None

    _drop(capsule, build_var_mimedata(["speed"]))
    qapp.processEvents()

    dialog = mw.curve_shelf_if_open()
    assert dialog is not None
    assert dialog.isVisible() is False  # D-A3：落点不自动弹窗
    assert dialog.shelf.count() == 1
    assert capsule.count() == 1


def test_rebuilt_shelf_resets_capsule_count(loaded_window, qapp):
    from tests.fixtures.waits import force_delete

    mw = loaded_window
    capsule = mw.plot_tabs.shelf_capsule
    mw._show_curve_shelf()
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    _drop(dialog.shelf, build_var_mimedata(["speed"]))
    qapp.processEvents()
    assert capsule.count() == 1

    mw.hide_curve_shelf()
    force_delete(dialog)  # C++ 已析构，Python 包装器尚存：走 RuntimeError 重建分支

    rebuilt = mw.get_curve_shelf()
    assert rebuilt is not dialog
    assert capsule.count() == 0
    assert capsule.isChecked() is False
    # 重建后 entries_changed 必须重接，否则徽章永远停在 0
    _drop(rebuilt.shelf, build_var_mimedata(["rpm"]))
    qapp.processEvents()
    assert capsule.count() == 1


def test_drag_leave_reaches_capsule_only(loaded_window, qapp, monkeypatch):
    """D-A9：应用级过滤器只对胶囊放行 DragLeave，其余控件维持吞掉。"""
    from PySide6.QtGui import QDragLeaveEvent

    mw = loaded_window
    capsule = mw.plot_tabs.shelf_capsule
    capsule._set_drag_hot(True)
    assert capsule._drag_hot is True

    qapp.sendEvent(capsule, QDragLeaveEvent())
    qapp.processEvents()
    assert capsule._drag_hot is False

    # 负向对照：过滤器换成恒 True（等价修复前行为）时高亮必须卡住，
    # 证明上面的 False 真来自定向放行而不是事件根本没到
    capsule._set_drag_hot(True)
    monkeypatch.setattr(
        mw.layout_manager, "_handle_event_filter", lambda obj, ev: True
    )
    qapp.sendEvent(capsule, QDragLeaveEvent())
    qapp.processEvents()
    assert capsule._drag_hot is True
    monkeypatch.undo()

    # 非胶囊控件仍返回 True（既有行为不变，避免顺带改动其它拖拽路径）
    other = mw.plot_widgets[0]
    assert mw.eventFilter(other, QDragLeaveEvent()) is True


def test_shelf_open_is_rejected_while_loading(loaded_window, qapp, monkeypatch):
    mw = loaded_window
    monkeypatch.setattr(mw, "is_data_loading", lambda: True)
    capsule = mw.plot_tabs.shelf_capsule
    mw.plot_tabs.set_shelf_active(True)  # 模拟点按已把勾选态翻成 True

    mw.toggle_curve_shelf(True)
    qapp.processEvents()

    dialog = mw.curve_shelf_if_open()
    assert dialog is None or dialog.isVisible() is False
    assert capsule.isChecked() is False  # 拒绝后勾选态回滚


def test_shelf_default_position_anchors_below_capsule(loaded_window, qapp):
    from PySide6.QtGui import QGuiApplication

    from src.core.settings import AppSettings

    mw = loaded_window
    # offscreen 虚拟屏 800×800：先把主窗收窄，保证胶囊锚点在屏内，
    # 否则 G7 的 clamp 会把"对齐"与"完整在屏"变成互斥断言
    mw.resize(620, 600)
    mw.move(0, 0)
    qapp.processEvents()

    settings = AppSettings()
    old = settings.get_curve_shelf_geometry()
    settings.set_curve_shelf_geometry(None)
    try:
        mw._show_curve_shelf()
        qapp.processEvents()
        dialog = mw.curve_shelf_if_open()
        anchor = mw.curve_shelf_anchor_global()
        assert anchor is not None
        geo = dialog.geometry()
        assert abs(geo.right() - anchor.x()) <= 2
        assert abs(geo.top() - (anchor.y() + 6)) <= 2
        screen = QGuiApplication.screenAt(anchor) or QGuiApplication.primaryScreen()
        assert screen is not None
        assert screen.availableGeometry().contains(geo)
    finally:
        settings.set_curve_shelf_geometry(old)


def test_shelf_saved_geometry_is_restored(loaded_window, qapp):
    from tests.fixtures.waits import force_delete

    from src.core.settings import AppSettings

    mw = loaded_window
    settings = AppSettings()
    old = settings.get_curve_shelf_geometry()
    try:
        dialog = mw.get_curve_shelf()
        dialog.move(120, 140)
        dialog.show()
        qapp.processEvents()
        mw.hide_curve_shelf()  # hideEvent → 记忆几何
        force_delete(dialog)

        rebuilt = mw.get_curve_shelf()  # 走 restoreGeometry 成功分支
        qapp.processEvents()
        assert abs(rebuilt.geometry().x() - 120) <= 5
        assert abs(rebuilt.geometry().y() - 140) <= 5
    finally:
        settings.set_curve_shelf_geometry(old)


def test_shelf_hover_peek_is_off_by_default(loaded_window, qapp):
    mw = loaded_window
    mw.plot_tabs.shelf_drag_hovered.emit(True)
    qapp.processEvents()
    assert mw.curve_shelf_if_open() is None
    assert getattr(mw, "_shelf_peek_pending", False) is False


def test_shelf_hover_peek_when_enabled(loaded_window, qapp, monkeypatch):
    from src.ui import main_window as mw_module

    monkeypatch.setattr(mw_module, "_SHELF_AUTO_PEEK", True)
    mw = loaded_window
    mw.plot_tabs.shelf_drag_hovered.emit(True)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None and dialog.isVisible()
    assert mw._shelf_peek_pending is True

    # M6：信号可能连发，去重后仍只探出一次且不抛
    mw.plot_tabs.shelf_drag_hovered.emit(True)
    assert mw._shelf_peek_pending is True

    # leave 必须复位，否则一次探出后永久失效
    mw.plot_tabs.shelf_drag_hovered.emit(False)
    assert mw._shelf_peek_pending is False
    mw.plot_tabs.shelf_drag_hovered.emit(True)
    assert mw._shelf_peek_pending is True
    assert dialog.isVisible() is True


def test_shelf_shortcut_toggles_both_ways(loaded_window, qapp):
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest

    mw = loaded_window
    assert mw._shelf_shortcut.key() == QKeySequence("Ctrl+Shift+S")
    mw.activateWindow()
    qapp.processEvents()

    mods = (
        Qt.KeyboardModifier.ControlModifier
        | Qt.KeyboardModifier.ShiftModifier
    )
    QTest.keyClick(mw, Qt.Key.Key_S, mods)
    qapp.processEvents()
    dialog = mw.curve_shelf_if_open()
    assert dialog is not None and dialog.isVisible()

    QTest.keyClick(mw, Qt.Key.Key_S, mods)
    qapp.processEvents()
    assert dialog.isVisible() is False


def test_capsule_entry_full_loop_without_top_bar_button(loaded_window, qapp, qtbot):
    """§7.3 闭环：legend 多选直投胶囊 → 点胶囊开窗 → 跨页移出。

    全程从未点击 top_bar「暂存区」按钮（D-A5/D-A3 的用户路径验收）。
    """
    mw = loaded_window
    page1 = mw.pages[0]
    pw1 = page1.plot_widgets[0].plot_widget
    assert pw1.plot_variable("speed")
    assert pw1.plot_variable("rpm")
    assert pw1._multi_curve_manager.apply_curve_color("speed", "#1188cc")
    assert pw1._multi_curve_manager.apply_curve_draw_mode("speed", "step-pre")
    color_snapshot = pw1.curves["speed"].color
    capsule = mw.plot_tabs.shelf_capsule

    # 1) 从未开过窗：legend 多选 → 胶囊，一步入区
    mime = build_legend_var_mimedata(["speed", "rpm"], pw1)
    set_active_legend_drag(pw1, ["speed", "rpm"])
    try:
        _drop(capsule, mime)
    finally:
        clear_active_legend_drag()
    qapp.processEvents()

    dialog = mw.curve_shelf_if_open()
    assert dialog is not None
    assert dialog.isVisible() is False  # D-A3：落点不弹窗
    assert dialog.shelf.count() == 2
    assert capsule.count() == 2
    assert "speed" not in pw1.curves and "rpm" not in pw1.curves  # 剪切

    # 2) 点胶囊开窗 → 跨页拖出
    qtbot.mouseClick(capsule, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert dialog.isVisible() is True
    page2 = mw.new_page()
    assert page2 is not None
    qapp.processEvents()
    pw2 = page2.plot_widgets[0].plot_widget
    shelf = dialog.shelf
    keys = [e.key for e in shelf.entries]
    shelf_mime = build_shelf_mimedata(keys, ["speed", "rpm"], shelf)
    set_active_shelf_drag(shelf, keys)
    try:
        _drop(pw2, shelf_mime)
    finally:
        clear_active_shelf_drag()
    qapp.processEvents()

    assert "speed" in pw2.curves and "rpm" in pw2.curves
    assert pw2.curves["speed"].color == color_snapshot
    assert pw2.curves["speed"].draw_mode == "step-pre"
    assert shelf.count() == 0
    assert capsule.count() == 0

    # D-A5 护栏：旧按钮对象仍在但不可见
    assert mw.curve_shelf_btn is not None
    assert mw.curve_shelf_btn.isVisible() is False


def test_shelf_shortcut_ignored_before_data_loaded(main_window, qapp):
    """Ctrl+Shift+S 与 GUI 入口同闸门：无数据时按钮 disabled，快捷键忽略。"""
    from PySide6.QtTest import QTest

    mw = main_window
    assert mw.curve_shelf_btn.isEnabled() is False
    mw.activateWindow()
    qapp.processEvents()

    mods = (
        Qt.KeyboardModifier.ControlModifier
        | Qt.KeyboardModifier.ShiftModifier
    )
    QTest.keyClick(mw, Qt.Key.Key_S, mods)
    qapp.processEvents()

    assert mw.curve_shelf_if_open() is None
