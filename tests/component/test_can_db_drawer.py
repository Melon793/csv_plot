"""CanDbDrawer 组件测试（§6.4）：库清单表、body 一次成型、动作转发。

三条约束各钉一处：

* **banner 归属** —— 从构造起就是抽屉的子控件（「先无 parent、开时 setParent」
  会在桌面上浮一条 44px 彩条，而旧断言的 ``isHidden()`` 看不见这种形态）；
* **body 只建一次** —— ``open_for()`` 重复调用后 banner 仍是活对象（基类
  ``set_body`` 会对旧 body 子控件 ``deleteLater``，重建一次就是死包装器）；
* **动作转发** —— 页脚「重选数据库…」与 banner 的两个入口都先把抽屉收掉，
  再把动作交给 ``file_loader_manager``（Popup 不能压在模态框上）。
"""

from __future__ import annotations

import os

from PySide6.QtCore import QPoint, QRect
from PySide6.QtWidgets import QApplication

from src.core.config import BLF_DB_COLOR_ERROR, BLF_DB_COLOR_OK, BLF_DB_COLOR_WARN
from src.data.blf_loader import BLFLazyLoader
from src.data.can_database import DbFileReport
from src.ui.widgets.elided_label import ElidedLabel
from src.ui.widgets.status_drawer import CanDbDrawer, _can_db_status
from tests.fixtures.data_factory import write_blf_pair, write_dbc


def _frame(can_id=0x1A0, name="EngineData", sig="Speed", factor=1.0):
    return {
        "name": name,
        "can_id": can_id,
        "size": 8,
        "cycle_ms": 20,
        "sender": "ECU",
        "signals": (
            {
                "name": sig,
                "start": 0,
                "size": 16,
                "order": "intel",
                "factor": factor,
                "offset": 0.0,
                "minimum": 0.0,
                "maximum": 1000.0,
                "unit": "rpm",
                "sweep": 10,
            },
        ),
    }


# ---------------------------------------------------------------------------
# _can_db_status：三态词与配色（镜像选库框）
# ---------------------------------------------------------------------------

def test_the_status_word_mirrors_the_selector_and_colors_by_severity():
    assert _can_db_status(
        DbFileReport(path="a.dbc", ok=True, frame_count=3, signal_count=9)
    ) == ("✔ 已使用", BLF_DB_COLOR_OK)
    assert _can_db_status(
        DbFileReport(path="a.dbc", ok=True, frame_count=0)
    ) == ("⚠ 无 CAN 报文", BLF_DB_COLOR_WARN)
    text, color = _can_db_status(
        DbFileReport(path="a.dbc", ok=False, error="第一行\n第二行细节")
    )
    assert text == "✖ 解析失败: 第一行" and color == BLF_DB_COLOR_ERROR


# ---------------------------------------------------------------------------
# 开机形态与 body 复用
# ---------------------------------------------------------------------------

def test_the_eager_drawer_stays_hidden_until_first_open(blf_flow):
    host, _manager, _threads = blf_flow
    drawer = host._can_db_drawer
    assert drawer.isHidden() is True
    # 还没贴过任何状态栏：_anchor_bar 只由 open_above() 赋值
    assert drawer._anchor_bar is None
    assert host.can_db_banner.window() is drawer


def test_open_for_three_times_never_rebuilds_the_body(blf_flow, tmp_path):
    host, manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0,))
    drawer = host._can_db_drawer
    banner = host.can_db_banner
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc)])
    try:
        host.loader = loader
        host.resize(900, 640)
        host.show()
        QApplication.processEvents()
        for _ in range(3):
            assert drawer.open_for(host) is True
        # 三态刷新仍能落到 banner 上：旧实现（每次 set_body）在这一步
        # RuntimeError —— 第二次开抽屉起 banner 就是死包装器
        manager._update_can_db_ui()
        assert banner.isHidden() is False
        assert banner.window() is drawer
        assert drawer.table.rowCount() == len(loader.database.reports)
    finally:
        host.close()
        loader.close()


def test_the_table_mirrors_reports_including_the_failed_file(blf_flow, tmp_path):
    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0,))
    # 坏文件必须真的解析不了：canmatrix 对垃圾 .dbc 是宽容的（读成 0 报文
    # 的"成功"），垃圾 .arxml 才会抛 XMLSyntaxError 落进 report.error
    broken = tmp_path / "broken.arxml"
    broken.write_text("NOT XML AT ALL\n", encoding="utf-8")
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc), str(broken)])
    try:
        host.loader = loader
        reports = loader.database.reports
        assert [r.ok for r in reports] == [True, False], "样本必须先好后坏"
        host._can_db_drawer._refresh(host)
        table = host._can_db_drawer.table
        assert table.rowCount() == 2
        assert table.item(0, 1).text() == os.path.basename(str(dbc))
        assert table.item(0, 1).toolTip() == str(dbc), "全路径留 tooltip"
        assert table.item(0, 2).text() == "DBC"
        assert table.item(0, 3).text() == (
            f"{reports[0].frame_count} / {reports[0].signal_count}"
        )
        assert table.item(0, 4).text() == "", "无备注时备注列为空"
        assert table.item(0, 5).text() == "✔ 已使用"
        assert table.item(1, 1).text() == os.path.basename(str(broken))
        assert table.item(1, 2).text() == "ARXML"
        assert table.item(1, 5).text().startswith("✖ 解析失败")
        assert table.item(1, 5).toolTip(), "失败原因要能悬停看到"
    finally:
        loader.close()
    # 行数回落也走同一张表（重新打开时 _refresh 再次跑）
    host.loader = None
    host._can_db_drawer._refresh(host)
    assert host._can_db_drawer.table.rowCount() == 0


def test_channel_table_reports_actual_match_per_bus(blf_flow, tmp_path):
    host, _manager, _threads = blf_flow
    blf, dbc_full = write_blf_pair(tmp_path, n=20, buses=(0, 1))
    chassis = write_dbc(tmp_path / "chassis.dbc", [_frame(can_id=0x1A0)])
    loader = BLFLazyLoader(
        str(blf),
        db_paths=[str(dbc_full), str(chassis)],
        bindings={0: frozenset({str(dbc_full)}), 1: frozenset({str(chassis)})},
        aliases={0: "动力CAN"},
    )
    try:
        loader.error_frames[9] = 3
        loader.truncated = True
        host.loader = loader
        drawer = host._can_db_drawer
        drawer._refresh(host)

        assert drawer.channel_table.rowCount() == 3
        assert drawer.channel_table.item(0, 0).text() == "CAN1 动力CAN"
        assert drawer.channel_table.item(0, 1).text() == os.path.basename(
            str(dbc_full)
        ), "唯一绑定库直接显示库名，不再只给计数"
        assert drawer.channel_table.item(0, 2).text() == "4 / 4"
        assert drawer.channel_table.item(0, 3).text() == "20 / 20"
        assert drawer.channel_table.item(1, 2).text() == "1 / 5"
        assert drawer.channel_table.item(1, 3).text() == "5 / 24"
        assert drawer.channel_table.item(2, 3).text() == "仅错误帧 3"
        assert drawer.channel_table.item(2, 1).text() == "全部库（2）"
        assert "BLF 共 3 路 CAN" in drawer.match_summary.text()
        assert "25 / 44 帧有数据库定义（56.8%）" in drawer.match_summary.text()
        assert "帧有数据库定义" in drawer.match_summary.text()
        assert "仅统计已扫描的" in drawer.match_summary.text()
        assert "错误帧 3" in drawer.match_summary.text()
        assert isinstance(drawer.match_summary, ElidedLabel)
        assert "font-size" not in drawer.match_summary.styleSheet()
        assert drawer.db_toggle.text() == "展开已加载数据库（2）"
        assert drawer.db_toggle.isCheckable() is False
        assert drawer._database_list_expanded is False
        assert drawer.table.isHidden() is True
        drawer.db_toggle.click()
        assert drawer.table.isHidden() is False
        assert drawer.db_toggle.text() == "收起已加载数据库（2）"
    finally:
        loader.close()


def test_single_database_pool_shows_its_name_in_channel_table(blf_flow, tmp_path):
    """池里只有一个库：绑定库列直接署名，不再显示「全部库（1）」。"""
    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0,))
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc)])
    try:
        host.loader = loader
        drawer = host._can_db_drawer
        drawer._refresh(host)
        assert drawer.channel_table.item(0, 1).text() == os.path.basename(
            str(dbc)
        )
    finally:
        loader.close()


def test_bound_library_missing_from_loaded_set_falls_back_to_count(
    blf_flow, tmp_path
):
    """唯一绑定库已不在已加载列表时，名字会让人误以为在生效 → 回退计数。"""
    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0,))
    missing = tmp_path / "gone.dbc"
    loader = BLFLazyLoader(
        str(blf),
        db_paths=[str(dbc)],
        bindings={0: frozenset({str(missing)})},
    )
    try:
        host.loader = loader
        drawer = host._can_db_drawer
        drawer._refresh(host)
        item = drawer.channel_table.item(0, 1)
        assert item.text() == "1 个库"
        assert "gone.dbc" in item.toolTip(), "缺失的绑定库仍要在 tooltip 里可见"
    finally:
        loader.close()


def test_expanding_database_list_repositions_without_overlap(blf_flow, tmp_path):
    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0, 1))
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc)])
    try:
        host.loader = loader
        host.resize(900, 640)
        host.show()
        QApplication.processEvents()
        drawer = host._can_db_drawer
        assert drawer.open_for(host) is True
        QApplication.processEvents()
        collapsed_height = drawer.height()

        drawer.db_toggle.click()
        QApplication.processEvents()

        assert drawer.height() > collapsed_height
        assert drawer.height() == drawer.sizeHint().height(), (
            "窗口够高时抽屉高度应正好等于内容高度（不能留空档也不能裁切）"
        )
        channel_rect = QRect(
            drawer.channel_table.mapTo(drawer, QPoint(0, 0)),
            drawer.channel_table.size(),
        )
        database_rect = QRect(
            drawer.table.mapTo(drawer, QPoint(0, 0)), drawer.table.size()
        )
        assert not channel_rect.intersects(database_rect)

        drawer.db_toggle.click()
        QApplication.processEvents()
        assert drawer.height() == collapsed_height
        assert drawer.table.isHidden() is True
    finally:
        host.close()
        loader.close()


def test_database_list_stays_collapsed_when_window_is_too_short(blf_flow, tmp_path):
    """窗口高度不够时不允许展开库清单（而不是展开后被裁切）。

    高度阈值随平台字体/行高不同（macOS 与 Windows 的可用空间差几十 px），
    所以这里不写死窗口高度，而是**逐步压缩到折叠态刚好放得下**，再断言
    展开被拦下。
    """
    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0, 1))
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc)])
    try:
        host.loader = loader
        host.resize(900, 640)
        host.show()
        QApplication.processEvents()
        drawer = host._can_db_drawer

        for height in range(640, 120, -10):
            host.resize(900, height)
            QApplication.processEvents()
            if not drawer.open_for(host):
                break
            smallest = height
        else:
            smallest = None
        assert smallest is not None, "任何高度都放不下折叠态抽屉"
        host.resize(900, smallest)
        QApplication.processEvents()
        assert drawer.open_for(host) is True

        drawer.db_toggle.click()
        QApplication.processEvents()

        assert drawer.isHidden() is False
        assert drawer._database_list_expanded is False
        assert drawer.table.isHidden() is True
        assert drawer.db_toggle.text() == "展开已加载数据库（1）"
    finally:
        host.close()
        loader.close()


def test_the_note_column_mirrors_the_user_remark(blf_flow, tmp_path):
    """抽屉的备注列是只读回显：写入口在选库对话框，这里只验证命中与 tooltip。"""
    from src.core.settings import AppSettings

    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0,))
    AppSettings().set_blf_db_note(str(dbc), "动力总成主库")
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc)])
    try:
        host.loader = loader
        host._can_db_drawer._refresh(host)
        table = host._can_db_drawer.table
        assert table.item(0, 4).text() == "动力总成主库"
        assert table.item(0, 4).toolTip() == "动力总成主库", "长备注悬停可读全文"
        assert table.item(0, 5).text() == "✔ 已使用"
    finally:
        loader.close()
        AppSettings().set_blf_db_note(str(dbc), "")


def test_long_database_names_keep_the_action_buttons_inside_the_drawer(
    blf_flow, tmp_path
):
    """长库名不得把抽屉内容顶出 600 px。

    内容区不横向滚动（页脚是常驻操作区），body 最小宽一旦超过抽屉宽度，
    右侧「重选…」入口与表格后几列就被裁出视口 —— 用户会以为「换库功能
    被去掉了」（真身还在，只是看不见）。
    """
    host, _manager, _threads = blf_flow
    blf, dbc = write_blf_pair(tmp_path, n=20, buses=(0,))
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc)])
    try:
        host.loader = loader
        host.resize(1200, 700)
        host.show()
        QApplication.processEvents()

        drawer = host._can_db_drawer
        assert drawer.open_for(host) is True
        QApplication.processEvents()

        names = [f"DEMO_{i:02d}_" + "x" * 40 + ".dbc" for i in range(7)]
        host.can_db_banner.show_normal(
            db_count=len(names), frame_count=683,
            signal_count=11744, db_names=names,
        )
        QApplication.processEvents()

        scroll = drawer._root.itemAt(0).widget()
        body = scroll.widget()
        assert body.minimumSizeHint().width() <= drawer.width(), (
            "body 最小宽超过抽屉宽度 → 右侧动作按钮会被裁出视口"
        )

        def right_edge(widget):
            pos = widget.mapTo(drawer, QPoint(0, 0))
            return pos.x() + widget.width()

        assert right_edge(drawer.reselect_btn) <= drawer.width()
        assert right_edge(drawer.banner.reselect_btn) <= drawer.width()

        drawer.db_toggle.click()
        QApplication.processEvents()
        assert drawer._database_list_expanded is True, (
            "展开被回滚（窗口太矮），下面的宽度断言就白测了"
        )
        # 展开后内容变高 → 纵向滚动条出现 → 视口变窄；滚动区不会立刻把
        # widget 缩回来，等布局落定（抽屉自己的重定位路径）再断言宽度关系
        drawer._activate_content_layout()
        QApplication.processEvents()
        assert drawer.table.width() <= scroll.viewport().width()
    finally:
        host.close()
        loader.close()


# ---------------------------------------------------------------------------
# 动作转发：先收抽屉，再交给 manager
# ---------------------------------------------------------------------------

def test_view_unmatched_closes_the_drawer_first(blf_flow):
    host, manager, _threads = blf_flow
    manager.show_can_unmatched = lambda: host.drawer_events.append("show_unmatched")
    drawer = host._can_db_drawer
    drawer.show()
    QApplication.processEvents()
    drawer._on_view_unmatched()
    assert host.drawer_events == ["close_drawers", "show_unmatched"]
    assert drawer.isHidden() is True, "Popup 不许压在模态详情表上"


def test_both_reselect_entrances_close_the_drawer_first(blf_flow):
    host, manager, _threads = blf_flow
    manager.reselect_can_database = lambda: host.drawer_events.append("reselect")
    drawer = host._can_db_drawer
    drawer.show()
    drawer.reselect_btn.click()
    assert host.drawer_events == ["close_drawers", "reselect"]
    assert drawer.isHidden() is True
    # banner 头的「重选…」是同一落点
    host.drawer_events.clear()
    drawer.show()
    host.can_db_banner.reselect_btn.click()
    assert host.drawer_events == ["close_drawers", "reselect"]


# ---------------------------------------------------------------------------
# R-16⑤：字符串派发已移除 + 注入式回调
# ---------------------------------------------------------------------------

def test_string_dispatch_helper_is_gone():
    """`_forward(manager_method)` 字符串派发必须彻底移除。"""
    assert not hasattr(CanDbDrawer, "_forward")


def test_injected_callbacks_close_drawer_first_and_bypass_manager(blf_flow):
    host, manager, _threads = blf_flow
    manager.reselect_can_database = lambda: host.drawer_events.append("manager_reselect")
    manager.show_can_unmatched = lambda: host.drawer_events.append("manager_unmatched")
    original = host._can_db_drawer
    drawer = CanDbDrawer(
        host,
        on_reselect=lambda: host.drawer_events.append("cb_reselect"),
        on_view_unmatched=lambda: host.drawer_events.append("cb_unmatched"),
    )
    # 让宿主的收抽屉路径收的是这一扇（真窗口收的是「所有抽屉」）
    host._can_db_drawer = drawer
    try:
        drawer.show()
        drawer._on_reselect()
        assert host.drawer_events == ["close_drawers", "cb_reselect"]
        assert drawer.isHidden() is True

        host.drawer_events.clear()
        drawer.show()
        drawer._on_view_unmatched()
        assert host.drawer_events == ["close_drawers", "cb_unmatched"]
        assert drawer.isHidden() is True
    finally:
        host._can_db_drawer = original
        drawer.hide()
        drawer.deleteLater()


def test_standalone_drawer_without_host_hides_itself_and_hits_callback(qapp):
    events: list[str] = []
    drawer = CanDbDrawer(
        None,
        on_reselect=lambda: events.append("reselect"),
        on_view_unmatched=lambda: events.append("unmatched"),
    )
    try:
        drawer._on_reselect()
        drawer._on_view_unmatched()
        assert events == ["reselect", "unmatched"]
        assert drawer.isHidden() is True, "无宿主时只收自己"
    finally:
        drawer.deleteLater()
