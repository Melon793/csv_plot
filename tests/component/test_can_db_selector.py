"""CanDatabaseSelectorDialog 的组件测试（方案 §5.2 + §8 的 component 层）。

覆盖的是**交互态与优先级语义**，不是 canmatrix 能不能解析某个文件（那部分
见 ``tests/unit/data/test_can_database.py``）：

* 空列表 / 全失败时「导入」禁用，且提示语区分「还没加文件」与「加了但没用」
* 坏文件标红**但不阻断**好文件（§5.2 的容错承诺）
* 列表顺序即优先级：↑/↓ 调序真的会换掉 first-match-wins 的赢家
* 拖入非 ``.dbc`` / ``.arxml`` 被拒
* 记忆命中但文件缺失（§5.1 的 C 路径）：标红 + 顶部黄条
* 「导入」后勾选记忆则写 ``BLF_LAST_DB_PATHS``（不勾则清空）；「取消」不写
* 后台预扫（不允许静默导入后的匹配度增强）：命中列回填，精确值不带「≈」、
  估计值带「≈」；行序由用户掌握，绝不按命中排序
* §5.2 的尺寸与列宽规格（项目规范：UI 容器需显式设置尺寸）

统一用合成 DBC：``canmatrix`` 的 DBC 导入器是逐行正则，垃圾文本会「解析成功
但 0 报文」，因此 ⚠ 与 ✖ 两种失败态分别用「空 dbc」与「坏 arxml」造。
"""

from __future__ import annotations

import os
import pathlib

import pytest
import shiboken6
from shiboken6 import isValid

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, QRect, Qt, QUrl
from PySide6.QtGui import (
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
)
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPushButton,
    QWidget,
)

from src.core.config import (
    BLF_DB_COL_WIDTHS,
    BLF_DB_COLOR_ERROR,
    BLF_DB_COLOR_OK,
    BLF_DB_COLOR_WARN,
    BLF_DB_DIALOG_MIN_SIZE,
    BLF_DB_DIALOG_SIZE,
)
from src.core.settings import AppSettings
from src.data.can_bindings import CanBindings
from src.data.can_database import CanDatabaseSet
from src.ui import theme
from src.ui.dialogs.can_db_selector import CanDatabaseSelectorDialog
from src.ui.file_loader_manager import FileLoaderManager
from tests.fixtures.data_factory import (
    CAN_FRAMES,
    make_blf_messages,
    write_arxml,
    write_blf,
    write_blf_pair,
    write_dbc,
)
from tests.fixtures.waits import flush_deferred_deletes

# 保活容器：offscreen 下手工构造的 QMimeData 不受 Qt 事件系统接管，局部变量
# 被 GC 后事件里访问 mimeData 会 SIGSEGV（tests/README.md 陷阱 #2）
_keep_alive: list = []


class _CanDialogFactory:
    """本文件专用的对话框生命周期跟踪器。

    只登记通过本工厂创建的对象；收尾顺序固定为：停止预扫 → 有界等待线程
    → close → deleteLater → 排空 DeferredDelete。禁止扫描/关闭其它顶层窗口。
    """

    def __init__(self):
        self.created: list[CanDatabaseSelectorDialog] = []
        self._cleaned = False

    def __call__(self, *args, **kwargs):
        dialog = CanDatabaseSelectorDialog(*args, **kwargs)
        self.created.append(dialog)
        return dialog

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        alive_threads: list[str] = []
        try:
            for dialog in reversed(self.created):
                if not isValid(dialog):
                    continue
                dialog._shutdown_prescan()
                thread = getattr(dialog, "_prescan_thread", None)
                if thread is not None and thread.is_alive():
                    thread.join(timeout=5.0)
                    if thread.is_alive():
                        alive_threads.append(thread.name)
                dialog.close()
                dialog.deleteLater()
        finally:
            # pytest 不跑 app.exec()，只 deleteLater 不会真正销毁 C++ 对象。
            flush_deferred_deletes()
        if alive_threads:
            pytest.fail(f"CAN 预扫线程未在 5 秒内退出: {alive_threads}")


@pytest.fixture()
def can_dialog_factory(qapp):
    factory = _CanDialogFactory()
    try:
        yield factory
    finally:
        factory.cleanup()


def test_can_dialog_factory_tracks_and_cleans_created_objects(can_dialog_factory):
    dialog = can_dialog_factory()
    assert can_dialog_factory.created == [dialog]
    can_dialog_factory.cleanup()
    assert not isValid(dialog)


def test_can_dialog_factory_cleans_an_already_closed_object(can_dialog_factory):
    dialog = can_dialog_factory()
    dialog.close()
    can_dialog_factory.cleanup()
    assert not isValid(dialog)


def test_can_dialog_factory_cleans_after_exception(can_dialog_factory):
    dialog = can_dialog_factory()
    try:
        raise RuntimeError("测试异常路径")
    except RuntimeError:
        pass
    finally:
        can_dialog_factory.cleanup()
    assert not isValid(dialog)


def _frame(can_id=0x1A0, name="EngineData", sig="Speed", factor=1.0, unit="rpm"):
    """单报文单信号的最小帧定义：只保留能影响状态列/优先级的字段。"""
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
                "unit": unit,
                "sweep": 10,
            },
        ),
    }


@pytest.fixture()
def dbc_a(tmp_path):
    return write_dbc(tmp_path / "A.dbc", [_frame(factor=1.0)])


@pytest.fixture()
def dbc_b(tmp_path):
    """与 ``dbc_a`` **同一 CAN ID**、不同 factor —— 优先级场景的最小样本。"""
    return write_dbc(tmp_path / "B.dbc", [_frame(factor=2.5)])


def _cell(dialog, row, col) -> str:
    item = dialog.table.item(row, col)
    return "" if item is None else item.text()


def _status_color(dialog, row) -> str:
    return dialog.table.item(row, 6).foreground().color().name()


def _import_btn(dialog):
    return dialog.button_box.button(QDialogButtonBox.StandardButton.Open)


# ---------------------------------------------------------------------------
# 规格（§5.2）
# ---------------------------------------------------------------------------

def test_the_dialog_keeps_the_specified_sizes(can_dialog_factory, qapp, dbc_a):
    """尺寸/列宽是 §5.2 明文规定的，改了就必须在这里同步改。"""
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    assert dlg.minimumSize().width() == BLF_DB_DIALOG_MIN_SIZE[0]
    assert dlg.minimumSize().height() == BLF_DB_DIALOG_MIN_SIZE[1]
    assert dlg.size().width() >= BLF_DB_DIALOG_SIZE[0]
    assert dlg.size().height() >= BLF_DB_DIALOG_SIZE[1]
    assert dlg.table.columnWidth(0) == BLF_DB_COL_WIDTHS["priority"]
    assert dlg.table.columnWidth(2) == BLF_DB_COL_WIDTHS["type"]
    assert dlg.table.columnWidth(3) == BLF_DB_COL_WIDTHS["counts"]
    assert dlg.table.columnWidth(4) == BLF_DB_COL_WIDTHS["hit"]
    assert dlg.table.columnWidth(5) == BLF_DB_COL_WIDTHS["note"]
    assert dlg.table.columnWidth(6) == BLF_DB_COL_WIDTHS["status"]
    # 文件名列必须是唯一的弹性列，否则长文件名会把状态列挤出可视区
    assert (
        dlg.table.horizontalHeader().sectionResizeMode(1)
        == QHeaderView.ResizeMode.Stretch
    )
    assert dlg.table.editTriggers() == (
        dlg.table.EditTrigger.DoubleClicked | dlg.table.EditTrigger.EditKeyPressed
    ), "只有备注列可编辑（flags 摘除，见 test_the_note_column_is_the_only_editable_one）"
    assert dlg.table.selectionBehavior() == dlg.table.SelectionBehavior.SelectRows
    assert dlg.table.selectionMode() == dlg.table.SelectionMode.SingleSelection
    assert dlg.table.alternatingRowColors() is True
    assert dlg.acceptDrops() is True, "§5.2：把 dbc/arxml 直拖进对话框"


def test_auto_fit_height_covers_wrapped_labels(can_dialog_factory, qapp, dbc_a, dbc_b):
    """回归：fit 按 heightForWidth 取内容高度，打开即不压扁通道区。

    按下限口径（minimumSizeHint）fit 时，折行 QLabel 的高度不进最小尺寸，
    窗口会比内容矮一截，Qt 压缩布局后绑定按钮行会叠到通道表上。
    """
    paths = [str(dbc_a), str(dbc_b)]
    dlg = can_dialog_factory(
        initial_paths=paths,
        known_channels=[(0, 20), (1, 5)],
        initial_cfg=CanBindings.from_paths(
            paths, by_channel={0: (paths[0],), 1: (paths[1],)}
        ),
    )
    try:
        dlg.show()
        for _ in range(5):
            qapp.processEvents()
        table = dlg.bind_table.geometry()
        for button in (dlg.add_ch_btn, dlg.reset_bind_btn):
            assert button.geometry().top() >= table.bottom(), "按钮行压到了通道表上"
        assert dlg.minimumHeight() >= BLF_DB_DIALOG_SIZE[1]
    finally:
        dlg.close()
        dlg.deleteLater()


def test_manual_shrink_stops_at_content_height(can_dialog_factory, qapp, dbc_a, dbc_b):
    """手动拖矮不能低于内容高度：布局一旦被压破，按钮行就叠到通道表上。"""
    paths = [str(dbc_a), str(dbc_b)]
    dlg = can_dialog_factory(
        initial_paths=paths,
        known_channels=[(0, 20), (1, 5)],
        initial_cfg=CanBindings.from_paths(
            paths, by_channel={0: (paths[0],), 1: (paths[1],)}
        ),
    )
    try:
        dlg.show()
        for _ in range(5):
            qapp.processEvents()
        dlg.resize(dlg.width(), 200)
        for _ in range(5):
            qapp.processEvents()
        assert dlg.height() > 200
        assert dlg.height() >= dlg.layout().minimumSize().height()
        table = dlg.bind_table.geometry()
        for button in (dlg.add_ch_btn, dlg.reset_bind_btn):
            assert button.geometry().top() >= table.bottom(), "按钮行压到了通道表上"
    finally:
        dlg.close()
        dlg.deleteLater()


def test_toolbar_and_configuration_use_native_push_buttons(can_dialog_factory, qapp):
    dlg = can_dialog_factory()
    try:
        for button in (dlg.add_btn, dlg.up_btn, dlg.down_btn, dlg.remove_btn, dlg.cfg_btn):
            assert isinstance(button, QPushButton)
    finally:
        dlg.deleteLater()


def test_typography_uses_section_body_and_secondary_roles(can_dialog_factory, qapp):
    dlg = can_dialog_factory()
    try:
        labels = [widget for widget in dlg.findChildren(QLabel)]
        assert all("font-size: 11px" not in label.styleSheet() for label in labels)
        for label in (dlg.subtitle, dlg.prescan_label, dlg.title, dlg.bind_hint):
            assert label.styleSheet() == theme.muted_text()
        assert dlg.bind_box.header_font().pixelSize() == 15
        assert dlg.bind_box.header_font().weight() == QFont.Weight.DemiBold
    finally:
        dlg.deleteLater()


def test_the_header_explains_why_a_database_is_needed(can_dialog_factory, qapp, tmp_path):
    blf = tmp_path / "log.blf"
    blf.write_bytes(b"\x00" * 2048)
    dlg = can_dialog_factory(data_file=str(blf))
    titles = [w for w in dlg.children() if isinstance(w, QLabel)]
    assert any("BLF 只记录原始报文" in w.text() for w in titles)
    assert "log.blf" in dlg.subtitle.text()


def test_long_data_filename_is_elided_with_full_tooltip(can_dialog_factory, qapp, tmp_path):
    data_file = tmp_path / ("Demo_" + "x" * 180 + ".blf")
    dlg = can_dialog_factory(data_file=str(data_file))
    try:
        dlg.show()
        dlg.resize(720, 520)
        qapp.processEvents()
        assert dlg.subtitle._elided_text() != dlg.subtitle.text()
        assert "…" in dlg.subtitle._elided_text()
        assert data_file.name in dlg.subtitle.toolTip()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_configuration_menu_actions_open_the_matching_dialogs(can_dialog_factory, qapp, dbc_a, monkeypatch):
    import src.ui.dialogs.can_db_selector as cds

    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    calls = []
    try:
        monkeypatch.setattr(
            cds.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (calls.append("save") or "", "")),
        )
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a, **k: (calls.append("load") or "", "")),
        )
        actions = dlg.cfg_btn.menu().actions()
        assert [action.text() for action in actions] == ["保存配置…", "载入配置…"]
        for action in actions:
            action.trigger()
        assert calls == ["save", "load"]
    finally:
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 「导入」按钮的可用性（§5.2 空列表 / 全失败）
# ---------------------------------------------------------------------------

def test_an_empty_list_disables_import_with_a_tell_whole_hint(can_dialog_factory, qapp):
    dlg = can_dialog_factory()
    assert _import_btn(dlg).isEnabled() is False
    assert _import_btn(dlg).toolTip() == "请先添加 DBC / ARXML 文件"
    # 没选中行时三个行操作按钮都该是灰的，点了才知道没反应很挫败
    assert dlg.remove_btn.isEnabled() is False
    assert dlg.up_btn.isEnabled() is False
    assert dlg.down_btn.isEnabled() is False


def test_a_usable_dbc_lights_up_import(can_dialog_factory, qapp, dbc_a):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    assert len(dlg.rows) == 1
    assert _import_btn(dlg).isEnabled() is True
    assert _import_btn(dlg).toolTip() == ""
    assert dlg.get_selected_paths() == [str(dbc_a)]
    assert _cell(dlg, 0, 3) == "1 / 1"
    assert _cell(dlg, 0, 6) == "✔ 已加载"
    assert _status_color(dlg, 0) == BLF_DB_COLOR_OK


def test_only_unreadable_files_leaves_import_disabled_with_a_different_hint(can_dialog_factory, qapp,
                                                                           tmp_path):
    junk = tmp_path / "broken.arxml"
    junk.write_text("这不是 XML\n", encoding="utf-8")
    dlg = can_dialog_factory(initial_paths=[str(junk)])
    assert _import_btn(dlg).isEnabled() is False
    # 与「还没加文件」区分的另一句：加了但一个都没读出来
    assert _import_btn(dlg).toolTip() == "至少选择一个可解析的数据库文件"
    assert _cell(dlg, 0, 6).startswith("✖ 解析失败")
    assert _status_color(dlg, 0) == BLF_DB_COLOR_ERROR
    # 完整异常放 tooltip，状态列只放第一行（否则整列被堆栈撑爆）
    assert "XMLSyntaxError" in dlg.table.item(0, 6).toolTip()


def test_accepting_with_no_usable_file_warns_and_keeps_the_dialog_open(can_dialog_factory, qapp,
                                                                       tmp_path,
                                                                       monkeypatch):
    import src.ui.dialogs.can_db_selector as mod

    asked = []
    monkeypatch.setattr(
        mod.QMessageBox,
        "warning",
        staticmethod(lambda *a, **k: asked.append(a)),
    )
    junk = tmp_path / "broken.arxml"
    junk.write_text("这不是 XML\n", encoding="utf-8")
    dlg = can_dialog_factory(initial_paths=[str(junk)])
    dlg._on_accept()
    assert asked, "全失败时点导入必须有说明，否则用户以为程序卡住"
    assert "无法解析" in asked[0][2]
    assert dlg.result() != QDialog.DialogCode.Accepted


# ---------------------------------------------------------------------------
# 容错：坏文件不阻断好文件
# ---------------------------------------------------------------------------

def test_a_broken_file_sits_next_to_a_good_one_without_blocking_it(can_dialog_factory, qapp,
                                                                   tmp_path,
                                                                   dbc_a):
    junk = tmp_path / "broken.arxml"
    junk.write_text("这不是 XML\n", encoding="utf-8")
    dlg = can_dialog_factory()
    assert dlg.add_paths([str(junk), str(dbc_a)]) == 2
    assert _status_color(dlg, 0) == BLF_DB_COLOR_ERROR
    assert _cell(dlg, 1, 6) == "✔ 已加载"
    # 坏行被跳过后仍可直接导入：这是「单文件失败不中断」的 UI 侧兑现
    assert _import_btn(dlg).isEnabled() is True
    assert dlg.get_selected_paths() == [str(dbc_a)]
    assert dlg.all_paths() == [str(junk), str(dbc_a)]


def test_a_dbc_that_parses_to_no_frames_warns_instead_of_failing(can_dialog_factory, qapp, tmp_path):
    """⚠ 与 ✖ 的分界必须守住：0 报文是「库是空的」，不是「库读坏了」。"""
    empty = tmp_path / "empty.dbc"
    empty.write_text('VERSION ""\n\nNS_ :\n\nBS_:\n\nBU_:\n\n', encoding="utf-8")
    dlg = can_dialog_factory(initial_paths=[str(empty)])
    assert _cell(dlg, 0, 6) == "⚠ 无 CAN 报文"
    assert _status_color(dlg, 0) == BLF_DB_COLOR_WARN
    assert _cell(dlg, 0, 3) == "0 / 0"
    # 「无 CAN 报文」的库对解码毫无贡献，不能让它点亮导入按钮
    assert _import_btn(dlg).isEnabled() is False
    assert dlg.get_selected_paths() == []


# ---------------------------------------------------------------------------
# 优先级 = 列表顺序（§2「数据库匹配」+ §5.2）
# ---------------------------------------------------------------------------

def test_reordering_the_list_changes_which_database_wins(can_dialog_factory, qapp, dbc_a, dbc_b):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a), str(dbc_b)])
    assert dlg.get_selected_paths() == [str(dbc_a), str(dbc_b)]
    assert _cell(dlg, 0, 0) == "1" and _cell(dlg, 1, 0) == "2"

    dlg.table.selectRow(1)
    assert dlg.up_btn.isEnabled() is True
    dlg.up_btn.click()
    assert dlg.get_selected_paths() == [str(dbc_b), str(dbc_a)]
    assert _cell(dlg, 0, 0) == "1" and _cell(dlg, 1, 0) == "2"

    # 顺序不是显示把戏：同一个 ID 的赢家真的会跟着换
    def winner_factor(paths):
        frame = CanDatabaseSet(paths).find_frame(0, 0x1A0)
        return frame.signals[0].factor

    assert winner_factor([str(dbc_a), str(dbc_b)]) == pytest.approx(1.0)
    assert winner_factor(dlg.get_selected_paths()) == pytest.approx(2.5)

    # ↓ 能原样换回去
    dlg.table.selectRow(0)
    dlg.down_btn.click()
    assert dlg.get_selected_paths() == [str(dbc_a), str(dbc_b)]


def test_the_edge_rows_only_offer_the_outward_move_button(can_dialog_factory, qapp, dbc_a, dbc_b):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a), str(dbc_b)])
    dlg.table.selectRow(0)
    assert dlg.up_btn.isEnabled() is False, "首行没有上方，按钮该灰而不是点了没反应"
    assert dlg.down_btn.isEnabled() is True
    dlg.table.selectRow(1)
    assert dlg.up_btn.isEnabled() is True
    assert dlg.down_btn.isEnabled() is False


def test_remove_drops_the_selected_row(can_dialog_factory, qapp, dbc_a, dbc_b):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a), str(dbc_b)])
    dlg.table.selectRow(0)
    dlg.remove_btn.click()
    assert dlg.get_selected_paths() == [str(dbc_b)]
    # 删一行后焦点自然落到新的首行，「移除」仍可用（刻意不强制取消选中）
    dlg.remove_btn.click()
    assert dlg.rows == []
    assert dlg.get_selected_paths() == []
    assert _import_btn(dlg).isEnabled() is False
    assert dlg.remove_btn.isEnabled() is False, "真没行了，按钮才该回灰"


# ---------------------------------------------------------------------------
# 拖拽（§5.2「支持把 .dbc/.arxml 拖入列表」）
# ---------------------------------------------------------------------------

def _url_event(cls, paths):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(p) for p in paths])
    _keep_alive.append(mime)
    # QDropEvent 吃 QPointF（局部坐标），QDragEnterEvent 只接受 QPoint
    # （窗口坐标）—— 两个构造器签名不兼容，不能共用一个 pos
    pos = QPoint(10, 10) if cls is QDragEnterEvent else QPointF(10.0, 10.0)
    return cls(pos, Qt.DropAction.CopyAction, mime,
               Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)


def test_dragging_in_a_mixed_bundle_keeps_only_the_databases(can_dialog_factory, qapp, dbc_a, tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n", encoding="utf-8")
    arxml = write_arxml(tmp_path / "sys.arxml")
    dlg = can_dialog_factory()

    enter = _url_event(QDragEnterEvent, [str(csv), str(dbc_a)])
    dlg.dragEnterEvent(enter)
    assert enter.isAccepted(), "有可收的文件就必须给拖放反馈"

    dlg.dropEvent(_url_event(QDropEvent, [str(csv), str(dbc_a), str(arxml)]))
    added = [os.path.basename(r.path) for r in dlg.rows]
    assert added == ["A.dbc", os.path.basename(str(arxml))]
    assert dlg.table.item(1, 2).text() == "ARXML", "类型列要跟后缀一致"


def test_dragging_only_rejected_files_does_not_accept_the_drop(can_dialog_factory, qapp, tmp_path):
    csv = tmp_path / "data.csv"
    csv.write_text("a,b\n1,2\n", encoding="utf-8")
    dlg = can_dialog_factory()
    enter = _url_event(QDragEnterEvent, [str(csv)])
    dlg.dragEnterEvent(enter)
    assert not enter.isAccepted(), "全是不收的后缀还显示可放置，是纯误导"
    before = len(dlg.rows)
    dlg.dropEvent(_url_event(QDropEvent, [str(csv)]))
    assert len(dlg.rows) == before


def test_duplicate_paths_are_not_added_twice(can_dialog_factory, qapp, dbc_a):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    assert dlg.add_paths([str(dbc_a)]) == 0
    assert len(dlg.rows) == 1


# ---------------------------------------------------------------------------
# C 路径：记忆命中但有文件缺失（§5.1）
# ---------------------------------------------------------------------------

def test_missing_remembered_files_are_listed_in_the_notice(can_dialog_factory, qapp, dbc_a, tmp_path):
    gone = tmp_path / "old_fota.dbc"
    dlg = can_dialog_factory(
        initial_paths=[str(gone), str(dbc_a)], missing_paths=[str(gone)]
    )
    assert dlg.notice.isVisibleTo(dlg) is True
    assert "old_fota.dbc" in dlg.notice.text()
    assert _cell(dlg, 0, 6) == "✖ 文件不存在"
    assert _cell(dlg, 0, 3) == "— / —", "缺失行不该拿 0 冒充「读到了空库」"
    # 缺失行被跳过，但剩下的仍可用 → 不必逼用户重来
    assert dlg.get_selected_paths() == [str(dbc_a)]
    assert _import_btn(dlg).isEnabled() is True


def test_missing_file_names_are_escaped_in_the_notice(can_dialog_factory, qapp, tmp_path):
    """A8：提示条是 RichText，文件名里的 & / < 不能当标记吞掉。"""
    weird = tmp_path / "A&B<2>.dbc"
    dlg = can_dialog_factory(initial_paths=[str(weird)])
    try:
        text = dlg.notice.text()
        assert "A&amp;B&lt;2&gt;.dbc" in text
        assert "A&B<2>" not in text
    finally:
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 记忆写入（§5.2「导入成功后写，取消不写」）
# ---------------------------------------------------------------------------

@pytest.fixture()
def flow_host(qapp):
    """最小宿主：只为跑 :meth:`FileLoaderManager._ask_can_databases`。

    该方法的实际依赖只有 ``mw``（当对话框 parent）与 AppSettings，其余
    加载机械一概不碰 —— 完整链路在 ``test_blf_import_flow.py`` 里覆盖。
    """
    mw = QMainWindow()
    mgr = FileLoaderManager(mw)
    # 基类持的是弱引用：测试里 mw 没有其它拥有者，不留一手会在用例
    # 跑一半时被 GC 抽走，报「MainWindow has been garbage collected」
    mgr._kept_alive = mw
    try:
        yield mgr
    finally:
        mgr._kept_alive = None
        mw.close()
        mw.deleteLater()
        flush_deferred_deletes()


@pytest.fixture()
def fresh_blf_settings(app_settings):
    """把 BLF 记忆键擦干净。

    ``app_settings`` 只重置单例，不删已写入的值：QSettings 是文件级的，
    上一个用例写的路径会漏到下一个用例里，“取消不写”就会被旧值伪造成绩。
    """
    app_settings.set_blf_last_db_paths([])
    return app_settings


def _auto_answer(monkeypatch, *, accept: bool, prepare=None) -> None:
    """把选择框的 ``exec()`` 换成固定答案（offscreen 下绝不能真弹模态）。"""
    code = (
        QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected
    )

    def fake_exec(self, *args, **kwargs):
        if prepare is not None:
            prepare(self)
        return code

    monkeypatch.setattr(CanDatabaseSelectorDialog, "exec", fake_exec)


def test_a_confirmed_selection_is_remembered_when_the_box_is_checked(
    flow_host, monkeypatch, dbc_a, fresh_blf_settings
):
    _auto_answer(monkeypatch, accept=True)
    cfg = flow_host._ask_can_databases(
        "log.blf", initial_cfg=CanBindings.from_paths([str(dbc_a)])
    )
    assert cfg is not None and cfg.pool_list == [str(dbc_a)]
    assert AppSettings().get_blf_last_db_paths() == [str(dbc_a)]


def test_unchecking_remember_clears_the_memory_instead_of_writing_it(
    flow_host, monkeypatch, dbc_a, fresh_blf_settings
):
    """复选框语义：勾选 =「记住此列表，下次自动预选」；不勾 = 不记住，
    连旧记忆一起清掉，否则旧列表会违背用户意图地在下次弹窗里出现。"""
    fresh_blf_settings.set_blf_last_db_paths([str(dbc_a)])
    _auto_answer(
        monkeypatch,
        accept=True,
        prepare=lambda dialog: dialog.remember_check.setChecked(False),
    )
    assert flow_host._ask_can_databases(
        "log.blf", initial_cfg=CanBindings.from_paths([str(dbc_a)])
    )
    assert AppSettings().get_blf_last_db_paths() == []


def test_cancelling_the_dialog_writes_nothing(flow_host, monkeypatch,
                                              dbc_a, fresh_blf_settings):
    _auto_answer(monkeypatch, accept=False)
    assert flow_host._ask_can_databases(
        "log.blf", initial_cfg=CanBindings.from_paths([str(dbc_a)])
    ) is None
    assert AppSettings().get_blf_last_db_paths() == []


def test_repeated_cancellations_do_not_leave_hidden_dialogs(
    flow_host, monkeypatch, dbc_a, fresh_blf_settings
):
    _auto_answer(monkeypatch, accept=False)
    for _ in range(5):
        assert flow_host._ask_can_databases(
            "log.blf", initial_cfg=CanBindings.from_paths([str(dbc_a)])
        ) is None
    # deleteLater 已安排但尚未排空时仍算 parent 的 child，不能误判为泄漏。
    assert len(flow_host.mw.findChildren(CanDatabaseSelectorDialog)) == 5
    flush_deferred_deletes()
    assert flow_host.mw.findChildren(CanDatabaseSelectorDialog) == []


# ---------------------------------------------------------------------------
# 用户备注：仅备注列可编辑、随改随存、打开回显、跟随行移动
# ---------------------------------------------------------------------------

def test_the_note_column_is_the_only_editable_one(can_dialog_factory, app_settings, dbc_a):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    assert dlg.table.item(0, 5).flags() & Qt.ItemFlag.ItemIsEditable
    for col in (0, 1, 2, 3, 4, 6):
        assert not (
            dlg.table.item(0, col).flags() & Qt.ItemFlag.ItemIsEditable
        ), f"第 {col} 列不该可编辑（备注列是唯一的输入点）"


def test_note_edits_persist_immediately(can_dialog_factory, app_settings, dbc_a):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    dlg.table.item(0, 5).setText("  动力总成库  ")
    # 随改随存（不等「导入」：备注是文件的属性，与本次导入是否发生无关），
    # 且落盘前去空白
    assert app_settings.get_blf_db_note(str(dbc_a)) == "动力总成库"
    assert dlg.rows[0].note == "动力总成库"
    assert _cell(dlg, 0, 5) == "动力总成库", "item 文本要与落盘值一致"


def test_a_stored_note_is_echoed_and_can_be_cleared(can_dialog_factory, app_settings, dbc_a):
    app_settings.set_blf_db_note(str(dbc_a), "主库")
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    assert _cell(dlg, 0, 5) == "主库", "打开对话框要回显已存备注"
    dlg.table.item(0, 5).setText("  ")
    assert app_settings.get_blf_db_note(str(dbc_a)) == ""
    assert _cell(dlg, 0, 5) == "", "清空即删除条目"


def test_notes_follow_the_row_when_reordering(can_dialog_factory, app_settings, dbc_a, dbc_b):
    app_settings.set_blf_db_note(str(dbc_a), "A 库")
    dlg = can_dialog_factory(initial_paths=[str(dbc_a), str(dbc_b)])
    dlg.table.selectRow(0)
    dlg.down_btn.click()
    assert [r.path for r in dlg.rows] == [str(dbc_b), str(dbc_a)]
    assert [r.note for r in dlg.rows] == ["", "A 库"], "备注必须跟着行走"


# ---------------------------------------------------------------------------
# 后台预扫：命中列与自动排序（不允许静默导入后的匹配度增强）
# ---------------------------------------------------------------------------

def _pump_until(dialog, cond, timeout_ms: int = 5000) -> None:
    from PySide6.QtCore import QCoreApplication
    import time

    end = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if cond():
            return
        time.sleep(0.005)
    pytest.fail("预扫没有在超时时间内完成")


def test_prescan_fills_the_hit_column_without_reordering_preset(
        can_dialog_factory, qapp, tmp_path):
    """预扫完成后命中列回填；**预选行的顺序不被算法改写**。

    行序即优先级（同一 ID 多库时靠前的库生效），自动按命中降序重排等于
    替用户改写了他记住 / 保存下来的优先级 —— 用户没动过列表时，这个
    「唯一生效场景」恰好就是「池里全是外部预选行」。
    """
    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0,))
    partial_dbc = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(partial_dbc), str(dbc_full)]
    )
    try:
        assert dlg._prescan_state == "running"
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        assert [r.path for r in dlg.rows] == [str(partial_dbc), str(dbc_full)], \
            "预选行的顺序不能被命中帧数改写"
        hits = [r.hit_frames for r in dlg.rows]
        assert hits[0] < hits[1], "全量库的命中帧数必须高于只含单帧的库"
        assert _cell(dlg, 0, 4).endswith("%")
        assert _cell(dlg, 1, 4).endswith("%")
        assert "已按命中帧数" not in dlg.notice.text(), "不排序就不该出排序提示"
        assert dlg.get_selected_paths() == [str(partial_dbc), str(dbc_full)]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_user_edited_order_is_never_resorted(can_dialog_factory, qapp, tmp_path):
    """用户动过行序就不许自动排序：尊重手工顺序，命中列照常回填。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0,))
    partial_dbc = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(partial_dbc), str(dbc_full)]
    )
    try:
        # 挪下去再挪回来：视觉顺序复原，但 _user_edited 已置位
        dlg.table.selectRow(0)
        dlg.down_btn.click()
        dlg.table.selectRow(1)
        dlg.up_btn.click()
        assert [r.path for r in dlg.rows] == [str(partial_dbc), str(dbc_full)]
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        assert [r.path for r in dlg.rows] == [str(partial_dbc), str(dbc_full)], \
            "手工调好的顺序不能被自动排序打回去"
        assert _cell(dlg, 0, 4).endswith("%"), "命中列照常回填"
        assert dlg.notice.isVisibleTo(dlg) is False, "没排序就别出排序提示"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_hit_column_degrades_gracefully_without_a_blf(can_dialog_factory, qapp, dbc_a):
    dlg = can_dialog_factory(initial_paths=[str(dbc_a)])
    assert dlg._prescan_state == "off", "data_file 不是 BLF 就不启动预扫"
    assert _cell(dlg, 0, 4) == "—"


def test_a_large_blf_is_sampled_instead_of_being_skipped(
        can_dialog_factory, qapp, tmp_path, monkeypatch, dbc_a):
    """大文件不再被体积门槛跳过：预扫改成有上限的采样，命中列照常有值。

    旧的「超过 128 MB 就不预扫」会让大文件的命中列整列是「—」，用户导入前
    什么也看不到。采样把预扫代价与文件大小解耦，于是这条分支整个删掉。
    """
    blf, _ = write_blf_pair(tmp_path, n=8, buses=(0,))
    # 分块与采样上限都调小，才能在测试样本上真的触到采样边界
    monkeypatch.setattr("src.data.blf_loader.BLF_SCAN_CHUNK_MESSAGES", 4)
    monkeypatch.setattr(
        "src.ui.dialogs.can_db_selector.BLF_PRESCAN_SAMPLE_FRAMES", 4
    )
    missing = tmp_path / "gone.dbc"
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(missing), str(dbc_a)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done", "大文件也要照常预扫"
        assert dlg._prescan_truncation.get("reason") == "max_frames"
        assert _cell(dlg, 1, 4).endswith("%"), "命中列照常有值"
        assert _cell(dlg, 1, 4).startswith("≈"), "采样值必须标成估计值"
        text = dlg.notice.text()
        assert "不存在" in text, "缺文件的告警不能被顶掉"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_the_sampled_hit_column_marks_the_estimate_and_its_scope(
        can_dialog_factory, qapp, tmp_path, monkeypatch):
    """采样模式的命中列带「≈」，tooltip 写明样本量与口径（不得冒充精确值）。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=8, buses=(0,))
    monkeypatch.setattr("src.data.blf_loader.BLF_SCAN_CHUNK_MESSAGES", 4)
    monkeypatch.setattr(
        "src.ui.dialogs.can_db_selector.BLF_PRESCAN_SAMPLE_FRAMES", 4
    )
    dlg = can_dialog_factory(data_file=str(blf), initial_paths=[str(dbc_full)])
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        cell = dlg.table.item(0, 4)
        assert cell.text().startswith("≈")
        tip = cell.toolTip()
        assert "采样" in tip and "帧" in tip
        assert "日志开头" in tip, "tooltip 必须写明样本来自日志开头"
        assert "估计值" in dlg.prescan_label.text(), "副标题行要写明口径"
        assert "采样" in dlg.prescan_label.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_an_exact_scan_shows_the_hit_column_without_the_estimate_mark(
        can_dialog_factory, qapp, tmp_path):
    """精确模式（文件已经扫过）：命中列**不带**「≈」，tooltip 给全文口径。"""
    from src.data.blf_loader import BLFLazyLoader

    blf, dbc_full = write_blf_pair(tmp_path, n=8, buses=(0,))
    loader = BLFLazyLoader(str(blf), db_paths=[str(dbc_full)])
    try:
        counts = loader.id_frame_counts
        errors = dict(loader.error_frames)
    finally:
        loader.close()
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full)],
        known_id_counts=counts, known_error_frames=errors,
    )
    try:
        assert dlg._prescan_state == "done"
        assert dlg._prescan_thread is None, "精确模式不该再起预扫线程"
        cell = dlg.table.item(0, 4)
        assert not cell.text().startswith("≈"), "精确值不带 ≈"
        assert cell.text().endswith("%")
        assert "可解出" in cell.toolTip()
        assert "精确值" in dlg.prescan_label.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_a_truncated_exact_scan_marks_the_hit_column_as_an_estimate(
        can_dialog_factory, qapp, tmp_path):
    """loader 分桶被上限截断时，即便走「文件已扫过」通道，命中列也必须带「≈」。

    「已扫过」不等于「全文」：BLF_MAX_MESSAGES 触顶时分桶只覆盖前一段，
    误当精确值会让人以为命中率是全文统计。
    """
    blf, dbc_full = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full)],
        known_id_counts={(0, 0x1A0, False): 8},
        known_error_frames={},
        known_truncated_reason="messages",
    )
    try:
        assert dlg._prescan_state == "done"
        assert dlg._prescan_thread is None, "截断也不该再起预扫线程"
        cell = dlg.table.item(0, 4)
        assert cell.text().startswith("≈"), "截断分桶是估计值，不能冒充精确值"
        assert "上限" in cell.toolTip()
        assert "≈" in dlg.recommend_channel.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 通道绑定（D1–D7）：数据来源三档、绑定与命中、拖拽入口、配置保存载入
# ---------------------------------------------------------------------------

def _bind_rows(dialog) -> list[tuple[int, str]]:
    return [
        (
            dialog.bind_table.item(r, 0).data(Qt.ItemDataRole.UserRole),
            dialog.bind_table.item(r, 0).text(),
        )
        for r in range(dialog.bind_table.rowCount())
    ]


def test_channel_rows_come_from_prescan_with_binding_summary(can_dialog_factory, qapp, tmp_path):
    blf, dbc = write_blf_pair(tmp_path, n=24, buses=(0, 1))
    dlg = can_dialog_factory(data_file=str(blf), initial_paths=[str(dbc)])
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        assert [c for c, _t in _bind_rows(dlg)] == [0, 1]
        assert [t for _c, t in _bind_rows(dlg)] == ["CAN1", "CAN2"]
        summary = dlg.bind_summary.text()
        assert "按当前绑定可解出" in summary
        # 0x1A0 被两条总线同时收到 → 未绑定时必须提示跨通道同 ID
        assert "跨通道同 ID" in summary
        assert "帧" in dlg.bind_table.item(0, 3).text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_binding_a_subset_changes_hits_and_result_config(can_dialog_factory, qapp, tmp_path):
    import re

    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0, 1))
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])  # 只有 0x1A0
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(partial)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))

        dlg._set_channel_binding(1, [str(partial)])

        assert dlg._bindings[1] == (str(partial),)
        text = dlg.bind_table.item(1, 3).text()
        ok, total = [
            int(x.replace(",", "")) for x in re.findall(r"([\d,]+)", text)[:2]
        ]
        assert ok < total, "只含一个 ID 的库不可能解出整条通道"
        cfg = dlg.get_result_config()
        assert cfg.by_channel == {1: (str(partial),)}
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_dragging_a_pool_row_onto_a_channel_binds_it(can_dialog_factory, qapp, tmp_path):
    """drop 回调 = 绑定唯一入口之一，与勾选面板共用 _set_channel_binding。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=16, buses=(0, 1))
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(partial)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg.show()
        from PySide6.QtCore import QCoreApplication

        QCoreApplication.processEvents()
        mime = QMimeData()
        mime.setData("application/x-canview-db", str(partial).encode("utf-8"))
        _keep_alive.append(mime)  # offscreen 下防 GC 段错误（见文件头注释）
        rect = dlg.bind_table.visualItemRect(dlg.bind_table.item(0, 0))
        assert rect.height() > 0, f"通道行未布局: {rect}"
        event = QDropEvent(
            QPointF(rect.center()),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        dlg.bind_table.dropEvent(event)

        assert dlg._bindings.get(0) == (str(partial),)
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_binding_button_shows_library_name_when_exactly_one_effective(
    can_dialog_factory, qapp, tmp_path
):
    """生效库恰好 1 个时按钮直接署名；多个才收敛成「N 个库」。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=16, buses=(0, 1))
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(partial)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg._set_channel_binding(0, [str(partial)])
        btn = dlg._binding_button(0)
        assert btn.text() == "partial.dbc"
        assert btn.toolTip().startswith("partial.dbc"), "全名单仍要留 tooltip"
        # 未绑定且池有 2 个库：保持计数口径
        assert dlg._binding_button(1).text() == "全部库（2）"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_single_library_pool_shows_name_for_remembered_explicit_binding(
    can_dialog_factory, qapp, tmp_path
):
    """「记住此配置」回灌的显式绑定在单库池里也直接署名。

    池里只有一个库时，UI 勾选会被归一成未绑定；但记住的配置刻意保留
    「显式绑定 = 全池」，以前这里显示「1 个库」。
    """
    dbc = write_dbc(tmp_path / "a.dbc")
    cfg = CanBindings.from_paths(
        [str(dbc)], by_channel={0: (str(dbc),)}
    )
    dlg = can_dialog_factory(initial_paths=[str(dbc)], initial_cfg=cfg)
    try:
        assert dlg._binding_button(0).text() == "a.dbc"
    finally:
        dlg.deleteLater()


def _click_menu_action(menu, action, release_action=None) -> None:
    position = menu.actionGeometry(action).center()
    menu.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(position),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )
    release_position = menu.actionGeometry(release_action or action).center()
    menu.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(release_position),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
    )


def test_binding_menu_stays_open_for_consecutive_selection(can_dialog_factory, qapp, tmp_path, monkeypatch):
    full = write_dbc(tmp_path / "full.dbc")
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    other = write_dbc(tmp_path / "other.dbc", CAN_FRAMES[1:2])
    dlg = can_dialog_factory(
        initial_paths=[str(full), str(partial), str(other)],
        known_channels=[(0, 20)],
    )
    try:
        menu = dlg.bind_table.cellWidget(0, 2).menu()
        rebuilds = []
        monkeypatch.setattr(
            dlg, "_rebuild_channel_table", lambda: rebuilds.append(True)
        )
        menu.show()
        qapp.processEvents()

        _click_menu_action(menu, menu.actions()[0])
        _click_menu_action(menu, menu.actions()[1])
        qapp.processEvents()

        assert menu.isVisible()
        assert dlg._bindings[0] == (str(other),)
        assert rebuilds == [], "菜单打开期间不得重建并销毁菜单"

        menu.hide()
        qapp.processEvents()
        assert rebuilds == [True], "关闭后只重建一次"
    finally:
        dlg.deleteLater()


def test_binding_menu_keeps_the_last_library_checked(can_dialog_factory, qapp, tmp_path):
    full = write_dbc(tmp_path / "full.dbc")
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        initial_paths=[str(full), str(partial)], known_channels=[(0, 20)]
    )
    try:
        dlg._set_channel_binding(0, [str(partial)])
        menu = dlg.bind_table.cellWidget(0, 2).menu()
        action = next(a for a in menu.actions() if a.text() == "partial.dbc")
        menu.show()
        qapp.processEvents()

        _click_menu_action(menu, action)

        assert action.isChecked()
        assert dlg._bindings[0] == (str(partial),)
        assert menu.isVisible()
    finally:
        dlg.deleteLater()


def test_binding_menu_keyboard_toggle_also_stays_open(can_dialog_factory, qapp, tmp_path):
    full = write_dbc(tmp_path / "full.dbc")
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        initial_paths=[str(full), str(partial)], known_channels=[(0, 20)]
    )
    try:
        menu = dlg.bind_table.cellWidget(0, 2).menu()
        action = menu.actions()[0]
        menu.show()
        menu.setActiveAction(action)
        qapp.processEvents()

        menu.keyPressEvent(
            QKeyEvent(
                QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier
            )
        )

        assert menu.isVisible()
        assert not action.isChecked()
        assert dlg._bindings[0] == (str(partial),)
    finally:
        dlg.deleteLater()


def test_binding_menu_ignores_press_and_release_on_different_items(can_dialog_factory, qapp, tmp_path):
    full = write_dbc(tmp_path / "full.dbc")
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        initial_paths=[str(full), str(partial)], known_channels=[(0, 20)]
    )
    try:
        menu = dlg.bind_table.cellWidget(0, 2).menu()
        first, second = menu.actions()[:2]
        menu.show()
        qapp.processEvents()

        _click_menu_action(menu, first, release_action=second)

        assert menu.isVisible()
        assert first.isChecked() and second.isChecked()
        assert 0 not in dlg._bindings
    finally:
        dlg.deleteLater()


def test_channel_rebuild_is_deferred_while_binding_menu_is_open(can_dialog_factory, qapp, tmp_path):
    full = write_dbc(tmp_path / "full.dbc")
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        initial_paths=[str(full), str(partial)], known_channels=[(0, 20)]
    )
    try:
        button = dlg.bind_table.cellWidget(0, 2)
        menu = button.menu()
        menu.show()
        qapp.processEvents()
        assert dlg._binding_menu_is_open() is True

        dlg._rebuild_channel_table()
        assert menu.isVisible()
        assert dlg.bind_table.cellWidget(0, 2) is button

        menu.hide()
        qapp.processEvents()
        assert dlg.bind_table.cellWidget(0, 2) is not button
    finally:
        dlg.deleteLater()


def test_selecting_the_whole_pool_means_unbound(can_dialog_factory, qapp, tmp_path):
    blf, dbc_full = write_blf_pair(tmp_path, n=16, buses=(0,))
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(partial)]
    )
    try:
        dlg._set_channel_binding(0, [str(dbc_full)])
        assert 0 in dlg._bindings

        dlg._set_channel_binding(0, [str(dbc_full), str(partial)])
        assert 0 not in dlg._bindings, "全选 = 未绑定（用全局池）"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_known_channels_fill_rows_when_prescan_is_unavailable(can_dialog_factory, qapp, tmp_path):
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(
        initial_paths=[str(dbc)], known_channels=[(0, 20), (1, 5)]
    )
    try:
        assert dlg._prescan_state == "off"
        assert [c for c, _t in _bind_rows(dlg)] == [0, 1]
        assert "—（导入后可知）" in dlg.bind_table.item(0, 3).text()
        assert "预扫不可用" in dlg.bind_summary.text()
    finally:
        dlg.deleteLater()


def test_manual_channel_row_can_be_added_and_removed(can_dialog_factory, qapp, tmp_path, monkeypatch):
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)])
    try:
        monkeypatch.setattr(
            type(dlg), "_prompt_channel_number",
            lambda self: 2,
        )
        dlg._on_add_channel()
        assert (2, "CAN3") in _bind_rows(dlg)

        dlg._on_remove_channel(2)
        assert all(c != 2 for c, _t in _bind_rows(dlg))
    finally:
        dlg.deleteLater()


def test_log_channels_have_no_delete_button_and_column_is_resident(
    can_dialog_factory, qapp, tmp_path
):
    """日志里的真实通道不提供删除入口；删除列常驻不随行内容显隐。

    列显隐会让整表宽度跳一下（绑定库列是 Stretch，会跟着挤窄再弹回）；
    空行位留白可接受，宽度跳动不可。
    """
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)], known_channels=[(0, 20), (1, 5)])
    try:
        table = dlg.bind_table
        assert len(_bind_rows(dlg)) == 2
        for row in range(table.rowCount()):
            assert table.cellWidget(row, 4) is None
        assert not table.isColumnHidden(4), "删除列应常驻，避免列宽跳动"
    finally:
        dlg.deleteLater()


def test_manual_channel_shows_delete_button_without_toggling_column(
    can_dialog_factory, qapp, tmp_path, monkeypatch
):
    """手动补一行后只有该行带按钮；删除列保持常驻。"""
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)], known_channels=[(0, 20)])
    try:
        table = dlg.bind_table

        monkeypatch.setattr(
            type(dlg), "_prompt_channel_number",
            lambda self: 2,
        )
        dlg._on_add_channel()

        assert not table.isColumnHidden(4), "删除列应常驻"
        buttons = [
            table.cellWidget(r, 4)
            for r in range(table.rowCount())
            if table.cellWidget(r, 4) is not None
        ]
        assert len(buttons) == 1
        assert buttons[0].text() == "删"
    finally:
        dlg.deleteLater()


def test_add_channel_dialog_blocks_collision_with_log_channel(
    can_dialog_factory, qapp, tmp_path
):
    """手动补的通道号与真实通道撞号：对话框不关闭，就地提示。

    撞号提示就地落在输入框上方（用户视线就在那儿），不再塞进主对话框
    顶部的黄条 —— 那里是文件缺失类告警的位置，离视线太远等于没提示。
    """
    from src.ui.dialogs.can_db_selector import _AddChannelDialog

    dialog = _AddChannelDialog(existing={0})
    try:
        dialog.setIntValue(1)
        dialog.accept()
        assert dialog.result() != QDialog.DialogCode.Accepted, "撞号不应通过校验"
        assert not dialog.isVisible() or dialog.result() != QDialog.DialogCode.Accepted
        label = dialog._hint_label()
        assert label is not None
        assert "已在表中" in label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_add_channel_dialog_suggests_next_free_channel(qapp):
    """已有 CAN1/CAN2 时，默认值给 3（1 基），用户直接点 OK 即得 wanted。"""
    from src.ui.dialogs.can_db_selector import _AddChannelDialog

    dialog = _AddChannelDialog(existing={0, 1})
    try:
        assert dialog.intValue() == 3
    finally:
        dialog.close()
        dialog.deleteLater()

    empty = _AddChannelDialog(existing=set())
    try:
        assert empty.intValue() == 1
    finally:
        empty.close()
        empty.deleteLater()


def test_manual_channel_colliding_with_log_channel_is_not_deletable(
    can_dialog_factory, qapp, tmp_path, monkeypatch
):
    """手动补的通道号与真实通道撞号：不给假删除入口。

    此前该行带「删」按钮，点下去行会立刻从 known 侧回来、按钮消失，
    用户看到的是「删了又冒出来且再也删不掉」。
    """
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)], known_channels=[(0, 20)])
    try:
        table = dlg.bind_table
        monkeypatch.setattr(
            type(dlg), "_prompt_channel_number",
            lambda self: 0,
        )
        dlg._on_add_channel()

        assert 0 not in dlg._manual_channels, "撞号的手动标记应被摘掉"
        assert table.cellWidget(0, 4) is None, "真实通道行不应带删除按钮"
    finally:
        dlg.deleteLater()


def test_manual_channel_colliding_with_remembered_binding_is_not_deletable(
    can_dialog_factory, qapp, tmp_path, monkeypatch
):
    """手动补的通道号撞上「记住此配置」带出的绑定行：同样不给删按钮。

    这档来源既不是日志通道也不是手动行：漏算它就会漏出假删除入口，
    且点下去会连配置绑定一起清掉（用户配好的通道被静默抹掉）。
    """
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    cfg = CanBindings.from_paths([str(dbc)], by_channel={0: (str(dbc),), 1: (str(dbc),)})
    dlg = can_dialog_factory(initial_paths=[str(dbc)], initial_cfg=cfg)
    try:
        table = dlg.bind_table
        monkeypatch.setattr(
            type(dlg), "_prompt_channel_number",
            lambda self: 0,
        )
        dlg._on_add_channel()

        assert 0 not in dlg._manual_channels
        assert table.cellWidget(0, 4) is None, "配置绑定行不应带删除按钮"
        # 配置绑定必须原样保留：不能被手动补行挤掉
        assert dlg._bindings.get(0) == (str(dbc),)
    finally:
        dlg.deleteLater()


def test_manual_channel_keeps_delete_entry_after_binding_or_alias(
    can_dialog_factory, qapp, tmp_path, monkeypatch
):
    """P1-05：手动补的行一旦绑库或起别名，不得永久失去「删」按钮。

    删除入口按「手动标记」给；旧实现把「有绑定 / 有别名」也算成外部来源，
    把手动标记摘掉 → 这一行在本会话内再也删不掉，只能关窗重开清掉。
    """
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)], known_channels=[(0, 20)])
    try:
        table = dlg.bind_table
        monkeypatch.setattr(
            type(dlg), "_prompt_channel_number",
            lambda self: 2,
        )
        dlg._on_add_channel()
        assert 2 in dlg._manual_channels

        def _delete_button(channel: int):
            row = next(
                r for r in range(table.rowCount())
                if table.item(r, 0).data(Qt.ItemDataRole.UserRole) == channel
            )
            return table.cellWidget(row, 4)

        assert _delete_button(2) is not None

        # 绑一个库：手动标记与删除入口都要留着
        dlg._set_channel_binding(2, [str(dbc)])
        assert 2 in dlg._manual_channels, "绑库不应抹掉手动标记"
        assert _delete_button(2) is not None, "绑库后仍要能删掉这条手动行"

        # 起别名：同样不该抹掉手动标记
        dlg._on_alias_edited(2, "动力CAN")
        dlg._rebuild_channel_table()
        assert 2 in dlg._manual_channels, "起别名不应抹掉手动标记"
        assert _delete_button(2) is not None, "起别名后仍要能删掉这条手动行"

        # 解除绑定也不该剥夺删除入口
        dlg._reset_channel_binding(2)
        dlg._rebuild_channel_table()
        assert _delete_button(2) is not None

        # 删得掉：点「删」后这一行连同绑定 / 别名一起消失
        dlg._on_remove_channel(2)
        assert 2 not in dlg._manual_channels
        assert all(c != 2 for c, _t in _bind_rows(dlg))
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_delete_button_keeps_native_size_in_cell(can_dialog_factory, qapp, tmp_path):
    """删按钮必须落在原生尺寸档，否则 macOS 渲染成灰方块挤字。

    单元格净高 = 行高 − 1；原生 push button 的 Large 档高 32px，
    行高 30 时净高只有 29，跌破门槛后 QMacStyle 改用 mini 档
    （真机实测 30/32/34 三档都退化，33 落在原生档）。
    """
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)], known_channels=[(0, 20)])
    try:
        table = dlg.bind_table
        assert table.rowHeight(0) == 33, "行高须保证按钮落在原生 32px 档"
        dlg._manual_channels.append(2)
        dlg._rebuild_channel_table()
        # 通道按号升序排列：CAN1(0) 在第 0 行，手动补的 CAN3(2) 在第 1 行
        row = next(
            r for r in range(table.rowCount())
            if table.item(r, 0).data(Qt.ItemDataRole.UserRole) == 2
        )
        button = table.cellWidget(row, 4)
        assert button is not None
        # 不钉死窄宽：钉窄会让按钮低于原生 sizeHint 而降级 mini 档
        assert button.minimumWidth() <= button.sizeHint().width()
    finally:
        dlg.deleteLater()


def test_bind_hint_explains_channel_deletion_rule(can_dialog_factory, qapp, tmp_path):
    """提示行要说清「日志通道不能删」这个限制。"""
    _blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(initial_paths=[str(dbc)], known_channels=[(0, 20)])
    try:
        assert "不能删" in dlg.bind_hint.text()
    finally:
        dlg.deleteLater()


def test_save_and_load_config_roundtrip(can_dialog_factory, qapp, tmp_path, monkeypatch):
    import src.ui.dialogs.can_db_selector as cds

    blf, dbc_full = write_blf_pair(tmp_path, n=16, buses=(0, 1))
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    target = tmp_path / "x.canview.yaml"
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(partial)]
    )
    try:
        dlg._set_channel_binding(1, [str(partial)])
        dlg._aliases[1] = "车身CAN"
        monkeypatch.setattr(
            cds.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(target), "")),
        )
        dlg._on_save_config()
        assert target.exists()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()

    dlg2 = can_dialog_factory(initial_paths=[])
    try:
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a, **k: (str(target), "")),
        )
        dlg2._on_load_config()
        cfg = dlg2.get_result_config()
        assert cfg.pool == (str(dbc_full), str(partial))
        assert cfg.by_channel == {1: (str(partial),)}
        assert cfg.alias == {1: "车身CAN"}
    finally:
        dlg2._shutdown_prescan()
        dlg2.deleteLater()


# ---------------------------------------------------------------------------
# 合并前评审回归（P0/P1/P2）
# ---------------------------------------------------------------------------

def test_single_channel_group_starts_collapsed_and_multi_expands(can_dialog_factory, qapp, tmp_path):
    """跨通道同 ID 展开；仅有多个通道但无重复时仍折叠。"""
    blf1, dbc1 = write_blf_pair(tmp_path / "one", n=8, buses=(0,))
    dlg1 = can_dialog_factory(
        data_file=str(blf1), initial_paths=[str(dbc1)]
    )
    try:
        _pump_until(dlg1, lambda: dlg1._prescan_state in ("done", "failed"))
        assert dlg1.bind_box.isChecked() is False
        assert dlg1.bind_content.isHidden() is True
    finally:
        dlg1._shutdown_prescan()
        dlg1.deleteLater()

    blf2, dbc2 = write_blf_pair(tmp_path / "two", n=8, buses=(0, 1))
    dlg2 = can_dialog_factory(
        data_file=str(blf2), initial_paths=[str(dbc2)]
    )
    try:
        _pump_until(dlg2, lambda: dlg2._prescan_state in ("done", "failed"))
        assert dlg2.bind_box.isChecked() is True
    finally:
        dlg2._shutdown_prescan()
        dlg2.deleteLater()


def test_channel_table_leaves_no_orphan_cell_widgets(can_dialog_factory, qapp, tmp_path):
    """重建通道表后视口里不能残留上一轮的单元格控件。

    setCellWidget 替换时不会销毁旧控件，它会留在 viewport 里继续绘制，
    坐标停在第一次布局时的原点（视口原点 = 第一行第一列），于是旧控件的
    文字会盖在「通道」列并跨到「别名」列。
    """
    full = write_dbc(tmp_path / "full.dbc")
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        initial_paths=[str(full), str(partial)], known_channels=[(0, 20), (1, 20)]
    )
    try:
        dlg._set_channel_binding(0, [str(partial)])
        dlg._rebuild_channel_table()
        qapp.processEvents()

        table = dlg.bind_table
        owned = {
            shiboken6.getCppPointer(table.cellWidget(r, c))
            for r in range(table.rowCount())
            for c in range(table.columnCount())
            if table.cellWidget(r, c) is not None
        }
        leftovers = [
            child for child in table.viewport().children()
            if isinstance(child, QWidget)
            and shiboken6.getCppPointer(child) not in owned
        ]
        assert leftovers == [], [type(w).__name__ for w in leftovers]

        for row in range(table.rowCount()):
            for column in range(table.columnCount()):
                widget = table.cellWidget(row, column)
                if widget is None:
                    continue
                visual = table.visualRect(table.model().index(row, column))
                actual = QRect(
                    widget.mapTo(table.viewport(), QPoint(0, 0)), widget.size()
                )
                assert actual == visual, (
                    f"第 {row} 行第 {column} 列的控件越界: "
                    f"实际 {actual.getRect()} vs 单元格 {visual.getRect()}"
                )
    finally:
        dlg.deleteLater()


def test_group_stays_collapsed_with_known_channels_and_no_binding(can_dialog_factory, qapp, tmp_path):
    blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(
        data_file="", initial_paths=[str(dbc)], known_channels=[(0, 20), (1, 5)]
    )
    try:
        assert not dlg.bind_box.isChecked()
        assert "2 个通道" in dlg.bind_box.summary()
    finally:
        dlg.deleteLater()


def test_group_starts_expanded_with_existing_binding_or_missing_channels(can_dialog_factory, qapp, tmp_path):
    blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    cfg = CanBindings.from_paths([str(dbc)], {1: (str(dbc),)}, {})
    dlg = can_dialog_factory(initial_paths=[str(dbc)], initial_cfg=cfg)
    try:
        assert dlg.bind_box.isChecked()
        assert "1 个通道" in dlg.bind_box.summary()
    finally:
        dlg.deleteLater()

    empty = can_dialog_factory()
    try:
        assert empty.bind_box.isChecked()
        assert not empty.bind_content.isHidden()
    finally:
        empty.deleteLater()


def _dialog_rect(dlg, widget) -> QRect:
    return QRect(widget.mapTo(dlg, QPoint(0, 0)), widget.size())


def _assert_layout_not_overlapping(dlg) -> None:
    table_rect = _dialog_rect(dlg, dlg.table)
    widgets = [
        dlg.add_btn, dlg.up_btn, dlg.down_btn, dlg.remove_btn,
        dlg.bind_box, dlg.remember_check, dlg.button_box,
    ]
    if dlg.notice.isVisibleTo(dlg):
        widgets.append(dlg.notice)
    for widget in widgets:
        assert widget.isVisibleTo(dlg)
        assert not table_rect.intersects(_dialog_rect(dlg, widget)), (
            f"表格与 {widget.objectName() or widget.text()} 重叠"
        )


@pytest.mark.parametrize("expand,notice", [(False, False), (True, False), (True, True)])
def test_layout_never_overlaps(can_dialog_factory, qapp, tmp_path, expand, notice):
    paths = [str(write_dbc(tmp_path / f"db{i}.dbc")) for i in range(6)]
    dlg = can_dialog_factory(
        initial_paths=paths, known_channels=[(0, 20), (1, 20), (2, 20)]
    )
    try:
        dlg.show()
        qapp.processEvents()
        if expand:
            dlg.bind_box.setChecked(True)
        if notice:
            dlg.set_notice("上次使用的数据库中有 2 个文件不存在或无法读取。")
        qapp.processEvents()
        _assert_layout_not_overlapping(dlg)
        cap = dlg.screen().availableGeometry().height() - 80
        assert dlg.height() >= min(dlg.minimumSizeHint().height(), cap)
        height = dlg.height()
        dlg.bind_box.setChecked(not dlg.bind_box.isChecked())
        dlg.bind_box.setChecked(expand)
        qapp.processEvents()
        assert dlg.height() >= height
        _assert_layout_not_overlapping(dlg)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_status_column_fits_longest_fixed_status(can_dialog_factory, qapp):
    """状态列必须容得下**最宽平台**的固定文案（Windows 约 120px）。

    列宽是写死的常量，字体却随平台变，所以断言要量真实字体而不是写死数字。
    """
    dlg = can_dialog_factory()
    try:
        metrics = QFontMetrics(dlg.table.font())
        available = dlg.table.columnWidth(6) - 12
        for text in ("✔ 已加载", "⚠ 无 CAN 报文", "✖ 文件不存在"):
            assert metrics.horizontalAdvance(text) <= available, text
    finally:
        dlg.deleteLater()


def test_dropping_a_dbc_file_onto_the_pool_table_still_adds_it(can_dialog_factory, qapp, tmp_path):
    """评审 P1：库表接受自定义 MIME 后，外部文件拖入必须显式转发，不能靠冒泡。"""
    blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    extra = write_dbc(tmp_path / "extra.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc)]
    )
    try:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(extra))])
        _keep_alive.append(mime)

        enter = QDragEnterEvent(
            QPoint(5, 5), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        dlg.table.dragEnterEvent(enter)
        assert enter.isAccepted(), "表格必须接受外部文件拖入"

        event = QDropEvent(
            QPointF(5, 5), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        dlg.table.dropEvent(event)
        assert str(extra) in [r.path for r in dlg.rows]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_removing_a_bound_library_warns_and_falls_back_with_notice(can_dialog_factory, qapp, tmp_path):
    """评审 P1：绑定被移除后不能静默放宽，必须提示。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=16, buses=(0, 1))
    partial = write_dbc(tmp_path / "partial.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(partial)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg._set_channel_binding(1, [str(partial)])
        assert dlg._bindings.get(1) == (str(partial),)

        dlg.table.selectRow(1)   # partial 在第二行
        dlg._on_remove()

        assert 1 not in dlg._bindings
        assert "改为使用全局库" in dlg.notice.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_dropping_a_file_onto_the_channel_table_adds_it_to_the_pool(can_dialog_factory, qapp, tmp_path):
    """通道表也显式转发外部文件，不依赖 ignore 冒泡。"""
    blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    extra = write_dbc(tmp_path / "extra.dbc", CAN_FRAMES[:1])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc)]
    )
    try:
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(extra))])
        _keep_alive.append(mime)
        event = QDropEvent(
            QPointF(5, 5), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
        dlg.bind_table.dropEvent(event)
        assert str(extra) in [r.path for r in dlg.rows]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_a_manual_expand_survives_channel_table_rebuilds(can_dialog_factory, qapp, tmp_path):
    blf, dbc = write_blf_pair(tmp_path, n=8, buses=(0,))
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg.bind_box.isChecked() is False

        dlg.bind_box.setChecked(True)
        dlg._rebuild_channel_table()

        assert dlg.bind_box.isChecked() is True
        assert dlg.bind_content.isHidden() is False
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 库组合推荐：推荐区只报「每条 CAN 推荐什么」，不复述用户当前绑定；
# 推荐范围只在用户已添加的库里
# ---------------------------------------------------------------------------

def test_the_recommendation_lists_each_can_and_its_library(
        can_dialog_factory, qapp, tmp_path):
    """推荐区只给建议：逐条 CAN 列出推荐库，不混入「你已绑了什么」。

    现状（当前绑定能解多少）由通道绑定表与小结点明。推荐区混进现状会让
    「建议」和「事实」分不清，用户也看不出哪部分需要自己动手。
    """
    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0, 1))
    dbc_extra = write_dbc(
        tmp_path / "extra.dbc", [_frame(can_id=0x7FF, name="Extra")]
    )
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full), str(dbc_extra)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        channel_text = dlg.recommend_channel.text()
        assert "预扫推荐" in channel_text
        assert "CAN1" in channel_text and "CAN2" in channel_text
        assert channel_text.count("→") == 2, "每条 CAN 一行「→ 推荐库」"
        assert "你已绑" not in channel_text, "推荐区不复述当前绑定"
        assert dlg.recommend_pool.isHidden(), \
            "有按通道推荐时不再另起一行全局组合 —— 两套口径同屏会让人对不上号"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_the_recommendation_only_covers_the_libraries_the_user_added(
        can_dialog_factory, qapp, tmp_path):
    """推荐只在用户已添加的库里算：不扫描目录、不引入用户没加过的库。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0, 1))
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_full)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        rec = dlg._recommendation
        assert rec is not None
        assert set(rec.libraries) <= {str(dbc_full)}
        assert set(rec.per_library) == {str(dbc_full)}
        for chan_rec in rec.per_channel.values():
            assert set(chan_rec.libraries) <= {str(dbc_full)}
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_the_sampled_recommendation_marks_its_percentages_as_estimates(
        can_dialog_factory, qapp, tmp_path, monkeypatch):
    """采样模式下推荐的百分比同样带「≈」：估计值不能看起来像精确值。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=8, buses=(0,))
    monkeypatch.setattr("src.data.blf_loader.BLF_SCAN_CHUNK_MESSAGES", 4)
    monkeypatch.setattr(
        "src.ui.dialogs.can_db_selector.BLF_PRESCAN_SAMPLE_FRAMES", 4
    )
    dlg = can_dialog_factory(data_file=str(blf), initial_paths=[str(dbc_full)])
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        assert dlg._prescan_truncation.get("reason") == "max_frames"
        assert "≈" in dlg.recommend_channel.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 「推荐库置顶」「按推荐绑定」：只增不减 + 不覆盖用户手动改过的绑定
# ---------------------------------------------------------------------------

def _three_library_pool(tmp_path):
    """三个库的池：full 覆盖日志主体，extra 补 0x7FF，unused 什么都不覆盖。

    unused 让「推荐库置顶」有活可干（推荐库是池的真子集），否则「按推荐绑定」
    也无事可做，测不出「只改该改的通道」这条语义。
    """
    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0, 1))
    dbc_extra = write_dbc(
        tmp_path / "extra.dbc", [_frame(can_id=0x7FF, name="Extra")]
    )
    dbc_unused = write_dbc(
        tmp_path / "unused.dbc", [_frame(can_id=0x321, name="Unused")]
    )
    return blf, dbc_full, dbc_extra, dbc_unused


def test_applying_the_recommendation_only_moves_rows_up(
        can_dialog_factory, qapp, tmp_path):
    """「推荐库置顶」只增不减：不删库、不新增库、不改通道绑定。

    但它**会**改优先级 —— 池顺序即同 ID 多库时的 first-match 优先级，
    所以提示条必须写明「解码结果可能随之改变」。
    """
    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_unused), str(dbc_extra), str(dbc_full)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        before = [r.path for r in dlg.rows]
        assert dlg.apply_recommend_btn.isEnabled()
        dlg.apply_recommend_btn.click()
        after = [r.path for r in dlg.rows]
        assert set(after) == set(before), "库集合不得改变"
        assert len(after) == len(before), "不得新增用户没加过的库"
        assert dlg._bindings == {}, "不得改通道绑定"
        rec = dlg._recommendation
        assert after[:len(rec.libraries)] == list(rec.libraries), \
            "推荐库必须被置顶且保持推荐顺序"
        assert "解码结果可能随之改变" in dlg.notice.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_binding_by_recommendation_never_overwrites_a_manual_binding(
        can_dialog_factory, qapp, tmp_path):
    """用户本次会话手动改过的绑定不被「按推荐绑定」覆盖。"""
    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_full), str(dbc_extra), str(dbc_unused)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg._set_channel_binding(0, [str(dbc_extra)])
        assert dlg._bindings[0] == (str(dbc_extra),)
        assert dlg.bind_recommend_btn.isEnabled(), "还有别的通道待改"
        # 待改列表必须把手动改过的 CAN1 排除在外 —— 界面上的「未动」承诺
        # 现在由按钮文案承担。
        assert "CAN1" not in dlg.bind_recommend_btn.text()
        assert "CAN2" in dlg.bind_recommend_btn.text()
        dlg.bind_recommend_btn.click()
        assert dlg._bindings[0] == (str(dbc_extra),), \
            "手动改过的绑定不得被推荐覆盖"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_binding_by_recommendation_can_fix_a_config_supplied_binding(
        can_dialog_factory, qapp, tmp_path):
    """配置带进来的绑定不算「手动改过」：F 路径正是靠换配置来修正绑定。"""
    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    # CAN2 的推荐是「full + extra」，与配置里只绑 full 不同 → 能被改写
    cfg = CanBindings.from_paths(
        [str(dbc_full), str(dbc_extra), str(dbc_unused)],
        by_channel={1: (str(dbc_full),)},
    )
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_full), str(dbc_extra), str(dbc_unused)],
        initial_cfg=cfg,
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._bindings[1] == (str(dbc_full),)
        dlg.bind_recommend_btn.click()
        assert dlg._bindings.get(1) == (str(dbc_full), str(dbc_extra)), \
            "配置带进来的绑定必须能被推荐改写"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_the_recommendation_buttons_are_disabled_without_a_recommendation(
        can_dialog_factory, qapp, tmp_path):
    """没有推荐时两个按钮置灰 —— 别让用户点一个必然无动作的按钮。"""
    blf, dbc_full = write_blf_pair(tmp_path, n=24, buses=(0, 1))
    dlg = can_dialog_factory(data_file=str(blf), initial_paths=[str(dbc_full)])
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        rec = dlg._recommendation
        assert rec is not None and rec.libraries
        assert dlg.apply_recommend_btn.isEnabled() is False, \
            "推荐库已在池首且顺序一致时，点了也不会变"
        assert dlg.bind_recommend_btn.isEnabled() is False
        assert dlg.bind_recommend_btn.text() == "按推荐绑定"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_loading_a_config_clears_the_manual_binding_marks(
        can_dialog_factory, qapp, tmp_path, monkeypatch):
    """载入配置带来的绑定不算「手动改过」：此前的手动标记必须清掉。

    否则「按推荐绑定」会永远跳过这些通道 —— 用户在 F 路径就再也改不回推荐值。
    """
    import yaml

    import src.ui.dialogs.can_db_selector as cds
    from src.data.can_bindings import CanBindings

    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    target = tmp_path / "shared.canview.yaml"
    shared = CanBindings.from_paths(
        [str(dbc_full), str(dbc_extra)], {1: (str(dbc_full),)}, {}
    )
    target.write_text(
        yaml.safe_dump(shared.to_yaml_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_full), str(dbc_extra), str(dbc_unused)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg._set_channel_binding(0, [str(dbc_extra)])
        assert dlg._bindings_touched == {0}, "手动改绑要留下标记"
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(target), "")),
        )
        dlg._on_load_config()
        assert dlg._bindings_touched == set(), \
            "配置带进来的绑定不是手动改的，标记必须清掉"
        assert dlg._bindings.get(1) == (str(dbc_full),)
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_removing_a_bound_library_does_not_mark_the_channel_as_manual(
        can_dialog_factory, qapp, tmp_path):
    """移除库导致的绑定收敛是副作用，不是「用户手动改绑这条通道」。

    标成手动的话，「按推荐绑定」就再也管不到这条通道了。
    """
    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_full), str(dbc_extra), str(dbc_unused)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg._set_channel_binding(0, [str(dbc_full), str(dbc_extra)])
        assert dlg._bindings_touched == {0}
        dlg._bindings_touched.clear()
        # 移除 extra.dbc → CAN1 的绑定被动收敛
        dlg.table.selectRow(1)
        dlg.remove_btn.click()
        assert dlg._bindings.get(0) == (str(dbc_full),)
        assert dlg._bindings_touched == set(), "移除库的副作用不算手动改绑"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_load_config_reorders_existing_pool_to_yaml_priority(can_dialog_factory, qapp, tmp_path, monkeypatch):
    """P1-3（第 5 轮）：载入配置必须把已有池重排成 YAML 顺序。

    YAML 有序池 = 分享者的 first-match 优先级；add_paths 只追加不重排，
    旧序保留会让同 ID 多库取错赢家（静默解出错误物理值）。YAML 未包含的
    行保持相对顺序垫底（非破坏性）；显式载入置 _user_edited 防预扫重排。
    """
    import yaml

    import src.ui.dialogs.can_db_selector as cds
    from src.data.can_bindings import CanBindings

    a = str(write_dbc(tmp_path / "a.dbc"))
    b = str(write_dbc(tmp_path / "b.dbc"))
    c = str(write_dbc(tmp_path / "c.dbc"))
    target = tmp_path / "shared.canview.yaml"
    sharer = CanBindings.from_paths([b, a], {}, {})
    target.write_text(
        yaml.safe_dump(sharer.to_yaml_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    dlg = can_dialog_factory(initial_paths=[a, b, c])
    try:
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(target), "")),
        )
        dlg._on_load_config()
        assert [r.path for r in dlg._rows] == [b, a, c], "池序必须按 YAML 优先级"
        assert dlg._user_edited is True, "显式载入后预扫自动排序不得覆盖"
        assert dlg.get_result_config().pool == (b, a, c)
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_load_config_appends_new_paths_then_reorders(can_dialog_factory, qapp, tmp_path, monkeypatch):
    """P1-3 混合场景：YAML 含当前行以外的新库 → 先追加再整体按 YAML 序重排。"""
    import yaml

    import src.ui.dialogs.can_db_selector as cds
    from src.data.can_bindings import CanBindings

    a = str(write_dbc(tmp_path / "a.dbc"))
    b = str(write_dbc(tmp_path / "b.dbc"))
    target = tmp_path / "shared.canview.yaml"
    sharer = CanBindings.from_paths([b, a], {}, {})
    target.write_text(
        yaml.safe_dump(sharer.to_yaml_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    dlg = can_dialog_factory(initial_paths=[a])
    try:
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(target), "")),
        )
        dlg._on_load_config()
        assert [r.path for r in dlg._rows] == [b, a]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_load_config_duplicate_pool_paths_keep_first_index(can_dialog_factory, qapp, tmp_path, monkeypatch):
    """复审 NB-2：YAML 池含重复路径时按首次出现索引排序（first-match 语义）。"""
    import yaml

    import src.ui.dialogs.can_db_selector as cds
    from src.data.can_bindings import CanBindings

    a = str(write_dbc(tmp_path / "a.dbc"))
    b = str(write_dbc(tmp_path / "b.dbc"))
    target = tmp_path / "dup.canview.yaml"
    sharer = CanBindings.from_paths([b, a, b], {}, {})
    target.write_text(
        yaml.safe_dump(sharer.to_yaml_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    dlg = can_dialog_factory(initial_paths=[a, b])
    try:
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(target), "")),
        )
        dlg._on_load_config()
        assert [r.path for r in dlg._rows] == [b, a]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_a_small_channel_gets_a_hint_even_though_it_is_below_the_threshold(
        can_dialog_factory, qapp, tmp_path):
    """占比低的通道拿不到按通道推荐，但仍要单独提示它该绑哪个库。

    小通道同样可能是跨通道串库的高风险通道：两个库定义了同一个 ID 时，按
    池顺序解会解错其中一路。静默掉等于把风险藏起来。
    """
    t0 = 1_700_000_000.0
    rows = make_blf_messages(t0, n=1000, buses=(0,), with_unmatched=False)
    rows += make_blf_messages(t0, n=2, buses=(1,), with_unmatched=False)
    blf = write_blf(tmp_path / "small_channel.blf", rows)
    # 两个库都定义了同一批报文 → 未绑定的小通道按池顺序解可能解错
    dbc_a = write_dbc(tmp_path / "a.dbc", CAN_FRAMES)
    dbc_b = write_dbc(tmp_path / "b.dbc", CAN_FRAMES)
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_a), str(dbc_b)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        rec = dlg._recommendation
        assert rec is not None
        assert 1 not in rec.per_channel, "小通道仍不进按通道推荐"
        assert 1 in rec.hints, "但必须有补充提示"
        hint_text = dlg.recommend_hint.text()
        assert "小通道提示" in hint_text
        assert "CAN2" in hint_text
        assert "可能解错" in hint_text
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_the_small_channel_hint_disappears_once_the_binding_covers_it(
        can_dialog_factory, qapp, tmp_path):
    """小通道提示描述的是「当前绑定」的缺口：按提示绑好后必须立刻消失。

    只刷新文本、不重算推荐，会把改绑前的结论留在界面上 —— 那时它已经是
    假话（明明已经绑好，还在说「按全局池顺序可能解错」）。
    """
    t0 = 1_700_000_000.0
    rows = make_blf_messages(t0, n=1000, buses=(0,), with_unmatched=False)
    rows += make_blf_messages(t0, n=2, buses=(1,), with_unmatched=False)
    blf = write_blf(tmp_path / "small_channel.blf", rows)
    dbc_a = write_dbc(tmp_path / "a.dbc", CAN_FRAMES)
    dbc_b = write_dbc(tmp_path / "b.dbc", CAN_FRAMES)
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_a), str(dbc_b)]
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert 1 in dlg._recommendation.hints
        assert dlg.recommend_hint.isHidden() is False

        dlg._set_channel_binding(1, [str(dbc_a)])
        assert 1 not in dlg._recommendation.hints, \
            "绑定已覆盖该通道，提示必须随推荐重算一起消失"
        assert dlg.recommend_hint.isHidden() is True
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# 批 4 回归：P1-7 覆盖率守门、P1-8 采样闸门、P1-9 胜者提示、
# P1-10 多库提示、P1-11 失效绑定口径一致、P2-21 空推荐块收起
# ---------------------------------------------------------------------------


def test_bind_recommendation_never_narrows_coverage_for_bound_or_unbound(
        can_dialog_factory, qapp, tmp_path):
    """P1-7：推荐集合若覆盖帧数低于当前可解帧数，不得列入待改列表。"""
    from src.data.can_db_recommend import ChannelRecommendation, PoolRecommendation

    t0 = 1_700_000_000.0
    rows = make_blf_messages(t0, n=100, buses=(0,), with_unmatched=False)
    rows += [{"timestamp": t0, "channel": 1, "can_id": 0x1A0, "data": b"\x00" * 8}] * 20
    rows += [{"timestamp": t0 + 0.01, "channel": 1, "can_id": 0x201, "data": b"\x00" * 8}] * 2
    blf = write_blf(tmp_path / "narrow.blf", rows)
    dbc_a = write_dbc(tmp_path / "a.dbc", [_frame(can_id=0x1A0, name="A1A0")])
    dbc_b = write_dbc(tmp_path / "b.dbc", [_frame(can_id=0x201, name="B201")])

    # 1) 已有绑定 {a, b}
    cfg = CanBindings.from_paths(
        [str(dbc_a), str(dbc_b)], by_channel={1: (str(dbc_a), str(dbc_b))},
    )
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_a), str(dbc_b)],
        initial_cfg=cfg,
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_is_exact()
        assert 1 not in dlg._pending_bind_channels()
        # 即使推荐对象被注入更窄子集，覆盖率守门仍须拦截
        dlg._recommendation = PoolRecommendation(
            libraries=(str(dbc_a),),
            covered_frames=120,
            total_frames=122,
            per_library={},
            per_channel={
                1: ChannelRecommendation(1, (str(dbc_a),), 20, 22),
            },
        )
        assert dlg._pending_bind_channels() == []
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()

    # 2) 未绑定（使用全局池 {a, b}，覆盖 22 帧）同样不得被收窄到仅 a（20 帧）
    dlg_unbound = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_a), str(dbc_b)],
    )
    try:
        _pump_until(dlg_unbound, lambda: dlg_unbound._prescan_state in ("done", "failed"))
        dlg_unbound._recommendation = PoolRecommendation(
            libraries=(str(dbc_a),),
            covered_frames=120,
            total_frames=122,
            per_library={},
            per_channel={
                1: ChannelRecommendation(1, (str(dbc_a),), 20, 22),
            },
        )
        assert dlg_unbound._pending_bind_channels() == []
    finally:
        dlg_unbound._shutdown_prescan()
        dlg_unbound.deleteLater()


def test_sampled_mode_disables_bind_recommendation(
        can_dialog_factory, qapp, tmp_path, monkeypatch):
    """P1-8：采样模式下「按推荐绑定」禁用且直调不写硬绑定，置顶仍可用。"""
    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    monkeypatch.setattr("src.data.blf_loader.BLF_SCAN_CHUNK_MESSAGES", 4)
    monkeypatch.setattr(
        "src.ui.dialogs.can_db_selector.BLF_PRESCAN_SAMPLE_FRAMES", 4
    )
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_unused), str(dbc_extra), str(dbc_full)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert not dlg._prescan_is_exact()
        assert dlg.bind_recommend_btn.isEnabled() is False
        assert "采样" in dlg.bind_recommend_btn.toolTip()
        assert dlg.apply_recommend_btn.isEnabled() is True

        dlg._on_bind_recommendation()
        assert dlg._bindings == {}, "采样态不得写入硬绑定"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_bind_recommendation_warns_when_winner_changes(
        can_dialog_factory, qapp, tmp_path):
    """P1-9：绑定翻转同 ID 多库胜者时，notice 与 tooltip 必须对等提示风险。"""
    t0 = 1_700_000_000.0
    rows = [
        {"timestamp": t0 + i * 0.01, "channel": 0, "can_id": 0x100, "data": b"\x00" * 8}
        for i in range(10)
    ] + [
        {"timestamp": t0 + i * 0.01, "channel": 0, "can_id": 0x200, "data": b"\x00" * 8}
        for i in range(6)
    ]
    blf = write_blf(tmp_path / "winner.blf", rows)
    frame_a = {
        **_frame(can_id=0x100, name="A100"),
        "signals": ({**_frame(can_id=0x100)["signals"][0], "factor": 1.0},),
    }
    frame_b = {
        **_frame(can_id=0x100, name="B100"),
        "signals": ({**_frame(can_id=0x100)["signals"][0], "factor": 10.0},),
    }
    dbc_a = write_dbc(tmp_path / "a.dbc", [frame_a])
    dbc_b = write_dbc(tmp_path / "b.dbc", [frame_b, _frame(can_id=0x200, name="B200")])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_a), str(dbc_b)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_is_exact()
        assert "解码结果可能随之改变" in dlg.bind_recommend_btn.toolTip()
        assert dlg.bind_recommend_btn.isEnabled()

        dlg.bind_recommend_btn.click()
        assert dlg._bindings[0] == (str(dbc_b),)
        assert "CAN1" in dlg.notice.text()
        assert "解码结果可能随之改变" in dlg.notice.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_small_channel_hint_renders_multiple_libraries(
        can_dialog_factory, qapp, tmp_path):
    """P1-10：小通道提示含多个互补库时，UI 须全部列出。"""
    t0 = 1_700_000_000.0
    rows = [
        {"timestamp": t0 + i * 0.001, "channel": 0, "can_id": 0x100, "data": b"\x00" * 8}
        for i in range(1000)
    ] + [
        {"timestamp": t0, "channel": 1, "can_id": 0x200, "data": b"\x00" * 8},
        {"timestamp": t0 + 0.01, "channel": 1, "can_id": 0x300, "data": b"\x00" * 8},
    ]
    blf = write_blf(tmp_path / "multi_hint.blf", rows)
    dbc_a = write_dbc(
        tmp_path / "a.dbc",
        [_frame(can_id=0x100, name="A100"), _frame(can_id=0x200, name="A200")],
    )
    dbc_b = write_dbc(tmp_path / "b.dbc", [_frame(can_id=0x200, name="B200")])
    dbc_c = write_dbc(tmp_path / "c.dbc", [_frame(can_id=0x300, name="C300")])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_a), str(dbc_b), str(dbc_c)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert "a.dbc + c.dbc" in dlg.recommend_hint.text()
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_stale_binding_matches_global_pool_fallback_everywhere(
        can_dialog_factory, qapp, tmp_path):
    """P1-11：绑定指向已不在可用池的库时，命中/摘要/按钮与 get_result_config 一致。"""
    t0 = 1_700_000_000.0
    rows = make_blf_messages(t0, n=20, buses=(0,), with_unmatched=False)
    blf = write_blf(tmp_path / "stale.blf", rows)
    dbc_good = write_dbc(tmp_path / "good.dbc", CAN_FRAMES)
    gone_path = str(tmp_path / "gone.dbc")
    cfg = CanBindings.from_paths([gone_path], by_channel={0: (gone_path,)})
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_good)], initial_cfg=cfg,
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        hit_text, _tip = dlg._channel_hit(0)
        assert "100%" in hit_text
        assert "100%" in dlg.bind_summary.text()
        btn = dlg.bind_table.cellWidget(0, 2)
        assert btn.text() == "good.dbc"
        action = next(a for a in btn.menu().actions() if a.text() == "good.dbc")
        assert action.isChecked() is True
        assert dlg.get_result_config().by_channel == {}
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_recommend_box_stays_hidden_when_no_text_to_show(
        can_dialog_factory, qapp, tmp_path):
    """P2-21：库池与日志 0 交集（无任何推荐或提示文案）时整块收起。"""
    t0 = 1_700_000_000.0
    rows = [
        {"timestamp": t0, "channel": 0, "can_id": 0x100, "data": b"\x00" * 8}
    ]
    blf = write_blf(tmp_path / "no_overlap.blf", rows)
    dbc_unused = write_dbc(tmp_path / "unused.dbc", [_frame(can_id=0x777, name="U")])
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=[str(dbc_unused)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_state == "done"
        assert dlg._recommendation is not None
        assert dlg.recommend_box.isHidden() is True
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


# ---------------------------------------------------------------------------
# P2-16：载入配置整份不可用时只换提示，不碰任何已选/已排/预扫状态
# ---------------------------------------------------------------------------


def _dialog_snapshot(dlg) -> dict:
    cfg = dlg.get_result_config()
    table = dlg.bind_table
    return {
        "pool": cfg.pool,
        "by_channel": dict(cfg.by_channel),
        "alias": dict(cfg.alias),
        "rows": [r.path for r in dlg.rows],
        "user_edited": dlg._user_edited,
        "touched": set(dlg._bindings_touched),
        "recommendation": dlg._recommendation,
        "recommend_text": (
            dlg.recommend_channel.text(),
            dlg.recommend_pool.text(),
            dlg.recommend_hint.text(),
        ),
        "bind_text": dlg.bind_recommend_btn.text(),
        "bind_enabled": dlg.bind_recommend_btn.isEnabled(),
        "channel_items": [
            table.item(row, 0).text() if table.item(row, 0) else ""
            for row in range(table.rowCount())
        ],
        "channel_bindings": [
            table.cellWidget(row, 2).text()
            if table.cellWidget(row, 2) else ""
            for row in range(table.rowCount())
        ],
        "channel_aliases": [
            table.cellWidget(row, 1).text()
            if table.cellWidget(row, 1) else ""
            for row in range(table.rowCount())
        ],
        "prescan_state": dlg._prescan_state,
        "prescan_counts": dict(dlg._prescan_counts or {}),
        "prescan_total": dlg._prescan_total,
    }


def _write_bad_config_for_selector(tmp_path, kind) -> pathlib.Path:
    if kind == "missing":
        return tmp_path / "gone.canview.yaml"
    if kind == "bad-yaml":
        p = tmp_path / "bad.canview.yaml"
        p.write_text("::: [", encoding="utf-8")
        return p
    if kind == "future-schema":
        p = tmp_path / "future.canview.yaml"
        p.write_text(
            "schema: canview/9\ndatabases: [a.dbc]\nchannels: {}\n",
            encoding="utf-8",
        )
        return p
    if kind == "non-utf8":
        p = tmp_path / "gbk.canview.yaml"
        p.write_bytes(
            "schema: canview/1\ndatabases: []\nchannels:\n  '1':\n"
            "    alias: 动力\n".encode("gbk")
        )
        return p
    if kind == "invalid-channel-key":
        p = tmp_path / "key.canview.yaml"
        p.write_text(
            "schema: canview/1\ndatabases: []\nchannels:\n  '0': {}\n",
            encoding="utf-8",
        )
        return p
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", [
    "missing",
    "bad-yaml",
    "future-schema",
    "non-utf8",
    "invalid-channel-key",
])
def test_unusable_config_keeps_bindings_order_aliases_and_prescan_state(
        can_dialog_factory, qapp, tmp_path, monkeypatch, kind):
    """P2-16：整份读不了只换失败提示，绝不拿空 cfg 覆盖当前任何状态。"""
    import src.ui.dialogs.can_db_selector as cds

    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_full), str(dbc_extra), str(dbc_unused)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        assert dlg._prescan_is_exact()
        # 真手动绑定 + 手动调序 + 别名：失败载入后这些都必须原样保留。
        dlg._set_channel_binding(0, [str(dbc_extra)])
        dlg._aliases[0] = "动力CAN"
        dlg._on_alias_edited(0, "动力CAN")
        dlg._move_row(2, 0)  # unused 置顶 → _user_edited=True，行序不同于推荐
        dlg.set_notice("原有提示")
        assert dlg._user_edited is True
        assert dlg._bindings_touched == {0}
        before = _dialog_snapshot(dlg)
        assert before["recommendation"] is not None
        bad = _write_bad_config_for_selector(tmp_path, kind)

        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(bad), "")),
        )
        dlg._on_load_config()

        text = dlg.notice.text()
        assert dlg.notice.isVisibleTo(dlg) is True
        assert "载入配置失败，当前配置未变" in text
        assert "已载入配置" not in text
        assert "原有提示" not in text, "失败提示要替换旧提示，不能拼接成功文案"
        assert _dialog_snapshot(dlg) == before, "失败载入不得改写任何用户/预扫状态"
        # 仍可正常操作：按钮可用，点击后按原推荐绑定走
        assert dlg.bind_recommend_btn.isEnabled()
        dlg.bind_recommend_btn.click()
        assert dlg._bindings.get(1) == (str(dbc_full), str(dbc_extra))
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_load_config_with_soft_issues_still_applies_and_labels_them(
        can_dialog_factory, qapp, tmp_path, monkeypatch):
    """可应用的部分照常生效；提示开头是「已载入配置…以下问题被忽略/提示」。"""
    import src.ui.dialogs.can_db_selector as cds

    a = str(write_dbc(tmp_path / "a.dbc"))
    b = str(write_dbc(tmp_path / "b.dbc"))
    missing = str(tmp_path / "missing.dbc")
    target = tmp_path / "soft.canview.yaml"
    target.write_text(
        "schema: canview/1\ndatabases:\n"
        f"  - {a}\n  - {missing}\nchannels:\n  '2':\n    alias: 车身<CAN>\n",
        encoding="utf-8",
    )
    dlg = can_dialog_factory(initial_paths=[b])
    try:
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(target), "")),
        )
        dlg._on_load_config()
        text = dlg.notice.text()
        assert "已载入配置" in text
        assert "载入配置失败" not in text
        assert "以下问题被忽略或提示" in text, "soft issue 要显式标注而非混成成功"
        assert "数据库不存在" in text
        cfg = dlg.get_result_config()
        # YAML 里的缺失库保留为标红行（load_yaml 返回路径），旧行仍垫底。
        assert [r.path for r in dlg.rows] == [a, missing, b], \
            "新库按 YAML 顺序前置，旧行垫底；缺库行保留并标红"
        assert dlg.rows[1].missing is True
        # get_result_config 的池是「可用」行（按行序）：a 在 missing 前，b 垫底。
        assert cfg.pool == (a, b)
        assert cfg.alias == {1: "车身<CAN>"}, "alias-only 空绑定通道照常应用"
        assert dlg._bindings_touched == set()
        assert dlg._user_edited is True
        # 通道表里的别名照常应用（重建不丢）；新测不把表内原样文本当转义断言
        assert dlg.bind_table.cellWidget(0, 1).text() == "车身<CAN>"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_loading_a_valid_empty_pool_is_not_reported_as_failure(
        can_dialog_factory, qapp, tmp_path, monkeypatch):
    """合法空池（只有别名）可应用，无 issue 时没有「以下问题」尾巴。"""
    import src.ui.dialogs.can_db_selector as cds

    a = str(write_dbc(tmp_path / "a.dbc"))
    target = tmp_path / "alias.canview.yaml"
    target.write_text(
        "schema: canview/1\ndatabases: []\nchannels:\n  '1':\n"
        "    databases: []\n    alias: 动力CAN\n",
        encoding="utf-8",
    )
    dlg = can_dialog_factory(initial_paths=[a])
    try:
        dlg._set_channel_binding(0, [a])
        assert dlg._bindings_touched == {0}
        monkeypatch.setattr(
            cds.QFileDialog, "getOpenFileName",
            staticmethod(lambda *a_, **k_: (str(target), "")),
        )
        dlg._on_load_config()
        text = dlg.notice.text()
        assert "已载入配置" in text
        assert "载入配置失败" not in text
        assert "以下问题被忽略或提示" not in text
        assert dlg._aliases == {0: "动力CAN"}
        assert dlg._bindings == {}
        assert dlg._bindings_touched == set()
        assert [r.path for r in dlg.rows] == [a]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()






# ---------------------------------------------------------------------------
# P2-15：推荐绑定按完整 lost/gained/winner 投影守门（含 I-3 计数级回执）
# ---------------------------------------------------------------------------


def _can_frames_spec(*specs):
    """specs: (can_id, weight) → 单通道0 DBC 帧列表与对应 BLF 行。"""
    t0 = 1_700_000_000.0
    i = 0
    frames = []
    rows = []
    for can_id, weight in specs:
        frames.append(_frame(can_id=can_id, name=f"F{can_id:X}"))
        for _ in range(weight):
            rows.append({
                "timestamp": t0 + i * 0.01, "channel": 0,
                "can_id": can_id, "data": b"\x00" * 8,
            })
            i += 1
    return frames, rows


def _make_lost_guard_dialog(can_dialog_factory, tmp_path):
    """自然推荐下旧代码会写入、丢掉已解 ID 的通道（非注入 rec）。

    a{100} b{101,102} c{103} d{101,103}；CAN1 0x100×100,101×50,102×50,103×1。
    初始池 [b,a,d,c]，CAN1 绑定 {c,a}（当前解 101 帧），CAN2 绑定 {a}（6 帧）。
    全局推荐库为 a/b（各 150 帧）：置顶后池序 [a,b,d,c]；CAN1 的自然推荐
    {b,a}（200 帧，> 当前 101 帧）却丢 0x103×1。CAN2 推荐 {a} == 现状，
    不进入待改名单。注意全局推荐库集合不随池序变，但 per-channel 推荐库
    顺序会从 (b,a) 变为 (a,b)——这正是置顶后必须重算推荐对象的真场景。
    """
    frames_a = _can_frames_spec((0x100, 0))[0]
    frames_b = _can_frames_spec((0x101, 0), (0x102, 0))[0]
    frames_c = _can_frames_spec((0x103, 0))[0]
    frames_d = _can_frames_spec((0x101, 0), (0x103, 0))[0]
    _, rows1 = _can_frames_spec(
        (0x100, 100), (0x101, 50), (0x102, 50), (0x103, 1),
    )
    dbc_a = write_dbc(tmp_path / "a.dbc", frames_a)
    dbc_b = write_dbc(tmp_path / "b.dbc", frames_b)
    dbc_c = write_dbc(tmp_path / "c.dbc", frames_c)
    dbc_d = write_dbc(tmp_path / "d.dbc", frames_d)
    t0 = 1_700_000_000.0
    rows2 = []
    i = 0
    for can_id, weight in [(0x100, 6)]:
        for _ in range(weight):
            rows2.append({
                "timestamp": t0 + i * 0.01, "channel": 1,
                "can_id": can_id, "data": b"\x00" * 8,
            })
            i += 1
    blf = write_blf(tmp_path / "lost_guard.blf", rows1 + rows2)
    cfg = CanBindings.from_paths(
        [str(dbc_b), str(dbc_a), str(dbc_d), str(dbc_c)],
        by_channel={
            0: (str(dbc_c), str(dbc_a)),
            1: (str(dbc_a),),
        },
    )
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=list(cfg.pool), initial_cfg=cfg,
    )
    _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
    assert dlg._prescan_is_exact()
    names = {
        str(dbc_a): "a", str(dbc_b): "b", str(dbc_c): "c", str(dbc_d): "d",
    }
    got_names = [names[p] for p in dlg._recommendation.libraries]
    got_channels = {
        ch: (cr.libraries and [names[p] for p in cr.libraries], cr.covered_frames)
        for ch, cr in dlg._recommendation.per_channel.items()
    }
    assert got_names == ["a", "b"], (got_names, got_channels)
    rollups = dlg._channel_rollups()
    assert rollups[0][0] == 101
    assert rollups[1][0] == 6
    return dlg, {
        "a": str(dbc_a), "b": str(dbc_b), "c": str(dbc_c), "d": str(dbc_d),
    }


def test_lost_guard_refuses_write_with_tooltip_and_notice_receipt(
        can_dialog_factory, qapp, tmp_path):
    """第一守门先于覆盖总计比较：会丢已解 ID 的通道不可写入，且要有回执。"""
    dlg, libs = _make_lost_guard_dialog(can_dialog_factory, tmp_path)
    try:
        rec = dlg._recommendation
        # 防假红：这份自然推荐的总覆盖确实 200 > 101，只是 lost 拦下。
        from src.data.can_db_recommend import project_channel_binding
        proj = project_channel_binding(
            0, dlg._prescan_counts, dlg._id_index(),
            {libs["c"], libs["a"]}, {libs["a"], libs["b"]},
        )
        assert proj.lost == frozenset({(0x103, False)})
        assert proj.gained == frozenset({(0x101, False), (0x102, False)})
        assert proj.winner_changed == frozenset()
        assert proj.after_covered_frames == 200 > 101
        assert 0 in rec.per_channel and 1 in rec.per_channel
        assert 1 not in dlg._pending_bind_channels(), "CAN2 推荐与现状相同"
        # 新码：没有可写通道，按钮置灰；tooltip 有计数级 + 点名回执
        assert dlg._pending_bind_channels() == []
        assert dlg.bind_recommend_btn.isEnabled() is False
        assert dlg.bind_recommend_btn.text() == "按推荐绑定"
        tip = dlg.bind_recommend_btn.toolTip()
        assert "另有 1 个通道因会丢失已解 ID 而未改动" in tip
        assert "CAN1" in tip, "被守门拦下的通道要在 tooltip 点名"
        assert "会丢失已解 ID" in tip
        assert "因你手动改过绑定而保持不动" not in tip
        before = dlg._bindings[0]
        dlg._on_bind_recommendation()
        assert dlg._bindings[0] == before, "有 lost 的推荐不得写入（哪怕总数增加）"
        assert "已按推荐更新" not in dlg.notice.text(), "没写入不得报已写"
        assert "未改动" in dlg.notice.text(), "直调拒写也需计数级回执"
        assert dlg._bindings_touched == set(), "推荐拒绝不是手动改绑"
        assert "CAN1" in dlg.recommend_channel.text(), "推荐行文案保持原样"
        dlg._on_apply_recommendation()
        assert [r.path for r in dlg.rows][:3] == [
            libs["a"], libs["b"], libs["d"],
        ]
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_manual_exclusion_has_distinct_tooltip_sentence(
        can_dialog_factory, qapp, tmp_path):
    """手动改过的通道与系统 lost 守门用不同字段/文案，不能混为一谈。"""
    blf, dbc_full, dbc_extra, dbc_unused = _three_library_pool(tmp_path)
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_full), str(dbc_extra), str(dbc_unused)],
    )
    try:
        _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
        dlg._set_channel_binding(0, [str(dbc_extra)])
        tip = dlg.bind_recommend_btn.toolTip()
        assert "另有 1 个通道因你手动改过绑定而保持不动" in tip
        assert "CAN1" in tip
        assert "会丢失已解 ID" not in tip, "手动排除不得写成系统因 lost 拦下"
        assert dlg.bind_recommend_btn.isEnabled(), "其它通道仍可写"
        dlg.bind_recommend_btn.click()
        notice = dlg.notice.text()
        assert "已按推荐更新 CAN2" in notice
        assert "CAN1" not in notice, "notice 不列 manual 排除的通道"
        assert "另有 1 个通道因你手动改过绑定" not in notice, \
            "notice 只回执守卫拒写，不写 manual 计数"
        assert "会丢失已解 ID" not in notice
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def _gained_only_dialog(can_dialog_factory, tmp_path):
    """未绑定→? 不：初始已绑 a，推荐 {a,b} 仅获得 ID 新定义，无丢无换胜者。"""
    frames_a, _ = _can_frames_spec((0x102, 0), (0x103, 0))
    frames_b, _ = _can_frames_spec((0x100, 0), (0x101, 0))
    dbc_a = write_dbc(tmp_path / "gain_a.dbc", frames_a)
    dbc_b = write_dbc(tmp_path / "gain_b.dbc", frames_b)
    t0 = 1_700_000_000.0
    rows = []
    i = 0
    for can_id, weight in [(0x100, 2), (0x101, 2), (0x103, 5)]:
        for _ in range(weight):
            rows.append({
                "timestamp": t0 + i * 0.01, "channel": 0,
                "can_id": can_id, "data": b"\x00" * 8,
            })
            i += 1
    blf = write_blf(tmp_path / "gained_only.blf", rows)
    cfg = CanBindings.from_paths(
        [str(dbc_a), str(dbc_b)], by_channel={0: (str(dbc_a),)},
    )
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=list(cfg.pool), initial_cfg=cfg,
    )
    _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
    assert dlg._prescan_is_exact()
    return dlg, str(dbc_a), str(dbc_b)


def test_gained_only_binding_warns_new_definitions_not_winner_change(
        can_dialog_factory, qapp, tmp_path):
    """仅 gained 时用「未匹配 ID 获得新定义」告警，不称作同 ID 胜者换了。"""
    dlg, dbc_a, dbc_b = _gained_only_dialog(can_dialog_factory, tmp_path)
    try:
        rec = dlg._recommendation
        assert rec.per_channel[0].libraries == (dbc_a, dbc_b)
        assert rec.per_channel[0].covered_frames == 9
        assert dlg._pending_bind_channels() == [0]
        assert dlg.bind_recommend_btn.isEnabled()
        tip = dlg.bind_recommend_btn.toolTip()
        assert "未匹配 ID 获得新定义，解码结果可能随之改变" in tip
        assert "新增定义：CAN1" in tip
        assert "生效定义已变更" not in tip
        dlg._on_bind_recommendation()
        assert 0 not in dlg._bindings, "全池等价于未绑定"
        notice = dlg.notice.text()
        assert "已按推荐更新 CAN1 的通道绑定" in notice
        assert "未匹配 ID 获得新定义，解码结果可能随之改变" in notice
        assert "生效定义已变更" not in notice, "gained 不得说成同 ID 胜者换了"
        assert "因会丢失已解 ID" not in notice
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def _unbound_to_limited_dialog(can_dialog_factory, tmp_path):
    """未绑定全局池 → 限定到推荐库 b；全部 ID 保留、仅 0x101 胜者 a→b。"""
    dbc_a = write_dbc(
        tmp_path / "limit_a.dbc",
        _can_frames_spec((0x100, 0), (0x101, 0), (0x102, 0))[0],
    )
    dbc_b = write_dbc(
        tmp_path / "limit_b.dbc",
        _can_frames_spec((0x101, 0), (0x103, 0), (0x104, 0))[0],
    )
    dbc_c = write_dbc(
        tmp_path / "limit_c.dbc",
        _can_frames_spec((0x100, 0), (0x104, 0))[0],
    )
    t0 = 1_700_000_000.0
    rows = []
    i = 0
    for can_id, weight in [(0x101, 20), (0x103, 10), (0x104, 20)]:
        for _ in range(weight):
            rows.append({
                "timestamp": t0 + i * 0.01, "channel": 0,
                "can_id": can_id, "data": b"\x00" * 8,
            })
            i += 1
    blf = write_blf(tmp_path / "limit.blf", rows)
    dlg = can_dialog_factory(
        data_file=str(blf),
        initial_paths=[str(dbc_a), str(dbc_b), str(dbc_c)],
    )
    _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
    assert dlg._prescan_is_exact()
    return dlg, str(dbc_a), str(dbc_b), str(dbc_c)


def test_unbound_to_limited_all_ids_retained_is_allowed_and_warns_winner(
        can_dialog_factory, qapp, tmp_path):
    """收窄到推荐库但不丢任何已解 ID：允许写，按 winner_changed 告警。"""
    dlg, dbc_a, dbc_b, dbc_c = _unbound_to_limited_dialog(
        can_dialog_factory, tmp_path,
    )
    try:
        rec = dlg._recommendation
        assert rec.libraries == (dbc_b,)
        assert rec.per_channel[0].libraries == (dbc_b,)
        assert rec.per_channel[0].covered_frames == 50
        assert dlg._channel_rollups()[0][0] == 50
        assert dlg._pending_bind_channels() == [0], \
            "全部 IDs 保留且仅胜者变化，不得被 lost 守卫误拒"
        tip = dlg.bind_recommend_btn.toolTip()
        assert "生效定义将变：CAN1" in tip
        assert "同 ID 多库下 CAN1 的生效定义已变更，解码结果可能随之改变" in tip
        assert "未匹配 ID 获得新定义" not in tip
        assert "因会丢失已解 ID" not in tip
        dlg._on_bind_recommendation()
        assert dlg._bindings[0] == (dbc_b,)
        notice = dlg.notice.text()
        assert "已按推荐更新 CAN1 的通道绑定" in notice
        assert "同 ID 多库下 CAN1 的生效定义已变更，解码结果可能随之改变" in notice
        assert "未匹配 ID 获得新定义" not in notice
        assert "因会丢失已解 ID" not in notice, "无拒写时不追加该句"
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def _mixed_lost_dialog(can_dialog_factory, tmp_path):
    """CAN1（绑定 {b,a}）推荐 {c} 会丢 0x101×1；CAN2/3 无绑定收窄 {a,c}
    保留全部 ID 仅胜者变化。新计划只写 CAN2/3，notice 带守卫计数回执。"""
    dbc_a = write_dbc(
        tmp_path / "mix_a.dbc",
        _can_frames_spec(
            (0x100, 0), (0x101, 0), (0x103, 0),
        )[0],
    )
    dbc_b = write_dbc(
        tmp_path / "mix_b.dbc",
        _can_frames_spec((0x101, 0), (0x103, 0))[0],
    )
    dbc_c = write_dbc(
        tmp_path / "mix_c.dbc",
        _can_frames_spec((0x102, 0), (0x103, 0))[0],
    )
    t0 = 1_700_000_000.0
    rows = []
    i = 0
    per_channel = {
        0: [(0x101, 1), (0x102, 50), (0x103, 100)],
        1: [(0x100, 5), (0x101, 1), (0x102, 5)],
        2: [(0x100, 10), (0x101, 20), (0x102, 2), (0x103, 50)],
    }
    for channel, specs in per_channel.items():
        for can_id, weight in specs:
            for _ in range(weight):
                rows.append({
                    "timestamp": t0 + i * 0.01, "channel": channel,
                    "can_id": can_id, "data": b"\x00" * 8,
                })
                i += 1
    blf = write_blf(tmp_path / "mixed.blf", rows)
    cfg = CanBindings.from_paths(
        [str(dbc_c), str(dbc_b), str(dbc_a)],
        by_channel={0: (str(dbc_b), str(dbc_a))},
    )
    dlg = can_dialog_factory(
        data_file=str(blf), initial_paths=list(cfg.pool), initial_cfg=cfg,
    )
    _pump_until(dlg, lambda: dlg._prescan_state in ("done", "failed"))
    assert dlg._prescan_is_exact()
    return dlg, str(dbc_a), str(dbc_b), str(dbc_c)


def test_mixed_writable_channels_notice_has_guard_count_receipt(
        can_dialog_factory, qapp, tmp_path):
    """有可写通道时按钮启用；被 lost 拦下的通道不进 notice 改写名单，只给
    计数级回执；实际改写的 winner 告警只列真正写了的通道。"""
    dlg, dbc_a, dbc_b, dbc_c = _mixed_lost_dialog(
        can_dialog_factory, tmp_path,
    )
    try:
        rec = dlg._recommendation
        assert rec.libraries == (dbc_c, dbc_a)
        assert rec.per_channel[0].libraries == (dbc_c,)
        assert rec.per_channel[1].libraries == (dbc_a, dbc_c)
        assert rec.per_channel[2].libraries == (dbc_a, dbc_c)
        assert dlg._pending_bind_channels() == [1, 2], \
            "待改只含真正会写的 CAN2/CAN3"
        assert dlg.bind_recommend_btn.isEnabled()
        tip = dlg.bind_recommend_btn.toolTip()
        assert "另有 1 个通道因会丢失已解 ID 而未改动" in tip
        assert "CAN1" in tip
        assert "会丢失已解 ID" in tip
        assert "按推荐绑定（CAN2、CAN3）" == dlg.bind_recommend_btn.text()
        dlg._on_bind_recommendation()
        assert dlg._bindings[0] == (dbc_b, dbc_a), "lost 的 CAN1 保持原绑定"
        # wanted 按真实池序（c,b,a）排成 (c,a)，与 setter 的 allowed 顺序一致。
        assert dlg._bindings.get(1) == (dbc_c, dbc_a)
        assert dlg._bindings.get(2) == (dbc_c, dbc_a)
        notice = dlg.notice.text()
        assert "已按推荐更新 CAN2、CAN3 的通道绑定" in notice
        assert "同 ID 多库下 CAN2、CAN3 的生效定义已变更，解码结果可能随之改变" in notice
        assert "另有 1 个通道因会丢失已解 ID 而未改动" in notice
        assert "CAN1" not in notice, "被守门拒写的 CAN1 不得算入已写/风险名单"
        assert "已按推荐更新 CAN1" not in notice
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_pin_refreshes_recommendation_before_bind_guard_uses_it(
        can_dialog_factory, qapp, tmp_path):
    """真实顺序「先置顶 → 再绑定」：新推荐对象按新池序重算后才守门。"""
    dlg, libs = _make_lost_guard_dialog(can_dialog_factory, tmp_path)
    try:
        stale = dlg._recommendation
        stale_version = stale.per_channel[0].libraries
        assert stale_version == (libs["b"], libs["a"])
        dlg._on_apply_recommendation()
        fresh = dlg._recommendation
        assert fresh is not None and fresh is not stale, \
            "置顶后必须 _refresh_recommendation 重算，而非只刷按钮"
        assert [r.path for r in dlg.rows] == [
            libs["a"], libs["b"], libs["d"], libs["c"],
        ]
        # 池序翻转为 [a,b,d,c] 后，新对象 CAN1 的推荐库顺序真的变了:
        # (b,a) → (a,b)（贪心平手时先遇到 a），所以 tooltip/notice 必须对
        # 新对象守门，而不能拿旧对象充数。
        assert fresh.per_channel[0].libraries == (libs["a"], libs["b"])
        assert fresh.per_channel[0].libraries != stale_version
        assert 0 not in dlg._pending_bind_channels()
        assert dlg._pending_bind_channels() == []
        assert dlg.bind_recommend_btn.isEnabled() is False
        tip = dlg.bind_recommend_btn.toolTip()
        assert "另有 1 个通道因会丢失已解 ID 而未改动" in tip
        assert "CAN1" in tip
        before = dlg._bindings[0]
        dlg._on_bind_recommendation()
        assert dlg._bindings[0] == before
        assert "已按推荐更新" not in dlg.notice.text()
        # 把陈旧 rec 对象塞回：bind 入口开头重新刷新，不按陈旧对象写入。
        dlg._recommendation = stale
        dlg._on_bind_recommendation()
        assert dlg._recommendation is not stale, "bind 入口开头同样重算推荐"
        assert dlg._bindings[0] == before
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_recommend_texts_escape_html_in_channel_alias(can_dialog_factory):
    """V11 P2-09：推荐文案里的用户通道别名必须做 HTML 转义。"""
    from src.data.can_db_recommend import (
        ChannelHint,
        ChannelRecommendation,
        PoolRecommendation,
    )

    dlg = can_dialog_factory(initial_paths=[])
    try:
        dlg._aliases[0] = "<b&x>"
        rec = PoolRecommendation(
            libraries=("a.dbc",),
            covered_frames=100,
            total_frames=100,
            per_library={"a.dbc": 1.0},
            per_channel={
                0: ChannelRecommendation(
                    channel=0,
                    libraries=("a.dbc",),
                    covered_frames=100,
                    total_frames=100,
                )
            },
            hints={
                0: ChannelHint(
                    channel=0,
                    library="a.dbc",
                    total_frames=10,
                    gap_frames=5,
                    gain_frames=5,
                    risky=False,
                )
            },
        )
        chan_text = dlg._recommend_channel_text(rec)
        hint_text = dlg._recommend_hint_text(rec)
        for text in (chan_text, hint_text):
            assert "&lt;b&amp;x&gt;" in text
            assert "<b&x>" not in text
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()


def test_recommend_hint_gap_marks_approx_only_when_prescan_truncated(
    can_dialog_factory,
):
    """V11 P2-11：截断采样时小通道提示帧数标注「≈」，精确预扫时不标。"""
    from src.data.can_db_recommend import ChannelHint, PoolRecommendation

    dlg = can_dialog_factory(initial_paths=[])
    try:
        rec = PoolRecommendation(
            libraries=("a.dbc",),
            covered_frames=1000,
            total_frames=1000,
            per_library={"a.dbc": 1.0},
            per_channel={},
            hints={
                0: ChannelHint(
                    channel=0,
                    library="a.dbc",
                    total_frames=200,
                    gap_frames=120,
                    gain_frames=80,
                    risky=False,
                )
            },
        )
        dlg._prescan_state = "done"
        dlg._prescan_truncation = {}
        exact_text = dlg._recommend_hint_text(rec)
        assert "≈" not in exact_text
        assert "120" in exact_text and "80" in exact_text

        dlg._prescan_truncation = {"reason": "max_frames", "sampled": 1000}
        approx_text = dlg._recommend_hint_text(rec)
        assert "≈120" in approx_text
        assert "≈80" in approx_text
    finally:
        dlg._shutdown_prescan()
        dlg.deleteLater()
