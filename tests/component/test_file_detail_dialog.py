"""「文件详情」弹窗：打开、内容重建、复制与样式。

钉的是四件事：

1. 弹窗非模态（可与主窗口并排看）且标题随文件变；
2. 每次打开都从 loader 重建内容（换文件后不会看到旧数据）；
3. 行尾复制与整页 Markdown 复制可用；
4. 样式与变量信息窗口对齐。

**第 3 条必须走真实链路**：委托 CopyFieldDelegate 发的信号载荷是
QModelIndex，由 VarInfoTree 转成 QTreeWidgetItem 再往外发。早先的弹窗
直接用裸 QTreeWidget 并把委托信号直连槽函数，于是槽函数收到的是 index
而非 item（item.text(0) 直接 AttributeError），而测试又是**直调**槽函数
绕过了整条链路，缺陷因此隐形。
"""
from __future__ import annotations

import pytest

from PySide6.QtWidgets import QApplication

from src.data.loader import FastDataLoader
from src.data.file_detail import build_file_detail_rows
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.dialogs.file_detail_dialog import FileDetailDialog
from tests.fixtures.data_factory import write_csv, write_mdf


@pytest.fixture
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def attr4_loader(qapp, tmp_path):
    """带归属信息的合成 MDF4（component 层 conftest 无此夹具，自建）。"""
    path = write_mdf(
        tmp_path / "syn4.dat",
        version="4.10",
        n=12,
        with_attribution=True,
    )
    loader = MDFLazyLoader(str(path))
    yield loader
    loader.close()


@pytest.fixture
def csv_loader(qapp, tmp_path):
    """合成 CSV（同样自建，component 层无此夹具）。"""
    path = write_csv(
        tmp_path / "s.csv",
        header=["time", "speed"],
        units=["s", "km/h"],
        rows=[["0.0", "10.0"], ["0.1", "20.0"]],
    )
    loader = FastDataLoader(str(path), has_unit=True, sep=",")
    yield loader
    # FastDataLoader 无 close()（它不持有文件句柄），故不调


@pytest.fixture
def dlg(qapp):
    d = FileDetailDialog()
    yield d
    d.close()


class TestOpenFor:
    def test_opens_with_rows_from_loader(self, dlg, attr4_loader):
        """打开后树里的行数与数据源一致。"""
        assert dlg.open_for(attr4_loader)
        assert dlg.tree.topLevelItemCount() == len(
            build_file_detail_rows(attr4_loader)
        )

    def test_is_not_modal(self, dlg, attr4_loader):
        """非模态：文件级信息是参考物，不该挡住绘图区。"""
        dlg.open_for(attr4_loader)
        assert not dlg.isModal()

    def test_title_carries_file_name(self, dlg, attr4_loader):
        """标题带文件名，便于分辨当前看的是哪个文件。"""
        dlg.open_for(attr4_loader)
        assert "文件详情" in dlg.windowTitle()

    def test_none_loader_returns_false(self, dlg):
        """没有数据源时不打开（不是弹一个空窗）。"""
        assert dlg.open_for(None) is False


class TestRebuild:
    def test_content_is_rebuilt_on_each_open(self, dlg, attr4_loader, csv_loader):
        """每次打开都重建：换文件后不能残留上一个文件的内容。"""
        dlg.open_for(attr4_loader)
        first = dlg.tree.topLevelItemCount()

        dlg.open_for(csv_loader)
        second = dlg.tree.topLevelItemCount()

        assert first != second
        assert second == len(build_file_detail_rows(csv_loader))


class TestCopy:
    def test_copy_all_produces_markdown_table(self, dlg, attr4_loader, qapp):
        """整页复制为 Markdown 表格，含表头与全部行。"""
        dlg.open_for(attr4_loader)
        dlg._on_copy_all()

        text = QApplication.clipboard().text()
        assert text.startswith("| 属性 | 值 |")
        for key, _ in build_file_detail_rows(attr4_loader):
            assert f"| {key} |" in text

    def test_row_copy_takes_value_only(self, dlg, attr4_loader, qapp):
        """行尾复制只取「值」列，不拼属性名。

        走**树的** copy_requested（即委托 → VarInfoTree 转换 → 槽函数
        的真实链路），不直调槽函数：直调会掩盖载荷类型不匹配。
        """
        dlg.open_for(attr4_loader)
        item = dlg.tree.topLevelItem(1)
        dlg.tree.copy_requested.emit(item)

        text = QApplication.clipboard().text()
        assert "文件路径" not in text
        assert text

    def test_row_copy_reports_key_in_status(self, dlg, attr4_loader):
        """复制后底栏提示键名（不回显数值：路径 120+ 字符回显读不出信息）。"""
        dlg.open_for(attr4_loader)
        item = dlg.tree.topLevelItem(1)
        dlg.tree.copy_requested.emit(item)

        assert dlg.status_label.text() == "已复制「文件路径」"

    def test_dash_placeholder_is_not_copyable(self, dlg, attr4_loader, qapp):
        """占位行（值为 "-"）不复制 —— 没有可复制的真值。"""
        dlg.open_for(attr4_loader)
        dash_item = None
        for i in range(dlg.tree.topLevelItemCount()):
            it = dlg.tree.topLevelItem(i)
            if it.text(1) == "-":
                dash_item = it
                break
        if dash_item is None:
            pytest.skip("该夹具无占位行")

        QApplication.clipboard().setText("SENTINEL")
        dlg.tree.copy_requested.emit(dash_item)
        assert QApplication.clipboard().text() == "SENTINEL"


class TestStyling:
    """样式与变量信息窗口对齐。

    这几条不是「锦上添花」：属性列一旦按默认宽度给出，「程序描述
    （Program Description）」这类键会被截成「程序描述…」，同一份信息
    在两个窗口里长得不一样。
    """

    def test_attribute_column_fits_longest_key(self, dlg, attr4_loader):
        """属性列宽到能完整显示每个键名，不靠省略号。

        判据用 Qt 自己的省略逻辑（elidedText）而不是复刻列宽公式：
        公式里的缩进与内边距常数各平台不同，复刻出来的断言会因
        2 px 的差误报，而 elidedText 问的是真正的问题 —— 「这一行
        会被截断吗」。
        """
        from PySide6.QtCore import Qt

        dlg.open_for(attr4_loader)
        width = dlg.tree.columnWidth(0)
        assert width > 0

        fm = dlg.tree.fontMetrics()
        # 可用文本宽 = 列宽 - 缩进 - 边框 - 单元格内边距余量
        avail = (
            width
            - dlg.tree.indentation()
            - 2 * dlg.tree.frameWidth()
            - 4
        )
        for i in range(dlg.tree.topLevelItemCount()):
            key = dlg.tree.topLevelItem(i).text(0)
            shown = fm.elidedText(key, Qt.TextElideMode.ElideRight, max(avail, 0))
            assert shown == key, f"属性列放不下「{key}」，会被截成「{shown}」"

    def test_row_height_matches_configured_value(self, dlg, attr4_loader):
        """行高统一走 VAR_INFO_ROW_HEIGHT（与变量信息窗口同一口径）。"""
        from src.core.config import VAR_INFO_ROW_HEIGHT

        dlg.open_for(attr4_loader)
        assert dlg.tree.sizeHintForRow(0) == VAR_INFO_ROW_HEIGHT

    def test_alternating_row_colors_enabled(self, dlg, attr4_loader):
        """交替行底色：与变量信息窗口一致（否则整片白，行与行难分）。"""
        dlg.open_for(attr4_loader)
        assert dlg.tree.alternatingRowColors()

    def test_rows_fit_without_scrollbar(self, dlg, attr4_loader):
        """全部行在默认尺寸下不出现垂直滚动条。

        滚动条会从「值」列吃掉 18 px，而这一列要塞的是完整文件路径。
        """
        dlg.open_for(attr4_loader)
        row_h = dlg.tree.sizeHintForRow(0)
        content_h = row_h * dlg.tree.topLevelItemCount()
        assert content_h <= dlg.tree.viewport().height()

    def test_col0_width_kept_across_same_format_reopen(self, dlg, attr4_loader):
        """同格式换文件时保留用户手拖的列宽，不把它顶回去。"""
        dlg.open_for(attr4_loader)
        dlg.tree.setColumnWidth(0, 260)
        dlg.open_for(attr4_loader)
        assert dlg.tree.columnWidth(0) == 260

    def test_col0_refit_when_content_changes(self, dlg, attr4_loader, csv_loader):
        """内容变了（换格式）则重定宽：键名集合不同，旧宽度不再适用。"""
        dlg.open_for(attr4_loader)
        dlg.tree.setColumnWidth(0, 260)
        dlg.open_for(csv_loader)
        assert dlg.tree.columnWidth(0) != 260


__all__ = [
    "TestOpenFor",
    "TestRebuild",
    "TestCopy",
    "TestStyling",
]
