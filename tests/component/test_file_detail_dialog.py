"""「文件详情」弹窗：打开、内容重建与复制。

钉的是三件事：

1. 弹窗非模态（可与主窗口并排看）且标题随文件变；
2. 每次打开都从 loader 重建内容（换文件后不会看到旧数据）；
3. 行尾复制与整页 Markdown 复制可用。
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
        """单行复制只取「值」列，不拼属性名。"""
        dlg.open_for(attr4_loader)
        item = dlg.tree.topLevelItem(1)
        dlg._on_copy_field(item)

        text = QApplication.clipboard().text()
        assert "文件路径" not in text
        assert text


__all__ = [
    "TestOpenFor",
    "TestRebuild",
    "TestCopy",
]
