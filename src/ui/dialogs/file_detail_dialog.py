"""「文件详情」弹窗 —— 文件级明细信息的独立非模态窗口。

入口有两个，都指向同一个窗：

1. 状态栏左段「文件信息抽屉」的页脚按钮（``FileInfoDrawer``）；
2. 变量信息窗口工具条的「文件详情…」按钮（``VarInfoPage``）。

**为什么是独立窗而不是塞进抽屉**：抽屉要的是矮 —— 它有硬性高度上限
（``STATUS_DRAWER_MIN_HEIGHT``）与 e2e 断言（``drawer.height() <
mw.height() / 2``）。文件级明细在真实 MDF 上是 18 行，放进抽屉会撞这两条。

**为什么不是模态**：文件级信息是"看一眼"的参考物，模态会挡住用户正在
对照的绘图区。故与变量信息窗口一致：``setModal(False)``，可并排看。

**单例**：弹窗内容是**文件级**的，与当前选中的哪个变量无关 —— 多个
变量页点按钮看到的应是同一份。故做成主窗口的实例属性（非类级单例），
标题随当前文件变。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from src.core.config import PATH_COPY_QUOTE, PATH_COPY_STYLE
from src.data.file_detail import build_file_detail_rows
from src.data.var_info import ROW_KEY_FILE_PATH
from src.utils.paths import format_for_copy
from src.ui.dialogs.variable_info_dialog import CopyFieldDelegate


class FileDetailDialog(QDialog):
    """文件级明细窗：属性树 + 复制本页 Markdown。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("文件详情")
        self.setModal(False)
        self.resize(760, 520)

        self._rows: list[tuple[str, str]] = []

        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["属性", "值"])
        self.tree.setUniformRowHeights(True)
        self._delegate = CopyFieldDelegate(self.tree)
        self.tree.setItemDelegate(self._delegate)
        self._delegate.copy_requested.connect(self._on_copy_field)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        layout.addWidget(self.tree, 1)
        layout.addLayout(self._build_toolbar())

    # -- 打开 ---------------------------------------------------------------

    def open_for(self, loader) -> bool:
        """按当前 loader 重建内容并显示。返回 False 表示没有可展示的内容。

        内容**每次打开都重建**（与抽屉同口径）：保证不会看到上一个文件的
        信息，也避免 loader 关闭后弹窗仍持有旧数据。
        """
        rows = build_file_detail_rows(loader)
        if not rows:
            return False
        self._rows = list(rows)

        self.tree.clear()
        for key, value in self._rows:
            item = QTreeWidgetItem(self.tree, [str(key), str(value)])
            item.setToolTip(1, str(value))

        self.setWindowTitle(f"文件详情 — {self._title_suffix(loader)}")
        self.show()
        self.raise_()
        self.activateWindow()
        return True

    @staticmethod
    def _title_suffix(loader) -> str:
        """标题里的文件名。取不到就退回"当前文件"，不显示空标题。"""
        import os

        path = str(getattr(loader, "path", "") or "")
        name = os.path.basename(path) if path else ""
        return name or "当前文件"

    # -- 工具条 -------------------------------------------------------------

    def _build_toolbar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(6)

        btn_copy = QPushButton("复制本页 Markdown")
        btn_copy.setToolTip("把本页全部内容复制到剪贴板")
        btn_copy.clicked.connect(self._on_copy_all)
        bar.addWidget(btn_copy)

        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        bar.addWidget(btn_close)

        bar.addStretch(1)
        return bar

    # -- 动作 ---------------------------------------------------------------

    def _on_copy_field(self, item: QTreeWidgetItem) -> None:
        """单行复制：只取「值」列原文，不拼属性名。

        与变量信息窗口同一口径：复制出来的东西要能直接粘进报告表格
        或命令行。
        """
        if item is None:
            return
        key = item.text(0)
        value = item.text(1)
        if not value or value == "-":
            return
        if key == ROW_KEY_FILE_PATH:
            value = format_for_copy(value, PATH_COPY_STYLE, PATH_COPY_QUOTE)
        QApplication.clipboard().setText(value)

    def _on_copy_all(self) -> None:
        """整页复制为 Markdown 表格（与变量信息窗口同格式）。"""
        lines = ["| 属性 | 值 |", "|---|---|"]
        for key, value in self._rows:
            lines.append(f"| {key} | {_md_cell(value)} |")
        QApplication.clipboard().setText("\n".join(lines) + "\n")


def _md_cell(value) -> str:
    """Markdown 表格单元格的转义。

    竖线与换行会破坏表格结构，必须转义（与 var_info._md_escape 同口径）。
    """
    return str(value).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


__all__ = ["FileDetailDialog"]
