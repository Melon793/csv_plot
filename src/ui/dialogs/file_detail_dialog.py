"""「文件详情」弹窗 —— 文件级明细信息的独立非模态窗口。

入口有两个，都指向同一个窗：

1. 状态栏左段「文件信息抽屉」的页脚按钮（``FileInfoDrawer``）；
2. 变量信息窗口工具条的「文件详情…」按钮（``VarInfoPage``）。

**为什么是独立窗而不是塞进抽屉**：抽屉要的是矮 —— 它有硬性高度上限
（``STATUS_DRAWER_MIN_HEIGHT``）与 e2e 断言（``drawer.height() <
mw.height() / 2``）。文件级明细在真实 MDF 上是 18 行，放进抽屉会撞这两条。

**为什么不是模态**：文件级信息是"看一眼"的参考物，模态会挡住用户正在
对照的绘图区。故与变量信息窗口一致：``setModal(False)`，可并排看。

**单例**：弹窗内容是**文件级**的，与当前选中的哪个变量无关 —— 多个
变量页点按钮看到的应是同一份。故做成主窗口的实例属性（非类级单例），
标题随当前文件变。

**样式与变量信息窗口对齐**：树用同一个 ``VarInfoTree``（不是裸
QTreeWidget），列宽策略、交替行底色、行高、底栏布局、复制反馈全部与
变量信息窗口同款。裸 QTreeWidget 会丢掉 ``VarInfoTree`` 的两样东西：
悬停追踪（行尾复制图标因此永远不出现）与 index→item 转换（委托发的
是 QModelIndex，直接接槽函数会 AttributeError）。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTreeWidgetItem,
    QVBoxLayout,
)

from src.core.config import (
    PATH_COPY_QUOTE,
    PATH_COPY_STYLE,
    VAR_INFO_COL0_MIN_WIDTH,
)
from src.data.file_detail import build_file_detail_rows
from src.data.var_info import ROW_KEY_FILE_PATH
from src.utils.paths import format_for_copy
from src.ui import window_placement
from src.ui.dialogs.variable_info_dialog import VarInfoTree


class FileDetailDialog(QDialog):
    """文件级明细窗：属性树 + 复制本页 Markdown。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("文件详情")
        self.setModal(False)
        # 高度按 18 行内容定：行高 28 × 18 = 504，加表头、底栏与边距约
        # 580。给 600 是为了让 18 行**不出现垂直滚动条** —— 滚动条会从
        # 「值」列吃掉 18 px（实测），而这一列要塞的是完整文件路径。
        self.resize(760, 600)
        self._positioned = False

        self._rows: list[tuple[str, str]] = []
        # 「属性」列按内容定过宽的**内容签名**（行数 + 键名集合）。
        # 换文件格式时键名会变（如表格类没有 HD 溯源那几行），必须重定；
        # 同格式换文件则沿用用户手拖的宽度，不把它顶回去。
        self._col0_fit_sig: tuple | None = None

        # VarInfoTree 而非裸 QTreeWidget：它带上悬停追踪（行尾复制图标
        # 只在鼠标悬停该行时出现）与 index→item 转换。
        self.tree = VarInfoTree(self)
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(["属性", "值"])
        self.tree.setAlternatingRowColors(True)
        # 行高由 CopyFieldDelegate.sizeHint 按 VAR_INFO_ROW_HEIGHT 统一给出
        self.tree.setUniformRowHeights(True)
        header = self.tree.header()
        # 「属性」列用 Interactive（用户可拖），「值」列 Stretch：值列
        # 装的是完整文件路径等长文本，不能让它把属性列挤掉。
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionsMovable(False)
        header.setMinimumSectionSize(VAR_INFO_COL0_MIN_WIDTH)
        header.setStretchLastSection(False)
        self.tree.copy_requested.connect(self._on_copy_field)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        layout.addWidget(self.tree, 1)
        layout.addLayout(self._build_toolbar())

        shortcut = QShortcut(QKeySequence.StandardKey.Copy, self.tree)
        shortcut.activated.connect(self._on_copy_selection)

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

        self._apply_col0_width()
        self.setWindowTitle(f"文件详情 — {self._title_suffix(loader)}")
        parent = self.parentWidget()
        if self.isMinimized():
            self.showNormal()
        if not self._positioned:
            window_placement.center_window_on_parent(self, parent)
            self._positioned = True
        else:
            # 保留用户当前摆放；仅处理隐藏期间拔屏导致完全离屏的情况
            window_placement.ensure_window_on_screen(self, parent)
        self.show()
        self.raise_()
        self.activateWindow()
        return True

    def _apply_col0_width(self) -> None:
        """「属性」列按内容定宽。

        定宽是**按内容签名**做的，不是每次都定：

        - 键名最长可达「程序描述（Program Description）」，按默认列宽
          会被截成「程序描述…」—— 与变量信息窗口同款键名是完整显示的，
          弹窗截断就等于"同一份信息两种呈现"。
        - 但每次打开都定会把用户手拖的宽度顶回去。故只在内容签名
          （行数 + 键名集合）变化时重定；同格式换文件沿用用户宽度。
        """
        sig = (len(self._rows), tuple(key for key, _ in self._rows))
        if sig == self._col0_fit_sig:
            return
        self._col0_fit_sig = sig
        self.tree.resizeColumnToContents(0)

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

        # 与变量信息窗口同款：提示在左、动作在右，且宽度策略取 Ignored ——
        # QLabel 的 sizeHint 会经布局抬高整个窗口的 minimumWidth，长提示
        # 一显示窗口就被顶宽且再也拖不回去。
        self.status_label = QLabel("")
        self.status_label.setStyleSheet("color: #666;")
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        bar.addWidget(self.status_label, 1)

        btn_copy = QPushButton("复制本页 Markdown")
        btn_copy.setToolTip("把本页全部内容复制到剪贴板")
        btn_copy.clicked.connect(self._on_copy_all)
        bar.addWidget(btn_copy)

        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.close)
        bar.addWidget(btn_close)

        return bar

    # -- 动作 ---------------------------------------------------------------

    def _notify(self, text: str) -> None:
        """底栏提示。

        只报键名、不回显数值：一条完整文件路径 120+ 字符，回显出来既读不出
        新信息（刚点的就是它），又会把提示顶长。
        """
        self.status_label.setText(text)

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
        self._notify(f"已复制「{key}」")

    def _on_copy_selection(self) -> None:
        """Ctrl+C 复制选中的行（tab 分隔，可直接粘进表格）。"""
        items = self.tree.selectedItems()
        if not items:
            return
        lines = []
        for it in items:
            cells = []
            for c in range(self.tree.columnCount()):
                text = it.text(c)
                if c == 1 and it.text(0) == ROW_KEY_FILE_PATH and text != "-":
                    text = format_for_copy(text, PATH_COPY_STYLE, PATH_COPY_QUOTE)
                cells.append(text)
            lines.append("\t".join(cells))
        QApplication.clipboard().setText("\n".join(lines))
        self._notify(f"已复制 {len(lines)} 行")

    def _on_copy_all(self) -> None:
        """整页复制为 Markdown 表格（与变量信息窗口同格式）。"""
        lines = ["| 属性 | 值 |", "|---|---|"]
        for key, value in self._rows:
            lines.append(f"| {key} | {_md_cell(value)} |")
        QApplication.clipboard().setText("\n".join(lines) + "\n")
        self._notify("已复制本页 Markdown")


def _md_cell(value) -> str:
    """Markdown 表格单元格的转义。

    竖线与换行会破坏表格结构，必须转义（与 var_info._md_escape 同口径）。
    """
    return str(value).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


__all__ = ["FileDetailDialog"]
