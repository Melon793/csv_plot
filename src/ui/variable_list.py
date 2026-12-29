"""变量列表面板 —— MyTableWidget + NoHoverDelegate"""

from __future__ import annotations
from collections import Counter
from itertools import groupby
from PySide6.QtCore import Qt, QTimer, QRect
from PySide6.QtGui import QDrag, QPen, QColor, QAction
from PySide6.QtWidgets import (
    QApplication,
    QMenu,
    QAbstractItemView,
    QStyledItemDelegate,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QTableWidgetSelectionRange,
    QHeaderView,
)
from src.core.keyword_match import KeywordMatcher
from src.core.logger import get_logger
from src.core.config import VAR_INFO_MAX_TABS, is_grouped_loader
from src.ui.drag_drop import build_var_mimedata
from src.ui.drag_visuals import DragItem, build_drag_pixmap, drag_hotspot
from src.ui.identity_labels import (
    bare_name,
    copy_bare_names,
    identity_line,
    load_original_name_index,
    source_short_label,
)
from src.ui.tooltip_text import identity_tooltip
from src.ui.variable_actions import (
    add_variables_to_blank_plot,
    add_variables_to_data_table,
    normalize_var_list,
)

logger = get_logger(__name__)


def selection_summary(
    loader, names, units, source_index=None, name_index=None
) -> tuple[str, str]:
    """R5 信息条：返回 ``(单行摘要, 完整 tooltip)``。

    单选：只给列表里看不到的来源信息 ``ecu · device · group``（值，
    不带标签），不再重复变量名与单位（无来源时为空）；
    多选：``已选 N 条 · ECU×2…``，tooltip 逐条给
    ``裸名 · ECU · 设备 · 组 · 单位``。
    """
    names = list(names or [])
    if not names:
        return "", ""
    index = source_index or {}
    unit_map = units or {}

    def _line(name: str) -> str:
        info = index.get(name) or {}
        parts = [bare_name(name, loader, index=name_index)]
        for key in ("ecu", "device", "group"):
            value = str(info.get(key) or "").strip()
            if value:
                parts.append(value)
        unit = str(unit_map.get(name, "") or "").strip()
        if unit and unit not in ("", "-"):
            parts.append(unit)
        return " · ".join(parts)

    if len(names) == 1:
        line = identity_line(loader, names[0], source_index)
        return line, line

    tooltip = "\n".join(_line(name) for name in names)
    # 需求 §9.2：多选给来源分布（ECU 优先，缺失时回退设备 / 组）
    sources = Counter()
    for name in names:
        info = index.get(name) or {}
        label = str(
            info.get("ecu") or info.get("device") or info.get("group") or ""
        ).strip()
        if label:
            sources[label] += 1
    if sources:
        pairs = sorted(sources.items(), key=lambda item: (-item[1], item[0]))
        summary = "，".join(f"{label}×{count}" for label, count in pairs)
        return f"已选 {len(names)} 条 · {summary}", tooltip

    # CSV / Excel 无来源信息：退回单位一致性，保持信息条可用
    selected_units = {
        str(unit_map.get(name, "") or "").strip()
        for name in names
        if str(unit_map.get(name, "") or "").strip() not in ("", "-")
    }
    if not selected_units:
        unit_text = "无单位"
    elif len(selected_units) == 1:
        unit_text = f"单位一致（{next(iter(selected_units))}）"
    else:
        unit_text = "单位不一致"
    return f"已选 {len(names)} 条 · {unit_text}", tooltip


class NoHoverDelegate(QStyledItemDelegate):
    """
    变量表自定义委托类

    功能：
    1. 禁用鼠标悬停和焦点的视觉反馈，避免干扰用户操作
    2. 在变量名列左侧绘制彩色方块标识符（绿色=有效，橙色=常数，红色=无效）
    3. 方块不占用文本显示空间，最大化变量名显示长度
    4. 确保选中行文本高对比度显示（白色文字）
    """

    def paint(self, painter, option, index):
        """
        自定义单元格绘制逻辑

        Args:
            painter: QPainter绘图对象
            option: QStyleOptionViewItem样式选项
            index: QModelIndex单元格索引
        """
        from PySide6.QtWidgets import QStyle

        # 移除悬停和焦点状态，避免出现白色块和焦点框
        option.state &= ~QStyle.StateFlag.State_MouseOver
        option.state &= ~QStyle.StateFlag.State_HasFocus

        # 绘制背景（选中状态用高亮色，未选中用基础色）
        self._draw_background(painter, option)

        # 变量名列（第0列）：绘制彩色方块 + 文本
        if index.column() == 0:
            self._draw_variable_name_column(painter, option, index)
        # 其他列（单位、序号）：仅绘制文本
        else:
            self._draw_text_column(painter, option, index)

    def _draw_background(self, painter, option):
        """绘制单元格背景"""
        from PySide6.QtWidgets import QStyle

        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, option.palette.highlight())
        else:
            painter.fillRect(option.rect, option.palette.base())
        painter.restore()

    def _get_validity_color(self, valid):
        """
        根据有效性返回对应的颜色

        Args:
            valid: 有效性值（1=有效，0=常数，-1=无效）

        Returns:
            QColor或None
        """

        if valid == 1:
            return QColor(0, 200, 0)  # 鲜艳绿色（有效）
        elif valid == 0:
            return QColor(255, 140, 0)  # 橙色（常数）
        elif valid == -1:
            return QColor(255, 0, 0)  # 红色（无效）
        return None

    def _draw_variable_name_column(self, painter, option, index):
        """绘制变量名列（包含彩色方块标识符）"""

        # 获取有效性和颜色
        valid = index.data(Qt.ItemDataRole.UserRole)
        table_widget = self.parent()
        if getattr(table_widget, "_all_validity_unknown", False):
            color = None
        else:
            color = self._get_validity_color(valid) if valid is not None else None

        # 获取原始变量名（UserRole+3 = 裸名显示文本；缺失时回退内部名）
        original_name = index.data(Qt.ItemDataRole.UserRole + 3) or index.data(
            Qt.ItemDataRole.UserRole + 1
        )
        if not original_name:
            return

        # C3：同名兄弟追加来源短标签。只画在界面上 —— UserRole+3 仍是纯
        # 裸名，搜索与排序都以裸名为准。
        internal_name = index.data(Qt.ItemDataRole.UserRole + 1)
        badge = ""
        if internal_name:
            getter = getattr(table_widget, "source_badge", None)
            if callable(getter):
                badge = getter(internal_name)

        # 如果有效性标识，绘制彩色方块
        text_rect = option.rect
        if color:
            # 计算方块位置和大小
            square_size = min(option.rect.height() - 4, 12)
            square_x = option.rect.left() + 3
            square_y = option.rect.top() + (option.rect.height() - square_size) // 2

            # 绘制方块
            painter.save()
            painter.setPen(QPen(color, 1))
            painter.setBrush(color)
            painter.drawRect(square_x, square_y, square_size, square_size)
            painter.restore()

            # 调整文本区域，为方块留出空间
            text_rect = QRect(option.rect)
            text_rect.setLeft(option.rect.left() + square_size + 8)
        else:
            # 无方块时，左侧留出小边距
            text_rect = option.rect.adjusted(6, 0, -6, 0)

        # 绘制文本
        self._draw_text(painter, option, f"{original_name}{badge}", text_rect)

    def _draw_text_column(self, painter, option, index):
        """绘制普通文本列（单位、序号）"""
        text = index.data(Qt.ItemDataRole.DisplayRole)
        if text is not None:
            text_rect = option.rect.adjusted(3, 0, -3, 0)
            self._draw_text(painter, option, str(text), text_rect)

    def _draw_text(self, painter, option, text, text_rect):
        """
        绘制文本，自动处理选中状态的颜色和文本省略

        Args:
            painter: QPainter对象
            option: 样式选项
            text: 要绘制的文本
            text_rect: 文本绘制区域
        """
        from PySide6.QtWidgets import QStyle

        painter.save()

        # 兜底：非 str 值（如历史数据里的 float NaN 列名）会让 elidedText 抛
        # TypeError 并中断整个绘制流程
        if not isinstance(text, str):
            text = str(text)

        # 选中文字用系统配套的 highlightedText（mac 高亮色偏浅，白字对比不足）
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(option.palette.highlightedText().color())
        else:
            painter.setPen(option.palette.text().color())

        # 绘制文本，自动省略过长部分（...）
        elided_text = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_text,
        )

        painter.restore()


class MyTableWidget(QTableWidget):
    """
    自定义表格控件类
    扩展QTableWidget功能，支持拖拽、右键菜单等自定义交互
    提供变量列表表格的增强显示和操作功能
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(3)
        self.setHorizontalHeaderLabels(["变量名", "单位", "序号"])
        self.original_indices = {}  # 存储原始索引
        self._column_sort_order = {}  # 记录每列的当前排序状态：{column_index: order}
        self._row_var_names = []   # 当前每行对应的变量名（行号 → 变量名）
        self._row_display_names = []  # 裸名（R5 搜索 / 展示用）
        self._loader = None
        self._source_index = {}
        # 原始名索引快照：loader 关闭后 get_metadata 必然失败，此时靠查表
        # 还原裸名（正则兜底会误剥合法通道名里的 _G 数字）
        self._name_index: dict = {}
        # C3：裸名计数（>1 说明有同名兄弟，列表里要加来源徽标）
        self._bare_counts: Counter = Counter()
        self._is_full_table = False  # 是否已填充全量表
        self._current_name_keywords = []
        self._current_unit_keywords = []
        self._current_units = {}
        self._current_source_filter = None

        # 设置自定义委托，从绘制层面彻底禁用悬停和焦点效果
        self.setItemDelegate(NoHoverDelegate(self))

        # 字体
        # hdr = self.horizontalHeader()
        header_font = self.horizontalHeader().font()
        header_font.setBold(False)
        self.horizontalHeader().setFont(header_font)

        # 设置表格选择行为的样式
        # 保留未选中行的自定义背景色，仅在选中时使用高亮色
        self.setStyleSheet("""
            QTableWidget::item:selected {
                font-weight: normal;         /* 确保选中项字体也不加粗 */
            }
        """)

        # 默认列宽度：变量名:单位:序号 = 5:2:1
        total = 300
        self.setColumnWidth(0, int(total * 0.625))  # 变量名列
        self.setColumnWidth(1, int(total * 0.25))  # 单位列
        self.setColumnWidth(2, int(total * 0.125))  # 序号列

        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.horizontalHeader().setStretchLastSection(False)  # 关闭自动拉伸最后一列
        self.verticalHeader().setVisible(False)  # 隐藏行号
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )  # 允许多选
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        # 禁用鼠标追踪和视口追踪，避免白色块跟随鼠标移动
        self.setMouseTracking(False)
        self.viewport().setMouseTracking(False)  # 同时禁用视口的鼠标跟踪

        # 禁用焦点指示器
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # 禁用自动滚动（当鼠标向表格边缘移动时不会自动滚动）
        self.setAutoScroll(False)

        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)

        # 禁用Qt自动排序，使用自定义排序
        self.setSortingEnabled(False)
        self.horizontalHeader().setSortIndicatorShown(True)
        self.horizontalHeader().sectionClicked.connect(self._handle_header_click)
        # 初始无排序：隐藏指向不存在 section 3 的默认指示器
        self._reset_sort_state()

        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        # 设置字体大小
        # font = QFont()
        # font.setPointSize(12)  # 调小字体大小
        # self.setFont(font)

    def _reset_sort_state(self) -> None:
        """清空排序状态并隐藏表头指示器（section=-1 表示无排序）。"""
        self._column_sort_order.clear()
        self.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)

    def _handle_header_click(self, logicalIndex):
        """表头点击：首次升序、再次降序，按当前列语义排序"""
        # 如果该列之前没有排序过，或者上次是降序，则设为升序；否则设为降序
        if logicalIndex not in self._column_sort_order:
            new_order = Qt.SortOrder.AscendingOrder  # 第一次点击：升序
        else:
            current_order = self._column_sort_order[logicalIndex]
            # 切换排序顺序
            new_order = (
                Qt.SortOrder.DescendingOrder
                if current_order == Qt.SortOrder.AscendingOrder
                else Qt.SortOrder.AscendingOrder
            )

        # 记录当前列的排序状态
        self._column_sort_order[logicalIndex] = new_order

        # 直接调用自定义排序方法（不使用sortByColumn，因为setSortingEnabled=False）
        self.sortItems(logicalIndex, new_order)

    def _collect_sort_data(self, column: int, order: Qt.SortOrder) -> list[tuple]:
        """收集所有行数据并按有效性+指定列排序，返回排序后的 (name, unit, index, valid) 元组列表

        有效性始终是第一优先级：VALID(1) → CONST(0) → INVALID(-1) → UNKNOWN(-2)，
        组顺序不随升/降序变化；组内再按当前列升/降。缺失有效性(-999)排在最后。
        """
        rows = []
        for row in range(self.rowCount()):
            name_item = self.item(row, 0)
            unit_item = self.item(row, 1)
            index_item = self.item(row, 2)

            if name_item and unit_item and index_item:
                valid = name_item.data(Qt.ItemDataRole.UserRole)
                rows.append(
                    (
                        name_item.data(Qt.ItemDataRole.UserRole + 1) or "",
                        unit_item.text(),
                        index_item.data(Qt.ItemDataRole.DisplayRole),
                        valid if valid is not None else -999,
                    )
                )

        # Level 1: 有效性降序（1 → 0 → -1 → -2，即有效的在前）
        rows.sort(key=lambda x: -x[3])

        # Level 2: 按有效性分组，组内按选择的列排序
        desc = order == Qt.SortOrder.DescendingOrder
        rows_sorted: list[tuple] = []
        for _valid_value, group in groupby(rows, key=lambda x: x[3]):
            group_list = list(group)

            if column == 0:  # 变量名
                group_list.sort(
                    # 兜底：历史/异常路径可能留下非 str 名称（如 float NaN）
                    key=lambda x: str(x[0]).lower(),
                    reverse=desc,
                )
            elif column == 1:  # 单位
                group_list.sort(
                    key=lambda x: str(x[1]).lower(),
                    reverse=desc,
                )
            elif column == 2:  # 序号
                group_list.sort(
                    key=lambda x: x[2],
                    reverse=desc,
                )

            rows_sorted.extend(group_list)

        return rows_sorted

    def _apply_sorted_order(self, sorted_data: list[tuple]) -> None:
        """按排序后的数据重新填充表格（整行移动，包含颜色信息）"""
        for row, data in enumerate(sorted_data):
            original_name, unit, index_val, valid_value = data

            name_item = QTableWidgetItem()  # 变量名列（文本留空，由delegate绘制）
            unit_item = QTableWidgetItem(unit)
            index_item = QTableWidgetItem()
            index_item.setData(Qt.ItemDataRole.DisplayRole, index_val)

            # 存储原始变量名到UserRole+1（用于delegate绘制和所有操作）
            name_item.setData(Qt.ItemDataRole.UserRole + 1, original_name)
            # R5：排序重建同样要写裸名显示角色，否则 delegate 回退内部名泄漏 _G
            name_item.setData(
                Qt.ItemDataRole.UserRole + 3,
                bare_name(original_name, self._loader, index=self._name_index),
            )
            name_item.setToolTip(
                identity_tooltip(
                    self._loader,
                    original_name,
                    unit,
                    self._source_index,
                    self._name_index,
                )
            )

            # 设置有效性数据（用于排序和delegate绘制彩色方块）
            name_item.setData(Qt.ItemDataRole.UserRole, valid_value)
            unit_item.setData(Qt.ItemDataRole.UserRole, valid_value)
            index_item.setData(Qt.ItemDataRole.UserRole, valid_value)

            self.setItem(row, 0, name_item)
            self.setItem(row, 1, unit_item)
            self.setItem(row, 2, index_item)

    def sortItems(self, column, order=Qt.SortOrder.AscendingOrder):
        """重写排序方法；具体语义见 _collect_sort_data"""
        selected_names = self._selected_var_names()
        sorted_data = self._collect_sort_data(column, order)
        # 重建 item 前先清空旧行号选择，排序后按变量名恢复
        self.clearSelection()
        self._apply_sorted_order(sorted_data)
        self._restore_selection(selected_names)

        # 更新排序指示器
        self.horizontalHeader().setSortIndicator(column, order)

        self._row_var_names = [
            self.item(row, 0).data(Qt.ItemDataRole.UserRole + 1)
            for row in range(self.rowCount())
        ]
        self._row_display_names = [
            self.item(row, 0).data(Qt.ItemDataRole.UserRole + 3)
            or bare_name(name, self._loader, index=self._name_index)
            for row, name in enumerate(self._row_var_names)
        ]

        # 排序后重新应用当前过滤条件
        if (
            self._current_name_keywords
            or self._current_unit_keywords
            or self._current_source_filter is not None
        ):
            self.hide_non_matching(
                self._current_name_keywords,
                self._current_unit_keywords,
                self._current_units,
                source_filter=self._current_source_filter,
            )

    def source_badge(self, name: str) -> str:
        """同名兄弟的来源短标签徽标（" ·Dev1"）；非同名兄弟返回空串。

        C3：组内重名修复后，同一通道组里多条通道裸名相同，光看名字分不
        出是哪条总线。徽标只在「裸名重复」时出现，避免每行都挂一串噪声。
        """
        loader = self._loader
        if loader is None:
            return ""
        if (
            self._bare_counts.get(
                bare_name(name, loader, index=self._name_index), 0
            )
            <= 1
        ):
            return ""
        label = source_short_label(loader, name, self._source_index)
        return f" ·{label}" if label else ""

    def _selected_var_names(self) -> list:
        """返回当前选中的变量名（按行去重，保持选择顺序）。"""
        names = []
        for index in self.selectedIndexes():
            if index.column() != 0:
                continue
            name = self.item(index.row(), 0).data(Qt.ItemDataRole.UserRole + 1)
            if name not in names:
                names.append(name)
        return names

    def _restore_selection(self, names) -> None:
        """按变量名恢复行选择，避免排序后选中行指向另一个变量。"""
        if not names:
            return
        wanted = set(names)
        for row in range(self.rowCount()):
            name = self.item(row, 0).data(Qt.ItemDataRole.UserRole + 1)
            if name in wanted:
                self.setRangeSelected(
                    QTableWidgetSelectionRange(row, 0, row, self.columnCount() - 1),
                    True,
                )

    def _show_context_menu(self, pos):
        index = self.indexAt(pos)
        if not index.isValid():
            return

        item = self.item(index.row(), 0)  # 变量名在第0列（索引0）
        # 获取原始变量名（不含彩色方框标识符）
        var_name = item.data(Qt.ItemDataRole.UserRole + 1)
        if not var_name:
            # 兼容旧数据
            var_name = item.text()

        selected_var_names = self._collect_selected_var_names()
        if var_name not in selected_var_names:
            selected_var_names = [var_name]

        menu = QMenu(self)

        # a. 添加至变量数值表
        act_add_table = QAction("添加至变量数值表", menu)
        act_add_table.triggered.connect(
            lambda: self._add_to_data_table(selected_var_names)
        )
        menu.addAction(act_add_table)

        # b. 添加至空白绘图区
        act_add_blank_plot = QAction("添加至空白绘图区", menu)
        act_add_blank_plot.triggered.connect(
            lambda: self._add_to_blank_plot(selected_var_names)
        )
        menu.addAction(act_add_blank_plot)

        # c. 复制变量名（复制所有选中变量的裸名，用空格分隔；R2）
        act_copy = QAction("复制变量名", menu)
        act_copy.triggered.connect(
            lambda: QApplication.clipboard().setText(
                copy_bare_names(
                    self._loader, selected_var_names, index=self._name_index
                )
            )
        )
        menu.addAction(act_copy)

        # d. 变量信息（多选时每个变量一个标签页）
        menu.addSeparator()
        act_var_info = QAction("变量信息", menu)
        act_var_info.triggered.connect(
            lambda: self._show_variable_info(selected_var_names)
        )
        menu.addAction(act_var_info)

        menu.exec(self.mapToGlobal(pos))
        menu.deleteLater()  # 第 6 轮 E-2 同族：exec 后释放

    def _show_variable_info(self, var_names):
        """打开变量信息窗口（全局单例 + 标签页累积）。

        多选时每个变量一个标签页；已存在的变量直接激活其标签页而不重建。
        元数据为纯内存读取且 O(1)（MDF 路径实测六组全属性约 99 μs；表格
        路径只读 pandas 的 dtype/categories/长度，不物化列数据），因此
        窗口可立即显示；统计特征（实测 18.8 ms/428k 点）由窗口内部的
        后台线程逐条回填。
        """
        var_list = normalize_var_list(var_names)
        if not var_list:
            return

        main_window = self.window()
        if not (main_window and getattr(main_window, "loader", None) is not None):
            QMessageBox.warning(self, "错误", "尚未加载数据文件")
            return

        if len(var_list) > VAR_INFO_MAX_TABS:
            QMessageBox.information(
                self,
                "提示",
                f"一次最多查看 {VAR_INFO_MAX_TABS} 个变量的信息，"
                f"已截断（原选择 {len(var_list)} 个）。",
            )
            var_list = var_list[:VAR_INFO_MAX_TABS]

        # 延迟 import：未使用此功能时不加载窗口模块
        from src.ui.dialogs.variable_info_dialog import VariableInfoDialog

        VariableInfoDialog.popup(var_list, parent=main_window)

    def _add_to_data_table(self, var_names):
        """添加至变量数值表 → 委托到 variable_actions"""
        add_variables_to_data_table(var_names, self.window())

    def _add_to_blank_plot(self, var_names):
        """添加至空白绘图区 → 委托到 variable_actions"""
        add_variables_to_blank_plot(var_names, self.window(), msg_parent=self)

    def _collect_selected_var_names(self) -> list[str]:
        """返回当前选中的变量原始名称列表"""
        selected_rows = sorted({index.row() for index in self.selectedIndexes()})
        result = []
        for row in selected_rows:
            item = self.item(row, 0)
            if item is None:
                continue
            var_name = item.data(Qt.ItemDataRole.UserRole + 1) or item.text()
            if var_name and var_name not in result:
                result.append(var_name)
        return result

    def _normalize_var_list(self, var_names) -> list[str]:
        """将输入标准化为不重复的变量名列表 → 委托到 variable_actions"""
        return normalize_var_list(var_names)

    def startDrag(self, supportedActions):
        """支持多选变量拖拽"""
        selected_rows = set()
        for index in self.selectedIndexes():
            selected_rows.add(index.row())

        if not selected_rows:
            return

        # 收集所有选中的变量名（使用原始变量名，不含彩色方框标识符）
        var_names = []
        for row in sorted(selected_rows):
            item = self.item(row, 0)  # 变量名在第0列
            if item is not None:
                # 获取原始变量名（UserRole+1存储了不含方框的原始名称）
                original_name = item.data(Qt.ItemDataRole.UserRole + 1)
                if original_name:
                    var_names.append(original_name)
                else:
                    # 兼容旧数据，如果没有存储原始名称，则使用显示文本
                    var_names.append(item.text())

        if not var_names:
            return

        drag = QDrag(self)
        drag.setMimeData(build_var_mimedata(var_names))

        preview_pixmap = build_drag_pixmap(
            [
                DragItem(
                    bare_name(name, self._loader, index=self._name_index),
                    detail=source_short_label(
                        self._loader, name, self._source_index
                    )
                    or None,
                )
                for name in var_names
            ],
            self.font(),
            hint="Shift = 替换",
        )
        if preview_pixmap:
            drag.setPixmap(preview_pixmap)
            drag.setHotSpot(drag_hotspot())

        drag.exec(Qt.DropAction.MoveAction)
        # P1-6（第 5 轮）：释放 QDrag/QMimeData/缩略图，防长会话累积；
        # exec 期间源控件被销毁时 C++ 对象已亡，静默跳过（评审 N1）
        try:
            drag.deleteLater()
        except RuntimeError:
            pass

    def mouseDoubleClickEvent(self, event):
        index = self.indexAt(event.pos())
        if not index.isValid():
            super().mouseDoubleClickEvent(event)
            return

        row = index.row()
        item = self.item(row, 0)  # 变量名在第0列
        # 获取原始变量名（不含彩色方框标识符）
        var_name = item.data(Qt.ItemDataRole.UserRole + 1)
        if not var_name:
            # 兼容旧数据
            var_name = item.text()

        main_window = self.window()
        if not hasattr(main_window, "loader") or main_window.loader is None:
            return

        if is_grouped_loader(main_window.loader):
            try:
                series = main_window.loader.get_series(var_name)
            except KeyError:
                logger.warning("MDF 变量 '%s' 在 loader 中不存在", var_name)
                return
        else:
            try:
                series = main_window.loader.df[var_name]
            except KeyError:
                logger.warning("CSV 变量 '%s' 在 DataFrame 中不存在", var_name)
                return

        # 弹出变量数值表
        from src.ui.table_dialog import DataTableDialog

        dlg = DataTableDialog.popup(var_name, series, parent=main_window)

        # 滚动到新添加的列（绑定 dlg 生命周期，避免 100ms 内关表后回调打到已销毁对象）
        QTimer.singleShot(100, dlg, lambda: dlg.scroll_to_column(var_name))

        super().mouseDoubleClickEvent(event)

    def populate(self, var_names, units, validity, *, loader=None,
                 source_index=None):
        """重建变量表。

        ``loader`` / ``source_index`` 用于 R5：显示裸名、来源 tooltip 与
        来源筛选。缺省时退化为旧行为（显示内部名），旧测试与 CSV 调用不受
        影响。
        """
        # 换文件/重载后不能沿用上一份文件的排序状态与箭头
        self._reset_sort_state()
        self.clearContents()
        self.clearSelection()  # 清除选择状态
        self.setRowCount(len(var_names))
        self._loader = loader
        self._source_index = dict(source_index or {})
        # 原始名索引快照：loader 关闭后 get_metadata 必然失败，此时靠查表
        # 还原裸名（正则兜底会误剥合法通道名里的 _G 数字）
        self._name_index = load_original_name_index(loader)
        # C3：同名兄弟的裸名计数（决定是否追加来源徽标）
        self._bare_counts = Counter(
            bare_name(name, loader, index=self._name_index)
            for name in var_names
        )

        # 创建列表并排序: 先按validity降序, 然后按原顺序 (使用stable sort)
        items = list(
            zip(
                var_names,
                [units.get(v, "") for v in var_names],
                [validity.get(v, -1) for v in var_names],
            )
        )
        # 为了保持相同validity的原顺序, 我们用enumerate添加index
        indexed_items = [
            (valid, idx, name, unit) for idx, (name, unit, valid) in enumerate(items)
        ]  # idx asc for original order
        indexed_items.sort(
            key=lambda x: (-x[0], x[1])
        )  # valid desc (-valid), then original idx asc
        sorted_names = [name for valid, idx, name, unit in indexed_items]
        sorted_units = [unit for valid, idx, name, unit in indexed_items]
        sorted_indices = [idx for valid, idx, name, unit in indexed_items]

        # 保存原始索引映射（用于排序）
        for row, (name, idx) in enumerate(zip(sorted_names, sorted_indices)):
            self.original_indices[name] = idx
        sorted_valids = [valid for valid, idx, name, unit in indexed_items]

        self._all_validity_unknown = all(v == -2 for v in sorted_valids)

        for row, (idx, name, unit, valid) in enumerate(
            zip(sorted_indices, sorted_names, sorted_units, sorted_valids)
        ):
            name_item = QTableWidgetItem()  # 变量名列（文本留空，由delegate绘制）
            unit_item = QTableWidgetItem(unit)  # 单位列
            index_item = QTableWidgetItem()  # 序号列
            index_item.setData(
                Qt.ItemDataRole.DisplayRole, idx
            )  # 设置为整数，便于数字排序

            # 存储原始变量名到UserRole+1（逻辑键 / 剪贴板）
            name_item.setData(Qt.ItemDataRole.UserRole + 1, name)
            # UserRole+3：界面显示文本 = 裸名（R5 纪律：永不显示 _G）
            name_item.setData(
                Qt.ItemDataRole.UserRole + 3,
                bare_name(name, loader, index=self._name_index),
            )
            name_item.setToolTip(
                identity_tooltip(
                    loader, name, unit, self._source_index, self._name_index
                )
            )

            # 为所有item设置有效性数据（用于排序和delegate绘制彩色方块）
            name_item.setData(Qt.ItemDataRole.UserRole, valid)
            unit_item.setData(Qt.ItemDataRole.UserRole, valid)
            index_item.setData(Qt.ItemDataRole.UserRole, valid)

            # 设置到正确的列
            self.setItem(row, 0, name_item)  # 第0列：变量名
            self.setItem(row, 1, unit_item)  # 第1列：单位
            self.setItem(row, 2, index_item)  # 第2列：序号

        self._row_var_names = sorted_names
        self._row_display_names = [
            bare_name(name, loader, index=self._name_index)
            for name in sorted_names
        ]
        self._is_full_table = True

    def hide_non_matching(
        self, name_keywords, unit_keywords, units, source_filter=None
    ):
        """通过 setRowHidden 过滤行，不重建任何 QTableWidgetItem

        关键词支持通配符：`*` 任意长度、`?` 恰好一个字符；其余字符按字面量
        处理（不需要转义）。多个关键词仍是「任一命中即保留」（OR，调用方
        按空格拆分后传入），语义不变；不含通配符的关键词走原子串匹配，
        行为零变化。

        R5：名称匹配使用裸名（显示文本），内部名不参与搜索；
        ``source_filter(info) -> bool`` 为来源筛选谓词，返回 False 即隐藏。
        """
        if not self._is_full_table:
            return False

        self._current_name_keywords = name_keywords
        self._current_unit_keywords = unit_keywords
        self._current_units = units
        self._current_source_filter = source_filter

        # 每个关键词只编译一次，逐行复用
        name_matchers = [KeywordMatcher(kw) for kw in name_keywords]
        unit_matchers = [KeywordMatcher(kw) for kw in unit_keywords]

        self.setUpdatesEnabled(False)
        try:
            for row, name in enumerate(self._row_var_names):
                if name_matchers:
                    display = (
                        self._row_display_names[row]
                        if row < len(self._row_display_names)
                        else bare_name(
                            name, self._loader, index=self._name_index
                        )
                    )
                    name_lower = str(display).lower()
                    if not any(m.matches_lower(name_lower) for m in name_matchers):
                        self.setRowHidden(row, True)
                        continue
                if unit_matchers:
                    unit_lower = str(units.get(name, "")).lower()
                    if not any(m.matches_lower(unit_lower) for m in unit_matchers):
                        self.setRowHidden(row, True)
                        continue
                if source_filter is not None:
                    info = self._source_index.get(name) or {}
                    if not source_filter(info):
                        self.setRowHidden(row, True)
                        continue
                self.setRowHidden(row, False)
        finally:
            self.setUpdatesEnabled(True)
        return True

    def visible_row_count(self) -> int:
        """当前可见行数（来源筛选徽章用）。"""
        if not self._is_full_table:
            return 0
        return sum(
            1 for row in range(self.rowCount()) if not self.isRowHidden(row)
        )

    def var_name_at(self, row: int) -> str | None:
        """行号 → 内部变量名（逻辑键）；越界返回 None。"""
        if 0 <= row < len(self._row_var_names):
            return self._row_var_names[row]
        return None

    @property
    def source_index(self) -> dict:
        """当前变量 → {device, ecu, group} 来源索引（只读副本）。"""
        return dict(self._source_index)

    @property
    def name_index(self) -> dict:
        """当前「显示名 → 裸名」原始名索引（只读副本）。"""
        return dict(self._name_index)

    def show_all_rows(self):
        """取消所有行隐藏，恢复全量表显示"""
        if not self._is_full_table:
            return False
        self._current_name_keywords = []
        self._current_unit_keywords = []
        self._current_source_filter = None
        self.setUpdatesEnabled(False)
        try:
            for row in range(self.rowCount()):
                self.setRowHidden(row, False)
        finally:
            self.setUpdatesEnabled(True)
        return True
