"""变量数值表 —— Cluster B 协作类：冻结列 / 双视图同步。

R-17④（第 1 批）：从 ``src/ui/table_dialog.py`` 抽离。全部 Qt 控件与状态字段
仍留在 ``DataTableDialog`` 上，本模块只通过 weakref 持有宿主，跨方法调用一律
走 ``dlg.<method>``；模型重建统一经 ``dlg._build_table_model(...)``，以守护
``src.ui.table_dialog.PandasTableModel`` 的 monkeypatch 口径。
"""

from __future__ import annotations

import weakref

import numpy as np

from src.core.config import FROZEN_VIEW_WIDTH_DEFAULT
from src.core.logger import get_logger

logger = get_logger("ui.table_dialog")


class TableFrozenController:
    """冻结列 / 双视图同步协作类（Cluster B）。

    以 weakref 持有宿主对话框：宿主被回收后任何访问都抛 ``RuntimeError``。
    """

    def __init__(self, dialog):
        self._dlg_ref = weakref.ref(dialog)

    @property
    def dlg(self):
        dlg = self._dlg_ref()
        if dlg is None:
            raise RuntimeError("DataTableDialog 已回收，TableFrozenController 不可用")
        return dlg

    # ------------------------------------------------------------------
    # splitter 宽度 / 垂直滚动同步
    # ------------------------------------------------------------------

    def update_user_left_width(self, pos, index):
        dlg = self.dlg
        if index == 1:  # Handle for the first splitter section
            dlg.user_left_width = dlg.splitter.sizes()[0]

    def on_main_vertical_scroll(self, value: int):
        dlg = self.dlg
        dlg._sync_vertical_scrollbars(dlg.frozen_view.verticalScrollBar(), value)

    def on_frozen_vertical_scroll(self, value: int):
        dlg = self.dlg
        dlg._sync_vertical_scrollbars(dlg.main_view.verticalScrollBar(), value)

    def sync_vertical_scrollbars(self, target_scrollbar, value: int):
        dlg = self.dlg
        if dlg._syncing_vertical_scroll:
            return
        dlg._syncing_vertical_scroll = True
        try:
            if target_scrollbar.value() != value:
                target_scrollbar.setValue(value)
        finally:
            dlg._syncing_vertical_scroll = False

    # ------------------------------------------------------------------
    # 选中高亮同步
    # ------------------------------------------------------------------

    def update_highlights_on_focus_change(self):
        dlg = self.dlg
        # 根据当前焦点视图更新高亮
        if dlg.current_focused_view == dlg.frozen_view:
            # 清除主视图的同步高亮
            dlg.delegate_main.highlighted_rows = set()
            dlg.delegate_frozen.highlighted_rows = set()
            selection_model = dlg.frozen_view.selectionModel()
            if selection_model is None:
                return
            selected_indexes = selection_model.selectedIndexes()
            dlg.delegate_frozen.selected_rows = set(
                idx.row() for idx in selected_indexes
            )
            dlg.delegate_frozen.selected_cols = set(
                idx.column() for idx in selected_indexes
            )

            # 设置主视图的高亮行
            dlg.delegate_main.highlighted_rows = dlg.delegate_frozen.selected_rows

            # 清除主视图的选中状态（只保留高亮行）
            dlg.delegate_main.selected_rows = set()
            dlg.delegate_main.selected_cols = set()

        elif dlg.current_focused_view == dlg.main_view:
            # 清除冻结视图的同步高亮
            dlg.delegate_frozen.highlighted_rows = set()
            dlg.delegate_main.highlighted_rows = set()
            selection_model = dlg.main_view.selectionModel()
            if selection_model is None:
                return
            selected_indexes = selection_model.selectedIndexes()
            dlg.delegate_main.selected_rows = set(
                idx.row() for idx in selected_indexes
            )
            dlg.delegate_main.selected_cols = set(
                idx.column() for idx in selected_indexes
            )

            # 设置冻结视图的高亮行
            dlg.delegate_frozen.highlighted_rows = dlg.delegate_main.selected_rows

            # 清除冻结视图的选中状态（只保留高亮行）
            dlg.delegate_frozen.selected_rows = set()
            dlg.delegate_frozen.selected_cols = set()

        else:
            # 没有焦点，清空所有高亮
            dlg.delegate_frozen.selected_rows = set()
            dlg.delegate_frozen.selected_cols = set()
            dlg.delegate_frozen.highlighted_rows = set()

            dlg.delegate_main.selected_rows = set()
            dlg.delegate_main.selected_cols = set()
            dlg.delegate_main.highlighted_rows = set()

        # 更新视图
        dlg.frozen_view.viewport().update()
        dlg.main_view.viewport().update()

    def update_highlights_frozen(self, _selected, _deselected):
        # selected/deselected 由 Qt selectionModel 信号传入，此处不需要
        dlg = self.dlg
        dlg.current_focused_view = dlg.frozen_view
        dlg._update_highlights_on_focus_change()

    def update_highlights_main(self, _selected, _deselected):
        # selected/deselected 由 Qt selectionModel 信号传入，此处不需要
        dlg = self.dlg
        dlg.current_focused_view = dlg.main_view
        dlg._update_highlights_on_focus_change()

    def connect_signals(self):
        dlg = self.dlg
        if dlg.model:
            dlg.main_view.selectionModel().selectionChanged.connect(
                dlg._update_highlights_main
            )
            dlg.frozen_view.selectionModel().selectionChanged.connect(
                dlg._update_highlights_frozen
            )

    # ------------------------------------------------------------------
    # 行高同步
    # ------------------------------------------------------------------

    def sync_row_heights(self, logicalIndex, oldSize, newSize, *, sender):
        dlg = self.dlg
        if dlg._syncing_row_height:
            return
        target_header = None
        target_view = None
        if sender == dlg.main_view.verticalHeader():
            target_header = dlg.frozen_view.verticalHeader()
            target_view = dlg.frozen_view
        elif sender == dlg.frozen_view.verticalHeader():
            target_header = dlg.main_view.verticalHeader()
            target_view = dlg.main_view
        if target_view is None:
            return
        dlg._syncing_row_height = True
        try:
            current_size = target_header.sectionSize(logicalIndex)
            if current_size != newSize:
                target_view.setRowHeight(logicalIndex, newSize)
        finally:
            dlg._syncing_row_height = False

    # ------------------------------------------------------------------
    # 视图 / 视觉列序
    # ------------------------------------------------------------------

    def update_views(self):
        dlg = self.dlg
        if dlg.model is None:
            return
        frozen_count = 0
        for col in range(dlg.model.columnCount()):
            var_name = dlg._df.columns[col]
            if var_name in dlg.frozen_columns:
                dlg.main_view.setColumnHidden(col, True)
                dlg.frozen_view.setColumnHidden(col, False)
                frozen_count += 1
            else:
                dlg.main_view.setColumnHidden(col, False)
                dlg.frozen_view.setColumnHidden(col, True)
        if frozen_count == 0:
            dlg.frozen_view.hide()
        else:
            dlg.frozen_view.show()
        if frozen_count > 0:
            dlg.frozen_view.verticalHeader().setVisible(True)
            dlg.main_view.verticalHeader().setVisible(False)
        else:
            dlg.frozen_view.verticalHeader().setVisible(False)
            dlg.main_view.verticalHeader().setVisible(True)

    def get_full_visual_order(self):
        """获取所有列的完整视觉顺序（从左到右）"""
        dlg = self.dlg
        full_order = []

        # 获取冻结区的视觉顺序
        frozen_header = dlg.frozen_view.horizontalHeader()
        for visual_idx in range(frozen_header.count()):
            logical_idx = frozen_header.logicalIndex(visual_idx)
            if not dlg.frozen_view.isColumnHidden(logical_idx):
                col_name = dlg._df.columns[logical_idx]
                full_order.append(col_name)

        # 获取非冻结区的视觉顺序
        main_header = dlg.main_view.horizontalHeader()
        for visual_idx in range(main_header.count()):
            logical_idx = main_header.logicalIndex(visual_idx)
            if not dlg.main_view.isColumnHidden(logical_idx):
                col_name = dlg._df.columns[logical_idx]
                full_order.append(col_name)

        return full_order

    def restore_visual_order_after_model_change(
        self, old_visual_order, new_logical_order
    ):
        """在模型改变后恢复视觉顺序"""
        dlg = self.dlg
        # 创建从列名到新逻辑索引的映射
        name_to_new_logical = {name: idx for idx, name in enumerate(new_logical_order)}

        # 获取冻结区和非冻结区的表头
        frozen_header = dlg.frozen_view.horizontalHeader()
        main_header = dlg.main_view.horizontalHeader()

        # 按照旧的视觉顺序重新排列列
        current_visual_index = 0

        # 处理冻结区的列
        for col_name in old_visual_order:
            if col_name in dlg.frozen_columns:
                logical_idx = name_to_new_logical[col_name]
                current_visual_idx = frozen_header.visualIndex(logical_idx)
                if current_visual_idx != current_visual_index:
                    frozen_header.moveSection(current_visual_idx, current_visual_index)
                current_visual_index += 1

        # 重置视觉索引计数器，开始处理非冻结区
        current_visual_index = 0

        # 处理非冻结区的列
        for col_name in old_visual_order:
            if col_name not in dlg.frozen_columns:
                logical_idx = name_to_new_logical[col_name]
                current_visual_idx = main_header.visualIndex(logical_idx)
                if current_visual_idx != current_visual_index:
                    main_header.moveSection(current_visual_idx, current_visual_index)
                current_visual_index += 1

    def rebuild_frozen_column_order(self, full_visual_order: list[str]) -> list[str]:
        """根据 frozen_columns 重建完整视觉列顺序（冻结列在前）"""
        dlg = self.dlg
        new_order: list[str] = []
        # 冻结列在前
        for col in full_visual_order:
            if col in dlg.frozen_columns and col not in new_order:
                new_order.append(col)
        # 非冻结列在后
        for col in full_visual_order:
            if col not in dlg.frozen_columns and col not in new_order:
                new_order.append(col)
        return new_order

    # ------------------------------------------------------------------
    # 冻结 / 解冻
    # ------------------------------------------------------------------

    def freeze_column(self, logical_col):
        dlg = self.dlg
        # tab 模式无冻结区概念（time 首列常驻，水平滚动即可），直接拒绝
        if dlg._tab_mode or dlg._group_tabs:
            return
        var_name = dlg._df.columns[logical_col]

        if var_name not in dlg.frozen_columns:
            # 调整splitter大小的代码保持不变
            col_width = dlg.main_view.columnWidth(logical_col)
            current_sizes = dlg.splitter.sizes()
            frozen_width, main_width = current_sizes[0], current_sizes[1]

            if not dlg.frozen_columns:
                new_frozen_width = FROZEN_VIEW_WIDTH_DEFAULT
                total_width = frozen_width + main_width
                new_main_width = total_width - new_frozen_width
            else:
                new_frozen_width = frozen_width + col_width
                new_main_width = main_width - col_width

            dlg.splitter.setSizes([new_frozen_width, new_main_width])
            dlg.user_left_width = new_frozen_width

            # 获取当前所有列的完整视觉顺序
            full_visual_order = dlg._get_full_visual_order()

            # 将要冻结的列添加到冻结列列表
            dlg.frozen_columns.append(var_name)

            new_column_order = dlg._rebuild_frozen_column_order(full_visual_order)

            # 重新排列DataFrame
            dlg._df = dlg._df[new_column_order]
            dlg.model = dlg._build_table_model(dlg._df)
            dlg.main_view.setModel(dlg.model)
            dlg.frozen_view.setModel(dlg.model)
            dlg._connect_signals()
            dlg._update_views()

            # 重新设置模型后，恢复用户调整的视觉顺序
            dlg._restore_visual_order_after_model_change(
                full_visual_order, new_column_order
            )

    def unfreeze_column(self, logical_col):
        dlg = self.dlg
        if dlg._tab_mode or dlg._group_tabs:
            return
        var_name = dlg._df.columns[logical_col]

        if var_name in dlg.frozen_columns:
            # 调整splitter大小的代码保持不变
            col_width = dlg.frozen_view.columnWidth(logical_col)
            current_sizes = dlg.splitter.sizes()
            frozen_width, main_width = current_sizes[0], current_sizes[1]

            if len(dlg.frozen_columns) == 2:
                new_frozen_width = FROZEN_VIEW_WIDTH_DEFAULT
                total_width = frozen_width + main_width
                new_main_width = total_width - new_frozen_width
            else:
                new_frozen_width = max(0, frozen_width - col_width)
                new_main_width = main_width + col_width

            dlg.splitter.setSizes([new_frozen_width, new_main_width])
            dlg.user_left_width = new_frozen_width

            # 获取当前所有列的完整视觉顺序
            full_visual_order = dlg._get_full_visual_order()

            # 将要解冻的列从冻结列列表中移除
            dlg.frozen_columns.remove(var_name)

            new_column_order = dlg._rebuild_frozen_column_order(full_visual_order)

            # 重新排列DataFrame
            dlg._df = dlg._df[new_column_order]
            dlg.model = dlg._build_table_model(dlg._df)
            dlg.main_view.setModel(dlg.model)
            dlg.frozen_view.setModel(dlg.model)
            dlg._connect_signals()
            dlg._update_views()

            # 重新设置模型后，恢复用户调整的视觉顺序
            dlg._restore_visual_order_after_model_change(
                full_visual_order, new_column_order
            )

    def column_index_of(self, var_name: str) -> int | None:
        """按列名取当前 logical 列号；不在表内或有重名（无从判定）时返回 None。"""
        dlg = self.dlg
        try:
            loc = dlg._df.columns.get_loc(var_name)
        except KeyError:
            return None
        return loc if isinstance(loc, (int, np.integer)) else None

    # ------------------------------------------------------------------
    # 定位 / 删除列
    # ------------------------------------------------------------------

    def scroll_to_column(self, var_name: str):
        """滚动到指定变量名的列，不影响垂直滚动位置。

        tab 模式：切到变量所在 tab 并水平滚动（旧版只查 _df，tab 模式下
        恒为静默 no-op，variable_list 双击定位失效）。
        """
        dlg = self.dlg
        if dlg._tab_mode or dlg._group_tabs:
            for state in dlg._group_tabs.values():
                if var_name in state.df.columns:
                    if dlg._tab_widget:
                        dlg._tab_widget.setCurrentIndex(state.widget_index)
                    dlg._scroll_tab_to_column(state, var_name, blink=False)
                    return True
            return False
        if var_name not in dlg._df.columns:
            return False

        # 获取列的索引
        col_idx = dlg._df.columns.get_loc(var_name)

        # 确定列在哪个视图（冻结区或普通区）
        if var_name in dlg.frozen_columns:
            view = dlg.frozen_view
        else:
            view = dlg.main_view

        # 获取水平头部
        header = view.horizontalHeader()

        # 获取列的视觉位置
        visual_idx = header.visualIndex(col_idx)

        # 计算列的位置和大小
        col_pos = 0
        for i in range(visual_idx):
            col_pos += header.sectionSize(header.logicalIndex(i))

        col_width = header.sectionSize(col_idx)

        # 获取当前水平滚动位置
        scroll_pos = view.horizontalScrollBar().value()

        # 计算需要的滚动位置，使列在视图中可见
        viewport_width = view.viewport().width()

        # 如果列在视图左侧之外
        if col_pos < scroll_pos:
            view.horizontalScrollBar().setValue(col_pos)
        # 如果列在视图右侧之外
        elif col_pos + col_width > scroll_pos + viewport_width:
            view.horizontalScrollBar().setValue(col_pos + col_width - viewport_width)

        return True

    def remove_column(self, logical_col):
        dlg = self.dlg
        var_name = dlg._df.columns[logical_col]

        # 如果要删除的列在冻结区，则执行与解冻相同的宽度调整策略
        if var_name in dlg.frozen_columns:
            # 1. 从 frozen_view 获取列宽
            col_width = dlg.frozen_view.columnWidth(logical_col)
            current_sizes = dlg.splitter.sizes()
            frozen_width, main_width = current_sizes[0], current_sizes[1]

            # 2. 应用特殊宽度逻辑：
            #    如果删除后只剩一列（即删除前有两列），则将剩余的冻结区宽度设为 150
            if len(dlg.frozen_columns) == 2:
                new_frozen_width = 150
                total_width = frozen_width + main_width
                new_main_width = total_width - new_frozen_width
            else:
                #    否则，直接减去被删除列的宽度
                new_frozen_width = max(0, frozen_width - col_width)
                new_main_width = main_width + col_width

            # 3. 应用新尺寸并更新用户偏好宽度
            dlg.splitter.setSizes([new_frozen_width, new_main_width])
            dlg.user_left_width = new_frozen_width

        # 从冻结列表中移除
        if var_name in dlg.frozen_columns:
            dlg.frozen_columns.remove(var_name)

        # 从DataFrame中删除列
        dlg._df.drop(columns=[var_name], inplace=True)

        # 刷新模型和视图
        dlg.model = dlg._build_table_model(dlg._df)
        dlg.main_view.setModel(dlg.model)
        dlg.frozen_view.setModel(dlg.model)
        dlg._connect_signals()
        dlg._update_views()
