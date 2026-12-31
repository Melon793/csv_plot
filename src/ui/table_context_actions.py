"""变量数值表 —— Cluster C 协作类：剪贴板 / 右键菜单 / 散点图。

R-17④（第 1 批）：从 ``src/ui/table_dialog.py`` 抽离。全部 Qt 控件与状态字段
仍留在 ``DataTableDialog`` 上，本模块只通过 weakref 持有宿主，跨方法调用一律
走 ``dlg.<method>``（即宿主上的薄委托），以保住 Qt 信号连接语义与
``src.ui.table_dialog.QMenu`` / ``QApplication`` / ``QMessageBox`` 的
monkeypatch 口径。
"""

from __future__ import annotations

import weakref

import numpy as np
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QMenu,
    QMessageBox,
    QTableView,
    QVBoxLayout,
)

from src.core.logger import get_logger
from src.ui.identity_labels import copy_bare_names
from src.ui.table_selection_analysis import analyze_selection

logger = get_logger("ui.table_dialog")


class XYScatterPlotDialog(QDialog):
    """
    XY散点图对话框类
    用于创建和配置XY散点图，允许用户选择X轴和Y轴变量
    提供图形参数设置和预览功能
    """

    def __init__(self, x_data, y_data, x_name, y_name, parent=None):
        super().__init__(parent)
        self.setWindowTitle("X/Y 散点图")
        self.resize(500, 500)

        layout = QVBoxLayout(self)

        import pyqtgraph as pg

        # 创建 pyqtgraph 绘图组件
        self.plot_widget = pg.PlotWidget()
        layout.addWidget(self.plot_widget)

        # 绘制散点图
        scatter = pg.ScatterPlotItem(x=x_data, y=y_data, pen="r", brush="r", size=5)
        self.plot_widget.addItem(scatter)
        self.plot_widget.setBackground("w")
        black_pen = pg.mkPen(color="k", width=2)
        self.plot_widget.getViewBox().setBorder(black_pen)  # 外框黑色

        # 文字加粗，但字体家族用系统默认
        bold_font = QFont()
        bold_font.setBold(True)

        # 设置坐标轴标签和标题
        self.plot_widget.setLabel("bottom", text=x_name, color="k", font=bold_font)
        self.plot_widget.setLabel("left", text=y_name, color="k", font=bold_font)

        # 直接设置标签字体
        axis_bottom = self.plot_widget.getAxis("bottom")
        axis_left = self.plot_widget.getAxis("left")
        axis_bottom.label.setFont(bold_font)
        axis_left.label.setFont(bold_font)

        # self.plot_widget.setTitle(f"{y_name} vs. {x_name}")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)

        # 拿到 AxisItem 句柄
        axis_bottom = self.plot_widget.getAxis("bottom")
        axis_left = self.plot_widget.getAxis("left")

        for ax in (axis_bottom, axis_left):
            # 设置轴线和刻度线的颜色为黑色
            ax.setPen("k")
            # 设置刻度文字颜色为黑色
            ax.setTextPen("k")
            # 设置刻度文字的字体
            ax.setTickFont(QFont())


class TableContextActions:
    """剪贴板 / 右键菜单 / 散点图动作协作类（Cluster C）。

    以 weakref 持有宿主对话框：宿主被回收后任何访问都抛 ``RuntimeError``，
    不让长寿命的菜单 lambda 把整个 ``DataTableDialog`` 钉住。
    """

    def __init__(self, dialog):
        self._dlg_ref = weakref.ref(dialog)

    @property
    def dlg(self):
        dlg = self._dlg_ref()
        if dlg is None:
            raise RuntimeError("DataTableDialog 已回收，TableContextActions 不可用")
        return dlg

    # ------------------------------------------------------------------
    # 右键菜单
    # ------------------------------------------------------------------

    def show_table_context_menu(self, pos, *, sender, menu_cls=QMenu):
        """
        根据视觉顺序判断是否显示绘图菜单，并传递正确的列索引。

        ``sender`` 由宿主薄槽取 ``self.sender()`` 显式传入；``menu_cls`` 由宿主
        传入 ``table_dialog`` 模块全局的 ``QMenu``（守护 monkeypatch）。
        """
        dlg = self.dlg
        view = sender
        if not isinstance(view, QTableView):
            return

        analysis = dlg._analyze_selection(view)
        if analysis is None:
            return

        menu = menu_cls(dlg)
        scatter_added = dlg._build_plot_menu(menu, analysis)
        dlg._build_copy_menu(menu, analysis, scatter_added, view=view)
        menu.exec(view.mapToGlobal(pos))
        # 第 6 轮 E-2：exec 后释放，防长寿命对话框下右键菜单累积
        menu.deleteLater()

    def analyze_selection(self, view):
        """分析当前视图及另一视图的选中内容，返回分析结果字典；无选中时返回 None。"""
        dlg = self.dlg
        # tab 模式的每个 tab 有独立 df/model、无冻结区概念，单独分析。
        # （旧版直接引用无 model 的 main_view/_df，tab 模式右键直接崩溃）
        if dlg._tab_mode or dlg._group_tabs:
            state = dlg._group_state_by_view(view)
            if state is not None:
                sm = view.selectionModel()
                if sm is None:
                    return None
                selected = sm.selectedIndexes()
                if not selected:
                    return None
                header = view.horizontalHeader()
                result = analyze_selection(
                    ((idx.row(), idx.column()) for idx in selected),
                    main_visual_index=header.visualIndex,
                )
                if result is None:
                    return None
                return result.to_dict(df=state.df, model=state.model)

        sm = view.selectionModel()
        if sm is None:
            return None
        selected_indexes = sm.selectedIndexes()
        if not selected_indexes:
            # 严守原口径：当前点击的视图无选区时，即使另一视图有选区也返回 None
            return None

        frozen_cols = {
            int(dlg._df.columns.get_loc(col))
            for col in dlg.frozen_columns
            if col in dlg._df.columns
        }
        other_view = dlg.frozen_view if view == dlg.main_view else dlg.main_view
        other_sm = other_view.selectionModel()
        other_selected = other_sm.selectedIndexes() if other_sm else []
        all_selected = list(selected_indexes) + list(other_selected)

        result = analyze_selection(
            ((idx.row(), idx.column()) for idx in all_selected),
            frozen_cols=frozen_cols,
            frozen_visual_index=dlg.frozen_view.horizontalHeader().visualIndex,
            main_visual_index=dlg.main_view.horizontalHeader().visualIndex,
        )
        if result is None:
            return None
        return result.to_dict()

    def build_plot_menu(self, menu, analysis):
        """构建绘图子菜单。返回是否已添加可用的散点图动作。"""
        dlg = self.dlg
        total_cols = analysis["total_cols"]
        if len(total_cols) != 2:
            return False

        plot_enabled = analysis["plot_enabled"]
        x_col = analysis["x_col"]
        y_col = analysis["y_col"]
        plot_rows = analysis["plot_rows"]

        cols_list = sorted(list(total_cols))
        if plot_enabled and x_col is not None and y_col is not None:
            x_show, y_show = x_col, y_col
        else:
            x_show, y_show = cols_list[0], cols_list[1]
        # 模型路由：tab 分析结果自带 model，单表回退 dlg.model
        model = analysis.get("model") or dlg.model
        if model is None:
            return False
        x_name = model.headerData(
            x_show, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        ).replace("\n", " ")
        y_name = model.headerData(
            y_show, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        ).replace("\n", " ")

        # 存储列名供 build_copy_menu 在禁用场景下复用
        analysis["x_name"] = x_name
        analysis["y_name"] = y_name

        act1 = QAction(f"绘制x/y图，x={x_name}，y={y_name}", menu)
        act2 = QAction(f"绘制x/y图，x={y_name}，y={x_name}", menu)
        if plot_enabled and x_col is not None and y_col is not None:
            act1.triggered.connect(
                lambda _checked=False, rows=plot_rows, x=x_col, y=y_col,
                d=analysis.get("df"), m=analysis.get("model"): dlg._plot_xy_scatter(
                    x, y, rows=rows, df=d, model=m
                )
            )
            act2.triggered.connect(
                lambda _checked=False, rows=plot_rows, x=x_col, y=y_col,
                d=analysis.get("df"), m=analysis.get("model"): dlg._plot_xy_scatter(
                    y, x, rows=rows, df=d, model=m
                )
            )
            act1.setEnabled(True)
            act2.setEnabled(True)
            menu.addAction(act1)
            menu.addAction(act2)
            return True
        else:
            act1.setEnabled(False)
            act2.setEnabled(False)
            return False

    def build_copy_menu(self, menu, analysis, scatter_added, *, view=None):
        """构建复制子菜单（含禁用绘图项的补位逻辑）。

        ``view`` 是弹出菜单的发送方视图（tab 模式为所属 tab 的 QTableView），
        供全表复制按该表头的视觉列序取列。
        """
        dlg = self.dlg
        can_copy = analysis["can_copy"]
        ordered_cols = analysis["ordered_cols"]
        rows_order = analysis["rows_order"]
        total_cols = analysis["total_cols"]

        act_copy_selected = QAction("复制所选数据到剪贴板", menu)
        act_copy_selected.setEnabled(can_copy)
        if can_copy:
            act_copy_selected.triggered.connect(
                lambda checked=False, cols=ordered_cols, rows=rows_order,
                d=analysis.get("df"): dlg._copy_selected_to_clipboard(cols, rows, d)
            )

        act_copy_all = QAction("复制表内所有数据到剪贴板", menu)
        cur_df = analysis.get("df")
        if cur_df is None:
            cur_df = dlg._df
        enable_all = (
            cur_df is not None and cur_df.shape[0] > 0 and cur_df.shape[1] > 0
        )
        act_copy_all.setEnabled(enable_all)
        if enable_all:
            act_copy_all.triggered.connect(
                lambda checked=False, d=cur_df, v=view: dlg._copy_all_to_clipboard(
                    d, view=v
                )
            )

        if scatter_added:
            menu.addSeparator()
            menu.addAction(act_copy_selected)
            menu.addAction(act_copy_all)
        else:
            menu.addAction(act_copy_selected)
            menu.addAction(act_copy_all)
            if len(total_cols) == 2:
                menu.addSeparator()
                x_name = analysis.get("x_name", "")
                y_name = analysis.get("y_name", "")
                act1 = QAction(f"绘制x/y图，x={x_name}，y={y_name}", menu)
                act2 = QAction(f"绘制x/y图，x={y_name}，y={x_name}", menu)
                act1.setEnabled(False)
                act2.setEnabled(False)
                menu.addAction(act1)
                menu.addAction(act2)

    def plot_xy_scatter(
        self,
        x_col_idx,
        y_col_idx,
        rows=None,
        start_row=None,
        num_rows=None,
        df=None,
        model=None,
    ):
        """
        接收已按视觉顺序确定的逻辑列索引进行绘图。

        df/model 由右键分析结果透传（tab 模式指向对应 tab 的数据）；
        省略时回退单表 dlg._df/dlg.model。
        """
        dlg = self.dlg
        try:
            if df is None:
                df = dlg._df
            if model is None:
                model = dlg.model
            if rows is None:
                if start_row is None or num_rows is None:
                    return
                row_indexer = slice(start_row, start_row + num_rows)
            else:
                row_indexer = rows

            # 直接使用正确的逻辑索引提取数据
            x_data_series = pd.to_numeric(
                df.iloc[row_indexer, x_col_idx], errors="coerce"
            )
            y_data_series = pd.to_numeric(
                df.iloc[row_indexer, y_col_idx], errors="coerce"
            )

            # 验证1：检查是否有非数值数据
            if x_data_series.isnull().any() or y_data_series.isnull().any():
                QMessageBox.warning(
                    dlg, "绘图错误", "选中区域包含无法转换为数字的单元格。"
                )
                return

            # 获取清理后的列标题
            x_header = model.headerData(
                x_col_idx, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
            ).replace("\n", " ")
            y_header = model.headerData(
                y_col_idx, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
            ).replace("\n", " ")

            # 创建并显示绘图窗口
            plot_dialog = XYScatterPlotDialog(
                x_data_series.to_numpy(),
                y_data_series.to_numpy(),
                x_header,
                y_header,
                dlg,
            )
            dlg.scatter_plot_windows.append(plot_dialog)
            plot_dialog.show()

        except Exception as e:
            QMessageBox.critical(dlg, "未知错误", f"绘图时发生错误: {e}")

    # ------------------------------------------------------------------
    # 剪贴板
    # ------------------------------------------------------------------

    @staticmethod
    def rows_to_tsv_lines(sub: pd.DataFrame) -> list[str]:
        """P1-M（上轮 P1-11）：整块子矩阵一次取出、按行拼 TSV，替代逐格 df.iloc。

        逐格 ``df.iloc[r, c]`` 单次标量访问约几十微秒，10 万行 × 20 列的
        「复制全部」是 200 万次调用，GUI 线程冻结分钟级（用户以为程序死了）。
        文本语义保持不变：NaN → 空串；其余 ``str(val)``——``to_numpy(object)``
        取出的 numpy 标量与原 ``df.iloc`` 元素的 ``str()`` 行为一致。
        """
        if sub.shape[0] == 0 or sub.shape[1] == 0:
            return []
        values = sub.to_numpy(dtype=object)
        mask = sub.isna().to_numpy()
        out = np.empty(values.shape, dtype=object)
        out[mask] = ""
        out[~mask] = [str(v) for v in values[~mask]]
        return ["\t".join(row) for row in out.tolist()]

    def copy_selected_to_clipboard(
        self, ordered_cols: list[int], rows_order: list[int], df=None
    ):
        """将选中区域的数据复制到剪贴板。

        第一行：变量名；第二行：单位；第三行开始为数据。
        df 省略时用单表 dlg._df（tab 模式由右键分析结果透传）。
        """
        dlg = self.dlg
        if not ordered_cols or not rows_order:
            return
        if df is None:
            df = dlg._df
        # 变量名与单位
        var_names = [str(df.columns[c]) for c in ordered_cols]
        units = [dlg.units.get(name, "") for name in var_names]

        # 组装数据（按行）——P1-M：整块 iloc 取子矩阵后向量化转字符串
        lines = []
        lines.append("\t".join(var_names))
        lines.append("\t".join(units))
        lines.extend(
            dlg._rows_to_tsv_lines(df.iloc[list(rows_order), list(ordered_cols)])
        )

        text = "\n".join(lines)
        QApplication.clipboard().setText(text)

    def copy_all_to_clipboard(self, df=None, *, view=None):
        """复制表内所有数据到剪贴板，列顺序按可视顺序（先冻结区再主区）。

        ``view`` 是发出复制动作的表格视图。tab 模式下，若发送方确为某个
        tab 的视图且 ``state.df is df``（同一 tab 自己的数据），按该 tab 表头
        拖列后的视觉顺序复制（tab 单视图无冻结区，不套用单表的分区表头）。
        没有 ``view`` 的旧调用仍保持原语义：单表按冻结区+主区表头，别的
        df（旧 tab helper 直接传 df）按逻辑列序。
        """
        dlg = self.dlg
        if df is None:
            df = dlg._df
        if df is None or df.shape[0] == 0 or df.shape[1] == 0:
            return

        tab_state = dlg._group_state_by_view(view) if view is not None else None
        if tab_state is not None and tab_state.df is df:
            # tab 模式：单视图无冻结分割，按当前 tab 表头的视觉顺序
            tab_header = tab_state.view.horizontalHeader()
            ordered_cols = sorted(
                range(df.shape[1]), key=tab_header.visualIndex
            )
        elif df is not dlg._df:
            # 无 view（或不属于该 view 的旧 tab helper 调用）：按 df 逻辑列序
            ordered_cols = list(range(df.shape[1]))
        else:
            # 计算可视列顺序：先冻结区，再主区
            frozen_cols = set(
                dlg._df.columns.get_loc(col) for col in dlg.frozen_columns
            )
            frozen_header = dlg.frozen_view.horizontalHeader()
            main_header = dlg.main_view.horizontalHeader()

            all_cols = list(range(df.shape[1]))
            frozen_list = [c for c in all_cols if c in frozen_cols]
            main_list = [c for c in all_cols if c not in frozen_cols]
            frozen_list.sort(key=lambda c: frozen_header.visualIndex(c))
            main_list.sort(key=lambda c: main_header.visualIndex(c))
            ordered_cols = frozen_list + main_list

        # 变量名与单位
        var_names = [str(df.columns[c]) for c in ordered_cols]
        units = [dlg.units.get(name, "") for name in var_names]

        lines = []
        lines.append("\t".join(var_names))
        lines.append("\t".join(units))
        # P1-M：整块 iloc 取列重排后的子矩阵，向量化转字符串（见 rows_to_tsv_lines）
        lines.extend(dlg._rows_to_tsv_lines(df.iloc[:, list(ordered_cols)]))

        text = "\n".join(lines)
        QApplication.clipboard().setText(text)

    # ------------------------------------------------------------------
    # 表头右键菜单
    # ------------------------------------------------------------------

    def on_frozen_header_right_click(self, pos, *, menu_cls=QMenu):
        self.on_header_right_click(pos, self.dlg.frozen_view, menu_cls=menu_cls)

    def on_main_header_right_click(self, pos, *, menu_cls=QMenu):
        self.on_header_right_click(pos, self.dlg.main_view, menu_cls=menu_cls)

    def on_header_right_click(self, pos, view, *, menu_cls=QMenu):
        """表头右键菜单（单表与 MDF tab 模式共用一个入口）。

        tab 模式按 view 反查所属 state，删除列作用于该 tab 的 df。冻结列在
        tab 模式无意义（time 首列常驻、水平滚动即达），但菜单项仍列出并置灰：
        旧写法是 freeze_column 里静默 return，用户点了没有任何反馈。
        """
        dlg = self.dlg
        header = view.horizontalHeader()
        logical_col = header.logicalIndexAt(pos)
        if logical_col < 0:
            return

        state = dlg._group_state_by_view(view)
        df = state.df if state is not None else dlg._df
        if logical_col >= len(df.columns):
            return
        var_name = str(df.columns[logical_col])

        menu = menu_cls(dlg)
        act_delete = menu.addAction(f'删除列 "{var_name}"')
        if state is not None:
            # time 列是整页的行→时刻映射，删掉它该 tab 就没法看了
            act_delete.setEnabled(var_name != "time")

        act_freeze = None
        if state is not None:
            act_freeze = menu.addAction("冻结列（tab 模式不支持）")
            act_freeze.setEnabled(False)
            act_freeze.setToolTip("tab 模式下 time 首列常驻，水平滚动即可查看")
        elif var_name in dlg.frozen_columns:
            act_freeze = menu.addAction("解除冻结列")
        else:
            act_freeze = menu.addAction("冻结列")

        # 复制变量名：给裸名（R2），内部名只作逻辑键
        act_copy = menu.addAction("复制变量名")
        act_copy.triggered.connect(
            lambda: QApplication.clipboard().setText(
                copy_bare_names(
                    dlg._resolve_loader(),
                    [var_name],
                    index=dlg._identity_indexes()[1],
                )
            )
        )

        # 新增: 清空列表（全局操作，不依赖具体列）
        act_clear = menu.addAction("清空列表")
        act_clear.triggered.connect(dlg._clear_all_columns)

        selected = menu.exec(header.mapToGlobal(pos))
        menu.deleteLater()  # 第 6 轮 E-2：exec 后释放
        if selected is None or selected not in (act_delete, act_freeze):
            return
        if state is not None:
            if selected == act_delete:
                dlg._remove_tab_column(state, var_name)
            return
        # menu.exec 跑的是嵌套事件循环：期间后台重载（update_data）可能已增删列，
        # exec 之前捕获的 logical_col 届时指向的是别的列甚至越界，只能按列名重查
        col = dlg._column_index_of(var_name)
        if col is None:
            logger.debug("表头菜单收尾时列 %s 已不在表内，跳过", var_name)
            return
        if selected == act_delete:
            dlg._remove_column(col)
        elif var_name in dlg.frozen_columns:
            dlg.unfreeze_column(col)
        else:
            dlg.freeze_column(col)
