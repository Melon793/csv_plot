"""变量数值表对话框 —— DataTableDialog + 相关辅助类"""

from __future__ import annotations
import weakref
from collections import Counter
from threading import Lock

import pandas as pd

from PySide6.QtCore import (
    Qt,
    QTimer,
    QEvent,
    QObject,
    QAbstractTableModel,
    QModelIndex,
)
from PySide6.QtGui import QFontMetrics, QColor
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QAbstractItemView,
    QTableView,
    QStyledItemDelegate,
    QMessageBox,
    QSplitter,
    QMenu,
    QTabWidget,
    QComboBox,
    QProgressDialog,
)
from src.core.config import (
    FROZEN_VIEW_WIDTH_DEFAULT,
    BLINK_PULSE,
    widget_alive,
    is_grouped_loader,
    is_lazy_loader,
)
from src.core.data_types import name_with_unit
from src.ui import theme, window_placement
from src.ui.drag_drop import parse_var_names_from_mimedata
from src.ui.drop_overlay import DropOverlay as DropOverlay
from src.ui.table_context_actions import (
    TableContextActions,
    XYScatterPlotDialog as XYScatterPlotDialog,
)
from src.ui.table_frozen_controller import TableFrozenController
# R-17④（第 2 批）：tab 模式顶层符号迁至 table_tab_controller，这里同对象 re-export
from src.ui.table_tab_controller import (  # noqa: F401
    TableTabController,
    _BULK_ADD_MAX_COLS,
    _BULK_ADD_MAX_EST_MB,
    _BULK_ADD_PROGRESS_COLS,
    _EMPTY_TIME,
    _GroupTabState,
    _nearest_time_row,
    _state_time_array,
)
from src.ui.identity_labels import (
    bare_name,
    load_original_name_index,
    load_source_index,
    source_short_label,
)
from src.ui.tooltip_text import identity_tooltip
from src.core.logger import get_logger

logger = get_logger("ui.table_dialog")


class PandasTableModel(QAbstractTableModel):
    """
    Pandas数据表格模型类
    只读官方虚拟模型，支持千万行秒开
    将pandas DataFrame数据适配到Qt的表格视图中，提供高效的数据访问功能
    """

    def __init__(
        self,
        df: pd.DataFrame,
        units: dict[str, str],
        parent=None,
        *,
        loader=None,
        name_index: dict | None = None,
    ):
        super().__init__(parent)
        self._df = df
        self._units = units
        # C4：表头显示裸名（内部名不外泄）。来源索引只在出现同名兄弟时
        # 才需要，故懒加载。
        self._loader = loader
        self._source_index_cache: dict | None = None
        # 原始名索引快照：loader 关闭后 get_metadata 必然失败，此时靠查表
        # 还原裸名（正则兜底会误剥合法通道名里的 _G 数字）。
        #
        # **懒加载**：模型在加/删列/重排时被反复重建，整表 1.2 万条在
        # 构造期就复制一遍会把「打开多变量表」拖到秒级。调用方（对话框）
        # 已有缓存快照时用 name_index= 复用同一份（只读，不复制）。
        self._name_index_cache: dict | None = name_index
        self._bare_counts_cache: Counter | None = None

    @property
    def _name_index(self) -> dict:
        """原始名索引快照（懒加载一次）。"""
        if self._name_index_cache is None:
            self._name_index_cache = load_original_name_index(self._loader)
        return self._name_index_cache

    @property
    def _bare_counts(self) -> Counter:
        """各裸名在表内的出现次数（懒加载一次）：决定是否追加来源徽标。"""
        if self._bare_counts_cache is None:
            if self._loader is None:
                self._bare_counts_cache = Counter()
            else:
                self._bare_counts_cache = Counter(
                    bare_name(str(col), self._loader, index=self._name_index)
                    for col in self._df.columns
                )
        return self._bare_counts_cache

    # 三个必须实现的纯虚函数
    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._df.shape[0]

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else self._df.shape[1]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or role != Qt.ItemDataRole.DisplayRole:
            return None
        value = self._df.iloc[index.row(), index.column()]
        return str(value) if pd.notnull(value) else ""

    def headerData(self, section, orientation, role):
        if self._df.columns.empty:
            return None
        # 横向 section 一律先判边界：视图/外部调用方可能用已过期的列号查询，
        # df.columns[section] 越界抛 IndexError、section=-1 还会静默取到末列。
        # 各 role（ToolTip/Display/未来的 role）共用这一道口径。
        if orientation == Qt.Orientation.Horizontal and not (
            0 <= section < len(self._df.columns)
        ):
            return None
        if (
            role == Qt.ItemDataRole.ToolTipRole
            and orientation == Qt.Orientation.Horizontal
        ):
            col_name = str(self._df.columns[section])
            # D14：数据表读原始值，不跟随编辑器显示换算（游标/标记统计已用投影值）
            return (
                identity_tooltip(
                    self._loader,
                    col_name,
                    self._units.get(col_name, ""),
                    self._source_index(),
                    self._name_index,
                )
                + "\n数值为原始值，不含编辑器中的显示换算"
            )
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            col_name = str(self._df.columns[section])
            unit = self._units.get(col_name, "")
            label = self._header_label(col_name)
            return name_with_unit(label, unit, sep="\n")
        return str(section + 1)  # 行号 1-based

    def _source_index(self) -> dict:
        """来源索引（懒加载一次）：只有出现同名兄弟时才需要。"""
        if self._source_index_cache is None:
            self._source_index_cache = load_source_index(self._loader)
        return self._source_index_cache

    def _header_label(self, col_name: str) -> str:
        """表头显示名：裸名；同名兄弟追加来源短标签。

        C4：MDF 的聚合显示名带组号与来源标识，属于内部名，不该出现在
        表头。裸名在组内重名时会重复，因此重复时补来源短标签；无 loader
        或该列不在 loader 里时保持原列名，绝不猜。
        """
        if self._loader is None:
            return col_name
        base = bare_name(col_name, self._loader, index=self._name_index)
        if base == col_name:
            return col_name
        if self._bare_counts.get(base, 0) <= 1:
            return base
        badge = source_short_label(self._loader, col_name, self._source_index())
        return f"{base} ·{badge}" if badge else base

    def removeColumns(self, column, count, parent=QModelIndex()):
        if column < 0 or column + count > self.columnCount():
            return False
        self.beginRemoveColumns(parent, column, column + count - 1)
        self._df.drop(self._df.columns[column : column + count], axis=1, inplace=True)
        self.endRemoveColumns()
        return True


class CustomDelegate(QStyledItemDelegate):
    """
    自定义表格项委托类
    为表格单元格提供自定义的显示和编辑功能
    支持数据格式化和特殊显示效果
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_rows = set()
        self.selected_cols = set()
        self.highlighted_rows = set()  # 新增：用于存储需要高亮的行（来自另一个视图）
        self.highlighted_cols = set()  # 新增：用于存储需要高亮的列（用于闪烁效果）

    def paint(self, painter, option, index):

        painter.save()

        # 判断单元格是否被选中（同时在被选中的行和列中）
        is_selected_cell = (
            index.row() in self.selected_rows and index.column() in self.selected_cols
        )

        # 判断单元格是否只在被选中的行或列中（但不是同时）
        is_in_selected_row = index.row() in self.selected_rows
        is_in_selected_col = index.column() in self.selected_cols
        is_in_selected_row_or_col = (
            is_in_selected_row or is_in_selected_col
        ) and not is_selected_cell

        # 被选中的单元格本身：使用系统高亮颜色（和主界面变量列表一致），50%透明度
        if is_selected_cell:
            highlight_color = option.palette.highlight().color()
            # 设置50%透明度（alpha = 128）
            highlight_color.setAlpha(128)
            painter.fillRect(option.rect, highlight_color)
        # 被选中的单元格所在的行或列：使用浅蓝色，提高透明度
        elif is_in_selected_row_or_col:
            # 十字引导：10% 档（比选中格弱一档，不抢读数）
            painter.fillRect(
                option.rect, theme.tint_qcolor(theme.TINT_SOFT_ALPHA)
            )

        # 新增：高亮来自另一个视图的行
        if index.row() in self.highlighted_rows:
            painter.fillRect(
                option.rect, QColor(255, 200, 200, 64)
            )  # 淡红色高亮，更透明

        # 新增：高亮指定的列（用于闪烁）
        if index.column() in self.highlighted_cols:
            # 列闪烁：25% 档
            painter.fillRect(option.rect, theme.tint_qcolor())

        super().paint(painter, option, index)
        painter.restore()


class DataTableDialog(QMainWindow):
    """
    变量数值表对话框类
    以独立窗口形式显示完整的变量数值表
    支持数据查看、搜索、排序和导出功能
    使用单例模式确保只有一个表格窗口实例
    """

    _instance = None
    # 只是默认值：滚动位置一律走实例属性（类级写入会造成实例/类两套状态混用，
    # 见 closeEvent 里 DataTableDialog._saved_scroll_pos = None 清不掉实例属性）
    _saved_scroll_pos = None

    @classmethod
    def _acquire(cls, parent=None) -> DataTableDialog:
        """获取或创建单例窗口，同步归属主窗口、数据源一致性与当前几何。"""
        if not widget_alive(cls._instance):
            # 先清死指针再构造：防止 __init__ 抛异常时残留已销毁的实例
            cls._instance = None
            cls._instance = cls(parent)
        else:
            cls._instance._update_owner_from_widget(parent)

        dlg = cls._instance
        dlg._ensure_loader_consistent()
        if dlg.isVisible():
            dlg.save_geom()
        return dlg

    def _present(self) -> None:
        """按统一顺序恢复几何、解除最小化并置前激活。"""
        if not self.isVisible() and not self.isMinimized():
            self.load_geom()
        # 最小化窗口 show() 不会恢复（Qt 语义），必须 showNormal。否则入口
        # 再点只会把已最小化的窗口再 show 一次，用户找不到窗口。
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    @classmethod
    def popup(cls, var_name: str, data, parent=None):
        dlg = cls._acquire(parent)
        if dlg.has_column(var_name):
            # 变量已存在：在 tab 模式下切换到对应 tab
            if dlg._tab_mode:
                for state in dlg._group_tabs.values():
                    if var_name in state.df.columns and dlg._tab_widget:
                        dlg._tab_widget.setCurrentIndex(state.widget_index)
                        break
        else:
            dlg._saved_scroll_pos = (
                dlg.main_view.verticalScrollBar().value()
                if (dlg.main_view and not dlg._tab_mode)
                else None
            )
            dlg._add_variable_to_table(var_name, data)  # 使用内部函数

        dlg._present()

        # 闪烁
        dlg._later(100, lambda: dlg._blink_column(var_name, pulse=BLINK_PULSE))
        return dlg

    @classmethod
    def add_variables(cls, var_names, parent=None):
        """批量添加变量至变量数值表，复用拖拽逻辑"""
        if isinstance(var_names, str):
            candidates = [var_names]
        else:
            candidates = [name for name in (var_names or []) if isinstance(name, str)]

        normalized = []
        seen = set()
        for name in candidates:
            clean = name.strip()
            if not clean or clean in seen:
                continue
            normalized.append(clean)
            seen.add(clean)

        if not normalized:
            return

        dlg = cls._acquire(parent)
        # 先显示再处理拖入：内部提示框以可见窗口为父
        dlg._present()
        dlg._handle_dropped_variables(normalized)

    def _update_owner_from_widget(self, widget):
        window = None
        if isinstance(widget, QWidget):
            window = widget.window()
        self._owner_window_ref = weakref.ref(window) if window else None

    def _get_owner_window(self):
        if self._owner_window_ref:
            window = self._owner_window_ref()
            if window:
                return window
        active = QApplication.activeWindow()
        if active and isinstance(active, QMainWindow) and hasattr(active, "loader"):
            return active
        return None

    def _resolve_loader(self):
        owner = self._get_owner_window()
        if owner and hasattr(owner, "loader"):
            return owner.loader
        return None

    def __init__(self, parent=None):
        super().__init__(parent)
        # R-17④：Cluster C / B 协作类，weakref 持有本对话框
        self._context_actions = TableContextActions(self)
        self._frozen_controller = TableFrozenController(self)
        self._tab_controller = TableTabController(self)
        self.setWindowTitle("变量数值表")
        # 显式接管选中项绘制：Win11 原生样式会给每个选中单元格左缘画
        # 1px 强调色竖条（压在文字上）。设在对话框上，frozen_view /
        # main_view / tab 模式后续新建的 view 都继承同一条规则
        self.setStyleSheet(theme.table_selection_qss())
        self.scatter_plot_windows = []
        self._skip_close_confirmation = False
        self.frozen_columns = []
        self._owner_window_ref = None
        self._geometry_initialized = False
        self._geometry_memory = window_placement.WindowGeometryMemory.for_host_attr(
            self.parent,
            "data_table_geometry",
            require_attr=True,
            keep_maximized=True,
        )
        self._update_owner_from_widget(parent)

        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 创建主布局
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(5)
        splitter.setChildrenCollapsible(False)
        self.splitter = splitter
        # Initialize user-preferred left width
        self.user_left_width = (
            FROZEN_VIEW_WIDTH_DEFAULT  # Initial fixed width for frozen_view
        )

        # Connect splitterMoved to update user preference when handle is dragged
        self.splitter.splitterMoved.connect(self._update_user_left_width)

        self.frozen_view = QTableView(self)
        self.frozen_view.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        # self.frozen_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.frozen_view.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.frozen_view.verticalHeader().setVisible(True)
        self.frozen_view.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectItems
        )
        self.frozen_view.horizontalHeader().setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.frozen_view.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        # self.frozen_view.setStyleSheet("QTableView { background-color: rgba(245,245,245,128); }")
        self.frozen_view.horizontalHeader().customContextMenuRequested.connect(
            self._on_frozen_header_right_click
        )
        self.frozen_view.horizontalHeader().setSectionsMovable(True)
        self.frozen_view.horizontalHeader().setDragEnabled(True)
        self.frozen_view.horizontalHeader().setDragDropMode(
            QAbstractItemView.DragDropMode.InternalMove
        )
        self.frozen_view.horizontalHeader().setDragDropOverwriteMode(False)

        self.frozen_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.frozen_view.customContextMenuRequested.connect(
            self._show_table_context_menu
        )

        self.main_view = QTableView(self)
        self.main_view.setSortingEnabled(False)
        self.main_view.verticalHeader().setVisible(False)
        self.main_view.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectItems
        )
        self.main_view.horizontalHeader().setSectionsMovable(True)
        self.main_view.horizontalHeader().setDragEnabled(True)
        self.main_view.horizontalHeader().setDragDropMode(
            QAbstractItemView.DragDropMode.InternalMove
        )
        self.main_view.horizontalHeader().setDragDropOverwriteMode(False)

        self.main_view.horizontalHeader().setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.main_view.horizontalHeader().customContextMenuRequested.connect(
            self._on_main_header_right_click
        )
        self.main_view.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.main_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.main_view.customContextMenuRequested.connect(self._show_table_context_menu)

        fm = QFontMetrics(self.main_view.font())
        safe_height = int(fm.height() * 1.6)
        self.main_view.verticalHeader().setDefaultSectionSize(safe_height)
        self.frozen_view.verticalHeader().setDefaultSectionSize(safe_height)

        self.main_view.setWordWrap(False)
        self.frozen_view.setWordWrap(False)

        splitter.addWidget(self.frozen_view)
        splitter.addWidget(self.main_view)
        splitter.setSizes([self.user_left_width, 400])

        main_layout.addWidget(splitter)

        self._df = pd.DataFrame()
        self._df_lock = Lock()
        self.model = None
        self.units = {}

        font = self.main_view.horizontalHeader().font()
        font.setBold(True)
        self.main_view.horizontalHeader().setFont(font)
        self.frozen_view.horizontalHeader().setFont(font)

        self._syncing_vertical_scroll = False
        self._syncing_row_height = False
        self.main_view.verticalScrollBar().valueChanged.connect(
            self._on_main_vertical_scroll
        )
        self.frozen_view.verticalScrollBar().valueChanged.connect(
            self._on_frozen_vertical_scroll
        )
        self.main_view.verticalHeader().sectionResized.connect(self._sync_row_heights)
        self.frozen_view.verticalHeader().sectionResized.connect(self._sync_row_heights)
        self.main_view.horizontalHeader().setResizeContentsPrecision(
            1
        )  # 0: BalanceSpeedAndAccuracy, 試1 (Speed)
        self.frozen_view.horizontalHeader().setResizeContentsPrecision(1)

        self.delegate_frozen = CustomDelegate(self)
        self.delegate_main = CustomDelegate(self)
        self.delegate_frozen.highlighted_rows = set()
        self.delegate_main.highlighted_rows = set()
        self.frozen_view.setItemDelegate(self.delegate_frozen)
        self.main_view.setItemDelegate(self.delegate_main)

        # 添加当前焦点视图跟踪
        self.current_focused_view = None

        # 为两个视图安装焦点事件过滤器
        self.frozen_view.installEventFilter(self)
        self.main_view.installEventFilter(self)

        # 启用拖放功能
        self.setAcceptDrops(True)
        self.main_view.setAcceptDrops(True)
        self.frozen_view.setAcceptDrops(True)

        # 安装事件过滤器处理视图的拖放事件
        self.drop_filter = self.DropFilter(self)
        self.main_view.viewport().installEventFilter(self.drop_filter)
        self.frozen_view.viewport().installEventFilter(self.drop_filter)

        # ---- MDF tab 模式 UI（初始隐藏，首次添加 MDF 变量时激活）----
        self._tab_mode = False
        self._tab_widget: QTabWidget | None = None
        self._group_tabs: dict[int, _GroupTabState] = {}
        self._var_locator: QComboBox | None = None  # 已添加变量的定位下拉框
        self._tab_container_widget: QWidget | None = None
        self._current_time_anchor: float | None = None  # 当前可见首行时刻
        self._tab_sync_depth = 0  # 程序化滚动嵌套深度：>0 时抑制锚点回写
        self._prev_tab_index = -1  # 上一个当前 tab 的 widget 索引
        self._gen = 0  # 代际令牌：重置后作废在途 QTimer 回调
        self._tab_loader_key: tuple | None = None  # 建 tab 时的数据源标识
        self._table_vars_snapshot: list[str] = []  # 重载前的单表变量清单
        self._tab_vars_snapshot: dict[int, list[str]] = {}  # 重载前的 tab 变量清单
        self._setup_tab_mode_ui()

        self._init_initial_geometry()

    # 事件过滤器类处理拖放事件
    class DropFilter(QObject):
        def __init__(self, parent_dialog):
            super().__init__(parent_dialog)
            self.parent_dialog = parent_dialog

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.DragEnter:
                if event.mimeData().hasText():
                    event.acceptProposedAction()
                    return True
            elif event.type() == QEvent.Type.DragMove:
                if event.mimeData().hasText():
                    event.acceptProposedAction()
                    return True
            elif event.type() == QEvent.Type.Drop:
                if event.mimeData().hasText():
                    var_names = parse_var_names_from_mimedata(event.mimeData())
                    self.parent_dialog._handle_dropped_variables(var_names)
                    event.acceptProposedAction()
                    return True
            return super().eventFilter(obj, event)

    # ------------------------------------------------------------------
    # MDF tab 模式：UI 创建与切换
    # ------------------------------------------------------------------

    def _setup_tab_mode_ui(self):
        return self._tab_controller.setup_tab_mode_ui()

    @staticmethod
    def _loader_identity(loader):
        return TableTabController.loader_identity(loader)

    def _identity_indexes(self) -> tuple[dict, dict]:
        """(来源索引, 原始名索引) 快照，按数据源身份缓存。

        loader 侧已按实例缓存建表，这里再缓存一份是为了避免每次调用都整表
        拷贝；定位下拉每加一列就整体重建一次模型，不缓存会反复拷贝。
        换 loader 实例（重载）时自动失效。
        """
        loader = self._resolve_loader()
        cached = getattr(self, "_identity_index_cache", None)
        # 缓存键用 **loader 对象身份**：重载会换一个新 loader（路径与变量
        # 数可能完全一样），只按 (类型, 路径, 变量数) 判等会命中旧快照，
        # 把上一个文件的裸名/来源显示到新数据上。
        if cached is not None and cached[0] is loader:
            return cached[1], cached[2]
        source_index = load_source_index(loader)
        name_index = load_original_name_index(loader)
        self._identity_index_cache = (loader, source_index, name_index)
        return source_index, name_index

    def _ensure_loader_consistent(self):
        return self._tab_controller.ensure_loader_consistent()

    def has_table_content(self) -> bool:
        """表内是否有数据（单表或 tab 模式），作为 show/关闭判据的统一口径。

        旧判据只看 `_df.empty`：tab 模式下 `_df` 恒空，会把刚重建好的 tab
        窗口直接关掉（file_loader_manager）或误判弹窗内容已清空。
        """
        if self._group_tabs:
            # 空 group（cycles_nr=0）也会生成 tab，只判 dict 非空会把 0 行
            # 的空 tab 误判为“有内容”，重载后弹出一个空白窗口而非自动关闭
            return any(len(st.df) > 0 for st in self._group_tabs.values())
        return self._df is not None and not self._df.empty

    def _switch_to_tab_mode(self):
        return self._tab_controller.switch_to_tab_mode()


    def _focus_search(self):
        return self._tab_controller.focus_search()

    def _refresh_var_locator_items(self):
        return self._tab_controller.refresh_var_locator_items()

    def _on_var_locator_activated(self, index: int):
        return self._tab_controller.on_var_locator_activated(index)

    def _scroll_tab_to_column(self, tab_state, var_name: str, blink: bool = True):
        return self._tab_controller.scroll_tab_to_column(tab_state, var_name, blink=blink)

    def _blink_tab_column(self, tab_state, var_name: str, pulse: int = 800):
        return self._tab_controller.blink_tab_column(tab_state, var_name, pulse=pulse)

    def _group_state_by_widget_index(self, widget_index: int):
        return self._tab_controller.group_state_by_widget_index(widget_index)

    def _group_state_by_view(self, view):
        return self._tab_controller.group_state_by_view(view)

    def _bind_tab_scroll_sync(self, state):
        return self._tab_controller.bind_tab_scroll_sync(state)

    def _update_time_anchor(self, state, row: int):
        return self._tab_controller.update_time_anchor(state, row)

    def _on_tab_switched(self, index: int):
        return self._tab_controller.on_tab_switched(index)

    def locate_time(self, group_index: int, target_time: float, var_name: str | None = None) -> bool:
        return self._tab_controller.locate_time(group_index, target_time, var_name=var_name)

    def _reset_tab_mode(self):
        return self._tab_controller.reset_tab_mode()

    @staticmethod
    def _align_len(values, n):
        return TableTabController.align_len(values, n)

    @staticmethod
    def _row_header_width(n_rows: int, font):
        return TableTabController.row_header_width(n_rows, font)

    def _add_variable_to_tab(self, var_name: str, group_index: int, loader=None):
        return self._tab_controller.add_variable_to_tab(var_name, group_index, loader=loader)

    def _build_table_model(self, df: pd.DataFrame) -> PandasTableModel:
        """R-17④：模型构造唯一入口（守护 PandasTableModel monkeypatch）。"""
        return PandasTableModel(
            df,
            self.units,
            loader=self._resolve_loader(),
            name_index=self._identity_indexes()[1],
        )

    def _update_user_left_width(self, pos, index):
        return self._frozen_controller.update_user_left_width(pos, index)

    def _on_main_vertical_scroll(self, value: int):
        return self._frozen_controller.on_main_vertical_scroll(value)

    def _on_frozen_vertical_scroll(self, value: int):
        return self._frozen_controller.on_frozen_vertical_scroll(value)

    def _sync_vertical_scrollbars(self, target_scrollbar, value: int):
        return self._frozen_controller.sync_vertical_scrollbars(
            target_scrollbar, value
        )

    def _cancel_plot_drag_indicator(self):
        main_window = self._get_owner_window()
        if not main_window or not hasattr(main_window, 'layout_manager'):
            return
        container = getattr(main_window, "_active_drag_container", None)
        if container and getattr(container, "plot_widget", None):
            main_window.layout_manager._hide_drag_indicator_for_plot(container.plot_widget)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # On window resize, fix left width to user preference, stretch right
        total_width = sum(self.splitter.sizes())
        self.splitter.setSizes(
            [self.user_left_width, total_width - self.user_left_width]
        )

    # 拖放相关方法
    def dragEnterEvent(self, event):
        if event.mimeData().hasText():
            self._cancel_plot_drag_indicator()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasText():
            self._cancel_plot_drag_indicator()
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        self._cancel_plot_drag_indicator()
        var_names = parse_var_names_from_mimedata(event.mimeData())
        self._handle_dropped_variables(var_names)
        event.acceptProposedAction()

    def _blink_step_on(self, delegate, col_idx, view):
        # 步骤1: 高亮 (持续0.5s)
        delegate.highlighted_cols.add(col_idx)
        view.viewport().update()

    def _blink_step_off(self, delegate, col_idx, view):
        # 步骤2: 取消高亮 (持续0.5s)
        # discard 而非 remove：highlighted_cols 是 set，同一列在 pulse 窗口
        # 内被重复闪烁时第二次 add 被去重，但仍会排入等量的 off 回调，
        # 后到的 remove 会因元素已被删而抛 KeyError
        delegate.highlighted_cols.discard(col_idx)
        view.viewport().update()

    def _later(self, ms: int, fn) -> None:
        """排一个「窗口可能已先被销毁」的延迟回调。

        closeEvent 会真 `deleteLater()`：届时在途回调只剩 Python 包装器，摸任何
        Qt 方法都抛 RuntimeError（timer 回调里的异常不冒泡到调用方，只经
        excepthook 打 stderr，但会淹没日志且行为不可控）。统一先问存活。
        """

        def _cb():
            if not widget_alive(self):
                logger.debug("延迟回调跳过：DataTableDialog 已销毁")
                return
            fn()

        QTimer.singleShot(ms, _cb)

    def _blink_column(self, var_name, pulse: int = 800):
        if self._tab_mode:
            # tab 模式：在对应 tab 中闪烁
            for state in self._group_tabs.values():
                if var_name in state.df.columns:
                    self._blink_tab_column(state, var_name, pulse)
                    break
            return

        if self.has_column(var_name):
            # 启动闪烁动画：淡蓝色底色闪烁2次，频率1次/秒（每个周期1s：高亮0.5s + 正常0.5s）
            col_idx = self._df.columns.get_loc(var_name)  # 获取逻辑列索引
            if var_name in self.frozen_columns:
                delegate = self.delegate_frozen
                view = self.frozen_view
            else:
                delegate = self.delegate_main
                view = self.main_view

            # 步骤1: 高亮 (持续0.5s)
            self._blink_step_on(delegate, col_idx, view)

            def _off(d=delegate, c=col_idx, v=view):
                # pulse 窗口内对话框可能已随主窗口退出/关闭销毁（新 e2e
                # 用例实测复现）：这是动画的已知终点，静默收尾即可
                try:
                    self._blink_step_off(d, c, v)
                except RuntimeError:
                    logger.debug("闪烁 off 回调跳过：视图已销毁", exc_info=True)

            QTimer.singleShot(pulse, _off)
        return

    # 内部函数：处理拖放的多个变量
    def _handle_dropped_variables(self, var_names: list[str]):
        """
        处理拖放的多个变量，添加到非冻结区

        支持单个或多个变量同时拖入
        对于多个变量，批量添加并显示结果

        Args:
            var_names: 要添加的变量名称列表
        """
        if not var_names:
            return

        self._ensure_loader_consistent()
        if len(var_names) == 1:
            # 单个变量：使用原有逻辑
            self._handle_dropped_variable(var_names[0])
            return

        # 多个变量：批量处理
        loader = self._resolve_loader()
        if loader is None:
            QMessageBox.warning(self, "错误", "没有加载数据")
            return

        existing_vars = []
        invalid_vars = []
        added_vars = []

        # 保存当前的垂直滚动位置
        self._saved_scroll_pos = (
            self.main_view.verticalScrollBar().value() if self.main_view else None
        )

        for var_name in var_names:
            # 检查变量是否已存在
            if self.has_column(var_name):
                existing_vars.append(var_name)
                continue

            # 检查变量是否在数据中存在
            is_lazy = is_lazy_loader(loader)
            if not is_lazy and (loader.df is None or var_name not in loader.df.columns):
                invalid_vars.append(var_name)
                continue

            try:
                if is_lazy:
                    series = loader.get_series(var_name)
                else:
                    series = loader.df[var_name]
                self._add_variable_to_table(var_name, series)
                added_vars.append(var_name)
            except Exception as e:
                invalid_vars.append(f"{var_name} (错误: {str(e)})")

        # 显示结果消息（只在有问题时提示）
        msg_parts = []
        if added_vars:
            # 滚动到最后添加的变量
            last_var = added_vars[-1]
            self._later(100, lambda: self.scroll_to_column(last_var))
            self._later(
                100, lambda: self._blink_column(last_var, pulse=BLINK_PULSE)
            )

        # 只在有错误或已存在变量时显示提示
        if existing_vars or invalid_vars:
            if added_vars:
                msg_parts.append(f"成功添加 {len(added_vars)} 个变量")

            if existing_vars:
                msg_parts.append(f"已存在 {len(existing_vars)} 个变量")

            if invalid_vars:
                msg_parts.append(
                    f"无效变量: {', '.join(invalid_vars[:5])}"
                )  # 最多显示5个
                if len(invalid_vars) > 5:
                    msg_parts.append(f"等共 {len(invalid_vars)} 个")

            if invalid_vars:
                QMessageBox.warning(self, "批量添加结果", "\n".join(msg_parts))
            else:
                QMessageBox.information(self, "批量添加结果", "\n".join(msg_parts))

    # 内部函数：处理拖放的变量
    def _handle_dropped_variable(self, var_name: str):
        """
        处理拖放的变量，添加到非冻结区

        处理从变量列表拖拽到表格的变量
        检查变量是否已存在，如果存在则高亮显示，否则添加到表格

        Args:
            var_name: 要添加的变量名称
        """
        self._ensure_loader_consistent()
        # 检查变量是否已存在
        if self.has_column(var_name):
            self.scroll_to_column(var_name)
            self._blink_column(var_name, pulse=BLINK_PULSE)
            return

        # 获取主窗口loader
        loader = self._resolve_loader()

        if loader is None:
            QMessageBox.warning(self, "错误", "没有加载数据")
            return

        is_lazy = is_lazy_loader(loader)
        if is_lazy:
            try:
                series = loader.get_series(var_name)
            except KeyError:
                QMessageBox.warning(self, "错误", f"变量 '{var_name}' 不存在")
                return
        elif loader.df is None or var_name not in loader.df.columns:
            QMessageBox.warning(self, "错误", f"变量 '{var_name}' 不存在")
            return
        else:
            series = loader.df[var_name]

        # 保存当前的垂直滚动位置，避免添加变量后列表位置变化
        self._saved_scroll_pos = (
            self.main_view.verticalScrollBar().value() if self.main_view else None
        )

        self._add_variable_to_table(var_name, series)

        # 滚动到新添加的列
        self._later(100, lambda: self.scroll_to_column(var_name))
        self._later(100, lambda: self._blink_column(var_name, pulse=BLINK_PULSE))

    # 内部函数：添加变量到表格
    def _add_variable_to_table(self, var_name: str, data: pd.Series):
        """
        内部函数：将变量添加到表格

        MDF 数据自动切换到 tab 模式，按 channel group 分 tab 展示。
        CSV/Excel 数据保持原有单表行为。

        Args:
            var_name: 变量名称
            data: 变量数据序列
        """
        loader = self._resolve_loader()
        is_mdf = is_grouped_loader(loader)

        if is_mdf:
            # MDF 数据：切换到 tab 模式并按 group 添加（数据获取在
            # _add_variable_to_tab 内部完成，不消费 data 参数）
            try:
                group_index = loader.get_var_group_index(var_name)
            except KeyError:
                logger.warning("MDF 变量 '%s' 无法获取 group 信息", var_name)
                return

            self._add_variable_to_tab(var_name, group_index)
            return

        # ---- 非 MDF 数据：原有单表逻辑 ----
        data = data.reset_index(drop=True)
        # 必须先按新列长度扩容再赋列：`df[col] = series` 是按现有索引对齐的，
        # 长于当前表的 series 会被就地截断，随后的 reindex 只会把尾部补成 NaN
        if len(self._df) < len(data):
            self._df = self._df.reindex(range(len(data)))
        self._df[var_name] = data

        if loader:
            self.units = loader.units

        self.model = self._build_table_model(self._df)
        self.main_view.setModel(self.model)
        self.frozen_view.setModel(self.model)
        self._connect_signals()
        self._update_views()
        if self._saved_scroll_pos is not None:
            # 消费即复位：值捕获进默认参数（回调延后到下一个事件循环，届时
            # 属性若被别的调用方改写就会恢复错位置），不把陈旧值留给下一个调用方
            pos = self._saved_scroll_pos
            self._saved_scroll_pos = None
            self._later(
                0,
                lambda p=pos: self.main_view.verticalScrollBar().setValue(p),
            )

    def eventFilter(self, obj, event):
        # 处理焦点变化事件
        if event.type() == QEvent.Type.FocusIn:
            if obj in [self.frozen_view, self.main_view]:
                self.current_focused_view = obj
                self._update_highlights_on_focus_change()

        return super().eventFilter(obj, event)

    def _update_highlights_on_focus_change(self):
        return self._frozen_controller.update_highlights_on_focus_change()

    def _update_highlights_frozen(self, _selected, _deselected):
        return self._frozen_controller.update_highlights_frozen(
            _selected, _deselected
        )

    def _update_highlights_main(self, _selected, _deselected):
        return self._frozen_controller.update_highlights_main(
            _selected, _deselected
        )

    def focusInEvent(self, event):
        # 当对话框获得焦点时，更新高亮
        super().focusInEvent(event)
        self._update_highlights_on_focus_change()

    def focusOutEvent(self, event):
        # 当对话框失去焦点时，清除所有高亮
        super().focusOutEvent(event)
        self.current_focused_view = None
        self._update_highlights_on_focus_change()

    def _show_table_context_menu(self, pos):
        return self._context_actions.show_table_context_menu(
            pos, sender=self.sender(), menu_cls=QMenu
        )

    def _analyze_selection(self, view):
        return self._context_actions.analyze_selection(view)

    def _build_plot_menu(self, menu, analysis):
        return self._context_actions.build_plot_menu(menu, analysis)

    def _build_copy_menu(self, menu, analysis, scatter_added, *, view=None):
        return self._context_actions.build_copy_menu(
            menu, analysis, scatter_added, view=view
        )

    def _plot_xy_scatter(
        self,
        x_col_idx,
        y_col_idx,
        rows=None,
        start_row=None,
        num_rows=None,
        df=None,
        model=None,
    ):
        return self._context_actions.plot_xy_scatter(
            x_col_idx,
            y_col_idx,
            rows=rows,
            start_row=start_row,
            num_rows=num_rows,
            df=df,
            model=model,
        )

    @staticmethod
    def _rows_to_tsv_lines(sub: pd.DataFrame) -> list[str]:
        return TableContextActions.rows_to_tsv_lines(sub)

    def _copy_selected_to_clipboard(
        self, ordered_cols: list[int], rows_order: list[int], df=None
    ):
        return self._context_actions.copy_selected_to_clipboard(
            ordered_cols, rows_order, df
        )

    def _copy_all_to_clipboard(self, df=None, *, view=None):
        return self._context_actions.copy_all_to_clipboard(df, view=view)

    def _connect_signals(self):
        return self._frozen_controller.connect_signals()

    def _init_initial_geometry(self) -> None:
        """首次定位唯一入口：恢复有效快照，否则居中父窗口所在屏幕。"""
        if self._geometry_initialized:
            return
        parent = self.parent()
        if self._geometry_memory.restore(self):
            self._geometry_initialized = True
            return
        self.resize(600, 400)
        window_placement.center_window_on_parent(self, parent)
        self._geometry_initialized = True

    def save_geom(self):
        """
        保存窗口几何信息

        将当前窗口的位置和大小保存到父窗口的几何信息中
        用于下次打开时恢复窗口状态
        """
        # 最小化时 saveGeometry 会把 WindowMinimized 一并存盘，下次打开
        # 直接以最小化出现（等于丢窗）；最大化属于用户偏好，不排除。
        self._geometry_memory.save(self)

    def load_geom(self):
        """
        加载窗口几何信息

        从父窗口的几何信息中恢复窗口的位置和大小
        提供用户界面状态的持久化

        仅对当前不可见的窗口生效：restoreGeometry 对已显示窗口不是幂等操作
        （offscreen 实测连续 restore 会把 frame margin 反复计入、窗口逐次内缩
        漂移；真实 WM 下也会按保存时的 frame 偏移重摆位置），而窗口开着时
        当前几何就是最新状态，本就不需要恢复。否则双击/添加新变量走 popup
        的 load_geom 会把手动调好的位置大小重置回旧快照，用户视角是"跳回默认"。
        另：closeEvent 先 save 后 hide，存的是关闭前正确值，hide 之后不在
        此路径，不受本守卫影响。

        __init__ 已完成首次定位（_init_initial_geometry）时不再恢复，
        避免构造 + popup 双重 restoreGeometry 造成 frame 偏移漂移。
        """
        if self.isVisible():
            return
        if self._geometry_initialized:
            # 隐藏复用期间可能拔掉副屏：只校验当前屏幕有效性，不重复 restoreGeometry。
            window_placement.ensure_window_on_screen(self, self.parent())
            return
        self._init_initial_geometry()

    def clear_all_columns(self):
        """重载数据时：先快照当前变量清单，再清空表格数据与 tab 状态。

        快照必须先于清空：file_loader_manager 在调 update_data 前会经本
        方法清掉 _df，若不留清单，update_data 无从得知该用新数据重建哪些
        变量（旧版因此在全路径上提前 return，tab 数据原样残留界面）。
        """
        self._table_vars_snapshot = self.get_column_names()
        self._tab_vars_snapshot = {
            gi: [c for c in st.df.columns if c != "time"]
            for gi, st in self._group_tabs.items()
        }
        if self._group_tabs or self._tab_mode:
            self._reset_tab_mode()
        if hasattr(self, "_df") and self._df is not None and not self._df.empty:
            self._df = pd.DataFrame()
        if hasattr(self, "model"):
            self.model = None

    def closeEvent(self, event):
        for win in self.scatter_plot_windows[:]:
            try:
                # 尝试访问窗口属性来检查是否有效
                if hasattr(win, "isVisible"):
                    win.close()
            except RuntimeError:
                # 窗口已经被删除，跳过
                pass
        if not self._skip_close_confirmation and self._count_table_vars() >= 4:
            reply = QMessageBox.question(
                self,
                "确认关闭",
                "是否清除所有列表，并关闭变量数值表窗口？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            # if user did not confirm to close the window
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        self.set_skip_close_confirmation(False)

        self.scatter_plot_windows.clear()

        # 其他清理代码保持不变...
        self._reset_tab_mode()
        self._table_vars_snapshot = []
        self._tab_vars_snapshot = {}
        self.save_geom()
        self._df = pd.DataFrame()
        self.main_view.setModel(None)
        self.frozen_view.setModel(None)
        # 必须经类名赋值：旧写法 self._instance = None 只创建了遮蔽类属性的
        # 实例属性，DataTableDialog._instance 永远指着已关闭窗口，导致单例
        # 泄漏且下次 popup 复用陈旧窗口（跨文件数据串显）。
        DataTableDialog._instance = None
        self.frozen_columns = []
        self.hide()
        # 只 hide 不销毁 = C++ 骨架（2×QTableView + tab widget + delegates）
        # 一直挂在主窗口上，反复开关线性泄漏。实例已由类名从单例摘除，
        # 在途延迟回调统一走 _later() 的存活判定收尾。
        self.deleteLater()
        event.accept()

    def set_skip_close_confirmation(self, status: bool):
        self._skip_close_confirmation = status

    def _count_table_vars(self) -> int:
        """表内变量数（tab 模式不含 time 列），用于关闭确认门槛。"""
        return len(self.get_column_names())

    def has_column(self, var_name: str) -> bool:
        # 判据用 `_tab_mode or _group_tabs` 而非只看 _tab_mode：重置中间态
        # 或两者不一致时，只看 _tab_mode 会去查空的 _df 导致误判“变量不存在”
        if self._tab_mode or self._group_tabs:
            return any(
                var_name in state.df.columns
                for state in self._group_tabs.values()
            )
        return var_name in self._df.columns

    def remap_variables(self, mapping: dict[str, str]) -> None:
        """R4 换数据：在 ``update_data`` 前改写待重建变量清单（旁路同步）。

        只改快照不动当前 ``_df``：调用时旧数据已被 ``clear_all_columns``
        清空，真正的表体会由 ``update_data`` 按新名重建。
        """
        if not mapping:
            return
        self._table_vars_snapshot = [
            mapping.get(name, name) for name in self._table_vars_snapshot
        ]
        self._tab_vars_snapshot = {
            gi: [mapping.get(name, name) for name in names]
            for gi, names in self._tab_vars_snapshot.items()
        }

    def remap_columns(self, mapping: dict[str, str]) -> None:
        """R8 二次应用：就地改写已重建表格的列名与聚合快照。"""
        if not mapping:
            return
        if self._tab_mode or self._group_tabs:
            for state in self._group_tabs.values():
                if state.df is not None and len(state.df.columns):
                    state.df = state.df.rename(columns=mapping)
                state.model = self._build_table_model(state.df)
                state.view.setModel(state.model)
            self._refresh_var_locator_items()
            return
        if self._df is not None and len(self._df.columns):
            self._df = self._df.rename(columns=mapping)
        self.frozen_columns = [
            mapping.get(name, name) for name in self.frozen_columns
        ]
        if self.model is not None:
            self.model = self._build_table_model(self._df)
            self.main_view.setModel(self.model)
            self.frozen_view.setModel(self.model)
            self._connect_signals()
            self._update_views()

    def get_column_names(self) -> list[str]:
        """返回表内全部变量名（公开接口）；tab 模式聚合各 tab 并排除 time 列。"""
        if self._tab_mode or self._group_tabs:
            # dict.fromkeys 去重：保序且 O(n)；`c not in names` 列表查重是 O(n²)
            return list(
                dict.fromkeys(
                    c
                    for state in self._group_tabs.values()
                    for c in state.df.columns
                    if c != "time"
                )
            )
        return self._df.columns.tolist()

    def add_series(self, var_name: str, data: pd.Series):
        self._add_variable_to_table(var_name, data)

    def _update_views(self):
        return self._frozen_controller.update_views()

    def _get_full_visual_order(self):
        return self._frozen_controller.get_full_visual_order()

    def _restore_visual_order_after_model_change(
        self, old_visual_order, new_logical_order
    ):
        return self._frozen_controller.restore_visual_order_after_model_change(
            old_visual_order, new_logical_order
        )

    def _rebuild_frozen_column_order(self, full_visual_order: list[str]) -> list[str]:
        return self._frozen_controller.rebuild_frozen_column_order(
            full_visual_order
        )

    def freeze_column(self, logical_col):
        return self._frozen_controller.freeze_column(logical_col)

    def unfreeze_column(self, logical_col):
        return self._frozen_controller.unfreeze_column(logical_col)

    def _sync_row_heights(self, logicalIndex, oldSize, newSize):
        return self._frozen_controller.sync_row_heights(
            logicalIndex, oldSize, newSize, sender=self.sender()
        )

    def _on_frozen_header_right_click(self, pos):
        return self._context_actions.on_frozen_header_right_click(
            pos, menu_cls=QMenu
        )

    def _on_main_header_right_click(self, pos):
        return self._context_actions.on_main_header_right_click(
            pos, menu_cls=QMenu
        )

    def _on_header_right_click(self, pos, view):
        return self._context_actions.on_header_right_click(
            pos, view, menu_cls=QMenu
        )

    def _column_index_of(self, var_name: str) -> int | None:
        return self._frozen_controller.column_index_of(var_name)

    def _remove_tab_column(self, state, var_name: str):
        return self._tab_controller.remove_tab_column(state, var_name)

    def _remove_tab(self, state):
        return self._tab_controller.remove_tab(state)

    # ---------- tab 标签右键菜单：页级操作 ----------

    def _tab_var_count(self, state) -> int:
        return self._tab_controller.tab_var_count(state)

    def _group_tab_label(self, state) -> str:
        return self._tab_controller.group_tab_label(state)

    def _pending_group_var_count(self, state) -> int:
        return self._tab_controller.pending_group_var_count(state)

    @staticmethod
    def _fmt_mem(mb: float) -> str:
        return TableTabController.fmt_mem(mb)

    def _restore_foreground(self):
        """关掉本窗口自己的模态框后，把表格重新拉回前台。

        依据是用户反馈的对比现象：弹过框的批量添加会把变量数值表丢到主窗口
        后面，不弹框的小批量不会——转交发生在 app-modal 框关闭那一刻，Qt 接下来
        选的窗口不一定是本对话框。仓内同一现象早有先例：file_loader_manager 在弹完
        错误框的 finally 里 raise_ + activateWindow，本文件 show() 之后也三处这么写。

        raise_ 管窗口叠序，activateWindow 管键盘焦点，缺一不可。真实归属只能在桌面
        会话里观察：offscreen 测试和后台启动的进程里 activeWindow() 恒为 None，所以
        单测只钉“该调的分支调了、不该调的没调”，不假装能验证叠序本身。
        """
        self.raise_()
        self.activateWindow()

    def _on_tab_bar_right_click(self, pos):
        return self._tab_controller.on_tab_bar_right_click(pos, menu_cls=QMenu)

    def _add_group_remaining_variables(self, state):
        return self._tab_controller.add_group_remaining_variables(
            state,
            progress_cls=QProgressDialog,
            progress_cols=_BULK_ADD_PROGRESS_COLS,
            max_cols=_BULK_ADD_MAX_COLS,
            max_est_mb=_BULK_ADD_MAX_EST_MB,
        )

    def _close_tabs(self, group_indexes):
        return self._tab_controller.close_tabs(group_indexes)

    def _clear_all_columns(self):
        reply = QMessageBox.question(
            self,
            "确认",
            "是否清空所有列？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if self._tab_mode or self._group_tabs:
            # tab 模式没有 self.model/_df（单表模型为 None），原写法直接
            # AttributeError；整体重置并清掉重建快照，否则下次重载会把用户
            # 刚刚清空的列“复活”
            self._reset_tab_mode()
            self._df = pd.DataFrame()
            self._table_vars_snapshot = []
            self._tab_vars_snapshot = {}
            return
        if self.model is None:
            return
        # 清空所有列
        while self.model.columnCount() > 0:
            self.model.removeColumns(0, 1)
        self._df = pd.DataFrame()
        self.frozen_columns = []
        self._update_views()

    def scroll_to_column(self, var_name: str):
        return self._frozen_controller.scroll_to_column(var_name)

    def _remove_column(self, logical_col):
        return self._frozen_controller.remove_column(logical_col)

    def update_data(self, loader):
        """主窗口加载/重载新数据后，用新 loader 重建本对话框内容。

        重建依据是 clear_all_columns 留下的变量清单快照（旧版以 `_df` 为
        唯一真相，而 `_df` 在本方法前已被清掉 → 全路径提前 return，成为
        死代码，tab 模式状态残留界面）。

        - 新数据 MDF：逐变量先按名反查 group、再经 _add_variable_to_tab 重建
          tab（内部自动切 tab 模式；旧 group 索引在新文件里语义可能不同，
          不可沿用）
        - 新数据 CSV/Excel：单表逐列重建
        新数据中不存在的列计入 removed 并提示。

        Args:
            loader: 数据加载器实例
        """
        if loader is None:
            return
        old_flat = self._table_vars_snapshot or self.get_column_names()
        old_by_group = self._tab_vars_snapshot or {}
        self._table_vars_snapshot = []
        self._tab_vars_snapshot = {}

        if self._tab_mode or self._group_tabs:
            self._reset_tab_mode()

        is_mdf = is_grouped_loader(loader)
        removed: list[str] = []

        if is_mdf:
            # 单位表跟着新文件走：_switch_to_tab_mode 只在首次进 tab 模式时
            # 抓 units，此处不刷新的话重建出的列会沿用旧文件的单位
            self.units = getattr(loader, "units", {}) or {}
            # 一律按名反查 group：快照里的 gi 属于旧文件，新文件里同一序号
            # 可能指向另一个 channel group（换设备/换工步很常见），沿用会
            # 把变量对齐到错误时间轴。合并两个来源后按新 group 排序，
            # 保证 tab 创建顺序仍按 group 递增
            rebuild_vars = [*old_flat]
            seen = set(rebuild_vars)
            for cols in old_by_group.values():
                for col in cols:
                    if col not in seen:
                        seen.add(col)
                        rebuild_vars.append(col)
            keyed: list[tuple[int, str]] = []
            for col in rebuild_vars:
                try:
                    keyed.append((loader.get_var_group_index(col), col))
                except KeyError:
                    removed.append(col)
            for gi, col in sorted(keyed):
                if self._add_variable_to_tab(col, gi, loader=loader) is None:
                    removed.append(col)
        else:
            is_lazy = is_lazy_loader(loader)
            new_df = pd.DataFrame()
            for col in old_flat:
                if is_lazy:
                    try:
                        new_df[col] = loader.get_series(col).reset_index(drop=True)
                    except KeyError:
                        removed.append(col)
                elif loader.df is not None and col in loader.df.columns:
                    new_df[col] = loader.df[col]
                else:
                    removed.append(col)
            self._df = new_df
            self.units = loader.units
            if not self._df.empty:
                self.model = self._build_table_model(self._df)
                self.main_view.setModel(self.model)
                self.frozen_view.setModel(self.model)
                self._connect_signals()
            self.frozen_columns = [
                c for c in self.frozen_columns if c in self._df.columns
            ]
            if self.model is not None:
                self._update_views()

        self._tab_loader_key = self._loader_identity(loader)
        self._refresh_var_locator_items()

        if removed:
            shown = ", ".join(removed[:10]) + (" …" if len(removed) > 10 else "")
            QMessageBox.information(self, "更新通知", f"以下变量已从数据中移除：{shown}")

        if not self.has_table_content():
            # 表已空：直接关闭，不弹确认框
            self.set_skip_close_confirmation(True)
            self.close()
