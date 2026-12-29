from __future__ import annotations
import sys
import os
import time
from collections import OrderedDict

from src.utils.platform_setup import setup_platform

ico_path = setup_platform()

from src.core.config import (  # noqa: E402
    DEFAULT_CURVE_COLOR,
    PLOT_ROW_MAX_DEFAULT, PLOT_COL_MAX_DEFAULT,
    PLOT_ROW_CURRENT_DEFAULT, PLOT_COL_CURRENT_DEFAULT,
    RATIO_RESET_PLOTS,
    VAR_PANE_RAIL_WIDTH,
    widget_alive,
)
from src.core.settings import AppSettings  # noqa: E402
from src.core.undo_stack import DEFAULT_UNDO_LIMIT, UndoStack  # noqa: E402
from src.ui import theme  # noqa: E402
from src.ui.drop_overlay import DropOverlay  # noqa: E402
from src.ui.undo_commands import focus_in_text_editor  # noqa: E402
from src.ui.variable_list import MyTableWidget  # noqa: E402
from src.ui.variable_list import selection_summary  # noqa: E402
from src.ui.widgets.source_filter_popup import (  # noqa: E402
    SourceFilterPopup,
    SourceFilterState,
    source_counts,
)
from src.core.logger import LogManager, get_logger  # noqa: E402
from src.ui.widgets.plot_container import PlotContainerWidget  # noqa: E402
from src.ui.widgets.plot_page import PlotPage  # noqa: E402
from src.ui.widgets.plot_tabs import (  # noqa: E402
    LAST_PAGE_CLOSE_HINT,
    MAX_PAGES,
    PlotTabsWidget,
    _SHELF_CAPSULE_ENTRY,
)
from src.ui.widgets.status_drawer import CanDbDrawer  # noqa: E402
from src.ui.widgets.var_pane_rail import RailSplitter, VarPaneRail  # noqa: E402
from src.ui.widgets.ribbon_button import RibbonButton, SoftBarButton  # noqa: E402
from src.ui import action_receipts  # noqa: E402

from PySide6.QtCore import (  # noqa: E402
    QEvent,
    QEventLoop,
    QObject,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QAction,
    QShortcut,
    QKeySequence,
)
from PySide6.QtWidgets import (  # noqa: E402
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QPushButton, QLabel, QLineEdit, QInputDialog,
    QMessageBox, QMenu, QStatusBar, QFrame, QStackedLayout,
    QSizePolicy, QStyle, QStyleOptionFocusRect, QToolButton,
)

SCREEN_WIDTH_MARGIN = 0.3
SCREEN_HEIGHT_MARGIN = 0.3
# 播报文本最多占用的窗口宽度比例，超出按 … 截断（完整内容同时进日志）
STATUS_MESSAGE_WIDTH_RATIO = 0.6
# 右区消息停留时长：错误常驻（挡住后续播报直到被新消息替换），其余按时回收
STATUS_MESSAGE_TIMEOUT_MS = {"info": 5000, "warn": 8000}
# CAN 段宽度收纳判据里的固定开销：offscreen 实测全可见状态下「段宽之和 ↔
# 状态栏宽」的差为 67 px（两端留白 8 + 至多三条段间竖线 9 + 项间 6px 间隙
# 36 + 栏内边距 14），留到 80 给平台样式差（Windows/Fusion 的间隙口径）。
# 段与消息的 sizeHint 单独累加，这个常量只兜住不逐个量的那几样，宁可略大
# （早一点收纳）不漏算（收纳迟了 CAN 文字会被硬裁且无省略号）。
CAN_SEGMENT_RESERVE = 80

#: 垫片 C1：无页时的共享空列表。可读、不抛异常、不分配。
EMPTY_PLOT_WIDGETS: list[PlotContainerWidget] = []

#: 拖拽悬停自动探出暂存区（D-A4）：默认关，真机验过才允许打开
_SHELF_AUTO_PEEK = False

#: 左栏窄于该宽度时「多开」收成纯图标（30px），避免文字被裁。
#:
#: 阈值来历（实测校准）：标题行可用宽 = 左栏宽 − 10（VBox 左右 margin 各 5）；
#: 满宽需求 = 标签 51 + 间距 4×2 + 多开 71 + ? 28 + « 28 = 186
#: → 左栏 ≥ 196 时三枚可满宽；低于此直接切 compact，不允许中间态。
#: 阈值取 196（而非 190）：实测 190 会留下 1px 中间态（左栏正好 190 时
#: 「多开」被挤到 67、文字被裁）；196 起所有宽度都只有「满宽 71」或
#: 「compact 30」两种形态，零裁切。
LEFT_HEADER_COMPACT_WIDTH = 196


class _ElideStatusBar(QStatusBar):
    """状态栏不参与窗口最小宽度。

    QLabel 的 minimumSizeHint 等于整行文本宽度，播报与段文案长度不可控；
    若按默认行为，长文案会把 QMainWindow 的最小宽度顶起来，窗口在贴边宽度
    下会被突然拉宽。这里只裁掉宽度维度的最小值，高度维度保持原样，
    文本改由 MainWindow._status_elided 按可用宽度截断。
    """

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint


class _VarCollapseChip(SoftBarButton):
    """左栏标题行 «：与 rail » 同族的矢量双 chevron；展开黑、折叠蓝。

    颜色随态契约沿用旧 _TitleCollapseChip：展开＝正文黑（不抢注意力），
    折叠＝品牌蓝（与 rail » 同族）。« 只在展开态可见，折叠态的蓝是状态语义
    而非可见色。

    壳改为与右侧顶栏同一个描边壳变体（RibbonButton bar 变体）：
    原生 mac 大按钮（32px 高）会让整行撑到 44px，与右侧 32px 顶栏错位。
    """

    def __init__(self, parent=None):
        # 显式构造：SoftBarButton 的首参是 text，父对象必须走 keyword，
        # 否则 parent 会被当成 text 传进去。
        super().__init__(
            # 构造器里的 tooltip 只是占位短文案；创建处必须在构造后
            # setToolTip 覆盖，否则 test_var_pane_rail.py:422-423 的
            # Ctrl+B / Ctrl+O 断言会红。
            "",
            "collapse",
            "折叠变量区 (Ctrl+B)",
            width=VAR_PANE_RAIL_WIDTH,
            fixed=True,
            parent=parent,
        )

    def _glyph_color(self):
        if not self.isEnabled():
            return QColor(theme.TEXT_MUTED)
        collapsed = getattr(self.window(), "_var_pane_collapsed", False)
        return QColor(theme.ACCENT if collapsed else theme.TEXT_PRIMARY)


class _FunnelChip(QToolButton):
    """单位行筛选入口：矢量漏斗＋常驻壳（白底 + 细边框）。

    不走 ``ChromeButton`` 的原生壳：28×23 落在 Mini 档，QMacStyle 的
    ``CE_PushButtonBevel`` 在这个尺寸下画不全（右/下有残线、左/上无边框），
    观感是"坏掉的方框"。这里自绘壳，沿用应用的 chip 描边语言：rest 为
    白底 + 细边框（与同行的单位输入框同款控件感），只画 glyph 会被当成
    装饰图标而忽略；hover 浅灰底、激活态浅蓝底 + 品牌蓝边。颜色只作状态
    提示，不引入第二套视觉语言。纯图标入口，语义依赖 tooltip 与
    accessibleName。
    """

    _COLOR_HOVER = "#1F2329"
    _COLOR_DISABLED = "#B5B5B5"
    #: 常驻壳（C2）：白底 + 细边框，与旁边输入框同款控件感；
    #: 只画 glyph 时会被当成装饰图标而忽略。
    _BG_REST = QColor(theme.BG)
    _BD_REST = QColor(theme.CHIP_OFF_BD)
    _BG_HOVER = QColor("#F5F6F8")
    _BD_HOVER = QColor("#C9CED6")
    _BG_ACTIVE = QColor(theme.TINT_SOFT)
    _BD_ACTIVE = QColor(theme.ACCENT)
    _BG_RADIUS = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self._active = False
        self.setToolTip("筛选变量（设备 / ECU）")
        self.setAccessibleName("筛选")
        self.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        # 纯图标入口需要键盘可达（焦点环见 paintEvent）
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active != self._active:
            self._active = active
            self.update()

    def is_active(self) -> bool:
        return self._active

    def _glyph_color(self) -> QColor:
        if not self.isEnabled():
            return QColor(self._COLOR_DISABLED)
        if self._active:
            return QColor(theme.ACCENT)
        return QColor(
            self._COLOR_HOVER if self.underMouse() else theme.TEXT_PRIMARY
        )

    def _draw_glyph(self, painter, color):
        center = QPointF(self.rect().center())
        pen = QPen(color, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        # 12×10.4：比初版（10.4×9）略放大，在小按钮里更饱满
        path = QPainterPath(center + QPointF(-6.0, -5.3))
        path.lineTo(center + QPointF(6.0, -5.3))
        path.lineTo(center + QPointF(1.8, 0.2))
        path.lineTo(center + QPointF(1.8, 5.1))
        path.lineTo(center + QPointF(-1.8, 3.7))
        path.lineTo(center + QPointF(-1.8, 0.2))
        path.closeSubpath()
        painter.drawPath(path)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._active:
            fill, border = self._BG_ACTIVE, self._BD_ACTIVE
        elif self.isEnabled() and (self.underMouse() or self.isDown()):
            fill, border = self._BG_HOVER, self._BD_HOVER
        else:
            fill, border = self._BG_REST, self._BD_REST
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(rect, self._BG_RADIUS, self._BG_RADIUS)
        self._draw_glyph(painter, self._glyph_color())
        if self.hasFocus():
            focus_opt = QStyleOptionFocusRect()
            focus_opt.initFrom(self)
            focus_opt.rect = rect.toRect()
            self.style().drawPrimitive(
                QStyle.PrimitiveElement.PE_FrameFocusRect,
                focus_opt,
                painter,
                self,
            )
        painter.end()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().leaveEvent(event)
        self.update()


class _ElidedLabel(QLabel):
    """单行省略标签：完整文本只进 tooltip，不把宽度反馈给左栏布局。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full_text = ""
        self.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)

    @property
    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = text or ""
        self._apply_elide()
        self.setToolTip(self._full_text if len(self._full_text) > 36 else "")

    def resizeEvent(self, event):  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        available = max(0, self.width() - 4)
        super().setText(
            self.fontMetrics().elidedText(
                self._full_text, Qt.TextElideMode.ElideRight, available
            )
        )


class _StatusSegment(QLabel):
    """状态栏上的可点击段：整块 hover 底色 + 手型光标，点击发 clicked 信号。

    照 VS Code 状态栏的 item cell：色块占满整行高、文字两侧留内边距，hover 换
    底色而不是加下划线。下划线只有 1 px，实测 hover 前后仅 436 个像素不同
    （作者据此判定"看不出能点"）；整块底色既是反馈，也顺带把命中区从"必须点
    到字"扩成整个格子。

    底色走 ``palette(Highlight)`` 而不是样式表：状态栏坐在系统窗口条上，写死
    浅色会在深色模式里发刺；本仓样式表等 P2-6 统一 token 化，这里不新增色块。

    格子高 = 文字高（实测 17 / 状态栏 22）：VS Code 那种"占满整条"做不到 ——
    ``QStatusBar`` 给每个 item 带对齐标志地塞进布局，纵向 Expanding 实测无效，
    硬撑会把整条状态栏顶高，影响所有平台。
    """

    clicked = Signal()

    PAD_X = 6  # 左右内边距：VS Code 状态栏 item 的留白量级
    # 30%：cocoa 实测 mac 的 Highlight 反推约 #A4CBFD（本身就浅），18% 叠在
    # #ECECEC 上只挪动 R-13/G-6/B+3，肉眼几乎看不出；30% 得到 #D6E2F1
    HOVER_ALPHA = 0x4D

    def __init__(self, text: str = "", tip: str = "", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # 内边距交给 contentsMargins，sizeHint 与绘制用同一套值：格子比文字宽，
        # 鼠标落在字缝里也点得动
        self.setContentsMargins(self.PAD_X, 0, self.PAD_X, 0)
        self._hovered = False
        if tip:
            self.setToolTip(tip)

    def paintEvent(self, event):
        if self._hovered:
            color = QColor(self.palette().color(QPalette.ColorRole.Highlight))
            color.setAlpha(self.HOVER_ALPHA)
            painter = QPainter(self)
            painter.fillRect(self.rect(), color)
            painter.end()
        super().paintEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

_widget_logger = get_logger("widget")


def _safe_int(value, default=0):
    """int() 容错：脏模板里的非整数不得抛异常（bool 也不算数）。"""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _plot_matches_proposal(plot, proposal, page_index):
    """还原出的子图是否与提案自带的 (页序, 格序) 对得上。

    顺序还原靠「与 propose_identities 同序」这一隐式约定，约定一改就可能
    把别名写到错误子图（= 画错数据）。这里用提案自带的格子索引交叉校验，
    对不上就不信任顺序还原。
    """
    cell_index = getattr(proposal, "cell_index", None)
    if cell_index is not None:
        if getattr(plot, "cell_index", None) != cell_index:
            return False
    raw_page = _safe_int(getattr(proposal, "page_index", 0), default=0)
    if page_index is not None and raw_page != page_index:
        return False
    return True


def _plot_by_cell(config, proposal):
    """按 (页序, 格序) 定位提案所属的子图。

    cell_index 是页内扁平索引（row*grid_cols+col），页内唯一；提案自带
    该字段（曲线身份采集时按格记录）。跨拷贝也成立。
    """
    pages = config.pages if config.pages else [None]
    page_index = _safe_int(getattr(proposal, "page_index", 0), default=0)
    if not 0 <= page_index < len(pages):
        return None
    page = pages[page_index]
    plots = (
        page.plots if page is not None
        else (getattr(config, "plots", None) or [])
    )
    cell_index = getattr(proposal, "cell_index", None)
    if cell_index is None:
        return None
    for plot in plots:
        if getattr(plot, "cell_index", None) == cell_index:
            return plot
    return None


def _plots_for_proposals(config, proposals):
    """按提案顺序还原每个提案所属的子图（R5 写回设备别名用）。

    propose_identities 按 (页, 子图, 曲线) 顺序产出提案，这里用同一顺序
    还原。**不能按曲线名找子图**：同一曲线名可能出现在多个子图（同一
    变量画在两格），按名字找只认第一个 —— 别名就只落到那一个子图，
    另一个子图下次套用回落 L1/R2，绑到**同名但不同 ECU** 的通道上
    （画错数据）。

    Returns:
        list: 与 proposals 等长的子图列表；无法还原的位置为 None。
    """
    pages = config.pages if config.pages else [None]
    flat: list[tuple[int, object, str]] = []
    seen: set[int] = set()
    for page_index, page in enumerate(pages):
        plots = (
            page.plots if page is not None
            else (getattr(config, "plots", None) or [])
        )
        for plot in plots:
            if id(plot) in seen:
                continue
            seen.add(id(plot))
            for curve_name in (plot.curves or []):
                flat.append((page_index, plot, curve_name))
    out: list = []
    for index, proposal in enumerate(proposals):
        plot = None
        page_index = None
        if index < len(flat) and flat[index][2] == proposal.template_name:
            page_index, plot, _curve = flat[index]
            if not _plot_matches_proposal(plot, proposal, page_index):
                # 顺序还原与提案自带的位置对不上 → 不信任顺序，改按格子
                # 定位；仍对不上就宁可不写（写错子图 = 画错数据）。
                plot = _plot_by_cell(config, proposal)
        else:
            plot = _plot_by_cell(config, proposal)
        out.append(plot)
    return out


class MainWindow(QMainWindow):
    """
    主窗口类
    应用程序的主界面，集成数据加载、图表显示、表格查看等功能
    提供完整的用户交互界面和数据处理流程
    """
    APP_DISPLAY_NAME = "CSV Plot"
    #: 绘图页数量上限（与 PlotTabsWidget 的「＋」闸门同源）
    MAX_PLOT_PAGES = MAX_PAGES
    #: 动作 → 按钮属性：按钮启用态与快捷键必须从这里取同一份业务判据。
    _ACTION_BUTTONS = {
        "clear_plots": "clear_all_plots_btn",
        "auto_range": "auto_range_btn",
        "auto_y": "auto_y_btn",
        "cursor": "cursor_btn",
        "mark_region": "mark_region_btn",
        "grid_layout": "grid_layout_btn",
        "arrange": "arrange_btn",
        "curve_shelf": "curve_shelf_btn",
        "export": "export_btn",
    }
    _ASSET_ACTIONS = frozenset({"clear_plots", "curve_shelf"})
    #: 动作闸门的返回码 → 面向用户的中文原因（tooltip 直接给用户看，不能暴露机器码）
    _ACTION_BLOCK_REASON_TEXT = {
        "loading": "正在加载数据，请稍候",
        "no_data": "没有数据",
        "no_visible_plot": "当前页没有可导出的可见子图",
        "x_locked": "X 轴已锁定，无法全览（按 Ctrl+Shift+X 解锁）",
        "unknown_action": "不支持的操作",
    }
    # 加载期间右区文案的秒表步进，只用于"还在干活吗"，不表示百分比
    LOAD_ELAPSED_TICK_MS = 1000

    def __init__(self, *, startup_yield=None):
        super().__init__()
        from src.core.startup_metrics import get_metrics

        metrics = get_metrics()

        def run_phase(name, initializer):
            initializer()
            metrics.mark(f"main_phase.{name}")
            if startup_yield is not None:
                startup_yield()

        run_phase("basic_config", self._init_basic_config)
        run_phase("window_context", self._load_window_context)
        run_phase("data_state", self._init_data_state)
        run_phase("central_widget", self._init_central_widget)
        run_phase("left_panel", self._init_left_panel)
        run_phase("right_panel", self._init_right_panel)
        run_phase("status_bar", self._init_status_bar)
        run_phase("managers", self._init_managers)
        run_phase("cli_args", self._handle_cli_args)

        self._startup_constructing = False
        if startup_yield is not None:
            # Cooperative processEvents() may have delivered the zero-delay
            # callbacks queued by _init_central_widget while managers did not
            # exist yet.  Their guards leave the work pending; restart it only
            # after the complete object is safe to use.
            if getattr(self, "_pending_activation", None) is not None:
                self._page_activation_timer.start(0)
            QTimer.singleShot(0, self._ensure_splitter_ready)

    # ------------------------------------------------------------------
    # 垫片（设计文档 §4.3 C1-C5）：页级状态委托给 current_page
    # ------------------------------------------------------------------
    @property
    def current_page(self) -> PlotPage | None:
        return self._current_page

    @property
    def plot_widgets(self) -> list[PlotContainerWidget]:
        """C1/C2：任何时刻可读；返回当前页的同一个 list 引用，禁止拷贝。"""
        page = self._current_page
        return page.plot_widgets if page is not None else EMPTY_PLOT_WIDGETS

    @plot_widgets.setter
    def plot_widgets(self, value):
        """C3：语义 = 替换当前页容器列表（构造期落到后备字段）。"""
        page = self._current_page
        if page is not None:
            page.plot_widgets = list(value)
        else:
            self._bootstrap_state["plot_widgets"] = list(value)

    @property
    def plot_layout(self) -> QGridLayout | None:
        page = self._current_page
        return page.plot_layout if page is not None else None

    @property
    def grid_cols(self) -> int:
        """当前页容器扁平列表的列步长（新页只建可见区时可能小于容量）。"""
        page = self._current_page
        if page is not None:
            return page.grid_cols
        return self._bootstrap_state.get("_plot_col_max_default", PLOT_COL_MAX_DEFAULT)

    @property
    def _plot_row_max_default(self) -> int:
        page = self._current_page
        if page is not None:
            return page.rows_max
        return self._bootstrap_state.get("_plot_row_max_default", PLOT_ROW_MAX_DEFAULT)

    @_plot_row_max_default.setter
    def _plot_row_max_default(self, value: int):
        page = self._current_page
        if page is not None:
            page.rows_max = int(value)
        else:
            self._bootstrap_state["_plot_row_max_default"] = int(value)

    @property
    def _plot_col_max_default(self) -> int:
        page = self._current_page
        if page is not None:
            return page.cols_max
        return self._bootstrap_state.get("_plot_col_max_default", PLOT_COL_MAX_DEFAULT)

    @_plot_col_max_default.setter
    def _plot_col_max_default(self, value: int):
        page = self._current_page
        if page is not None:
            page.cols_max = int(value)
        else:
            self._bootstrap_state["_plot_col_max_default"] = int(value)

    @property
    def _plot_row_current(self) -> int:
        page = self._current_page
        if page is not None:
            return page.rows_current
        return self._bootstrap_state.get("_plot_row_current", PLOT_ROW_CURRENT_DEFAULT)

    @_plot_row_current.setter
    def _plot_row_current(self, value: int):
        page = self._current_page
        if page is not None:
            page.rows_current = int(value)
        else:
            self._bootstrap_state["_plot_row_current"] = int(value)

    @property
    def _plot_col_current(self) -> int:
        page = self._current_page
        if page is not None:
            return page.cols_current
        return self._bootstrap_state.get("_plot_col_current", PLOT_COL_CURRENT_DEFAULT)

    @_plot_col_current.setter
    def _plot_col_current(self, value: int):
        page = self._current_page
        if page is not None:
            page.cols_current = int(value)
        else:
            self._bootstrap_state["_plot_col_current"] = int(value)

    @property
    def row_height_factors(self) -> dict[int, int]:
        page = self._current_page
        if page is not None:
            return page.row_height_factors
        return self._bootstrap_state.setdefault("row_height_factors", {})

    @row_height_factors.setter
    def row_height_factors(self, value: dict[int, int]):
        page = self._current_page
        if page is not None:
            page.row_height_factors = dict(value)
        else:
            self._bootstrap_state["row_height_factors"] = dict(value)

    def _create_page(
        self,
        *,
        parent: QWidget,
        title: str | None = None,
        rows_max: int | None = None,
        cols_max: int | None = None,
        rows_current: int | None = None,
        cols_current: int | None = None,
        row_height_factors: dict[int, int] | None = None,
        plot_widgets: list | None = None,
        make_current: bool = True,
    ) -> PlotPage:
        """建立一个绘图页并注入页作用域服务。

        不带参数时沿用构造期后备值（首个页）；``new_page`` 显式传入继承的
        行列与行高。``make_current=False`` 供「先建页、加入标签、再激活」。
        """
        bootstrap = self._bootstrap_state
        page = PlotPage(
            parent=parent,
            title=title or self._next_page_title(),
            rows_max=int(
                rows_max if rows_max is not None
                else bootstrap.get("_plot_row_max_default", PLOT_ROW_MAX_DEFAULT)
            ),
            cols_max=int(
                cols_max if cols_max is not None
                else bootstrap.get("_plot_col_max_default", PLOT_COL_MAX_DEFAULT)
            ),
            rows_current=int(
                rows_current if rows_current is not None
                else bootstrap.get("_plot_row_current", PLOT_ROW_CURRENT_DEFAULT)
            ),
            cols_current=int(
                cols_current if cols_current is not None
                else bootstrap.get("_plot_col_current", PLOT_COL_CURRENT_DEFAULT)
            ),
            row_height_factors=(
                dict(row_height_factors)
                if row_height_factors is not None
                else dict(bootstrap.get("row_height_factors") or {})
            ),
            plot_widgets=(
                list(plot_widgets)
                if plot_widgets is not None
                else list(bootstrap.get("plot_widgets") or [])
            ),
        )
        self.pages.append(page)
        if make_current:
            self._current_page = page
        # 页作用域服务：子图 ctx 拿到的是“自己所在页”，不是“当前页”
        from src.app.plot_context import PageServices

        page.services = PageServices(self, page)
        return page

    # ------------------------------------------------------------------
    # 标签页：切页 / 新建 / 关闭 / 重命名（设计文档 §5.2-§5.4）
    # ------------------------------------------------------------------
    def page_at_tab(self, index: int) -> PlotPage | None:
        tabs = getattr(self, "plot_tabs", None)
        if tabs is None or index < 0 or index >= tabs.count():
            return None
        widget = tabs.widget(index)
        for page in self.pages:
            if page.widget is widget:
                return page
        return None

    def _next_page_title(self) -> str:
        """最小的未占用「page N」标题（关闭中间页后不复用重名）。"""
        used = {page.title for page in self.pages}
        index = 1
        while f"page {index}" in used:
            index += 1
        return f"page {index}"

    def activate_page(self, page: PlotPage | None) -> None:
        """切换当前页（统一入口：新建页、关闭邻居、模板应用）。"""
        if page is None:
            return
        tabs = getattr(self, "plot_tabs", None)
        if tabs is None:
            return
        index = tabs.indexOf(page.widget)
        if index < 0:
            return
        if page is self._current_page and tabs.currentIndex() == index:
            self._schedule_page_activation(page)
            return
        # 屏蔽 currentChanged，避免与 _switch_to_page 重复处理
        tabs.blockSignals(True)
        try:
            tabs.setCurrentIndex(index)
        finally:
            tabs.blockSignals(False)
        self._switch_to_page(page)

    def _on_current_changed(self, index: int) -> None:
        if self._is_switching:
            return
        self._switch_to_page(self.page_at_tab(index))

    def _activate_neighbor_page(self, delta: int) -> None:
        """Ctrl+PgUp/Dn 顺序切页（T3）：到边界停住，不循环。"""
        tabs = self.plot_tabs
        count = tabs.count()
        if count <= 1:
            return
        target = min(max(0, tabs.currentIndex() + delta), count - 1)
        self.activate_page(self.page_at_tab(target))

    def _toggle_mru_page(self) -> None:
        """Ctrl+Tab 对比翻切（T3）：在最近两页之间来回，无历史则不动。"""
        prev = self._prev_page
        if prev is not None and prev in self.pages and prev is not self._current_page:
            self.activate_page(prev)

    def _switch_to_page(self, new: PlotPage | None) -> None:
        """切页时序（§5.2）：抓旧范围 → 两页 epoch+1 → 取消待办 → 延迟激活。"""
        if new is None:
            return
        if new is self._current_page:
            self._schedule_page_activation(new)
            return
        old = self._current_page
        # 第 6 轮 C1：关当前页后 close_page 置 _current_page=None 再激活邻居，
        # old=None 不得把仍存活的 MRU 历史覆盖掉（否则 Ctrl+Tab 静默失效）
        if old is not None:
            self._prev_page = old
        old_range = None
        if old is not None:
            old_range = old.grab_master_x_range()
            old.epoch += 1            # 作废旧页已排队的迟到回调（v0.1 漏项）
            old.cancel_pending()
        new.epoch += 1                # 作废新页在本次切页前残留的回调
        # 新页可能带着切页前排队的宽度同步：epoch 一变它就永远不会落地，
        # 必须显式作废并置脏，由本次激活的补算通道重新调度（评审 P0）
        discard_width = getattr(new, "discard_pending_axis_width", None)
        if callable(discard_width):
            discard_width()
        new._follow_x_range_usable = False
        if old_range is not None and self._x_range_follow_enabled:
            # “跟随”= 新页沿用旧页当前的 X 范围；关闭跟随时各页保留各自范围。
            # 同时记录该范围是否来自有可见真实曲线的源页，供模板懒对齐页
            # “先对齐、再重放 X”判定（invalid_curves 占位不算可用源）。
            new.saved_x_range = old_range
            has_visible = getattr(old, "has_visible_curve_data", None)
            if callable(has_visible):
                new._follow_x_range_usable = bool(has_visible())
            else:
                # 兼容仅实现 has_plot_content 的测试替身
                fallback = getattr(old, "has_plot_content", None)
                new._follow_x_range_usable = (
                    bool(fallback()) if callable(fallback) else True
                )
        self._cancel_app_level_pending()
        self._current_page = new
        self._schedule_page_activation(new)

    def _cancel_app_level_pending(self) -> None:
        """切页时停掉 mw 级单例定时器（交叉线/标记统计/待激活）。"""
        for timer in (
            getattr(self, "_crosshair_update_timer", None),
            getattr(self, "_mark_stats_timer", None),
            getattr(self, "_page_activation_timer", None),
        ):
            if timer is not None and timer.isActive():
                timer.stop()
        self._pending_crosshair_x = None
        self._mark_stats_dirty = False
        pending = self._pending_activation
        self._pending_activation = None
        if pending is not None:
            # 被丢弃的激活不会再消费复制页的 _copy_x_range：就地清掉，
            # 否则之后某次无关激活会把视图拉回复制时的旧范围
            pending_page = pending[0]
            if getattr(pending_page, "_copy_x_range", None) is not None:
                pending_page._copy_x_range = None

    def _schedule_page_activation(self, page: PlotPage) -> None:
        """parented 单次定时器承载延迟激活（打包环境不用三参 singleShot）。"""
        self._pending_activation = (page, page.epoch)
        self._page_activation_timer.start(0)

    def _run_pending_page_activation(self) -> None:
        if self._startup_constructing:
            return
        pending = self._pending_activation
        self._pending_activation = None
        if pending is not None:
            self._post_activation(*pending)

    def _post_activation(self, page: PlotPage, epoch: int) -> None:
        """延迟激活：三重校验后补场景/范围/联动（§5.2）。"""
        if page is None or not widget_alive(page.widget) or page.epoch != epoch:
            return
        if page is not self._current_page:
            return
        self.setUpdatesEnabled(False)
        try:
            # 页 1 仍由 _apply_loader 建满（无数据时不建，保住启动占位文案）；
            # 新建页在首次激活时补建继承的可见区网格（D-C）。
            if self.loader is not None:
                page.ensure_matrix()
            if page._scene_dirty:
                page.restore_scene()
            else:
                # 新页在加载后创建，没走过 replots_after_loading；
                # 激活时补一次全局 X limits（否则可无限缩放）
                page.apply_global_x_limits()
            locked_range = self._locked_x_range if self._x_axis_locked else None
            # 1) 快照并消费跟随范围（与现状一致：锁定态也消费，不写回陈旧值）
            follow_range = None
            if page.saved_x_range and self._x_range_follow_enabled:
                if locked_range is None:
                    follow_range = page.saved_x_range
                page.saved_x_range = None
            follow_usable = bool(
                follow_range is not None
                and getattr(page, "_follow_x_range_usable", False)
            )
            page._follow_x_range_usable = False
            # 2) 模板恢复的懒对齐：模板目标页已由 apply_config 清空跟随范围，
            # 这里只做数据域对齐；其他隐藏页首次激活时先完成完整页作用域对齐
            # （X/Y 范围、全局 X limits、vline bounds），若本次跟随来自有效源页，
            # 再重放跟随 X（只改 X，Y/limits 保持对齐）。
            if getattr(page, "_range_dirty", False):
                page._range_dirty = False
                self._align_restored_page_range(page)
                if follow_usable:
                    apply_x = getattr(page, "apply_x_range", None)
                    if callable(apply_x) and not apply_x(*follow_range):
                        _widget_logger.debug(
                            "懒对齐页重放跟随 X 失败，保留数据域对齐: %s",
                            follow_range,
                        )
            elif follow_range is not None:
                # 非模板脏页：保持原切页跟随行为
                page.apply_x_range(*follow_range)
            # 3) 复制页遗留 X 范围：必须晚于跟随分支（否则会被当前页范围
            # 覆盖）。放在 sync_cursor_scene 之前，标签随后按新范围补刷
            # （refresh_cursor_labels）。
            copy_range = getattr(page, "_copy_x_range", None)
            if copy_range is not None:
                page._copy_x_range = None
                if locked_range is None:
                    page.apply_x_range(*copy_range)
            if locked_range is not None:
                page.apply_x_range(*locked_range)
            # 非脏页也要按全局游标状态对齐一次：视图跟随后旧 vline 可能落在
            # viewRange 外（指纹未变时内部直接跳过，见 PlotPage.sync_cursor_scene）
            page.sync_cursor_scene()
            page.sync_xlink()
            cursor_sync = getattr(self, "cursor_sync_manager", None)
            if cursor_sync is not None:
                cursor_sync._sync_min_xrange()
                # 切页收尾：清节流时间戳并补刷一次标签（§6.3 #4）
                cursor_sync.refresh_cursor_labels(page)
            if getattr(self, "_pending_mark_region_restore", False):
                # P1-J：模板/auto-save 的标记区恢复推迟到视图对齐之后开启
                # （时序论证见 PlotConfigManager.apply_config 的注释）。无论
                # 按钮此前是否已勾选都重走 toggle：已勾选时若不重走，
                # restore_mark_regions 会把既有 region 的旧值回读覆盖模板值。
                self._pending_mark_region_restore = False
                self.layout_manager.toggle_mark_region(True)
            if self.mark_region_btn.isChecked():
                page.restore_mark_regions()
            # 隐藏期间被跳过的 Y 轴宽度自适应：切回后静默补算一次
            if getattr(page, "_axis_width_dirty", False):
                page._axis_width_dirty = False
                page.schedule_axis_width_sync(context=True)
        finally:
            self.setUpdatesEnabled(True)
            page.widget.update()

        # 页面矩阵已就绪：同步导出按钮等依赖「可见容器」的启用态。
        self.sync_action_buttons()

    def _align_restored_page_range(self, page: PlotPage) -> None:
        """消费模板恢复遗留的 _range_dirty：视图对齐恢复后的数据域。

        仅负责完整页作用域对齐（X/Y 范围、全局 limits、vline bounds）；
        懒对齐页若本次跟随来自有效源页，由调用方在此之后重放跟随 X。
        复用 apply_x_range 的 _is_syncing_range 套路，避免 auto_range 的
        程序化 setXRange 触发 _on_range_changed 交互态级联
        （event_handler 排 _end_interaction 定时器）。
        """
        cursor_sync = getattr(self, "cursor_sync_manager", None)
        if cursor_sync is None:
            return
        sync_flags: dict = {}
        for container in page.plot_widgets:
            candidate = getattr(container, "plot_widget", None)
            if candidate is None:
                continue
            sync_flags[candidate] = getattr(candidate, "_is_syncing_range", False)
            candidate._is_syncing_range = True
        try:
            cursor_sync.auto_range_page(page, announce=False)
        finally:
            for candidate, previous in sync_flags.items():
                try:
                    candidate._is_syncing_range = previous
                except RuntimeError:
                    pass

    def new_page(self) -> PlotPage | None:
        """新建绘图页：继承当前页可见行列，激活时首次建矩阵（§5.3 / D-C）。"""
        if self.loader is None:
            self._broadcast("请先导入数据文件后再新建绘图页", "warn")
            return None
        if len(self.pages) >= self.MAX_PLOT_PAGES:
            self._broadcast(f"最多支持 {self.MAX_PLOT_PAGES} 个绘图页", "warn")
            return None
        current = self._current_page
        page = self._create_page(
            parent=self.plot_tabs,
            rows_max=current.rows_max if current is not None else None,
            cols_max=current.cols_max if current is not None else None,
            rows_current=current.rows_current if current is not None else None,
            cols_current=current.cols_current if current is not None else None,
            row_height_factors=(
                dict(current.row_height_factors) if current is not None else None
            ),
            plot_widgets=[],
            make_current=False,
        )
        page.widget.hide()            # 建矩阵前先隐藏，避免中间态被 paint
        self.plot_tabs.blockSignals(True)
        try:
            self.plot_tabs.addTab(page.widget, page.title)
        finally:
            self.plot_tabs.blockSignals(False)
        self.activate_page(page)
        # 新建页是结构性动作（需求 D11 / FR8）：不入栈，但旧命令作废。
        self._clear_undo_stack("新建绘图页")
        self._broadcast(f"已新建「{page.title}」", "info")
        return page

    def _on_duplicate_page_requested(self, index: int) -> None:
        """右键「复制绘图页」：复制被右键的页（不一定是当前页）。"""
        self.duplicate_page(self.page_at_tab(index))

    def _duplicate_page_title(self, base: str) -> str:
        """复制页标题：``<原标题> 副本``，重名追加 `` (N)``。

        页标题是统计窗口分组键（StatRow.key 首段），必须唯一。
        """
        used = {p.title for p in self.pages}
        candidate = f"{base} 副本"
        if candidate not in used:
            return candidate
        n = 2
        while f"{base} 副本 ({n})" in used:
            n += 1
        return f"{base} 副本 ({n})"

    def duplicate_page(self, page: PlotPage | None) -> PlotPage | None:
        """复制绘图页：布局/行高/曲线与占位/X 视图整体克隆到新页。

        网格按源页“已建规模”建：缩列只隐藏不销毁容器，按可见行列建会让
        隐藏格的曲线错位或丢失。曲线走 ``copy_curves_from`` 的非活动页
        批量路径（scene=False），场景由切页 restore_scene 补建。
        """
        if page is None or page not in self.pages:
            return None
        if self.loader is None:
            self._broadcast("请先导入数据文件后再复制绘图页", "warn")
            return None
        if len(self.pages) >= self.MAX_PLOT_PAGES:
            self._broadcast(f"最多支持 {self.MAX_PLOT_PAGES} 个绘图页", "warn")
            return None

        src_index = self.page_index(page)
        src_title = page.title
        # 只读抓取；源页从未建矩阵时为空，交给新页的全局 X limits
        src_x_range = page.peek_master_x_range()
        built_rows, built_cols = page.built_grid_size

        new_page: PlotPage | None = None
        total_curves = 0
        total_invalid = 0
        total_failed = 0
        try:
            new_page = self._create_page(
                parent=self.plot_tabs,
                title=self._duplicate_page_title(src_title),
                rows_max=page.rows_max,
                cols_max=page.cols_max,
                rows_current=page.rows_current,
                cols_current=page.cols_current,
                row_height_factors=dict(page.row_height_factors),
                plot_widgets=[],
                make_current=False,
            )
            # _create_page 会 append 到末尾：挪到源页右侧，保持 pages 与
            # tab 同序（_on_tab_moved 之外 pages 顺序即 tab 顺序）
            self.pages.remove(new_page)
            self.pages.insert(src_index + 1, new_page)

            new_page.widget.hide()     # 建矩阵前先隐藏，避免中间态被 paint
            self.plot_tabs.blockSignals(True)
            try:
                self.plot_tabs.insertTab(
                    src_index + 1, new_page.widget, new_page.title
                )
            finally:
                self.plot_tabs.blockSignals(False)

            new_page.ensure_matrix(built_rows, built_cols)
            if len(new_page.plot_widgets) != len(page.plot_widgets):
                # ensure_matrix 会按 rows_max/cols_max 夹取：规模不一致时
                # zip 会静默截断丢曲线，宁可走回滚
                raise RuntimeError(
                    "复制页网格规模不一致: "
                    f"{len(new_page.plot_widgets)} != {len(page.plot_widgets)}"
                )
            for src_container, dst_container in zip(
                page.plot_widgets, new_page.plot_widgets
            ):
                src_pw = getattr(src_container, "plot_widget", None)
                dst_pw = getattr(dst_container, "plot_widget", None)
                if src_pw is None or dst_pw is None:
                    continue
                result = dst_pw.copy_curves_from(src_pw)
                total_curves += len(result.added)
                total_failed += len(result.failed)
                total_invalid += len(
                    getattr(src_pw, "invalid_curves", None) or {}
                )

            # 还原可见区（多余格隐藏；页内 XLink 与行高由既有入口处理）
            new_page.apply_visibility(page.rows_current, page.cols_current)
        except Exception:
            _widget_logger.exception("[DUPLICATE] 复制绘图页失败，回滚新页")
            if new_page is not None:
                try:
                    self.close_page(new_page, confirm=False)
                except Exception:
                    _widget_logger.exception("[DUPLICATE] 回滚新页失败")
            self._broadcast("复制绘图页失败，已回滚", "warn")
            return None

        new_page._copy_x_range = src_x_range
        self.activate_page(new_page)

        # 逐格已抑制 minXRange 同步，这里统一一次；统计窗口按新页补行
        cursor_sync = getattr(self, "cursor_sync_manager", None)
        if cursor_sync is not None:
            cursor_sync._sync_min_xrange()
        refresh_stats = getattr(
            getattr(self, "layout_manager", None),
            "request_mark_stats_refresh",
            None,
        )
        if callable(refresh_stats):
            refresh_stats(immediate=True)

        detail_parts: list[str] = []
        if total_curves:
            detail_parts.append(f"{total_curves} 条曲线")
        if total_invalid:
            detail_parts.append(f"{total_invalid} 项占位")
        if total_failed:
            detail_parts.append(f"{total_failed} 条失败")
        detail = "，".join(detail_parts) if detail_parts else "空白布局"
        # 复制页是结构性动作（需求 D11 / FR8）：页级结构命令不入栈，
        # 但旧命令依赖的页状态已变，栈一并清掉。
        self._clear_undo_stack("复制绘图页")
        self._broadcast(
            f"已复制「{src_title}」→「{new_page.title}」（{detail}）", "info"
        )
        return new_page

    def _page_curve_count(self, page: PlotPage) -> int:
        """页内曲线总数（含无效曲线）；tooltip 与关页确认共用同一口径。"""
        return sum(
            len(getattr(container.plot_widget, "curves", None) or [])
            + len(getattr(container.plot_widget, "invalid_curves", None) or [])
            for container in page.plot_widgets
        )

    def _tab_tooltip_text(self, index: int) -> str:
        """页签 hover 全名出口：截断后仍可辨识页（T1）。hover 时实时求值。

        单页时追加关闭说明：Qt 禁用控件默认不弹自身 tooltip，× 置灰后
        这句是用户在原地唯一的解释入口（另有右键菜单 tooltip 与中键播报）。
        """
        page = self.page_at_tab(index)
        if page is None:
            return ""
        count = self.plot_tabs.count()
        text = (
            f"{page.title}\n"
            f"第 {index + 1}/{count} 页 · "
            f"{page.rows_current}×{page.cols_current} 布局 · "
            f"{self._page_curve_count(page)} 条曲线"
        )
        if count == 1:
            text += f"\n{LAST_PAGE_CLOSE_HINT}"
        return text

    def _page_directory_entries(self) -> list[tuple[str, str, bool]]:
        """页目录数据（T6）：固定页序＋布局角标＋激活标记，打开时实时求值。"""
        return [
            (
                page.title,
                f"{page.rows_current}×{page.cols_current}",
                page is self._current_page,
            )
            for page in self.pages
        ]

    def _on_tab_close_requested(self, index: int) -> None:
        """UI 关闭入口（×/中键/右键/页目录行）的统一闸门。

        单页不关页：``close_page`` 的单页清空语义只留给程序化路径
        （模板套用 / 复制回滚），交互侧改为置灰 + 播报，避免
        「点 × 以为在关页，实际清空曲线」。

        判据取可见页签数（与 PlotTabsWidget._close_blocked 同口径），
        而不是 ``len(self.pages)``：死控件页残留 tab 时
        （``close_page`` 的死控件分支只摘 pages 不摘 tab）按 tab 数判
        才不会出现「× 亮着却说仅剩一页」的自相矛盾。
        """
        page = self.page_at_tab(index)
        if page is None:
            return
        if self.plot_tabs.count() <= 1:
            self._broadcast(LAST_PAGE_CLOSE_HINT, "warn")
            return
        title = page.title
        if self.close_page(page):
            self._broadcast(action_receipts.page_closed(title))

    def _close_other_pages(self, index: int) -> None:
        self._batch_close_pages([p for i, p in enumerate(self.pages) if i != index])

    def _close_right_pages(self, index: int) -> None:
        self._batch_close_pages(list(self.pages[index + 1 :]))

    def _batch_close_pages(self, pages: list[PlotPage]) -> None:
        """批量关页（T2）：一次汇总确认，确认后逐页走既有 close_page 销毁链。

        保留的是右键索引页；索引页非当前页时当前页会随批量关闭并走既有
        激活链。索引页恒在，故不会落到最后一页「只清空」分支。
        """
        targets = [p for p in pages if p in self.pages and widget_alive(p.widget)]
        if not targets:
            return
        with_curves = sum(1 for p in targets if self._page_curve_count(p) > 0)
        detail = f"（其中 {with_curves} 页含曲线）" if with_curves else ""
        answer = QMessageBox.question(
            self,
            "批量关闭绘图页",
            f"将关闭 {len(targets)} 个绘图页{detail}，确定？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        # 批量关页是结构性动作（需求 D3 / FR8）：确认后即清栈。
        # 下面的逐页 close_page 也会各清一次——清栈幂等，无副作用。
        self._clear_undo_stack("批量关闭绘图页")
        closed = 0
        for page in targets:
            if self.close_page(page, confirm=False):
                closed += 1
        if closed:
            self._broadcast(action_receipts.pages_closed(closed))

    def close_page(self, page: PlotPage | None, *, confirm: bool = True) -> bool:
        """关闭页；最后一页保留，只清空内容（§5.4）。

        交互入口必须经 ``_on_tab_close_requested``（单页在那里被拦截并
        播报）：本方法的单页清空分支只服务模板套用 / 复制回滚 / 测试等
        程序化路径，不得由控件直连——否则会复现「点 × 静默清空曲线」。

        ``confirm=False`` 供模板套用等程序化路径使用：事务化重建时不能再弹
        「仍有曲线，确定关闭？」。

        Returns:
            真正移除并销毁页签时返回 True；页不存在、死控件、最后一页或
            用户取消确认时返回 False。回执由交互入口据此决定是否播报。
        """
        if page is None or page not in self.pages:
            return False
        if not widget_alive(page.widget):
            self.pages.remove(page)
            # 第 6 轮 C5：死控件分支同样清 MRU 引用，防滞留已 dispose 的页
            if self._prev_page is page:
                self._prev_page = None
            return False
        if len(self.pages) == 1:
            self.activate_page(page)
            coordinator = getattr(self, "plot_add_coordinator", None)
            if coordinator is not None:
                try:
                    coordinator.purge_page(page)
                except Exception:
                    self._logger.debug("清理终止页异步添加请求失败", exc_info=True)
            self.cursor_sync_manager.clear_all_plots()
            return False
        has_curves = self._page_curve_count(page) > 0
        if confirm and has_curves:
            answer = QMessageBox.question(
                self,
                "关闭绘图页",
                f"「{page.title}」中仍有曲线，确定关闭？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return False

        # 关页是结构性动作（需求 D3 / FR8）：页内的曲线与占位都没了，
        # 栈里的旧命令一律作废。末页分支走 clear_all_plots，那里也会清。
        self._clear_undo_stack("关闭绘图页")

        is_current = page is self._current_page
        index = self.plot_tabs.indexOf(page.widget)
        page.epoch += 1               # 丢弃在途回调
        page.cancel_pending()
        coordinator = getattr(self, "plot_add_coordinator", None)
        if coordinator is not None:
            try:
                coordinator.purge_page(page)
            except Exception:
                self._logger.debug("清理关页异步添加请求失败", exc_info=True)
        layout_manager = getattr(self, "layout_manager", None)
        if layout_manager is not None:
            layout_manager._mark_all_plots_being_destroyed(page)
        self.plot_tabs.blockSignals(True)
        try:
            if index >= 0:
                self.plot_tabs.removeTab(index)
        finally:
            self.plot_tabs.blockSignals(False)
        self.pages.remove(page)
        if self._prev_page is page:
            self._prev_page = None
        page.dispose()

        if is_current:
            self._current_page = None
            target_index = min(max(0, index - 1 if index > 0 else 0),
                               self.plot_tabs.count() - 1)
            next_page = self.page_at_tab(target_index)
            if next_page is None and self.pages:
                next_page = self.pages[0]
            self.activate_page(next_page)
        elif layout_manager is not None:
            # 关非当前页没有激活链兜底（P1-F）：非模态统计窗口会滞留已销毁页
            # 的行与幽灵页筛选项，直到下一次拖动/切页。补一次刷新收口
            # （无统计窗口时 request_mark_stats_refresh 自身 no-op）。
            layout_manager.request_mark_stats_refresh(immediate=True)
        return True

    def _on_tab_rename_requested(self, index: int) -> None:
        page = self.page_at_tab(index)
        if page is None:
            return
        title, ok = QInputDialog.getText(
            self, "重命名绘图页", "标签名称：", text=page.title
        )
        title = (title or "").strip()
        if not ok or not title or title == page.title:
            return
        # 页标题是统计窗口分组键与 StatRow.key 的组成部分：两页重名会让它们的
        # 统计行共用同一个 key，原位刷新（replace_entries）把两条数据写进同一行，
        # 表格静默显示错误数字。故在此拒绝重名。
        if any(other is not page and other.title == title for other in self.pages):
            QMessageBox.warning(
                self, "重命名绘图页", f"已存在名为「{title}」的绘图页，请换一个名称"
            )
            return
        old_title = page.title
        page.title = title
        tab_index = self.plot_tabs.indexOf(page.widget)
        if tab_index >= 0:
            self.plot_tabs.setTabText(tab_index, title)
        from src.ui.undo_commands import PageRenameCommand, push_undo_command

        push_undo_command(
            self,
            PageRenameCommand(
                f"重命名为「{title}」", self, page, old_title, title
            ),
        )

    def _on_tab_moved(self, from_index: int, to_index: int) -> None:
        """拖动标签后同步 pages 顺序（按页对象搬运，不重排容器）。"""
        if from_index == to_index:
            return
        if not (0 <= from_index < len(self.pages) and 0 <= to_index < len(self.pages)):
            return
        before = list(self.pages)
        page = self.pages.pop(from_index)
        self.pages.insert(to_index, page)
        from src.ui.undo_commands import PageReorderCommand, push_undo_command

        push_undo_command(
            self,
            PageReorderCommand("移动绘图页", self, before, list(self.pages)),
        )

    def page_index(self, page: PlotPage | None) -> int:
        if page is None:
            return -1
        for index, candidate in enumerate(self.pages):
            if candidate is page:
                return index
        return -1

    def iter_all_plot_widgets(self):
        """跨全部页生成 plot 容器；过滤已销毁项（设计文档 §7.4）。"""
        for page in tuple(self.pages):
            for container in tuple(page.plot_widgets):
                if widget_alive(container):
                    yield container

    # ------------------------------------------------------------------
    # 动作闸门：按钮启用态与快捷键共用，避免入口之间状态分叉
    # ------------------------------------------------------------------
    def _action_block_reason(self, action: str) -> str | None:
        """返回动作不可执行的原因；``None`` 表示放行。"""
        if action not in self._ACTION_BUTTONS:
            return "unknown_action"
        # 同步加载没有后台线程，必须同时看 UI 的加载反馈态。
        if getattr(self, "_status_busy", False) or self.is_data_loading():
            return "loading"
        available = (
            self._asset_actions_available
            if action in self._ASSET_ACTIONS
            else self._analysis_actions_available
        )
        if not available:
            return "no_data"
        if action == "export":
            page = getattr(self, "_current_page", None)
            if page is None or not page.visible_containers():
                return "no_visible_plot"
        if action == "auto_range" and self._x_axis_locked:
            return "x_locked"
        return None

    def can_execute(self, action: str) -> bool:
        """按钮与快捷键共用的唯一动作能力判断。"""
        return self._action_block_reason(action) is None

    def sync_action_buttons(self) -> None:
        """把统一闸门同步到按钮和暂存区胶囊。"""
        for action, button_name in self._ACTION_BUTTONS.items():
            btn = getattr(self, button_name, None)
            if btn is not None:
                btn.setEnabled(self.can_execute(action))
        auto_range_btn = getattr(self, "auto_range_btn", None)
        if auto_range_btn is not None:
            auto_range_btn.setToolTip(
                self._ACTION_BLOCK_REASON_TEXT["x_locked"]
                if self._x_axis_locked
                else "全览：按全部可见曲线适配 XY 轴 (Ctrl+Shift+Y)"
            )
        # 导出按钮：禁用时 tooltip 直接给中文原因（与「清空当前页」菜单同口径）。
        export_btn = getattr(self, "export_btn", None)
        if export_btn is not None:
            reason = self._action_block_reason("export")
            export_btn.setToolTip(
                self._ACTION_BLOCK_REASON_TEXT.get(reason, "") or self._export_btn_tooltip
            )
        set_shelf_enabled = getattr(
            getattr(self, "plot_tabs", None), "set_shelf_enabled", None
        )
        if callable(set_shelf_enabled):
            set_shelf_enabled(self.can_execute("curve_shelf"))
        # 「清空当前页」入口已迁到页签右键菜单：菜单项的可用态与 tooltip
        # 跟同一份闸门走。
        set_clear_page_enabled = getattr(
            getattr(self, "plot_tabs", None), "set_clear_page_enabled", None
        )
        if callable(set_clear_page_enabled):
            reason = self._action_block_reason("clear_plots")
            set_clear_page_enabled(
                reason is None, self._ACTION_BLOCK_REASON_TEXT.get(reason, "")
            )
        # 加载态变化也走这里（begin/end_load_feedback）：不刷新的话，栈空时
        # 两枚撤销 / 重做按钮的 tooltip 会永远停在「正在加载数据，请稍候」。
        self._refresh_undo_buttons()

    def set_action_availability(
        self, analysis: bool, *, asset_actions: bool | None = None
    ) -> None:
        """加载器提交数据可用性；所有按钮与快捷键随此同步刷新。"""
        self._analysis_actions_available = bool(analysis)
        self._asset_actions_available = bool(
            analysis if asset_actions is None else asset_actions
        )
        self.sync_action_buttons()

    # ------------------------------------------------------------------
    # X 轴锁定（D1–D4）：唯一权威 + 单函数广播
    # ------------------------------------------------------------------
    def _sync_locked_x_range(self) -> None:
        """把全局锁定窗口同步到全部页，含尚未激活的隐藏页。"""
        if self._locked_x_range is None:
            return
        for page in tuple(self.pages):
            page.apply_x_range(*self._locked_x_range)
            # 隐藏页不在锁定瞬间做可推迟的样式刷新；切页激活时
            # _post_activation -> sync_xlink 会补刷，避免 16 页同步尖峰。
            if page is self._current_page:
                page.refresh_curve_styles()

    def set_x_axis_locked(self, locked: bool, reason: str = "") -> None:
        """锁定状态的唯一写入口：抽屉锁 chip / Ctrl+Shift+X / 自动解锁。

        广播面（§1）：全部页子图（含非当前页/隐藏页）的鼠标掩码与 plot 级
        标志、导航尺 set_locked、全览按钮、状态栏 x 轴段、状态栏播报。
        锁定时捕获当前页 master 的 X 范围并立即同步全部页；锁定态切页也以
        该全局窗口为准。新建子图的锁定继承由 plot_page._new_plot_container
        补种。

        ``reason`` 仅自动解锁（D4：数据域/时间基准改变，冻结数值失效）时
        非空，供播报文案区分；同状态重复调用是 no-op —— reset_plot 类入口
        逐子图触发，不得重复播报。
        """
        locked = bool(locked)
        if locked == getattr(self, "_x_axis_locked", False):
            return
        self._x_axis_locked = locked
        if locked:
            current = self._current_page
            locked_range = (
                current.peek_master_x_range()
                if current is not None and current.has_plot_content()
                else None
            )
            if locked_range is None:
                for page in self.pages:
                    if not page.has_plot_content():
                        continue
                    locked_range = page.peek_master_x_range()
                    if locked_range is not None:
                        break
            self._locked_x_range = locked_range
        else:
            self._locked_x_range = None
        if locked and self._locked_x_range is not None:
            self._sync_locked_x_range()
        for container in self.iter_all_plot_widgets():
            pw = getattr(container, "plot_widget", None)
            if pw is None:
                continue
            pw._x_mouse_locked = locked
            vb = getattr(pw, "view_box", None)
            if vb is not None:
                vb.setMouseEnabled(x=not locked, y=True)
        # L2：抽屉状态行同步（chip 换形/hint/应用钮 tooltip）；抽屉懒创建，
        # 未开过就没有尺——建抽屉时由 _build 末尾补种锁态
        drawer = getattr(self, "_axis_drawer", None)
        if drawer is not None and widget_alive(drawer):
            sync = getattr(drawer, "sync_lock_ui", None)
            if sync is not None:
                sync(locked)
        # 最小宿主替身沿用既有 getattr 兼容语义；真实窗口始终同步按钮。
        sync_actions = getattr(self, "sync_action_buttons", None)
        if callable(sync_actions):
            sync_actions()
        if getattr(self, "_axis_segment", None) is not None:
            self._update_axis_segment()
        self._broadcast(self._x_lock_announce_text(locked, reason))

    @staticmethod
    def _x_lock_announce_text(locked: bool, reason: str = "") -> str:
        """锁定播报文案收一个函数（D12：L1/L2/L3 与自动解锁同规格）。"""
        if locked:
            return "X 轴可见范围已锁定：滚轮缩放停用，拖动只调 Y"
        if reason:
            return f"X 轴可见范围已自动解锁（{reason}）"
        return "X 轴可见范围已解锁"

    # ------------------------------------------------------------------
    # 曲线暂存区（跨页搬运，v1 非模态浮窗单例）
    # ------------------------------------------------------------------
    def get_curve_shelf(self):
        """返回暂存区浮窗单例（懒创建）；已销毁则重建。"""
        dialog = getattr(self, "_curve_shelf_dialog", None)
        if dialog is not None:
            try:
                dialog.isVisible()
            except RuntimeError:
                self._curve_shelf_dialog = None
                dialog = None
        if dialog is None:
            from src.ui.widgets.curve_shelf import CurveShelfDialog

            dialog = CurveShelfDialog(main_window=self, parent=self)
            dialog.visibility_changed.connect(
                self._on_curve_shelf_visibility_changed
            )
            dialog.shelf.entries_changed.connect(self._sync_shelf_capsule)
            self._curve_shelf_dialog = dialog
            # 重建分支会产出空托盘，末尾主动推一次，避免沿用旧 N / 旧勾选
            self._sync_shelf_capsule()
        return dialog

    def curve_shelf_if_open(self):
        """不创建：已存在且存活才返回（reload 生命周期钩子用）。"""
        dialog = getattr(self, "_curve_shelf_dialog", None)
        if dialog is None:
            return None
        try:
            dialog.isVisible()
        except RuntimeError:
            self._curve_shelf_dialog = None
            return None
        return dialog

    def toggle_curve_shelf(self, checked: bool | None = None) -> None:
        """暂存区入口（胶囊点击 / 旧按钮 toggled / 快捷键）：开或关浮窗。"""
        if checked is None:
            btn = getattr(self, "curve_shelf_btn", None)
            want_visible = btn.isChecked() if btn is not None else True
        else:
            want_visible = bool(checked)
        if want_visible and self.reject_when_loading("打开暂存区"):
            # 勾选态已被点按下发，拒绝时回滚到真实可见态，避免"勾着但打不开"
            dialog = self.curve_shelf_if_open()
            actual = bool(dialog is not None and dialog.isVisible())
            self._sync_shelf_capsule(visible=actual)
            btn = getattr(self, "curve_shelf_btn", None)
            if btn is not None and btn.isChecked() != actual:
                btn.blockSignals(True)
                try:
                    btn.setChecked(actual)
                finally:
                    btn.blockSignals(False)
            return
        if want_visible:
            self._show_curve_shelf()
        else:
            self.hide_curve_shelf()

    def _show_curve_shelf(self) -> None:
        """显示浮窗（懒建由 get_curve_shelf 负责，含 entries_changed 接线）。"""
        dialog = self.get_curve_shelf()
        # 最小化窗口 show() 不会恢复（Qt 语义），必须 showNormal。否则胶囊
        # 勾选为"开"但窗口仍最小化；Qt.Tool 不占任务栏，用户无处找回。
        if dialog.isMinimized():
            dialog.showNormal()
        else:
            dialog.show()
        dialog.raise_()
        self._sync_shelf_capsule(visible=True)
        if not getattr(self, "_curve_shelf_hint_shown", False):
            self._curve_shelf_hint_shown = True
            self._broadcast(
                "暂存区已打开：把图例曲线或变量列表拖进来，再拖到目标绘图区"
                "（Ctrl+Shift+S 开关）"
            )

    def hide_curve_shelf(self) -> None:
        dialog = self.curve_shelf_if_open()
        if dialog is not None:
            dialog.hide()

    def _on_shelf_capsule_drop(self, event) -> None:
        """胶囊落点：原始 QDropEvent 原样转给托盘，不弹窗、只同步徽章。"""
        shelf = self.get_curve_shelf().shelf
        shelf.dropEvent(event)
        self._sync_shelf_capsule()

    def _on_shelf_capsule_hover(self, hovered: bool) -> None:
        """拖拽悬停探出（D-A4，默认关，真机验过才允许打开）。

        探出只用 ``show()``：不 raise_、不 activateWindow，避免抢走拖拽
        会话；``hovered=False`` 必须复位去重布尔，否则一次探出后永久失效。
        """
        if not _SHELF_AUTO_PEEK:
            return
        if not hovered:
            self._shelf_peek_pending = False
            return
        if getattr(self, "_shelf_peek_pending", False):
            return
        self._shelf_peek_pending = True
        dialog = self.get_curve_shelf()
        # 最小化窗口 show() 不恢复；探出仍不 raise/activate，避免抢拖拽会话
        if dialog.isMinimized():
            dialog.showNormal()
        else:
            dialog.show()
        self._sync_shelf_capsule(visible=True)

    def _toggle_curve_shelf_shortcut(self) -> None:
        """Ctrl+Shift+S：开也能关（if_open 只判存活，不能直接取反）。

        闸门与 GUI 入口同口径：未加载数据时按钮 disabled，快捷键同步忽略，
        避免绕过 set_button_status 打开空窗（与 Ctrl+L 的守卫一致）。
        """
        if not self.can_execute("curve_shelf"):
            return
        dialog = self.curve_shelf_if_open()
        visible = bool(
            dialog is not None and dialog.isVisible() and not dialog.isMinimized()
        )
        self.toggle_curve_shelf(not visible)

    def _sync_shelf_capsule(self, visible: bool | None = None) -> None:
        """把条数与开合态同步到页签角位胶囊。

        注意 ``curve_shelf_if_open()`` 名不副实：它只做存活校验、不判
        ``isVisible()``。徽章恰恰依赖"关窗后仍返回对象"的语义保持 N；
        后人若把它"修正"成判可见，徽章会立刻归零。反之判开合态必须
        显式看 ``isVisible()``，不能拿它当可见性判据。

        加载闸门**不在这里采样**：加载结束不会再有 sync 事件，临时采样会
        把胶囊灰度永久写死。唯一闸门来源是 ``set_button_status``（T2c）。
        """
        if not widget_alive(self):
            return
        tabs = getattr(self, "plot_tabs", None)
        if tabs is None or not widget_alive(tabs):
            return
        if tabs.shelf_capsule is None:
            return
        dialog = self.curve_shelf_if_open()
        shelf = dialog.shelf if dialog is not None else None
        tabs.set_shelf_count(shelf.count() if shelf is not None else 0)
        if visible is None:
            # 最小化窗口仍占 isVisible()==True（部分平台），开态必须排除它，
            # 否则胶囊会停在"勾着但看不见窗口"的状态。
            visible = bool(
                dialog is not None
                and dialog.isVisible()
                and not dialog.isMinimized()
            )
        tabs.set_shelf_active(bool(visible))

    def _on_curve_shelf_visibility_changed(self, visible: bool) -> None:
        """浮窗隐藏/显示（含标题栏关闭）时同步旧按钮与胶囊勾选态。"""
        if not widget_alive(self):
            return
        # 胶囊同步必须在 btn 判空之前：替身宿主没有 curve_shelf_btn
        self._sync_shelf_capsule(visible=bool(visible))
        btn = getattr(self, "curve_shelf_btn", None)
        if btn is None:
            return
        btn.blockSignals(True)
        try:
            btn.setChecked(bool(visible))
        finally:
            btn.blockSignals(False)

    def curve_shelf_anchor_global(self):
        """胶囊右下角全局坐标；不可见或页签已销毁时返回 None（T3 落点用）。"""
        tabs = getattr(self, "plot_tabs", None)
        if tabs is None or not widget_alive(tabs):
            return None
        capsule = tabs.shelf_capsule
        if capsule is None or not widget_alive(capsule) or not capsule.isVisible():
            return None
        return capsule.mapToGlobal(capsule.rect().bottomRight())

    def _init_basic_config(self):
        # 构造期兜底（C4）：页创建前对这些字段的读写都落在 _bootstrap_state
        self._startup_constructing = True
        self._bootstrap_state: dict = {}
        #: 撤销 / 重做栈（需求 D2：深度 50）。必须早于顶栏按钮与快捷键注册。
        self.undo_stack = UndoStack(limit=DEFAULT_UNDO_LIMIT)
        self.pages: list[PlotPage] = []
        self._current_page: PlotPage | None = None
        #: MRU 上一激活页（T3 Ctrl+Tab 对比翻切）；关页时若命中则清空
        self._prev_page: PlotPage | None = None
        self._is_switching = False
        self._x_range_follow_enabled = True
        #: X 轴锁定的唯一权威（D5：不持久化，重启默认解锁）。所有入口只调
        #: set_x_axis_locked()；plot 级标志 pw._x_mouse_locked 由它广播/建图补种
        self._x_axis_locked = False
        self._locked_x_range: tuple[float, float] | None = None
        #: 延迟激活（parented 单次定时器；打包环境不用三参 singleShot）
        self._pending_activation: tuple[PlotPage, int] | None = None
        self._page_activation_timer = QTimer(self)
        self._page_activation_timer.setSingleShot(True)
        self._page_activation_timer.timeout.connect(self._run_pending_page_activation)

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._drop_event_filter_registered = False
        from src._version import get_version

        self.app_version = get_version()
        self.defaultTitle = f"{self.APP_DISPLAY_NAME} v{self.app_version}"

        if sys.platform == "darwin":
            if os.path.exists(ico_path):
                app_icon = QIcon(str(ico_path))
                app = QApplication.instance()
                app.setWindowIcon(app_icon)
                self.setWindowIcon(app_icon)

        elif sys.platform == "win32":
            if os.path.exists(ico_path):
                self.setWindowIcon(QIcon(str(ico_path)))

        self._update_title("")
        self._factor_default = 1
        self._offset_default = 0
        self.factor = self._factor_default
        self.offset = self._offset_default
        self._active_drag_container: PlotContainerWidget | None = None
        # 曲线暂存区单例（懒创建）：关闭 = 隐藏，条目保留
        self._curve_shelf_dialog = None
        self._curve_shelf_hint_shown = False

        self._baseline_density: float = 0.0
        self._global_max_density: float = 0.0

    def _load_window_context(self):
        _read_status = False
        # 绘图区的隐藏态**刻意不再从配置恢复**（作者定）：「隐藏绘图区」按钮已
        # 从主界面撤下入口，照旧读 hide_plot_area 就会出现"窗口开在绘图区看不见、
        # 界面上又没有按钮能显回来"的死路（只剩拖变量进图那条自动恢复）。
        # 机制本身留着：toggle_plot_btn / toggle_plot_area 全在，入口换地方即可。
        _hide_plot_area = False

        from src.ui.file_loader_manager import FileLoaderManager
        config_path = FileLoaderManager._resolve_config_path("config_dict.json")
        if config_path is not None and os.path.isfile(config_path):
            try:
                config_dict = FileLoaderManager.load_dict(config_path)
                layout_config_dict = config_dict.get("layout_config", {})
                _width = int(layout_config_dict.get("window_width", 0))
                _height = int(layout_config_dict.get("window_height", 0))
                _max_row = int(layout_config_dict.get("max_row", 0))
                _max_col = int(layout_config_dict.get("max_col", 0))
                _default_row = int(layout_config_dict.get("default_row", 0))
                _default_col = int(layout_config_dict.get("default_col", 0))
                _read_status = all(
                    x > 0 for x in (
                        _width, _height, _max_row, _max_col, _default_row, _default_col
                    )
                )
            except Exception as e:
                _widget_logger.warning("配置文件读取失败: %s", e)

        if _read_status:
            self._window_width_default = max(600, _width)
            self._window_height_default = max(400, _height)
            self.resize(self._window_width_default, self._window_height_default)
            self._plot_row_max_default = max(1, _max_row)
            self._plot_col_max_default = max(1, _max_col)
            self._plot_row_current = max(1, min(_default_row, _max_row))
            self._plot_col_current = max(1, min(_default_col, _max_col))
        else:
            CANDIDATES = [
                (1920, 1080),
                (1600, 900),
                (1366, 768),
                (1280, 720),
                (1024, 600),
                (800, 600),
                (640, 480),
            ]

            def best_resolution() -> tuple[int, int]:
                desk = QApplication.primaryScreen().size()
                for w, h in sorted(CANDIDATES, key=lambda t: t[0] * t[1], reverse=True):
                    if w < desk.width() * (1 - SCREEN_WIDTH_MARGIN) and h < desk.height() * (1 - SCREEN_HEIGHT_MARGIN):
                        return w, h
                return desk.width(), desk.height()

            self._window_width_default, self._window_height_default = best_resolution()
            self.resize(self._window_width_default, self._window_height_default)
            self._plot_row_max_default = PLOT_ROW_MAX_DEFAULT
            self._plot_col_max_default = PLOT_COL_MAX_DEFAULT
            self._plot_row_current = PLOT_ROW_CURRENT_DEFAULT
            self._plot_col_current = PLOT_COL_CURRENT_DEFAULT

        self._hide_plot_area = _hide_plot_area

    def _init_data_state(self):
        self.loaded_path = ""
        self._last_open_dir: str | None = None
        self.loader = None
        self.var_names = None
        self.units = None
        self.time_channels_infos = None
        self.data = None
        self.data_validity = None
        self._is_loading_new_data = False
        #: 动作闸门的输入由 FileLoaderManager.set_button_status 提交。
        self._analysis_actions_available = False
        self._asset_actions_available = False
        # file_loader_manager._restore_cursor_state_after_reload 等延迟回调靠它
        # 判断主窗口是否已在退出：缺这行时 getattr(..., False) 恒假，守卫空转
        self._is_being_destroyed = False
        # P1-J：模板/auto-save 的标记区恢复标志（PlotConfigManager.apply_config
        # 置位，_post_activation 在视图对齐后消费开启标记区）
        self._pending_mark_region_restore = False

        self._data_version = 0
        self._source_filter_state = SourceFilterState()
        self._source_filter_popup = None
        self._pending_crosshair_x = None
        self._crosshair_update_timer = QTimer(self)
        self._crosshair_update_timer.setSingleShot(True)

        self._filter_debounce_timer = QTimer(self)
        self._filter_debounce_timer.setSingleShot(True)

        self.data_table_geometry = None
        self.mark_stats_geometry = None
        self.time_correction_geometry = None
        self.var_info_geometry = None
        self._mark_stats_dirty = False
        self._mark_stats_timer = QTimer(self)
        self._mark_stats_timer.setSingleShot(True)
        self._is_syncing_crosshair = False
        self._is_syncing_mark_region = False
        self._last_template_name = ""
        self._last_template_desc = ""

        self.value_cache: OrderedDict = OrderedDict()
        self._enum_text_maps: dict = {}
        # 变量信息窗口的统计结果缓存（min/max/mean/std 及 NaN/Inf/有效样本计数）。
        # 只缓存统计不缓存元数据：实测元数据六组全属性仅 98.9 μs（纯内存零 I/O），
        # 而统计需 18.8 ms（776 MB .mf4 的 428k 点通道），相差 190 倍。
        # 单条约 150 字节，上限 512 条共 77 KB，相比 _signal_cache 单条 1.7 MB 可忽略。
        # 失效双保险：_release_old_data 显式清空 + 每条自带 generation 校验。
        self.var_stats_cache: dict = {}

    def _init_central_widget(self):
        central = QWidget()
        central.setAutoFillBackground(True)
        pal = central.palette()
        # pal.setColor(central.backgroundRole(), QColor(255, 255, 255))
        central.setPalette(pal)
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)

        self.main_splitter = RailSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setHandleWidth(5)
        self.main_splitter.setChildrenCollapsible(False)

        self.var_table_default_width = 280
        self.var_table_user_adjusted = False

        self.main_splitter.splitterMoved.connect(self._on_splitter_moved)
        self._splitter_ready = False
        self._pending_splitter_adjustment = False

    def _init_left_panel(self):
        left_widget = QWidget(self.main_splitter)
        # D1：内容页 / 细边栏页用 QStackedLayout 切换，splitter 子控件数不变
        # （折叠只动 sizes，不碰窗口几何）。内容页承载原 QVBoxLayout 整体。
        left_stack = QStackedLayout(left_widget)
        left_stack.setContentsMargins(0, 0, 0, 0)
        content = QWidget(left_widget)
        left_layout = QVBoxLayout(content)
        left_layout.setContentsMargins(5, 0, 5, 0)

        title_layout = QHBoxLayout()
        # 上边距 2px：与右侧 top_bar.setContentsMargins(0, 2, 5, 2) 同口径，
        # 按钮顶边落在 y=2，与右侧顶栏同线（行高 = 2 + 28 + 间距2 = 32）。
        title_layout.setContentsMargins(0, 2, 0, 0)
        # 间距显式钉 2：与右侧 top_bar.setSpacing(2) 同口径。
        # 不显式设置时 Qt 解析出的 effective spacing 依赖平台默认
        # （macOS Fusion=2，Windows 可能是 6），会让
        # LEFT_HEADER_COMPACT_WIDTH 的推导失效。
        title_layout.setSpacing(2)

        left_layout_title = QLabel("变量列表", left_widget)
        font = left_layout_title.font()
        font.setBold(True)
        left_layout_title.setFont(font)
        title_layout.addWidget(left_layout_title)

        title_layout.addStretch(1)

        # D1/D-a P1：折叠入口在标题行最右（? 之后，addWidget 见下）。
        # F3：与 rail » 同族矢量双 chevron。副作用提示进 tooltip：折叠后
        # 变量搜索/拖变量进图不可用、导入按钮看不见，导入文件可用 Ctrl+O。
        # 壳改为与右侧顶栏同一个描边壳变体：原生 mac 大按钮（32px 高）会让
        # 整行撑到 44px，与右侧 32px 顶栏错位（实测）。
        self.var_collapse_btn = _VarCollapseChip(content)
        # 构造器里的 tooltip 是占位短文案，这里覆盖成完整文案
        # （test_var_pane_rail.py:422-423 依赖 Ctrl+B 与 Ctrl+O）。
        self.var_collapse_btn.setToolTip(
            "折叠变量区 (Ctrl+B)\n折叠后变量搜索/拖拽不可用；导入文件可用 Ctrl+O"
        )
        # addWidget 在 ? 之后（D-a P1：标题行最右），见下

        # 「多开」：图标 + 文字，与右侧顶栏同款（newwin ＝ 方框 + 右上外侧加号）。
        # 带文字 → Preferred 策略，窄栏下可被压缩（配合 compact 降级）。
        self.clone_btn = SoftBarButton(
            "多开",
            "newwin",
            "启动一个新的独立实例（不复制当前数据）",
            parent=left_widget,
        )
        title_layout.addWidget(self.clone_btn)
        self.clone_btn.setVisible(True)

        # 「？」纯图标钮：宽度即语义（rail 同宽 28），fixed=True 不被压缩。
        self.help_btn_small = SoftBarButton(
            "",
            "help",
            "帮助文档",
            width=VAR_PANE_RAIL_WIDTH,
            fixed=True,
            parent=left_widget,
        )
        title_layout.addWidget(self.help_btn_small)

        # D-a P1（拍板）：折叠入口放标题行**最右**（? 之后）——VS Code/
        # JetBrains 同口径，视图控制贴着它操纵的 splitter 边界，不混进
        # 「多开/?」动作组中间
        title_layout.addWidget(self.var_collapse_btn)

        left_layout.addLayout(title_layout)

        # 原先这里常驻一条 BLF 数据库状态横幅（44px）：已整体搬进状态栏 CAN 段
        # 与抽屉（§6）—— 左栏是分析区，最贵的一屏不该被与「变量」无关的状态条
        # 占用。banner 现在从构造起就是 CAN 抽屉的固定头部行（_init_status_bar 末）。

        self.filter_input = QLineEdit(left_widget)
        self.filter_input.setPlaceholderText("输入变量名关键词（空格分隔）")
        self.filter_input.textChanged.connect(self.filter_variables)
        left_layout.addWidget(self.filter_input)

        self.unit_filter_input = QLineEdit(left_widget)
        self.unit_filter_input.setPlaceholderText("输入单位关键词（空格分隔）")
        self.unit_filter_input.textChanged.connect(self.filter_variables)

        # 筛选入口与单位关键词同属“缩小列表”，放在输入行左侧；
        # 取代旧的 setContentsMargins(60,...) 视觉缩进，顺带利用该空白。
        unit_row = QHBoxLayout()
        unit_row.setContentsMargins(0, 0, 0, 0)
        unit_row.setSpacing(5)
        self.source_filter_btn = _FunnelChip(left_widget)
        self.source_filter_btn.setFixedSize(
            28, max(22, self.unit_filter_input.sizeHint().height())
        )
        self.source_filter_btn.clicked.connect(self.open_source_filter_popup)
        unit_row.addWidget(self.source_filter_btn, 0)
        unit_row.addWidget(self.unit_filter_input, 1)
        left_layout.addLayout(unit_row)

        button_layout = QHBoxLayout()
        button_layout.setContentsMargins(0, 0, 0, 0)

        self.load_btn = QPushButton("导入数据文件", left_widget)

        self.reload_btn = QPushButton("重载", left_widget)

        # 原先这里还有「CAN 数据库…」按钮：只撤入口、不撤实现，能力换成
        # 状态栏 CAN 段 + 抽屉页脚「重选数据库…」（§6），选库框原样保留。

        # 数据文件动作归一行；筛选入口在单位行（纯图标），不再占按钮位。
        button_layout.addWidget(self.load_btn, 3)
        button_layout.addWidget(self.reload_btn, 1)

        left_layout.addLayout(button_layout)
        self.list_widget = MyTableWidget(left_widget)
        left_layout.addWidget(self.list_widget)

        # R5 信息条：单选显示来源，多选显示条数与单位一致性
        self.var_info_label = _ElidedLabel(left_widget)
        self.var_info_label.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY}; font-size: 11px; padding: 0 2px;"
        )
        self.var_info_label.setMinimumHeight(15)
        left_layout.addWidget(self.var_info_label)
        self.list_widget.itemSelectionChanged.connect(
            self._update_variable_info
        )

        # 原先这一行还有「日志」按钮，已撤（作者定）：底部状态栏右端有同名的
        # 日志段，两个入口指向同一个 show_log_window。
        #
        # 「隐藏绘图区」按作者定的口径**只撤入口、留功能**：控件照建、toggled
        # 照接（见 _connect_signals），但不进布局也不显示，将来安到别处只需
        # addWidget + setVisible(True)。刻意不"塞进布局再 hide"：整行即便高度
        # 归零，left_layout 那 2 px 间距仍会为它排一排，变量列表白少一行的位置。
        self.toggle_plot_btn = QPushButton("隐藏绘图区", content)
        self.toggle_plot_btn.setCheckable(True)
        self.toggle_plot_btn.setVisible(False)
        left_layout.setSpacing(2)
        left_stack.addWidget(content)
        # 细边栏页：QStackedLayout 自动隐藏非当前页，不会以未布局子控件
        # 身份在 (0,0) 冒出来（同 curve_shelf_btn 的教训）
        self.var_pane_rail = VarPaneRail(left_widget)
        left_stack.addWidget(self.var_pane_rail)
        left_stack.setCurrentIndex(0)
        self.left_widget = left_widget
        self._var_pane_stack = left_stack
        self._var_pane_collapsed = False
        # 折叠时的宽度记忆：折叠瞬间取当前 sizes[0]，用户拖过 splitter 的
        # 宽度自然优先（拖动会实时改 sizes）
        self._var_pane_saved_width = self.var_table_default_width
        # 首次折叠播报带副作用提示（会话内一次），之后的折叠只报常规文案
        self._var_pane_collapse_announced = False

        self._plot_area_visible = True
        self._saved_geometry = None
        self._saved_splitter_sizes = None
        self._was_maximized = False
        self._was_fullscreen = False

    def _make_top_bar_separator(self) -> QWidget:
        """顶部条文档区内部的 1px 竖线（页面 / 历史 / 输出分组）。"""

        line = QWidget(self.plot_widget)
        line.setFixedSize(1, 18)
        line.setAutoFillBackground(True)
        palette = line.palette()
        palette.setColor(line.backgroundRole(), QColor(theme.SEP_ON_BAR))
        line.setPalette(palette)
        return line

    def _top_bar_expanded_width(self) -> int:
        """顶部条展开态所需宽度（含 32px 余量）：窄窗折叠的判据。

        口径与计划 §5 第 2 笔一致：全部控件的展开宽 + 按钮间距 + margins，
        再加 32px 余量。发丝线与右 margin 也要算进去，否则阈值会偏乐观
        几个像素，窄窗下顶栏会被挤压。
        """

        layout = self._top_bar_layout
        total = 0
        for index in range(layout.count()):
            item = layout.itemAt(index)
            widget = item.widget()
            if widget is None:
                continue  # 弹性占位（stretch）不占展开宽
            if isinstance(widget, RibbonButton):
                total += widget.expanded_width()
            else:
                total += widget.sizeHint().width()
        total += layout.spacing() * max(0, layout.count() - 1)
        margins = layout.contentsMargins()
        total += margins.left() + margins.right()
        return total + 32

    def _sync_top_bar_compact(self) -> None:
        """绘图区不够宽时把顶部条收成图标态（先收标签，不裁按钮）。"""

        buttons = getattr(self, "_top_bar_buttons", None)
        if not buttons:
            return
        plot_widget = getattr(self, "plot_widget", None)
        if plot_widget is None or not widget_alive(plot_widget):
            return
        compact = plot_widget.width() < self._top_bar_expanded_width()
        for button in buttons:
            button.set_compact(compact)
        # 改完宽度要立刻重排父布局，否则这一帧按钮还占着旧槽位、互相叠压。
        layout = getattr(self, "_top_bar_layout", None)
        if layout is not None:
            layout.activate()

    def _schedule_top_bar_compact(self) -> None:
        """折叠判定的宽度依赖绘图区，而绘图区是分隔条子控件：

        父窗口 resizeEvent 里 plot_widget.width() 还是上一轮的旧值（分隔条
        要等本轮布局才重排子控件），照旧值判定会在启动后停在错误的折叠态。
        故一律延到下一轮事件循环再判定。
        """

        QTimer.singleShot(0, self._sync_top_bar_compact)

    def _sync_left_header_compact(self) -> None:
        """左栏被拖窄时把「多开」收成纯图标。

        延到下一轮事件循环再判宽度：父窗口 resizeEvent 里分隔条子控件的
        宽度还是上一轮的旧值（要等本轮布局才重排），照旧值判定会停在
        错误的折叠态 —— 与 _schedule_top_bar_compact 同一口径。
        """

        clone = getattr(self, "clone_btn", None)
        if clone is None or not widget_alive(clone):
            return
        if getattr(self, "_var_pane_collapsed", False):
            return
        pane = getattr(self, "left_widget", None)
        if pane is None or not widget_alive(pane):
            return
        # 读 left_widget.width()（布局后的真实左栏宽），**不读
        # main_splitter.sizes()[0]**：折叠态 sizes[0] 是 rail 的 28px，
        # 与展开态左栏宽不是同一口径，会误判。
        clone.set_compact(pane.width() < LEFT_HEADER_COMPACT_WIDTH)

    def _schedule_left_header_compact(self) -> None:
        QTimer.singleShot(0, self._sync_left_header_compact)

    def _init_right_panel(self):
        self.plot_widget = QWidget(self.main_splitter)
        root_layout = QVBoxLayout(self.plot_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        top_bar = QHBoxLayout()
        # 上下各留 2px：按钮既不贴窗口上沿，也不压到页签栏顶边的「当前页
        # 强调线」（该线画在页签顶边，间距 0 时会被读成按钮边框的一部分）。
        # 按钮高 28px ＋ 上下留白，行高仍是 32px，绘图区一像素不少。
        top_bar.setContentsMargins(0, 2, 5, 2)
        # 按钮间距 2px：自绘壳还内缩 2px（给焦点环留外圈），layout 的 2px
        # 在视觉上就是 6px 白；原 4px 间距看起来有 8px，7 枚排一排偏松。
        top_bar.setSpacing(2)

        # 「时间修正」按钮已撤（作者定）：它与状态栏中段的 x 轴抽屉共用
        # layout_manager.apply_time_correction，对绘图的作用完全同源，而抽屉还
        # 多频率输入、预设档位与应用前预览。对话框本体
        # （layout_manager.open_time_correction_dialog）按口径留着，只是暂无入口。
        # 「清空当前页」入口已迁到页签右键菜单（§5 第 3 笔）：控件保留但隐藏，
        # 既有 e2e 仍可点它验证清页语义（撤入口不撤实现）。
        self.clear_all_plots_btn = QPushButton("清空当前页", self.plot_widget)
        self.clear_all_plots_btn.setToolTip(
            "清空当前页的所有子图；有曲线或失效占位时二次确认"
        )
        self.clear_all_plots_btn.hide()

        # ---- 文档区：页面组（行列 / 重排 / 模板），模板带下拉菜单。 ----
        self.grid_layout_btn = RibbonButton(
            "行列",
            "grid",
            "设置本页可见行列，不改动已有图 (Ctrl+L)",
            parent=self.plot_widget,
        )
        top_bar.addWidget(self.grid_layout_btn)

        # 「重排」是唯一入口（open_plot_arrange_dialog）：右键菜单的同名项
        # 已撤，低频布局操作不再占用菜单。
        self.arrange_btn = RibbonButton(
            "重排",
            "arrange",
            "重排本页子图：按当前行列重新摆放，提交前可预览",
            parent=self.plot_widget,
        )
        top_bar.addWidget(self.arrange_btn)

        self._template_menu_btn = RibbonButton(
            "模板",
            "template",
            "保存为模板 / 模板管理器",
            parent=self.plot_widget,
        )
        self._template_menu = QMenu(self._template_menu_btn)
        self._template_menu_act_quick = None
        self._template_menu_act_save = self._template_menu.addAction("保存为模板")
        self._template_menu_act_save.triggered.connect(self.save_current_as_template)
        self._template_menu_act_mgr = self._template_menu.addAction("模板管理器")
        self._template_menu_act_mgr.triggered.connect(self.open_template_manager)
        self._template_menu.aboutToShow.connect(self._refresh_template_menu)
        self._template_menu_btn.setMenu(self._template_menu)
        top_bar.addWidget(self._template_menu_btn)

        # 页面组与历史组之间的 1px 发丝线。
        top_bar.addWidget(self._make_top_bar_separator(), 0, Qt.AlignmentFlag.AlignVCenter)

        # ---- 文档区：历史组（撤销 / 重做）：bar 变体 + 无文字。 ----
        #
        # 变体口径 2026-12-08 由作者拍板（对比图 tmp/2026-12-08/demo_shell_variants.png）：
        # 原先用 status 变体（裸图标、无壳），与顶栏其余按钮不是一族；改 bar 变体
        # 后两枚带上与顶栏其余按钮同款的「白底 + 1px 灰边圆角壳」。
        #
        # with_text=False：bar 变体走 _apply_bar_width 的固定宽分支 → 宽仍是
        # COMPACT_WIDTH(30)，顶栏不因标签多占位置，窄窗折叠阈值不受影响。
        # 变体本身已带 icon_size = BAR_ICON_SIZE(20) 与
        # setFixedHeight(BAR_BUTTON_HEIGHT(28))，无需手写覆盖。
        #
        # 禁用态仍是裸灰字形、无壳：bar 变体的 disabled 分支不画壳（顶栏既有
        # 规则：未加载数据时不摆一排空框）。
        self._undo_btn = RibbonButton(
            "",
            "undo",
            "没有可撤销的操作",
            variant="bar",
            with_text=False,
            parent=self.plot_widget,
        )
        self._undo_btn.clicked.connect(self.undo_last_action)
        top_bar.addWidget(self._undo_btn)
        self._redo_btn = RibbonButton(
            "",
            "redo",
            "没有可重做的操作",
            variant="bar",
            with_text=False,
            parent=self.plot_widget,
        )
        self._redo_btn.clicked.connect(self.redo_last_action)
        top_bar.addWidget(self._redo_btn)

        # 历史组与输出组之间的 1px 发丝线。
        top_bar.addWidget(self._make_top_bar_separator(), 0, Qt.AlignmentFlag.AlignVCenter)

        # ---- 文档区：输出组（低频）：导出独立成簇。 ----
        self._export_btn_tooltip = (
            "打开导出工作台：设定画布尺寸、版式与文字大小，导出 PNG / SVG"
            f"（{self._shortcut_text('Ctrl+Shift+E')}）"
        )
        self.export_btn = RibbonButton(
            "导出",
            "export",
            self._export_btn_tooltip,
            parent=self.plot_widget,
        )
        self.export_btn.clicked.connect(lambda: self.open_export_workbench())
        top_bar.addWidget(self.export_btn)

        # 文档区与视图区之间的弹性留白：视图组整体右对齐。
        top_bar.addStretch(1)

        # ---- 视图区（高频，右对齐）：游标 / 统计 / 调Y / 全览。 ----
        self.cursor_btn = RibbonButton(
            "游标",
            "cursor",
            "切换游标显示 (Ctrl+R)",
            parent=self.plot_widget,
        )
        self.cursor_btn.setCheckable(True)
        top_bar.addWidget(self.cursor_btn)

        self.cursor_values_hidden = False
        self.cursor_mode = "1 free cursor"
        self.pinned_x_values = []

        self.mark_region_btn = RibbonButton(
            "统计",
            "mark",
            "切换区间统计：拖动区间查看均值、斜率等指标 (Ctrl+T)",
            parent=self.plot_widget,
        )
        self.mark_region_btn.setCheckable(True)
        top_bar.addWidget(self.mark_region_btn)

        self.auto_y_btn = RibbonButton(
            "调Y",
            "yaxis",
            "自动调节Y轴范围 (Ctrl+Y)",
            parent=self.plot_widget,
        )
        top_bar.addWidget(self.auto_y_btn)

        self.auto_range_btn = RibbonButton(
            "全览",
            "fit",
            "全览：按全部可见曲线适配 XY 轴 (Ctrl+Shift+Y)",
            parent=self.plot_widget,
        )
        top_bar.addWidget(self.auto_range_btn)

        # 曲线暂存区：入口已迁到页签栏右端 36×20 胶囊（方案 A）；
        # 旧按钮始终创建以兼容既有测试/回滚，仅在开关关闭时才放进工具栏。
        self.curve_shelf_btn = QPushButton("暂存区", self.plot_widget)
        self.curve_shelf_btn.setCheckable(True)
        self.curve_shelf_btn.setToolTip(
            "曲线暂存区：把图例/变量列表中的曲线拖进来，再拖到目标绘图区"
        )

        if _SHELF_CAPSULE_ENTRY:
            # 撤入口不撤实现：按钮仍是 toggle 槽的兼容入口（既有测试/回滚用），
            # 但必须 hide——不 hide 会以未布局子控件身份在 (0,0) 冒出来
            self.curve_shelf_btn.hide()
        else:
            top_bar.addWidget(self.curve_shelf_btn)

        # 窄窗折叠用：只收这 8 枚文字按钮的标签；顺序不代表视觉顺序，
        # 元组只服务折叠/遍历，顶栏真实顺序看 layout。
        self._top_bar_buttons = (
            self.grid_layout_btn,
            self.arrange_btn,
            self._template_menu_btn,
            self.cursor_btn,
            self.mark_region_btn,
            self.auto_y_btn,
            self.auto_range_btn,
            self.export_btn,
        )
        self._top_bar_layout = top_bar

        root_layout.addLayout(top_bar)

        # 绘图页标签容器：首个页与后续页都挂在 tab 栈里（§4.4）
        self.plot_tabs = PlotTabsWidget(self.plot_widget)
        self.plot_tabs.new_page_requested.connect(self.new_page)
        self.plot_tabs.close_page_requested.connect(self._on_tab_close_requested)
        self.plot_tabs.rename_page_requested.connect(self._on_tab_rename_requested)
        self.plot_tabs.duplicate_page_requested.connect(
            self._on_duplicate_page_requested
        )
        self.plot_tabs.close_other_pages_requested.connect(self._close_other_pages)
        self.plot_tabs.close_right_pages_requested.connect(self._close_right_pages)
        self.plot_tabs.set_tab_info_provider(self._tab_tooltip_text)
        self.plot_tabs.set_page_list_provider(self._page_directory_entries)
        self.plot_tabs.page_selected.connect(
            lambda index: self.activate_page(self.page_at_tab(index))
        )
        self.plot_tabs.shelf_toggle_requested.connect(self.toggle_curve_shelf)
        self.plot_tabs.shelf_drop_requested.connect(self._on_shelf_capsule_drop)
        self.plot_tabs.shelf_drag_hovered.connect(self._on_shelf_capsule_hover)
        self.plot_tabs.tabBar().tabMoved.connect(self._on_tab_moved)
        self.plot_tabs.currentChanged.connect(self._on_current_changed)
        root_layout.addWidget(self.plot_tabs, 1)

        # 首个 PlotPage：页容器承载 QGridLayout；「＋」在未加载数据时禁用（D-D）
        first_page = self._create_page(parent=self.plot_tabs, make_current=False)
        self.plot_tabs.blockSignals(True)
        try:
            self.plot_tabs.addTab(first_page.widget, first_page.title)
        finally:
            self.plot_tabs.blockSignals(False)
        self._current_page = first_page
        self.plot_tabs.setCurrentIndex(0)
        self._schedule_page_activation(first_page)

        self.main_splitter.addWidget(self.left_widget)
        self.main_splitter.addWidget(self.plot_widget)
        # D-c：手柄 tooltip 动词化（折叠态文案由 set_var_pane_collapsed 同步）
        self.main_splitter.handle(1).setToolTip("双击折叠变量区 / 拖动调整宽度")

        self.main_splitter.setSizes([self.var_table_default_width, 800])

        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)

        main_layout = self.centralWidget().layout()
        main_layout.addWidget(self.main_splitter)
        QTimer.singleShot(0, self._ensure_splitter_ready)

        self.placeholder_label = QLabel("请导入 CSV 文件以查看数据", self._current_page.widget)
        self.placeholder_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder_label.setStyleSheet(
            f"font-size: 24px; color: {theme.TEXT_SECONDARY};"
        )
        self._current_page.plot_layout.addWidget(self.placeholder_label, 0, 0)

        self.drop_overlay = DropOverlay(self.centralWidget())
        self.drop_overlay.lower()
        self.drop_overlay.hide()

        app = QApplication.instance()
        if app:
            app.installEventFilter(self)
            self._drop_event_filter_registered = True

        if self._hide_plot_area:
            self.toggle_plot_btn.setChecked(True)
            self.toggle_plot_btn.setText("显示绘图区")
            self._plot_area_visible = False
            self.plot_widget.hide()

            # 记录 splitter 原始尺寸并压缩右侧
            self._saved_splitter_sizes = self.main_splitter.sizes()
            self.main_splitter.setChildrenCollapsible(True)
            self.main_splitter.setSizes([self.main_splitter.width(), 0])

        self.saved_mark_range = None
        self.mark_stats_window = None

        self._cursor_shortcut = QShortcut(QKeySequence("Ctrl+R"), self.plot_widget)
        self._cursor_shortcut.activated.connect(self._on_cursor_shortcut)

        self._auto_y_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self.plot_widget)
        self._auto_y_shortcut.activated.connect(self._on_auto_y_shortcut)

        self._auto_range_shortcut = QShortcut(QKeySequence("Ctrl+Shift+Y"), self.plot_widget)
        self._auto_range_shortcut.activated.connect(self._on_auto_range_shortcut)

        self._x_lock_shortcut = QShortcut(QKeySequence("Ctrl+Shift+X"), self)
        self._x_lock_shortcut.activated.connect(self._on_x_lock_shortcut)

        self._mark_region_shortcut = QShortcut(QKeySequence("Ctrl+T"), self.plot_widget)
        self._mark_region_shortcut.activated.connect(self._on_mark_region_shortcut)

        self._export_workbench_shortcut = QShortcut(QKeySequence("Ctrl+Shift+E"), self)
        self._export_workbench_shortcut.activated.connect(
            self._on_export_workbench_shortcut
        )

        self._open_file_shortcut = QShortcut(QKeySequence("Ctrl+O"), self)
        self._open_file_shortcut.activated.connect(self._on_open_file_shortcut)

        self._shelf_shortcut = QShortcut(QKeySequence("Ctrl+Shift+S"), self)
        self._shelf_shortcut.activated.connect(self._toggle_curve_shelf_shortcut)

        # 绘图页切换（T3）：顺序切页 + MRU 对比翻切，窗口级快捷键
        self._page_prev_shortcut = QShortcut(QKeySequence("Ctrl+PgUp"), self)
        self._page_prev_shortcut.activated.connect(lambda: self._activate_neighbor_page(-1))
        self._page_next_shortcut = QShortcut(QKeySequence("Ctrl+PgDown"), self)
        self._page_next_shortcut.activated.connect(lambda: self._activate_neighbor_page(1))
        # macOS 上 Qt 把 Ctrl+Tab 映射为 ⌘⇥（被系统截走，应用收不到）→
        # 用 MetaModifier 绑物理 ⌃⇥（VSCode mac 同口径）；其余平台 Ctrl+Tab
        if sys.platform == "darwin":
            mru_seq = QKeySequence(Qt.MetaModifier | Qt.Key_Tab)
            mru_back_seq = QKeySequence(
                Qt.MetaModifier | Qt.ShiftModifier | Qt.Key_Tab
            )
        else:
            mru_seq = QKeySequence("Ctrl+Tab")
            mru_back_seq = QKeySequence("Ctrl+Shift+Tab")
        self._page_mru_shortcut = QShortcut(mru_seq, self)
        self._page_mru_shortcut.activated.connect(self._toggle_mru_page)
        self._page_mru_back_shortcut = QShortcut(mru_back_seq, self)
        self._page_mru_back_shortcut.activated.connect(self._toggle_mru_page)

        # D2/D4：变量区折叠双态切换 / 聚焦变量名搜索框（折叠态自动展开）。
        # 窗口级绑定；Ctrl+F 与对话框域的 StandardKey.Find 不冲突（各属其窗）
        self._var_pane_shortcut = QShortcut(QKeySequence("Ctrl+B"), self)
        self._var_pane_shortcut.activated.connect(self._on_var_pane_shortcut)
        self._var_search_shortcut = QShortcut(QKeySequence("Ctrl+F"), self)
        self._var_search_shortcut.activated.connect(self._on_var_search_shortcut)

        # 撤销 / 重做快捷键（需求 v0.7 §5.5）。
        #
        # 键位：字面量 "Ctrl+Z" / "Ctrl+Shift+Z"。Qt 在 macOS 上把 Ctrl 映射为
        # ⌘，故实际触发键是 ⌘Z / ⇧⌘Z，与需求写的 tooltip「（⌘Z）」一致；
        # 不用 Qt.MetaModifier（那是物理 ⌃ 键），仓库只在 MRU 那处用它 ——
        # 原因是 ⌘Tab 被系统截走，⌘Z 不存在这种拦截。
        #
        # 上下文用 ApplicationShortcut：变量编辑器是非模态独立 Tool 窗口，
        # 窗口级快捷键在它聚焦时不触发。文本控件聚焦时由 handler 白名单让位。
        self._undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self._undo_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._undo_shortcut.activated.connect(self._on_undo_shortcut)
        self._redo_shortcut = QShortcut(QKeySequence("Ctrl+Shift+Z"), self)
        self._redo_shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
        self._redo_shortcut.activated.connect(self._on_redo_shortcut)

    # ------------------------------------------------------------------
    # 状态栏：常驻四块 —— 文件段 / x 轴段（可点开抽屉）/ 消息区 / 日志入口
    # ------------------------------------------------------------------
    def _edge_spacer(self, width: int = 4) -> QWidget:
        """状态栏两端留白：macOS / Win11 的窗口圆角会切掉贴边的文字。"""
        spacer = QWidget()
        spacer.setFixedWidth(width)
        return spacer

    def _vline_separator(self) -> QFrame:
        """段间竖线：Plain 单笔 + 指定色，只画一条线。

        ``Shadow.Sunken`` 会把这条线交给平台样式画成"暗 + 亮"两笔的 3D 凹槽：
        实测（offscreen/Fusion）单元格 x=[150,153) 里 150=#9f9f9f、151=#ffffff
        两列都有墨迹，且落在单元格左沿 —— 状态栏只有 22 px 高，凹槽两笔加上
        Windows 高 DPI 缩放就是肉眼看到的"细-粗-细"三条、还不居中。
        ``Plain`` 走 ``qDrawPlainLine``，一笔、画在单元格正中（实测间隙
        [85,100) → 线在 x=92，与间隙中心重合）。

        颜色取 ``foregroundRole()``（即 ``QPalette.WindowText``）：QFrame 画
        Plain 线用的就是这一项，实测设 ``Text`` 无效仍是 #000000，设
        ``WindowText`` 才生效。不用样式表是为了不把 ``QFrame`` 的选择器
        波及到内部子控件（见 theme.panel_style 的同类说明）。
        """
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setFrameShadow(QFrame.Shadow.Plain)
        line.setLineWidth(1)
        palette = line.palette()
        palette.setColor(line.foregroundRole(), QColor(theme.SEP_ON_BAR))
        line.setPalette(palette)
        return line

    def _init_status_bar(self):
        status_bar = _ElideStatusBar(self)
        status_bar.setSizeGripEnabled(False)
        # 关掉样式给状态栏每个 item 画的边框。
        #
        # Windows 样式会在 item 之间的 6 px 间隙里画一对明暗边框（实测：
        # "变量 ↔ x轴" 那 15 px 间隙里有 5 列墨迹、其中 3 条比背景暗，
        # "csv" 左边还有 2 条），于是我们那一根 _vline_separator 被夹在中间，
        # 看起来像三条竖线。``QStatusBar::item { border: none; }`` 是治这个
        # 症状的惯用规则，实测三个区间收敛到 0 / 1 / 1 条。
        #
        # 作用域只有这条状态栏；macOS/Fusion 本来就不画这些边框，实测加与不加
        # 整条栏 0 像素变化。代价是这里从此带一份样式表，P2-6 全局色板
        # token 化时要一并收编。
        status_bar.setStyleSheet("QStatusBar::item { border: none; }")
        self.setStatusBar(status_bar)

        status_bar.addWidget(self._edge_spacer())

        self._file_segment = _StatusSegment(
            "未加载文件", tip="加载数据文件后，点击这里查看文件信息"
        )
        self._file_segment.clicked.connect(self._open_file_info_drawer)
        status_bar.addWidget(self._file_segment)

        self._axis_segment = _StatusSegment("x轴：—", tip="点击设置 x 轴采样频率与偏移")
        self._axis_segment.clicked.connect(self._open_axis_drawer)
        self._axis_segment.hide()
        #: 锁定态（L3）会把段文字染钴蓝加粗，解锁时还原这份默认色
        self._axis_segment_default_color = self._axis_segment.palette().color(
            QPalette.ColorRole.WindowText
        )

        self._segment_separator = self._vline_separator()
        self._segment_separator.hide()
        status_bar.addWidget(self._segment_separator)

        status_bar.addWidget(self._axis_segment)

        # CAN 段：紧接 x 轴段之后 —— normal 区的最后一个，窗口压窄时天然最先
        # 该被收纳（§6.3）。文案由 _update_can_db_ui 写；非 BLF 数据源时与
        # 自己的分隔符成组隐藏。分隔符必须新起实例：_segment_separator 是
        # x 轴段专用的，两段共用一条线会让显隐分组错乱。
        self._can_segment = _StatusSegment(
            "CAN：—", tip="点击查看 CAN 数据库与未匹配报文"
        )
        self._can_segment.clicked.connect(self._open_can_drawer)
        self._can_segment.hide()
        self._can_segment_text = ""

        self._can_segment_separator = self._vline_separator()
        self._can_segment_separator.hide()
        status_bar.addWidget(self._can_segment_separator)
        status_bar.addWidget(self._can_segment)

        self._plot_add_pending_label = QLabel("")
        self._plot_add_pending_label.setObjectName("plot_add_pending")
        self._plot_add_pending_label.setToolTip("")
        self._plot_add_pending_label.hide()
        status_bar.addPermanentWidget(self._plot_add_pending_label)

        self._message_text = ""
        self._message_level = "info"
        self._message_label = QLabel("")
        status_bar.addPermanentWidget(self._message_label)

        # 日志前的竖线与消息同进退：_message_label 空闲时是常驻空标签
        # （实测仍占一个 7 px 单元格），线一直亮着就成了右边一条左边没内容的
        # 孤线。跟着消息显隐，和 _segment_separator 跟着 x 轴段显隐同一套逻辑。
        self._log_separator = self._vline_separator()
        self._log_separator.hide()
        status_bar.addPermanentWidget(self._log_separator)
        self._log_segment = _StatusSegment("日志", tip="打开日志窗口")
        self._log_segment.clicked.connect(self.show_log_window)
        status_bar.addPermanentWidget(self._log_segment)

        status_bar.addPermanentWidget(self._edge_spacer())

        self._status_busy = False
        self._cursor_overridden = False
        self._load_elapsed_started = 0.0
        self._loading_path = ""
        self._last_load_elapsed = None
        self._file_info_drawer = None
        self._file_detail_dialog = None
        self._axis_drawer = None
        self._load_elapsed_timer = QTimer(self)
        self._load_elapsed_timer.setInterval(self.LOAD_ELAPSED_TICK_MS)
        self._load_elapsed_timer.timeout.connect(self._tick_load_elapsed)
        self._message_hide_timer = QTimer(self)
        self._message_hide_timer.setSingleShot(True)
        self._message_hide_timer.timeout.connect(self.clear_status_message)

        # CAN 抽屉开机即建（§6.4）：_handle_cli_args 在 __init__ 里就会走
        # load_csv_file → _update_can_db_ui 摸段与 banner，晚建一步就静默不更新；
        # banner 必须从构造起就是它的子控件 —— 先无 parent、开抽屉时才 setParent
        # 会在桌面上浮一条 44px 彩条，而 isHidden() 断言看不见这一形态。
        self._can_db_drawer = CanDbDrawer(self)
        self.can_db_banner = self._can_db_drawer.banner

    def _open_file_info_drawer(self):
        """左段抽屉：文件级信息 + 复制 / 打开所在文件夹。

        加载期不开：抽屉里的路径、大小、有效性都来自即将被换掉的 loader，
        弹一个正在失效的快照不如不给。
        """
        if self.reject_when_loading("查看文件信息"):
            return
        if self.loader is None:
            self._broadcast("尚未加载数据文件", level="warn")
            return

        if self._file_info_drawer is None:
            from src.ui.widgets.status_drawer import FileInfoDrawer

            self._file_info_drawer = FileInfoDrawer(self)

        self._close_status_drawers(keep=self._file_info_drawer)
        if not self._file_info_drawer.open_for(
            self, elapsed_s=self._last_load_elapsed
        ):
            self._broadcast("窗口高度不足，放大主窗口后再查看文件信息", level="warn")

    def _open_file_detail_dialog(self):
        """文件级明细的独立窗（抽屉页脚与变量信息页共用这一个）。

        加载期不开：内容全部来自即将被换掉的 loader，弹一个正在失效的
        快照不如不给。与 _open_file_info_drawer 同一口径。
        """
        if self.reject_when_loading("查看文件详情"):
            return
        if self.loader is None:
            self._broadcast("尚未加载数据文件", level="warn")
            return

        if self._file_detail_dialog is None:
            from src.ui.dialogs.file_detail_dialog import FileDetailDialog

            self._file_detail_dialog = FileDetailDialog(self)

        # 抽屉是 Popup，打开期间抓住鼠标/键盘 grab；先收掉再开窗，
        # 否则新窗口拿不到焦点（同 CanDbDrawer._forward 的既有做法）。
        self._close_status_drawers()
        if not self._file_detail_dialog.open_for(self.loader):
            self._broadcast("当前文件没有可展示的文件级信息", level="warn")

    def _open_axis_drawer(self):
        """中段抽屉：按采样频率/系数/偏移设置 x 轴时间基准，带预览行。

        与顶部「时间修正」对话框改的是同一份全局 factor/offset，落地都走
        ``layout_manager.apply_time_correction``，所以这里只管输入与预览。
        """
        if self.reject_when_loading("改 x 轴基准"):
            return
        if self.loader is None:
            self._broadcast("尚未加载数据文件", level="warn")
            return

        if self._axis_drawer is None:
            from src.ui.widgets.status_drawer import XAxisDrawer

            self._axis_drawer = XAxisDrawer(self)

        self._close_status_drawers(keep=self._axis_drawer)
        if not self._axis_drawer.open_for(self):
            self._broadcast("窗口高度不足，放大主窗口后再设置 x 轴基准", level="warn")

    def _open_can_drawer(self):
        """右段（CAN）抽屉：数据库清单 + 重选 / 查看未匹配。

        换库与「查看未匹配」的落地动作都在 file_loader_manager，抽屉只负责
        展示清单与转发，避免在 UI 层复刻 DB 重绑逻辑。
        """
        if self.reject_when_loading("重选 CAN 数据库"):
            return
        if self.loader is None:
            self._broadcast("尚未加载数据文件", level="warn")
            return

        self._close_status_drawers(keep=self._can_db_drawer)
        if not self._can_db_drawer.open_for(self):
            self._broadcast("窗口高度不足，放大主窗口后再查看 CAN 数据库", level="warn")

    def _status_drawers(self) -> list:
        """已创建的状态栏抽屉清单（尚未创建的不出现在里面）。"""
        return [
            drawer
            for drawer in (
                getattr(self, "_file_info_drawer", None),
                getattr(self, "_axis_drawer", None),
                getattr(self, "_can_db_drawer", None),
            )
            if drawer is not None
        ]

    def _close_status_drawers(self, keep=None) -> None:
        """收起状态栏抽屉；同一时刻只留一扇。

        两扇抽屉都能改/看 x 轴相关的东西，叠在一起用户分不清刚点的是哪一段。
        """
        for drawer in self._status_drawers():
            if drawer is not keep and drawer.isVisible():
                drawer.hide()

    def _reposition_status_drawers(self):
        """主窗口移动/缩放后把抽屉重新贴回状态栏上方。

        用 getattr 而不是直接取属性：__init__ 里的窗口几何恢复会先发
        resize 事件，那时状态栏和抽屉都还不存在。
        """
        for drawer in self._status_drawers():
            if drawer.isVisible():
                drawer.reposition()

    def _status_elided(self, text: str) -> str:
        """超长文案按 … 截断：状态栏不参与最小宽度，但也不该吃掉整行。"""
        label = self._message_label
        budget = max(120, int(self.width() * STATUS_MESSAGE_WIDTH_RATIO))
        return label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, budget)

    def _reapply_status_elision(self):
        if not hasattr(self, "_message_label"):
            return  # _load_window_context 里的 resize 早于状态栏构建
        self._message_label.setText(self._status_elided(self._message_text))

    def _broadcast(self, message: str, level: str = "info"):
        """右区播报。错误常驻，其余按 STATUS_MESSAGE_TIMEOUT_MS 自动回收。"""
        self._logger.info(message)
        self._message_text = message
        self._message_level = level
        self._message_label.setText(self._status_elided(message))
        self._message_label.setToolTip(message)
        self._log_separator.setVisible(bool(message))
        self._apply_can_segment_fit()
        timeout = STATUS_MESSAGE_TIMEOUT_MS.get(level)
        if timeout:
            self._message_hide_timer.start(timeout)
        else:
            self._message_hide_timer.stop()

    def clear_status_message(self):
        """错误级消息不被自动回收，避免根因还没看清就被抹掉。"""
        if self._message_level == "error" or self._status_busy:
            return
        self._message_text = ""
        self._message_label.setText("")
        self._message_label.setToolTip("")
        self._log_separator.hide()
        self._apply_can_segment_fit()

    def _set_plot_add_pending(self, count: int, current_label: str = "") -> None:
        """状态栏持久 pending 文案（Phase 2 加载态：数量 + 可选当前变量摘要）。

        独立于一次性 _broadcast/_message_label：pending 期间常驻，count 归零
        （成功/失败/重复/过期/取消/reload/关闭所有出口）立即隐藏清空。
        """
        try:
            label_widget = getattr(self, "_plot_add_pending_label", None)
            if label_widget is None:
                return
            count = int(count or 0)
            if count <= 0:
                label_widget.setText("")
                label_widget.setToolTip("")
                label_widget.hide()
                return
            from src.core import config as config_module

            if current_label:
                text = config_module.PLOT_ADD_PENDING_STATUS_LABEL_TEXT.format(
                    count=count, label=current_label
                )
            else:
                text = config_module.PLOT_ADD_PENDING_STATUS_TEXT.format(
                    count=count
                )
            label_widget.setText(text)
            label_widget.setToolTip(text)
            label_widget.show()
        except RuntimeError:
            pass

    def _set_busy_cursor(self, busy: bool):
        """沙漏光标只在加载期覆盖，成对调用避免光标覆盖栈泄漏。"""
        if busy and not self._cursor_overridden:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self._cursor_overridden = True
        elif not busy and self._cursor_overridden:
            QApplication.restoreOverrideCursor()
            self._cursor_overridden = False

    def is_data_loading(self) -> bool:
        """后台加载线程是否真在跑 —— 只有这段时间旧 loader 会被换掉。

        刻意不用 _is_loading_new_data：那是 UI 刷新链的锁，在新数据已就位、
        曲线已画完之后仍会短暂持有，用它挡交互会误伤正常的拖拽与点击。
        """
        thread = getattr(self, "_thread", None)
        return thread is not None and thread.isRunning()

    def reject_when_loading(self, action: str) -> bool:
        """加载期间的统一输入闸门。

        模态进度框撤掉后，界面在加载期是可点的，而旧 loader 随时会被释放 ——
        此时改布局、套模板、拖变量都会作用在即将消失的数据上（本仓历史上
        多次修过这类重入崩溃）。返回 True 表示调用方应放弃本次操作。
        """
        if not self.is_data_loading():
            return False
        self._broadcast(f"正在加载数据，请稍候再{action}", level="warn")
        return True

    def _reject_undo_while_loading(self, verb: str) -> bool:
        """撤销 / 重做专用的加载闸门。

        口径比 :meth:`reject_when_loading` 更严：顶栏按钮的禁用看的是
        「后台线程在跑」**或**「_status_busy 反馈期」，而同步加载（小 CSV 走
        同步分支）根本不启后台线程 —— 只看线程会漏放闸门，顶栏按钮灰着、
        提示「请稍候」，⌘Z 却照样回放指向**旧数据**的快照。

        这里刻意不复用 reject_when_loading：那个闸门还守着拖变量 / 看文件
        信息等只读或无关紧要的入口，把它们一并拦掉属用户可见语义变更。
        """
        if not (
            self.is_data_loading() or bool(getattr(self, "_status_busy", False))
        ):
            return False
        self._broadcast(f"正在加载数据，请稍候再{verb}", level="warn")
        return True

    def open_plot_arrange_dialog(self, plot_widget=None) -> None:
        """打开「重排子图」对话框；确认后把排列置换应用到各页。

        入口：顶栏「重排」按钮。
        提交才动真实页面；取消 = 天然撤销。数据/曲线在对话框打开期间变化时
        ``apply_arrangement`` 会拒绝并提示重开（快照失效守卫）。
        """
        if self.reject_when_loading("重排子图"):
            return
        # _is_loading_new_data 在曲线画完前仍持锁：此时打开对话框，加载后的
        # 刷新回调会在 exec() 的嵌套事件循环里继续跑
        if getattr(self, "_is_loading_new_data", False):
            self._broadcast("正在加载数据，请稍候再重排子图", level="warn")
            return
        page = getattr(plot_widget, "page", None)
        if page is None or page not in self.pages:
            page = self.current_page
        pages = [
            candidate
            for candidate in self.pages
            if widget_alive(getattr(candidate, "widget", None))
        ]
        if page is None or not pages:
            return

        from PySide6.QtWidgets import QDialog

        from src.ui.dialogs.plot_arrange_dialog import PlotArrangeDialog
        from src.ui.widgets.plot_arrange_commit import (
            apply_arrangement,
            arrangement_equivalent,
            capture_arrangement_permutation,
        )
        from src.ui.undo_commands import (
            PageArrangeCommand,
            clear_undo_stack,
            push_undo_command,
        )

        dialog = PlotArrangeDialog(pages, current_page=page, parent=self)
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            snapshot = dialog.snapshot
            result_state = dialog.result_state()
        finally:
            dialog.deleteLater()
        # 重排前的排列先落成置换表：撤销按表复位（需求 D13）
        before_permutation = capture_arrangement_permutation(pages)
        try:
            summary = apply_arrangement(snapshot, result_state)
        except ValueError:
            _widget_logger.warning("[ARRANGE] 状态无效，放弃应用", exc_info=True)
            self._broadcast("重排子图状态无效，请重新打开", level="warn")
            return
        except Exception:
            _widget_logger.exception("[ARRANGE] 应用排列失败")
            # 落地阶段失败时页面已是半改状态，栈里的旧命令（页布局 / 行高 /
            # 行列）随之失效 → 清栈（需求 FR8）
            clear_undo_stack(self, "重排子图失败")
            self._broadcast("重排子图失败，详见日志", level="warn")
            return
        if not widget_alive(self):
            return
        after_permutation = capture_arrangement_permutation(pages)
        # 没改任何东西就不入栈：撤销它会白拆装一次全页
        if not arrangement_equivalent(before_permutation, after_permutation):
            push_undo_command(
                self,
                PageArrangeCommand(
                    "重排子图", before_permutation, after_permutation, pages=pages
                ),
            )
        cross = summary.get("cross_page", 0)
        hidden = summary.get("hidden", 0)
        self._broadcast(
            f"已重排子图：{summary.get('plots', 0)} 个图就位"
            + (f"，跨页 {cross} 个" if cross else "")
            + (f"，{hidden} 个存入隐藏区（当前不可见）" if hidden else ""),
            level="info",
        )
        _widget_logger.info(
            "[ARRANGE] 应用完成：pages=%s plots=%s cross_page=%s",
            summary.get("pages"), summary.get("plots"), cross,
        )

    def _update_title(self, file_path: str = ""):
        """标题只承载三件事：当前文件名、软件名、版本号。"""
        file_name = os.path.basename(file_path) if file_path else ""
        if file_name:
            self.setWindowTitle(f"{file_name} - {self.defaultTitle}")
        else:
            self.setWindowTitle(self.defaultTitle)

    def update_file_status(
        self, file_path: str, row_count: int, channel_count: int, elapsed_s: float
    ):
        """加载收尾：刷新标题与左/中两段。

        行数与耗时不进常驻段（对绘图不可执行），只留在日志与左段抽屉里。
        耗时得存一份（``_last_load_elapsed``）：它是加载链路算出来的量，
        loader 里没有，抽屉打开时才要用的话已经拿不到了。

        MDF 的行数是"最大通道组的声明记录数"（cycles_nr 取 max），口径与
        CSV/Excel 的实际行数不同，因此不在界面上冒充"N 行"。
        """
        self._update_title(file_path)
        suffix = os.path.splitext(file_path)[1].lstrip(".").lower() or "?"
        self._file_segment.setText(f"{suffix}文件 · {channel_count} 个变量")
        self._file_segment.setToolTip(os.path.abspath(file_path))
        self._last_load_elapsed = elapsed_s
        self._update_axis_segment()
        self._logger.info(
            "加载完成: %s（%d 行 / %d 变量 / 耗时 %.2fs）",
            os.path.basename(file_path),
            row_count,
            channel_count,
            elapsed_s,
        )

    def _axis_segment_text(
        self,
        factor: float,
        offset: float,
        always_show_correction: bool = False,
    ) -> str:
        """按**给定**的 factor/offset 算出 x 轴段该显示什么。

        单独一层是给抽屉的预览行用的：预览必须在不动 ``self.factor`` 的前提
        下算出"改完会长什么样"，两处共用一套文案才不会预览一个说法、落地
        另一个说法。

        常态只报轴身份：没修正过时那串系数是恒等的 1 / 反推出来的采样率，
        读它不如去读抽屉。只有真的修正过，才把**生效**的比例系数与偏移量摆
        出来 —— 这一句要回答的是"现在横轴被折成了什么"，所以系数与偏移同时
        给出，只改其一也两句都给，避免同一位置文案长度随改动类型抖动。

        ``always_show_correction`` 给抽屉的预览行用（作者定）：状态栏是常驻段，
        默认值写出来是噪音；抽屉是正在编辑基准的地方，``系数 1 / 偏移 0`` 本身
        就是"我还没改"的确认，空着反而像这里没数据。两处仍共用同一套格式，
        非默认时两句话**逐字相同**。
        """
        loader = getattr(self, "loader", None)
        axis_label = (getattr(loader, "time_axis_label", "") or "Index") if loader else "Index"
        factor = factor or 1.0
        corrected = (
            always_show_correction
            or abs(factor - self._factor_default) > 1e-12
            or abs(offset) > 1e-12
        )
        if not corrected:
            return f"x轴：{axis_label}"
        return f"x轴：{axis_label}（比例系数:{factor:g}, 偏移量:{offset:g}）"

    def _update_axis_segment(self):
        """x 轴段：轴身份取自 loader，被修正过时补上生效的系数与偏移。

        轴标题被 DEFAULT_SHOW_X_AXIS_LABEL=False 关掉了，这一段是全软件唯一
        能看出"横轴是时间还是样本序号、时间基准是多少"的地方。
        """
        loader = getattr(self, "loader", None)
        if loader is None:
            self._axis_segment.hide()
            self._segment_separator.hide()
            return

        text = self._axis_segment_text(self.factor, self.offset)
        if getattr(self, "_x_axis_locked", False):
            text += " · 已锁定"
        self._axis_segment.setText(text)
        self._apply_axis_segment_lock_style()
        self._segment_separator.show()
        self._axis_segment.show()
        self._apply_can_segment_fit()

    def _apply_axis_segment_lock_style(self) -> None:
        """L3：锁定时段文字钴蓝加粗，解锁还原默认色/字重。

        色走 palette(WindowText)、字重走 QFont —— 与抽屉 manual_check 同一
        套路：给 QLabel 上 QSS 会被 QStyleSheetStyle 接管、退出平台绘制。
        钴蓝取曲线首色同源（DEFAULT_CURVE_COLOR），不是 theme.ACCENT。
        """
        seg = self._axis_segment
        locked = getattr(self, "_x_axis_locked", False)
        pal = seg.palette()
        pal.setColor(
            QPalette.ColorRole.WindowText,
            QColor(DEFAULT_CURVE_COLOR) if locked else self._axis_segment_default_color,
        )
        seg.setPalette(pal)
        font = seg.font()
        font.setBold(locked)
        seg.setFont(font)

    def _update_can_segment(self, text: str, tip: str = "") -> None:
        """CAN 段：文案与 tooltip 由 file_loader_manager 写（三态见 §6.3）。

        非 BLF 数据源或未加载时传空串即整段收纳（含自己的竖线）；空串把
        控件文案一并清掉，避免换回 BLF 前留着上一份数据的旧文案 —— 段的
        宽度判据（``_can_segment_text``）与控件文案同进同出，不各说各话。
        """
        self._can_segment_text = text
        self._can_segment.setToolTip(tip)
        if not text:
            self._can_segment.setText("")
            self._can_segment.hide()
            self._can_segment_separator.hide()
            return
        self._can_segment.setText(text)
        self._can_segment_separator.show()
        self._can_segment.show()
        self._apply_can_segment_fit()

    def _apply_can_segment_fit(self) -> None:
        """窄窗口下收纳 CAN 段：宽度不够时隐藏，腾给消息区。

        判据用「各项 sizeHint 显式求和」而不是 ``status_bar.sizeHint()``：
        后者随 CAN 段自身的显隐变化，隐藏后 bar 变窄 → 一放开就又够宽 →
        显隐来回抖动。求和里**始终计入** CAN 段与竖线（不按当前可见性），
        阈值就成了一个与显隐无关的常数，同一宽度下决策稳定。

        由三处触发：段文案更新、x 轴段显隐、消息区显隐（消息与 CAN 段争
        同一行的空间），以及状态栏 resize（eventFilter）。消息文字已被
        ``_status_elided`` 按窗口宽度截过，这里的 ``sizeHint`` 即真实占宽。
        """
        if not getattr(self, "_can_segment_text", ""):
            return
        status_bar = self.statusBar()
        if status_bar is None:
            return  # _load_window_context 的 resize 早于状态栏构建
        needed = (
            self._file_segment.sizeHint().width()
            + self._can_segment.sizeHint().width()
            + self._message_label.sizeHint().width()
            + self._log_segment.sizeHint().width()
            + CAN_SEGMENT_RESERVE
        )
        if not self._axis_segment.isHidden():
            needed += self._axis_segment.sizeHint().width()
        crowded = status_bar.width() < needed
        self._can_segment.setVisible(not crowded)
        self._can_segment_separator.setVisible(not crowded)

    def begin_load_feedback(self, file_path: str):
        self._status_busy = True
        self.sync_action_buttons()
        self._loading_path = file_path
        self._load_elapsed_started = time.monotonic()
        self._message_hide_timer.stop()
        # 抽屉里的路径/大小/基准属于旧 loader，加载一开始就会被换掉；留着它
        # 等于让用户对着正在失效的快照抄数据
        self._close_status_drawers()
        self._broadcast(f"正在加载 {os.path.basename(file_path)} … 0s")
        self._load_elapsed_timer.start()
        self._set_busy_cursor(True)

    def _tick_load_elapsed(self):
        """秒表只回答"还在干活吗"，不假装知道剩余百分比。"""
        if not self._status_busy:
            self._load_elapsed_timer.stop()
            return
        elapsed = int(time.monotonic() - self._load_elapsed_started)
        name = os.path.basename(self._loading_path or "")
        self._message_text = f"正在加载 {name} … {elapsed}s"
        self._message_label.setText(self._status_elided(self._message_text))

    def end_load_feedback(self, hint: str = "", level: str = "info"):
        self._status_busy = False
        self.sync_action_buttons()
        self._load_elapsed_timer.stop()
        self._set_busy_cursor(False)
        if hint:
            self._broadcast(hint, level=level)
        else:
            self._message_hide_timer.stop()
            self.clear_status_message()

    def _init_managers(self):
        from src.ui.file_loader_manager import FileLoaderManager
        from src.ui.cursor_sync_manager import CursorSyncManager
        from src.ui.layout_manager import LayoutManager

        self.file_loader_manager = FileLoaderManager(self)
        self.layout_manager = LayoutManager(self)
        self.cursor_sync_manager = CursorSyncManager(self)

        from src.ui.plot_config_manager import PlotConfigManager
        self.plot_config_manager = PlotConfigManager()

        self._template_menu.addSeparator()
        self._template_menu_act_auto_restore = self._template_menu.addAction("自动恢复")
        self._template_menu_act_auto_restore.setCheckable(True)
        self._template_menu_act_auto_restore.setChecked(
            self.plot_config_manager.auto_save_manager.is_auto_save_enabled()
        )
        self._template_menu_act_auto_restore.triggered.connect(self._on_auto_restore_toggled)
        self._refresh_auto_restore_state()

        self._template_settings = AppSettings()
        self._last_template_id = self._template_settings.get_last_template_id()
        self._last_template_name = self._template_settings.get_last_template_name()

        # R7：图例来源标签开关。运行时只读成员缓存，设置读写只在切换/启动时发生。
        self._legend_append_source = (
            self._template_settings.is_legend_append_source_enabled()
        )
        self._template_menu.addSeparator()
        self._template_menu_act_legend_source = self._template_menu.addAction(
            "图例附加来源标签"
        )
        self._template_menu_act_legend_source.setCheckable(True)
        self._template_menu_act_legend_source.setChecked(
            self._legend_append_source
        )
        self._template_menu_act_legend_source.triggered.connect(
            self._on_legend_source_toggled
        )

        self._log_manager = LogManager.get_instance()
        self._logger = self._log_manager.get_logger("app.main")

        # Phase 2 2B-2：异步添加协调器（轻量 QObject，worker 懒启动）
        from src.ui.plot_add_coordinator import PlotAddCoordinator

        self.plot_add_coordinator = PlotAddCoordinator(self)
        self.plot_add_coordinator.pending_changed.connect(
            self._set_plot_add_pending
        )

        self.file_loader_manager.set_button_status(False)

        # 信号连接（需要 Manager 已初始化）
        self.clone_btn.clicked.connect(self.layout_manager.spawn_clone_window)
        self.help_btn_small.clicked.connect(self.layout_manager.show_help)
        # D1：«/» 两个入口都走统一 toggle（播报文案收在 layout_manager）
        self.var_collapse_btn.clicked.connect(
            lambda: self.layout_manager.set_var_pane_collapsed(True, reason="title_button")
        )
        self.var_pane_rail.expand_requested.connect(
            lambda: self.layout_manager.set_var_pane_collapsed(False, reason="rail")
        )
        # 按钮不显示，接线照旧：拖变量进图时 variable_actions 靠 setChecked(False)
        # 唤回绘图区，走的就是这一路 toggled
        self.toggle_plot_btn.toggled.connect(self.layout_manager.toggle_plot_area)
        self.grid_layout_btn.clicked.connect(
            lambda: self.layout_manager.open_layout_dialog()
        )
        self.arrange_btn.clicked.connect(
            lambda: self.open_plot_arrange_dialog(self.plot_widget)
        )
        self.curve_shelf_btn.toggled.connect(self.toggle_curve_shelf)
        self._grid_layout_shortcut = QShortcut(QKeySequence("Ctrl+L"), self.plot_widget)
        self._grid_layout_shortcut.activated.connect(self._on_grid_layout_shortcut)
        self.load_btn.clicked.connect(self.file_loader_manager.load_btn_click)
        self.reload_btn.clicked.connect(self.file_loader_manager.reload_data)
        # BLF 专有接线已整体搬进 CanDbDrawer（§6）：banner 的「重选」/「查看」
        # 由抽屉在构造时自连（reselect_can_database / show_can_unmatched），
        # 左栏的「CAN 数据库…」按钮只撤入口、不撤实现，dialog 类照旧可达
        # （仅剩 file_loader_manager 内部调用路径）。
        self.clear_all_plots_btn.clicked.connect(
            self.cursor_sync_manager.request_clear_current_page
        )
        # 「清空当前页」入口迁到页签右键菜单（§4 A）：无参信号 + lambda 延迟取
        # cursor_sync_manager，避免依赖 managers 与 right_panel 的初始化次序。
        self.plot_tabs.clear_current_page_requested.connect(
            lambda: self.cursor_sync_manager.request_clear_current_page()
        )
        self.auto_range_btn.clicked.connect(self.cursor_sync_manager.auto_range_all_plots)
        self.auto_y_btn.clicked.connect(self.cursor_sync_manager.auto_y_in_x_range)
        self.cursor_btn.clicked.connect(self.cursor_sync_manager.toggle_cursor_all)
        self.mark_region_btn.clicked.connect(self.layout_manager.toggle_mark_region)
        self._crosshair_update_timer.timeout.connect(self.cursor_sync_manager._flush_crosshair_updates)
        self._filter_debounce_timer.timeout.connect(self.cursor_sync_manager.filter_variables)
        self._mark_stats_timer.timeout.connect(self.layout_manager._flush_mark_stats_refresh)

        from src._version import get_version
        self._logger.info(
            "CSV Plot v%s 启动 (Python %s, PySide6 %s)",
            get_version(),
            sys.version.split()[0],
            __import__("PySide6").__version__,
        )

        # D12：启动恢复变量区宽度/折叠态（须在 manager 接线完成后）
        self.layout_manager.restore_var_pane_state()

        # 撤销栈监听器：栈一变就刷两枚按钮的启用态与 tooltip。
        # 放在 managers 末尾——此时 _logger 与状态栏都在位。
        self.undo_stack.add_listener(self._refresh_undo_buttons)
        self._refresh_undo_buttons()

    def _handle_cli_args(self):
        if "--clone-window" in sys.argv:
            return
        positional_args = [a for a in sys.argv[1:] if not a.startswith("--")]
        if positional_args:
            self.file_loader_manager.load_csv_file(positional_args[0])

    def closeEvent(self, event):
        # 关窗等待会放行 posted close event；第二次进入必须忽略，避免递归
        # 重复保存、关 worker 和等待线程，干扰首次清理现场。
        if getattr(self, "_is_being_destroyed", False):
            event.ignore()
            return
        self._logger.info("CSV Plot 应用程序退出")
        # 必须先置位再收尾：下面的清理会开嵌套事件循环（等线程退出、存盘），
        # 期间排着的 singleShot/防抖回调还会打到正在退出的窗口
        self._is_being_destroyed = True
        # R4（§7）：窗口销毁必须清理换数据身份快照，不得跨加载残留
        try:
            loader_manager = getattr(self, "file_loader_manager", None)
            if loader_manager is not None:
                loader_manager._clear_identity_snapshot()
        except Exception:
            self._logger.debug("清理重载身份快照失败", exc_info=True)
        # 再收抽屉：状态栏抽屉是独立的 Popup 顶层窗口，主窗口销毁时若还开着，
        # 它就会留在屏幕上，鼠标/键盘 grab 也悬在半路
        self._close_status_drawers()
        # 第 6 轮 C3：页目录 popup 同属独立 Qt.Popup 顶层窗口，退出时收起，
        # 防嵌套事件循环期间 grab 悬置（与抽屉同类问题）
        dir_popup = getattr(self.plot_tabs, "_dir_popup", None)
        if dir_popup is not None:
            dir_popup.hide()
        # 暂存区浮窗是独立顶层窗口，主窗口销毁前先收起
        shelf = self.curve_shelf_if_open()
        if shelf is not None:
            shelf.hide()
        if self.loader is not None:
            self.plot_config_manager.save_auto_save(self)
        # Phase 2 2B-3 关闭顺序：先收异步添加协调器（置停止/清队列与 pending/
        # 等待 PlotAddWorker join，worker 优先排空 retire close 任务）；再收
        # 变量信息统计线程与后台数据加载线程；两者都 join 后由 UI 线程兜底
        # 关闭 worker 未完成的 retire loader；最后才关当前 loader。
        coordinator = getattr(self, "plot_add_coordinator", None)
        if coordinator is not None:
            try:
                self._set_plot_add_pending(0, "")
                coordinator.shutdown()
            except Exception:
                self._logger.debug("关闭异步添加协调器失败", exc_info=True)
        self._shutdown_var_info_worker()
        self._shutdown_data_load_thread()
        if coordinator is not None:
            try:
                coordinator.finish_retire_cleanup()
            except Exception:
                self._logger.debug("兜底关闭旧 loader 失败", exc_info=True)
        self.layout_manager._handle_close()
        # 退出前释放 loader 资源（文件句柄、内存映射等）
        try:
            if self.loader is not None:
                if hasattr(self.loader, 'close'):
                    self.loader.close()
        except Exception:
            self._logger.debug("退出时释放 loader 资源失败", exc_info=True)
        super().closeEvent(event)

    def _shutdown_var_info_worker(self):
        """应用退出前终止变量信息窗口的后台统计线程。

        QThread 在运行中被销毁会触发 "QThread: Destroyed while thread is still
        running" 并可能崩溃，因此这里做兜底终止（正常路径由
        VariableInfoDialog.closeEvent 负责）。
        """
        try:
            from src.ui.dialogs.variable_info_dialog import VariableInfoDialog
        except Exception:
            return
        dlg = VariableInfoDialog._live_instance()
        if dlg is None:
            return
        try:
            dlg.shutdown_worker()
        except Exception:
            self._logger.debug("终止变量信息统计线程失败", exc_info=True)

    def _shutdown_data_load_thread(self):
        """退出前收尾后台数据加载线程（与 _shutdown_var_info_worker 同一理由）。

        ``self._thread`` 是运行中 DataLoadThread 的唯一强引用，窗口销毁会连同
        它一起解引用 —— 线程还在跑时 Python 包装器归零即析构 C++ 对象，Qt 直接
        std::terminate（实测 SIGABRT）。BLF 扫描可取消且取消后刻意不 wait，
        所以「点取消 → 立即关窗口」是会踩到的路径。

        BLF 还有一条独立的保活链：取消后仍在跑的旧线程挂在 FileLoaderManager
        的 ``_blf_thread_refs`` 里（丢引用同样会走到 SIGABRT），一并 cancel/wait。
        等待前先收掉两类加载进度框，结束后释放 F 路径暂存的 loader
        （可能占几百 MB）。
        """
        threads = [getattr(self, "_thread", None)]
        flm = getattr(self, "file_loader_manager", None)
        threads.extend(getattr(flm, "_blf_thread_refs", None) or [])
        if flm is not None:
            # 先收进度框：无取消按钮的普通加载框若不收，等待期间会一直冻结在屏幕上。
            for close_method in ("_close_load_progress", "_close_blf_progress"):
                try:
                    getattr(flm, close_method)()
                except (RuntimeError, TypeError, AttributeError):
                    self._logger.debug("退出时关闭加载进度框失败", exc_info=True)
        for thread in threads:
            if thread is None:
                continue
            try:
                if thread.isRunning():
                    if hasattr(thread, "request_cancel"):
                        thread.request_cancel()
                    # 统一等待门控（2A-2）：wait(50)+processEvents(排除用户输入)，
                    # 3 s/10 s 只告警、不 terminate、不放弃等待，避免销毁运行中 QThread。
                    self._logger.info("等待后台数据加载线程安全退出")
                    from src.ui.qt_thread_wait import wait_qthread_gracefully

                    wait_qthread_gracefully(
                        thread,
                        label="后台数据加载线程",
                        pump_events=True,
                        log=self._logger,
                    )
            except (RuntimeError, TypeError):
                self._logger.debug("收尾后台数据加载线程失败", exc_info=True)
        if flm is None:
            return
        try:
            flm._release_pending_blf_loader()
        except (RuntimeError, TypeError):
            self._logger.debug("释放暂存 BLF loader 失败", exc_info=True)

    def show_log_window(self):
        from src.ui.dialogs.log_window import LogWindow

        log_window = LogWindow.get_instance(self)
        if log_window.isMinimized():
            log_window.showNormal()
        else:
            log_window.show()
        log_window.raise_()
        log_window.activateWindow()
        
    def _on_splitter_moved(self, pos, index):
        self.layout_manager._on_splitter_moved(pos, index)
        # 拖分隔条也会改绘图区宽度，而窗口本身没变（不触发 resizeEvent）：
        # 不跟着判定，窄窗就永远停在展开态。
        self._schedule_top_bar_compact()
        # 左栏被拖窄时「多开」要收成纯图标
        self._schedule_left_header_compact()

    def _ensure_splitter_ready(self):
        if self._startup_constructing or not hasattr(self, "layout_manager"):
            return
        self.layout_manager._ensure_splitter_ready()

    def _apply_fixed_splitter_width(self):
        self.layout_manager._apply_fixed_splitter_width()
    
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._reapply_status_elision()
        self._reposition_status_drawers()
        self.layout_manager._handle_resize(event)
        self._schedule_top_bar_compact()
        self._schedule_left_header_compact()
        if sys.platform == "win32" and self.isMaximized():
            if not getattr(self, "_in_sync_resize", False):
                self._in_sync_resize = True
                try:
                    QApplication.processEvents()
                    self.repaint()
                finally:
                    self._in_sync_resize = False

    def moveEvent(self, event):
        super().moveEvent(event)
        # 抽屉是独立顶层窗口，不跟着主窗口走就会浮在原地
        self._reposition_status_drawers()

    def _on_auto_restore_toggled(self, checked):
        self.plot_config_manager.auto_save_manager.set_auto_save_enabled(checked)
        # 标题按 P0-2 的决定只剩「文件名 - 软件名 版本」，不挂自动保存状态；
        # 开关状态由模板菜单里的勾选项承担
        self._refresh_auto_restore_state()
        # 勾完就收起菜单的人看不见勾；这里补一句它会对**下一次加载**做什么，
        # 而不是只重复开关名
        if checked:
            self._broadcast("自动恢复已开启：下次加载数据会沿用当前布局")
        else:
            self._broadcast("自动恢复已关闭：加载数据后不再沿用上次布局")

    def _on_legend_source_toggled(self, checked):
        """R7：切换图例来源标签并立即重绘全部图例。"""
        self._legend_append_source = bool(checked)
        self._template_settings.set_legend_append_source_enabled(bool(checked))
        self._template_settings.sync()
        for container in self.iter_all_plot_widgets():
            pw = getattr(container, "plot_widget", None)
            if pw is not None and widget_alive(pw):
                pw.update_legend()
        self._broadcast(
            "图例来源标签已开启：仅同名曲线追加"
            if checked
            else "图例来源标签已关闭"
        )

    def _refresh_auto_restore_state(self):
        """把「自动恢复」的开关状态同步到模板菜单的勾选项与按钮提示。

        状态原先用模板按钮右下角的小勾表达，但它与下拉三角挤在同一条右缘窄带里
        打架（作者 2026-12-07 反馈），且下拉三角已按作者要求撤掉；故状态只由
        菜单里的可勾选项承担 —— 开关就在它所属的菜单里，不另加视觉标记。
        """

        enabled = self.plot_config_manager.auto_save_manager.is_auto_save_enabled()
        self._template_menu_act_auto_restore.setChecked(enabled)
        self._template_menu_btn.setToolTip(
            "保存为模板 / 模板管理器；自动恢复已开启（下次加载沿用当前布局）"
            if enabled
            else "保存为模板 / 模板管理器；自动恢复已关闭"
        )

    def save_current_as_template(self):
        """保存当前配置为模板"""
        if self.loader is None:
            QMessageBox.information(self, "提示", "无可保存的画图配置（请先加载数据并画图）")
            return
        from src.ui.dialogs.template_editor_dialog import TemplateEditorDialog
        config = self.plot_config_manager.export_current_config(self)
        dialog = TemplateEditorDialog(
            self.plot_config_manager.template_manager,
            current_config=config,
            initial_name=self._last_template_name,
            initial_desc=self._last_template_desc,
            parent=self,
        )
        dialog.template_saved.connect(self._on_template_saved)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _on_template_saved(self, template_id: str):
        from src.ui.dialogs.template_editor_dialog import TemplateEditorDialog
        dialog = self.sender()
        summary = "模板已保存"
        if isinstance(dialog, TemplateEditorDialog):
            self._last_template_name = dialog._name_edit.text().strip()
            self._last_template_desc = dialog._desc_edit.text().strip()
            summary = dialog.saved_summary or summary
        self._persist_last_template(template_id, self._last_template_name or "")
        self._show_status_message(
            self._template_saved_text(summary, template_id)
        )

    def _template_saved_text(self, summary: str, template_id: str) -> str:
        """原先播的是 ``template_id``（``uuid4().hex[:8]``，屏上没人读得懂）。

        变量数/页数与模板管理器列表同一套算法
        （``count_template_variables`` / ``count_template_plots`` /
        ``count_template_pages``），同一个模板不会在两个地方给出两个说法。
        """
        name = self._last_template_name or template_id
        template = self.plot_config_manager.template_manager.get_template(template_id)
        if template is None:
            return f"{summary}：{name}"
        from src.core.template_models import count_template_pages, count_template_variables
        page_count = count_template_pages(template.config)
        return (
            f"{summary}：{name} · {count_template_variables(template.config)} 个变量"
            f" / {page_count} 个绘图页"
        )

    def _persist_last_template(self, template_id: str, name: str):
        """持久化最后使用的模板信息"""
        self._last_template_id = template_id
        self._last_template_name = name
        self._template_settings.set_last_template_id(template_id)
        self._template_settings.set_last_template_name(name)
        self._template_settings.sync()

    def _refresh_template_menu(self):
        """菜单展开前刷新快速加载项"""
        if self._template_menu_act_quick is not None:
            self._template_menu.removeAction(self._template_menu_act_quick)
            self._template_menu_act_quick.deleteLater()
            self._template_menu_act_quick = None

        tid = self._last_template_id
        name = self._last_template_name
        if tid and name:
            template = self.plot_config_manager.template_manager.get_template(tid)
            if template is not None:
                label = f"应用[{name}]模板"
                self._template_menu_act_quick = QAction(label, self)
                self._template_menu_act_quick.triggered.connect(self._quick_apply_template)
                self._template_menu.insertAction(self._template_menu_act_save, self._template_menu_act_quick)
            else:
                self._last_template_id = None
                self._last_template_name = None
                self._template_settings.set_last_template_id(None)
                self._template_settings.set_last_template_name(None)
                self._template_settings.sync()
    
    def open_template_manager(self):
        """打开模板管理器"""
        from src.ui.dialogs.template_manager_dialog import TemplateManagerDialog
        dialog = TemplateManagerDialog(
            self.plot_config_manager.template_manager,
            parent=self
        )
        dialog.template_applied.connect(self.apply_template)
        try:
            dialog.exec()
        finally:
            # 带 parent 的 exec 对话框在 Python 引用消失后仍作为主窗口子对象
            # 存活，而且与长寿命的 TemplateManager 保持连接：每开一次，之后
            # 一次模板变更就多触发一份 _refresh_template_list
            dialog.deleteLater()
    
    def apply_template(self, template_id: str):
        template = self.plot_config_manager.template_manager.get_template(template_id)
        if not template:
            self._logger.error(f"模板不存在: {template_id}")
            return
        self._persist_last_template(template_id, template.metadata.name)
        self._check_and_apply_template(template, template_id, template.metadata.name)

    def _announce_applied(self, label: str, ratio: float, unmatched, remapped: int = 0, demoted: int = 0) -> None:
        """套用一套通道映射之后的播报，三条路径共用（正常套用 / 强制套用 /
        加载后自动恢复）。

        缺变量就意味着图上有注定空着的格子，所以按 warn（8s）而不是 info
        （5s）：87% 与 100% 在图上看不出差别，只有这一句能告诉人是少了几条
        曲线，而它 5 秒就收走等于没说。

        身份匹配 D5：自动重映射 N>0 时同规格追加"（自动重映射 N 条）"；
        M-1 方案乙：身份矛盾降占位 N>0 时追加"（N 条身份矛盾降占位）"并
        按 warn。逐条明细进 logger.info/warning（引擎侧），不进播报正文。
        remapped=demoted=0 时文案与既有精确断言逐字一致。
        """
        text = f"{label} · 匹配 {ratio:.0%}"
        if unmatched:
            text += f"（{len(unmatched)} 个变量缺失）"
        if remapped > 0:
            text += f"（自动重映射 {remapped} 条）"
        if demoted > 0:
            text += f"（{demoted} 条身份矛盾降占位）"
        if unmatched or demoted > 0:
            self._broadcast(text, level="warn")
        else:
            self._broadcast(text)

    def _announce_cleared_plots(self, label: str, curves: int) -> None:
        """清除绘图之后的播报，三条入口共用（顶部当前页 / 右键子图 / 双击中键子图）。

        只在真有曲线被清掉时出声 —— 清一遍本来就没曲线的子图，屏上什么都没变，
        不该占消息区（这条守卫顺带保证文案里的数目 ≥1）。
        """
        if curves <= 0:
            return
        self._broadcast(f"{label} · {curves} 条曲线")

    def _check_and_apply_template(self, template, template_id: str, name: str):
        from src.core.plot_config import PlotSessionConfig
        if self.loader is None:
            QMessageBox.warning(self, "无数据", "请先加载数据文件后再应用模板")
            return
        if self.reject_when_loading("套用模板"):
            return
        try:
            config = PlotSessionConfig.from_dict(template.config)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            # P1-8（第 5 轮）：畸形模板（非法 layout_rows/行高因子等）不得让
            # 异常逃出菜单 triggered 槽（打包形态可致 abort）；预览端
            # iter_template_pages 本就容错，应用端同口径降级为警告。
            QMessageBox.warning(
                self, "模板损坏", f"模板[{name}]配置无法解析：{exc}"
            )
            return
        current_vars = list(self.loader.var_names)
        # 身份匹配 D12：resolve 前置到调用方，匹配、套用与播报共享同一快照。
        # CSV 无 get_channel_info → 原样返回（D8）。
        from src.core.curve_proposal import propose_identities
        from src.core.template_identity import merge_demoted, resolve_identity_snapshot
        raw_config = config
        snapshot = resolve_identity_snapshot(config, self.loader)
        config = snapshot.config
        remap = snapshot.remap
        demoted = snapshot.demoted
        ratio, matched, unmatched = self.plot_config_manager.check_template_match(
            config, current_vars
        )
        ratio, matched, unmatched = merge_demoted(matched, unmatched, demoted)
        # R8（需求 §11）：存在非恒等项即弹确认弹窗，取消零副作用。CSV /
        # Excel 无 get_channel_info → proposals 为空，保持原有低匹配对话框。
        proposals = propose_identities(raw_config, self.loader)
        if proposals and any(
            proposal.status != "exact" for proposal in proposals
        ):
            self._confirm_identity_proposals(
                name, raw_config, proposals, ratio, unmatched,
                base_snapshot=snapshot,
                template_id=template_id,
                template_description=getattr(
                    getattr(template, "metadata", None), "description", ""
                ),
            )
            return
        if ratio >= RATIO_RESET_PLOTS:
            success = self.plot_config_manager.apply_config(
                self, config, identity_snapshot=snapshot
            )
            if success:
                # D4（review m1）：应用成功才解锁——无数据/加载中/模板损坏/
                # 匹配度低等失败分支不得丢锁
                self.set_x_axis_locked(False, reason="已应用模板")
                self._logger.info(f"应用模板[{name}]成功，匹配度 {ratio:.0%}")
                self._announce_applied(
                    f"已套用模板[{name}]", ratio, unmatched,
                    remapped=len(remap), demoted=len(demoted),
                )
            else:
                QMessageBox.warning(
                    self, "应用失败",
                    f"模板[{name}]应用失败，请检查数据是否已加载。"
                )
        else:
            self._show_match_low_dialog(
                name, config, ratio, matched, unmatched,
                remapped=len(remap), demoted=len(demoted),
                identity_snapshot=snapshot,
            )

    def _confirm_identity_proposals(
        self, name, raw_config, proposals, ratio: float, unmatched,
        *, base_snapshot=None, template_id: str = "",
        template_description: str = "",
    ):
        """R8：确认用户映射后套用；取消直接返回（零副作用）。"""
        from PySide6.QtWidgets import QDialog

        from src.core.curve_proposal import build_resolved_snapshot
        from src.ui.dialogs.identity_confirm_dialog import (
            IdentityConfirmDialog,
        )

        subtitle = (
            f"当前数据：{len(self.loader.var_names)} 个变量 · "
            f"待确认 {len(proposals)} 条曲线"
        )
        dialog = IdentityConfirmDialog(
            proposals,
            template_name=name,
            loader=self.loader,
            subtitle=subtitle,
            low_match_ratio=(
                ratio if ratio < RATIO_RESET_PLOTS else None
            ),
            parent=self,
        )
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        assignments = dialog.assignments() if accepted else None
        dialog.deleteLater()
        if not accepted:
            self._logger.info(f"模板[{name}]匹配确认取消，未做任何改动")
            return
        # 保存用副本：解析会改曲线名，模板本体必须保持原样（只加别名）
        import copy as _copy

        template_config = _copy.deepcopy(raw_config)
        # 按用户映射重建，禁止二次解析覆盖用户选择
        snapshot = build_resolved_snapshot(
            raw_config, proposals, assignments, self.loader,
            base_snapshot=base_snapshot,
        )
        if self.plot_config_manager.apply_config(
            self, snapshot.config, identity_snapshot=snapshot
        ):
            self.set_x_axis_locked(False, reason="已应用模板")
            # R5：映射结果写回模板（device_aliases），下次套用按设备优先命中
            self._record_device_aliases(
                template_config, template_id, name, template_description,
                proposals, assignments,
            )
            self._logger.info(
                f"应用模板[{name}]成功（R8 确认），匹配度 {ratio:.0%}"
            )
            self._announce_applied(
                f"已套用模板[{name}]", ratio, unmatched,
                remapped=len(snapshot.remap), demoted=len(snapshot.demoted),
            )
        else:
            QMessageBox.warning(
                self, "应用失败",
                f"模板[{name}]应用失败，请检查数据是否已加载。"
            )

    def _record_device_aliases(
        self, template_config, template_id: str, template_name: str,
        template_description: str, proposals, assignments,
    ) -> bool:
        """R5：把用户在映射弹窗里的设备映射写回模板。

        只记录**改指**且目标带设备信息的条目：别名是「唯一命中证据」，
        没有设备信息的条目写了也不产生命中，纯噪声。

        写回后模板下次套用先走 L0.5（设备别名优先命中），同一批曲线
        不必每次都让用户手工映射。
        """
        if not template_id or not assignments:
            return False
        source_index = {}
        getter = getattr(self.loader, "get_source_index", None)
        if callable(getter):
            try:
                source_index = getter() or {}
            except Exception:
                self._logger.debug("获取来源索引失败", exc_info=True)
                source_index = {}
        if not source_index:
            return False
        changed = False
        # 别名按**提案所属的子图**写入：同一曲线名可能出现在多个子图，
        # 按名字找子图只会写到第一个（另一个子图拿不到别名，下次套用
        # 会绑到同名但不同 ECU 的通道 —— 画错数据）。
        plots = _plots_for_proposals(template_config, proposals)
        for index, proposal in enumerate(proposals):
            target = assignments.get(index, "")
            if not target or target == proposal.template_name:
                continue
            info = source_index.get(target) or {}
            ecu = str(info.get("ecu") or "").strip()
            device = str(info.get("device") or "").strip()
            if not ecu and not device:
                continue
            plot = plots[index] if index < len(plots) else None
            if plot is None:
                continue
            aliases = dict(plot.device_aliases or {})
            aliases[proposal.template_name] = {"ecu": ecu, "device": device}
            plot.device_aliases = aliases
            changed = True
        if not changed:
            return False
        try:
            self.plot_config_manager.template_manager.save_template(
                template_config, template_name, template_description, template_id
            )
        except Exception as exc:
            self._logger.warning("写回模板设备别名失败: %s", exc)
            return False
        self._logger.info(
            "模板[%s]已写回设备别名（下次套用按设备优先命中）", template_name
        )
        return True

    def _quick_apply_template(self):
        tid = self._last_template_id
        name = self._last_template_name
        if not tid or not name:
            return
        template = self.plot_config_manager.template_manager.get_template(tid)
        if not template:
            self._last_template_id = None
            self._last_template_name = None
            self._template_settings.set_last_template_id(None)
            self._template_settings.set_last_template_name(None)
            self._template_settings.sync()
            # 撤了弹窗改常驻播报：这个分支下面就把快速项从设置里清掉了，
            # 菜单再展开就没有这一项，用户只看到菜单变短 —— 得有个说法
            self._broadcast(f"模板[{name}]已被删除", level="error")
            return
        self._check_and_apply_template(template, tid, name)

    def _show_match_low_dialog(
        self, name: str, config, ratio: float, matched: set[str],
        unmatched: set[str], *, remapped: int = 0, demoted: int = 0,
        identity_snapshot=None,
    ):
        """匹配度过低时弹出详情对话框，允许强制执行"""
        # 弹窗是用户可见文本：给裸名，不给内部名（模板名可能是旧形态）。
        from src.ui.identity_labels import bare_name

        loader = getattr(self, "loader", None)

        # 模板侧曲线名（unmatched 里的）常常**不在当前 loader 里** ——
        # 换录制后同名通道的显示名形态会变（来源段 / 通道号段 / 兜底序号）。
        # 此时 bare_name 的 meta 路径取不到裸名，会退到正则兜底；正则只剥
        # ``_~{ci}`` 与 ``_G{gi}``，剥不掉来源段 ``_ECU_Dev``，内部名就
        # 原样漏给用户（违反 identity_labels 的「界面永远不显示内部名」）。
        #
        # 模板侧的身份条目（curve_identities）带 original_name，与名称形状
        # 无关，优先用它兜底。
        identities = {}
        for page in getattr(config, "normalized_pages", lambda: [])():
            for plot in getattr(page, "plots", []) or []:
                for key, entry in (getattr(plot, "curve_identities", {}) or {}).items():
                    identities.setdefault(key, entry)

        def _bare(n: str) -> str:
            entry = identities.get(n)
            return bare_name(n, loader, identity=entry)

        matched_str = (
            ", ".join(sorted(_bare(n) for n in matched))
            if matched
            else "无"
        )
        unmatched_str = (
            ", ".join(sorted(_bare(n) for n in unmatched))
            if unmatched
            else "无"
        )

        msg = (
            f"当前数据的通道与模板[{name}]重合度为 {ratio:.0%}（需 ≥{RATIO_RESET_PLOTS:.0%}）\n\n"
            f"✅ 匹配的变量（{len(matched)} 个）：\n{matched_str}\n\n"
            f"❌ 缺失的变量（{len(unmatched)} 个）：\n{unmatched_str}"
        )

        box = QMessageBox(self)
        box.setWindowTitle("匹配度不足")
        box.setText("模板可能不适用于当前数据文件")
        box.setDetailedText(msg)
        box.setIcon(QMessageBox.Icon.Warning)
        force_btn = box.addButton("仍然加载", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        # 与主窗口同寿命的 QMessageBox 同样是带 parent 的 exec 弹窗，用完即弃
        box.deleteLater()

        if clicked == force_btn:
            self._persist_last_template(self._last_template_id, name)
            # 与正常套用路径同口径：apply_config 是 -> bool，内部整体包在 try 里，
            # 失败返回 False。不看返回值就播报，屏上会留一句 warn 级的假成功
            if self.plot_config_manager.apply_config(
                self, config, identity_snapshot=identity_snapshot
            ):
                # D4（review 第二轮 m1）：强制套用成功与正常套用同口径解锁
                self.set_x_axis_locked(False, reason="已应用模板")
                self._logger.info(f"强制应用模板[{name}]，匹配度 {ratio:.0%}")
                self._announce_applied(
                    f"已强制套用模板[{name}]", ratio, unmatched,
                    remapped=remapped, demoted=demoted,
                )
            else:
                QMessageBox.warning(
                    self, "应用失败",
                    f"模板[{name}]应用失败，请检查数据是否已加载。"
                )

    def _show_status_message(self, message: str):
        """一次性动作的全局反馈（状态栏右区播报，按级别自动回收）。"""
        self._broadcast(message)

    # ------------------------------------------------------------------
    # 撤销 / 重做（需求 v0.7 §5.2 / §5.5）
    # ------------------------------------------------------------------
    def undo_last_action(self) -> None:
        """撤销栈顶命令（顶栏按钮入口）。"""
        self._apply_undo_redo("undo")

    def redo_last_action(self) -> None:
        """重做栈顶命令（顶栏按钮入口）。"""
        self._apply_undo_redo("redo")

    def _apply_undo_redo(self, action: str) -> None:
        """撤销 / 重做的统一执行口：按钮与快捷键共用，播报文案收在这里。"""
        stack = getattr(self, "undo_stack", None)
        if stack is None:
            return
        is_undo = action == "undo"
        verb = "撤销" if is_undo else "重做"
        # 加载闸门必须先于空栈判断：加载期被拦下时播报的应是「正在加载数据」，
        # 而不是「没有可撤销的操作」（栈其实非空，只是此刻不允许回放）。
        if self._reject_undo_while_loading(verb):
            return
        if is_undo and not stack.can_undo:
            self._show_status_message("没有可撤销的操作")
            return
        if not is_undo and not stack.can_redo:
            self._show_status_message("没有可重做的操作")
            return
        depth_before = stack.undo_depth() if is_undo else stack.redo_depth()
        try:
            command = stack.undo() if is_undo else stack.redo()
        except Exception:
            # 结构类命令失败时现场可能已部分变更（需求 FR1 分级）；
            # 标量类命令失败则现场未变。两类都在状态栏说明，不静默。
            self._logger.exception("%s执行失败", verb)
            self._show_status_message(f"{verb}失败，操作未完成")
            return
        if command is None:
            # 目标失效（页被关 / 子图被销毁）时命令被整条丢弃（栈深变小），
            # 与「命令执行失败」分开播报：前者不是用户的操作出错。
            depth_after = stack.undo_depth() if is_undo else stack.redo_depth()
            if depth_after < depth_before:
                self._show_status_message(f"{verb}失败：该操作已失效")
            else:
                self._show_status_message(f"{verb}失败，操作未完成")
            return
        self._show_status_message(f"已{verb}：{command.label}")

    def _clear_undo_stack(self, reason: str = "") -> None:
        """清空撤销栈（结构性动作之后，幂等）。

        关页 / 清页 / 导入 / 模板套用等动作改了「命令快照依赖的状态」，
        栈里的旧命令一律作废（需求 FR8：禁止「既不入栈也不清栈」）。
        """
        stack = getattr(self, "undo_stack", None)
        if stack is None:
            return
        stack.clear(reason)

    def _undo_shortcut_text(self) -> str:
        """撤销快捷键的平台写法（macOS ⌘Z，其余 Ctrl+Z）。"""
        return self._shortcut_text("Ctrl+Z")

    def _redo_shortcut_text(self) -> str:
        """重做快捷键的平台写法（macOS ⇧⌘Z，其余 Ctrl+Shift+Z）。"""
        return self._shortcut_text("Ctrl+Shift+Z")

    def _refresh_undo_buttons(self) -> None:
        """同步两枚撤销 / 重做按钮的启用态与 tooltip。

        栈变化后由栈监听器调用（回放已结束才调，不会中途刷 UI）。
        """
        stack = getattr(self, "undo_stack", None)
        undo_btn = getattr(self, "_undo_btn", None)
        redo_btn = getattr(self, "_redo_btn", None)
        if stack is None or undo_btn is None or redo_btn is None:
            return
        loading = bool(getattr(self, "_status_busy", False)) or self.is_data_loading()
        undo_label = stack.peek_undo_label()
        redo_label = stack.peek_redo_label()
        undo_btn.setEnabled(bool(undo_label) and not loading)
        redo_btn.setEnabled(bool(redo_label) and not loading)
        loading_text = self._ACTION_BLOCK_REASON_TEXT["loading"]
        if loading:
            undo_btn.setToolTip(loading_text)
            redo_btn.setToolTip(loading_text)
            return
        if undo_label:
            undo_btn.setToolTip(f"撤销：{undo_label}（{self._undo_shortcut_text()}）")
        else:
            undo_btn.setToolTip("没有可撤销的操作")
        if redo_label:
            redo_btn.setToolTip(f"重做：{redo_label}（{self._redo_shortcut_text()}）")
        else:
            redo_btn.setToolTip("没有可重做的操作")

    def _on_undo_shortcut(self) -> None:
        """⌘Z / Ctrl+Z：撤销栈顶命令。"""
        if focus_in_text_editor():
            return
        self.undo_last_action()

    def _on_redo_shortcut(self) -> None:
        """⇧⌘Z / Ctrl+Shift+Z：重做栈顶命令。"""
        if focus_in_text_editor():
            return
        self.redo_last_action()

    # ------------------------------------------------------------------
    # 导出工作台入口
    # ------------------------------------------------------------------
    def _first_visible_export_source(self):
        """当前页第一个仍存活的可见子图；无可用子图时返回 None。"""

        page = self.current_page
        if page is None:
            return None
        for container in page.visible_containers():
            source = getattr(container, "plot_widget", None)
            if source is not None and widget_alive(source):
                return source
        return None

    def open_export_workbench(self, source=None):
        """打开指定子图；省略 source 时取当前页第一个可见子图。"""
        if source is None:
            source = self._first_visible_export_source()
        if source is None or not widget_alive(source):
            self._show_status_message("没有可导出的可见子图，请先加载数据并绘图")
            return None
        if getattr(source, "plot_widget", None) is None:
            layout_manager = getattr(self, "layout_manager", None)
            locator = getattr(layout_manager, "_get_plot_container", None)
            source = locator(source) if locator is not None else source
        if source is None or not widget_alive(source):
            self._show_status_message("没有可导出的可见子图，请先加载数据并绘图")
            return None

        from src.ui.export.export_workbench_service import ExportWorkbenchService

        service = ExportWorkbenchService.get_instance()
        self._export_workbench_service = service
        return service.open(source, main_window=self)

    def _on_export_workbench_shortcut(self):
        """Ctrl+Shift+E：与按钮共用动作闸门。"""
        if not self.can_execute("export"):
            return
        self.open_export_workbench()

    def _shortcut_text(self, sequence: str) -> str:
        """按平台原生写法展示快捷键（macOS 为 ⌘⇧E，Windows 为 Ctrl+Shift+E）。"""

        return QKeySequence(sequence).toString(
            QKeySequence.SequenceFormat.NativeText
        )

    def filter_variables(self):
        """防抖过滤：用户停止输入 180ms 后才真正执行"""
        self._filter_debounce_timer.stop()
        self._filter_debounce_timer.start(180)

    # ------------------------------------------------------------------
    # R5：变量列表裸名 / 来源筛选 / 信息条
    # ------------------------------------------------------------------

    def _current_source_index(self) -> dict:
        loader = getattr(self, "loader", None)
        get_index = getattr(loader, "get_source_index", None)
        if not callable(get_index):
            return {}
        try:
            return get_index() or {}
        except Exception:
            self._logger.debug("获取来源索引失败", exc_info=True)
            return {}

    def open_source_filter_popup(self):
        source_index = self._current_source_index()
        if self._source_filter_popup is None:
            self._source_filter_popup = SourceFilterPopup(
                self._source_filter_state, self
            )
            self._source_filter_popup.filter_changed.connect(
                self.filter_variables
            )
        self._source_filter_popup.refresh(source_index)
        self._source_filter_popup.show_below(self.source_filter_btn)

    def reconcile_source_filter(self, source_index: dict | None = None):
        """换数据后对账筛选项：不存在值恢复为全部，并提示条数。"""
        if not hasattr(self, "_source_filter_state"):
            return
        if source_index is None:
            source_index = self._current_source_index()
        removed = self._source_filter_state.reconcile(
            source_counts(source_index)
        )
        if self._source_filter_popup is not None:
            self._source_filter_popup.refresh(source_index)
        self._sync_filter_entry_state()
        if removed:
            self._broadcast(
                f"{len(removed)} 个来源筛选项在新数据中不存在，已恢复为全部",
                "warn",
            )

    def _source_filter_active(self) -> bool:
        state = getattr(self, "_source_filter_state", None)
        return bool(state is not None and state.has_active())

    def _sync_filter_entry_state(self):
        """筛选入口激活态：启用来源筛选时漏斗染品牌蓝。"""
        chip = getattr(self, "source_filter_btn", None)
        if chip is not None and hasattr(chip, "set_active"):
            chip.set_active(self._source_filter_active())

    def _update_variable_info(self):
        info_label = getattr(self, "var_info_label", None)
        if info_label is None:
            return
        rows = sorted(
            {index.row() for index in self.list_widget.selectedIndexes()}
        )
        names = [
            self.list_widget.var_name_at(row)
            for row in rows
            if self.list_widget.var_name_at(row) is not None
        ]
        if not names:
            visible = self.list_widget.visible_row_count()
            filtering = bool(
                self.filter_input.text().strip()
                or self.unit_filter_input.text().strip()
                or self._source_filter_active()
            )
            if filtering and visible == 0:
                info_label.set_full_text("无匹配变量（筛选条件过严）")
            elif self._source_filter_active():
                info_label.set_full_text(
                    f"共 {self.list_widget.rowCount()} 个变量 · "
                    f"已筛选 {visible}"
                )
            else:
                info_label.set_full_text("")
            return
        line, tooltip = selection_summary(
            getattr(self, "loader", None),
            names,
            getattr(self, "units", {}) or {},
            self.list_widget.source_index,
            self.list_widget.name_index,
        )
        info_label.set_full_text(line)
        info_label.setToolTip(tooltip)

    def eventFilter(self, obj, event):
        # 全局过滤器会收到正在销毁的对象：obj 可能已被复用成非 QObject（实测 QWidgetItem），
        # 或只剩失效的包装器。这类异常从 Qt 回调里逃出会污染解释器状态，判据不过就静默跳过。
        if not isinstance(obj, QObject) or not widget_alive(obj) or not widget_alive(self):
            return False
        # 状态栏 resize：CAN 段放不放得下随宽度变，这里复算收纳（§6.3）。
        # _can_segment_text 为空即未加载 BLF，先短路 —— 也顺带避免在状态栏
        # 尚未构建时经自惰性创建语义的 statusBar() 建出第二条栏。
        if (
            event.type() == QEvent.Type.Resize
            and getattr(self, "_can_segment_text", "")
            and obj is self.statusBar()
        ):
            self._apply_can_segment_fit()
        if not hasattr(self, "layout_manager") or self.layout_manager is None:
            return super().eventFilter(obj, event)
        handled = self.layout_manager._handle_event_filter(obj, event)
        if handled:
            return True
        return super().eventFilter(obj, event)

    def _on_cursor_shortcut(self):
        """Ctrl+R 快捷键：切换光标显示状态"""
        if not self.can_execute("cursor"):
            return
        new_state = not self.cursor_btn.isChecked()
        self.cursor_sync_manager.toggle_cursor_all(new_state)

    def _on_auto_y_shortcut(self):
        """Ctrl+Y 快捷键：自动调节Y轴范围"""
        if not self.can_execute("auto_y"):
            return
        self.cursor_sync_manager.auto_y_in_x_range()

    def _on_auto_range_shortcut(self):
        """Ctrl+Shift+Y 快捷键：全览（按可见曲线适配 XY 轴）"""
        if not self.can_execute("auto_range"):
            if self._action_block_reason("auto_range") == "x_locked":
                self._show_status_message(
                    self._ACTION_BLOCK_REASON_TEXT["x_locked"]
                )
            return
        self.cursor_sync_manager.auto_range_all_plots()

    def _on_x_lock_shortcut(self):
        """Ctrl+Shift+X：有数据且非加载态时切换 X 轴可见范围锁定。"""
        if not self.can_execute("auto_y"):
            return
        self.set_x_axis_locked(not self._x_axis_locked)

    def _on_mark_region_shortcut(self):
        """Ctrl+T 快捷键：切换区间统计"""
        if not self.can_execute("mark_region"):
            return
        new_state = not self.mark_region_btn.isChecked()
        self.layout_manager.toggle_mark_region(new_state)

    def _on_open_file_shortcut(self):
        """Ctrl+O 快捷键：加载数据文件"""
        if not self.load_btn.isEnabled():
            return
        self.file_loader_manager.load_btn_click()

    def _on_var_pane_shortcut(self):
        """Ctrl+B：变量区折叠双态切换（D2），与 «/»/手柄双击同一入口。"""
        self.layout_manager.toggle_var_pane(reason="shortcut")

    def _on_var_search_shortcut(self):
        """Ctrl+F：聚焦变量名搜索框；折叠态先自动展开（D4）。"""
        if self._var_pane_collapsed:
            self.layout_manager.set_var_pane_collapsed(False, reason="search_focus")
        self.filter_input.setFocus()

    def _on_grid_layout_shortcut(self):
        """Ctrl+L 快捷键：调整行列，与按钮共用动作闸门。"""
        if not self.can_execute("grid_layout"):
            return
        self.layout_manager.open_layout_dialog()




