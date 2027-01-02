"""内嵌式变量搜索栏组件

常驻于 PlotVariableEditorDialog 顶部，提供 Spotlight 风格的变量搜索添加能力。
- 搜索框 + 候选列表（限高、可折叠） + 状态栏
- QTimer 100ms 防抖
- 子串匹配（支持 * / ? 通配）+ 关键词分割 + 分级排序
- 有效性色块（与左侧变量列表 NoHoverDelegate 一致）
- 已添加变量置灰可选可移除（点击/Enter 已添加项触发移除）
- 已添加变量保持原位（仅样式区分，不挪末尾），add/remove 行为对称
- 弱引用持有 plot_widget，实时查询已添加变量集合
"""

from __future__ import annotations

import sys
import weakref
from collections import Counter
from typing import Any

from PySide6.QtCore import QEvent, Qt, QTimer, QRect, Signal
from PySide6.QtGui import QColor

from src.core import config as config_module
from src.core.config import safe_qt_op
from src.core.data_types import name_with_unit
from src.core.keyword_match import KeywordMatcher
from src.ui import theme
from src.ui.identity_labels import (
    bare_name,
    load_original_name_index,
    load_source_index,
    source_short_label,
)
from src.ui.tooltip_text import identity_tooltip
from src.ui.validity_visual import ValiditySquareDelegate

from src.core.logger import get_logger
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# 平台标识：macOS 上用 ⌘F，其他平台用 Ctrl+F（避免 ⌘ 符号在 Win/Linux 上不自然）
_IS_MAC = sys.platform == "darwin"

logger = get_logger("widget.search_bar")


class _CandidateItemDelegate(ValiditySquareDelegate):
    """候选列表项委托：绘制有效性色块 + 变量名

    与左侧变量列表 NoHoverDelegate 共用 ValiditySquareDelegate 色块样式：
    - 绿色方块 = 有效变量 (valid=1)
    - 橙色方块 = 常数变量 (valid=0)
    - 红色方块 = 无效变量 (valid=-1)
    - 已添加变量：灰色斜体 + "(已添加)" 后缀
    """

    def paint(self, painter, option, index):
        from PySide6.QtWidgets import QStyle

        # 移除悬停和焦点状态，避免视觉干扰
        self._strip_hover_and_focus(option)

        # 绘制背景
        self._draw_background(painter, option)

        # 取数据
        valid = index.data(Qt.ItemDataRole.UserRole + 1)
        is_existing = index.data(Qt.ItemDataRole.UserRole + 2)
        display_text = index.data(Qt.ItemDataRole.DisplayRole)
        if not display_text:
            return

        # 判定色块颜色（父容器全为未知有效性时不显示色块）
        parent_bar = self.parent()
        all_unknown = getattr(parent_bar, "_all_validity_unknown", False)
        color = None
        if not all_unknown and valid is not None:
            color = self._get_validity_color(valid)

        # 计算文本矩形
        text_rect = option.rect
        if color is not None:
            square_size = self._draw_validity_square(
                painter, option.rect, color, left_margin=8
            )
            text_rect = QRect(option.rect)
            text_rect.setLeft(option.rect.left() + square_size + 16)
        else:
            text_rect = option.rect.adjusted(10, 0, -8, 0)

        # 绘制文本
        painter.save()
        if is_existing:
            # 已添加：灰色斜体
            gray = QColor(150, 150, 150)
            painter.setPen(gray)
            font = painter.font()
            font.setItalic(True)
            painter.setFont(font)
        elif option.state & QStyle.StateFlag.State_Selected:
            painter.setPen(option.palette.highlightedText().color())
        else:
            painter.setPen(option.palette.text().color())

        elided_text = painter.fontMetrics().elidedText(
            display_text, Qt.TextElideMode.ElideRight, text_rect.width()
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_text,
        )
        painter.restore()


class VariableSearchBar(QWidget):
    """内嵌式变量搜索栏组件

    通过弱引用持有 plot_widget，每次刷新候选列表时实时查询当前已添加变量集合
    （`plot_widget.curves.keys()`），避免快照失效。

    Signals:
        variable_selected(str): 用户选中某候选变量（未添加 → 添加）
        variable_removed(str): 用户在搜索栏中移除已添加变量（已添加 → 移除）
        escape_pressed(): 用户在搜索框为空时按 Esc，父容器可据此把焦点交还表格
    """

    variable_selected = Signal(str)
    variable_removed = Signal(str)
    escape_pressed = Signal()

    def __init__(
        self,
        var_names: list[str],
        units: dict[str, str],
        validity: dict[str, int],
        plot_widget: Any,
        parent: QWidget | None = None,
        *,
        loader=None,
    ):
        """
        Args:
            var_names: 所有可用变量名列表（按原始顺序）
            units: 变量名 → 单位映射
            validity: 变量名 → 有效性映射（1=有效，0=常数，-1=无效，-2=未知）
            plot_widget: 当前 plot 对象（弱引用持有，用于实时查询已添加变量集合）
            parent: 父窗口
            loader: 当前数据 loader（把内部显示名转成裸名 + 来源徽标）；
                缺省时退化为旧行为（显示原名）
        """
        super().__init__(parent)
        self._all_var_names: list[str] = list(var_names)
        self._units: dict[str, str] = dict(units) if units else {}
        self._validity: dict[str, int] = dict(validity) if validity else {}
        # C4：内部名不得外泄 —— 候选显示名走裸名 +（同名兄弟的）来源徽标
        self._loader = loader
        self._source_index = load_source_index(loader)
        # 原始名索引快照：loader 关闭后 get_metadata 必然失败，此时靠查表
        # 还原裸名（正则兜底会误剥合法通道名里的 _G 数字）
        self._name_index = load_original_name_index(loader)
        # R1：匹配源**只有裸名**（与左栏一致）：内部名不参与匹配，
        # ECU / 设备 / 来源同样不进搜索语料
        self._lower_names: list[str] = [
            bare_name(name, loader, index=self._name_index).lower()
            for name in self._all_var_names
        ]
        self._bare_counts = Counter(
            bare_name(name, loader, index=self._name_index)
            for name in self._all_var_names
        )
        # 全为 -2（未知）时不显示色块，与 variable_list._all_validity_unknown 一致
        self._all_validity_unknown: bool = all(v == -2 for v in self._validity.values())
        # 弱引用持有 plot_widget，避免延长其生命周期
        self._plot_ref = weakref.ref(plot_widget) if plot_widget is not None else None
        # 连接曲线变化信号：拖拽添加等外部变化时自动刷新候选列表
        if plot_widget is not None:
            plot_widget.curves_changed.connect(self._on_curves_changed)

        self._filtered: list[str] = []
        # 异步添加读取中的变量集合（Phase 2 2B-2）：候选显示「读取中…」后缀，
        # 结果到达/失败/过期/重载后由 coordinator 或 update_data_source 清理
        self._pending: set[str] = set()
        # 输入来源标志：键盘 Enter 添加后选中下一个可选项；鼠标单击添加后保持当前位置
        self._last_input_was_mouse = False

        self._build_ui()
        self._connect_signals()

        # 初始状态：候选列表折叠
        self._collapse_candidates()

    # ---------------- UI 构建 ----------------

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 搜索框容器（带清空按钮）
        search_row = QHBoxLayout()
        search_row.setContentsMargins(0, 0, 0, 6)
        search_row.setSpacing(6)

        self.search_edit = QLineEdit(self)
        # placeholder 平台化：macBook 无独立 Insert 键，仅显示 ⌘F；其他平台显示 Ctrl+F 或 Insert
        if _IS_MAC:
            placeholder = "搜索变量...（⌘F 聚焦）"
        else:
            placeholder = "搜索变量...（Ctrl+F 或 Insert 聚焦）"
        self.search_edit.setPlaceholderText(placeholder)
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setStyleSheet(f"""
            QLineEdit {{
                font-size: 14px;
                padding: 8px 12px;
                border: 1px solid #ccc;
                border-radius: 6px;
                background: #f8f8f8;
            }}
            QLineEdit:focus {{
                border: 1px solid {theme.ACCENT};
                background: #ffffff;
            }}
        """)
        search_row.addWidget(self.search_edit, 1)
        layout.addLayout(search_row)

        # 候选列表
        self.candidate_list = QListWidget(self)
        self.candidate_list.setMaximumHeight(180)
        # 列表不获取键盘焦点：鼠标点击项时焦点留在搜索框，用户可继续输入/删除
        # ↑↓ 导航通过 eventFilter 拦截搜索框按键实现，不依赖列表焦点
        self.candidate_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.candidate_list.setItemDelegate(_CandidateItemDelegate(self.candidate_list))
        self.candidate_list.setStyleSheet(f"""
            QListWidget {{
                border: 1px solid #ddd;
                border-top: none;
                background: #ffffff;
                font-size: 12px;
                outline: none;
            }}
            QListWidget::item {{
                padding: 3px 6px;
                border-bottom: 1px solid #eee;
            }}
            QListWidget::item:selected {{
                background: {theme.TINT_SOFT};
            }}
            QListWidget::item:disabled {{
                color: #999;
                background: #fafafa;
            }}
        """)
        self.candidate_list.setMouseTracking(True)
        self.candidate_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.candidate_list)

        # 状态栏
        self.status_label = QLabel(self)
        self.status_label.setObjectName("search_status")
        self.status_label.setStyleSheet("""
            QLabel#search_status {
                color: #888;
                font-size: 11px;
                padding: 4px 12px;
                background: #fafafa;
                border: 1px solid #ddd;
                border-top: none;
            }
        """)
        layout.addWidget(self.status_label)

        # 外层框，视觉融入编辑器
        self.setFrameShape(QFrame.Shape.NoFrame)

    def setFrameShape(self, shape):
        """兼容性方法：避免 setStyleSheet 覆盖"""
        # No-op：组件整体无边框，融入编辑器布局
        pass

    def _connect_signals(self):
        # 防抖定时器
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(100)
        self._debounce_timer.timeout.connect(self._refresh_list)
        self.search_edit.textChanged.connect(self._on_text_changed)

        # 候选项单击 → 添加/移除（Spotlight 心智模型；已添加项单击触发移除）
        # 注意：不连接 itemActivated，避免双击时单击与激活重复操作
        self.candidate_list.itemClicked.connect(self._on_item_clicked)

        # 鼠标点击防抖：仅对"同一变量的快速二次点击"防抖（避免双击同一变量 toggle）
        # 不同变量的快速点击是合法的连续操作，不阻塞，零延迟响应。
        # 用时间戳比较替代全局布尔 + QTimer：
        #   - 旧方案：300ms 内 click 全部阻塞（误伤不同变量的连续操作）
        #   - 新方案：仅当 var_name 相同且间隔 < threshold 才阻塞，精准命中双击 toggle
        from PySide6.QtGui import QGuiApplication
        import time
        self._click_interval_ms = max(QGuiApplication.styleHints().mouseDoubleClickInterval(), 300)
        self._last_click_var: str | None = None
        self._last_click_time: float = 0.0
        self._click_monotonic = time.monotonic  # 注入便于测试（不直接 import time 在方法内）

        # 安装事件过滤器：拦截搜索框的方向键 / Enter / Esc
        self.search_edit.installEventFilter(self)
        self.candidate_list.installEventFilter(self)

    # ---------------- 公开接口 ----------------

    def focus_search_edit(self):
        """Insert 键调用：聚焦搜索框并全选文本"""
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    def rebind_plot(
        self,
        plot_widget: Any,
        *,
        units: dict[str, str] | None = None,
        pending_vars: set[str] | None = None,
    ) -> None:
        """重绑定目标子图（保留搜索词与滚动过滤结果，仅同步标记与单位）。"""
        old_plot = self._plot_ref() if self._plot_ref is not None else None
        if old_plot is not None:
            try:
                old_plot.curves_changed.disconnect(self._on_curves_changed)
            except (TypeError, RuntimeError):
                pass
        self._plot_ref = weakref.ref(plot_widget) if plot_widget is not None else None
        if units is not None:
            self._units = dict(units)
        self._pending = set(pending_vars or ())
        if plot_widget is not None:
            try:
                plot_widget.curves_changed.connect(self._on_curves_changed)
            except (TypeError, RuntimeError):
                pass
        if self.candidate_list.count() > 0:
            safe_qt_op(self._update_existing_marks)
        elif self.search_edit.text().strip():
            safe_qt_op(self._refresh_list)

    def _on_curves_changed(self):
        """plot_widget 曲线变化时刷新候选列表（拖拽添加等外部来源）

        增量路径：仅更新"已添加"标记与样式，不重建列表、不重排、
        不动滚动条与选中项。列表为空（空查询/无匹配）时回退全量刷新，
        无副作用：空查询早退，无匹配时不选中任何项。
        """
        if self.candidate_list.count() > 0:
            safe_qt_op(self._update_existing_marks)
        else:
            safe_qt_op(self._refresh_list)

    def refresh_marks(self):
        """按当前曲线集合刷新候选标记样式（无选择副作用）。

        只做 _update_existing_marks()：不重建列表、不排序、不改 currentRow/
        滚动位置；列表为空时为 no-op，多次调用幂等。用于多个编辑器同时打开
        时，非原请求者仅刷新「已添加」样式而不触发 mark_added 的键盘推进。
        """
        self._update_existing_marks()

    def mark_added(self, var_name: str):
        """标记变量为"本次刚添加"：增量更新标记，不重建列表

        输入来源区分：
        - 键盘 Enter：标记更新后从被操作项往后选中下一个未添加项
        - 鼠标单击：标记更新后保持当前位置（滚动条与选中完全不动）
        """
        self._pending.discard(var_name)
        self._update_existing_marks()
        if not self._last_input_was_mouse:
            self._select_next_unadded(from_var=var_name)

    def mark_removed(self, var_name: str):
        """标记变量为"本次刚移除"：增量更新标记，不移动选中

        移除后变量回原位（与未添加同等对待）：
        - 键盘 Enter：移除后停留原项（此时它已变回未添加，误删可立即重新添加）
        - 鼠标单击：天然不动

        Args:
            var_name: 刚被移除的变量名
        """
        self._pending.discard(var_name)
        self._update_existing_marks()

    def is_pending(self, var_name: str) -> bool:
        """变量是否处于异步读取中（Phase 2 2B-2 加载态）。"""
        return var_name in self._pending

    def mark_pending(self, var_name: str):
        """标记异步读取中：候选追加「读取中…」后缀，不重建列表/不改排序。"""
        if not var_name or var_name in self._pending:
            return
        self._pending.add(var_name)
        self._update_existing_marks()

    def clear_pending(self, var_name: str):
        """清理读取中标记（成功/失败/重复/过期/取消/重载所有出口共用）。"""
        if var_name not in self._pending:
            return
        self._pending.discard(var_name)
        self._update_existing_marks()

    def reset_session(self):
        """重置搜索会话：增量更新"已添加"样式

        行为变更（v1.3 方案）：不再选中第一个未添加项，当前选中停留原位。
        触发时机：表格删除按钮、清空所有变量。
        注意：搜索栏内移除变量不调本方法（见 plot_variable_editor._on_variable_removed）。
        """
        self._update_existing_marks()

    def update_data_source(
        self,
        var_names: list[str],
        units: dict[str, str],
        validity: dict[str, int],
        loader=None,
    ):
        """就地更新数据源（数据重载/新加载场景）

        替换变量名/单位/有效性快照，保留搜索词，对新数据集执行一次
        全量重建（重新过滤+排序）。数据集已替换，重建列表与滚动条复位
        是正确语义。

        loader 是**新数据源**：换文件后 loader 实例已替换，旧 loader 的
        裸名 / 来源索引全部失效，不刷新就会拿旧文件的裸名去匹配新变量。
        缺省时保留当前 loader（只换变量集合的调用方）。

        由 PlotVariableEditorDialog.refresh_data_source 在加载完成后调用。
        """
        self._all_var_names = list(var_names)
        if loader is not None:
            self._loader = loader
            self._source_index = load_source_index(loader)
            self._name_index = load_original_name_index(loader)
        # R1：匹配源**只有裸名**（与左栏一致）
        self._lower_names = [
            bare_name(name, self._loader, index=self._name_index).lower()
            for name in self._all_var_names
        ]
        # 同名兄弟计数随数据源变化（徽标显示的依据）
        self._bare_counts = Counter(
            bare_name(name, self._loader, index=self._name_index)
            for name in self._all_var_names
        )
        self._units = dict(units) if units else {}
        self._validity = dict(validity) if validity else {}
        # 全为 -2（未知）时不显示色块，与 variable_list._all_validity_unknown 一致
        self._all_validity_unknown = all(v == -2 for v in self._validity.values())
        # 数据源已替换：旧数据上的读取中标记一并清理（coordinator 失效也会清）
        self._pending.clear()
        self._refresh_list()

    # ---------------- 防抖与刷新 ----------------

    def _on_text_changed(self, _text: str):
        """textChanged 触发：重置防抖定时器"""
        self._debounce_timer.start()  # 已在运行则重新计时
        if self.search_edit.text().strip():
            self._expand_candidates()
        else:
            self._collapse_candidates()

    def _refresh_list(self, select_first: bool = True):
        """实际执行过滤 + 排序 + 渲染（全量重建路径）

        仅在查询词变化（防抖定时器）或数据源替换（update_data_source）时调用；
        变量增删走增量路径 _update_existing_marks，不重建列表。

        Args:
            select_first: True 时选中第一个未添加项（方便连续 Enter 添加）
        """
        # 同步刷新已接管本次查询渲染：若 100ms 防抖定时器仍在倒计时，立即停止，
        # 避免后续超时再次全量重建并将 currentRow 重置到下一个未添加项。
        if self._debounce_timer.isActive():
            self._debounce_timer.stop()
        query = self.search_edit.text()
        # 空查询时不填充候选列表：避免折叠后隐藏项仍被 currentItem() 选中
        # 导致输入框为空时按 Enter 误添加第一个变量
        if not query.strip():
            self._filtered = []
            self.candidate_list.clear()
            self._update_status_bar(0)
            return
        self._filtered = self._filter_and_sort(query)
        self._populate_candidate_list(self._filtered, select_first=select_first)
        self._update_status_bar(len(self._filtered))

    # ---------------- 过滤与排序 ----------------

    def _filter_and_sort(self, query: str) -> list[str]:
        """根据关键词过滤并分级排序（OR 关系）

        过滤：空格分隔多个关键字，任一关键字命中即保留（OR 逻辑）。
        关键字支持通配符 `*`（任意长度）与 `?`（恰好一个字符），其余字符
        按字面量处理；不含通配符时仍走原子串匹配，行为零变化。

        排序优先级（统一多态，不区分单/多关键词）：
        1. last_hit_rank：命中的最后一个关键词索引越大越优先
           （越后输入的关键词匹配的变量越靠前，多关键词时自然生效）
        2. hit_count_rank：总命中数多 → 少
        3. validity_rank：有效 > 常数 > 无效
        4. 原始顺序（stable sort 保证）

        设计简化：已不再用 existing_rank 把"之前已添加"挪到末尾。
        所有变量（无论是否已添加）都按原始顺序排序，已添加仅通过样式区分
        （委托绘制灰色斜体 + "(已添加)" 后缀）。这样 add/remove 行为完全对称，
        列表永不因 add/commit 跳动。existing 集合只在 _populate_candidate_list
        中查询一次用于设置样式，不影响排序。

        与左侧变量列表 hide_non_matching 的 AND 逻辑不同：搜索栏用 OR，
        让用户输入多个关键字时能扩大搜索范围而非收窄。

        R1：匹配语料**只有裸名**（_lower_names 由裸名小写而来），与左栏
        口径完全一致。内部名不参与匹配，ECU / 设备 / 来源也不进语料；
        同名兄弟的裸名相同，贴裸名会命中全部同名兄弟。
        """
        q = query.strip()
        if not q:
            return list(self._all_var_names)

        keywords = q.split()
        # 每个关键词只编译一次，逐变量复用
        matchers = [KeywordMatcher(kw) for kw in keywords]

        results: list[tuple[int, int, int, int, str]] = []
        # 元组：(last_hit_rank, hit_count_rank, validity_rank, original_idx, name)
        for idx, (var_name, name_lower) in enumerate(zip(self._all_var_names, self._lower_names)):
            # OR 逻辑：任一关键字命中即保留
            # 同时统计命中数与「命中的最后一个关键词的索引」（单次遍历）
            last_hit_idx = -1
            hit_count = 0
            for i, matcher in enumerate(matchers):
                if matcher.matches_lower(name_lower):
                    last_hit_idx = i
                    hit_count += 1
            if last_hit_idx == -1:
                continue  # 无任何命中

            # validity_rank: 0=有效, 1=常数, 2=无效；未知(-2)按有效对待
            valid = self._validity.get(var_name, -2)
            if valid == 1 or valid == -2:
                validity_rank = 0
            elif valid == 0:
                validity_rank = 1
            else:  # -1
                validity_rank = 2

            # hit_count_rank：命中数越多越靠前（取负让 sort 升序时多的在前）
            hit_count_rank = -hit_count
            # last_hit_rank：命中的最后一个关键词索引越大越靠前（取负让大的排前）
            last_hit_rank = -last_hit_idx

            results.append((last_hit_rank, hit_count_rank, validity_rank, idx, var_name))

        # stable sort：按优先级升序，原始顺序作稳定兜底
        results.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
        return [name for _, _, _, _, name in results]

    # ---------------- 显示文本与增量标记更新 ----------------

    def _build_display_text(self, var_name: str, is_existing: bool) -> str:
        """统一构造候选项显示文本

        _update_existing_marks 与 _populate_candidate_list 共用，
        避免拼接逻辑漂移（单位格式、后缀文案等）。
        """
        unit = self._units.get(var_name, "")
        text = name_with_unit(self._display_name(var_name), unit)
        if is_existing:
            # 已添加样式优先；pending 与 existing 互斥（pending 变量尚未进 curves）
            text = f"{text} (已添加)"
        elif var_name in self._pending:
            text = f"{text}{config_module.PLOT_ADD_SEARCH_PENDING_SUFFIX}"
        return text

    def _display_name(self, var_name: str) -> str:
        """候选显示名：裸名；同名兄弟追加来源短标签。

        C4：候选列表原先直接显示内部名（MDF 的 Name_ECU_Dev 形态），
        用户会看到一串后缀。裸名在组内重名时会重复，因此重复时补来源
        短标签，与变量列表（C3）保持同一口径。
        """
        base = bare_name(var_name, self._loader, index=self._name_index)
        if self._bare_counts.get(base, 0) > 1:
            badge = source_short_label(
                self._loader, var_name, self._source_index
            )
            if badge:
                base = f"{base} ·{badge}"
        return base

    def _update_existing_marks(self):
        """增量更新"已添加"标记与样式：不重建列表、不改排序、不动滚动条

        查询词未变化时变量增删的增量路径：仅更新状态发生变化的 item
        的 DisplayRole 文本与 UserRole+2，无变化的 item 完全不动。
        幂等：重复调用无副作用（状态相同则 skip）。
        """
        if self.candidate_list.count() == 0:
            return
        existing = self._get_existing_set()
        for i in range(self.candidate_list.count()):
            item = self.candidate_list.item(i)
            var_name = item.data(Qt.ItemDataRole.UserRole)
            was_existing = bool(item.data(Qt.ItemDataRole.UserRole + 2))
            is_existing = var_name in existing
            was_pending = bool(item.data(Qt.ItemDataRole.UserRole + 3))
            is_pending = var_name in self._pending
            if was_existing == is_existing and was_pending == is_pending:
                continue
            item.setData(Qt.ItemDataRole.UserRole + 2, is_existing)
            item.setData(Qt.ItemDataRole.UserRole + 3, is_pending)
            item.setText(self._build_display_text(var_name, is_existing))

    def _select_next_unadded(self, from_var: str | None = None):
        """从 from_var 对应项往后找第一个未添加项并选中

        语义与旧版 select_first 分支一致：
        - 不回绕：只往后找，找不到则清除选中（currentRow=-1，与旧版全量
          重建后自然无选中的行为一致），用户按 ↓ 可重新从头选择
        - 依赖 _update_existing_marks() 已先行执行（标记状态必须是最新的）
        - 无需 blockSignals：setCurrentRow 不触发 itemClicked 等已连接信号
        """
        lst = self.candidate_list
        start_idx = 0
        if from_var is not None:
            for i in range(lst.count()):
                if lst.item(i).data(Qt.ItemDataRole.UserRole) == from_var:
                    start_idx = i
                    break
        for i in range(start_idx, lst.count()):
            item = lst.item(i)
            if not item.data(Qt.ItemDataRole.UserRole + 2):
                lst.setCurrentRow(i)  # 仅必要时滚动（ensureVisible），邻近项无跳动
                return
        # 找不到未添加项：清除选中（避免停留在刚添加项上，误按 Enter 会触发移除）
        lst.setCurrentRow(-1)

    # ---------------- 渲染 ----------------

    def _populate_candidate_list(self, filtered: list[str], select_first: bool = True):
        """渲染候选列表（全量重建）

        Args:
            select_first: True 时选中第一个未添加项（方便连续 Enter 添加）；
                         False 时不做任何选中动作
        """
        self.candidate_list.blockSignals(True)
        self.candidate_list.clear()

        existing = self._get_existing_set()

        for var_name in filtered:
            is_existing = var_name in existing
            valid = self._validity.get(var_name, -2)

            item = QListWidgetItem(self._build_display_text(var_name, is_existing))
            # 提示不带 "(已添加)" 后缀：状态只影响显示文本，不影响完整名
            item.setToolTip(
                identity_tooltip(
                    self._loader,
                    var_name,
                    self._units.get(var_name, ""),
                    self._source_index,
                    self._name_index,
                )
            )
            item.setData(Qt.ItemDataRole.UserRole, var_name)
            item.setData(Qt.ItemDataRole.UserRole + 1, valid)
            item.setData(Qt.ItemDataRole.UserRole + 2, is_existing)
            item.setData(Qt.ItemDataRole.UserRole + 3, var_name in self._pending)
            # 已添加项不再禁用：保持可选可激活，点击/Enter 触发移除（与添加逻辑对称）
            # 视觉上仍通过委托灰色斜体 + "(已添加)" 后缀区分

            self.candidate_list.addItem(item)

        if select_first:
            # 从索引 0 起选中第一个"未添加"项（查询词变化后可直接 Enter 添加）
            for i in range(self.candidate_list.count()):
                item = self.candidate_list.item(i)
                if not item.data(Qt.ItemDataRole.UserRole + 2):
                    self.candidate_list.setCurrentRow(i)
                    break
            # 找不到未添加项：保持不选中（currentRow=-1），用户按 ↓ 可重新从头选择

        self.candidate_list.blockSignals(False)

    def _update_status_bar(self, count: int):
        self.status_label.setText(
            f"找到 {count} 个变量 | Enter 添加/移除 | ↑↓ 移动 | Esc 清空"
        )

    # ---------------- 展开/折叠 ----------------

    def _collapse_candidates(self):
        self.candidate_list.hide()
        self.status_label.hide()

    def _expand_candidates(self):
        self.candidate_list.show()
        self.status_label.show()

    # ---------------- 弱引用查询 ----------------

    def _get_existing_set(self) -> set[str]:
        """通过弱引用实时查询当前 plot 已添加的变量集合（统一版：仅查 curves 字典）"""
        pw = self._plot_ref() if self._plot_ref is not None else None
        if pw is None:
            return set()
        existing: set[str] = set()
        curves = getattr(pw, "curves", None)
        if curves:
            existing.update(curves.keys())
        return existing

    # ---------------- 候选项操作 ----------------

    def _move_candidate_selection(self, offset: int):
        """在候选列表内移动高亮，跳过已禁用项"""
        count = self.candidate_list.count()
        if count == 0:
            return
        current = self.candidate_list.currentRow()
        if current < 0:
            current = 0 if offset > 0 else count - 1
        # 向前/向后找下一个可选项
        for step in range(1, count + 1):
            target = (current + offset * step) % count
            if target < 0:
                target += count
            item = self.candidate_list.item(target)
            if item is not None and (item.flags() & Qt.ItemFlag.ItemIsEnabled):
                self.candidate_list.setCurrentRow(target)
                return

    def _accept_current_candidate(self):
        """Enter 触发：发射当前高亮变量（已添加 → 移除；未添加 → 添加）"""
        # 双保险：候选列表隐藏或为空时不响应
        # （_refresh_list 已保证空查询时不填充列表，此处防御性兜底）
        if not self.candidate_list.isVisible() or self.candidate_list.count() == 0:
            return
        item = self.candidate_list.currentItem()
        if item is None:
            return
        if not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return
        var_name = item.data(Qt.ItemDataRole.UserRole)
        if var_name:
            is_existing = item.data(Qt.ItemDataRole.UserRole + 2)
            # 键盘触发：refresh 后选中下一个未添加项
            self._last_input_was_mouse = False
            if is_existing:
                # 已添加 → 移除
                self.variable_removed.emit(var_name)
            else:
                # 未添加 → 添加
                self.variable_selected.emit(var_name)

    def _on_item_clicked(self, item: QListWidgetItem):
        """单击候选项 → 已添加则移除；未添加则添加

        Spotlight 心智模型：单击即操作。已添加项通过委托灰色斜体 + "(已添加)" 后缀区分，
        点击已添加项触发移除（与添加逻辑对称）。

        防抖：仅对"同一变量的快速二次点击"防抖（避免双击同一变量 toggle）。
        不同变量的快速点击是合法的连续操作，零延迟响应。
        """
        if not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return
        var_name = item.data(Qt.ItemDataRole.UserRole)
        if not var_name:
            return
        # 防抖判断：同一变量在间隔内再次点击才阻塞
        now = self._click_monotonic()
        if (self._last_click_var == var_name
                and (now - self._last_click_time) * 1000 < self._click_interval_ms):
            return
        self._last_click_var = var_name
        self._last_click_time = now

        is_existing = item.data(Qt.ItemDataRole.UserRole + 2)
        # 鼠标触发：增量路径保持当前位置，滚动条与选中完全不动
        self._last_input_was_mouse = True
        if is_existing:
            # 已添加 → 移除
            self.variable_removed.emit(var_name)
        else:
            # 未添加 → 添加
            self.variable_selected.emit(var_name)

    # ---------------- 事件过滤（焦点分区） ----------------

    def eventFilter(self, obj, event):
        """拦截搜索框的方向键 / Enter / Esc，避免穿透到下方表格"""
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if obj is self.search_edit:
                if key == Qt.Key.Key_Up:
                    self._move_candidate_selection(-1)
                    return True
                if key == Qt.Key.Key_Down:
                    self._move_candidate_selection(1)
                    return True
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    self._accept_current_candidate()
                    return True
                if key == Qt.Key.Key_Escape:
                    if self.search_edit.text():
                        self.search_edit.clear()
                    else:
                        self.escape_pressed.emit()
                    return True
                # Ctrl+A 让 QLineEdit 默认处理（全选）
                # Tab 默认行为：切到下一个控件
            elif obj is self.candidate_list:
                if key == Qt.Key.Key_Escape:
                    # 候选列表聚焦时 Esc → 焦点回到搜索框
                    self.search_edit.setFocus()
                    return True
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    # 候选列表聚焦时 Enter → 添加当前高亮项
                    self._accept_current_candidate()
                    return True
        return super().eventFilter(obj, event)
