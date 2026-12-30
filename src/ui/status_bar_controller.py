"""状态栏控制器（R-16③）：从 `MainWindow` 抽出的状态栏与抽屉职责。

职责边界
--------
* **控件与状态仍全部挂在 `MainWindow`（`mw`）上**：本模块只做"谁来写、什么时候
  写"，不新增任何状态字段。这样 E2E / component 测试里对
  `_file_segment` / `_message_label` / `_can_db_drawer` 等属性的直接断言零回归。
* **跨方法调用一律走 `mw.<method>`**：宿主上的薄委托是唯一入口，测试对
  `mw._broadcast` / `mw._close_status_drawers` / `mw.clear_status_message` 的覆写
  必须仍然命中（spy 语义不能被 controller 内部自调用绕过）。
* `ElideStatusBar` / `StatusSegment` 已迁入 `src/ui/widgets/status_bar_widgets.py`
  （R-16④），本模块顶层直接导入；keyword-only 参数保留为默认值，仍可覆盖注入。

模块常量是唯一真相源：`main_window` 只是再导出同一批对象（E2E 里
`monkeypatch.setitem(STATUS_MESSAGE_TIMEOUT_MS, ...)` 靠"同对象"原地生效）。
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QWidget

from src.core.config import DEFAULT_CURVE_COLOR
from src.ui import theme
from src.ui.main_window_base_manager import MainWindowBaseManager
from src.ui.widgets.status_bar_widgets import ElideStatusBar, StatusSegment
from src.ui.widgets.status_drawer import CanDbDrawer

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


# ----------------------------------------------------------------------
# 无状态模块级转发函数
# ----------------------------------------------------------------------
# 这些入口要能吃"不是 MainWindow 的宿主"：既有对普通替身的非绑定调用
# （`MainWindow._announce_cleared_plots(host, ...)`），也有根本没有
# `status_bar_controller` 的极简宿主（含不可弱引用的 SimpleNamespace）。
# 所以它们只碰 `mw` 上明确要用的属性，不经过 controller。
def update_title_for(mw: Any, file_path: str = "") -> None:
    """标题只承载三件事：当前文件名、软件名、版本号。"""
    file_name = os.path.basename(file_path) if file_path else ""
    default_title = getattr(mw, "defaultTitle", "")
    if file_name:
        mw.setWindowTitle(f"{file_name} - {default_title}")
    else:
        mw.setWindowTitle(default_title)


def axis_segment_text_for(
    mw: Any,
    factor: float,
    offset: float,
    always_show_correction: bool = False,
) -> str:
    """按**给定**的 factor/offset 算出 x 轴段该显示什么。

    单独一层是给抽屉的预览行用的：预览必须在不动 `mw.factor` 的前提下
    算出"改完会长什么样"，两处共用一套文案才不会预览一个说法、落地
    另一个说法。

    常态只报轴身份：没修正过时那串系数是恒等的 1 / 反推出来的采样率，
    读它不如去读抽屉。只有真的修正过，才把**生效**的比例系数与偏移量摆
    出来 —— 这一句要回答的是"现在横轴被折成了什么"，所以系数与偏移同时
    给出，只改其一也两句都给，避免同一位置文案长度随改动类型抖动。

    `always_show_correction` 给抽屉的预览行用：状态栏是常驻段，默认值写
    出来是噪音；抽屉是正在编辑基准的地方，`系数 1 / 偏移 0` 本身就是
    "我还没改"的确认，空着反而像这里没数据。
    """
    loader = getattr(mw, "loader", None)
    axis_label = (getattr(loader, "time_axis_label", "") or "Index") if loader else "Index"
    factor = factor or 1.0
    factor_default = getattr(mw, "_factor_default", 1.0)
    corrected = (
        always_show_correction
        or abs(factor - factor_default) > 1e-12
        or abs(offset) > 1e-12
    )
    if not corrected:
        return f"x轴：{axis_label}"
    return f"x轴：{axis_label}（比例系数:{factor:g}, 偏移量:{offset:g}）"


def announce_applied_for(
    mw: Any,
    label: str,
    ratio: float,
    unmatched,
    remapped: int = 0,
    demoted: int = 0,
) -> None:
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
        mw._broadcast(text, level="warn")
    else:
        mw._broadcast(text)


def announce_cleared_plots_for(mw: Any, label: str, curves: int) -> None:
    """清除绘图之后的播报，三条入口共用（顶部当前页 / 右键子图 / 双击中键子图）。

    只在真有曲线被清掉时出声 —— 清一遍本来就没曲线的子图，屏上什么都没变，
    不该占消息区（这条守卫顺带保证文案里的数目 ≥1）。
    """
    if curves <= 0:
        return
    mw._broadcast(f"{label} · {curves} 条曲线")


def show_status_message_for(mw: Any, message: str) -> None:
    """一次性动作的全局反馈（状态栏右区播报，按级别自动回收）。"""
    mw._broadcast(message)


# ----------------------------------------------------------------------
# 抽屉 / 详情窗打开器收敛
# ----------------------------------------------------------------------
def _make_file_info_drawer(mw: Any) -> Any:
    # 函数内 import：保住测试对模块类的 monkeypatch，且不让顶层拉起整条抽屉链
    from src.ui.widgets.status_drawer import FileInfoDrawer

    return FileInfoDrawer(mw)


def _make_file_detail_dialog(mw: Any) -> Any:
    from src.ui.dialogs.file_detail_dialog import FileDetailDialog

    return FileDetailDialog(mw)


def _make_axis_drawer(mw: Any) -> Any:
    from src.ui.widgets.status_drawer import XAxisDrawer

    return XAxisDrawer(mw)


@dataclass(frozen=True, slots=True)
class _DrawerSpec:
    """一扇抽屉 / 详情窗的打开规约（4 份配置的唯一差异）。"""

    loading_action: str
    attr_name: str
    factory: Callable[[Any], Any] | None
    keep_self: bool
    open_call: Callable[[Any, Any], bool]
    failure_message: str


_DRAWER_SPECS: dict[str, _DrawerSpec] = {
    "file_info": _DrawerSpec(
        loading_action="查看文件信息",
        attr_name="_file_info_drawer",
        factory=_make_file_info_drawer,
        keep_self=True,
        open_call=lambda d, mw: d.open_for(mw, elapsed_s=mw._last_load_elapsed),
        failure_message="窗口高度不足，放大主窗口后再查看文件信息",
    ),
    "file_detail": _DrawerSpec(
        loading_action="查看文件详情",
        attr_name="_file_detail_dialog",
        factory=_make_file_detail_dialog,
        keep_self=False,
        open_call=lambda d, mw: d.open_for(mw.loader),
        failure_message="当前文件没有可展示的文件级信息",
    ),
    "axis": _DrawerSpec(
        loading_action="改 x 轴基准",
        attr_name="_axis_drawer",
        factory=_make_axis_drawer,
        keep_self=True,
        open_call=lambda d, mw: d.open_for(mw),
        failure_message="窗口高度不足，放大主窗口后再设置 x 轴基准",
    ),
    "can": _DrawerSpec(
        loading_action="重选 CAN 数据库",
        attr_name="_can_db_drawer",
        factory=None,  # 开机即建（init_status_bar）
        keep_self=True,
        open_call=lambda d, mw: d.open_for(mw),
        failure_message="窗口高度不足，放大主窗口后再查看 CAN 数据库",
    ),
}


class StatusBarController(MainWindowBaseManager):
    """状态栏 + 抽屉的控制器：所有控件与状态字段仍挂在 `mw` 上。"""

    # ------------------------------------------------------------------
    # 私有静态 helper
    # ------------------------------------------------------------------
    @staticmethod
    def _edge_spacer(width: int = 4) -> QWidget:
        """状态栏两端留白：macOS / Win11 的窗口圆角会切掉贴边的文字。"""
        spacer = QWidget()
        spacer.setFixedWidth(width)
        return spacer

    @staticmethod
    def _vline_separator() -> QFrame:
        """段间竖线：Plain 单笔 + 指定色，只画一条线。

        ``Shadow.Sunken`` 会把这条线交给平台样式画成"暗 + 亮"两笔的 3D 凹槽：
        实测（offscreen/Fusion）单元格 x=[150,153) 里 150=#9f9f9f、151=#ffffff
        两列都有墨迹，且落在单元格左沿 —— 状态栏只有 22 px 高，凹槽两笔加上
        Windows 高 DPI 缩放就是肉眼看到的"细-粗-细"三条、还不居中。
        ``Plain`` 走 ``qDrawPlainLine``，一笔、画在单元格正中。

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

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def init_status_bar(
        self, *, status_bar_cls=ElideStatusBar, segment_cls=StatusSegment
    ) -> None:
        """构建状态栏；`status_bar_cls` / `segment_cls` 默认取 widgets 模块的实现。

        两个参数保留为可覆盖入口，便于单测注入替身。

        信号一律连到 `mw` 的绑定方法（而不是本 controller）：controller 不是
        QObject，直连会破坏 `QObject::destroyed` 的自动断连，并给
        `test_no_instance_dynamic_metaobject.py` 添 offender。
        """
        mw = self.mw
        status_bar = status_bar_cls(mw)
        status_bar.setSizeGripEnabled(False)
        # 关掉样式给状态栏每个 item 画的边框。
        #
        # Windows 样式会在 item 之间的 6 px 间隙里画一对明暗边框（实测：
        # "变量 ↔ x轴" 那 15 px 间隙里有 5 列墨迹、其中 3 条比背景暗，
        # "csv" 左边还有 2 条），于是我们那一根竖线被夹在中间，看起来像三条
        # 竖线。``QStatusBar::item { border: none; }`` 是治这个症状的惯用规则，
        # 实测三个区间收敛到 0 / 1 / 1 条。
        #
        # 作用域只有这条状态栏；macOS/Fusion 本来就不画这些边框，实测加与不加
        # 整条栏 0 像素变化。
        status_bar.setStyleSheet("QStatusBar::item { border: none; }")
        mw.setStatusBar(status_bar)

        status_bar.addWidget(self._edge_spacer())

        mw._file_segment = segment_cls(
            "未加载文件", tip="加载数据文件后，点击这里查看文件信息"
        )
        mw._file_segment.clicked.connect(mw._open_file_info_drawer)
        status_bar.addWidget(mw._file_segment)

        mw._axis_segment = segment_cls("x轴：—", tip="点击设置 x 轴采样频率与偏移")
        mw._axis_segment.clicked.connect(mw._open_axis_drawer)
        mw._axis_segment.hide()
        #: 锁定态（L3）会把段文字染钴蓝加粗，解锁时还原这份默认色
        mw._axis_segment_default_color = mw._axis_segment.palette().color(
            QPalette.ColorRole.WindowText
        )

        mw._segment_separator = self._vline_separator()
        mw._segment_separator.hide()
        status_bar.addWidget(mw._segment_separator)

        status_bar.addWidget(mw._axis_segment)

        # CAN 段：紧接 x 轴段之后 —— normal 区的最后一个，窗口压窄时天然最先
        # 该被收纳（§6.3）。文案由 _update_can_db_ui 写；非 BLF 数据源时与
        # 自己的分隔符成组隐藏。分隔符必须新起实例：_segment_separator 是
        # x 轴段专用的，两段共用一条线会让显隐分组错乱。
        mw._can_segment = segment_cls("CAN：—", tip="点击查看 CAN 数据库与未匹配报文")
        mw._can_segment.clicked.connect(mw._open_can_drawer)
        mw._can_segment.hide()
        mw._can_segment_text = ""

        mw._can_segment_separator = self._vline_separator()
        mw._can_segment_separator.hide()
        status_bar.addWidget(mw._can_segment_separator)
        status_bar.addWidget(mw._can_segment)

        mw._plot_add_pending_label = QLabel("")
        mw._plot_add_pending_label.setObjectName("plot_add_pending")
        mw._plot_add_pending_label.setToolTip("")
        mw._plot_add_pending_label.hide()
        status_bar.addPermanentWidget(mw._plot_add_pending_label)

        mw._message_text = ""
        mw._message_level = "info"
        mw._message_label = QLabel("")
        status_bar.addPermanentWidget(mw._message_label)

        # 日志前的竖线与消息同进退：_message_label 空闲时是常驻空标签
        # （实测仍占一个 7 px 单元格），线一直亮着就成了右边一条左边没内容的
        # 孤线。跟着消息显隐，和 _segment_separator 跟着 x 轴段显隐同一套逻辑。
        mw._log_separator = self._vline_separator()
        mw._log_separator.hide()
        status_bar.addPermanentWidget(mw._log_separator)
        mw._log_segment = segment_cls("日志", tip="打开日志窗口")
        mw._log_segment.clicked.connect(mw.show_log_window)
        status_bar.addPermanentWidget(mw._log_segment)

        status_bar.addPermanentWidget(self._edge_spacer())

        mw._status_busy = False
        mw._cursor_overridden = False
        mw._load_elapsed_started = 0.0
        mw._loading_path = ""
        mw._last_load_elapsed = None
        mw._file_info_drawer = None
        mw._file_detail_dialog = None
        mw._axis_drawer = None
        mw._load_elapsed_timer = QTimer(mw)
        mw._load_elapsed_timer.setInterval(mw.LOAD_ELAPSED_TICK_MS)
        mw._load_elapsed_timer.timeout.connect(mw._tick_load_elapsed)
        mw._message_hide_timer = QTimer(mw)
        mw._message_hide_timer.setSingleShot(True)
        mw._message_hide_timer.timeout.connect(mw.clear_status_message)

        # CAN 抽屉开机即建（§6.4）：_handle_cli_args 在 __init__ 里就会走
        # load_csv_file → _update_can_db_ui 摸段与 banner，晚建一步就静默不更新；
        # banner 必须从构造起就是它的子控件 —— 先无 parent、开抽屉时才 setParent
        # 会在桌面上浮一条 44px 彩条，而 isHidden() 断言看不见这一形态。
        mw._can_db_drawer = CanDbDrawer(mw)
        mw.can_db_banner = mw._can_db_drawer.banner

    # ------------------------------------------------------------------
    # 抽屉
    # ------------------------------------------------------------------
    def open_drawer(self, key: str) -> None:
        """按 `_DRAWER_SPECS` 的配置打开抽屉 / 详情窗（未知 key 抛 KeyError）。

        闸门次序不可反转：加载期闸门先于 `loader is None` —— 加载期 loader
        随时会被换掉，此时"尚未加载数据文件"是错的提示。
        """
        mw = self.mw
        spec = _DRAWER_SPECS[key]
        if mw.reject_when_loading(spec.loading_action):
            return
        if mw.loader is None:
            mw._broadcast("尚未加载数据文件", level="warn")
            return

        target = getattr(mw, spec.attr_name, None)
        if target is None and spec.factory is not None:
            target = spec.factory(mw)
            setattr(mw, spec.attr_name, target)

        mw._close_status_drawers(keep=target if spec.keep_self else None)
        if not spec.open_call(target, mw):
            mw._broadcast(spec.failure_message, level="warn")

    def status_drawers(self) -> list:
        """已创建的状态栏抽屉清单（尚未创建的不出现在里面）。

        `_file_detail_dialog` 是独立窗而非状态栏抽屉，刻意不在清单里。
        """
        mw = self.mw
        return [
            drawer
            for drawer in (
                getattr(mw, "_file_info_drawer", None),
                getattr(mw, "_axis_drawer", None),
                getattr(mw, "_can_db_drawer", None),
            )
            if drawer is not None
        ]

    def close_status_drawers(self, keep=None) -> None:
        """收起状态栏抽屉；同一时刻只留一扇。

        两扇抽屉都能改/看 x 轴相关的东西，叠在一起用户分不清刚点的是哪一段。
        """
        mw = self.mw
        for drawer in mw._status_drawers():
            if drawer is not keep and drawer.isVisible():
                drawer.hide()

    def reposition_status_drawers(self) -> None:
        """主窗口移动/缩放后把抽屉重新贴回状态栏上方。"""
        mw = self.mw
        for drawer in mw._status_drawers():
            if drawer.isVisible():
                drawer.reposition()

    # ------------------------------------------------------------------
    # 消息区
    # ------------------------------------------------------------------
    def status_elided(self, text: str) -> str:
        """超长文案按 … 截断：状态栏不参与最小宽度，但也不该吃掉整行。"""
        mw = self.mw
        label = mw._message_label
        budget = max(120, int(mw.width() * STATUS_MESSAGE_WIDTH_RATIO))
        return label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, budget)

    def reapply_status_elision(self) -> None:
        mw = self.mw
        if not hasattr(mw, "_message_label"):
            return  # _load_window_context 里的 resize 早于状态栏构建
        mw._message_label.setText(mw._status_elided(mw._message_text))

    def broadcast(self, message: str, level: str = "info") -> None:
        """右区播报。错误常驻，其余按 STATUS_MESSAGE_TIMEOUT_MS 自动回收。"""
        mw = self.mw
        mw._logger.info(message)
        mw._message_text = message
        mw._message_level = level
        mw._message_label.setText(mw._status_elided(message))
        mw._message_label.setToolTip(message)
        mw._log_separator.setVisible(bool(message))
        mw._apply_can_segment_fit()
        timeout = STATUS_MESSAGE_TIMEOUT_MS.get(level)
        if timeout:
            mw._message_hide_timer.start(timeout)
        else:
            mw._message_hide_timer.stop()

    def clear_status_message(self) -> None:
        """错误级消息不被自动回收，避免根因还没看清就被抹掉。"""
        mw = self.mw
        if mw._message_level == "error" or mw._status_busy:
            return
        mw._message_text = ""
        mw._message_label.setText("")
        mw._message_label.setToolTip("")
        mw._log_separator.hide()
        mw._apply_can_segment_fit()

    def set_plot_add_pending(self, count: int, current_label: str = "") -> None:
        """状态栏持久 pending 文案（Phase 2 加载态：数量 + 可选当前变量摘要）。

        独立于一次性 _broadcast/_message_label：pending 期间常驻，count 归零
        （成功/失败/重复/过期/取消/reload/关闭所有出口）立即隐藏清空。
        """
        mw = self.mw
        try:
            label_widget = getattr(mw, "_plot_add_pending_label", None)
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

    def set_busy_cursor(self, busy: bool) -> None:
        """沙漏光标只在加载期覆盖，成对调用避免光标覆盖栈泄漏。"""
        mw = self.mw
        if busy and not mw._cursor_overridden:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            mw._cursor_overridden = True
        elif not busy and mw._cursor_overridden:
            QApplication.restoreOverrideCursor()
            mw._cursor_overridden = False

    # ------------------------------------------------------------------
    # 段与标题
    # ------------------------------------------------------------------
    def update_title(self, file_path: str = "") -> None:
        update_title_for(self.mw, file_path)

    def update_file_status(
        self, file_path: str, row_count: int, channel_count: int, elapsed_s: float
    ) -> None:
        """加载收尾：刷新标题与左/中两段。

        行数与耗时不进常驻段（对绘图不可执行），只留在日志与左段抽屉里。
        耗时得存一份（`_last_load_elapsed`）：它是加载链路算出来的量，
        loader 里没有，抽屉打开时才要用的话已经拿不到了。

        MDF 的行数是"最大通道组的声明记录数"（cycles_nr 取 max），口径与
        CSV/Excel 的实际行数不同，因此不在界面上冒充"N 行"。
        """
        mw = self.mw
        mw._update_title(file_path)
        suffix = os.path.splitext(file_path)[1].lstrip(".").lower() or "?"
        mw._file_segment.setText(f"{suffix}文件 · {channel_count} 个变量")
        mw._file_segment.setToolTip(os.path.abspath(file_path))
        mw._last_load_elapsed = elapsed_s
        mw._update_axis_segment()
        mw._logger.info(
            "加载完成: %s（%d 行 / %d 变量 / 耗时 %.2fs）",
            os.path.basename(file_path),
            row_count,
            channel_count,
            elapsed_s,
        )

    def axis_segment_text(
        self,
        factor: float,
        offset: float,
        always_show_correction: bool = False,
    ) -> str:
        return axis_segment_text_for(
            self.mw, factor, offset, always_show_correction=always_show_correction
        )

    def update_axis_segment(self) -> None:
        """x 轴段：轴身份取自 loader，被修正过时补上生效的系数与偏移。

        轴标题被 DEFAULT_SHOW_X_AXIS_LABEL=False 关掉了，这一段是全软件唯一
        能看出"横轴是时间还是样本序号、时间基准是多少"的地方。
        """
        mw = self.mw
        loader = getattr(mw, "loader", None)
        if loader is None:
            mw._axis_segment.hide()
            mw._segment_separator.hide()
            return

        text = mw._axis_segment_text(mw.factor, mw.offset)
        if getattr(mw, "_x_axis_locked", False):
            text += " · 已锁定"
        mw._axis_segment.setText(text)
        mw._apply_axis_segment_lock_style()
        mw._segment_separator.show()
        mw._axis_segment.show()
        mw._apply_can_segment_fit()

    def apply_axis_segment_lock_style(self) -> None:
        """L3：锁定时段文字钴蓝加粗，解锁还原默认色/字重。

        色走 palette(WindowText)、字重走 QFont —— 与抽屉 manual_check 同一
        套路：给 QLabel 上 QSS 会被 QStyleSheetStyle 接管、退出平台绘制。
        钴蓝取曲线首色同源（DEFAULT_CURVE_COLOR），不是 theme.ACCENT。
        """
        mw = self.mw
        seg = mw._axis_segment
        locked = getattr(mw, "_x_axis_locked", False)
        pal = seg.palette()
        pal.setColor(
            QPalette.ColorRole.WindowText,
            QColor(DEFAULT_CURVE_COLOR) if locked else mw._axis_segment_default_color,
        )
        seg.setPalette(pal)
        font = seg.font()
        font.setBold(locked)
        seg.setFont(font)

    def update_can_segment(self, text: str, tip: str = "") -> None:
        """CAN 段：文案与 tooltip 由 file_loader_manager 写（三态见 §6.3）。

        非 BLF 数据源或未加载时传空串即整段收纳（含自己的竖线）；空串把
        控件文案一并清掉，避免换回 BLF 前留着上一份数据的旧文案 —— 段的
        宽度判据（`_can_segment_text`）与控件文案同进同出，不各说各话。
        """
        mw = self.mw
        mw._can_segment_text = text
        mw._can_segment.setToolTip(tip)
        if not text:
            mw._can_segment.setText("")
            mw._can_segment.hide()
            mw._can_segment_separator.hide()
            return
        mw._can_segment.setText(text)
        mw._can_segment_separator.show()
        mw._can_segment.show()
        mw._apply_can_segment_fit()

    def apply_can_segment_fit(self) -> None:
        """窄窗口下收纳 CAN 段：宽度不够时隐藏，腾给消息区。

        判据用「各项 sizeHint 显式求和」而不是 ``status_bar.sizeHint()``：
        后者随 CAN 段自身的显隐变化，隐藏后 bar 变窄 → 一放开就又够宽 →
        显隐来回抖动。求和里**始终计入** CAN 段与竖线（不按当前可见性），
        阈值就成了一个与显隐无关的常数，同一宽度下决策稳定。

        先判 `_can_segment_text` 再碰 `statusBar()`：早于状态栏构建的
        resize 会让 `statusBar()` 惰性造出一条栏来。
        """
        mw = self.mw
        if not getattr(mw, "_can_segment_text", ""):
            return
        status_bar = mw.statusBar()
        if status_bar is None:
            return  # _load_window_context 的 resize 早于状态栏构建
        needed = (
            mw._file_segment.sizeHint().width()
            + mw._can_segment.sizeHint().width()
            + mw._message_label.sizeHint().width()
            + mw._log_segment.sizeHint().width()
            + CAN_SEGMENT_RESERVE
        )
        if not mw._axis_segment.isHidden():
            needed += mw._axis_segment.sizeHint().width()
        crowded = status_bar.width() < needed
        mw._can_segment.setVisible(not crowded)
        mw._can_segment_separator.setVisible(not crowded)

    # ------------------------------------------------------------------
    # 加载期反馈
    # ------------------------------------------------------------------
    def begin_load_feedback(self, file_path: str) -> None:
        mw = self.mw
        mw._status_busy = True
        mw.sync_action_buttons()
        mw._loading_path = file_path
        mw._load_elapsed_started = time.monotonic()
        mw._message_hide_timer.stop()
        # 抽屉里的路径/大小/基准属于旧 loader，加载一开始就会被换掉；留着它
        # 等于让用户对着正在失效的快照抄数据
        mw._close_status_drawers()
        mw._broadcast(f"正在加载 {os.path.basename(file_path)} … 0s")
        mw._load_elapsed_timer.start()
        mw._set_busy_cursor(True)

    def tick_load_elapsed(self) -> None:
        """秒表只回答"还在干活吗"，不假装知道剩余百分比。"""
        mw = self.mw
        if not mw._status_busy:
            mw._load_elapsed_timer.stop()
            return
        elapsed = int(time.monotonic() - mw._load_elapsed_started)
        name = os.path.basename(mw._loading_path or "")
        mw._message_text = f"正在加载 {name} … {elapsed}s"
        mw._message_label.setText(mw._status_elided(mw._message_text))

    def end_load_feedback(self, hint: str = "", level: str = "info") -> None:
        mw = self.mw
        mw._status_busy = False
        mw.sync_action_buttons()
        mw._load_elapsed_timer.stop()
        mw._set_busy_cursor(False)
        if hint:
            mw._broadcast(hint, level=level)
        else:
            mw._message_hide_timer.stop()
            mw.clear_status_message()

    # ------------------------------------------------------------------
    # 播报转发
    # ------------------------------------------------------------------
    def announce_applied(
        self,
        label: str,
        ratio: float,
        unmatched,
        remapped: int = 0,
        demoted: int = 0,
    ) -> None:
        announce_applied_for(self.mw, label, ratio, unmatched, remapped, demoted)

    def announce_cleared_plots(self, label: str, curves: int) -> None:
        announce_cleared_plots_for(self.mw, label, curves)

    def show_status_message(self, message: str) -> None:
        show_status_message_for(self.mw, message)
