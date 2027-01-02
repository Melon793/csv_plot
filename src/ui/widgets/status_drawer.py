"""状态栏上翻抽屉（P0-2）：贴在状态栏上方的轻量弹层。

外壳 :class:`StatusDrawer` 只管"贴在状态栏正上方 + 生命周期"，内容通过
``set_body`` 注入：文件信息抽屉（Step B）放一张键值表，x 轴时间基准抽屉
（Step C）放一组输入控件。

为什么用 ``Qt.WindowType.Popup`` 而不是自绘遮罩或普通子控件：

- Esc 关闭、点击外部关闭、随主窗口失焦收起 —— 全部是 Qt popup 的既有行为，
  自己实现要挂全局事件过滤器，那是本仓踩过的重入坑位。
- 不占用 ``QMainWindow`` 的中央布局：抽屉若作为中央区控件插入，会把绘图区
  往上顶，等于把 P0-2 已经论证过的"常驻行占高"换个形式复现。

代价是抽屉打开期间主窗口被它独占鼠标。这符合"看一眼信息 / 改一个参数"的
短交互定位，因此接受。
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QIcon,
    QKeySequence,
    QPainter,
    QPalette,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from src.core.config import (
    BLF_DB_COLOR_ERROR,
    DEFAULT_CURVE_COLOR,
    BLF_DB_COLOR_OK,
    BLF_DB_COLOR_WARN,
    BLF_DB_COL_WIDTHS,
    PATH_COPY_QUOTE,
    PATH_COPY_STYLE,
    STATUS_DRAWER_EDGE_MARGIN,
    STATUS_DRAWER_MIN_HEIGHT,
    STATUS_DRAWER_WIDTH,
    STATUS_DRAWER_WIDTH_AXIS,
    X_AXIS_FACTOR_MAX,
    X_AXIS_FACTOR_MIN,
    X_AXIS_FREQUENCY_PRESETS,
)
from src.core.logger import get_logger
from src.data.can_bindings import format_bus_channel
from src.data.can_database import path_key as _binding_path_key
from src.data.file_info import KEY_FILE_NAME, KEY_FOLDER, build_file_rows
from src.data.var_info import ROW_KEY_FILE_PATH
from src.ui import theme
from src.ui.widgets.can_db_banner import CanDbBanner
from src.ui.widgets.elided_label import ElidedLabel
from src.utils.paths import format_for_copy

logger = get_logger(__name__)

#: 值会被列宽裁掉、需要一键取全文的两行
_COPY_KEYS = {KEY_FILE_NAME, ROW_KEY_FILE_PATH}
#: 值是目录、交给系统文件管理器打开的那行
_REVEAL_KEYS = {KEY_FOLDER}
#: 值可能被列宽裁掉的三行：只有它们用只读 QLineEdit 当值控件（有视口，框外的字
#: 才拉选得到）。与 _COPY_KEYS 刻意不同：作者定过「所在文件夹」只留「打开」，
#: 所以那一行要字段框但不要复制
_CLIP_KEYS = {KEY_FILE_NAME, ROW_KEY_FILE_PATH, KEY_FOLDER}
#: 路径缺失时 file_info 给的占位符，复制它等于复制一个无意义的横杠
_PLACEHOLDER = "-"


def reveal_in_file_manager(file_path: str, folder: str) -> str:
    """在系统文件管理器里定位文件（选中它，而不是只打开目录）。

    返回空串表示已把请求交给系统，非空是失败原因。三平台各一支：macOS
    ``open -R``、Windows ``explorer /select,`` 支持"打开目录并选中该文件"，
    Linux 的 ``xdg-open`` 没有选中语义，只能开目录。

    macOS / Linux 走 argv 列表，不拼 shell 字符串：文件路径里的空格、``&``、
    ``$`` 都是常事（本仓 paths 模块为此专门做过引号策略），拼进一条命令串就是
    命令注入与断词两个坑。

    Windows 是**唯一例外**，必须传单个字符串，理由见 win32 分支的实测注释。这不
    违反上面那条：``Popen(str)`` 在 Windows 上把整串原样交给 ``CreateProcessW``
    的 ``lpCommandLine``，中间没有 cmd.exe，所以 ``&`` ``%`` ``$`` 反引号全是普通
    字符；而引号包不住也逃不出——上面 ``os.path.exists`` 已经保证这是条真实路径，
    NTFS 不允许文件名含 ``"``。
    """
    target = file_path or folder
    if not target:
        return "没有可打开的路径"
    if not os.path.exists(target):
        return "文件已不在原位置"

    if sys.platform == "darwin":
        args = ["open", "-R", file_path] if file_path else ["open", folder]
    elif sys.platform == "win32":
        # explorer 的 /select 必须是**一个**参数且逗号后无空格；它成功时也常
        # 返回非零退出码，因此不看返回码。
        #
        # 引号只能加在逗号**之后**，所以这里不能传 list：Popen 收到 list 会先过
        # subprocess.list2cmdline，它的规则是"参数含空格就把整个参数包进引号"，
        # 对 / 开头的开关参数没有例外，于是得到 ``explorer "/select,路径"``。
        # explorer 认不出被引号包住的 /select, 前缀，回落到默认起始页。实测共享
        # 盘目录下 8/8 中招（含空格、&、%、=、中文、全角标点全部打开"我的文档"），
        # 而 /select,"路径" 这一支 8/8 正常定位并选中文件。
        # 触发点往往在**目录名**里，所以这条路径下的每个文件都会中，不是只有怪
        # 文件名才踩。
        if file_path:
            args = f'explorer /select,"{file_path}"'
        else:
            args = f'explorer "{folder}"'
    else:
        args = ["xdg-open", folder or file_path]

    try:
        # 不 wait：launch 型子进程自己会退，等它等于把 UI 线程挂在 Finder 上
        subprocess.Popen(args, close_fds=True)
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("打开所在文件夹失败: %s", args, exc_info=True)
        return f"无法调用系统文件管理器：{e}"
    return ""


class StatusDrawer(QFrame):
    """抽屉外壳：贴在状态栏正上方的 Popup 面板。"""

    #: 宽度上限。两扇抽屉的内容宽度差得远，各自定一档（见 config 的实测说明）
    width_cap = STATUS_DRAWER_WIDTH

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        # 白底 + 发丝描边：与「修改布局」网格选择器共用一份色板（src/ui/theme.py）。
        # 选择器必须带 id —— 裸写 ``QFrame {...}`` 会连带命中内部的 QScrollArea，
        # 给它也画出一层边框。
        self.setObjectName("statusDrawer")
        self.setStyleSheet(theme.panel_style("QFrame#statusDrawer"))
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(12, 10, 12, 10)
        self._root.setSpacing(6)
        self._anchor_bar = None
        self._footer_hint_label: QLabel | None = None

    def _footer(self, hint: str, actions: list | None = None) -> QWidget:
        """分隔线 + 一行次级提示（右侧可挂动作按钮），照网格选择器的页脚。

        抽屉没有标题栏也没有关闭按钮，"怎么关掉它"必须写在脸上；值被省略号
        截断时，取全文的出口在哪一句也要说清。

        ``actions`` 放页脚而不是内容区：网格选择器的「取消」就在这一行，两处
        同一位置才不用重新学；更实际的原因是 x 轴抽屉的确认键原先与预览行同
        排，把大号预览挤到裁字（cocoa 实测可用 228 px / 需要 258 px）。
        """
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setLineWidth(0)
        line.setFixedHeight(1)
        line.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        line.setStyleSheet(theme.separator_style())
        layout.addWidget(line)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        label = QLabel(hint)
        label.setStyleSheet(theme.muted_text())
        self._footer_hint_label = label
        # Ignored：页脚文案是整行里最长的一句，不放开就会把抽屉顶得比窗口还宽
        label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        row.addWidget(label)
        # 刻意不加 addStretch：label 已是 Ignored（可扩展、最小 0），它会吃掉
        # 全部余量把按钮推到右端。再放一个 stretch 项就和 label 抢余量，长提示
        # 反被挤到裁字
        for button in actions or []:
            row.addWidget(button)
        layout.addLayout(row)
        return box

    def _chip(self, text: str, tip: str = "") -> QPushButton:
        """抽屉里的小按钮。两个刻意的选择：

        - **不带样式表**（作者定，见 ``theme`` 模块 docstring）：一带 QSS 就被
          ``QStyleSheetStyle`` 接管、退出平台绘制。
        - **用 ``QPushButton`` 而不是 ``QToolButton``**：两者都是"原生"，但各自
          的原生长得不一样 —— 实测同一份文字在 macOS 下 QPushButton 是 56x32 的
          aqua 白胶囊、QToolButton 是 36x22 的灰色斜面方块（Windows 75x26 vs
          33x18，Fusion 80x24 vs 34x19）。主窗口顶栏全是 QPushButton，抽屉跟着
          用同一类才谈得上"和系统一致"。

        尺寸策略钉成 Fixed：QPushButton 的水平策略是 Minimum（可长大），而页脚
        那行没有 addStretch（label 是 Ignored，见 ``_footer``），不钉死就会被
        拉去吃掉整行余量 —— 实测「恢复默认」「应用」会被撑到一屏宽。
        """
        button = QPushButton()
        button.setText(text)
        button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        if tip:
            button.setToolTip(tip)
        return button

    # -- 内容 ---------------------------------------------------------------

    def set_body(self, body: QWidget) -> None:
        """替换主体内容。外壳不感知内容是什么。

        调用方负责在**隐藏状态**下换 body：可见时换子控件后布局不会立刻重算，
        紧接着量的 ``sizeHint()`` 会拿到塌陷值（实测 409 → 18），抽屉就按错误
        高度弹出来。
        """
        while self._root.count():
            item = self._root.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._root.addWidget(body)
        self._root.activate()

    # -- 定位 ---------------------------------------------------------------

    def _preferred_width(self) -> int:
        """抽屉期望宽度；默认沿用 width_cap，子类可按内容自然宽自适应扩宽。"""
        return self.width_cap

    def open_above(self, status_bar) -> bool:
        """顶到状态栏正上方并显示。返回 False 表示上方放不下。"""
        self._anchor_bar = status_bar
        window = status_bar.window()
        if window is None:
            return False

        gap = STATUS_DRAWER_EDGE_MARGIN
        bar_top_left = status_bar.mapToGlobal(QPoint(0, 0))
        window_top = window.mapToGlobal(QPoint(0, 0)).y()
        room = bar_top_left.y() - window_top - 2 * gap
        if room < STATUS_DRAWER_MIN_HEIGHT:
            self.hide()
            return False

        # 先定宽再量高：值列的省略与行数都按最终宽度算
        width = min(self._preferred_width(), max(200, status_bar.width() - 2 * gap))
        height = min(self.sizeHint().height(), room)
        self.setGeometry(
            bar_top_left.x() + gap, bar_top_left.y() - height - gap, width, height
        )
        self.show()
        self.raise_()
        return True

    def reposition(self) -> None:
        """跟随主窗口移动/缩放重新贴一次（浮在原地比回到状态栏上方更奇怪）。"""
        if self._anchor_bar is not None and self.isVisible():
            self.open_above(self._anchor_bar)

    # -- 反馈 ---------------------------------------------------------------

    def _notify(self, text: str, level: str = "info") -> None:
        """把抽屉里的反馈送进主窗口状态栏消息区（抽屉自己不放状态栏）。

        用 getattr 而不是直接 ``parentWidget()._broadcast``：单元测试里抽屉的
        parent 可能是任意 QWidget，缺方法时这条辅助反馈该静默失效。
        """
        broadcast = getattr(self.parentWidget(), "_broadcast", None)
        if broadcast is not None:
            broadcast(text, level=level)

    def _mw(self):
        """抽屉的主人（主窗口）：parent 就是它，不另存引用免得失效。"""
        owner = self.parentWidget()
        return owner if hasattr(owner, "loader") else None


class _BodyScroll(QScrollArea):
    """按内容报 sizeHint 的滚动区。

    QAbstractScrollArea 的 sizeHint 与内容无关（它只给一个固定值），抽屉照它
    排版就不知道该长多高 —— 实测要么裁掉最后几行，要么在明明放得下时也滚出
    滚动条。这里把高度改成内容需要的高度，宽度仍走默认（值列允许被省略，
    不该反过来决定抽屉宽度）。

    只改 sizeHint 不改 minimumSizeHint：矮窗口放不下时仍要能压缩，压缩的代价
    由滚动条承担。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._base_content_margins = None
        # 去 QSS 透底并钉浅色 Base/Window：避免 macOS 滚动条退化成黑框箭头
        # 或在系统深色模式下画成白底白胶囊。
        theme.apply_transparent_scroll_area(self, light_surface=True)
        self.verticalScrollBar().rangeChanged.connect(
            self._sync_overflow_right_margin
        )

    def setWidget(self, widget: QWidget) -> None:  # noqa: N802 - Qt 命名
        # 必须在 super().setWidget() 之前快照新 widget 边距：Qt 内部会同步触发
        # rangeChanged -> _sync_overflow_right_margin()，晚快照会用旧边距覆写并翻倍。
        if widget is not None and widget.layout() is not None:
            self._base_content_margins = widget.layout().contentsMargins()
        else:
            self._base_content_margins = None
        super().setWidget(widget)
        # setWidget() 会把 widget.autoFillBackground 重置为 True，挂载后立即再关一次
        theme.apply_transparent_scroll_area(self, light_surface=True)
        self._sync_overflow_right_margin()

    def _sync_overflow_right_margin(self, _min: int = 0, _max: int = 0) -> None:
        widget = self.widget()
        layout = widget.layout() if widget is not None else None
        base = self._base_content_margins
        if layout is None or base is None:
            return
        bar = self.verticalScrollBar()
        if bar.maximum() > 0:
            transient = bool(
                self.style().styleHint(
                    QStyle.StyleHint.SH_ScrollBar_Transient, None, bar
                )
            )
            extent = max(
                12,
                self.style().pixelMetric(
                    QStyle.PixelMetric.PM_ScrollBarExtent, None, bar
                ),
            )
            extra = extent if transient else 6
        else:
            extra = 0
        target_right = base.right() + extra
        if layout.contentsMargins().right() != target_right:
            layout.setContentsMargins(
                base.left(), base.top(), target_right, base.bottom()
            )

    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().showEvent(event)
        self._sync_overflow_right_margin()

    def sizeHint(self):
        hint = super().sizeHint()
        widget = self.widget()
        if widget is not None:
            hint.setHeight(widget.sizeHint().height())
        return hint


class FileInfoDrawer(StatusDrawer):
    """左段抽屉：文件级信息，外加复制与「打开所在文件夹」。

    内容每次打开都从 loader 重建 —— 快照成本可以忽略（只读元信息），换来的
    是一定不会看到上一个文件的信息。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list = []
        self._values: dict = {}
        self._labels: dict = {}  # key → 值列 QLabel，重算省略号与测试都要用它
        self._file_path = ""
        self._folder = ""

    # -- 打开 ---------------------------------------------------------------

    def open_for(self, mw, elapsed_s: float | None = None) -> bool:
        """从主窗口取 loader 元信息并打开抽屉。"""
        loader = getattr(mw, "loader", None)
        rows = build_file_rows(loader, elapsed_s=elapsed_s)
        if not rows:
            return False

        self._rows = rows
        self._values = dict(rows)
        # 「打开」动作复用表里那两行的**原值**（不是屏上显示串）：按钮打开的东西
        # 必须与用户看到的那条路径同源，另算一遍就会出现"显示 A 打开 B"；显示串
        # 可能被裁成 …，原值与它同源，只是少了中间一段
        self._file_path = self._plain(ROW_KEY_FILE_PATH)
        self._folder = self._plain(KEY_FOLDER)

        self.hide()  # 见 set_body：可见状态下换 body 会把 sizeHint 量塌
        self.set_body(self._build_body())
        return self.open_above(mw.statusBar())

    def _plain(self, key: str) -> str:
        """取该行的真实路径，占位符与空值一律当"没有"。"""
        value = self._values.get(key, "")
        return "" if value == _PLACEHOLDER else value

    # -- 内容构建 -----------------------------------------------------------

    def _build_body(self) -> QWidget:
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self._build_table(), 1)
        # 页脚右侧挂「文件详情…」：抽屉只放 7 行概览，文件级明细（真实
        # MDF 上 18 行，含 CANape 溯源）另开独立窗。抽屉有硬性高度上限
        # （STATUS_DRAWER_MIN_HEIGHT）与 e2e 断言，装不下那 18 行。
        self.detail_btn = self._chip("文件详情…", "查看完整的文件级信息")
        self.detail_btn.clicked.connect(self._on_open_detail)
        layout.addWidget(
            self._footer(
                "点抽屉外任意处或按 Esc 收起 · 路径行可拉选 · 行尾「复制」取全文",
                actions=[self.detail_btn],
            )
        )
        return body

    def _on_open_detail(self) -> None:
        """打开「文件详情」窗。

        **先收抽屉再开窗**：Popup 打开期间会抓住鼠标/键盘 grab，
        不先收掉的话新窗口拿不到焦点。同 ``CanDbDrawer._close_drawer_for_action()``
        的既有做法（见 status_drawer.py 内该方法）。
        """

        mw = self._mw()
        if mw is None:
            return
        mw._close_status_drawers()
        opener = getattr(mw, "_open_file_detail_dialog", None)
        if opener is None:
            return
        opener()

    def _build_table(self) -> QScrollArea:
        """键值表：键列右对齐 / 值列吃满剩余宽度 / 行尾动作列。

        键列右对齐是这套排印里收益最大的一处：左对齐时各键右边缘参差，值列
        跟着参差（网格选择器那套量法测得视觉间隙极差 39 px），右对齐后归零。

        套 QScrollArea 是给矮窗口兜底：行数固定而可用高度不够时，宁可出
        滚动条，也不能把最后几行裁掉。
        """
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(1, 1)

        self._labels = {}
        for row, (key, value) in enumerate(self._rows):
            grid.addWidget(self._key_label(key), row, 0)
            label = (
                self._path_field(value)
                if key in _CLIP_KEYS
                else self._value_label(value)
            )
            self._labels[key] = label
            grid.addWidget(label, row, 1)
            button = self._action_button(key, value)
            if button is not None:
                grid.addWidget(button, row, 2)

        content = QWidget()
        content.setLayout(grid)

        scroll = _BodyScroll()
        scroll.setWidget(content)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return scroll

    @staticmethod
    def _key_label(key: str) -> QLabel:
        label = QLabel(key)
        label.setStyleSheet(theme.muted_text())
        label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        return label

    @staticmethod
    def _value_label(value: str) -> QLabel:
        """普通值：一行裸文本（没有拉选需求，全文出口是 tooltip）。"""
        label = QLabel(value)
        # 「格式」行的值没有硬上界（工作表名 + 不定长 notes，实测一条 40 个 CJK
        # 字符 ≈ 560 px，超过值列净宽 441 px），而它既不在 _CLIP_KEYS（没有视口）
        # 也没有行尾按钮 —— tooltip 是它唯一的全文出口
        label.setToolTip(value)
        # 字段框占位与路径字段同一套内边距，否则整列出现两条文字左沿
        label.setStyleSheet(theme.field_style())
        label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        # Ignored：QLabel 的 minimumSizeHint 等于整串文本宽度，长值会把抽屉顶得
        # 比窗口还宽（状态栏上同一件事已修过一次，见 ElideStatusBar）
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        return label

    @staticmethod
    def _path_field(value: str) -> QLineEdit:
        """路径字段：只读 QLineEdit，带视口，所以**框外的字也选得到**。

        QLabel 没有视口（文本按控件宽度排一次版，超出部分根本没参与排版），
        拖选永远拿不到尾部；实测同一条 103 字符路径，只读 QLineEdit 的 home/end
        两态差 12408 个像素，QLabel 是 0。

        - ``ClickFocus``：不点就没有光标，尽量不像"可编辑的输入框"；点进去之后
          Ctrl+A / Ctrl+C / 方向键都能走到尾部。
        - 露出尾部：路径里有信息的是文件名那一截，所以把视口滚到末尾。新建的
          QLineEdit 光标本身就在末尾（实测 cursorPosition==len 且 cursorRect 已在
          框内），显式 ``end()`` 只是不依赖 Qt 未承诺的默认可见位置；停在 0 那侧
          露出来的是 /Users/... 那截噪音。
        - 刻意不改写显示串：省略号是写进 ``text()`` 的真字符，会被一起拉选复制，
          作者实测粘出来 "Users/demo/Data…/demo_50pts" 不是任何真实路径。
        """
        field = QLineEdit(value)
        field.setReadOnly(True)
        field.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        field.setStyleSheet(theme.path_field_style())
        field.setToolTip(value)
        field.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        field.end(False)  # 视口滚到末尾，露文件名那一截
        return field

    def _action_button(self, key: str, value: str) -> QPushButton | None:
        """行尾动作：文件名与路径行给「复制」，所在文件夹行给「打开」。

        一行只放一个动作：动作列每多一枚方片，值列就少 53 px（实测 368 → 315），
        而值列正是这扇抽屉要读的东西。作者据此把「所在文件夹」的「复制」撤了，
        那一行的全文出口是 tooltip（以及上一行「文件路径」的复制）。
        """
        if key in _REVEAL_KEYS:
            button = self._chip("打开", "在系统文件管理器里显示该文件")
            button.clicked.connect(self._on_open_folder)
            return button
        if key in _COPY_KEYS:
            button = self._chip("复制", f"复制{key}（完整值）")
            button.clicked.connect(
                lambda _checked=False, k=key, v=value: self._on_copy(k, v)
            )
            return button
        return None

    # -- 动作 ---------------------------------------------------------------

    def _on_copy(self, key: str, value: str) -> None:
        """单行复制：值原样入剪贴板，路径行按配置的写法风格与引号策略转写。

        与变量信息窗口同一口径（见 ``VarInfoPage._on_copy_field``）：复制出来
        的东西要能直接粘进报告单元格或命令行，所以不拼属性名。
        """
        if not value or value == _PLACEHOLDER:
            self._notify(f"「{key}」没有可复制的内容", level="warn")
            return
        if key == ROW_KEY_FILE_PATH:
            # 只有整条路径才转写法/包引号：format_for_copy 内部会 display_path，
            # 喂「文件名」会被绝对化成"<当前目录>/a.csv"这种看着能用实则错的东西
            value = format_for_copy(value, PATH_COPY_STYLE, PATH_COPY_QUOTE)
        QApplication.clipboard().setText(value)
        self._notify(f"已复制「{key}」")

    def _on_open_folder(self) -> None:
        """把定位请求交给系统文件管理器。

        成功话术刻意用"已请求"：三平台都是 launch 型子进程、不 wait，explorer
        失败时也照样返回 0（见 ``reveal_in_file_manager``），我们只知道"请求发
        出去了"，不知道窗口开没开对。原先那句"已在文件管理器中显示该文件"在
        Windows 上是句假播报——它开着"我的文档"给用户看，这边说已经显示了。
        """
        error = reveal_in_file_manager(self._file_path, self._folder)
        if error:
            self._notify(f"打开所在文件夹失败：{error}", level="warn")
        else:
            self._notify("已请求在文件管理器中显示该文件")


def _lock_icon(locked: bool, color: str) -> QIcon:
    """程序化开/闭锁图标（不引 emoji/外部资源）。V2 拍板画法：
    14×16 逻辑、**按屏 DPR 渲染**（1x pixmap 上 2x 屏会糊成团，真机报障），
    实心锁体+白锁孔（无锁孔读成"灯泡"，真机报障）+圆头锁钩。
    与 dev 分支 x_range_navigator._lock_icon 同源，H2 合流时收编去重。"""
    app = QApplication.instance()
    screen = app.primaryScreen() if app is not None else None
    dpr = screen.devicePixelRatio() if screen is not None else 1.0
    pix = QPixmap(int(14 * dpr), int(16 * dpr))
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(color)
    pen = p.pen()
    pen.setColor(c)
    pen.setWidthF(1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(4.0, 1.5, 6.0, 6.0), 0, 180 * 16)
    p.drawLine(QPointF(4.0, 4.5), QPointF(4.0, 7.0))
    if locked:
        p.drawLine(QPointF(10.0, 4.5), QPointF(10.0, 7.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(c)
    p.drawRoundedRect(QRectF(2.0, 7.0, 10.0, 8.0), 2, 2)
    # 白锁孔：消除"实心块=灯泡"读法的关键一笔
    p.setBrush(QColor("#ffffff"))
    p.drawEllipse(QPointF(7, 10.3), 1.3, 1.3)
    p.drawRect(QRectF(6.4, 10.8, 1.2, 2.6))
    p.end()
    return QIcon(pix)


class XAxisDrawer(StatusDrawer):
    """中段抽屉：X 轴可见范围锁定状态行 + x 轴时间基准（采样频率 / 系数 / 偏移）。

    顶部状态行提供锁的手动入口（L2 chip / Ctrl+Shift+X，立即生效）；表单是"预览→确认"
    模型，两者用 hairline 分离。锁定态表单不禁用：应用时间修正按 D4 自动
    解锁+播报（应用钮 tooltip 在锁态直说该后果）。

    采样频率是主输入：现场只知道"这台设备 100 Hz 采的"，不会去算 1/100，
    而顶部「时间修正」对话框只给系数与偏移，正是这一步要补的缺口。系数由频率
    在全精度下反推后写入全局 factor；要手写系数必须先勾"手写"，勾上之后频率
    框退成只读回显 —— 两个框同时可编辑就会出现"改一个另一个跟不跟"的歧义，
    以及 3 Hz ↔ 0.333333 这类往返舍入漂移（实测 3M 点会漂出约 1 s）。
    """

    #: 这扇抽屉最紧的一行是页脚（提示 + 恢复默认 + 应用），实测 440 就够；
    #: 沿用文件抽屉的 600 会在右侧白留 ~160 px 空
    width_cap = STATUS_DRAWER_WIDTH_AXIS

    #: 当前档的标记：只用圆点，不加粗（作者定）。选 U+25CF 而不是 U+2022 ——
    #: 实测前者在本机两套 style 下字宽 12 px、墨迹足，后者只有 6 px，
    #: 孤零零一个小点摆在按钮里太弱
    _MARK = "●"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._syncing = False
        self._by_factor = False
        self._preset_buttons: list = []
        self._marked_index = -1  # 当前被标记的档位下标，-1 = 哪档都不对
        self._build()

    # -- 打开 ---------------------------------------------------------------

    def _preferred_width(self) -> int:
        """按页脚/预览/锁定三行关键文案的自然宽自适应扩宽（封顶 STATUS_DRAWER_WIDTH）。"""
        margins = self._root.contentsMargins()
        extra = margins.left() + margins.right() + 2 * self.frameWidth()
        footer_w = (
            (self._footer_hint_label.sizeHint().width() if self._footer_hint_label is not None else 0)
            + self.reset_btn.sizeHint().width()
            + self.apply_btn.sizeHint().width()
            + 2 * 6
        )
        preview_w = self.preview.sizeHint().width()
        lock_w = self.lock_chip.sizeHint().width() + self.lock_hint.sizeHint().width() + 8
        needed = max(footer_w, preview_w, lock_w) + extra
        return min(STATUS_DRAWER_WIDTH, max(self.width_cap, needed))

    def open_for(self, mw) -> bool:
        """用当前的全局 factor/offset 起算并打开抽屉。"""
        self._load_from(mw.factor, mw.offset)
        ok = self.open_above(mw.statusBar())
        if ok:
            # 原生钮高 show 后才定档：open_above 先量的 sizeHint 会差 1px
            # 导致压栏 1px（真机/ offscreen 实测）；用既有 reposition 复贴
            self.reposition()
        return ok

    # -- 构建 ---------------------------------------------------------------

    def _build(self) -> None:
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(2, 1)

        self.freq_spin = QDoubleSpinBox()
        # 频率与系数互为倒数，两框的范围也就互为端点（见 config 的同源说明）
        self.freq_spin.setRange(1.0 / X_AXIS_FACTOR_MAX, 1.0 / X_AXIS_FACTOR_MIN)
        self.freq_spin.setDecimals(6)
        self.freq_spin.setSuffix(" Hz")
        self.freq_spin.valueChanged.connect(self._on_freq_edited)

        self.factor_spin = QDoubleSpinBox()
        self.factor_spin.setRange(X_AXIS_FACTOR_MIN, X_AXIS_FACTOR_MAX)
        self.factor_spin.setDecimals(6)
        self.factor_spin.valueChanged.connect(self._on_factor_edited)

        self.manual_check = QCheckBox("手写系数")
        # 壳与文字层级归平台（C10c D-i）：去 muted_text QSS（color＋
        # font-size:12px 会被 QStyleSheetStyle 接管），改 palette
        # WindowText（Fusion 探针钉死的角色）＋ QFont pixelSize 12
        # （去 QSS 不补字号会视觉/几何漂移，R8）。
        manual_pal = self.manual_check.palette()
        manual_pal.setColor(
            QPalette.ColorRole.WindowText, QColor(theme.TEXT_SECONDARY)
        )
        self.manual_check.setPalette(manual_pal)
        manual_font = self.manual_check.font()
        manual_font.setPixelSize(theme.F_MUTED_PX)
        self.manual_check.setFont(manual_font)
        self.manual_check.setToolTip(
            "勾上后直接填每样本间隔（秒），频率框退成回显。\n"
            "默认按采样频率输入 —— 频率是 10 的幂，系数是小数，手打更容易错一位。"
        )
        self.manual_check.toggled.connect(self._on_authority_changed)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-1e9, 1e9)
        self.offset_spin.setDecimals(6)
        self.offset_spin.valueChanged.connect(self._refresh_preview)

        grid.addWidget(self._field_label("采样频率"), 0, 0)
        grid.addWidget(self.freq_spin, 0, 1)
        # 档位单独一行，且从**第 1 列**起（与频率框左沿对齐）：它们就是"给上面
        # 那个框填值"的快捷入口，对齐到框下面才读得出这层从属关系。
        # 不再挤在频率框右侧 —— QPushButton 在 Fusion 下有 ~80 px 最小宽度，四枚
        # 329 px 放右侧会把抽屉自然宽从 450 顶到 600，远超这扇自己的上限
        # STATUS_DRAWER_WIDTH_AXIS=440（mac 下 233 px 刚好卡住，但布局不能只按
        # 一台机器定）。
        grid.addLayout(self._build_presets(), 1, 1, 1, 2)
        grid.addWidget(self._field_label("系数"), 2, 0)
        grid.addWidget(self.factor_spin, 2, 1)
        grid.addWidget(self.manual_check, 2, 2, Qt.AlignmentFlag.AlignLeft)
        grid.addWidget(self._field_label("偏移"), 3, 0)
        grid.addWidget(self.offset_spin, 3, 1)

        # 结果区照网格选择器的双层写法：大号"会变成什么" + 小号"改动的范围"。
        # 整行通栏：原先只占前两列（输入区宽度），18px 的预览被挤到裁字
        texts = QVBoxLayout()
        texts.setContentsMargins(0, 0, 0, 0)
        texts.setSpacing(2)
        self.preview = QLabel()
        self.preview.setStyleSheet(theme.result_text())
        self.preview.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.preview.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        texts.addWidget(self.preview)
        scope = QLabel("应用后所有已开子图的横轴同步重算")
        scope.setStyleSheet(theme.muted_text())
        scope.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        texts.addWidget(scope)
        grid.addLayout(texts, 4, 0, 1, 3)

        self.reset_btn = self._chip("恢复默认", "填回默认系数并立即应用（撤销本次修正）")
        self.reset_btn.clicked.connect(self._on_reset)
        self.apply_btn = self._chip("应用", self._APPLY_TIP)
        self.apply_btn.clicked.connect(self._on_apply)

        # B 状态行（xlock-only 拍板）：锁 chip + 行内提示，与"预览→确认"
        # 表单区用 hairline 分离；锁定立即生效，Esc 只收抽屉不回滚。
        # 宽度维持 440：chip≈151 + hint≈240 + gap 8 = 399 ≤ 416 净宽
        # 用 _chip 工厂（与预设/页脚钮同类同框）：不钉高度——原生圆角档只认
        # 默认高，setFixedHeight(28) 会顶出档变灰斜面方壳（真机报障）；
        # Fixed/Fixed 策略防水平可拉伸被撑到半行宽（_chip docstring 先例）
        self.lock_chip = self._chip(
            "锁定X轴可见范围",
            "锁定/解锁 X 轴可见范围（Ctrl+Shift+X，立即生效）",
        )
        self.lock_chip.clicked.connect(self._on_lock_chip)
        # Popup 是独立窗口，主窗口的 WindowShortcut 不会穿透键盘抓取。
        self._lock_shortcut = QShortcut(QKeySequence("Ctrl+Shift+X"), self)
        self._lock_shortcut.activated.connect(self._on_lock_shortcut)
        self.lock_hint = QLabel()
        self.lock_hint.setStyleSheet(theme.muted_text())
        self.lock_hint.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        lock_row = QHBoxLayout()
        lock_row.setContentsMargins(0, 0, 0, 0)
        lock_row.setSpacing(8)
        lock_row.addWidget(self.lock_chip)
        lock_row.addWidget(self.lock_hint)
        # 不加 stretch：Ignored 的 hint 自己吃余量（_footer 同套路）；
        # 加 stretch 会把 Ignored hint 压到 0 宽（实测）
        hair = QFrame()
        hair.setFrameShape(QFrame.Shape.HLine)
        hair.setLineWidth(0)
        hair.setFixedHeight(1)
        hair.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        hair.setStyleSheet(theme.separator_style())

        body = QWidget()
        outer = QVBoxLayout(body)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        outer.addLayout(lock_row)
        outer.addWidget(hair)
        outer.addLayout(grid)
        outer.addWidget(
            self._footer(
                "点抽屉外任意处或按 Esc 收起（不落地）",
                actions=[self.reset_btn, self.apply_btn],
            )
        )
        self.set_body(body)
        self._apply_authority()
        # 抽屉懒创建：建时主窗口可能已锁定（先锁后开抽屉），补种锁态
        mw = self._mw()
        if mw is not None:
            self.sync_lock_ui(bool(getattr(mw, "_x_axis_locked", False)))

    #: 应用钮默认 tooltip（锁态换成"应用将解锁"披露，解锁还原）
    _APPLY_TIP = "按上面的输入重算所有子图的横轴（焦点不在输入框里时，按 Enter 同效）"

    def _on_lock_chip(self) -> None:
        """抽屉 chip：与快捷键、自动解锁共用唯一写入口和同规格播报。"""
        mw = self._mw()
        setter = getattr(mw, "set_x_axis_locked", None)
        if setter is not None:
            setter(not getattr(mw, "_x_axis_locked", False))

    def _on_lock_shortcut(self) -> None:
        """Popup 快捷键复用主窗口的数据/加载态守卫。"""
        mw = self._mw()
        handler = getattr(mw, "_on_x_lock_shortcut", None)
        if handler is not None:
            handler()

    def sync_lock_ui(self, locked: bool) -> None:
        """锁态 → chip 换形/hint/应用钮 tooltip。不用 checked 视觉
        （mac 选中态白字压白底先例）：文字+图标换形，壳归平台。"""
        self.lock_chip.setText("解锁X轴可见范围" if locked else "锁定X轴可见范围")
        self.lock_chip.setIcon(_lock_icon(locked, DEFAULT_CURVE_COLOR if locked else "#4b5563"))
        self.lock_hint.setText(
            "已冻结 · 所有页面同步 · 改基准自动解锁" if locked
            else "锁定后滚轮停用、拖动只调 Y"
        )
        self.apply_btn.setToolTip(
            "应用将解锁 X 轴可见范围（时间基准改变）" if locked else self._APPLY_TIP
        )

    def keyPressEvent(self, event) -> None:
        """Enter = 应用，与网格选择器同一套键盘模型（预览 → 确认，Esc 取消）。

        刻意用 ``keyPressEvent`` 而不是 ``QShortcut``：popup 的键盘 grab 在
        offscreen 下根本不存在（实测 ``hasFocus()`` 恒为 False），shortcut 的
        focus 作用域永不命中 —— 写了既验证不了也维护不了。焦点停在输入框里时
        回车由 spinbox 自己吃掉，那时点「应用」仍然在原地；不做"任何位置的回车
        都算应用"这种承诺。
        """
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            # review M1：非 QDialog 里 QPushButton autoDefault=False 不吃 Return，
            # 聚焦 chip 的回车会冒泡到这里误应用时间修正（连带 D4 解锁）；
            # 焦点在 chip 上时回车=切换锁定
            if self.focusWidget() is self.lock_chip:
                self.lock_chip.click()
                return
            self._on_apply()
            return
        super().keyPressEvent(event)

    @staticmethod
    def _field_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(theme.muted_text())
        label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        return label

    def _build_presets(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(3)
        for hz, label in X_AXIS_FREQUENCY_PRESETS:
            # 单位取 hz 而不是 label：label 已自带 "Hz"，再拼一次就成了 "1Hz Hz"
            button = self._chip(label, f"采样频率 {hz:g} Hz（系数 {1.0 / hz:g}）")
            button.clicked.connect(
                lambda _checked=False, value=hz: self._pick_preset(value)
            )
            row.addWidget(button)
            self._preset_buttons.append(button)

        # 四枚钉成等宽：标记是往文字前面加一个圆点，不钉的话每换一档整行都抖
        # 一次（实测 macOS 下 55 → 71 px）。宽度按"被标记那一枚"取最大值，
        # 所以抖动一次都不会有
        probes = [
            self._chip(self._marked_text(label))
            for _hz, label in X_AXIS_FREQUENCY_PRESETS
        ]
        pin = max(probe.sizeHint().width() for probe in probes)
        for probe in probes:
            probe.deleteLater()
        for button in self._preset_buttons:
            button.setFixedWidth(pin)

        row.addStretch(1)
        return row

    @staticmethod
    def _marked_text(label: str) -> str:
        return f"{XAxisDrawer._MARK} {label}"

    def _refresh_preset_states(self) -> None:
        """把与当前基准相等的那一档前缀一个圆点，其余回到普通文字。

        哪一档都不等（手写出来的 0.0015 s 之类）就没有任何一档被标记，这本身
        也是信息。

        刻意**不借 checked 态**：实测 macOS style 把选中按钮的文字画成白字压在
        白底上（深色像素 266 → 0），palette 改 ButtonText / Button 四种设法全都
        救不回来，字直接看不见；Fusion 与 Windows 虽可读，但同一处三平台两种
        结果，不如统一用文字标。也不加粗 —— 作者定：单一个圆点就够认。
        """
        factor, _offset = self.candidate()
        hz = 1.0 / factor if factor else 0.0
        marked = -1
        for index, (preset_hz, _label) in enumerate(X_AXIS_FREQUENCY_PRESETS):
            if abs(preset_hz - hz) <= 1e-9 * max(preset_hz, hz):
                marked = index
                break
        if marked == self._marked_index:
            # 每敲一个字符都会刷一次，绝大多数时候落在同一档，重设文字是白折腾
            return
        self._marked_index = marked
        for index, button in enumerate(self._preset_buttons):
            label = X_AXIS_FREQUENCY_PRESETS[index][1]
            button.setText(self._marked_text(label) if index == marked else label)

    # -- 输入同步 -----------------------------------------------------------

    def _pick_preset(self, hz: float) -> None:
        self.freq_spin.setValue(hz)

    def _on_freq_edited(self, value: float) -> None:
        if self._syncing or self._by_factor:
            return
        self._syncing = True
        try:
            self.factor_spin.setValue(1.0 / value if value else 1.0)
        finally:
            self._syncing = False
        self._refresh_preview()

    def _on_factor_edited(self, value: float) -> None:
        if self._syncing or not self._by_factor:
            return
        self._syncing = True
        try:
            self.freq_spin.setValue(1.0 / value if value else 1.0)
        finally:
            self._syncing = False
        self._refresh_preview()

    def _on_authority_changed(self, checked: bool) -> None:
        self._by_factor = checked
        self._apply_authority()
        self._refresh_preview()

    def _apply_authority(self) -> None:
        """哪一框可编辑，哪一框就是权威值，另一框只回显。"""
        self.freq_spin.setEnabled(not self._by_factor)
        for button in self._preset_buttons:
            button.setEnabled(not self._by_factor)
        self.factor_spin.setEnabled(self._by_factor)

    def _load_from(self, factor: float, offset: float) -> None:
        self._syncing = True
        try:
            self.factor_spin.setValue(factor)
            self.freq_spin.setValue(1.0 / factor if factor else 1.0)
            self.offset_spin.setValue(offset)
        finally:
            self._syncing = False
        self._refresh_preview()

    def candidate(self) -> tuple:
        """当前输入对应的 (factor, offset)。

        由频率反推时**不取**频率框的显示值再四舍五入：spinbox 只有 6 位小数，
        3 Hz 会变成 0.333333，3M 点横轴就漂出约 1 秒。1/value 在 double 下
        即全精度，落进全局 factor 的仍是精确倒数。
        """
        if self._by_factor:
            factor = self.factor_spin.value()
        else:
            hz = self.freq_spin.value()
            factor = 1.0 / hz if hz else 1.0
        return factor, self.offset_spin.value()

    def _refresh_preview(self) -> None:
        """预览行 = 落地后状态栏中段会显示的那句原文（同一函数、同一套格式）。

        唯一差别是 ``always_show_correction=True``（作者定）：抽屉里即使还在
        默认基准上，也要把"比例系数 1 / 偏移量 0"写出来 —— 这一行是"你现在要
        落地成什么"的回执，空着像没数据；状态栏是常驻段，默认值写出来才是噪音。
        """
        mw = self._mw()
        if mw is None:
            return
        factor, offset = self.candidate()
        text = mw._axis_segment_text(factor, offset, always_show_correction=True)
        self.preview.setText(text)
        self.preview.setToolTip(f"应用后状态栏显示：{text}")
        self._refresh_preset_states()

    # -- 动作 ---------------------------------------------------------------

    def _on_apply(self) -> None:
        mw = self._mw()
        if mw is None:
            return
        factor, offset = self.candidate()
        if not mw.layout_manager.apply_time_correction(factor, offset):
            self._notify("系数必须是正数", level="warn")
            return
        self.hide()

    def _on_reset(self) -> None:
        """填回默认基准并立即应用。

        刻意不只清输入框：「恢复默认」的意图就是撤销修正，只改框不落地会让人
        以为已经恢复，而图上的横轴没变。
        """
        mw = self._mw()
        if mw is None:
            return
        self._load_from(
            getattr(mw, "_factor_default", 1.0), getattr(mw, "_offset_default", 0.0)
        )
        self._on_apply()


#: 库清单最多整行露出的条数，更多交给表格内部滚动条（抽屉有 140px 高度下限）
_CAN_TABLE_MAX_ROWS = 6
#: 通道匹配表优先于库清单，最多露出 4 路 CAN，其余走表内滚动条。
_CAN_CHANNEL_MAX_ROWS = 4


def _can_db_status(report) -> tuple[str, str]:
    """``DbFileReport`` → (状态文字, 颜色)。

    词汇沿用选库框（✔ 已加载 / ⚠ 无 CAN 报文 / ✖ 解析失败），但这里的"成功"
    语义是「正在被使用」：能进这张表的库都已经绑在 loader 上了。
    """
    if report.ok and report.frame_count > 0:
        return "✔ 已使用", BLF_DB_COLOR_OK
    if report.ok:
        return "⚠ 无 CAN 报文", BLF_DB_COLOR_WARN
    reason = (report.error or "未知错误").splitlines()[0]
    return f"✖ 解析失败: {reason[:48]}", BLF_DB_COLOR_ERROR


class CanDbDrawer(StatusDrawer):
    """CAN 段抽屉：数据库清单 + 「重选数据库…」，banner 作固定头部行（§6）。

    与另两扇抽屉的**有意差异**：``open_for()`` 不重建 body。``set_body()``
    第一件事是把旧 body 的子控件 ``deleteLater()``（见基类注释），而 banner
    是主窗口 ``can_db_banner`` 的稳定引用（``_update_can_db_ui`` 与测试都直接
    摸它），重建一次它就成了死包装器，再调 ``show_*()`` 直接 RuntimeError。
    抽屉结构固定（一行状态 + 一张表 + 页脚）、只有内容变，所以 body 在
    ``__init__`` 里建一次，之后 ``_refresh()`` 就地改。

    banner 的**可见性由 ``_update_can_db_ui()`` 独占驱动**，与抽屉开合无关：
    父层收起时子控件 ``isHidden()`` 仍为 False（Qt 语义），收着时照常
    ``show_*()`` 才能让「换了库但状态条没更新」这类断言继续有效。
    """

    def __init__(
        self,
        parent=None,
        *,
        on_reselect: Callable[[], None] | None = None,
        on_view_unmatched: Callable[[], None] | None = None,
    ):
        super().__init__(parent)
        #: 注入式回调（字段名带 _cb 后缀，刻意不与槽方法同名以免遮蔽）
        self._on_reselect_cb = on_reselect
        self._on_view_unmatched_cb = on_view_unmatched
        self.banner = CanDbBanner(self)
        self._reposition_timer = QTimer(self)
        self._reposition_timer.setSingleShot(True)
        self._reposition_timer.timeout.connect(self._reposition_after_toggle)
        self._build()
        # banner 的两个入口（「重选…」/ 未匹配链接与「查看」）都先收抽屉再开
        # 模态框：Popup 盖在模态窗上的焦点问题见 §6.4。
        self.banner.reselect_requested.connect(self._on_reselect)
        self.banner.view_unmatched_requested.connect(self._on_view_unmatched)

    # -- 打开 ---------------------------------------------------------------

    def _activate_content_layout(self) -> None:
        # 顺序要紧：先内容后外壳。外壳布局算 sizeHint 时会问内层要高度，
        # 内层还没重算就会把旧高度缓存下来（实测展开后仍报折叠高度）。
        holder = self._root.itemAt(0).widget()
        content = holder.widget() if isinstance(holder, QScrollArea) else holder
        content_layout = content.layout() if content is not None else None
        if content_layout is not None:
            content_layout.invalidate()
            content_layout.activate()
        if holder is not None:
            # 布局项缓存了控件的 sizeHint，控件尺寸变了必须显式通知，
            # 否则外壳仍按旧高度排（实测展开后仍报折叠高度）。
            holder.updateGeometry()
        self._root.invalidate()
        self._root.activate()
        self.updateGeometry()

    def _reposition_after_toggle(self) -> None:
        if self._anchor_bar is None or not self.isVisible():
            return
        self._activate_content_layout()
        self.open_above(self._anchor_bar)

    def open_for(self, mw) -> bool:
        """刷新库清单表后贴状态栏打开；banner 三态不在这里碰（见类注释）。"""
        self._refresh(mw)
        self._activate_content_layout()
        opened = self.open_above(mw.statusBar())
        if opened:
            self.ensurePolished()
            self._activate_content_layout()
            self.open_above(self._anchor_bar)
        return opened

    # -- 构建 ---------------------------------------------------------------

    def _build(self) -> None:
        self.match_summary = ElidedLabel("暂无 BLF 通道信息", self, min_width=0)
        self.match_summary.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.match_summary.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-weight: 600;"
        )

        self.channel_table = QTableWidget(0, 5)
        self.channel_table.setHorizontalHeaderLabels(
            ["通道", "绑定库", "ID 覆盖", "帧覆盖", "覆盖率"]
        )
        self.channel_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.channel_table.setSelectionMode(
            QTableWidget.SelectionMode.NoSelection
        )
        self.channel_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.channel_table.verticalHeader().setVisible(False)
        self.channel_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        channel_header = self.channel_table.horizontalHeader()
        channel_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        channel_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.channel_table.setColumnWidth(0, 112)
        self.channel_table.setColumnWidth(2, 84)
        self.channel_table.setColumnWidth(3, 132)
        self.channel_table.setColumnWidth(4, 70)
        self._fit_table_height(
            self.channel_table, 0, _CAN_CHANNEL_MAX_ROWS
        )

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["#", "文件", "类型", "报文 / 信号", "备注", "状态"]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.verticalHeader().setVisible(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, BLF_DB_COL_WIDTHS["priority"])
        self.table.setColumnWidth(2, BLF_DB_COL_WIDTHS["type"])
        self.table.setColumnWidth(3, BLF_DB_COL_WIDTHS["counts"])
        # 抽屉里的备注多数为空，给 74 就够；省下的宽度留给文件名（Stretch 列）。
        self.table.setColumnWidth(4, 74)
        self.table.setColumnWidth(5, BLF_DB_COL_WIDTHS["status"])
        self._fit_table_height(self.table, 0, _CAN_TABLE_MAX_ROWS)

        self._database_list_expanded = False
        self.db_toggle = QPushButton("展开已加载数据库（0）")
        self.db_toggle.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.db_toggle.clicked.connect(lambda: self._toggle_database_list())
        self.table.setVisible(False)

        self.reselect_btn = self._chip(
            "重选数据库…", "重新指定 DBC / ARXML（无需重新扫描报文）"
        )
        self.reselect_btn.clicked.connect(self._on_reselect)

        body = QWidget()
        outer = QVBoxLayout(body)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        outer.addWidget(self.banner)
        outer.addWidget(self.match_summary)
        outer.addWidget(self.channel_table)
        outer.addWidget(self.db_toggle)
        outer.addWidget(self.table)
        outer.addWidget(
            self._footer("换库只重绑数据库，不重新扫描报文", actions=[self.reselect_btn])
        )
        # 套滚动区：窗口很矮时内容会被裁掉，页脚「重选数据库…」就点不到了。
        # 与另两扇抽屉同一处理（_BodyScroll）。
        scroll = _BodyScroll()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.set_body(scroll)

    def _toggle_database_list(self) -> None:
        self._set_database_list_expanded(not self._database_list_expanded)

    def _set_database_list_expanded(self, expanded: bool) -> None:
        QToolTip.hideText()
        self._database_list_expanded = bool(expanded)
        self.table.setVisible(self._database_list_expanded)
        self._update_database_toggle_text()
        if self._anchor_bar is None or not self.isVisible():
            return
        self._activate_content_layout()
        bar = self._anchor_bar
        window = bar.window()
        room = (
            bar.mapToGlobal(QPoint(0, 0)).y()
            - window.mapToGlobal(QPoint(0, 0)).y()
            - 2 * STATUS_DRAWER_EDGE_MARGIN
        )
        if self._database_list_expanded and self.sizeHint().height() > room:
            self._database_list_expanded = False
            self.table.setVisible(False)
            self._update_database_toggle_text()
            self._activate_content_layout()
            QToolTip.showText(
                self.db_toggle.mapToGlobal(
                    QPoint(self.db_toggle.width() // 2, self.db_toggle.height())
                ),
                "窗口高度不足，无法展开数据库清单",
            )
            return
        self._reposition_timer.start(0)

    def _update_database_toggle_text(self) -> None:
        action = "收起" if self._database_list_expanded else "展开"
        self.db_toggle.setText(
            f"{action}已加载数据库（{self.table.rowCount()}）"
        )

    def _fit_table_height(self, table: QTableWidget, rows: int, max_rows: int) -> None:
        """表高按内容：最多露出 ``max_rows`` 行，其余走内部滚动条。"""
        header_h = table.horizontalHeader().sizeHint().height()
        row_h = table.verticalHeader().defaultSectionSize()
        shown = max(1, min(rows, max_rows))
        table.setFixedHeight(header_h + shown * row_h + 2)

    # -- 刷新 ---------------------------------------------------------------

    def _refresh_channels(self, loader, database) -> None:
        stats = list(getattr(loader, "channel_match_stats", None) or [])
        source_files = list(getattr(database, "source_files", None) or [])
        bindings = dict(getattr(loader, "bindings", None) or {})
        aliases = dict(getattr(loader, "channel_aliases", None) or {})

        self.channel_table.setRowCount(len(stats))
        for row, stat in enumerate(stats):
            channel_text = format_bus_channel(stat.channel, aliases.get(stat.channel))
            if stat.error_frames:
                channel_text += f"  ⚠{stat.error_frames}"
            bound = bindings.get(stat.channel)
            if bound is None:
                bound_tip = "\n".join(os.path.basename(p) for p in source_files)
                bound_text = (
                    os.path.basename(source_files[0])
                    if len(source_files) == 1
                    else f"全部库（{len(source_files)}）"
                )
            else:
                bound_keys = {_binding_path_key(p) for p in bound}
                source_keys = {_binding_path_key(p) for p in source_files}
                source_names = [
                    os.path.basename(p) for p in source_files
                    if _binding_path_key(p) in bound_keys
                ]
                names = source_names + sorted(
                    os.path.basename(p) for p in bound
                    if _binding_path_key(p) not in source_keys
                )
                # 唯一绑定库若已不在已加载列表（文件被移走/删除），显示名字
                # 会让人以为它在生效，回退成计数。
                bound_text = (
                    names[0] if len(names) == 1 and source_names
                    else f"{len(names)} 个库"
                )
                bound_tip = "\n".join(names)
            if stat.id_count:
                id_text = f"{stat.matched_id_count} / {stat.id_count}"
                frame_text = (
                    f"{stat.matched_frame_count:,} / {stat.frame_count:,}"
                )
                rate_text = (
                    f"{stat.matched_frame_count / stat.frame_count * 100:.1f}%"
                )
            else:
                id_text = "—"
                frame_text = (
                    f"仅错误帧 {stat.error_frames:,}" if stat.error_frames else "—"
                )
                rate_text = "—"
            cells = (channel_text, bound_text, id_text, frame_text, rate_text)
            for column, value in enumerate(cells):
                item = QTableWidgetItem(value)
                if column != 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if column == 0:
                    item.setToolTip(
                        f"内部通道号 {stat.channel}（0 基）"
                        + (f" · 错误帧 {stat.error_frames:,}" if stat.error_frames else "")
                    )
                elif column == 1:
                    item.setToolTip(bound_tip or "未绑定数据库")
                elif column in (2, 3, 4):
                    item.setToolTip(
                        f"当前绑定中有定义：{stat.matched_id_count} / {stat.id_count} 个 ID，"
                        f"{stat.matched_frame_count:,} / {stat.frame_count:,} 帧"
                        f"（错误帧 {stat.error_frames:,} 不计入分母）"
                    )
                self.channel_table.setItem(row, column, item)

        total_frames = sum(stat.frame_count for stat in stats)
        matched_frames = sum(stat.matched_frame_count for stat in stats)
        errors = sum(stat.error_frames for stat in stats)
        if not stats:
            summary = "暂无 BLF 通道信息"
        elif total_frames:
            rate = matched_frames / total_frames * 100
            summary = (
                f"BLF 共 {len(stats)} 路 CAN · {matched_frames:,} / "
                f"{total_frames:,} 帧有数据库定义（{rate:.1f}%）"
            )
        else:
            summary = f"BLF 共 {len(stats)} 路 CAN · 暂无可统计的数据帧"
        if getattr(loader, "truncated", False):
            scanned = int(getattr(loader, "total_messages", 0) or 0)
            summary += f" · 仅统计已扫描的 {scanned:,} 个数据帧"
        if errors:
            summary += f" · 错误帧 {errors:,}"
        self.match_summary.setText(summary)
        self.match_summary.setToolTip(summary)
        self._fit_table_height(
            self.channel_table, len(stats), _CAN_CHANNEL_MAX_ROWS
        )

    def _refresh(self, mw) -> None:
        loader = getattr(mw, "loader", None)
        database = getattr(loader, "database", None)
        reports = list(getattr(database, "reports", None) or [])
        self._refresh_channels(loader, database)
        # 局部 import：canmatrix 别借道启动期（抽屉是开机即建的）
        from src.data.can_database import import_type_for

        # 备注整表读一次（JSON 单键），行内逐条查，键与写入口同样走 normalize
        from src.core.settings import AppSettings
        from src.utils.paths import normalize_input_path

        notes = AppSettings().get_blf_db_notes()
        self.table.setRowCount(len(reports))
        for r, report in enumerate(reports):
            text, color = _can_db_status(report)
            note = notes.get(normalize_input_path(report.path), "")
            cells = (
                str(r + 1),
                os.path.basename(report.path),
                (import_type_for(report.path) or "?").upper(),
                f"{report.frame_count} / {report.signal_count}",
                note,
                text,
            )
            for c, value in enumerate(cells):
                item = QTableWidgetItem(value)
                if c == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 1:
                    item.setToolTip(report.path)
                if c == 4 and note:
                    item.setToolTip(note)
                if c == 5:
                    item.setForeground(QColor(color))
                    item.setToolTip(report.error or report.warning or text)
                self.table.setItem(r, c, item)
        self._update_database_toggle_text()
        self._fit_table_height(self.table, len(reports), _CAN_TABLE_MAX_ROWS)

    # -- 动作 ---------------------------------------------------------------

    def _close_drawer_for_action(self):
        """先收抽屉再开模态框（Popup 不能压模态框）；无宿主时只收自己。"""
        mw = self._mw()
        if mw is not None:
            mw._close_status_drawers()
        else:
            self.hide()
        return mw

    def _on_reselect(self) -> None:
        """页脚与 banner 「重选…」共用的入口。"""
        mw = self._close_drawer_for_action()
        if self._on_reselect_cb is not None:
            self._on_reselect_cb()
            return
        manager = getattr(mw, "file_loader_manager", None) if mw is not None else None
        if manager is not None:
            manager.reselect_can_database()

    def _on_view_unmatched(self) -> None:
        """banner 的「查看」/未匹配链接：先收抽屉（Popup 不能压模态框）。"""
        mw = self._close_drawer_for_action()
        if self._on_view_unmatched_cb is not None:
            self._on_view_unmatched_cb()
            return
        manager = getattr(mw, "file_loader_manager", None) if mw is not None else None
        if manager is not None:
            manager.show_can_unmatched()
