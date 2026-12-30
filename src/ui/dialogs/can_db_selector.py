"""CanDatabaseSelectorDialog - 指定 CAN 数据库（DBC / ARXML）（方案 §5.2）

BLF 只有原始报文，必须搭配数据库才能还原出信号，所以「导入 BLF」这一步必须
先把数据库定下来。本对话框承担四件事：

1. 让用户增删 / 排序多个 DBC、ARXML 文件；**列表顺序即优先级**（同一报文 ID
   在多库中重复时靠前的库生效，见 :meth:`CanDatabaseSet.find_frame`）；
2. 逐文件预解析并把结果直接摊在状态列里（✔ / ⚠ / ✖），避免「导入了才发现
   一个库都没读进去」；
3. data_file 是 BLF 时，后台线程预扫报文 ID 并在「命中」列回填每个库能解出
   的帧占比；**行序是用户的意图，算法不得改写**（推荐组合只由用户显式点击
   「推荐库置顶」才置顶）；
4. 记忆选择（勾选后由调用方写入 QSettings），使连续分析多份 BLF 不必重选。

单个文件解析失败**不阻断**其余行：真实的整车数据库工程里总有几个 canmatrix
读不动的历史文件。
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from html import escape

from PySide6.QtCore import QMimeData, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QDrag, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from src.core.config import (
    BLF_DB_COL_WIDTHS,
    BLF_DB_COLOR_ERROR,
    BLF_DB_COLOR_OK,
    BLF_DB_COLOR_WARN,
    BLF_DB_DIALOG_MIN_SIZE,
    BLF_DB_DIALOG_SIZE,
    BLF_PRESCAN_SAMPLE_FRAMES,
    BLF_TEXT_APPLY_RECOMMEND,
    BLF_TEXT_APPLY_RECOMMEND_ORDER,
    BLF_TEXT_BIND_RECOMMEND,
    BLF_TEXT_BIND_RECOMMEND_GAINED,
    BLF_TEXT_BIND_RECOMMEND_GUARD,
    BLF_TEXT_BIND_RECOMMEND_GUARD_NAMED,
    BLF_TEXT_BIND_RECOMMEND_MANUAL_NAMED,
    BLF_TEXT_BIND_RECOMMEND_TIP_GAINED,
    BLF_TEXT_BIND_RECOMMEND_TIP_WINNER,
    BLF_TEXT_BIND_RECOMMEND_WINNER,
    BLF_TEXT_BTN_BIND_RECOMMEND,
    BLF_TEXT_BTN_BIND_RECOMMEND_PENDING,
    BLF_TEXT_BTN_PIN_RECOMMEND,
    BLF_TEXT_PROBE_ESTIMATE,
    BLF_TEXT_HINT_GAP,
    BLF_TEXT_HINT_GAP_APPROX,
    BLF_TEXT_HINT_RISKY,
    BLF_TEXT_PROBE_EXACT,
    BLF_TEXT_PROBE_LIMIT,
    BLF_TEXT_PROBE_SAMPLING,
    BLF_TEXT_RECOMMEND_CHANNEL,
    BLF_TEXT_RECOMMEND_HINT,
    BLF_TEXT_RECOMMEND_POOL,
    BLF_TEXT_TIP_BIND_RECOMMEND,
    BLF_TEXT_TIP_BIND_RECOMMEND_SAMPLED,
    BLF_TEXT_TIP_PIN_RECOMMEND,
)
from src.core.settings import AppSettings
from src.data.can_bindings import (
    CanBindings,
    format_bus_channel,
    is_dir_writable,
    load_yaml_for_apply,
    save_yaml,
    sidecar_config_path,
)
from src.data.can_database import SUPPORTED_DB_EXTS, CanDatabaseSet, import_type_for
from src.data.can_db_recommend import (
    BindingProjection,
    PoolRecommendation,
    project_channel_binding,
    recommend_pool,
)
from src.data.blf_loader import prescan_blf_frames
from src.core.gc_guard import no_autogc
from src.core.logger import get_logger
from src.ui import theme
from src.ui.table_selection import select_table_row
from src.ui.widgets.elided_label import ElidedLabel
from src.utils.paths import normalize_input_path

logger = get_logger("ui.can_db_selector")

_COLUMNS = ("#", "文件", "类型", "报文 / 信号", "命中", "备注", "状态")

#: 备注列下标（抽屉清单表与选库框同序）：放在状态列前，紧邻「这个库现在
#: 好不好用」的结论，备注解释的正是「为什么选 / 为什么弃用它」。
_HIT_COL = 4
_NOTE_COL = 5
_STATUS_COL = 6

#: 状态列的四种取值 → (文字, 颜色)。⚠ 与 ✔ 用黄绿、✖ 用红，与 banner 三态
#: 同一套色觉约定，用户不必二次学习「红色 = 这个库没生效」。
_STATUS_OK = ("✔ 已加载", BLF_DB_COLOR_OK)
_STATUS_NO_FRAME = ("⚠ 无 CAN 报文", BLF_DB_COLOR_WARN)
_STATUS_ERROR = ("✖ 解析失败: {reason}", BLF_DB_COLOR_ERROR)
_STATUS_MISSING = ("✖ 文件不存在", BLF_DB_COLOR_ERROR)


@dataclass(frozen=True)
class RecommendationStep:
    """「按推荐绑定」计划中的一步（计算完成即冻结，写入循环不重算）。"""

    channel: int
    wanted: tuple[str, ...]
    before_allowed: frozenset[str]
    after_allowed: frozenset[str]
    projection: BindingProjection


@dataclass(frozen=True)
class _BindingPlan:
    """一次推荐绑定计划：可写步骤 + 两类不改动名单（原因分开）。"""

    steps: tuple[RecommendationStep, ...] = ()
    #: 会丢失已解 ID、被第一守门拦下的通道（系统守门，非用户意图）。
    guarded: tuple[RecommendationStep, ...] = ()
    #: 用户本次会话手动改过绑定、按既有承诺保持不动的通道。
    manual: tuple[int, ...] = ()


class _Row:
    """一行 = 一个数据库文件及其预解析结果。"""

    __slots__ = ("path", "ok", "frame_count", "signal_count", "error", "missing",
                 "note", "db_ids", "hit_frames")

    def __init__(self, path: str):
        self.path = path
        self.ok = False
        self.frame_count = 0
        self.signal_count = 0
        self.error = ""
        self.missing = False
        # 用户备注：跟文件走（跨会话持久化在 QSettings），缺失/坏文件也可写
        self.note = AppSettings().get_blf_db_note(path)
        # 预解析时顺手记下帧定义集合，供预扫完成后估算命中率；-1 = 未知
        self.db_ids: frozenset = frozenset()
        self.hit_frames = -1

    @property
    def type_text(self) -> str:
        itype = import_type_for(self.path)
        return itype.upper() if itype else "?"

    def status(self) -> tuple[str, str]:
        if self.missing:
            return _STATUS_MISSING
        if self.ok:
            if self.frame_count == 0:
                return _STATUS_NO_FRAME
            return _STATUS_OK
        reason = (self.error or "未知错误").splitlines()[0]
        return _STATUS_ERROR[0].format(reason=reason[:48]), _STATUS_ERROR[1]


_DB_MIME = "application/x-canview-db"


class _StayOpenMenu(QMenu):
    """勾选类 action 触发后保持打开，供连续多选。

    与原生 QMenu 的两处**刻意**偏离：

    1. 勾选后不关闭菜单（原生点一下就关，连续多选要开合 N 次）；
    2. 按下与松开落在不同项时**不触发**任何项（原生会激活松开位置那项），
       避免拖动时误勾。

    因此 checkable action 只发 ``toggled``，不再发 ``triggered``。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pressed_action = None

    def _toggle_active(self, action) -> bool:
        if action is None or not action.isCheckable() or not action.isEnabled():
            return False
        action.setChecked(not action.isChecked())
        return True

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed_action = self.actionAt(event.position().toPoint())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        action = self.actionAt(event.position().toPoint())
        pressed = self._pressed_action
        self._pressed_action = None
        if event.button() == Qt.MouseButton.LeftButton and action is not None:
            if action is not pressed:
                event.ignore()
                return
            if self._toggle_active(action):
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Enter, Qt.Key.Key_Return):
            # 自动重复会连续切换同一项；原生是触发一次即关菜单，这里只认第一下。
            if event.isAutoRepeat():
                event.accept()
                return
            if self._toggle_active(self.activeAction()):
                event.accept()
                return
        super().keyPressEvent(event)


class _BindSection(QWidget):
    """通道绑定区块：自绘标题行 + 内容面板。

    刻意不用 ``QGroupBox``：原生标题由样式按控件字体排版，改字号会让标题与
    勾选框错位并压住下方框线。标题改成独立一行后，字号与对齐都由自己定。
    """

    toggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)
        self._check = QCheckBox("通道绑定")
        title_font = QFont(self._check.font())
        title_font.setPixelSize(15)
        title_font.setWeight(QFont.Weight.DemiBold)
        self._check.setFont(title_font)
        header.addWidget(self._check)
        header.addStretch(1)
        self._summary = QLabel("")
        self._summary.setStyleSheet(theme.muted_text())
        header.addWidget(self._summary)
        outer.addLayout(header)

        self.panel = QFrame()
        self.panel.setObjectName("canBindPanel")
        self.panel.setStyleSheet(
            f"QFrame#canBindPanel {{ background-color: {theme.CHIP_OFF_BG};"
            f" border: 1px solid {theme.CHIP_OFF_BD}; border-radius: 4px; }}"
        )
        self.panel_layout = QVBoxLayout(self.panel)
        self.panel_layout.setContentsMargins(10, 8, 10, 8)
        self.panel_layout.setSpacing(8)
        outer.addWidget(self.panel)

        self._check.toggled.connect(self.toggled)

    def isChecked(self) -> bool:
        return self._check.isChecked()

    def setChecked(self, checked: bool) -> None:
        self._check.setChecked(bool(checked))

    def setCheckedSilently(self, checked: bool) -> None:
        """不触发 toggled：自动展开判定用它，否则会把「用户手动过」污染掉。"""
        self._check.blockSignals(True)
        self._check.setChecked(bool(checked))
        self._check.blockSignals(False)

    def header_font(self) -> QFont:
        return self._check.font()

    def summary(self) -> str:
        return self._summary.text()

    def setSummary(self, text: str) -> None:
        self._summary.setText(text)


class _PoolTable(QTableWidget):
    """库池表：拖行调序 + 拖到通道表绑定 + 外部文件拖入转发。

    外部文件（text/uri-list）显式转发给对话框处理，不依赖「ignore 后是否
    冒泡到父控件」的平台行为——评审 P1 指出那是未验证假设。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._drag_path = ""
        #: (path, dst_row) -> None，由对话框注入；按路径而不是行号定位，
        #: 避免「推荐库置顶」的置顶在拖拽期间改变行号（评审 P2 的竞态）
        self.on_move = None
        #: (event) -> bool，外部文件拖入的接受/落盘委托给对话框
        self.on_external_accept = None
        self.on_external_drop = None

    def startDrag(self, supported_actions):  # noqa: N802 - Qt 命名
        row = self.currentRow()
        if row < 0 or self.on_move is None:
            return
        item = self.item(row, 1)
        path = item.toolTip() if item is not None else ""
        if not path:
            return
        self._drag_path = path
        mime = QMimeData()
        mime.setData(_DB_MIME, path.encode("utf-8"))
        mime.setText(path)
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction)
        # P1-6（第 5 轮）：释放 QDrag/QMimeData，防反复拖拽累积；
        # exec 期间源控件被销毁时 C++ 对象已亡，静默跳过（评审 N1）
        try:
            drag.deleteLater()
        except RuntimeError:
            pass

    def dragEnterEvent(self, event):  # noqa: N802 - Qt 命名
        if event.mimeData().hasFormat(_DB_MIME):
            event.acceptProposedAction()
        elif self.on_external_accept is not None and self.on_external_accept(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):  # noqa: N802 - Qt 命名
        if event.mimeData().hasFormat(_DB_MIME):
            event.acceptProposedAction()
        elif self.on_external_accept is not None and self.on_external_accept(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):  # noqa: N802 - Qt 命名
        if event.mimeData().hasFormat(_DB_MIME) and event.source() is self:
            row = self.rowAt(int(event.position().toPoint().y()))
            if row < 0:
                row = self.rowCount() - 1
            if self.on_move is not None and self._drag_path:
                self.on_move(self._drag_path, row)
            self._drag_path = ""
            event.acceptProposedAction()
            return
        if self.on_external_drop is not None and self.on_external_drop(event):
            event.acceptProposedAction()
            return
        event.ignore()


class _AddChannelDialog(QInputDialog):
    """手动添加通道号。

    刻意不用 ``QInputDialog.getInt`` 静态版，两个原因：

    1. **撞号就地提示**：静态版一按 OK 窗口就没了，撞号提示只能塞回
       主对话框顶部的黄条里 —— 那是「文件缺失」这类告警的位置，用户
       的视线在通道表上，提示落在几寸之外等于没提示。这里重写
       ``accept()``：撞号就不关窗，把提示写在输入框正上方。
    2. **默认值给下一个可用通道号**：已有 CAN1/CAN2 时默认填 3，
       用户直接点 OK 就得到想要的结果，不必先看到 1 再手动改。
    """

    _HINT = "通道号（1 基，与 CANoe / 记录仪一致）："

    def __init__(self, parent=None, *, existing: set[int] | None = None):
        super().__init__(parent)
        self._existing = set(existing or ())
        self.setWindowTitle("手动添加通道")
        self.setInputMode(QInputDialog.InputMode.IntInput)
        self.setIntRange(1, 9999)
        self.setLabelText(self._HINT)
        self.setIntValue(self._suggested_value())

    def _suggested_value(self) -> int:
        """下一个未被占用的通道号（1 基）。全空时给 1。"""
        if not self._existing:
            return 1
        return max(self._existing) + 2

    def _hint_label(self) -> QLabel | None:
        """QInputDialog 的说明标签（对象名 ``label``）。"""
        label = self.findChild(QLabel, "label")
        if label is None:
            labels = self.findChildren(QLabel)
            label = labels[0] if labels else None
        return label

    def accept(self) -> None:
        """撞号时不关闭：把提示写到输入框正上方，等用户改值。"""
        channel = self.intValue() - 1
        if channel in self._existing:
            label = self._hint_label()
            if label is not None:
                label.setTextFormat(Qt.TextFormat.RichText)
                label.setText(
                    f"{self._HINT}<br>"
                    f"<span style='color:#d93025'><b>"
                    f"{format_bus_channel(channel)} 已在表中</b></span>，请换一个通道号。"
                )
            return
        super().accept()


class _ChannelTable(QTableWidget):
    """通道绑定表：接受从库池拖来的库行（drop = 加入该通道绑定）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        #: (0 基通道, 库路径) -> None，由对话框注入
        self.on_bind = None
        #: 外部文件拖入：显式转发给对话框，不依赖 ignore 冒泡
        self.on_external_accept = None
        self.on_external_drop = None

    def _accepts(self, event) -> bool:
        return event.mimeData().hasFormat(_DB_MIME) and self.on_bind is not None

    def _accepts_external(self, event) -> bool:
        return (
            self.on_external_accept is not None
            and self.on_external_accept(event)
        )

    def dragEnterEvent(self, event):  # noqa: N802 - Qt 命名
        if self._accepts(event) or self._accepts_external(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):  # noqa: N802 - Qt 命名
        if self._accepts(event) or self._accepts_external(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):  # noqa: N802 - Qt 命名
        if self._accepts(event):
            row = self.rowAt(int(event.position().toPoint().y()))
            item = self.item(row, 0) if row >= 0 else None
            channel = (
                item.data(Qt.ItemDataRole.UserRole) if item is not None else None
            )
            if channel is None:
                event.ignore()
                return
            path = bytes(event.mimeData().data(_DB_MIME)).decode("utf-8")
            self.on_bind(int(channel), path)
            event.acceptProposedAction()
            return
        if self.on_external_drop is not None and self.on_external_drop(event):
            event.acceptProposedAction()
            return
        event.ignore()


class CanDatabaseSelectorDialog(QDialog):
    """模态选择对话框。``exec()`` 返回 Accepted 后用 :meth:`get_selected_paths`。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        data_file: str = "",
        initial_paths: list[str] | None = None,
        missing_paths: list[str] | None = None,
        estimated_messages: int | None = None,
        initial_cfg: CanBindings | None = None,
        known_channels: list[tuple[int, int]] | None = None,
        known_id_counts: dict[tuple[int, int, bool], int] | None = None,
        known_error_frames: dict[int, int] | None = None,
        known_truncated_reason: str | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("指定 CAN 数据库（DBC / ARXML）")
        self.setAcceptDrops(True)
        self.setMinimumSize(*BLF_DB_DIALOG_MIN_SIZE)
        self.resize(*BLF_DB_DIALOG_SIZE)

        self._rows: list[_Row] = []
        self._missing = {normalize_input_path(p) for p in (missing_paths or [])}
        self._data_file = data_file
        self._estimated_messages = estimated_messages

        # ---- 通道绑定（0 基通道 → 库路径子集 / 别名）---------------------
        cfg = initial_cfg or CanBindings.empty()
        self._bindings: dict[int, tuple[str, ...]] = dict(cfg.by_channel)
        self._aliases: dict[int, str] = dict(cfg.alias)
        #: 重选/抽屉场景由 loader 已扫桶给出（预扫不可用时也能列通道）
        self._known_channels: dict[int, int] = dict(known_channels or [])
        #: 预扫不可用时用户手工补的通道号
        self._manual_channels: list[int] = []
        #: 预扫阶段的错误帧计数（0 基通道 → 帧数），用于通道行提示
        self._prescan_errors: dict[int, int] = {}

        # ---- 后台预扫（方案 §5.2 命中列）---------------------------------
        # BLF 没有索引，报文 ID 分布只能读文件才知道；大文件只采样开头一段，
        # 命中列据此给估计值（带「≈」），读到 EOF 才是精确值。预扫在后台线程
        # 跑（不阻塞选库），完成后回填命中列。线程与 UI 的交接刻意用「普通
        # list + 轮询定时器」而不是跨线程信号：GIL 保证单次 append 原子，
        # 定时器随对话框析构，不用处理接收者已销毁的竞态。
        self._prescan_state = "off"     # off / running / done / failed
        self._prescan_counts = None     # Counter[(channel, can_id, extended)]
        self._prescan_total = 0
        #: 截断信息（空 = 读到 EOF = 精确值）。非空则命中列是估计值（带「≈」）
        self._prescan_truncation: dict = {}
        self._prescan_box: list = []    # 线程 → UI 的单槽交接（[Counter|None]）
        self._prescan_cancel = False
        self._prescan_thread: threading.Thread | None = None
        self._prescan_timer: QTimer | None = None
        # 精确模式：文件已经扫过（重选数据库 / reload），loader 的分桶结果
        # 就是全文口径，直接拿来填命中列，不必再预扫一遍前缀把估计值当精确值。
        if known_id_counts:
            self._prescan_state = "done"
            self._prescan_counts = dict(known_id_counts)
            self._prescan_total = sum(known_id_counts.values())
            self._prescan_errors = dict(known_error_frames or {})
            self._prescan_truncation = (
                {"reason": known_truncated_reason, "sampled": self._prescan_total}
                if known_truncated_reason else {}
            )
        # 用户动过**行序**（手动调序 / 载入带优先级的配置）。「推荐库置顶」
        # 会改写行序，故用它判断要不要提示「会重排你手动调整过的顺序」。
        self._user_edited = False
        #: 用户手动折叠过通道绑定分组时，重建不再覆盖其选择（D1）
        self._bind_user_toggled = False
        self._fit_timer: QTimer | None = None
        #: 最近一次 fit 时的宽度：宽度变了折行高度跟着变，需重算
        self._fit_width = 0
        self._channel_rebuild_timer: QTimer | None = None
        #: 表格最小高度的紧凑档位（0 = 未压缩），只增不减
        self._compact_level = 0
        #: 最近一次按绑定算出的命中口径（标题摘要与正文摘要共用一次扫描）
        self._binding_rollup: tuple | None = None
        #: 库组合推荐（贪心集合覆盖），随库池与预扫结果变化
        self._recommendation: PoolRecommendation | None = None
        #: 本次会话内用户**手动**改过通道绑定的通道。「按推荐绑定」会跳过
        #: 这些通道以尊重手动选择；配置带进来的绑定（initial_cfg / 载入配置）
        #: 不入此集合，允许在精确模式下、不降覆盖率的前提下被推荐修正。
        self._bindings_touched: set[int] = set()
        #: ``(CAN ID, 扩展位) → 定义它的库`` 索引，随库池变化重建
        self._id_index_cache: dict[tuple[int, bool], tuple[str, ...]] | None = None
        self._id_index_signature: tuple = ()

        self._build_ui()
        if initial_paths:
            self.add_paths(initial_paths)
        self._refresh_buttons()
        self._rebuild_channel_table()
        self._start_prescan()

    # ------------------------------------------------------------------
    # 后台预扫：BLF 帧计数 → 命中列
    # ------------------------------------------------------------------

    def _start_prescan(self) -> None:
        """data_file 是存在的 .blf 时启动后台预扫；其余情况命中列保持「—」。"""
        if self._prescan_state == "done":
            # 精确模式：计数已由 loader 提供，不必再扫一遍
            self._update_prescan_label()
            self._refresh_recommendation()
            return
        if (not self._data_file
                or os.path.splitext(self._data_file)[1].lower() != ".blf"
                or not os.path.isfile(self._data_file)):
            return
        self._prescan_state = "running"
        self._update_prescan_label()
        self._prescan_box = []
        self._prescan_cancel = False
        self._prescan_thread = threading.Thread(
            target=self._prescan_worker, name="blf-prescan", daemon=True,
        )
        self._prescan_thread.start()
        self._prescan_timer = QTimer(self)
        self._prescan_timer.setInterval(120)
        self._prescan_timer.timeout.connect(self._poll_prescan)
        self._prescan_timer.start()
        self._rebuild_table()

    def _prescan_worker(self) -> None:
        # 整段预扫包在 no_autogc() 窗口内：本线程每 4k 帧构造 Message/list/Counter
        # 临时对象，分配量足够触发自动分代回收；收集若落在这里，会把主线程创建的
        # QObject 包装器拿到本线程析构（详见 src/core/gc_guard.py）。线程是 daemon
        # 且关窗只置取消位，窗口若漏，分配会跨用例继续。
        with no_autogc():
            errors: dict[int, int] = {}
            truncation: dict = {}
            try:
                counts = prescan_blf_frames(
                    self._data_file,
                    should_cancel=lambda: self._prescan_cancel,
                    error_counts=errors,
                    max_frames=BLF_PRESCAN_SAMPLE_FRAMES,
                    truncation=truncation,
                )
            except Exception as e:  # 文件坏 / 无报文 / python-can 缺失：命中列退化为「—」
                logger.info("BLF 预扫未完成，命中列不可用: %s", e)
                self._prescan_box.append(None)
            else:
                self._prescan_errors = errors
                self._prescan_truncation = truncation
                self._prescan_box.append(counts)

    def _poll_prescan(self) -> None:
        """轮询线程交接槽；结果迟到时对话框多半已关（cancel 位已置）→ 丢弃。"""
        if not self._prescan_box:
            return
        counts = self._prescan_box[0]
        self._prescan_timer.stop()
        self._prescan_timer = None
        self._prescan_thread = None
        # 不能拿 isVisible() 判断生死：预扫在 __init__ 就启动，文件很小时结果
        # 会先于 exec() 落地，那时对话框还没显示。关窗路径统一走
        # _shutdown_prescan（reject/closeEvent），cancel 位才是可靠的收口信号。
        if self._prescan_cancel:
            self._prescan_state = "off"
            return
        if counts is None:
            self._prescan_state = "failed"
        else:
            self._prescan_state = "done"
            self._prescan_counts = counts
            self._prescan_total = sum(counts.values())
        self._apply_prescan_results()
        self._update_prescan_label()
        self._refresh_recommendation()
        self._rebuild_channel_table()

    def _hit_frames_of(self, row: _Row) -> int:
        """该库能解出的帧数：预扫计数按 (can_id, extended) 归并后查库内帧定义。

        这里算的是**池级**命中（同 ID 跨通道都算），与
        :meth:`CanDatabaseSet.has_frame` 同口径；按通道的实际解码结果要看
        绑定（``find_frame`` 通道敏感且不回落），见 :meth:`_channel_hit`。
        预解析失败的行没有帧集合，返回 -1（未知）。
        """
        if self._prescan_state != "done" or not row.ok:
            return -1
        ids = row.db_ids
        return sum(n for (_ch, aid, ext), n in self._prescan_counts.items()
                   if (aid, ext) in ids)

    def _prescan_is_exact(self) -> bool:
        """预扫计数是否代表全文（读到 EOF / loader 已扫完全文）。"""
        return self._prescan_state == "done" and not self._prescan_truncation

    def _pct_text(self, pct: float) -> str:
        """百分比文案：估计值一律带「≈」，精确值不带。"""
        text = "100%" if pct >= 99.95 else f"{pct:.1f}%"
        return text if self._prescan_is_exact() else "≈" + text

    def _prescan_scope(self) -> str:
        """预扫口径说明（估计值专用）：样本量与它代表什么。"""
        trunc = self._prescan_truncation
        if not trunc:
            return ""
        sampled = int(trunc.get("sampled") or self._prescan_total)
        reason = trunc.get("reason")
        if reason == "max_frames":
            return f"采样 {sampled:,} 帧（日志开头）"
        what = "报文数" if reason == "messages" else "数据量"
        return f"已达{what}上限，仅统计已扫描的 {sampled:,} 帧"

    def _apply_prescan_results(self) -> None:
        for row in self._rows:
            row.hit_frames = self._hit_frames_of(row)
        self._rebuild_table()

    def _append_notice(self, text: str) -> None:
        """提示条已有内容（如缺文件黄条）时追加，不覆盖更重要的告警。"""
        if self.notice.isVisibleTo(self):
            self.notice.setText(self.notice.text() + "<br>" + text)
        else:
            self.set_notice(text)
        self._post_fit_height()

    def _shutdown_prescan(self) -> None:
        """关窗 / 点「导入」时收口：置取消位，让后台线程在下个分块边界退出。"""
        self._prescan_cancel = True
        if self._prescan_timer is not None:
            self._prescan_timer.stop()
            self._prescan_timer = None

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(12, 12, 12, 12)
        self._build_header_and_notice(layout)
        self._build_pool_toolbar(layout)
        self._build_pool_table(layout)
        self._build_recommend_section(layout)
        self._build_bind_section(layout)
        self._build_footer(layout)

    def _build_header_and_notice(self, layout: QVBoxLayout) -> None:
        header_row = QHBoxLayout()
        header_row.setSpacing(12)
        self.subtitle = ElidedLabel(self._subtitle_text(), self)
        self.subtitle.setStyleSheet(theme.muted_text())
        self.subtitle.setMinimumWidth(0)
        header_row.addWidget(self.subtitle)
        self.prescan_label = QLabel("", self)
        self.prescan_label.setStyleSheet(theme.muted_text())
        header_row.addWidget(self.prescan_label)
        header_row.addStretch(1)
        self.title = QLabel("ⓘ BLF 只记录原始报文，需数据库才能还原出信号。", self)
        self.title.setStyleSheet(theme.muted_text())
        self.title.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        header_row.addWidget(self.title)
        layout.addLayout(header_row)

        # 路径记忆命中但有文件缺失（§5.1 的 C 路径）时的黄条说明
        self.notice = QLabel("")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.RichText)
        self.notice.setStyleSheet(
            f"background-color: #fff8e1; color: {BLF_DB_COLOR_WARN};"
            " padding: 4px 6px; border-radius: 3px;"
        )
        self.notice.setVisible(False)
        layout.addWidget(self.notice)

    def _build_pool_toolbar(self, layout: QVBoxLayout) -> None:
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.add_btn = QPushButton("＋ 添加文件…")
        self.add_btn.clicked.connect(self._on_add_files)
        toolbar.addWidget(self.add_btn)
        toolbar.addSpacing(6)
        priority_label = QLabel("优先级")
        priority_label.setStyleSheet(theme.muted_text())
        toolbar.addWidget(priority_label)
        self.up_btn = QPushButton("↑")
        self.up_btn.setFixedWidth(44)
        self.up_btn.setToolTip("提高优先级")
        self.up_btn.clicked.connect(lambda: self._move_current(-1))
        toolbar.addWidget(self.up_btn)
        self.down_btn = QPushButton("↓")
        self.down_btn.setFixedWidth(44)
        self.down_btn.setToolTip("降低优先级")
        self.down_btn.clicked.connect(lambda: self._move_current(1))
        toolbar.addWidget(self.down_btn)
        self.remove_btn = QPushButton("✕")
        self.remove_btn.setFixedWidth(44)
        self.remove_btn.setToolTip("移除选中的数据库")
        self.remove_btn.clicked.connect(self._on_remove)
        toolbar.addWidget(self.remove_btn)
        toolbar.addStretch(1)
        pool_hint = QLabel("拖行调优先级 · 同 ID 多库时排在上面的库生效")
        pool_hint.setStyleSheet(theme.muted_text())
        toolbar.addWidget(pool_hint)
        layout.addLayout(toolbar)

    def _build_pool_table(self, layout: QVBoxLayout) -> None:
        self.table = _PoolTable(self)
        self.table.setColumnCount(len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        self.table.setAlternatingRowColors(True)
        # 只有备注列可编辑：QTableWidget 的 edit trigger 是表级的，但 item
        # flags 是逐格的 —— 触发放开、非备注列的 item 摘掉 ItemIsEditable，
        # 双击其他列仍然是选择而不是进入编辑。
        self.table.setEditTriggers(
            QTableWidget.EditTrigger.DoubleClicked
            | QTableWidget.EditTrigger.EditKeyPressed
        )
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, BLF_DB_COL_WIDTHS["priority"])
        self.table.setColumnWidth(2, BLF_DB_COL_WIDTHS["type"])
        self.table.setColumnWidth(3, BLF_DB_COL_WIDTHS["counts"])
        self.table.setColumnWidth(4, BLF_DB_COL_WIDTHS["hit"])
        self.table.setColumnWidth(5, BLF_DB_COL_WIDTHS["note"])
        self.table.setColumnWidth(6, BLF_DB_COL_WIDTHS["status"])
        self.table.setMinimumHeight(180)
        # 拖拽：行内调序（与 ↑/↓ 按钮共用 _move_row）+ 拖到通道行绑定
        self.table.setDragEnabled(True)
        self.table.setAcceptDrops(True)
        self.table.setDragDropMode(QTableWidget.DragDropMode.DragDrop)
        self.table.on_move = self._move_row_path
        self.table.on_external_accept = self._accept_external_drag
        self.table.on_external_drop = self._handle_external_drop
        self.table.currentCellChanged.connect(lambda *_: self._refresh_buttons())
        self.table.itemChanged.connect(self._on_note_changed)
        layout.addWidget(self.table, 1)

    def _build_recommend_section(self, layout: QVBoxLayout) -> None:
        # ---- 推荐区（贪心集合覆盖）--------------------------------------
        # 独立于通道绑定面板：推荐是「用哪几个库」的结论，不是绑定细节。
        # 没有推荐时整块收起，不占常驻纵向空间。
        self.recommend_box = QWidget()
        recommend_layout = QVBoxLayout(self.recommend_box)
        recommend_layout.setContentsMargins(0, 6, 0, 0)
        recommend_layout.setSpacing(4)
        # 发丝分隔线：推荐区与上方表格分区，避免它看起来像表格的续行
        recommend_sep = QFrame()
        recommend_sep.setFrameShape(QFrame.Shape.HLine)
        recommend_sep.setLineWidth(0)
        recommend_sep.setFixedHeight(1)
        recommend_sep.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        recommend_sep.setStyleSheet(theme.separator_style())
        recommend_layout.addWidget(recommend_sep)
        self.recommend_pool = QLabel("")
        self.recommend_pool.setWordWrap(True)
        self.recommend_pool.setTextFormat(Qt.TextFormat.RichText)
        recommend_layout.addWidget(self.recommend_pool)
        self.recommend_channel = QLabel("")
        self.recommend_channel.setWordWrap(True)
        self.recommend_channel.setTextFormat(Qt.TextFormat.RichText)
        recommend_layout.addWidget(self.recommend_channel)
        self.recommend_hint = QLabel("")
        self.recommend_hint.setWordWrap(True)
        self.recommend_hint.setTextFormat(Qt.TextFormat.RichText)
        recommend_layout.addWidget(self.recommend_hint)

        recommend_buttons = QHBoxLayout()
        recommend_buttons.setSpacing(8)
        self.apply_recommend_btn = QPushButton(BLF_TEXT_BTN_PIN_RECOMMEND)
        self.apply_recommend_btn.setToolTip(BLF_TEXT_TIP_PIN_RECOMMEND)
        self.apply_recommend_btn.clicked.connect(self._on_apply_recommendation)
        recommend_buttons.addWidget(self.apply_recommend_btn)
        self.bind_recommend_btn = QPushButton(BLF_TEXT_BTN_BIND_RECOMMEND)
        self.bind_recommend_btn.setToolTip(BLF_TEXT_TIP_BIND_RECOMMEND)
        self.bind_recommend_btn.clicked.connect(self._on_bind_recommendation)
        recommend_buttons.addWidget(self.bind_recommend_btn)
        recommend_buttons.addStretch(1)
        recommend_layout.addLayout(recommend_buttons)

        self.recommend_box.setVisible(False)
        layout.addWidget(self.recommend_box)

    def _build_bind_section(self, layout: QVBoxLayout) -> None:
        # ---- 通道绑定区块（自绘标题，默认折叠）---------------------------
        self.bind_box = _BindSection(self)
        self.bind_box.toggled.connect(self._toggle_content)
        self.bind_content = self.bind_box.panel
        bind_layout = self.bind_box.panel_layout

        self.bind_summary = QLabel("")
        self.bind_summary.setTextFormat(Qt.TextFormat.RichText)
        self.bind_summary.setWordWrap(True)
        bind_layout.addWidget(self.bind_summary)

        self.bind_table = _ChannelTable(self)
        self.bind_table.setColumnCount(5)
        # 第 5 列常驻（避免随可删行有无而显隐导致整表宽度跳动），
        # 表头写明用途：空行位是「这一行没有删除入口」，不是画漏了。
        self.bind_table.setHorizontalHeaderLabels(
            ["通道", "别名（可选）", "绑定库", "该通道命中", "删除"]
        )
        self.bind_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.bind_table.setSelectionMode(
            QTableWidget.SelectionMode.NoSelection
        )
        self.bind_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.bind_table.verticalHeader().setVisible(False)
        # 行高 33：单元格内按钮净高恰好 32px = macOS 原生 push button 的
        # Large 档高度。默认行高 30 时净高只有 29，跌破门槛后 QMacStyle
        # 改用 mini 档渲染 —— 按钮变成灰色方块、字被挤变形（真机实测）。
        # 30/32/34 三档都退化，只有 33 落在原生档（探针 probe_rowheight_mac.py）。
        self.bind_table.verticalHeader().setDefaultSectionSize(33)
        self.bind_table.setMinimumHeight(96)
        bind_header = self.bind_table.horizontalHeader()
        bind_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        bind_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.bind_table.setColumnWidth(0, 92)
        # 别名列让给命中列：命中列要放得下「100,001 / 100,001 帧（≈13.0%）」，
        # 少 12 px 就会截断成「100,001 / 100,001 帧…」。
        self.bind_table.setColumnWidth(1, 124)
        self.bind_table.setColumnWidth(3, 196)
        self.bind_table.setColumnWidth(4, 44)
        self.bind_table.on_bind = self._on_drag_bind
        self.bind_table.on_external_accept = self._accept_external_drag
        self.bind_table.on_external_drop = self._handle_external_drop
        bind_layout.addWidget(self.bind_table)

        bind_btn_row = QHBoxLayout()
        bind_btn_row.setSpacing(8)
        # 表格自带 1px 边框，按钮行补同样的内缩，两者的左边缘才齐
        bind_btn_row.setContentsMargins(1, 0, 0, 0)
        self.add_ch_btn = QPushButton("＋ 手动添加通道…")
        self.add_ch_btn.clicked.connect(self._on_add_channel)
        bind_btn_row.addWidget(self.add_ch_btn)
        self.reset_bind_btn = QPushButton("全部使用全局库")
        self.reset_bind_btn.clicked.connect(self._reset_all_bindings)
        bind_btn_row.addWidget(self.reset_bind_btn)
        bind_btn_row.addStretch(1)
        bind_layout.addLayout(bind_btn_row)

        self.bind_hint = QLabel("")
        self.bind_hint.setStyleSheet(theme.muted_text())
        self.bind_hint.setWordWrap(True)
        bind_layout.addWidget(self.bind_hint)
        layout.addWidget(self.bind_box)

    def _build_footer(self, layout: QVBoxLayout) -> None:
        self.button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.button(QDialogButtonBox.StandardButton.Open).setText("导 入")
        self.button_box.button(QDialogButtonBox.StandardButton.Cancel).setText("取 消")
        self.button_box.accepted.connect(self._on_accept)
        self.button_box.rejected.connect(self.reject)

        footer = QHBoxLayout()
        footer.setSpacing(6)
        self.remember_check = QCheckBox("记住此配置，下次打开同一文件自动预选")
        self.remember_check.setChecked(True)
        footer.addWidget(self.remember_check)
        self.cfg_btn = QPushButton("配置")
        cfg_menu = QMenu(self.cfg_btn)
        save_action = cfg_menu.addAction("保存配置…")
        save_action.triggered.connect(self._on_save_config)
        load_action = cfg_menu.addAction("载入配置…")
        load_action.triggered.connect(self._on_load_config)
        self.cfg_btn.setMenu(cfg_menu)
        footer.addWidget(self.cfg_btn)
        footer.addStretch(1)
        footer.addWidget(self.button_box)
        layout.addLayout(footer)

    def _toggle_content(self, checked: bool) -> None:
        self._bind_user_toggled = True
        self.bind_content.setVisible(bool(checked))
        self.bind_box.setSummary(self._summary_plain(self._binding_rollup))
        self._post_fit_height()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._post_fit_height()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        # 只有宽度变化才影响折行高度；高度拖动已由最小高度钳住。
        if self.width() != self._fit_width:
            self._post_fit_height()

    def _post_fit_height(self) -> None:
        if self._fit_timer is None:
            self._fit_timer = QTimer(self)
            self._fit_timer.setSingleShot(True)
            self._fit_timer.timeout.connect(self._request_fit_height)
        self._fit_timer.start(0)

    def _request_fit_height(self) -> None:
        if not self.isVisible():
            return
        lay = self.layout()
        lay.invalidate()
        lay.activate()
        # QLabel 折行后的高度只体现在 heightForWidth，不进 minimumSizeHint：
        # 用后者会把「提示条 / 绑定说明换行」多出来的高度漏算，fit 完的窗口
        # 比内容矮一截，通道表的行与按钮行直接被压到重叠。
        need = max(lay.heightForWidth(self.width()), BLF_DB_DIALOG_SIZE[1])
        screen = self.screen()
        cap = screen.availableGeometry().height() - 80 if screen else need
        if need > cap:
            # 只往更紧的档位走，不回弹：回弹会让窗口在窄屏与宽屏之间跳动。
            levels = ((120, 64), (100, 52), (80, 44))
            while self._compact_level < len(levels):
                table_min, bind_min = levels[self._compact_level]
                self._compact_level += 1
                self.table.setMinimumHeight(table_min)
                self.bind_table.setMinimumHeight(bind_min)
                lay.invalidate()
                lay.activate()
                if lay.minimumSize().height() <= cap:
                    break
            logger.info("对话框内容高于可用屏幕 %dpt，已下调表格最小高度", cap)
            need = cap
        # 最小高度跟随内容：手动拖矮会止步于内容边界，布局不再压缩子控件
        # （压缩同样会让按钮行叠到通道表上）。
        self.setMinimumHeight(need)
        self._fit_width = self.width()
        if self.height() < need:
            self.resize(self.width(), need)

    def _subtitle_text(self) -> str:
        from src.data.var_info import format_size

        if not self._data_file:
            return "请选择一个或多个 DBC / ARXML 文件。"
        parts = [f"数据文件：{os.path.basename(self._data_file)}"]
        try:
            parts.append(format_size(os.path.getsize(self._data_file)))
        except OSError:
            pass
        if self._estimated_messages:
            parts.append(f"预计 {self._estimated_messages / 1_000_000:.1f} M 帧")
        return "   ".join(parts)

    def _update_prescan_label(self) -> None:
        if self._prescan_state == "running":
            self.prescan_label.setText(BLF_TEXT_PROBE_SAMPLING)
            self.prescan_label.setToolTip(
                "正在后台读取 BLF 开头的一段报文 ID，完成后更新命中率"
            )
        elif self._prescan_state == "done":
            if self._prescan_is_exact():
                self.prescan_label.setText(
                    f"全文 {self._prescan_total:,} 帧 · 命中率为精确值"
                )
                self.prescan_label.setToolTip(
                    "报文已完整扫描，命中率就是解码后的真实覆盖率"
                )
            else:
                self.prescan_label.setText(
                    f"{self._prescan_scope()} · 命中率为估计值"
                )
                self.prescan_label.setToolTip(
                    "只统计了日志开头的一段，稀疏的事件型报文可能没被采到；"
                    "导入后的状态栏给出全文的真实统计"
                )
        else:
            self.prescan_label.clear()
            self.prescan_label.setToolTip("")

    def set_notice(self, text: str) -> None:
        """C 路径：告诉用户「为什么上次的库不能直接用」。"""
        if text:
            self.notice.setText(text)
            self.notice.setVisible(True)
        else:
            self.notice.setText("")
            self.notice.setVisible(False)
        self._post_fit_height()

    # ------------------------------------------------------------------
    # 行管理
    # ------------------------------------------------------------------

    def add_paths(self, paths: list[str]) -> int:
        """加入文件并逐份预解析。返回真正新增的行数。"""
        added = 0
        existing = {r.path for r in self._rows}
        missing_names: list[str] = []
        for raw in paths or []:
            path = normalize_input_path(str(raw))
            if not path or path in existing:
                continue
            if import_type_for(path) is None:
                logger.info("忽略非 CAN 数据库文件: %s", path)
                continue
            row = _Row(path)
            if not os.path.isfile(path):
                row.missing = True
                row.error = "文件不存在"
                missing_names.append(os.path.basename(path))
            else:
                self._probe(row)
                if self._prescan_state == "done":
                    # 预扫已完成时补加的行立即能算命中，不必等下一轮
                    row.hit_frames = self._hit_frames_of(row)
            self._rows.append(row)
            existing.add(path)
            added += 1
        if missing_names:
            # 提示条是 RichText：文件名里的 & / < 必须转义，否则会被当标记吞掉
            self.set_notice(
                "上次使用的数据库中有 "
                f"{len(missing_names)} 个文件不存在或无法读取，已标红："
                + "、".join(escape(n) for n in missing_names)
            )
        self._rebuild_table()
        self._refresh_recommendation()
        self._rebuild_channel_table()
        return added

    @staticmethod
    def _probe(row: _Row) -> None:
        """逐文件预解析：只关心「能不能读、多少报文/信号」，不做跨库合并。"""
        db = CanDatabaseSet().load([row.path])
        report = db.reports[0]
        row.ok = bool(report.ok)
        row.frame_count = int(report.frame_count)
        row.signal_count = int(report.signal_count)
        row.error = str(report.error or "")
        # 帧定义集合供命中列估算（见 _hit_frames_of）；解析失败的行没有可靠集合
        row.db_ids = (
            frozenset((f.can_id, bool(f.extended)) for f in db.frames)
            if report.ok else frozenset()
        )

    def _hit_cell(self, row: _Row) -> tuple[str, str]:
        """命中列的 (文字, tooltip)。预扫进行中显示「…」，不可用显示「—」。

        精确值不带「≈」，估计值一律带 —— 估计值绝不能看起来像精确值，
        否则用户会把「日志开头这一段」当成整份日志的覆盖率。
        """
        if self._prescan_state == "running":
            return "…", "正在后台预扫 BLF 报文 ID，完成后显示各库命中率"
        if row.hit_frames >= 0 and self._prescan_total:
            pct = row.hit_frames / self._prescan_total * 100
            pct_text = "100%" if pct >= 99.95 else f"{pct:.1f}%"
            if self._prescan_is_exact():
                return (
                    pct_text,
                    BLF_TEXT_PROBE_EXACT.format(
                        pct=pct_text, hit=row.hit_frames,
                        total=self._prescan_total,
                    ),
                )
            trunc = self._prescan_truncation
            sampled = int(trunc.get("sampled") or self._prescan_total)
            if trunc.get("reason") == "max_frames":
                tip = BLF_TEXT_PROBE_ESTIMATE.format(
                    pct=pct_text, sampled=sampled, hit=row.hit_frames,
                )
            else:
                what = "报文数" if trunc.get("reason") == "messages" else "数据量"
                tip = BLF_TEXT_PROBE_LIMIT.format(
                    pct=pct_text, what=what, sampled=sampled,
                    hit=row.hit_frames,
                )
            return "≈" + pct_text, tip
        return "—", "预扫不可用，无法估算匹配度"

    def _rebuild_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._rows))
        for r, row in enumerate(self._rows):
            text, color = row.status()
            hit_text, hit_tip = self._hit_cell(row)
            cells = (
                str(r + 1),
                os.path.basename(row.path),
                row.type_text,
                f"{row.frame_count} / {row.signal_count}"
                if not row.missing
                else "— / —",
                hit_text,
                row.note,
                text,
            )
            for c, value in enumerate(cells):
                item = QTableWidgetItem(value)
                if c == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if c == 1:
                    item.setToolTip(row.path)
                if c == _HIT_COL:
                    item.setToolTip(hit_tip)
                if c == _NOTE_COL:
                    # 编辑开关只挂在这一列的 flags 上（见 _build_ui）
                    item.setToolTip(row.note or "双击填写备注（跨会话记忆）")
                else:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if c == _STATUS_COL:
                    item.setForeground(_qcolor(color))
                    item.setToolTip(row.error or text)
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)
        self._refresh_buttons()

    def _on_note_changed(self, item: QTableWidgetItem) -> None:
        """备注编辑落盘：随改随存，不等「导入」（备注是文件的属性，与本次
        导入是否发生无关）。strip 后与原文本不同时回写 item，触发一次再入
        后文本相等，递归自然终止。"""
        if item.column() != _NOTE_COL:
            return
        r = item.row()
        if not (0 <= r < len(self._rows)):
            return
        row = self._rows[r]
        text = item.text().strip()
        row.note = text
        AppSettings().set_blf_db_note(row.path, text)
        if item.text() != text:
            item.setText(text)
        elif not text:
            item.setToolTip("双击填写备注（跨会话记忆）")
        else:
            item.setToolTip(text)

    def _refresh_buttons(self) -> None:
        has_row = self.table.currentRow() >= 0
        self.remove_btn.setEnabled(has_row)
        self.up_btn.setEnabled(has_row and self.table.currentRow() > 0)
        self.down_btn.setEnabled(
            has_row and 0 <= self.table.currentRow() < len(self._rows) - 1
        )
        importable = [r for r in self._rows if r.ok and r.frame_count > 0]
        self.button_box.button(QDialogButtonBox.StandardButton.Open).setEnabled(
            bool(importable)
        )
        if not importable:
            tip = (
                "至少选择一个可解析的数据库文件"
                if self._rows
                else "请先添加 DBC / ARXML 文件"
            )
        else:
            tip = ""
        self.button_box.button(QDialogButtonBox.StandardButton.Open).setToolTip(tip)

    def _move_current(self, delta: int) -> None:
        r = self.table.currentRow()
        dst = r + delta
        if r < 0 or dst < 0 or dst >= len(self._rows):
            return
        self._move_row(r, dst)

    def _move_row_path(self, path: str, dst: int) -> None:
        """拖拽调序：按路径定位源行，避免置顶/重排把行号挪走。"""
        for src, row in enumerate(self._rows):
            if row.path == path:
                self._move_row(src, dst)
                return

    def _accept_external_drag(self, event) -> bool:
        return bool(self._drag_candidate_paths(event))

    def _handle_external_drop(self, event) -> bool:
        paths = self._drag_candidate_paths(event)
        if not paths:
            return False
        self.add_paths(paths)
        return True

    def _move_row(self, src: int, dst: int) -> None:
        """调序唯一入口：↑/↓ 按钮与池表拖拽都走这里（播报 parity）。"""
        if not (0 <= src < len(self._rows)) or src == dst:
            return
        dst = max(0, min(dst, len(self._rows) - 1))
        self._user_edited = True
        row = self._rows.pop(src)
        self._rows.insert(dst, row)
        self._rebuild_table()
        self._rebuild_channel_table()
        select_table_row(self.table, dst)
        logger.info("CAN 数据库优先级调整: %s -> 第 %d 位",
                    os.path.basename(row.path), dst + 1)

    def _on_remove(self) -> None:
        r = self.table.currentRow()
        if not (0 <= r < len(self._rows)):
            return
        row = self._rows[r]
        dropped = [
            ch for ch, files in self._bindings.items() if row.path in files
        ]
        del self._rows[r]
        if dropped:
            # 被移除的库仍在绑定里：立即收敛并明确告知，不能静默放宽到全局池。
            # 措辞按收敛结果分支：还有别的绑定库 ≠ 退回全局池。
            for ch in dropped:
                self._set_channel_binding(
                    ch, [p for p in self._bindings.get(ch, ()) if p != row.path],
                    rebuild=False,
                    # 移除库导致的收敛是副作用，不是用户手动改绑这条通道：
                    # 「按推荐绑定」仍应能把这条通道改回推荐值。
                    touched=False,
                )
            kept = [format_bus_channel(ch) for ch in dropped
                    if ch in self._bindings]
            freed = [format_bus_channel(ch) for ch in dropped
                     if ch not in self._bindings]
            parts = []
            if kept:
                parts.append(f"{'、'.join(kept)} 保留其余绑定库")
            if freed:
                parts.append(f"{'、'.join(freed)} 改为使用全局库")
            self._append_notice(
                f"库 {escape(os.path.basename(row.path))} 已被移除："
                + "；".join(parts) + "。"
            )
        self._rebuild_table()
        self._refresh_recommendation()
        self._rebuild_channel_table()

    def _on_add_files(self) -> None:
        initial_dir = (
            os.path.dirname(self._rows[-1].path) if self._rows else ""
        )
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "添加 CAN 数据库",
            initial_dir,
            "CAN Database (*.dbc *.arxml);;DBC Files (*.dbc);;ARXML Files (*.arxml)",
        )
        if files:
            self.add_paths(files)

    def _on_accept(self) -> None:
        importable = [r for r in self._rows if r.ok and r.frame_count > 0]
        if not importable:
            QMessageBox.warning(
                self,
                "没有可用的数据库",
                "所选文件全部无法解析出 CAN 报文。\n"
                "请确认文件是 DBC 或 ARXML，且内容与本工具支持的格式一致。",
            )
            return  # 对话框保持打开
        self._shutdown_prescan()  # 用户已定夺，预扫不必再跑
        self.accept()

    # ------------------------------------------------------------------
    # 通道绑定（内部 0 基，显示 1 基；绑定 ⊂ 池）
    # ------------------------------------------------------------------

    def _pool_paths(self) -> list[str]:
        """可用于绑定的库（按优先级）。缺失/解析失败的行不参与。"""
        return [r.path for r in self._rows if r.ok and r.frame_count > 0]

    def _channel_numbers(self) -> list[int]:
        channels: set[int] = set(self._known_channels)
        channels.update(self._manual_channels)
        channels.update(self._bindings)
        channels.update(self._aliases)
        if self._prescan_counts:
            channels.update(ch for ch, _aid, _ext in self._prescan_counts)
        return sorted(channels)

    def _log_channels(self) -> set[int]:
        """日志里真实存在的通道：loader 已扫桶 + 预扫结果。

        这些通道是文件的事实而非用户补的行，所以不提供删除入口 —— 删掉
        表里一行并不会让解码少解这个通道（桶来自 BLF 扫描，与本表解耦）。
        """
        channels = set(self._known_channels)
        if self._prescan_counts:
            channels.update(ch for ch, _aid, _ext in self._prescan_counts)
        return channels

    def _existing_channels(self) -> set[int]:
        """表里已经存在的通道 = 手动补行之外的一切来源。

        两档来源都要算：日志真实通道（loader 已扫桶 + 预扫）、配置里
        记住的绑定与别名。少算一档就会漏出假删除入口：例如「记住此配置」
        带出的 CAN1 绑定了某个库，它既不是日志通道也不是手动行，撞号后
        拿到删按钮，点下去会连配置绑定一起清掉。
        """
        channels = self._log_channels()
        channels.update(self._bindings)
        channels.update(self._aliases)
        return channels

    def _sync_manual_channels(self) -> None:
        """把与日志真实通道撞号的手动补行从「手动补行」名单里摘出去。

        只按**日志真实通道**摘（loader 已扫桶 + 预扫）：绑定与别名是用户
        在这条手动行上自己加的（手动补了通道 → 给它绑库 / 起别名），
        拿它们去摘手动标记会让这一行永远失去删除入口，用户在本会话内
        删不掉它。删入口按手动标记给，标记没了按钮就没了。

        与其它来源撞号（配置里记住的绑定 / 别名）在**补行入口**就挡住
        （见 :meth:`_on_add_channel`），不必在这里持续剔除。
        """
        log_channels = self._log_channels()
        if not log_channels:
            return
        self._manual_channels = [
            c for c in self._manual_channels if c not in log_channels
        ]

    def _effective_binding(
        self, channel: int, pool=None,
    ) -> tuple[str, ...] | None:
        """通道当前真正生效的绑定子集（与 get_result_config 同口径）。

        仅保留仍在可用池中的库；交集为空（所绑库全部缺失/解析失败）时
        返回 None，表示按 get_result_config 语义回退到全局池。
        """
        bound = self._bindings.get(channel)
        if bound is None:
            return None
        allowed = set(self._pool_paths() if pool is None else pool)
        subset = tuple(p for p in bound if p in allowed)
        return subset or None

    def _binding_allowed(self, channel: int, pool: dict[str, frozenset]) -> set[str]:
        effective = self._effective_binding(channel, pool)
        return set(effective) if effective is not None else set(pool)

    def _pool_ids(self) -> dict[str, frozenset]:
        """可用于绑定的库 → 它定义的 ``(CAN ID, 扩展位)`` 集合。"""
        return {
            r.path: r.db_ids for r in self._rows if r.ok and r.frame_count > 0
        }

    def _id_index(self) -> dict[tuple[int, bool], tuple[str, ...]]:
        """``(CAN ID, 扩展位) → 定义它的库``（按池顺序）。

        预扫条目可达十万级，每次都去库里逐个查“这个 ID 谁定义过”是 O(条目数 ×
        库数)。索引只跟库池有关（库的报文定义解析后不再变），故缓存起来复用。
        """
        pool = self._pool_ids()
        signature = tuple(pool)
        if self._id_index_cache is None or self._id_index_signature != signature:
            index: dict[tuple[int, bool], list[str]] = {}
            for path, ids in pool.items():
                for key in ids:
                    index.setdefault(key, []).append(path)
            self._id_index_cache = {
                key: tuple(paths) for key, paths in index.items()
            }
            self._id_index_signature = signature
        return self._id_index_cache

    def _channel_rollups(self) -> dict[int, tuple[int, int, set[str], set[str]]]:
        """一趟算出每个通道按当前绑定的（可解帧数, 总帧数, 未定义 ID, 被排除 ID）。

        预扫条目可达十万级，逐通道各扫一遍就是 O(通道数 × 条目数)；绑定每变
        一次就要重算，必须一趟算完 —— 否则大日志上每勾一次勾选框都要卡一下。
        """
        pool = self._pool_ids()
        index = self._id_index()
        allowed = {
            ch: self._binding_allowed(ch, pool)
            for ch in self._channel_numbers()
        }
        out: dict[int, tuple[int, int, set[str], set[str]]] = {}
        for (ch, aid, ext), n in (self._prescan_counts or {}).items():
            ok, total, missing, pool_only = out.get(ch, (0, 0, set(), set()))
            total += n
            defined = index.get((aid, bool(ext)), ())
            if any(p in allowed.get(ch, ()) for p in defined):
                ok += n
            else:
                hex_id = f"0x{aid:X}" + ("E" if ext else "")
                missing.add(hex_id)
                if any(p not in allowed.get(ch, ()) for p in defined):
                    pool_only.add(hex_id)
            out[ch] = (ok, total, missing, pool_only)
        return out

    def _channel_hit(self, channel: int,
                     rollups: dict | None = None) -> tuple[str, str]:
        if self._prescan_state != "done" or not self._prescan_counts:
            return "—（导入后可知）", "预扫不可用；导入后按绑定解码，未匹配 ID 会列在状态栏"
        if rollups is None:
            rollups = self._channel_rollups()
        ok, total, missing, pool_only = rollups.get(channel, (0, 0, set(), set()))
        pct = ok / total * 100 if total else 0.0
        tip = [f"按当前绑定可解出 {ok:,} / {total:,} 帧"]
        scope = self._prescan_scope()
        if scope:
            tip.insert(0, f"{scope}（估计值）")
        if missing:
            tip.append("未定义：" + "、".join(sorted(missing)[:8]))
        if pool_only:
            tip.append(
                "仅全局池有定义（按「不回落」不自动使用）："
                + "、".join(sorted(pool_only)[:8])
            )
        # 单元格里只放「可解出的帧数 + 百分比」：分母也放进去的话，
        # 「29,999,999 / 29,999,999 帧」这一串在窄列里必然被截断。
        # 分母与未匹配 ID 明细都在 tooltip 里。
        return f"{ok:,} 帧（{self._pct_text(pct)}）", "\n".join(tip)

    def _duplicate_cross_channel_ids(self) -> list[str]:
        if not self._prescan_counts:
            return []
        seen: dict[tuple[int, bool], set[int]] = {}
        for ch, aid, ext in self._prescan_counts:
            seen.setdefault((aid, ext), set()).add(ch)
        return [
            f"0x{aid:X}" + ("E" if ext else "")
            for (aid, ext), chans in seen.items()
            if len(chans) > 1
        ]

    def _compute_binding_rollup(self) -> tuple[int, int, set[str], set[str]]:
        """全局命中口径：命中帧 / 总帧 / 未定义 ID / 被绑定排除的 ID。

        预扫条目可达十万级，而标题摘要与正文摘要各扫一遍就是双倍开销；
        两处共用这一份结果。
        """
        return self._global_rollup(self._channel_rollups())

    @staticmethod
    def _global_rollup(
        rollups: dict[int, tuple[int, int, set[str], set[str]]],
    ) -> tuple[int, int, set[str], set[str]]:
        """把逐通道的命中统计合成全局口径。"""
        ok = total = 0
        missing: set[str] = set()
        pool_only: set[str] = set()
        for ch_ok, ch_total, ch_missing, ch_pool_only in rollups.values():
            ok += ch_ok
            total += ch_total
            missing |= ch_missing
            pool_only |= ch_pool_only
        return ok, total, missing, pool_only

    # ------------------------------------------------------------------
    # 库组合推荐（贪心集合覆盖）
    # ------------------------------------------------------------------

    def _compute_recommendation(self) -> PoolRecommendation | None:
        """算库组合推荐。范围严格限定在**用户已添加**的库里。"""
        if self._prescan_state != "done" or not self._prescan_counts:
            return None
        pool = self._pool_ids()
        if not pool:
            return None
        effective_bindings = {
            ch: eff
            for ch in self._bindings
            if (eff := self._effective_binding(ch, pool)) is not None
        }
        return recommend_pool(
            self._prescan_counts, pool, bindings=effective_bindings,
        )

    def _refresh_recommendation(self) -> None:
        self._recommendation = self._compute_recommendation()
        self._update_recommend_text()

    def _update_recommend_text(self) -> None:
        rec = self._recommendation
        channel_text = self._recommend_channel_text(rec) if rec else ""
        self.recommend_channel.setText(channel_text)
        self.recommend_channel.setVisible(bool(channel_text))
        # 全局组合只在「没有任何通道拿到推荐」时兜底露一行。两套百分比口径
        # 不同，同屏摆两行只会让人对不上号 —— 有按通道推荐就只报通道。
        pool_text = self._recommend_pool_text(rec) if rec and not channel_text else ""
        self.recommend_pool.setText(pool_text)
        self.recommend_pool.setVisible(bool(pool_text))
        hint_text = self._recommend_hint_text(rec) if rec else ""
        self.recommend_hint.setText(hint_text)
        self.recommend_hint.setVisible(bool(hint_text))
        # 预扫还没结果、或池里没有任何可展示的推荐/提示内容时整块收起，
        # 不占版面（P2-21：避免 0 推荐且无提示时露出空推荐框）。
        has_content = bool(channel_text or pool_text or hint_text)
        self.recommend_box.setVisible(
            self._prescan_state == "done" and has_content
        )
        self._refresh_recommend_buttons()

    def _channel_covered_frames(self, channel: int, allowed: set[str]) -> int:
        """按指定库集合计算单通道可解帧数（不回落全局池）。"""
        index = self._id_index()
        covered = 0
        for (ch, aid, ext), n in (self._prescan_counts or {}).items():
            if ch != channel:
                continue
            defined = index.get((aid, bool(ext)), ())
            if any(p in allowed for p in defined):
                covered += n
        return covered

    def _binding_changes_winner(
        self,
        channel: int,
        before_allowed: set[str],
        after_allowed: set[str],
    ) -> bool:
        """兼容薄包装：胜者是否翻转只读 :func:`project_channel_binding` 的投影。"""
        return bool(
            project_channel_binding(
                channel,
                self._prescan_counts or {},
                self._id_index(),
                before_allowed,
                after_allowed,
            ).winner_changed
        )

    def _recommended_binding_plan(
        self, rec: PoolRecommendation | None = None,
    ) -> _BindingPlan:
        """「按推荐绑定」的唯一判定：可写步骤 + 系统守门拒写 + 手动排除。

        每个有推荐的通道按真实池序算 ``wanted``，按 ``_set_channel_binding``
        的语义算 ``after_allowed``（全池等价未绑定 = 全局池），再用完整的
        lost/gained/winner 投影判断。第一守门 ``lost`` 非空先于覆盖帧数比较：
        即使总可解帧数不降或更高，也不能拿丢掉已解 ID 的推荐覆盖现状；旧有
        ``wanted_cov < cur_cov`` 仍保留作陈旧/注入推荐不一致时的兜底。

        ``guarded``（lost 守门）与 ``manual``（用户手动改过）是两个不同字段，
        供 tooltip/notice 给出不同原因的计数级回执。
        """
        rec = self._recommendation if rec is None else rec
        if rec is None or not self._prescan_is_exact():
            # 采样态/无推荐不提供一键绑定，也不把采样禁用说成 lost/手动。
            return _BindingPlan()
        pool_ids = self._pool_ids()
        ordered_pool = tuple(pool_ids)
        pool = set(ordered_pool)
        if not pool:
            return _BindingPlan()
        counts = self._prescan_counts or {}
        index = self._id_index()
        rollups = self._channel_rollups()
        steps: list[RecommendationStep] = []
        guarded: list[RecommendationStep] = []
        manual: list[int] = []
        for channel, chan_rec in sorted(rec.per_channel.items()):
            if channel in self._bindings_touched:
                # 既有承诺：本次会话用户自己改过的绑定，推荐永远不覆盖。
                manual.append(channel)
                continue
            wanted_set = set(chan_rec.libraries) & pool
            if not wanted_set:
                continue
            wanted = tuple(p for p in ordered_pool if p in wanted_set)
            current_allowed = self._binding_allowed(channel, pool_ids)
            # setter 把「全池」归一为未绑定（= 全局池），有效允许集合仍为全池。
            after_allowed = (
                frozenset(pool) if wanted_set == pool else frozenset(wanted)
            )
            if after_allowed == current_allowed:
                continue  # 推荐与现状等价（want == current 的既有跳过）
            projection = project_channel_binding(
                channel, counts, index, current_allowed, after_allowed,
            )
            step = RecommendationStep(
                channel=channel,
                wanted=wanted,
                before_allowed=frozenset(current_allowed),
                after_allowed=after_allowed,
                projection=projection,
            )
            if projection.lost:
                # 第一守门：会丢已解 ID 就绝不写（总可解帧数不降/更高也不行）。
                guarded.append(step)
                continue
            cur_cov = rollups.get(channel, (0, 0, set(), set()))[0]
            wanted_cov = (
                chan_rec.covered_frames
                if wanted_set == set(chan_rec.libraries)
                else self._channel_covered_frames(channel, wanted_set)
            )
            if wanted_cov < cur_cov:
                # 覆盖不回退的保守兜底（陈旧/注入推荐与真实计数不一致时）。
                continue
            steps.append(step)
        return _BindingPlan(
            steps=tuple(steps),
            guarded=tuple(guarded),
            manual=tuple(manual),
        )

    def _pending_bind_channels(
        self, rec: PoolRecommendation | None = None,
    ) -> list[int]:
        """「按推荐绑定」真正会写的通道（消费同一计划：按钮/文案/入口共用）。"""
        return [
            step.channel for step in self._recommended_binding_plan(rec).steps
        ]

    def _refresh_recommend_buttons(self) -> None:
        """两个按钮：无推荐时置灰；「按推荐绑定」写明将改/不会改的通道。"""
        rec = self._recommendation
        movable = False
        if rec is not None and rec.libraries:
            order = {path: i for i, path in enumerate(rec.libraries)}
            head = [
                r.path for r in sorted(
                    (r for r in self._rows if r.path in order),
                    key=lambda r: order[r.path],
                )
            ]
            current = [r.path for r in self._rows]
            movable = head != current[:len(head)]
        self.apply_recommend_btn.setEnabled(movable)
        plan = self._recommended_binding_plan(rec)
        pending = [step.channel for step in plan.steps]
        self.bind_recommend_btn.setEnabled(bool(pending))
        self.bind_recommend_btn.setText(
            BLF_TEXT_BTN_BIND_RECOMMEND_PENDING.format(
                channels="、".join(format_bus_channel(c) for c in pending)
            ) if pending else BLF_TEXT_BTN_BIND_RECOMMEND
        )
        if rec is not None and not self._prescan_is_exact():
            tip = BLF_TEXT_TIP_BIND_RECOMMEND_SAMPLED
        else:
            tip = BLF_TEXT_TIP_BIND_RECOMMEND
            # 风险只对本次真会写的步骤投影，绝不对被守门/手动排除的空喊。
            winners = [
                step.channel for step in plan.steps
                if step.projection.winner_changed
            ]
            gained_only = [
                step.channel for step in plan.steps
                if step.projection.gained and not step.projection.winner_changed
            ]
            if winners:
                names = "、".join(format_bus_channel(c) for c in winners)
                tip += "\n" + BLF_TEXT_BIND_RECOMMEND_TIP_WINNER.format(
                    channels=names,
                )
                tip += "\n" + BLF_TEXT_BIND_RECOMMEND_WINNER.format(
                    channels=names,
                )
            if gained_only:
                names = "、".join(
                    format_bus_channel(c) for c in gained_only
                )
                tip += "\n" + BLF_TEXT_BIND_RECOMMEND_TIP_GAINED.format(
                    channels=names,
                )
            # r3 I-3：被 lost 守门拦下 / 被用户手动排除都要有计数级回执，
            # 且理由与名单分开（系统守门 ≠ 用户意图）。
            if plan.guarded:
                tip += "\n" + BLF_TEXT_BIND_RECOMMEND_GUARD_NAMED.format(
                    count=len(plan.guarded),
                    channels="、".join(
                        format_bus_channel(step.channel)
                        for step in plan.guarded
                    ),
                )
            if plan.manual:
                tip += "\n" + BLF_TEXT_BIND_RECOMMEND_MANUAL_NAMED.format(
                    count=len(plan.manual),
                    channels="、".join(
                        format_bus_channel(c) for c in plan.manual
                    ),
                )
        self.bind_recommend_btn.setToolTip(tip)

    def _on_apply_recommendation(self) -> None:
        """把推荐涉及的库置顶。**只增不减**：不删库、不新增用户没加过的库、
        不改通道绑定。

        池顺序即 ``find_frame`` 的 first-match 优先级，置顶会改变某些 ID 由
        哪个库定义 → 解码值可能变。这是有副作用的动作，所以要显式提示。
        """
        rec = self._recommendation
        if rec is None or not rec.libraries:
            return
        order = {path: i for i, path in enumerate(rec.libraries)}
        head = sorted(
            (r for r in self._rows if r.path in order),
            key=lambda r: order[r.path],
        )
        tail = [r for r in self._rows if r.path not in order]
        self._rows = head + tail
        self._rebuild_table()
        self._rebuild_channel_table()
        text = BLF_TEXT_APPLY_RECOMMEND
        if self._user_edited:
            text += "；" + BLF_TEXT_APPLY_RECOMMEND_ORDER
        self._append_notice(text)
        # 顺序现在是推荐给的，不再是用户手工排的：清掉标记，下一次置顶不该
        # 再提「会改写你手动调整过的顺序」。
        self._user_edited = False
        # 置顶改变了池顺序 → 按通道推荐（贪心平手顺序/胜者）必须按新池重算，
        # 不能只刷按钮而把旧 rec 对象留成后续「按推荐绑定」的判断依据。
        self._refresh_recommendation()

    def _on_bind_recommendation(self) -> None:
        """把按通道推荐写进绑定：先重算推荐并冻结计划，再逐项写。"""
        self._refresh_recommendation()
        rec = self._recommendation
        if rec is None or not self._prescan_is_exact():
            return
        # 冻结：每项的 wanted / before/after allowed / 完整 projection 已算好。
        # setter 内部的 _refresh_recommendation 会更新展示对象，但不会改变
        # 本列表已选中的步骤或风险归类；写入循环不重新调用计划函数选下一项。
        plan = self._recommended_binding_plan(rec)
        changed: list[int] = []
        winner_changed: list[int] = []
        gained_only: list[int] = []
        for step in plan.steps:
            channel = step.channel
            before = self._bindings.get(channel)
            # touched=False：这条绑定是推荐写的，不算「用户手动改过」，
            # 否则下一次「按推荐绑定」会把自己写的绑定当成用户的意图而跳过。
            self._set_channel_binding(channel, step.wanted, rebuild=False,
                                      touched=False)
            if self._bindings.get(channel) != before:
                changed.append(channel)
                projection = step.projection
                if projection.winner_changed:
                    winner_changed.append(channel)
                elif projection.gained:
                    gained_only.append(channel)
        escaped = lambda channels: "、".join(  # noqa: E731
            escape(format_bus_channel(c)) for c in channels
        )
        if changed:
            notice = BLF_TEXT_BIND_RECOMMEND.format(
                channels=escaped(changed)
            )
            if winner_changed:
                notice += "；" + BLF_TEXT_BIND_RECOMMEND_WINNER.format(
                    channels=escaped(winner_changed)
                )
            if gained_only:
                notice += "；" + BLF_TEXT_BIND_RECOMMEND_GAINED.format(
                    channels=escaped(gained_only)
                )
            self._append_notice(notice)
        # r3 I-3：守卫拒写要有计数级回执；不列名、绝不称作已写。
        if plan.guarded:
            self._append_notice(
                BLF_TEXT_BIND_RECOMMEND_GUARD.format(count=len(plan.guarded))
            )
        self._rebuild_channel_table()
        # 绑定变了：推荐与按钮/tooltip 最终都要按写后的真实状态重算。
        self._refresh_recommendation()

    def _recommend_pool_text(self, rec: PoolRecommendation) -> str:
        """兜底行：没有任何通道拿到推荐时，用全局口径说「用哪几个库」。"""
        if not rec.libraries:
            return ""
        # 标签是 RichText：文件名里的 < & 必须转义，否则会被当成标记吞掉
        libs = " + ".join(escape(os.path.basename(p)) for p in rec.libraries)
        return BLF_TEXT_RECOMMEND_POOL.format(
            libs=libs, pct=self._pct_text(rec.coverage * 100),
        )

    def _recommend_channel_text(self, rec: PoolRecommendation) -> str:
        """按通道推荐行：这条日志有几条 CAN、每条推荐用哪些库。

        只讲建议，**不复述用户当前绑了什么** —— 现状由下方通道绑定表与
        小结行负责，推荐区混进现状会让「建议」和「事实」分不清。
        """
        items: list[str] = []
        for channel, chan_rec in sorted(rec.per_channel.items()):
            name = escape(format_bus_channel(channel, self._aliases.get(channel)))
            libs = " + ".join(
                escape(os.path.basename(p)) for p in chan_rec.libraries
            )
            items.append(
                f"{name} → {libs}（{self._pct_text(chan_rec.coverage * 100)}）"
            )
        if not items:
            return ""
        return BLF_TEXT_RECOMMEND_CHANNEL.format(items=" · ".join(items))

    def _recommend_hint_text(self, rec: PoolRecommendation) -> str:
        """小通道提示行：被阈值挡下的通道单独说一句它该绑哪个库。

        占比低的通道拿不到按通道推荐，但"占比小"不等于"不重要" —— 两个库
        定义了同一个 ID 时，按池顺序解可能解错其中一路。
        """
        if not rec.hints:
            return ""
        items: list[str] = []
        for channel, hint in sorted(rec.hints.items()):
            name = escape(format_bus_channel(channel, self._aliases.get(channel)))
            libs = " + ".join(
                escape(os.path.basename(p))
                for p in (hint.libraries or (hint.library,))
            )
            if hint.risky:
                reason = BLF_TEXT_HINT_RISKY
            else:
                template = (
                    BLF_TEXT_HINT_GAP
                    if self._prescan_is_exact()
                    else BLF_TEXT_HINT_GAP_APPROX
                )
                reason = template.format(
                    frames=hint.gap_frames, gain=hint.gain_frames,
                )
            items.append(f"{name} → {libs}（{reason}）")
        return BLF_TEXT_RECOMMEND_HINT.format(items=" · ".join(items))

    def _summary_text(self, rollup=None) -> str:
        if not self._channel_numbers():
            return (
                "尚无通道信息。可手动添加通道行，"
                "或先导入后从「重选数据库」补绑定。"
            )
        if self._prescan_state == "running":
            return "正在后台预扫…完成后显示按绑定的命中率。"
        if self._prescan_state != "done" or not self._prescan_counts:
            return (
                "预扫不可用：导入后按当前绑定解码，未匹配 ID 会列在状态栏。"
            )
        ok, total, missing, pool_only = rollup or self._compute_binding_rollup()
        pct = ok / total * 100 if total else 0.0
        scope = self._prescan_scope()
        text = (
            f"按当前绑定可解出 <b>{ok:,} / {total:,}</b> 帧"
            f"（{self._pct_text(pct)}"
            + (f" · {scope}" if scope else "")
            + "）"
        )
        if missing:
            text += f" · 未定义 ID {len(missing)} 个"
            if not self._prescan_is_exact():
                # 采样抓不全稀疏事件型报文，这个数在采样下必然偏低
                text += "（估计）"
        if pool_only:
            text += (
                '<br><span style="color:#9a6b00">ⓘ '
                + "、".join(sorted(pool_only)[:8])
                + " 仅全局池其他库有定义，按「不回落」不会自动使用。</span>"
            )
        if not any(
            self._effective_binding(ch) is not None
            for ch in self._channel_numbers()
        ):
            dup = self._duplicate_cross_channel_ids()
            if dup:
                text += (
                    '<br><span style="color:#9a6b00">⚠ '
                    + "、".join(dup[:6])
                    + " 跨通道同 ID：未绑定时按池顺序取定义，可能解错其中一路。</span>"
                )
        return text

    def _summary_plain(self, rollup=None) -> str:
        channels = self._channel_numbers()
        pool = self._pool_paths()
        bound = sum(self._effective_binding(ch, pool) is not None for ch in channels)
        parts = [f"{len(channels)} 个通道"]
        if bound:
            parts.append(f"{bound} 个已单独绑定")
        if self._prescan_state == "done" and self._prescan_total:
            ok, total = (rollup or self._compute_binding_rollup())[:2]
            parts.append(
                f"{self._pct_text(ok / total * 100)} 可解出"
                if total else "0.0% 可解出"
            )
        return " · ".join(parts)

    def _binding_button(self, channel: int) -> QPushButton:
        pool = self._pool_paths()
        current = self._effective_binding(channel, pool)
        names = [os.path.basename(path) for path in pool]
        if current is None:
            tip = "\n".join(names)
            text = names[0] if len(names) == 1 else f"全部库（{len(pool)}）"
        else:
            bound = set(current)
            picked = [name for name, path in zip(names, pool) if path in bound]
            tip = "\n".join(picked)
            text = picked[0] if len(picked) == 1 else f"{len(picked)} 个库"
        # 壳与页面其它按钮同族（QPushButton 胶囊）：QToolButton 在 macOS 下是
        # 灰色斜面方块，与整页不统一。生效库恰好 1 个时直接显示库名；多个才
        # 收敛成计数（全名单放 tooltip，避免列被多个名字撑开）。
        btn = QPushButton(text)
        btn.setToolTip(
            (tip + "\n\n" if tip else "")
            + "勾选只在该通道使用的库；全选 = 未绑定（用全局池）"
        )
        menu = _StayOpenMenu(btn)
        for path in pool:
            action = menu.addAction(os.path.basename(path))
            action.setCheckable(True)
            action.setChecked(current is None or path in current)
            action.toggled.connect(
                lambda checked, p=path, c=channel, a=action, m=menu:
                self._toggle_binding(c, p, checked, a, m)
            )
        menu.addSeparator()
        menu.addAction("全选（用全局池）").triggered.connect(
            lambda _checked=False, c=channel: self._reset_channel_binding(c)
        )
        menu.aboutToHide.connect(self._on_binding_menu_hidden)
        btn.setMenu(menu)
        return btn

    def _on_binding_menu_hidden(self) -> None:
        QToolTip.hideText()
        self._schedule_channel_rebuild()

    def _binding_menu_is_open(self) -> bool:
        for row in range(self.bind_table.rowCount()):
            button = self.bind_table.cellWidget(row, 2)
            menu = button.menu() if button is not None else None
            if menu is not None and menu.isVisible():
                return True
        return False

    def _schedule_channel_rebuild(self) -> None:
        if self._channel_rebuild_timer is None:
            self._channel_rebuild_timer = QTimer(self)
            self._channel_rebuild_timer.setSingleShot(True)
            self._channel_rebuild_timer.timeout.connect(self._rebuild_channel_table)
        self._channel_rebuild_timer.start(0)

    def _toggle_binding(self, channel: int, path: str, checked: bool,
                        action=None, menu=None) -> None:
        QToolTip.hideText()
        current = self._effective_binding(channel)
        paths = list(current) if current is not None else list(self._pool_paths())
        if checked and path not in paths:
            paths.append(path)
        elif not checked:
            paths = [p for p in paths if p != path]
        if not paths:
            if action is not None:
                action.blockSignals(True)
                action.setChecked(True)
                action.blockSignals(False)
            if menu is not None:
                QToolTip.showText(
                    menu.mapToGlobal(
                        QPoint(menu.width() // 2, menu.height() + 4)
                    ),
                    "至少保留 1 个库；要使用全部库请点「全选（用全局池）」",
                )
            return
        self._set_channel_binding(channel, paths, rebuild=False)
        if menu is None or not menu.isVisible():
            self._schedule_channel_rebuild()

    def _set_channel_binding(self, channel: int,
                             paths: list[str] | tuple[str, ...],
                             *, rebuild: bool = True,
                             touched: bool = True) -> None:
        """绑定变更唯一入口：勾选面板 / 拖拽 / 一键恢复都走这里。"""
        pool = self._pool_paths()
        allowed = [p for p in pool if p in set(paths)]
        if not allowed or set(allowed) == set(pool):
            self._bindings.pop(channel, None)
        else:
            self._bindings[channel] = tuple(allowed)
        if touched:
            self._bindings_touched.add(channel)
        logger.info(
            "通道 %s 绑定: %s",
            format_bus_channel(channel),
            "全局池" if channel not in self._bindings
            else "、".join(os.path.basename(p) for p in self._bindings[channel]),
        )
        if rebuild:
            self._rebuild_channel_table()
        # 必须重算推荐：小通道提示的 gap/risky 描述的是「当前绑定」的现状，
        # 只刷新文本会把改绑前的结论留在界面上（此时它已经是假话）。
        self._refresh_recommendation()

    def _reset_channel_binding(self, channel: int) -> None:
        self._set_channel_binding(channel, [], rebuild=False)
        self._schedule_channel_rebuild()

    def _reset_all_bindings(self) -> None:
        self._bindings_touched.update(self._bindings)
        self._bindings.clear()
        logger.info("已恢复：所有通道使用全局库")
        self._rebuild_channel_table()
        self._refresh_recommendation()

    def _on_drag_bind(self, channel: int, path: str) -> None:
        if path not in self._pool_paths():
            return
        current = self._effective_binding(channel)
        if current is None:
            paths = [path]
        elif path in current:
            paths = list(current)
        else:
            paths = list(current) + [path]
        self._set_channel_binding(channel, paths)

    def _on_alias_edited(self, channel: int, text: str) -> None:
        text = (text or "").strip()
        if text:
            self._aliases[channel] = text
        else:
            self._aliases.pop(channel, None)
        # 只改第 0 列文本：重建表会销毁正在收尾的 QLineEdit（评审 P2）
        for row in range(self.bind_table.rowCount()):
            item = self.bind_table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == channel:
                item.setText(format_bus_channel(channel, self._aliases.get(channel)))
                break
        # 推荐行里用的是别名：改完别名要让「CANn → 库」同步换名
        self._update_recommend_text()

    def _prompt_channel_number(self) -> int | None:
        """弹「手动添加通道」对话框，返回选定的通道号（0 基）；取消返回 None。

        单独成方法是为了给测试一个接缝：模态 ``exec()`` 在 offscreen 下
        会一直阻塞，测试不能真弹窗。
        """
        dialog = _AddChannelDialog(self, existing=self._existing_channels())
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return None
            return dialog.intValue() - 1
        finally:
            dialog.deleteLater()

    def _on_add_channel(self) -> None:
        """手动补一行通道。

        撞号的提示就地落在对话框里（``_AddChannelDialog.accept``），
        不再走顶部黄条 —— 那里是文件缺失类告警的位置，离用户视线太远。
        """
        channel = self._prompt_channel_number()
        if channel is None:
            return
        if channel in self._existing_channels():
            # 这一行已经存在（日志真实通道 / 配置里记住的绑定或别名），
            # 补行入口直接挡住：它是那一条已有通道，不能建成手动行 ——
            # 否则会给它挂上删除入口，点下去会连配置绑定一起清掉。
            return
        if channel not in self._manual_channels:
            self._manual_channels.append(channel)
        self._rebuild_channel_table()

    def _on_remove_channel(self, channel: int) -> None:
        self._manual_channels = [c for c in self._manual_channels if c != channel]
        self._bindings.pop(channel, None)
        self._bindings_touched.add(channel)
        self._aliases.pop(channel, None)
        self._rebuild_channel_table()
        self._refresh_recommendation()

    def _clear_binding_cell_widgets(self) -> None:
        """清掉上一轮的单元格控件。

        ``setCellWidget`` 替换时不会销毁旧控件，旧控件会留在视口里继续绘制
        （坐标停在第一次布局时的原点，正好盖住第一行第一列）。这里显式摘掉
        并销毁，避免残留控件画到别的单元格里。
        """
        table = self.bind_table
        for row in range(table.rowCount()):
            for column in range(table.columnCount()):
                widget = table.cellWidget(row, column)
                if widget is None:
                    continue
                table.removeCellWidget(row, column)
                try:
                    widget.hide()
                    # 摘出视口：removeCellWidget 只解除单元格归属，控件仍
                    # 留在 viewport 里按旧坐标绘制（视口原点 = 首行首列）。
                    # 挂回表格而不是置空父对象 —— 置空会把它变成顶层窗口，
                    # 在模态 exec 期间堆到对话框关闭才释放。
                    widget.setParent(table)
                    widget.deleteLater()
                except RuntimeError:
                    pass

    def _rebuild_channel_table(self) -> None:
        if self._binding_menu_is_open():
            return
        self._sync_manual_channels()
        channels = self._channel_numbers()
        # 一趟算出所有通道的命中统计：逐通道各扫一遍预扫表是 O(通道数 × 条目数)，
        # 大日志上重建一次表就要几百毫秒。
        rollups = self._channel_rollups()
        deletable = set(self._manual_channels)
        self._clear_binding_cell_widgets()
        self.bind_table.blockSignals(True)
        self.bind_table.setRowCount(len(channels))
        for row, channel in enumerate(channels):
            errors = int(self._prescan_errors.get(channel, 0) or 0)
            text = format_bus_channel(channel, self._aliases.get(channel))
            if errors:
                text += f"  ⚠{errors}"
            item = QTableWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, channel)
            err_note = ""
            if errors:
                err_note = f" · 可识别错误帧 {errors:,}（不产生采样点）"
                if not self._prescan_is_exact():
                    err_note += "（采样内计数，全文见导入后状态栏）"
            item.setToolTip(f"内部通道号 {channel}（0 基）" + err_note)
            self.bind_table.setItem(row, 0, item)

            edit = QLineEdit(self._aliases.get(channel, ""))
            edit.setPlaceholderText("如：动力CAN")
            edit.editingFinished.connect(
                lambda c=channel, e=edit: self._on_alias_edited(c, e.text())
            )
            self.bind_table.setCellWidget(row, 1, edit)

            self.bind_table.setCellWidget(row, 2, self._binding_button(channel))

            hit_text, hit_tip = self._channel_hit(channel, rollups)
            hit_item = QTableWidgetItem(hit_text)
            hit_item.setToolTip(hit_tip)
            self.bind_table.setItem(row, 3, hit_item)

            if channel in deletable:
                remove = QPushButton("删")
                # 不钉宽度：原生按钮的 sizeHint 才是它的自然档位，钉窄会
                # 让 QMacStyle 降级 mini 档（灰方块 + 挤字）。单元格会把它
                # 撑到列宽，高度由行高 33 保证落在原生 32px 档。
                remove.setToolTip("删除这条手动添加的通道行")
                remove.clicked.connect(
                    lambda _checked=False, c=channel: self._on_remove_channel(c)
                )
                self.bind_table.setCellWidget(row, 4, remove)
        self.bind_table.blockSignals(False)
        # 删除列常驻：随可删行有无而显隐会让整表宽度跳一下（绑定库列是
        # Stretch，会跟着被挤窄再弹回）。空行位留白可接受，宽度跳动不可。
        self.bind_table.setColumnHidden(4, False)

        self.bind_table.setVisible(bool(channels))
        rollup = self._global_rollup(rollups)
        self._binding_rollup = rollup
        self.bind_summary.setText(self._summary_text(rollup))
        self.bind_hint.setText(
            "拖库行到通道行 = 绑定。通道号填 CANoe / 记录仪里看到的编号（1 基）。"
            "已绑定通道只在其绑定库中找定义；找不到进未匹配列表，不会借用其他通道的库。"
            "通道行来自日志实际报文或上次记住的配置，不能删（删了也不影响解码）；"
            "只有手动补的行有「删」按钮。"
        )
        if not self._bind_user_toggled:
            expand = (
                bool(self._bindings)
                or bool(self._duplicate_cross_channel_ids())
                or not channels
            )
            self.bind_box.setCheckedSilently(expand)
            self.bind_content.setVisible(expand)
        self.bind_box.setSummary(self._summary_plain(rollup))
        self._post_fit_height()

    # ------------------------------------------------------------------
    # 显式配置：保存 / 载入（旁车 YAML 或用户配置目录）
    # ------------------------------------------------------------------

    def _on_save_config(self) -> None:
        cfg = self.get_result_config()
        if not cfg.pool:
            QMessageBox.warning(
                self, "没有可保存的配置", "请先添加可用的数据库文件。"
            )
            return
        if self._data_file:
            folder = os.path.dirname(os.path.abspath(self._data_file))
            default = (
                sidecar_config_path(self._data_file)
                if is_dir_writable(folder)
                else AppSettings.blf_binding_store_path(self._data_file)
            )
        else:
            default = ""
        path, _ = QFileDialog.getSaveFileName(
            self, "保存 CAN 配置", default,
            "CAN 配置 (*.canview.yaml *.yaml)",
        )
        if not path:
            return
        issues = save_yaml(cfg, path)
        if issues:
            self.set_notice("保存配置失败：" + "；".join(escape(i) for i in issues))
        else:
            self._append_notice(
                f"配置已保存：{escape(os.path.basename(path))}"
            )

    def _on_load_config(self) -> None:
        initial_dir = (
            os.path.dirname(os.path.abspath(self._data_file))
            if self._data_file else ""
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "载入 CAN 配置", initial_dir,
            "CAN 配置 (*.canview.yaml *.yaml)",
        )
        if not path:
            return
        result = load_yaml_for_apply(path, self._data_file)
        if result.fatal:
            # 整份不可用：只换提示，不拿空/坏 cfg 覆盖当前绑定、别名、行序或预扫状态。
            self.set_notice(
                "载入配置失败，当前配置未变："
                + "；".join(escape(i) for i in result.issues)
            )
            return
        cfg, issues = result.cfg, result.issues
        if cfg.pool:
            self.add_paths(cfg.pool)
            # P1-3（第 5 轮）：YAML 有序池 = 分享者的优先级意图。add_paths 只
            # 追加不重排，已有行会保持旧序 → first-match 取错库、静默解出错误
            # 物理值。按载入顺序重排已有行；YAML 未包含的行保持相对顺序垫底
            # （不删除，非破坏性）。精确字符串匹配与 add_paths 同口径。
            order: dict[str, int] = {}
            for i, p in enumerate(cfg.pool):
                # setdefault 保留首次出现索引：重复路径按 first-match 语义
                order.setdefault(normalize_input_path(str(p)), i)
            self._rows.sort(key=lambda r: order.get(r.path, len(order)))
            self._rebuild_table()
            # 显式载入 = 用户意图：YAML 的有序池就是他要的优先级，后续的
            # 「推荐库置顶」会改写它，所以提示条会写明这一点。
            self._user_edited = True
        pool = set(self._pool_paths())
        self._bindings = {
            ch: tuple(p for p in files if p in pool)
            for ch, files in cfg.by_channel.items()
        }
        self._bindings = {
            ch: files for ch, files in self._bindings.items() if files
        }
        # 载入配置带来的绑定不是「用户手动改的」：此刻的绑定全部来自配置，
        # 先前的手动标记必须清掉，否则「按推荐绑定」会永远跳过这些通道。
        self._bindings_touched.clear()
        self._aliases = dict(cfg.alias)
        self._rebuild_channel_table()
        # 配置可能带来新池与新绑定：提示语要按载入后的状态重算
        self._refresh_recommendation()
        message = f"已载入配置：{escape(os.path.basename(path))}"
        if issues:
            message += (
                "<br>以下问题被忽略或提示："
                + "；".join(escape(i) for i in issues)
            )
        self._append_notice(message)

    def get_result_config(self) -> CanBindings:
        """按当前池顺序 + 绑定 + 别名生成配置（绑定自动收敛到可用池）。"""
        pool = self._pool_paths()
        allowed = set(pool)
        by_channel: dict[int, tuple[str, ...]] = {}
        for channel, files in self._bindings.items():
            subset = tuple(p for p in files if p in allowed)
            # 初始配置里的「绑定 = 当前全池」原样保留（将来加库时不应悄悄放宽）；
            # 只有 UI 操作（勾选/拖拽）才会把「全选」归一成未绑定。
            if subset:
                by_channel[channel] = subset
        return CanBindings.from_paths(pool, by_channel, self._aliases)

    # ------------------------------------------------------------------
    # 结果
    # ------------------------------------------------------------------

    def get_selected_paths(self) -> list[str]:
        """按优先级返回可用数据库路径（跳过缺失/解析失败的行）。"""
        return [r.path for r in self._rows if r.ok and r.frame_count > 0]

    def all_paths(self) -> list[str]:
        """含失败行的完整列表，供调用方写日志。"""
        return [r.path for r in self._rows]

    def remember_choice(self) -> bool:
        return self.remember_check.isChecked()

    @property
    def rows(self) -> list[_Row]:
        return self._rows

    # ------------------------------------------------------------------
    # 拖拽：把 .dbc / .arxml 直接拖进列表
    # ------------------------------------------------------------------

    def reject(self) -> None:  # noqa: N802 - Qt 命名
        self._shutdown_prescan()
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._shutdown_prescan()
        super().closeEvent(event)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._drag_candidate_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._handle_external_drop(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    @staticmethod
    def _drag_candidate_paths(event) -> list[str]:
        """只收 .dbc / .arxml；其余后缀直接忽略（不给错误框，避免打断）。"""
        mime = event.mimeData()
        if not mime.hasUrls():
            return []
        out = []
        for url in mime.urls():
            local = url.toLocalFile()
            if not local:
                continue
            if os.path.splitext(local)[1].lower() in SUPPORTED_DB_EXTS:
                out.append(local)
        return out


def _qcolor(hex_text: str) -> QColor:
    return QColor(hex_text) if hex_text else QColor("#000000")
