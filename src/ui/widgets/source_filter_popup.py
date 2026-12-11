"""来源筛选浮层（R5 / S1）。

维度按数据源提供：设备 / ECU 通用，BLF 额外提供报文；各维度独立启用、
默认未启用（需求：默认未启用，启用后默认全选）；停用整组降透明并保留选择，
组头开关是唯一启停入口（暂停时点子项只改勾选，不自动启用）。值列表按变量数
倒序，默认只建高频前 12 项，其余点「显示全部」再懒加载，保证 5950 通道
数据源下打开浮层不做全量控件创建。

暂停维度的语义（可见状态必须与实际结果一致）：
* 暂停 = 该维度不参与筛选 → 排除项**不生效**，一个值都没被排除；
* 行上因此**不画删除线**（删除线 = 已排除），只在摘要里报「待排除」；
* 摘要按实际结果报「未启用 · 保留 N / N」，不再按待排除数报保留数。

MDF 的采集组维度已移除：实测组值可达 310 个且语义混杂（CAN 报文 /
采样任务），不适合作为复选框列表；组数据仍保留在 source_index 中，
供 tooltip、底部信息条与身份匹配使用。BLF 的报文维度（P1）是独立键
``message``：值同质（DBC 报文，带 ID/名称）、可搜索，不恢复 MDF 组维度。

外观：壳走 QSS（不透明直角 + 1px 描边，与页签目录浮层一致，不画投影），
批量操作只保留「清除筛选」+ 主色「完成」；未勾选行为次要色 + 删除线；
底部实时显示筛选后变量数。浮层尺寸完全由内容决定（上限 0.6 屏高，
超出滚动），不提供拖拽调整大小。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from PySide6.QtCore import (
    QPoint,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.ui import theme

DIMENSIONS = (
    ("device", "测量设备 / 通道"),
    ("ecu", "源节点 / ECU"),
    ("message", "报文（CAN）"),
)
DIMENSION_KEYS = tuple(key for key, _label in DIMENSIONS)
#: 每个维度默认创建的高频值行数。
TOP_VALUES = 12

#: 行区「把已排除值补进已加载行」的上限。
#: 反选等批量动作会把整组的值一次性翻成「排除」，若不设限，成百上千个已排除
#: 值会全被塞回行区（多维度大源场景会卡住）。12 行足够把刚被反选掉的项顶进
#: 视野，其余靠「显示全部」查看。正常场景（搜索时取消勾选的非前 12 项）
#: 远小于此上限，行为不变。
MAX_EXTRA_EXCLUDED_ROWS = 12

#: 面板边缘：贴窗口边绘制，不再为自绘投影留透明边。
#: 旧实现留了 10px 透明边 + 10 层方形半透明黑矩形当投影，浅底上形成
#: 一圈 8–10px 深灰环（最深处 ≈ #BABABA），被用户误读为「黑色边框」；
#: 改为与页签目录浮层（plot_tabs.py）一致的不透明直角 + 1px 描边。

#: 启用开关的轨道底色（关闭态）与暂停维度的整组透明度。
_SWITCH_OFF = "#E1E5EA"
#: 暂停维度的整组透明度。取值按 WCAG AA 定：正文主文字 #1F2329 在白底上
#: 原对比度 15.78:1，按 0.45 混色后只剩 2.75:1（低于 AA 的 4.5:1，
#: 正文整片发灰、读起来像面板不可用）；0.80 混色后仍有 8.2:1，
#: 既保住「停用整组降透明」的语言，又不跌破 AA。
_PAUSED_OPACITY = 0.8

#: 派生色：行 hover 比按钮 hover 更浅；按压更深；主色按钮 hover 压暗一档。
_ROW_HOVER = theme.mix_hex(theme.CHIP_OFF_BG, "#FFFFFF", 0.4)
_GHOST_PRESSED = theme.mix_hex(theme.CHIP_OFF_BG, theme.TEXT_PRIMARY, 0.07)
_ACCENT_DARK = theme.lighten_hex(theme.ACCENT, 0.87)

#: 面板内 QSS。按钮 chrome 在这里自绘（ghost / 主色）而不是走平台原生壳：
#: 浮层是无框 Popup 面板，原生 Aqua 按钮与全应用的扁平语言（rail / tab strip /
#: chip）不是同一套，且原生壳在无框浮层里尺寸档位不可控。
_PANEL_QSS = (
    f"#sourceFilterPopup {{ background: {theme.BG};"
    f" border: 1px solid {theme.CHIP_OFF_BD}; }}"
    f"QLineEdit {{ border: 1px solid {theme.CHIP_OFF_BD};"
    " border-radius: 6px; padding: 5px 8px; font-size: 12px;"
    f" background: {theme.BG}; }}"
    f"QLineEdit:focus {{ border: 1px solid {theme.ACCENT}; }}"
    "QToolButton { border: none; background: transparent; padding: 0; }"
    f"QToolButton:hover {{ background: {theme.CHIP_OFF_BG};"
    " border-radius: 4px; }"
    "QCheckBox { font-size: 12px; padding: 2px 0; }"
    "#sourceRow { background: transparent; border-radius: 4px; }"
    f"#sourceRow:hover {{ background: {_ROW_HOVER}; }}"
    f"#sourceCount {{ color: {theme.TEXT_SECONDARY}; font-size: 11px; }}"
    "QPushButton#ghostSmall { border: 1px solid transparent;"
    " background: transparent; border-radius: 4px; padding: 3px 8px;"
    f" color: {theme.TEXT_PRIMARY}; font-size: 12px; }}"
    f"QPushButton#ghostSmall:hover {{ background: {theme.CHIP_OFF_BG}; }}"
    f"QPushButton#ghostSmall:pressed {{ background: {_GHOST_PRESSED}; }}"
    f"QPushButton#ghostSmall:disabled {{ color: {theme.TEXT_MUTED}; }}"
    f"QPushButton#primaryAction {{ border: 1px solid {theme.ACCENT};"
    f" background: {theme.ACCENT}; border-radius: 6px; padding: 3px 14px;"
    " color: #FFFFFF; font-size: 12px; }"
    f"QPushButton#primaryAction:hover {{ border-color: {_ACCENT_DARK};"
    f" background: {_ACCENT_DARK}; }}"
    "QPushButton#moreAction { border: none; background: transparent;"
    f" color: {theme.ACCENT}; font-size: 11px; text-align: left;"
    " padding: 2px 4px; }"
    "QPushButton#groupAction { border: none; background: transparent;"
    f" color: {theme.ACCENT}; font-size: 11px; text-align: left;"
    " padding: 2px 3px; }"
    f"QPushButton#groupAction:hover {{ background: {theme.CHIP_OFF_BG};"
    " border-radius: 4px; }"
    f"QPushButton#groupAction:pressed {{ background: {_GHOST_PRESSED}; }}"
    # 组级动作成对（「全选 / 反选」互斥），贴成一个视觉组：
    # 左按钮只圆左侧、右按钮只圆右侧，悬停时两块底色连成一个整块。
    "QPushButton#groupActionLead { border: none; background: transparent;"
    f" color: {theme.ACCENT}; font-size: 11px; text-align: left;"
    " padding: 2px 3px 2px 5px;"
    " border-top-left-radius: 4px; border-bottom-left-radius: 4px; }"
    "QPushButton#groupActionLead:hover { background: "
    f"{theme.CHIP_OFF_BG}; }}"
    f"QPushButton#groupActionLead:pressed {{ background: {_GHOST_PRESSED}; }}"
    "QPushButton#groupActionTail { border: none; background: transparent;"
    f" color: {theme.ACCENT}; font-size: 11px; text-align: left;"
    " padding: 2px 5px 2px 3px;"
    " border-top-right-radius: 4px; border-bottom-right-radius: 4px; }"
    "QPushButton#groupActionTail:hover { background: "
    f"{theme.CHIP_OFF_BG}; }}"
    f"QPushButton#groupActionTail:pressed {{ background: {_GHOST_PRESSED}; }}"
)

#: 浮层内滚动条：细条圆角灰 thumb、透明轨道、无箭头按钮。
#: 无框的 Qt::Popup 里原生滚动条会退化成「1px 黑框 + 两端小钩」
#: （轨道/thumb 都是白色，只剩描边），看起来像一条奇怪的框线；
#: 且内容右缘紧贴滚动条。自绘后风格与图例滚动条一致，右缘留白另在
#: 列表 body 的右内边距里给出。
_SCROLLBAR_QSS = (
    "QScrollBar:vertical { background: transparent; width: 12px;"
    " margin: 0; }"
    "QScrollBar::handle:vertical { background: #C9CFD8; min-height: 24px;"
    " border-radius: 3px; margin: 2px; }"
    "QScrollBar::handle:vertical:hover { background: #AEB6C0; }"
    "QScrollBar:horizontal { background: transparent; height: 12px;"
    " margin: 0; }"
    "QScrollBar::handle:horizontal { background: #C9CFD8; min-width: 24px;"
    " border-radius: 3px; margin: 2px; }"
    "QScrollBar::handle:horizontal:hover { background: #AEB6C0; }"
    "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {"
    " height: 0; }"
    "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {"
    " width: 0; }"
    "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical,"
    "QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {"
    " background: transparent; }"
)


def _norm(value) -> str:
    return str(value or "").strip()


def source_counts(source_index: dict | None) -> dict[str, Counter]:
    counts = {key: Counter() for key in DIMENSION_KEYS}
    for info in (source_index or {}).values():
        if not isinstance(info, dict):
            info = {}
        for key in DIMENSION_KEYS:
            counts[key][_norm(info.get(key))] += 1
    return counts


def available_values(counts: dict[str, Counter]) -> dict[str, set[str]]:
    """可展示的真实值（不含空来源）。"""
    return {
        key: {value for value in counts.get(key, {}) if value}
        for key in DIMENSION_KEYS
    }


def _has_real_values(counts, key: str) -> bool:
    """维度是否存在非空来源值（与 reconcile 的 real_values 同口径）。"""
    return any(value for value in counts.get(key, {}))


@dataclass
class SourceFilterState:
    """来源筛选状态；可跨 reload 复用，值不存在时由 reconcile 复位。"""

    enabled: dict[str, bool] = field(
        default_factory=lambda: {key: False for key in DIMENSION_KEYS}
    )
    excluded: dict[str, set[str]] = field(
        default_factory=lambda: {key: set() for key in DIMENSION_KEYS}
    )

    def reset(self) -> None:
        for key in DIMENSION_KEYS:
            self.enabled[key] = False
            self.excluded[key].clear()

    def set_enabled(self, key: str, value: bool) -> None:
        self.enabled[key] = bool(value)

    def toggle_value(
        self, key: str, value: str, included: bool, *, auto_enable: bool = True
    ) -> None:
        """值勾选变化；默认未启用时自动启用（需求 S1）。

        UI 传 ``auto_enable=False``：暂停时点子项只改勾选，开关是唯一
        启停入口。暂停期间该维度的排除**不参与筛选**（``allows`` 跳过
        未启用维度），此时排除项只是「待排除」，UI 侧据此不画删除线。
        """
        if auto_enable:
            self.enabled[key] = True
        if included:
            self.excluded[key].discard(value)
        else:
            self.excluded[key].add(value)

    def has_active(self) -> bool:
        """有实际排除项才算激活（启用但全选不改变结果，不显示徽章）。"""
        return any(
            self.enabled.get(key) and self.excluded.get(key)
            for key in DIMENSION_KEYS
        )

    def allows(self, info: dict | None) -> bool:
        info = info if isinstance(info, dict) else {}
        for key in DIMENSION_KEYS:
            if not self.enabled.get(key):
                continue
            excluded = self.excluded.get(key)
            if excluded and _norm(info.get(key)) in excluded:
                return False
        return True

    def select_all(self, counts: dict[str, Counter]) -> None:
        for key in DIMENSION_KEYS:
            if not _has_real_values(counts, key):
                continue
            self.enabled[key] = True
            self.excluded[key].clear()

    def invert(self, counts: dict[str, Counter]) -> None:
        for key in DIMENSION_KEYS:
            if not _has_real_values(counts, key):
                continue
            present = set(counts.get(key, {}))
            self.enabled[key] = True
            self.excluded[key] = present - self.excluded[key]

    def select_none(self, counts: dict[str, Counter]) -> None:
        for key in DIMENSION_KEYS:
            if not _has_real_values(counts, key):
                continue
            present = set(counts.get(key, {}))
            self.enabled[key] = True
            # 空来源（""）也要排除：全不选 = 结果为空
            self.excluded[key] = set(present) | {""}

    def select_all_in(self, key: str) -> None:
        """单个维度全选：该维度全部来源恢复为「保留」。

        与逐项勾选同口径：**不**自动启用该维度。维度仍处于暂停态时，
        清除的是「待排除」项，结果同样不参与筛选 —— 启用与否只由组头开关
        决定（保持「开关是唯一启停入口」这条不变量）。
        """
        self.excluded[key].clear()

    def invert_in(self, key: str, present: set[str]) -> None:
        """单个维度反选：该维度内「保留 ↔ 排除」互换。

        present 是该维度在当前数据里的全部来源值（含空来源），动作作用于
        **整组**而非搜索命中的子集。与逐项勾选同口径：**不**自动启用该维度。

        present 为空（该维度当前没有来源值）时是 no-op：否则差集运算会把
        已有排除项静默清空。
        """
        present = set(present)
        if not present:
            return
        self.excluded[key] = present - self.excluded[key]

    def reconcile(self, counts: dict[str, Counter]) -> list[str]:
        """新数据对账：维度无值则停用；有值但旧选择不存在则恢复全选。

        Returns:
            在新数据中不存在、已被恢复的旧值列表（供状态栏提示）。
        """
        removed: list[str] = []
        for key in DIMENSION_KEYS:
            present = set(counts.get(key, {}))
            real_values = {value for value in present if value}
            if not real_values:
                removed.extend(sorted(self.excluded[key] - present))
                self.enabled[key] = False
                self.excluded[key].clear()
                continue
            missing = self.excluded[key] - present
            if missing:
                removed.extend(sorted(missing))
                # 需求 S1：值不存在 → 该维度恢复为「全部」，而不是只删单值
                self.excluded[key].clear()
        return removed


class _Switch(QAbstractButton):
    """维度启用开关：30×17 胶囊自绘。

    用开关而不是复选框表达「是否参与筛选」，与行内「保留 / 排除」勾选
    彻底分离，避免父级复选框被误读成全选。
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setFixedSize(30, 17)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        radius = (self.height() - 1) / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(
            QColor(theme.ACCENT if self.isChecked() else _SWITCH_OFF)
        )
        painter.drawRoundedRect(
            QRectF(0.5, 0.5, self.width() - 1, self.height() - 1),
            radius,
            radius,
        )
        knob_d = self.height() - 4
        left = self.width() - 2 - knob_d if self.isChecked() else 2
        knob = QRectF(left, 2, knob_d, knob_d)
        painter.setBrush(QColor(16, 24, 40, 46))
        painter.drawEllipse(knob.translated(0, 0.6))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(knob)
        painter.end()


class _ElidedLabel(QLabel):
    """单行省略标签：空间不足时以省略号收尾，全文放进 tooltip。

    组头的摘要（「未启用 · 保留 14 / 14（14 项待排除）」）在浮层最小宽度
    下可能比可用空间长。原生 QLabel 不会省略，只会把后面的组级动作按钮
    挤出浮层右缘（按钮不可见 = 功能不可达）。这里自绘省略文本：摘要
    让位，按钮恒可见，全文可悬停查看。
    """

    def setText(self, text: str) -> None:  # noqa: N802 - Qt 命名
        self._full_text = text
        self.setToolTip(text)
        super().setText(text)

    def fullText(self) -> str:  # noqa: N802 - Qt 命名
        return getattr(self, "_full_text", super().text())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        """不因文本宽度撑大：横向压缩交给省略处理。"""
        hint = super().minimumSizeHint()
        return QSize(0, hint.height())

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
            painter.setFont(self.font())
            metrics = painter.fontMetrics()
            elided = metrics.elidedText(
                self.fullText(),
                Qt.TextElideMode.ElideRight,
                max(0, self.contentsRect().width()),
            )
            painter.drawText(
                self.contentsRect(),
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                elided,
            )
        finally:
            painter.end()


class _ClickableLabel(QLabel):
    """可点击标签：组名点击等价于切换启用开关（与原 QCheckBox 标签一致）。"""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class _ValueCheckBox(QCheckBox):
    """值行勾选框：指示器自绘（1px 描边圆角方框 + 白勾），不用原生指示器。

    原生指示器在 macOS 2x 上边框只有 1 物理像素、颜色极浅，左缘看起来
    发虚甚至像被裁掉；Windows 的 3D 凹凸边也会把左右画成一深一浅。
    这里与 RibbonButton 同口径自绘：14px 圆角方框、品牌蓝勾选底，
    跨平台一致。文字颜色与删除线仍由每行 QSS 写入 palette/font，
    本类只接管指示器与文本绘制。
    """

    INDICATOR_SIZE = 14.0
    INDICATOR_GAP = 6.0
    _RADIUS = 3.0

    def __init__(self, text: str, parent=None) -> None:
        super().__init__(text, parent)
        self._focus_visible = False

    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        """焦点环只在键盘来源时出现（与 RibbonButton 同口径）。"""

        super().focusInEvent(event)
        self._focus_visible = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason,
        )
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._focus_visible = False
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            contents = self.contentsRect()
            size = self.INDICATOR_SIZE
            x = contents.left() + 0.5
            y = contents.top() + (contents.height() - size) / 2.0 + 0.5
            box = QRectF(x, y, size, size)

            if self._focus_visible:
                painter.setPen(QPen(QColor(theme.ACCENT), 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    box.adjusted(-2.5, -2.5, 2.5, 2.5),
                    self._RADIUS + 2,
                    self._RADIUS + 2,
                )

            checked = self.isChecked()
            painter.setPen(
                QPen(QColor(theme.ACCENT if checked else theme.TEXT_MUTED), 1.0)
            )
            painter.setBrush(
                QColor(theme.ACCENT) if checked else QColor(theme.BG)
            )
            painter.drawRoundedRect(box, self._RADIUS, self._RADIUS)

            if checked:
                pen = QPen(QColor("#FFFFFF"), 1.7)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                path = QPainterPath()
                path.moveTo(box.left() + size * 0.28, box.top() + size * 0.54)
                path.lineTo(box.left() + size * 0.44, box.top() + size * 0.72)
                path.lineTo(box.left() + size * 0.74, box.top() + size * 0.32)
                painter.drawPath(path)

            painter.setFont(self.font())
            painter.setPen(
                self.palette().color(QPalette.ColorRole.WindowText)
            )
            text_rect = QRectF(
                box.right() + self.INDICATOR_GAP,
                contents.top(),
                contents.width() - size - self.INDICATOR_GAP,
                contents.height(),
            )
            painter.drawText(
                text_rect,
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                self.text(),
            )
        finally:
            painter.end()


class _Section(QWidget):
    """单维度：启用开关 + 折叠 + 值勾选列表。"""

    #: 行区内容变化（显示全部 / 折叠切换）后通知外部重新按内容定高
    expanded = Signal()

    def __init__(
        self,
        key: str,
        label: str,
        state: SourceFilterState,
        on_change,
    ):
        super().__init__()
        self.key = key
        self._state = state
        self._on_change = on_change
        self._counts: Counter = Counter()
        self._search = ""
        self._limit = TOP_VALUES
        self._value_checks: list[QCheckBox] = []
        self.setObjectName("sourceFilterSection")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.collapse_btn = QToolButton(self)
        self.collapse_btn.setText("▾")
        self.collapse_btn.setCheckable(True)
        self.collapse_btn.setChecked(True)
        self.collapse_btn.setAutoRaise(True)
        self.collapse_btn.setFixedSize(16, 16)
        self.collapse_btn.setToolTip("展开 / 折叠")
        header.addWidget(self.collapse_btn)
        self.enable_switch = _Switch(self)
        self.enable_switch.setToolTip("启用 / 暂停该维度的来源筛选")
        self.enable_switch.setAccessibleName(f"启用筛选：{label}")
        header.addWidget(self.enable_switch)
        self.title_label = _ClickableLabel(label, self)
        self.title_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.title_label.setToolTip("启用 / 暂停该维度的来源筛选")
        header.addWidget(self.title_label)
        self.summary = _ElidedLabel("未启用", self)
        self.summary.setStyleSheet(f"color: {theme.TEXT_SECONDARY}; font-size: 11px;")
        self.summary.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        header.addWidget(self.summary, 1)
        # 组级批量动作：对标参考工具的 Select All / Invert Selection。
        # 用文字链接而非图标 —— 含义直白、无障碍标签免费，且与已有的
        # 「显示全部 N 项」同族。放在组头行内右侧（紧跟摘要）既省垂直空间，
        # 又填掉组头右侧原本的空档。
        #
        # 两个动作互斥成对（「全选」与「反选」），故嵌进零间距子容器贴成
        # 一个视觉组：默认 6px 布局间距 + 双方各 4px 内边距会让两段文字
        # 隔开 15px，看着像两个不相干的入口。贴合成组后文字间距 8px，
        # 悬停时两块底色经互补圆角连成一整块。
        self._action_row = QWidget(self)
        self._action_row.setObjectName("groupActionRow")
        action_layout = QHBoxLayout(self._action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)
        action_layout.setSpacing(0)
        self.select_all_btn = QPushButton("全选", self._action_row)
        self.select_all_btn.setObjectName("groupActionLead")
        self.select_all_btn.setFlat(True)
        self.select_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.select_all_btn.clicked.connect(self._on_select_all)
        action_layout.addWidget(self.select_all_btn, 0)
        self.invert_btn = QPushButton("反选", self._action_row)
        self.invert_btn.setObjectName("groupActionTail")
        self.invert_btn.setFlat(True)
        self.invert_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.invert_btn.clicked.connect(self._on_invert)
        action_layout.addWidget(self.invert_btn, 0)
        header.addWidget(self._action_row, 0)
        layout.addLayout(header)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(18, 0, 0, 0)
        self.body_layout.setSpacing(2)
        layout.addWidget(self.body)

        self.collapse_btn.toggled.connect(self.body.setVisible)
        # 折叠/展开改变分区高度，同样需要重新按内容定高
        self.collapse_btn.toggled.connect(lambda _checked: self.expanded.emit())
        self.enable_switch.toggled.connect(self._on_enable_toggled)
        self.title_label.clicked.connect(self.enable_switch.toggle)

    # -- 外部接口 -----------------------------------------------------
    def set_values(self, counts: Counter, search: str) -> None:
        self._counts = Counter(counts or {})
        self._search = (search or "").strip().lower()
        self._rebuild_body()
        self.sync()

    def sync(self) -> None:
        """按状态刷新开关 / 摘要 / 行勾选样式与暂停降透明（不重建控件）。"""
        paused = not self._state.enabled.get(self.key)
        with QSignalBlocker(self.enable_switch):
            self.enable_switch.setChecked(not paused)
        self._sync_summary()
        excluded = self._state.excluded.get(self.key, set())
        for value, check in getattr(self, "_value_map", []):
            included = value not in excluded
            with QSignalBlocker(check):
                check.setChecked(included)
            # 勾选态：未勾选 = 次要色 + 删除线（不靠勾形单独承载）。
            # 删除线只在**排除真的生效**时画：维度暂停时排除不参与筛选，
            # 画删除线等于宣称「已排除」，而实际一项都没排除。
            if included:
                style = f"QCheckBox {{ color: {theme.TEXT_PRIMARY}; }}"
            elif paused:
                # 待排除：只降次要色，不画删除线
                style = f"QCheckBox {{ color: {theme.TEXT_SECONDARY}; }}"
            else:
                style = (
                    f"QCheckBox {{ color: {theme.TEXT_SECONDARY};"
                    " text-decoration: line-through; }"
                )
            if check.styleSheet() != style:
                check.setStyleSheet(style)
            label = "（无来源）" if not value else value
            tip = label
            if not included and paused:
                tip = f"{label}（该维度未启用：此项排除暂不生效）"
            if check.toolTip() != tip:
                check.setToolTip(tip)
        # 暂停 = 整组变暗（勾选保留但未参与筛选）；此时再点值不唤醒维度
        if paused:
            effect = self.body.graphicsEffect()
            if not isinstance(effect, QGraphicsOpacityEffect):
                effect = QGraphicsOpacityEffect(self.body)
                effect.setOpacity(_PAUSED_OPACITY)
                self.body.setGraphicsEffect(effect)
        elif self.body.graphicsEffect() is not None:
            self.body.setGraphicsEffect(None)
        self.title_label.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY if paused else theme.TEXT_PRIMARY};"
            " font-size: 12px;"
        )
        self._sync_action_tooltips()

    def has_real_values(self) -> bool:
        """该维度是否存在非空来源值（空来源不算可筛选项）。"""
        return any(value for value in self._counts)

    def has_matching_values(self) -> bool:
        """当前搜索词下是否有值命中（含「无来源」标签）。"""
        return any(self._matches(value) for value in self._counts)

    def value_rows(self) -> list[QCheckBox]:
        return list(self._value_checks)

    def value_check(self, value: str) -> QCheckBox | None:
        for item_value, check in getattr(self, "_value_map", []):
            if item_value == value:
                return check
        return None

    # -- 内部 ---------------------------------------------------------
    def _on_enable_toggled(self, checked: bool) -> None:
        self._state.set_enabled(self.key, checked)
        self.sync()
        self._on_change()

    def _on_value_toggled(self, value: str, checked: bool) -> None:
        self._state.toggle_value(
            self.key, value, checked, auto_enable=False
        )
        self.sync()
        self._on_change()

    def _on_select_all(self) -> None:
        """组级全选：全部来源恢复为「保留」（不改变维度启用状态）。"""
        if not self.has_real_values():
            return
        self._state.select_all_in(self.key)
        self._after_batch()

    def _on_invert(self) -> None:
        """组级反选：保留 ↔ 排除互换（不改变维度启用状态）。"""
        if not self.has_real_values():
            return
        self._state.invert_in(self.key, set(self._counts))
        self._after_batch()

    def _after_batch(self) -> None:
        """批量动作后重建行区并回传变更。

        必须重建而不是只 sync()：反选会把**未加载**的值也翻成「排除」，
        这些值需要出现在行区里（受 MAX_EXTRA_EXCLUDED_ROWS 上限约束），
        只同步勾选态会让它们在界面上凭空消失。
        """
        self._rebuild_body()
        self.sync()
        self.expanded.emit()
        self._on_change()

    def _sync_action_tooltips(self) -> None:
        """组级动作的提示：写清作用范围是「整组」而非搜索子集。"""
        total = len([value for value in self._counts if value])
        self.select_all_btn.setToolTip(
            f"全选：本组全部 {total} 个来源恢复为保留"
            "（按整组生效，不受搜索影响）"
        )
        tip = (
            f"反选：本组 {total} 个来源的保留状态互换"
            "（按整组生效，不受搜索影响）"
        )
        if not self._state.enabled.get(self.key):
            tip += "；该维度当前未启用，结果暂不参与筛选"
        self.invert_btn.setToolTip(tip)

    def _sync_summary(self) -> None:
        present = set(self._counts)
        real = {value for value in present if value}
        if not real:
            self.summary.setText("无可用值")
            return
        excluded = self._state.excluded.get(self.key, set())
        if not self._state.enabled.get(self.key):
            # 未启用 = 该维度不参与筛选（allows 跳过未启用维度）→ 实际一项都
            # 没被排除，如实报「全部保留」；用户已勾掉的子项只是**待排除**，
            # 启用该维度后才生效，必须在摘要里写明，否则用户会以为已经排除。
            pending = len(present & excluded)
            text = f"未启用 · 保留 {len(present)} / {len(present)}"
            if pending:
                text += f"（{pending} 项待排除）"
            self.summary.setText(text)
            return
        included = len(present - excluded)
        if included == 0:
            text = "已全部排除"
        else:
            text = f"保留 {included} / {len(present)}"
        self.summary.setText(text)

    def _filtered_values(self) -> list[tuple[str, int]]:
        values = [
            (value, count)
            for value, count in self._counts.items()
            if self._matches(value)
        ]
        # 稳定排序（仅按出现次数）：取消勾选时行不跳位；已排除值由
        # _rebuild_body 补进已加载行，保证仍可回勾。
        values.sort(key=lambda item: (-item[1], item[0]))
        return values

    def _matches(self, value: str) -> bool:
        if not self._search:
            return True
        label = "无来源" if not value else value
        return self._search in str(label).lower()

    def _clear_body(self) -> None:
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._value_checks = []
        self._value_map: list[tuple[str, QCheckBox]] = []

    def _add_body_widget(self, widget: QWidget) -> None:
        """加入行区并立即显示。

        新建控件默认 hidden，布局会按空项计；不先 show 的话，
        SourceFilterPopup._fit_to_content 同帧量到的高度偏小
        （展开 / 搜索会把浮层量矮）。
        """
        self.body_layout.addWidget(widget)
        widget.show()

    def _rebuild_body(self) -> None:
        self._clear_body()
        filtered = self._filtered_values()
        if not filtered:
            hint = QLabel(
                "没有匹配的来源" if self._search else "无可用值", self.body
            )
            hint.setStyleSheet(
                f"color: {theme.TEXT_SECONDARY}; font-size: 11px;"
            )
            self._add_body_widget(hint)
            return
        limit = (
            len(filtered)
            if self._search
            else min(len(filtered), self._limit)
        )
        excluded = self._state.excluded.get(self.key, set())
        shown = filtered[:limit]
        hidden_excluded = 0
        if not self._search:
            # 稳定排序下已排除值不再置顶：把它们补进已加载行，保证可回勾。
            # 反选等批量动作会把整组一次性翻成「排除」，不设限就会创建上千
            # 个控件，故按 MAX_EXTRA_EXCLUDED_ROWS 截断；被截断的部分用
            # 提示行明说，不能静默吞行（否则用户以为排除项凭空消失）。
            loaded = {value for value, _count in shown}
            backfill = [
                item
                for item in filtered[limit:]
                if item[0] in excluded and item[0] not in loaded
            ]
            hidden_excluded = max(0, len(backfill) - MAX_EXTRA_EXCLUDED_ROWS)
            shown = shown + backfill[:MAX_EXTRA_EXCLUDED_ROWS]
        for value, count in shown:
            label = "（无来源）" if not value else value
            # 行 = 勾选框（占满）+ 右侧计数；整行 hover 浅底，热区不只字面
            row = QWidget(self.body)
            row.setObjectName("sourceRow")
            row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(4, 1, 4, 1)
            row_layout.setSpacing(6)
            check = _ValueCheckBox(label, row)
            check.setToolTip(label)
            check.setChecked(value not in excluded)
            check.toggled.connect(
                lambda checked, v=value: self._on_value_toggled(v, checked)
            )
            count_label = QLabel(str(count), row)
            count_label.setObjectName("sourceCount")
            row_layout.addWidget(check, 1)
            row_layout.addWidget(count_label, 0)
            self._add_body_widget(row)
            self._value_checks.append(check)
            self._value_map.append((value, check))
        if hidden_excluded:
            # 被上限截断的已排除值：明说还有多少项没露出来
            hint = QLabel(
                f"另有 {hidden_excluded} 项已排除，点「显示全部」查看",
                self.body,
            )
            hint.setStyleSheet(
                f"color: {theme.TEXT_SECONDARY}; font-size: 11px;"
            )
            self._add_body_widget(hint)
        if not self._search and len(filtered) > limit:
            more = QPushButton(
                f"显示全部 {len(filtered)} 项", self.body
            )
            more.setObjectName("moreAction")
            more.setFlat(True)
            more.setCursor(Qt.CursorShape.PointingHandCursor)
            more.clicked.connect(self._show_all)
            self._add_body_widget(more)

    def _show_all(self) -> None:
        self._limit = max(self._limit, len(self._counts))
        self._rebuild_body()
        self.sync()
        self.expanded.emit()


class SourceFilterPopup(QFrame):
    """来源筛选浮层；外部只需 ``refresh(source_index)`` + ``show_below``。

    壳走 QSS（不透明直角 + 1px 描边），与页签目录浮层一致；不画投影：
    旧的自绘投影在浅底色上形成一圈深灰环，会被误读为「黑色边框」。
    浮层尺寸完全由内容决定（上限 0.6 屏高，超出滚动），
    不提供拖拽调整大小。
    """

    filter_changed = Signal()

    def __init__(self, state: SourceFilterState, parent=None):
        super().__init__(parent)
        self._state = state
        self._source_index: dict = {}
        self._counts: dict[str, Counter] = {
            key: Counter() for key in DIMENSION_KEYS
        }
        self._has_any_source = False
        self.setObjectName("sourceFilterPopup")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(6)

        title = QLabel("筛选", self)
        title.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
        )
        layout.addWidget(title)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("搜索设备 / ECU / 报文…")
        self.search_input.textChanged.connect(self._on_search)
        layout.addWidget(self.search_input)

        self.search_hint = QLabel("", self)
        self.search_hint.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY}; font-size: 11px;"
        )
        self.search_hint.setVisible(False)
        layout.addWidget(self.search_hint)

        self._empty_hint = QLabel(
            "当前数据没有来源信息（CSV / Excel）", self
        )
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY}; font-size: 11px;"
        )
        self._empty_hint.setVisible(False)
        layout.addWidget(self._empty_hint)

        self._sections: list[_Section] = []
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        body_layout = QVBoxLayout(body)
        # 右缘留 8px：计数值/摘要不贴滚动条（4px 行内边距 + 8px 留白）。
        body_layout.setContentsMargins(0, 0, 8, 0)
        body_layout.setSpacing(2)
        for key, label in DIMENSIONS:
            section = _Section(key, label, state, self._emit_changed)
            section.expanded.connect(self._fit_to_content)
            self._sections.append(section)
            body_layout.addWidget(section)
        body_layout.addStretch(1)
        scroll.setWidget(body)
        self._scroll = scroll
        layout.addWidget(scroll, 1)

        # 工具条（搜索框下方）：唯一批量操作「清除筛选」+ 主色「完成」。
        # objectName 必须先于 setStyleSheet 设置：id 选择器不会因改名重新 polish。
        toolbar = QHBoxLayout()
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        self._clear_btn = QPushButton("清除筛选", self)
        self._clear_btn.setObjectName("ghostSmall")
        self._clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clear_btn.clicked.connect(self._clear_filter)
        toolbar.addWidget(self._clear_btn)
        toolbar.addStretch(1)
        done = QPushButton("完成", self)
        done.setObjectName("primaryAction")
        done.setCursor(Qt.CursorShape.PointingHandCursor)
        done.clicked.connect(self.close)
        toolbar.addWidget(done)
        layout.insertLayout(layout.indexOf(self.search_input) + 1, toolbar)

        # 底部实时结果计数：任何勾选/开关变化立即反映筛选后果
        self._result_label = QLabel("", self)
        self._result_label.setStyleSheet(
            f"color: {theme.TEXT_SECONDARY}; font-size: 11px;"
        )
        self._result_label.setVisible(False)
        layout.addWidget(self._result_label)

        self.setStyleSheet(
            _PANEL_QSS + _SCROLLBAR_QSS + theme.transparent_scroll_style()
        )
        self.setMinimumHeight(160)
        self.setMinimumWidth(max(300, self.layout().minimumSize().width()))

    # -- 外部接口 -----------------------------------------------------
    def refresh(self, source_index: dict | None) -> None:
        self._source_index = source_index or {}
        self._counts = source_counts(self._source_index)
        self._state.reconcile(self._counts)
        self._has_any_source = any(
            real for real in available_values(self._counts).values()
        )
        self._empty_hint.setVisible(not self._has_any_source)
        self._scroll.setVisible(self._has_any_source)
        search = self.search_input.text()
        for section in self._sections:
            section.set_values(self._counts[section.key], search)
        self._apply_visibility(search)
        if self._has_any_source:
            self._update_search_hint(search)
        else:
            # 空数据由 _empty_hint 单独承载，避免与搜索提示双显
            self.search_hint.setText("")
            self.search_hint.setVisible(False)
        # 先刷新计数行显隐，再按内容定高（页脚显隐改变 chrome 高度）
        self._sync_clear_state()
        self._update_result_label()
        self._fit_to_content()

    def _invalidate_layouts(self) -> None:
        """测量前把整条布局链置脏并强制激活。

        分区重建行之后，各级父布局的缓存尺寸不会同步刷新（实测分区报 127/103
        而父布局仍报 68、分区自身在激活前只算到标题行），必须显式失效 + 激活。
        """
        layouts = [self.layout(), self._scroll.widget().layout()]
        for section in self._sections:
            layouts.append(section.layout())
            layouts.append(section.body.layout())
        for layout in layouts:
            if layout is None:
                continue
            layout.invalidate()
            layout.activate()

    def _content_height(self) -> int:
        """列表内容高度 = 可见分区高度之和 + 段间距。"""
        self._invalidate_layouts()
        visible = [s for s in self._sections if not s.isHidden()]
        if not visible:
            return 0
        layout = self._scroll.widget().layout()
        spacing = layout.spacing() if layout is not None else 0
        return sum(s.sizeHint().height() for s in visible) + spacing * (
            len(visible) - 1
        )

    def _preferred_size(self, max_h: int) -> tuple[int, int]:
        """按内容算尺寸：高度 = 壳外框 + 列表内容，超出封顶后滚动。

        QScrollArea 的 sizeHint 很小，直接用 popup 的 sizeHint 会得到一个
        远小于内容的高度（内容被裁 + 冒滚动条），所以要把列表内容高度加回来。
        高度下限取「布局自身的最小高度」：``setMinimumHeight(160)`` 比布局
        最小高度还矮，无匹配时会被压到 160，把搜索框从 29px 挤到 18px，
        输入文字上下被裁。
        """
        chrome = self.sizeHint().height() - self._scroll.sizeHint().height()
        floor = max(
            self.minimumHeight(), self.layout().minimumSize().height()
        )
        height = max(
            floor, min(chrome + self._content_height(), max_h)
        )
        width = max(
            380, self.sizeHint().width(), self.layout().minimumSize().width()
        )
        return width, height

    def _fit_to_content(self) -> None:
        """内容变化（搜索 / 显示全部 / 刷新）后重新定高；不可见时不动。"""
        if not self.isVisible():
            return
        max_h = self.maximumHeight()
        if max_h <= 0 or max_h > 100000:
            max_h = 480
        _width, height = self._preferred_size(max_h)
        self.resize(self.width(), height)

    def show_below(self, anchor: QWidget) -> None:
        screen = (
            anchor.screen()
            if hasattr(anchor, "screen")
            else QGuiApplication.primaryScreen()
        )
        available = (
            screen.availableGeometry()
            if screen is not None
            else None
        )
        max_h = (
            int(available.height() * 0.6)
            if available is not None
            else 480
        )
        self.setMaximumHeight(max_h)
        width, height = self._preferred_size(max_h)
        if available is not None:
            width = min(width, available.width() - 20)
            height = min(height, max_h)
        self.resize(width, height)
        pos = anchor.mapToGlobal(QPoint(0, anchor.height() + 2))
        if available is not None:
            if pos.x() + self.width() > available.right():
                pos.setX(max(available.left(), available.right() - self.width()))
            if pos.y() + self.height() > available.bottom():
                top = anchor.mapToGlobal(QPoint(0, 0)).y()
                pos.setY(max(available.top(), top - self.height() - 2))
        self.move(pos)
        self.show()
        self.raise_()
        # Qt::Popup 默认不会成为 key window；不激活的话键盘事件会继续发给
        # 主窗口当前焦点控件（实测：在搜索框打字，字符跑到「变量名关键词」）。
        self.activateWindow()
        self.search_input.setFocus(Qt.FocusReason.PopupFocusReason)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        """Esc 关闭。

        搜索框接管焦点后，Qt 对 Popup 的内置 Esc 处理不再必然生效，
        这里显式兜底，保证浮层始终可键盘退出。
        """
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)

    def sections(self) -> list[_Section]:
        return list(self._sections)

    # -- 内部 ---------------------------------------------------------
    def _emit_changed(self) -> None:
        self._sync_clear_state()
        self._update_result_label()
        self.filter_changed.emit()

    def _sync_clear_state(self) -> None:
        """中性态（全勾选 + 全停用）时「清除筛选」置灰。"""
        state = self._state
        neutral = not any(state.enabled.values()) and not any(
            state.excluded.values()
        )
        self._clear_btn.setEnabled(not neutral)

    def _update_result_label(self) -> None:
        if not self._has_any_source:
            self._result_label.setVisible(False)
            return
        total = len(self._source_index)
        matched = sum(
            1
            for info in self._source_index.values()
            if self._state.allows(info)
        )
        self._result_label.setText(f"筛选后 {matched:,} / {total:,} 个变量")
        self._result_label.setVisible(True)

    def _apply_visibility(self, text: str) -> None:
        """无值 / 无匹配的维度整段隐藏。"""
        search = (text or "").strip()
        for section in self._sections:
            section.setVisible(
                section.has_real_values()
                and (not search or section.has_matching_values())
            )

    def _on_search(self, text: str) -> None:
        for section in self._sections:
            section.set_values(self._counts[section.key], text)
        self._apply_visibility(text)
        self._update_search_hint(text)
        self._fit_to_content()

    def _update_search_hint(self, text: str) -> None:
        text = (text or "").strip()
        if not text or not self._has_any_source:
            self.search_hint.setVisible(False)
            return
        # 隐藏维度不参与搜索：MDF 没有 message 键时，该段计数是 {"": N}，
        # 段被 _apply_visibility 隐藏，但 has_matching_values() 仍会把
        # “无来源”算成命中，导致早退失效、命中数虚增或虚减。
        real_sections = [s for s in self._sections if s.has_real_values()]
        if not any(section.has_matching_values() for section in real_sections):
            self.search_hint.setText("没有匹配的来源")
            self.search_hint.setVisible(True)
            return
        needle = text.lower()
        real_keys = [
            key for key in DIMENSION_KEYS
            if _has_real_values(self._counts, key)
        ]
        matched = 0
        for info in self._source_index.values():
            if not isinstance(info, dict):
                info = {}
            if any(
                needle
                in (
                    "无来源" if not _norm(info.get(key)) else _norm(info.get(key))
                ).lower()
                for key in real_keys
            ):
                matched += 1
        self.search_hint.setText(f"仅保留匹配的 {matched} 项")
        self.search_hint.setVisible(True)

    def _sync_all(self) -> None:
        for section in self._sections:
            section.set_values(
                self._counts[section.key], self.search_input.text()
            )

    def _clear_filter(self) -> None:
        """所有维度（设备 / ECU / 报文）全部保留并停用，回到中性态。"""
        self._state.reset()
        self._sync_all()
        self._emit_changed()
