"""来源筛选浮层（R5 / S1）。

两个维度（设备 / ECU）独立启用、默认全选；停用只暂停并保留选择。
值列表按变量数倒序，默认只建高频前 12 项，其余点「显示全部」再懒加载，
保证 5950 通道数据源下打开浮层不做全量控件创建。

采集组 / 报文维度已移除：实测组值可达 310 个且语义混杂（CAN 报文 /
采样任务），不适合作为复选框列表；组数据仍保留在 source_index 中，
供 tooltip、底部信息条与身份匹配使用。
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from PySide6.QtCore import QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.core.settings import AppSettings
from src.ui import theme

DIMENSIONS = (
    ("device", "测量设备 / 通道"),
    ("ecu", "源节点 / ECU"),
)
DIMENSION_KEYS = tuple(key for key, _label in DIMENSIONS)
#: 每个维度默认创建的高频值行数。
TOP_VALUES = 12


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

    def toggle_value(self, key: str, value: str, included: bool) -> None:
        """值勾选变化；未启用时自动启用（需求 S1）。"""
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
            if counts.get(key):
                self.enabled[key] = True
                self.excluded[key].clear()

    def invert(self, counts: dict[str, Counter]) -> None:
        for key in DIMENSION_KEYS:
            present = set(counts.get(key, {}))
            if not present:
                continue
            self.enabled[key] = True
            self.excluded[key] = present - self.excluded[key]

    def select_none(self, counts: dict[str, Counter]) -> None:
        for key in DIMENSION_KEYS:
            present = set(counts.get(key, {}))
            if not present:
                continue
            self.enabled[key] = True
            # 空来源（""）也要排除：全不选 = 结果为空
            self.excluded[key] = set(present) | {""}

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


class _Section(QWidget):
    """单维度：启用开关 + 折叠 + 值勾选列表。"""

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
        header.setSpacing(4)
        self.collapse_btn = QToolButton(self)
        self.collapse_btn.setText("▾")
        self.collapse_btn.setCheckable(True)
        self.collapse_btn.setChecked(True)
        self.collapse_btn.setAutoRaise(True)
        self.collapse_btn.setToolTip("展开 / 折叠")
        header.addWidget(self.collapse_btn)
        self.enable_check = QCheckBox(label, self)
        header.addWidget(self.enable_check)
        self.summary = QLabel("未启用", self)
        self.summary.setStyleSheet(f"color: {theme.TEXT_MUTED}; font-size: 11px;")
        header.addWidget(self.summary, 1)
        layout.addLayout(header)

        self.body = QWidget(self)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(18, 0, 0, 0)
        self.body_layout.setSpacing(2)
        layout.addWidget(self.body)

        self.collapse_btn.toggled.connect(self.body.setVisible)
        self.enable_check.toggled.connect(self._on_enable_toggled)

    # -- 外部接口 -----------------------------------------------------
    def set_values(self, counts: Counter, search: str) -> None:
        self._counts = Counter(counts or {})
        self._search = (search or "").strip().lower()
        self._rebuild_body()
        self.sync()

    def sync(self) -> None:
        """按状态刷新启用开关 / 摘要 / 每个值勾选（不重建控件）。"""
        with QSignalBlocker(self.enable_check):
            self.enable_check.setChecked(bool(self._state.enabled.get(self.key)))
        self._sync_summary()
        excluded = self._state.excluded.get(self.key, set())
        for value, check in getattr(self, "_value_map", []):
            with QSignalBlocker(check):
                check.setChecked(value not in excluded)
        paused = not self._state.enabled.get(self.key)
        self.body.setProperty("paused", paused)
        # 停用仅染色，值仍可点击（点击即自动启用，需求 S1）
        color = theme.TEXT_MUTED if paused else theme.TEXT_PRIMARY
        self.body.setStyleSheet(
            f"QCheckBox, QLabel {{ color: {color}; font-size: 12px; }}"
        )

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
        self._state.toggle_value(self.key, value, checked)
        with QSignalBlocker(self.enable_check):
            self.enable_check.setChecked(True)
        self.sync()
        self._on_change()

    def _sync_summary(self) -> None:
        present = set(self._counts)
        real = {value for value in present if value}
        if not real:
            self.summary.setText("无可用值")
            return
        excluded = self._state.excluded.get(self.key, set())
        included = len(present - excluded)
        if not self._state.enabled.get(self.key):
            text = "未启用" if not excluded else f"已停用（保留 {included} 项）"
        elif included == 0:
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
        # 需求：已排除的值始终置顶；其余按出现次数降序
        excluded = self._state.excluded.get(self.key, set())
        values.sort(
            key=lambda item: (
                0 if item[0] in excluded else 1,
                -item[1],
                item[0],
            )
        )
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

    def _rebuild_body(self) -> None:
        self._clear_body()
        filtered = self._filtered_values()
        if not filtered:
            self._value_checks = []
            self._value_map = []
            hint = QLabel(
                "没有匹配的来源" if self._search else "无可用值", self.body
            )
            hint.setStyleSheet(
                f"color: {theme.TEXT_MUTED}; font-size: 11px;"
            )
            self.body_layout.addWidget(hint)
            return
        limit = (
            len(filtered)
            if self._search
            else min(len(filtered), self._limit)
        )
        excluded = self._state.excluded.get(self.key, set())
        for value, count in filtered[:limit]:
            label = "（无来源）" if not value else value
            check = QCheckBox(f"{label}  ({count})", self.body)
            check.setToolTip(label)
            check.setChecked(value not in excluded)
            check.toggled.connect(
                lambda checked, v=value: self._on_value_toggled(v, checked)
            )
            self.body_layout.addWidget(check)
            self._value_checks.append(check)
            self._value_map.append((value, check))
        if not self._search and len(filtered) > limit:
            more = QPushButton(
                f"显示全部 {len(filtered)} 项", self.body
            )
            more.setFlat(True)
            more.setStyleSheet(
                f"color: {theme.ACCENT}; font-size: 11px; text-align: left;"
            )
            more.clicked.connect(self._show_all)
            self.body_layout.addWidget(more)

    def _show_all(self) -> None:
        self._limit = max(self._limit, len(self._counts))
        self._rebuild_body()
        self.sync()


class _Grip(QWidget):
    """右下角自绘拖拽柄，只在真实拖动后发信号。

    macOS + Qt 6.12 下 QSizeGrip 位于 Qt::Popup 窗口时，按下鼠标即
    SIGSEGV（普通窗口正常）；这里手动计算尺寸，不依赖平台实现。
    """

    drag_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.setToolTip("拖动调整大小")
        self._press_global: QPoint | None = None
        self._press_size = None
        self._moved = False

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        pen = QPen(QColor(theme.TEXT_MUTED))
        painter.setPen(pen)
        width, height = self.width(), self.height()
        for offset in (4, 8, 12):
            painter.drawLine(
                width - offset, height - 2, width - 2, height - offset
            )
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._press_global = event.globalPosition().toPoint()
        self._press_size = self.window().size()
        self._moved = False
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._press_global is None:
            super().mouseMoveEvent(event)
            return
        delta = event.globalPosition().toPoint() - self._press_global
        if delta.manhattanLength() >= 2:
            self._moved = True
        window = self.window()
        width = self._press_size.width() + delta.x()
        height = self._press_size.height() + delta.y()
        window.resize(
            min(max(window.minimumWidth(), width), window.maximumWidth()),
            min(max(window.minimumHeight(), height), window.maximumHeight()),
        )
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if (
            event.button() != Qt.MouseButton.LeftButton
            or self._press_global is None
        ):
            super().mouseReleaseEvent(event)
            return
        moved = self._moved
        self._press_global = None
        self._press_size = None
        self._moved = False
        event.accept()
        if moved:
            self.drag_finished.emit()


class SourceFilterPopup(QFrame):
    """来源筛选浮层；外部只需 ``refresh(source_index)`` + ``show_below``。"""

    filter_changed = Signal()

    def __init__(self, state: SourceFilterState, parent=None):
        super().__init__(parent)
        self._state = state
        self._source_index: dict = {}
        self._counts: dict[str, Counter] = {
            key: Counter() for key in DIMENSION_KEYS
        }
        self._has_any_source = False
        self._has_saved_size = False
        self.setObjectName("sourceFilterPopup")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
        )
        self.setStyleSheet(
            f"#sourceFilterPopup {{ background: #FFFFFF; border: 1px solid "
            f"{theme.SEP}; }}"
            f"QLineEdit {{ border: 1px solid {theme.SEP};"
            f" border-radius: {theme.R_FIELD}px;"
            f" padding: 3px 6px; font-size: 12px; }}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        title = QLabel("筛选", self)
        title.setStyleSheet(
            f"color: {theme.TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
        )
        layout.addWidget(title)

        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("搜索设备 / ECU…")
        self.search_input.textChanged.connect(self._on_search)
        layout.addWidget(self.search_input)

        self.search_hint = QLabel("", self)
        self.search_hint.setStyleSheet(
            f"color: {theme.TEXT_MUTED}; font-size: 11px;"
        )
        self.search_hint.setVisible(False)
        layout.addWidget(self.search_hint)

        self._empty_hint = QLabel(
            "当前数据没有来源信息（CSV / Excel / BLF）", self
        )
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setStyleSheet(
            f"color: {theme.TEXT_MUTED}; font-size: 11px;"
        )
        self._empty_hint.setVisible(False)
        layout.addWidget(self._empty_hint)

        self._sections: list[_Section] = []
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(2)
        for key, label in DIMENSIONS:
            section = _Section(key, label, state, self._emit_changed)
            self._sections.append(section)
            body_layout.addWidget(section)
        body_layout.addStretch(1)
        scroll.setWidget(body)
        self._scroll = scroll
        layout.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(6)
        for text, slot in (
            ("全选", self._select_all),
            ("反选", self._invert),
            ("全不选", self._select_none),
            ("重置", self._reset),
        ):
            button = QPushButton(text, self)
            button.clicked.connect(slot)
            footer.addWidget(button)
        footer.addStretch(1)
        done = QPushButton("完成", self)
        done.clicked.connect(self.close)
        footer.addWidget(done)
        self._grip = _Grip(self)
        self._grip.drag_finished.connect(self._on_grip_released)
        footer.addWidget(self._grip)
        layout.addLayout(footer)

        self.setMinimumHeight(240)
        self.setMinimumWidth(max(300, self.layout().minimumSize().width()))
        saved = AppSettings().get_source_filter_popup_size()
        if saved is not None:
            self.resize(
                max(saved[0], self.minimumWidth()),
                max(saved[1], self.minimumHeight()),
            )
            self._has_saved_size = True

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
        if self._has_saved_size:
            width = self.width()
            height = min(self.height(), max_h)
        else:
            hint = self.sizeHint()
            width = max(
                380, hint.width(), self.layout().minimumSize().width()
            )
            height = max(240, min(hint.height(), max_h))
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

    def _on_grip_released(self) -> None:
        width = max(self.minimumWidth(), self.width())
        height = min(
            max(self.minimumHeight(), self.height()), self.maximumHeight()
        )
        AppSettings().set_source_filter_popup_size(width, height)
        self._has_saved_size = True

    def sections(self) -> list[_Section]:
        return list(self._sections)

    # -- 内部 ---------------------------------------------------------
    def _emit_changed(self) -> None:
        self.filter_changed.emit()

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

    def _update_search_hint(self, text: str) -> None:
        text = (text or "").strip()
        if not text or not self._has_any_source:
            self.search_hint.setVisible(False)
            return
        if not any(section.has_matching_values() for section in self._sections):
            self.search_hint.setText("没有匹配的来源")
            self.search_hint.setVisible(True)
            return
        needle = text.lower()
        matched = 0
        for info in self._source_index.values():
            if not isinstance(info, dict):
                info = {}
            if any(
                needle
                in (
                    "无来源" if not _norm(info.get(key)) else _norm(info.get(key))
                ).lower()
                for key in DIMENSION_KEYS
            ):
                matched += 1
        self.search_hint.setText(f"仅保留匹配的 {matched} 项")
        self.search_hint.setVisible(True)

    def _sync_all(self) -> None:
        for section in self._sections:
            section.set_values(
                self._counts[section.key], self.search_input.text()
            )

    def _select_all(self) -> None:
        self._state.select_all(self._counts)
        self._sync_all()
        self._emit_changed()

    def _invert(self) -> None:
        self._state.invert(self._counts)
        self._sync_all()
        self._emit_changed()

    def _select_none(self) -> None:
        self._state.select_none(self._counts)
        self._sync_all()
        self._emit_changed()

    def _reset(self) -> None:
        self._state.reset()
        self._sync_all()
        self._emit_changed()
