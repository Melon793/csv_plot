"""R8 匹配确认弹窗（需求 v2.1 §11）。

表格 + 行内可编辑下拉：每行一条曲线，展示裸名 + 来源短标签、状态、
推荐目标与依据。用户可逐条改目标或设为占位；不同模板名争用同一目标时
标红并禁用“确认套用”。界面**不出现内部名**（``_G`` 只作数据键）。

键盘流（§11.7）：↑/↓ 移动候选，Enter 确认，Tab/Shift+Tab 跳到相邻行，
Esc 取消本次修改。输入即过滤：裸名 / ECU / 设备 / 组名，空格分词 AND；
无匹配时按 Enter 提供“强制搜索全部变量”。
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from src.core.curve_proposal import (
    STATUS_CONFLICT,
    STATUS_DEMOTED,
    STATUS_EXACT,
    STATUS_REMAPPED,
    STATUS_UNMATCHED,
    CurveProposal,
    recheck_conflicts,
)
from src.ui.identity_labels import bare_name, display_label

_STATUS_TEXT = {
    STATUS_EXACT: ("匹配", "#ecfdf5", "#0f766e"),
    STATUS_REMAPPED: ("重映射", "#eff6ff", "#1d4ed8"),
    STATUS_UNMATCHED: ("未匹配", "#fef2f2", "#b91c1c"),
    STATUS_DEMOTED: ("降占位", "#fff7ed", "#b45309"),
    STATUS_CONFLICT: ("冲突", "#fff7ed", "#b45309"),
}
_PLACEHOLDER_TEXT = "（未匹配 / 设为占位）"


def _sort_key(proposal: CurveProposal):
    """冲突 → 未匹配 / 降占位 → 低置信度 → 高置信度（§11.7）。"""
    if proposal.status == STATUS_CONFLICT:
        return (0, 0.0)
    if proposal.status in (STATUS_UNMATCHED, STATUS_DEMOTED):
        return (1, 0.0)
    if proposal.status == STATUS_REMAPPED:
        return (2, proposal.confidence)
    return (3, 0.0)


class _TargetCombo(QComboBox):
    """行内下拉：输入过滤候选，Enter 提交，无匹配时可全域搜索。"""

    targetChanged = Signal(str)
    noMatch = Signal(str)

    def __init__(self, entries, current: str, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        for name, label in entries:
            self.addItem(label, name)
        index = self.findData(current)
        self.setCurrentIndex(index if index >= 0 else 0)
        completer = self.completer()
        if completer is not None:
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
            completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        line_edit = self.lineEdit()
        if line_edit is not None:
            line_edit.returnPressed.connect(self._commit_text)
            # V10：Tab / Shift+Tab 先提交当前输入再交给焦点链；Esc 放弃本次输入
            line_edit.installEventFilter(self)
            line_edit.setToolTip(
                "输入裸名 / ECU / 设备 / 组名过滤，空格分词；"
                "无匹配时按 Enter 搜索全部变量"
            )
        self.activated.connect(self._emit_current)

    def _emit_current(self, _index=None):
        self.targetChanged.emit(self.current_target())

    def current_target(self) -> str:
        data = self.currentData()
        return data if isinstance(data, str) else ""

    def _commit_text(self, *, search_all: bool = True):
        text = self.lineEdit().text().strip() if self.lineEdit() else ""
        if not text:
            self.setCurrentIndex(0)
            self._emit_current()
            return
        tokens = [token.lower() for token in text.split() if token]
        matches = [
            index
            for index in range(1, self.count())
            if all(token in self.itemText(index).lower() for token in tokens)
        ]
        if matches:
            self.setCurrentIndex(matches[0])
            self._emit_current()
            return
        # Enter：未命中候选，交给弹窗做全域变量搜索。
        # Tab：只做相邻行流转，不弹全局搜索，避免连续编辑被打断。
        if search_all:
            self.noMatch.emit(text)

    def eventFilter(self, obj, event):
        """V10 键盘流：Tab/Shift+Tab 提交并流转，Esc 放弃当前输入。"""
        if obj is self.lineEdit() and event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
                self._commit_text(search_all=False)
                return False  # 交回 QDialog 焦点链
            if key == Qt.Key.Key_Escape:
                self.reset_display()
                return True
        return super().eventFilter(obj, event)

    def reset_display(self):
        self.setEditText(self.itemText(self.currentIndex()))

    def set_target(self, name: str) -> bool:
        index = self.findData(name)
        if index < 0:
            return False
        self.setCurrentIndex(index)
        return True

    def add_and_select(self, name: str, label: str):
        index = self.findData(name)
        if index < 0:
            self.addItem(label, name)
            index = self.count() - 1
        self.setCurrentIndex(index)
        self._emit_current()


class IdentityConfirmDialog(QDialog):
    """R8：算法推荐、逐条修改、确认或取消。"""

    def __init__(
        self,
        proposals: list[CurveProposal],
        *,
        template_name: str = "",
        loader=None,
        subtitle: str = "",
        low_match_ratio: float | None = None,
        parent=None,
    ):
        super().__init__(parent)
        raw = list(proposals)
        # 默认排序：冲突 → 未匹配 → 低置信度 → 高置信度。行号对外映射
        # 回原始提案序号，build_resolved_snapshot 仍按原顺序消费。
        order = sorted(range(len(raw)), key=lambda i: _sort_key(raw[i]))
        self._proposals = [raw[index] for index in order]
        self._original_index = order
        self._loader = loader
        self._low_match_ratio = low_match_ratio
        self._combos: list[_TargetCombo] = []
        self._status_labels: list[QLabel] = []
        self._user_set: set[int] = set()
        self._source_index_cache = self._load_source_index()
        self._row_names = self._template_labels()

        title = f"匹配确认 · 模板「{template_name}」" if template_name else "匹配确认"
        self.setWindowTitle(title)
        self.resize(960, 580)
        self._build_ui(subtitle)

    # ---- 构建 -------------------------------------------------------
    def _template_labels(self) -> list[str]:
        bare = [
            bare_name(proposal.template_name, self._loader)
            for proposal in self._proposals
        ]
        counts: dict[str, int] = {}
        for name in bare:
            counts[name] = counts.get(name, 0) + 1
        seen: dict[str, int] = {}
        labels = []
        for name in bare:
            if counts[name] > 1:
                seen[name] = seen.get(name, 0) + 1
                labels.append(f"{name} #{seen[name]}")
            else:
                labels.append(name)
        return labels

    def _load_source_index(self) -> dict:
        get_index = getattr(self._loader, "get_source_index", None)
        if not callable(get_index):
            return {}
        try:
            return get_index()
        except (KeyError, AttributeError):
            return {}

    def _entries_for(self, proposal: CurveProposal):
        entries = [("", _PLACEHOLDER_TEXT)]
        rows: list[tuple[str, float, bool]] = []
        names: set[str] = set()
        for cand in proposal.candidates:
            if cand.name and cand.name not in names:
                names.add(cand.name)
                rows.append((cand.name, cand.score, cand.occupied))
        if proposal.target and proposal.target not in names:
            rows.insert(0, (proposal.target, proposal.confidence, False))
        for name, score, occupied in rows:
            label = display_label(
                self._loader, name, with_badge=True, index=self._source_index_cache
            )
            if name == proposal.target:
                label = "★ " + label
            if score > 0:
                label += f"  {score:.2f}"
            if occupied:
                label += "（已被占用）"
            entries.append((name, label))
        return entries

    def _build_ui(self, subtitle: str):
        layout = QVBoxLayout(self)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setStyleSheet("color:#64748b; font-size:12px;")
            layout.addWidget(sub)

        self._chips = QLabel()
        self._chips.setStyleSheet("font-size:12px; color:#334155;")
        layout.addWidget(self._chips)

        if self._low_match_ratio is not None:
            warn = QLabel(
                f"当前数据与模板匹配率仅 {self._low_match_ratio:.0%}，"
                "请逐条确认映射后套用"
            )
            warn.setStyleSheet(
                "background:#fef2f2; color:#b91c1c; border:1px solid #fecaca;"
                "border-radius:6px; padding:8px 12px; font-weight:600;"
            )
            warn.setWordWrap(True)
            layout.addWidget(warn)

        controls = QHBoxLayout()
        self._only_pending = QCheckBox("仅显示需处理项")
        self._only_pending.setChecked(True)  # §11.7 默认开启
        self._only_pending.toggled.connect(self._apply_filter)
        controls.addWidget(self._only_pending)
        # C4-3：同一模板组的多条曲线可同组跟随；默认开启，手改后自动
        # 把同组同裸名的兄弟行拉到同一当前组，冲突检查仍由 _refresh 执行。
        self._follow_group = QCheckBox("同组跟随")
        self._follow_group.setChecked(True)
        self._follow_group.setToolTip(
            "修改一条曲线后，同一模板组内裸名相同的曲线跟随到同一当前组"
        )
        controls.addWidget(self._follow_group)
        hint = QLabel("点击“当前数据”可修改；冲突项必须处理")
        hint.setStyleSheet("color:#94a3b8; font-size:11.5px;")
        controls.addWidget(hint)
        controls.addStretch(1)
        layout.addLayout(controls)

        self._table = QTableWidget(len(self._proposals), 4, self)
        self._table.setHorizontalHeaderLabels(
            ["模板曲线", "状态", "当前数据", "依据 / 变化"]
        )
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        header = self._table.horizontalHeader()
        header.setStretchLastSection(True)
        self._table.setColumnWidth(0, 230)
        self._table.setColumnWidth(1, 90)
        self._table.setColumnWidth(2, 320)
        layout.addWidget(self._table, 1)

        for row, proposal in enumerate(self._proposals):
            self._table.setItem(row, 0, QTableWidgetItem(self._row_names[row]))
            status = QLabel()
            self._status_labels.append(status)
            self._table.setCellWidget(row, 1, status)
            combo = _TargetCombo(
                self._entries_for(proposal), proposal.target, self._table
            )
            combo.targetChanged.connect(
                lambda _target, bound=row: self._on_changed(bound)
            )
            combo.noMatch.connect(
                lambda text, bound=row: self._offer_full_search(bound, text)
            )
            self._combos.append(combo)
            self._table.setCellWidget(row, 2, combo)
            basis = proposal.basis
            if proposal.changes:
                basis = f"{basis} · {' / '.join(proposal.changes)}"
            if proposal.confidence:
                basis = f"{basis} · {proposal.confidence:.2f}"
            item = QTableWidgetItem(basis)
            item.setToolTip(basis)
            self._table.setItem(row, 3, item)
            self._table.setRowHeight(row, 34)

        foot = QHBoxLayout()
        self._conflict_hint = QLabel()
        self._conflict_hint.setStyleSheet("color:#b45309; font-size:12px;")
        foot.addWidget(self._conflict_hint)
        foot.addStretch(1)
        accept_confident = QPushButton("接受 ≥ 0.8 推荐")
        accept_confident.clicked.connect(self.accept_confident)
        accept_all = QPushButton("全部接受推荐")
        accept_all.clicked.connect(self.accept_all)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        self._confirm = QPushButton("确认套用")
        self._confirm.setDefault(True)
        self._confirm.clicked.connect(self.accept)
        box = QDialogButtonBox()
        box.addButton(accept_confident, QDialogButtonBox.ButtonRole.ResetRole)
        box.addButton(accept_all, QDialogButtonBox.ButtonRole.ResetRole)
        box.addButton(cancel, QDialogButtonBox.ButtonRole.RejectRole)
        box.addButton(self._confirm, QDialogButtonBox.ButtonRole.AcceptRole)
        foot.addWidget(box)
        layout.addLayout(foot)

        self._refresh()
        if self._low_match_ratio is not None:
            cancel.setFocus()
        else:
            self._table.setFocus()

    # ---- 状态 -------------------------------------------------------
    def _row_target(self, row: int) -> str:
        return self._combos[row].current_target()

    def _refresh(self):
        self._chips.setText(self._summary_text())
        assignments = {
            row: self._row_target(row) for row in range(len(self._proposals))
        }
        conflicts = recheck_conflicts(self._proposals, assignments)
        self._conflicts = conflicts
        for row, proposal in enumerate(self._proposals):
            text, bg, fg = self._row_state(row, proposal, conflicts)
            label = self._status_labels[row]
            label.setText(text)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet(
                f"background:{bg}; color:{fg}; border-radius:8px;"
                "font-size:11.5px; font-weight:600; padding:1px 6px;"
            )
        self._confirm.setEnabled(not conflicts)
        if conflicts:
            self._confirm.setToolTip("冲突未解决")
            self._conflict_hint.setText(
                f"{len(conflicts)} 项目标冲突：请改开或设为占位"
            )
        else:
            self._confirm.setToolTip("")
            self._conflict_hint.setText("")
        self._apply_filter()

    def _row_state(self, row: int, proposal: CurveProposal, conflicts: set[int]):
        if row in conflicts:
            return _STATUS_TEXT[STATUS_CONFLICT]
        target = self._row_target(row)
        if not target:
            return ("占位", "#fff7ed", "#b45309")
        if row in self._user_set and target != proposal.target:
            return ("用户指定", "#eff6ff", "#1658db")
        return _STATUS_TEXT.get(proposal.status, ("匹配", "#ecfdf5", "#0f766e"))

    def _summary_text(self) -> str:
        counts = {
            STATUS_EXACT: 0,
            STATUS_REMAPPED: 0,
            STATUS_UNMATCHED: 0,
            STATUS_DEMOTED: 0,
            STATUS_CONFLICT: 0,
        }
        for proposal in self._proposals:
            counts[proposal.status] = counts.get(proposal.status, 0) + 1
        return (
            f"完全匹配 {counts[STATUS_EXACT]}　"
            f"自动重映射 {counts[STATUS_REMAPPED]}　"
            f"未匹配 {counts[STATUS_UNMATCHED]}　"
            f"降占位 {counts[STATUS_DEMOTED]}　"
            f"冲突 {counts[STATUS_CONFLICT]}"
        )

    def _apply_filter(self, *_args):
        only_pending = self._only_pending.isChecked()
        for row, proposal in enumerate(self._proposals):
            self._table.setRowHidden(
                row, only_pending and proposal.status == STATUS_EXACT
            )

    def _source_group_key(self, name: str) -> tuple[str, str, str]:
        info = self._source_index_cache.get(name) or {}
        return (
            str(info.get("device") or ""),
            str(info.get("ecu") or ""),
            str(info.get("group") or ""),
        )

    def _follow_same_group(self, row: int) -> None:
        """C4-3：用户改动一行后，同模板组同裸名兄弟跟随同一当前组。"""
        if not self._follow_group.isChecked():
            return
        proposal = self._proposals[row]
        if not proposal.group_ref:
            return
        target = self._row_target(row)
        if not target:
            return
        group_key = self._source_group_key(target)
        if not any(group_key):
            return
        group_id = (proposal.page_index, proposal.cell_index, proposal.group_ref)
        changed = False
        for other, sibling in enumerate(self._proposals):
            if other == row or other in self._user_set:
                continue
            if (
                sibling.page_index,
                sibling.cell_index,
                sibling.group_ref,
            ) != group_id:
                continue
            bare = bare_name(sibling.template_name, self._loader)
            matches = [
                cand.name
                for cand in sibling.candidates
                if not cand.occupied
                and bare_name(cand.name, self._loader) == bare
                and self._source_group_key(cand.name) == group_key
            ]
            if len(matches) == 1 and self._combos[other].set_target(matches[0]):
                changed = True
        if changed:
            self._refresh()

    def _on_changed(self, row: int):
        target = self._row_target(row)
        if target != self._proposals[row].target:
            self._user_set.add(row)
        else:
            self._user_set.discard(row)
        self._refresh()
        # 用户手改才触发跟随；程序化批量（accept_*）各自有明确语义
        if row in self._user_set:
            self._follow_same_group(row)

    # ---- 全域搜索 ---------------------------------------------------
    def _offer_full_search(self, row: int, text: str):
        """候选无匹配时的兜底：跨全部变量按令牌 AND 搜索（§11.7）。"""
        combo = self._combos[row]
        var_names = getattr(self._loader, "var_names", None) or []
        tokens = [token.lower() for token in text.split() if token]
        matches: list[str] = []
        for name in var_names:
            info = self._source_index_cache.get(name) or {}
            haystack = " ".join(
                [
                    bare_name(name, self._loader),
                    str(info.get("ecu") or ""),
                    str(info.get("device") or ""),
                    str(info.get("group") or ""),
                ]
            ).lower()
            if all(token in haystack for token in tokens):
                matches.append(name)
                if len(matches) >= 50:
                    break
        if not matches:
            combo.reset_display()
            return
        menu = QMenu(self)
        for name in matches:
            label = display_label(
                self._loader, name, with_badge=True,
                index=self._source_index_cache,
            )
            action = menu.addAction(label)
            action.setData(name)
        chosen = self._exec_menu(menu, combo)
        if chosen is None:
            combo.reset_display()
            return
        name = chosen.data()
        label = display_label(
            self._loader, name, with_badge=True, index=self._source_index_cache
        )
        combo.add_and_select(name, f"★ {label}")
        self._on_changed(row)

    def _exec_menu(self, menu: QMenu, combo: _TargetCombo):
        """菜单弹出的可测试接缝（组件测试替换为直接选第一项）。"""
        return menu.exec(combo.mapToGlobal(combo.rect().bottomLeft()))

    # ---- 对外 -------------------------------------------------------
    def assignments(self) -> dict[int, str]:
        """原始提案序号 → 目标名；空串表示降占位。"""
        return {
            self._original_index[row]: self._row_target(row)
            for row in range(len(self._proposals))
        }

    def confirm_enabled(self) -> bool:
        return self._confirm.isEnabled()

    def row_status(self, row: int) -> str:
        return self._status_labels[row].text()

    def row_target(self, row: int) -> str:
        return self._row_target(row)

    def set_row_target(self, row: int, name: str) -> bool:
        if not self._combos[row].set_target(name):
            return False
        self._on_changed(row)
        return True

    def accept_confident(self, threshold: float = 0.8):
        for row, proposal in enumerate(self._proposals):
            if row in self._user_set:
                continue
            if (
                proposal.status != STATUS_EXACT
                and proposal.target
                and proposal.confidence >= threshold
            ):
                self._combos[row].set_target(proposal.target)
        self._refresh()

    def accept_all(self):
        for row, proposal in enumerate(self._proposals):
            if row in self._user_set:
                continue
            self._combos[row].set_target(proposal.target)
        self._refresh()
