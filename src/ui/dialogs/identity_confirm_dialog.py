"""R8 匹配确认弹窗（需求 v2.1 §11）。

表格 + 行内可编辑下拉：每行一条曲线，展示裸名 + 来源短标签、状态、
推荐目标与依据。用户可逐条改目标或设为占位；不同模板名争用同一目标时
标红并禁用“确认套用”。界面**不出现内部名**（``_G`` 只作数据键）。

键盘流（§11.7）：↑/↓ 移动候选，Enter 确认，Tab/Shift+Tab 跳到相邻行，
Esc 取消本次修改。输入即过滤：裸名 / ECU / 设备 / 组名，空格分词 AND；
无匹配时按 Enter 提供“强制搜索全部变量”。
"""

from __future__ import annotations

import time

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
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
from src.ui.identity_labels import bare_name, display_label, source_info

_STATUS_TEXT = {
    STATUS_EXACT: ("匹配", "#ecfdf5", "#0f766e"),
    STATUS_REMAPPED: ("重映射", "#eff6ff", "#1d4ed8"),
    STATUS_UNMATCHED: ("未匹配", "#fef2f2", "#b91c1c"),
    STATUS_DEMOTED: ("降占位", "#fff7ed", "#b45309"),
    STATUS_CONFLICT: ("冲突", "#fff7ed", "#b45309"),
}
_PLACEHOLDER_TEXT = "（未匹配 / 设为占位）"
# C5：单次弹窗内允许的候选点数探测次数上限。探测要真的读盘
# （get_series），候选集很大时必须封顶，否则弹窗会卡住。实测真实
# 文件里每个歧义组最多 4 个兄弟，16 已足够覆盖。
_PROBE_BUDGET = 16
#: 探测的**时间**预算（秒）。单通道实测 4~26 ms，只限次数挡不住
#: 「次数不多但每条都很慢」的情形，用时间兜底才能保证弹窗不被冻结。
_PROBE_TIME_BUDGET = 0.4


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
        else:
            # 未命中候选的过滤串只是未提交输入：Tab/Backtab 离开时回显
            # 当前已选候选（不改 index/Data，也不 emit）。
            self.normalize_uncommitted()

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

    def normalize_uncommitted(self) -> None:
        """丢弃未提交的过滤文本，回显当前已选候选。

        只把显示文本恢复为 ``itemText(currentIndex)``；不改 currentIndex /
        currentData，不 emit targetChanged，不碰对话框的用户指定 / 组跟随
        状态，也不新开全域搜索。
        """
        if self.lineEdit().text() != self.itemText(self.currentIndex()):
            self.reset_display()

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
        # C5：候选点数探测缓存 / 探测预算 / 有效默认目标（按行）
        self._points_cache: dict[str, int] = {}
        self._probe_budget = _PROBE_BUDGET
        self._probe_started = time.perf_counter()
        self._effective_targets: dict[int, str] = {}
        # 同一模板名出现在多个子图时必须拿到**同一目标**（curve_proposal
        # 的「同名模板在多子图复用是正常资产」契约）：裁决按模板名缓存。
        self._redirect_by_template: dict[str, str] = {}
        # 已被别的曲线占用的目标：改指默认时不得撞上，否则立刻变成冲突
        self._claimed_targets = {
            proposal.target for proposal in self._proposals if proposal.target
        }
        self._row_names = self._template_labels()

        title = f"匹配确认 · 模板「{template_name}」" if template_name else "匹配确认"
        self.setWindowTitle(title)
        self.resize(960, 580)
        self._build_ui(subtitle)

    # ---- 构建 -------------------------------------------------------
    def _template_labels(self) -> list[str]:
        bare = [
            bare_name(
                proposal.template_name,
                self._loader,
                identity=proposal.identity,
            )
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

    # ---- C5：候选点数探测与默认目标 ---------------------------------

    def _probe_points(self, name: str) -> int:
        """探测候选通道的**实际数据点数**（C5）。

        `meta.sample_count` 是所在通道组的 cycles，同组兄弟取值相同，
        分不出「有数据」与「预留空组」；加载后的 validity 全是未知。
        只能用 `get_series()` 实际取数。探测是尽力而为：任何异常都按
        0 点处理，绝不能让弹窗开不起来。

        Returns:
            数据点数；-1 表示**未探测**（预算耗尽 / 无可用 loader），
            -2 表示**读取失败**（点数未知，不能当成 0 点）。
        """
        cached = self._points_cache.get(name)
        if cached is not None:
            return cached
        if self._probe_budget <= 0:
            return -1
        if time.perf_counter() - self._probe_started > _PROBE_TIME_BUDGET:
            return -1
        get_series = getattr(self._loader, "get_series", None)
        if not callable(get_series):
            self._points_cache[name] = -1
            return -1
        self._probe_budget -= 1
        try:
            series = get_series(name)
            count = int(len(series)) if series is not None else 0
        except Exception:
            # 读取失败 ≠ 0 点：一次 I/O 异常不能把「有数据」的通道说成空
            # 通道，更不能因此把默认目标改指到别的通道上去。
            count = -2
        self._points_cache[name] = count
        return count

    def _group_of(self, name: str):
        """通道所属的 channel group 序号；取不到时返回 None。"""
        get_meta = getattr(self._loader, "get_metadata", None)
        if not callable(get_meta):
            return None
        try:
            meta = get_meta(name)
        except (KeyError, AttributeError):
            return None
        if meta is None:
            return None
        return getattr(meta, "group_index", None)

    def _candidate_groups(self, candidates) -> tuple[dict, list]:
        """候选按裸名分组；返回 (分组表, 组首次出现顺序)。

        探测与排序只按**裸名**分组：跨组同名兄弟也值得标出点数（用户
        需要看到「这条总线是空的」）。真正的**改指**另有 channel group
        约束（见 `_prepare_candidates`）—— 跨组兄弟分属不同的 master
        时间轴，可读但不可改指（评审 F2）。
        """
        groups: dict[str, list[int]] = {}
        order: list[str] = []
        for idx, cand in enumerate(candidates):
            key = bare_name(cand.name, self._loader)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(idx)
        return groups, order

    def _source_changed(self, old: str, new: str) -> bool:
        """改指前后设备 / ECU 归属是否不同（用于如实披露改指代价）。"""
        old_info = source_info(self._loader, old, self._source_index_cache)
        new_info = source_info(self._loader, new, self._source_index_cache)
        for key in ("device", "ecu"):
            a = str(old_info.get(key) or "").strip()
            b = str(new_info.get(key) or "").strip()
            if a and b and a != b:
                return True
        return False

    def _prepare_candidates(self, proposal: CurveProposal) -> str:
        """C5：标注候选点数、有数据的排前，并给出**默认目标**。

        组内同名兄弟在旧模板里被折叠成一条曲线；C1 之后它们各自独立，
        于是算法可能把这条曲线默认指向其中**零数据**的那条 —— 用户不
        确认就直接点「确认套用」，就会留下一条静默空曲线。

        三条硬约束（缺一不可）：

        1. **status 闸门**：`STATUS_EXACT` 表示模板名与当前显示名恒等、
           且已通过 D9 一致性校验（设备 / ECU / 单位 / 指纹全等），此时
           改指等于推翻身份结论 —— 一律不探测、不改指（评审 F1）。
        2. **组收敛**：只在**同一 channel group** 内的同名兄弟之间改指。
           跨组同名兄弟分属不同 master 时间轴，改指等于换轴（F2）。
        3. **模板名共享**：同一模板名出现在多个子图时必须拿到同一目标
           （`curve_proposal` 的「同名模板在多子图复用是正常资产」
           契约），裁决结果按模板名缓存复用（F3）。

        Returns:
            有效默认目标（未改指时就是 `proposal.target`）。
        """
        target = proposal.target
        if proposal.status == STATUS_EXACT:
            # D9 已校验过身份：不探测、不改指（改指就是推翻身份结论）
            self._redirect_by_template[proposal.template_name] = target
            return target
        candidates = proposal.candidates
        if candidates:
            # 探测与排序逐行做（点数按名字缓存，不会重复读盘），
            # 保证每一行的候选标签都带点数。
            groups, order = self._candidate_groups(candidates)
            # 只有「裸名重复」才有歧义需要消解；其余候选探测无收益
            ambiguous = [key for key in order if len(groups[key]) > 1]
            if ambiguous:
                for key in ambiguous:
                    for idx in groups[key]:
                        candidates[idx].points = self._probe_points(
                            candidates[idx].name
                        )
                # 组内按点数降序（稳定排序：同点数保持原顺序）
                new_order: list[int] = []
                for key in order:
                    idxs = groups[key]
                    if len(idxs) > 1:
                        idxs = sorted(
                            idxs,
                            key=lambda j: -max(int(candidates[j].points), 0),
                        )
                    new_order.extend(idxs)
                proposal.candidates[:] = [candidates[j] for j in new_order]
        cached = self._redirect_by_template.get(proposal.template_name)
        if cached is not None:
            # 同一模板名已裁决过：复用首次结果，多子图拿到同一目标
            return cached
        if not candidates:
            self._redirect_by_template[proposal.template_name] = target
            return target

        # 默认目标：原目标 0 点且**同组**同名兄弟里有数据 -> 改指
        if not target:
            self._redirect_by_template[proposal.template_name] = target
            return target
        points = self._points_cache.get(target)
        if points is None or points != 0:
            self._redirect_by_template[proposal.template_name] = target
            return target
        target_bare = bare_name(target, self._loader)
        target_group = self._group_of(target)
        best = None
        for cand in proposal.candidates:
            if cand.name == target:
                continue
            if bare_name(cand.name, self._loader) != target_bare:
                continue
            if self._group_of(cand.name) != target_group:
                # 跨组兄弟：master 时间轴不同，改指等于换轴，不许改
                continue
            if int(cand.points) <= 0:
                continue
            if cand.name in self._claimed_targets:
                # 别的曲线已经占着这个目标：改指过去会立刻变成冲突，
                # 不如保持原样并让用户自己选（标签里已标出 0 点）。
                continue
            if best is None or int(cand.points) > int(best.points):
                best = cand
        if best is None:
            self._redirect_by_template[proposal.template_name] = target
            return target
        self._claimed_targets.add(best.name)
        self._redirect_by_template[proposal.template_name] = best.name
        return best.name

    def _entries_for(self, proposal: CurveProposal, target: str = ""):
        entries = [("", _PLACEHOLDER_TEXT)]
        rows: list[tuple[str, float, bool]] = []
        names: set[str] = set()
        for cand in proposal.candidates:
            if cand.name and cand.name not in names:
                names.add(cand.name)
                rows.append((cand.name, cand.score, cand.occupied))
        if proposal.target and proposal.target not in names:
            rows.insert(0, (proposal.target, proposal.confidence, False))
            names.add(proposal.target)
        if target and target not in names:
            rows.insert(0, (target, proposal.confidence, False))
            names.add(target)
        for name, score, occupied in rows:
            label = display_label(
                self._loader, name, with_badge=True, index=self._source_index_cache
            )
            if name == target:
                label = "★ " + label
            if score > 0:
                label += f"  {score:.2f}"
            points = self._points_cache.get(name)
            if points is not None and points >= 0:
                label += "  无数据" if points == 0 else f"  {points} 点"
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
            target = self._prepare_candidates(proposal)
            self._effective_targets[row] = target
            combo = _TargetCombo(
                self._entries_for(proposal, target), target, self._table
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
            if target != proposal.target:
                basis = (
                    f"{basis} · 原推荐目标无数据，"
                    "已默认改指到有数据的同名通道"
                )
                if self._source_changed(proposal.target, target):
                    # 改指可能换到另一条总线：必须如实说出来
                    basis += "（设备归属不同）"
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
            bare = bare_name(
                sibling.template_name,
                self._loader,
                identity=sibling.identity,
            )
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
        try:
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
        finally:
            menu.deleteLater()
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

    def accept(self):
        # 已选候选是唯一真相：确认前把每一行未提交的过滤文本回显丢弃，
        # 再走 QDialog.accept（按钮仍只连 self.accept 一次）。
        for combo in self._combos:
            combo.normalize_uncommitted()
        super().accept()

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
            target = self._effective_targets.get(row, proposal.target)
            if (
                proposal.status != STATUS_EXACT
                and target
                and proposal.confidence >= threshold
            ):
                self._combos[row].set_target(target)
        self._refresh()

    def accept_all(self):
        for row, proposal in enumerate(self._proposals):
            if row in self._user_set:
                continue
            target = self._effective_targets.get(row, proposal.target)
            self._combos[row].set_target(target)
        self._refresh()
