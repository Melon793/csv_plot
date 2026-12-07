"""事件驱动的源变化候选复核；只比较签名，不修改快照。"""

from __future__ import annotations

import logging
import weakref

from PySide6.QtCore import QObject, QTimer, Signal

from src.core.config import widget_alive
from src.core.export_models import ExportScope
from src.ui.export.export_controller import flush_axis_width_for_capture
from src.ui.export.snapshot_service import SnapshotCaptureError, SnapshotService


logger = logging.getLogger(__name__)


class ExportChangeHub(QObject):
    changed = Signal(tuple, bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._source_ref: weakref.ReferenceType | None = None
        self._snapshot = None
        self._connections: list[tuple[object, object]] = []
        self._reasons: set[str] = set()
        self._deferred = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(140)
        self._timer.timeout.connect(self._check)

    def bind(self, source, snapshot) -> None:
        self.unbind()
        self._snapshot = snapshot
        self._reasons.clear()
        if snapshot is None or not widget_alive(source):
            return
        self._source_ref = weakref.ref(source)
        self._rebind_connections()

    def _rebind_connections(self) -> None:
        self._timer.stop()
        for signal, slot in self._connections:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._connections.clear()
        source = self._source_ref() if self._source_ref is not None else None
        if self._snapshot is None or not widget_alive(source):
            return
        pw = getattr(source, "plot_widget", source)
        if not widget_alive(pw):
            return
        page = getattr(pw, "page", None)
        if page is not None and not widget_alive(page):
            page = None
        if self._snapshot.scope == ExportScope.VISIBLE_PAGE and page is not None:
            containers = page.visible_containers()
        else:
            containers = [source]
        for container in containers:
            other = getattr(container, "plot_widget", container)
            if widget_alive(other):
                self._bind_plot(other)
        candidates = (
            getattr(page, "plot_widgets", ())
            if page is not None and self._snapshot.scope == ExportScope.VISIBLE_PAGE
            else (source,)
        )
        for container in candidates:
            other = getattr(container, "plot_widget", container)
            if widget_alive(other):
                self._connect(other, "source_candidate_changed", self._candidate)

    def _bind_plot(self, pw) -> None:
        if not widget_alive(pw):
            return
        self._connect(pw, "curves_changed", lambda: self._candidate("曲线"))
        view_box = getattr(pw, "view_box", None)
        if view_box is not None and widget_alive(view_box):
            self._connect(
                view_box, "sigRangeChanged", lambda *_: self._candidate("视图范围")
            )
        region = getattr(pw, "mark_region", None)
        if region is not None and widget_alive(region):
            self._connect(
                region, "sigRegionChanged", lambda *_: self._candidate("标记区域")
            )
        label = getattr(pw, "legend_label", None)
        if label is not None and widget_alive(label):
            document = label.document()
            self._connect(document, "contentsChanged", lambda: self._candidate("图例"))
        for name in ("vline", "vline2"):
            line = getattr(pw, name, None)
            if line is not None and widget_alive(line):
                self._connect(
                    line, "sigPositionChanged", lambda *_: self._candidate("游标")
                )

    def update_snapshot(self, snapshot) -> None:
        self._snapshot = snapshot
        self._deferred = False
        self._rebind_connections()
        if self._reasons:
            self._timer.start()
        else:
            self._timer.stop()

    def defer_changes(self) -> None:
        self._deferred = True
        self._timer.stop()

    def recheck_deferred(self) -> None:
        if self._deferred and self.source_available:
            self._deferred = False
            self._timer.start()

    def unbind(self) -> None:
        self._timer.stop()
        for signal, slot in self._connections:
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._connections.clear()
        self._source_ref = None
        self._snapshot = None
        self._reasons.clear()
        self._deferred = False

    def notify(self, reason: str) -> None:
        self._candidate(reason)

    def _candidate(self, reason: str) -> None:
        if self._snapshot is None or not self.source_available:
            return
        self._reasons.add(reason or "源视图")
        if not self._deferred:
            self._timer.start()

    @property
    def source_available(self) -> bool:
        source = self._source_ref() if self._source_ref is not None else None
        return widget_alive(source)

    def _connect(self, obj, name: str, slot) -> None:
        signal = getattr(obj, name, None)
        if signal is None:
            return
        signal.connect(slot)
        self._connections.append((signal, slot))

    def _check(self) -> None:
        if self._deferred:
            return
        source = self._source_ref() if self._source_ref is not None else None
        snapshot = self._snapshot
        if snapshot is None or not widget_alive(source):
            return
        reasons = tuple(sorted(self._reasons))
        self._reasons.clear()
        self._rebind_connections()
        try:
            pw = getattr(source, "plot_widget", source)
            page = getattr(pw, "page", None) if widget_alive(pw) else None
            # 这条路径绕过 controller，同样要先把挂起的轴宽落定再复核，
            # 否则会比较到「旧宽 + 迟到落定」并误报源变化。
            if flush_axis_width_for_capture(page):
                # 本轮已改写轴宽：保留原原因并补「轴宽」，等下一轮再复核，
                # 避免同一轮里 flush → xlink → 再候选 → 再整页捕获。
                self._reasons.update(reasons)
                self._reasons.add("轴宽")
                if not self._deferred:
                    self._timer.start()
                return
            if snapshot.scope == ExportScope.VISIBLE_PAGE:
                if page is None or not widget_alive(page):
                    return
                candidate = SnapshotService.capture_page(
                    page, capture_reason=snapshot.capture_reason, include_data=False
                )
            else:
                candidate = SnapshotService.capture_single(
                    source, capture_reason=snapshot.capture_reason, include_data=False
                )
        except SnapshotCaptureError:
            self.changed.emit(reasons or ("快照结构",), False)
            return
        except Exception:
            # 销毁竞态等非预期异常不能逃逸 QTimer 槽，否则变更中心从此失声。
            logger.warning("源变化复核失败", exc_info=True)
            self.changed.emit(reasons or ("快照结构",), False)
            return
        before = snapshot.source_signature
        after = candidate.source_signature
        reasons = reasons or ("源视图",)
        if before.window_size != after.window_size:
            reasons = ("窗口尺寸",)
        if before.semantic_digest != after.semantic_digest:
            self.changed.emit(
                reasons, before.structure_digest == after.structure_digest
            )
