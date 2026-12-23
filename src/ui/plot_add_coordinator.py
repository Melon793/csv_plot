"""MF4 超大数据异步添加管线（Phase 2 2B-2 / P0-2 方案 A）。

结构：
- PreparedVariableData / prepare_xy_core：见 plot_data_manager（2B-1）；
- PlotAddWorker(QThread)：单 worker、只持纯数据与 loader 弱引用、每个 job 包
  no_autogc 窗口；完成一个 job 后发出纯数据结果并等待协调器下一次派发
  （pull/ack；最多 1 个在途读盘 + 1 个待处理结果，队列不堆积 payload）；
  retire_loader 的 close/release_memory 任务优先于普通 job 执行；
- PlotAddCoordinator(QObject)：MainWindow 持有；负责 submit 去重、pending
  注册与状态栏信号、token/版本/页面/loader 身份校验、批量 256 MB 预算分块、
  UI 线程提交（缓存写入与曲线应用）、取消/purge/invalidate/retire_loader/
  shutdown 与测试等待钩子；
- resolve_async_coordinator(main_window, plot_widget)：入口共用的异步可用
  条件判定（开关/coordinator/loader.get_xy_arrays/loader 身份/存活）。

所有提交阶段均不调用 loader 的读取/元数据方法（PreparedVariableData 已携带
x/y/dtype/draw_mode/float32_safe/abs_max），不等待 _io_lock；缓存
value_cache/_enum_text_maps 只在 UI 线程的 _commit_formatted_cache 写入。
"""

from __future__ import annotations

import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QEventLoop, QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

from src.core import config as config_module
from src.core.config import safe_qt_op, widget_alive
from src.core.gc_guard import no_autogc
from src.core.logger import get_logger
from src.ui.widgets.plot_data_manager import (
    PreparedVariableData,
    prepare_xy_core,
)

logger = get_logger("ui.plot_add")


@dataclass
class SubmitResult:
    accepted: bool
    status: str
    request_id: int | None = None
    pending_count: int = 0
    var_names: tuple[str, ...] = ()


@dataclass
class _PendingEntry:
    request_id: int
    batch_id: int
    var_name: str
    source: str
    pending_since: float
    editor_ref: Any = None


@dataclass
class AddJob:
    """worker 队列中的纯元信息（不携带 payload 数组）。"""

    job_id: int
    request_id: int
    chunk_index: int
    var_names: tuple[str, ...]
    loader_ref: Any
    time_channels_info: dict
    cached_y_map: dict
    cancel_event: threading.Event


@dataclass
class AddJobResult:
    """worker 回传 UI 的纯数据结果。"""

    job_id: int
    request_id: int
    chunk_index: int
    items: list[PreparedVariableData] = field(default_factory=list)
    cancelled: bool = False
    loader_closed: bool = False
    error_msg: str = ""


@dataclass
class _RetireTask:
    loader_id: int
    loader: Any


@dataclass
class _AddRequest:
    request_id: int
    var_names: tuple[str, ...]
    is_batch: bool
    chunks: list[tuple[str, ...]]
    source: str
    options: dict
    plot_ref: Any
    plot_id: int
    page_ref: Any
    page_epoch: Any
    loader_ref: Any
    data_version: int
    time_channels_info: dict
    cached_y_map: dict
    editor_ref: Any
    created_monotonic: float
    cancel_event: threading.Event = field(default_factory=threading.Event)
    cancelled: bool = False
    chunk_index: int = 0
    success_vars: list = field(default_factory=list)
    invalid_vars: list = field(default_factory=list)
    duplicate_vars: list = field(default_factory=list)
    prev_curve_count: int | None = None


class PlotAddWorker(QThread):
    """单 worker FIFO 读盘/准备线程（pull/ack + 优先 retire close 任务）。"""

    job_result = Signal(object)
    loader_closed = Signal(object)  # 传 Python int loader_id（64 位指针值勿用 Qt int）

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._jobs: deque = deque()
        self._retire: deque = deque()
        self._stop = threading.Event()

    # -- 生产者侧（UI 线程） ------------------------------------------------

    def submit_job(self, job: AddJob) -> bool:
        with self._cond:
            if self._stop.is_set():
                return False
            self._jobs.append(job)
            self._cond.notify_all()
        return True

    def submit_retire(self, task: _RetireTask) -> bool:
        with self._cond:
            if self._stop.is_set():
                return False
            self._retire.append(task)
            self._cond.notify_all()
        return True

    def request_stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()

    def pending_job_count(self) -> int:
        with self._cond:
            return len(self._jobs)

    def pending_retire_count(self) -> int:
        with self._cond:
            return len(self._retire)

    def is_stop_requested(self) -> bool:
        return self._stop.is_set()

    # -- 消费者侧（worker 线程） --------------------------------------------

    def run(self) -> None:
        while True:
            kind = None
            item = None
            with self._cond:
                while (
                    not self._retire
                    and not self._jobs
                    and not self._stop.is_set()
                ):
                    self._cond.wait(0.2)
                if self._retire:
                    kind = "retire"
                    item = self._retire.popleft()
                elif self._jobs:
                    kind = "job"
                    item = self._jobs.popleft()
                elif self._stop.is_set():
                    break
            if kind == "retire":
                self._run_retire(item)
            elif kind == "job":
                self._run_job(item)

    def _run_retire(self, task: _RetireTask) -> None:
        loader = task.loader
        try:
            with no_autogc():
                self._close_loader(loader)
        finally:
            loader = None
            self.loader_closed.emit(task.loader_id)

    @staticmethod
    def _close_loader(loader) -> None:
        if hasattr(loader, "close"):
            try:
                loader.close()
            except Exception:
                logger.debug("后台关闭旧 loader 异常", exc_info=True)
        if hasattr(loader, "release_memory"):
            try:
                loader.release_memory()
            except Exception:
                logger.debug("后台释放旧 loader 内存异常", exc_info=True)

    def _run_job(self, job: AddJob) -> None:
        result = None
        loader = None
        try:
            # 整个 job 包在 no_autogc 窗口内：worker 线程触发自动分代回收会把
            # 主线程创建的 QObject 包装器拿到这里析构（详见 src/core/gc_guard.py）
            with no_autogc():
                if job.cancel_event.is_set() or self._stop.is_set():
                    result = AddJobResult(
                        job.job_id, job.request_id, job.chunk_index,
                        [], cancelled=True,
                    )
                else:
                    loader = (
                        job.loader_ref()
                        if job.loader_ref is not None
                        else None
                    )
                    if loader is None or getattr(loader, "_closed", False):
                        result = AddJobResult(
                            job.job_id, job.request_id, job.chunk_index,
                            [], loader_closed=True,
                        )
                    else:
                        items: list[PreparedVariableData] = []
                        cancelled = False
                        loader_closed = False
                        for var_name in job.var_names:
                            if job.cancel_event.is_set() or self._stop.is_set():
                                cancelled = True
                                break
                            cached = job.cached_y_map.get(var_name)
                            try:
                                prepared = prepare_xy_core(
                                    loader,
                                    var_name,
                                    time_channels_info=job.time_channels_info,
                                    cached_y=cached,
                                    data_frame=None,
                                )
                            except Exception as exc:
                                prepared = PreparedVariableData(
                                    var_name=var_name,
                                    ok=False,
                                    error_msg=f"处理数据时出错: {str(exc)}",
                                    error_kind="exception",
                                )
                            if prepared.error_kind == "loader_closed":
                                loader_closed = True
                                break
                            if (
                                not prepared.ok
                                and getattr(loader, "_closed", False)
                            ):
                                loader_closed = True
                                break
                            items.append(prepared)
                            if job.cancel_event.is_set() or self._stop.is_set():
                                cancelled = True
                                break
                        if loader_closed:
                            result = AddJobResult(
                                job.job_id, job.request_id, job.chunk_index,
                                [], loader_closed=True,
                            )
                        elif cancelled:
                            result = AddJobResult(
                                job.job_id, job.request_id, job.chunk_index,
                                [], cancelled=True,
                            )
                        else:
                            result = AddJobResult(
                                job.job_id, job.request_id, job.chunk_index,
                                items,
                            )
                # 释放本 job 的局部 loader 强引用（结果不携带 loader）
                loader = None
                self.job_result.emit(result)
        except Exception as exc:  # pragma: no cover - 防御性兜底
            logger.warning("绘图添加 worker 执行异常: %s", exc, exc_info=True)
            if result is None:
                result = AddJobResult(
                    job.job_id,
                    job.request_id,
                    job.chunk_index,
                    [
                        PreparedVariableData(
                            var_name=name,
                            ok=False,
                            error_msg=f"处理数据时出错: {str(exc)}",
                            error_kind="exception",
                        )
                        for name in job.var_names
                    ],
                    error_msg=str(exc),
                )
                self.job_result.emit(result)
        finally:
            loader = None
            result = None
            job = None


class PlotAddCoordinator(QObject):
    """异步添加协调器（UI 线程对象，负责全部 token/去重/提交/生命周期）。"""

    pending_changed = Signal(int, str)

    def __init__(self, main_window=None, parent=None):
        super().__init__(parent if isinstance(parent, QObject) else None)
        self._mw = main_window
        self._worker: PlotAddWorker | None = None
        self._job_queue: deque = deque()
        self._active_request: _AddRequest | None = None
        self._inflight_job: AddJob | None = None
        self._pending_items: dict = {}
        self._retired_loaders: dict = {}
        self._next_request_id = 1
        self._next_job_id = 1
        self._stopping = False
        self._shutdown_complete = False

    # ------------------------------------------------------------------
    # 查询接口（测试/入口共用）
    # ------------------------------------------------------------------

    def pending_count(self) -> int:
        return len(self._pending_items)

    def is_pending(self, plot_widget, var_name: str) -> bool:
        if plot_widget is None or not isinstance(var_name, str):
            return False
        entry = self._pending_items.get((id(plot_widget), var_name))
        return entry is not None

    def is_stopping(self) -> bool:
        return self._stopping

    def has_retired(self) -> bool:
        return bool(self._retired_loaders)

    def _emit_pending_changed(self) -> None:
        count = len(self._pending_items)
        label = ""
        if count:
            label = next(iter(self._pending_items.values())).var_name
        self.pending_changed.emit(count, label)

    # ------------------------------------------------------------------
    # 预算分块
    # ------------------------------------------------------------------

    def _split_batch_into_chunks(
        self, loader, var_names, *, max_bytes: int | None = None
    ) -> list[tuple[str, ...]]:
        """按 256 MB 预算顺序分块（估算 = 每组 x 8B/点 + 每条保守 16B/点）。

        用 VarMetadata.sample_count（元数据内存读取，无需读盘/不调 loader 方法）。
        单条超限不拒绝，独占一个 chunk；缺元数据的替身 loader 全部落一个 chunk。
        """
        names = list(var_names)
        if len(names) <= 1:
            return [tuple(names)]
        budget = (
            config_module.MAX_BATCH_PREPARED_BYTES
            if max_bytes is None
            else int(max_bytes)
        )
        if budget <= 0:
            return [tuple(names)]
        get_meta = getattr(loader, "get_metadata", None)
        metas: dict[str, Any] = {}
        if callable(get_meta):
            for name in names:
                try:
                    metas[name] = get_meta(name)
                except Exception:
                    metas[name] = None
        chunks: list[tuple[str, ...]] = []
        current: list[str] = []
        cur_item_bytes = 0
        cur_groups: dict = {}
        for name in names:
            meta = metas.get(name)
            points = int(getattr(meta, "sample_count", 0) or 0)
            group = getattr(meta, "group_index", None) if meta is not None else None
            add_item = 16 * points
            new_groups = dict(cur_groups)
            if group is not None:
                new_groups[group] = max(new_groups.get(group, 0), points)
            else:
                new_groups[("__var__", name)] = points
            group_bytes = sum(int(v) * 8 for v in new_groups.values())
            projected = cur_item_bytes + add_item + group_bytes
            if current and projected > budget:
                chunks.append(tuple(current))
                current = [name]
                cur_item_bytes = 0
                cur_groups = {}
                if group is not None:
                    cur_groups[group] = points
                else:
                    cur_groups[("__var__", name)] = points
                cur_item_bytes = add_item
            else:
                current.append(name)
                cur_groups = new_groups
                cur_item_bytes += add_item
        if current:
            chunks.append(tuple(current))
        return chunks

    # ------------------------------------------------------------------
    # 提交（UI 线程）
    # ------------------------------------------------------------------

    def submit(
        self,
        plot_widget,
        var_names,
        *,
        source: str = "variable_list",
        options: dict | None = None,
        page=None,
        epoch=None,
        loader=None,
    ) -> SubmitResult:
        """提交变量准备请求；立即返回（不阻塞读盘、不抓 undo 快照）。"""
        pending_count = len(self._pending_items)
        if self._stopping:
            return SubmitResult(False, "rejected_stale", pending_count=pending_count)
        if (
            getattr(self._mw, "_is_being_destroyed", False)
            or plot_widget is None
            or not widget_alive(plot_widget)
        ):
            return SubmitResult(False, "rejected_stale", pending_count=pending_count)

        normalized = []
        seen = set()
        for raw in (var_names or []):
            if not isinstance(raw, str):
                continue
            clean = raw.strip()
            if not clean or clean in seen:
                continue
            normalized.append(clean)
            seen.add(clean)
        if not normalized:
            return SubmitResult(False, "rejected_empty", pending_count=pending_count)

        plot_context = getattr(plot_widget, "plot_context", None)
        if loader is None and plot_context is not None:
            loader = getattr(plot_context, "loader", None)
        if loader is None or not callable(getattr(loader, "get_xy_arrays", None)):
            return SubmitResult(False, "unsupported", pending_count=pending_count)
        if getattr(self._mw, "loader", None) is not loader:
            return SubmitResult(False, "unsupported", pending_count=pending_count)

        plot_id = id(plot_widget)
        filtered = []
        already = []
        for name in normalized:
            if (plot_id, name) in self._pending_items:
                already.append(name)
            else:
                filtered.append(name)
        if not filtered:
            return SubmitResult(
                False,
                "already_pending",
                pending_count=pending_count,
                var_names=tuple(already),
            )

        active_requests = len(self._job_queue) + (
            1 if self._active_request is not None else 0
        )
        if active_requests >= config_module.MAX_PENDING_ADD_JOBS:
            return SubmitResult(False, "rejected_busy", pending_count=pending_count)
        if (
            len(self._pending_items) + len(filtered)
            > config_module.MAX_PENDING_ADD_ITEMS
        ):
            return SubmitResult(False, "rejected_busy", pending_count=pending_count)

        opts = dict(options or {})
        editor_ref = opts.get("editor_ref")
        if editor_ref is None and source == "editor_search":
            editor_ref = None
        page_ref = None
        page_epoch = epoch
        if page is not None:
            try:
                page_ref = weakref.ref(page)
            except TypeError:
                page_ref = None
            if page_epoch is None:
                page_epoch = getattr(page, "epoch", None)
        try:
            plot_ref = weakref.ref(plot_widget)
        except TypeError:
            return SubmitResult(False, "unsupported", pending_count=pending_count)
        try:
            loader_ref = weakref.ref(loader)
        except TypeError:
            return SubmitResult(False, "unsupported", pending_count=pending_count)

        cached_y_map = {}
        value_cache = (
            getattr(plot_context, "value_cache", None)
            if plot_context is not None
            else None
        )
        if value_cache is not None:
            for name in filtered:
                if name in value_cache:
                    cached_y_map[name] = value_cache[name]
        tc = getattr(plot_widget, "time_channels_info", None)
        try:
            time_info = dict(tc) if tc else {}
        except (TypeError, ValueError):
            time_info = {}

        chunks = self._split_batch_into_chunks(loader, filtered)
        request_id = self._next_request_id
        self._next_request_id += 1
        data_version = getattr(self._mw, "_data_version", 0)
        req = _AddRequest(
            request_id=request_id,
            var_names=tuple(filtered),
            is_batch=len(normalized) > 1,
            chunks=chunks,
            source=source,
            options=opts,
            plot_ref=plot_ref,
            plot_id=plot_id,
            page_ref=page_ref,
            page_epoch=page_epoch,
            loader_ref=loader_ref,
            data_version=data_version,
            time_channels_info=time_info,
            cached_y_map=cached_y_map,
            editor_ref=editor_ref,
            created_monotonic=time.monotonic(),
        )
        now = time.monotonic()
        for name in filtered:
            self._pending_items[(plot_id, name)] = _PendingEntry(
                request_id=request_id,
                batch_id=request_id,
                var_name=name,
                source=source,
                pending_since=now,
                editor_ref=editor_ref,
            )
        self._job_queue.append(req)
        self._emit_pending_changed()
        self._dispatch_next()
        return SubmitResult(
            True,
            "accepted",
            request_id=request_id,
            pending_count=len(self._pending_items),
            var_names=tuple(filtered),
        )

    # ------------------------------------------------------------------
    # worker 管理与派发
    # ------------------------------------------------------------------

    def _ensure_worker(self) -> PlotAddWorker | None:
        if self._stopping:
            return None
        if self._worker is None:
            worker = PlotAddWorker()
            worker.job_result.connect(
                self._on_job_result, Qt.ConnectionType.QueuedConnection
            )
            worker.loader_closed.connect(
                self._on_loader_closed, Qt.ConnectionType.QueuedConnection
            )
            self._worker = worker
            worker.start()
        return self._worker

    def _dispatch_next(self) -> None:
        if self._stopping or self._inflight_job is not None:
            return
        if self._active_request is None:
            if not self._job_queue:
                return
            req = self._job_queue.popleft()
            req.chunk_index = 0
            self._active_request = req
        else:
            req = self._active_request
        if req.cancelled:
            self._remove_pending_for_request(req, req.var_names)
            self._end_active_request(req, dispatch=False)
            self._dispatch_next()
            return
        if req.chunk_index >= len(req.chunks):
            self._end_active_request(req, dispatch=False)
            self._dispatch_next()
            return
        worker = self._ensure_worker()
        if worker is None:
            req.cancelled = True
            self._remove_pending_for_request(req, req.var_names)
            self._end_active_request(req, dispatch=False)
            return
        chunk = req.chunks[req.chunk_index]
        job_id = self._next_job_id
        self._next_job_id += 1
        cached_subset = {
            name: req.cached_y_map[name]
            for name in chunk
            if name in req.cached_y_map
        }
        job = AddJob(
            job_id=job_id,
            request_id=req.request_id,
            chunk_index=req.chunk_index,
            var_names=tuple(chunk),
            loader_ref=req.loader_ref,
            time_channels_info=req.time_channels_info,
            cached_y_map=cached_subset,
            cancel_event=req.cancel_event,
        )
        self._inflight_job = job
        if not worker.submit_job(job):
            self._inflight_job = None
            req.cancelled = True
            self._remove_pending_for_request(req, req.var_names)
            self._end_active_request(req, dispatch=False)

    def _end_active_request(self, req: _AddRequest, *, dispatch: bool = True) -> None:
        if self._active_request is req:
            self._active_request = None
        req.cached_y_map.clear()
        req.cancel_event.set()
        if dispatch and not self._stopping:
            self._dispatch_next()

    # ------------------------------------------------------------------
    # 结果处理（UI 槽）
    # ------------------------------------------------------------------

    def _request_is_live(self, req: _AddRequest) -> bool:
        if req.cancelled or self._stopping:
            return False
        if getattr(self._mw, "_is_being_destroyed", False):
            return False
        plot = req.plot_ref()
        if plot is None or not widget_alive(plot):
            return False
        if getattr(plot, "_is_being_destroyed", False):
            return False
        if req.page_ref is not None:
            page = req.page_ref()
            if page is None:
                return False
            if getattr(page, "epoch", None) != req.page_epoch:
                return False
            if not widget_alive(getattr(page, "widget", None)):
                return False
            pages = getattr(self._mw, "pages", None)
            if pages is not None and page not in pages:
                return False
        loader = req.loader_ref()
        if loader is None:
            return False
        if getattr(self._mw, "loader", None) is not loader:
            return False
        if getattr(loader, "_closed", False):
            return False
        if getattr(self._mw, "_data_version", 0) != req.data_version:
            return False
        return True

    def _on_job_result(self, result: AddJobResult) -> None:
        job = self._inflight_job
        if result is None or job is None or result.job_id != job.job_id:
            return
        req = self._active_request
        self._inflight_job = None
        if req is None or req.request_id != result.request_id:
            if not self._stopping:
                self._dispatch_next()
            return
        chunk_names = tuple(job.var_names)
        if self._stopping:
            req.cancelled = True
            self._remove_pending_for_request(req, req.var_names)
            self._end_active_request(req, dispatch=False)
            return

        stale = bool(
            result.cancelled or result.loader_closed or result.error_msg
        )
        if not stale and not self._request_is_live(req):
            stale = True
        if not stale:
            for name in chunk_names:
                entry = self._pending_items.get((req.plot_id, name))
                if entry is None or entry.request_id != req.request_id:
                    stale = True
                    break
        if stale:
            req.cancelled = True
            req.cancel_event.set()
            self._remove_pending_for_request(req, req.var_names)
            self._end_active_request(req, dispatch=True)
            return

        plot = req.plot_ref()
        is_last = req.chunk_index >= len(req.chunks) - 1
        try:
            self._commit_chunk(req, plot, result, chunk_names, is_last)
        except Exception:
            logger.warning("异步添加变量提交失败", exc_info=True)
            req.cancelled = True
            req.cancel_event.set()
            self._remove_pending_for_request(req, req.var_names)
            self._end_active_request(req, dispatch=True)
            return

        for name in chunk_names:
            req.cached_y_map.pop(name, None)
        self._remove_pending_for_request(req, chunk_names)
        if is_last:
            self._end_active_request(req, dispatch=True)
        else:
            req.chunk_index += 1
            self._dispatch_next()

    # ------------------------------------------------------------------
    # 提交（UI 线程，禁止 loader 读取/重评估）
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_item(plot, var_name: str) -> tuple[bool, str]:
        validator = getattr(plot, "_validate_plot_data", None)
        if validator is None:
            return True, ""
        try:
            return validator(var_name)
        except Exception as exc:
            return False, f"处理数据时出错: {str(exc)}"

    def _request_mark_stats_refresh(self) -> None:
        lm = getattr(self._mw, "layout_manager", None)
        if lm is None:
            return
        try:
            lm.request_mark_stats_refresh()
        except Exception:
            logger.debug("异步添加后请求 mark stats 刷新失败", exc_info=True)

    def _commit_chunk(
        self,
        req: _AddRequest,
        plot,
        result: AddJobResult,
        chunk_names: tuple[str, ...],
        is_last: bool,
    ) -> None:
        try:
            if req.is_batch:
                self._commit_batch_chunk(req, plot, result.items, chunk_names, is_last)
            elif req.source == "editor_search":
                item = result.items[0] if result.items else None
                self._commit_editor_single(req, plot, item)
            else:
                item = result.items[0] if result.items else None
                self._commit_variable_list_single(req, plot, item)
        finally:
            if req.source in ("variable_list", "variable_info"):
                if req.is_batch:
                    if is_last:
                        self._request_mark_stats_refresh()
                else:
                    self._request_mark_stats_refresh()

    def _commit_variable_list_single(self, req: _AddRequest, plot, item) -> bool:
        if item is None:
            return False
        is_valid, error_msg = self._validate_item(plot, item.var_name)
        if not is_valid:
            if not req.options.get("quiet", False):
                QMessageBox.warning(plot, "错误", error_msg)
            return False
        plot._plot_data_manager._commit_formatted_cache(plot, item)
        return bool(
            plot.plot_variable_prepared(
                item,
                show_duplicate_warning=req.options.get(
                    "show_duplicate_warning", True
                ),
                preferred_color=None,
                quiet=bool(req.options.get("quiet", False)),
                scene=True,
            )
        )

    def _commit_editor_single(self, req: _AddRequest, plot, item) -> bool:
        if item is None:
            return False
        from src.ui.undo_commands import (
            CurveAddCommand,
            push_asset_command,
            snapshot_plot_assets,
        )

        quiet = bool(req.options.get("quiet", False))
        pwd = plot._plot_data_manager
        pwd._commit_formatted_cache(plot, item)
        if not item.ok:
            if not quiet:
                QMessageBox.warning(plot, "错误", item.error_msg)
            logger.debug("搜索栏添加变量失败: %s", item.var_name)
            return False
        before = snapshot_plot_assets(plot)
        x_values = plot.offset + plot.factor * item.x_array
        success = bool(
            plot.add_variable_to_plot(
                item.var_name,
                x_values=x_values,
                y_values=item.y_array,
                y_format=item.y_format,
                show_duplicate_warning=False,
                quiet=quiet,
                initial_mode=item.draw_mode,
                original_index=item.x_array,
            )
        )
        if not success:
            logger.debug("搜索栏添加变量失败: %s", item.var_name)
            return False
        editor = req.editor_ref() if req.editor_ref is not None else None
        if editor is not None:
            try:
                bar = getattr(editor, "search_bar", None)
                if bar is not None:
                    safe_qt_op(bar.mark_added, item.var_name)
            except RuntimeError:
                pass
        try:
            push_asset_command(
                plot.window(),
                plot,
                before,
                CurveAddCommand,
                f"新增曲线 {item.var_name}",
            )
        except Exception:
            logger.debug("异步添加曲线入撤销栈失败", exc_info=True)
        return True

    def _commit_batch_chunk(
        self,
        req: _AddRequest,
        plot,
        items,
        chunk_names: tuple[str, ...],
        is_last: bool,
    ) -> None:
        pwd = plot._plot_data_manager
        mcm = plot._multi_curve_manager
        if req.prev_curve_count is None:
            req.prev_curve_count = len(plot.curves)
        valid_items = []
        chunk_invalid = []
        chunk_duplicate = []
        for item in items:
            is_valid, _err = self._validate_item(plot, item.var_name)
            if not is_valid:
                chunk_invalid.append(item.var_name)
                continue
            pwd._commit_formatted_cache(plot, item)
            if not item.ok:
                chunk_invalid.append(item.var_name)
                continue
            if item.var_name in plot.curves:
                chunk_duplicate.append(item.var_name)
                continue
            valid_items.append(item)
        success = mcm._add_prepared_variables(
            valid_items,
            chunk_invalid,
            chunk_duplicate,
            replacement=False,
            defer_feedback=True,
            finalize=False,
        )
        req.success_vars.extend(success or [])
        req.invalid_vars.extend(chunk_invalid)
        req.duplicate_vars.extend(chunk_duplicate)
        if is_last:
            mcm._finish_prepared_batch(
                req.success_vars, req.invalid_vars, req.duplicate_vars
            )
            if len(req.var_names) > 1 and len(plot.curves) != req.prev_curve_count:
                plot.curves_changed.emit()

    # ------------------------------------------------------------------
    # pending 清理
    # ------------------------------------------------------------------

    def _cleanup_editor_ref(self, editor_ref, names) -> None:
        if editor_ref is None:
            return
        editor = editor_ref() if callable(editor_ref) else None
        if editor is None:
            return
        try:
            bar = getattr(editor, "search_bar", None)
        except RuntimeError:
            return
        if bar is None:
            return
        for name in names:
            try:
                safe_qt_op(bar.clear_pending, name)
            except Exception:
                pass

    def _remove_pending_for_request(self, req: _AddRequest, names) -> None:
        removed = []
        for name in names:
            key = (req.plot_id, name)
            entry = self._pending_items.get(key)
            if entry is not None and entry.request_id == req.request_id:
                del self._pending_items[key]
                removed.append((name, entry.editor_ref))
        if not removed:
            return
        for name, editor_ref in removed:
            self._cleanup_editor_ref(editor_ref, [name])
        self._emit_pending_changed()

    def _clear_all_pending(self) -> None:
        entries = list(self._pending_items.values())
        self._pending_items.clear()
        by_editor: dict[int, tuple[Any, list[str]]] = {}
        for entry in entries:
            if entry.editor_ref is None:
                continue
            key = id(entry.editor_ref)
            if key not in by_editor:
                by_editor[key] = (entry.editor_ref, [])
            by_editor[key][1].append(entry.var_name)
        for editor_ref, names in by_editor.values():
            self._cleanup_editor_ref(editor_ref, names)
        self._emit_pending_changed()

    # ------------------------------------------------------------------
    # 取消 / 失效 / purge
    # ------------------------------------------------------------------

    def _cancel_requests(self, predicate) -> None:
        active = self._active_request
        if active is not None and predicate(active) and not active.cancelled:
            active.cancelled = True
            active.cancel_event.set()
            active.cached_y_map.clear()
            self._remove_pending_for_request(active, active.var_names)
        kept = deque()
        removed_reqs = []
        for req in self._job_queue:
            if predicate(req):
                req.cancelled = True
                req.cancel_event.set()
                removed_reqs.append(req)
            else:
                kept.append(req)
        self._job_queue = kept
        for req in removed_reqs:
            self._remove_pending_for_request(req, req.var_names)
            req.cached_y_map.clear()
        # 兜底清掉匹配 plot 但已无主请求的残留 pending（含编辑器标记）
        if active is not None and active.cancelled and self._inflight_job is None and not self._stopping:
            self._end_active_request(active, dispatch=True)
        elif active is None and not self._stopping and self._job_queue and self._inflight_job is None:
            self._dispatch_next()

    def cancel_pending(self, plot_widget=None, request_id: int | None = None) -> None:
        plot_id = id(plot_widget) if plot_widget is not None else None

        def _match(req: _AddRequest) -> bool:
            if plot_id is not None and req.plot_id != plot_id:
                return False
            if request_id is not None and req.request_id != request_id:
                return False
            return True

        self._cancel_requests(_match)

    def invalidate_loader(self, loader=None, new_version: int | None = None) -> None:
        def _match(req: _AddRequest) -> bool:
            if loader is not None:
                lr = req.loader_ref()
                if lr is loader or lr is None:
                    return True
            if new_version is not None and req.data_version != new_version:
                return True
            if loader is None and new_version is None:
                return True
            return False

        self._cancel_requests(_match)

    def invalidate_for_version(self, new_version: int) -> None:
        self.invalidate_loader(None, new_version)

    def purge_plot(self, plot_widget) -> None:
        if plot_widget is None:
            return
        plot_id = id(plot_widget)

        def _match(req: _AddRequest) -> bool:
            return req.plot_id == plot_id

        self._cancel_requests(_match)
        # 防御性清理该 plot 的任何残留 pending（不会命中其他请求的新条目）
        stale_keys = [
            key for key in list(self._pending_items) if key[0] == plot_id
        ]
        if stale_keys:
            removed = []
            for key in stale_keys:
                entry = self._pending_items.pop(key, None)
                if entry is not None:
                    removed.append((entry.var_name, entry.editor_ref))
            for name, editor_ref in removed:
                self._cleanup_editor_ref(editor_ref, [name])
            self._emit_pending_changed()

    def purge_page(self, page) -> None:
        if page is None:
            return
        pids = set()
        for container in getattr(page, "plot_widgets", None) or []:
            pw = getattr(container, "plot_widget", None)
            if pw is not None:
                pids.add(id(pw))

        def _match(req: _AddRequest) -> bool:
            if req.plot_id in pids:
                return True
            page_ref = req.page_ref
            if page_ref is not None:
                p = page_ref()
                if p is page:
                    return True
            return False

        self._cancel_requests(_match)
        stale_keys = [
            key for key in list(self._pending_items) if key[0] in pids
        ]
        if stale_keys:
            removed = []
            for key in stale_keys:
                entry = self._pending_items.pop(key, None)
                if entry is not None:
                    removed.append((entry.var_name, entry.editor_ref))
            for name, editor_ref in removed:
                self._cleanup_editor_ref(editor_ref, [name])
            self._emit_pending_changed()

    # ------------------------------------------------------------------
    # retire_loader（后台关闭旧 loader，不阻塞 UI）
    # ------------------------------------------------------------------

    def retire_loader(self, loader) -> None:
        """把旧 loader 交给 worker 后台 close/release_memory。

        先失效与之关联的请求（不等待 worker）；coordinator 以强引用持有
        旧 loader 直到 worker 关闭完成（loader_closed 槽回收）。
        无 worker/已停止时：仍是协调器持有者，交给 finish_retire_cleanup
        在其他线程 join 之后由 UI 线程兜底关闭（不在此处阻塞 UI 等 io 锁）。
        """
        if loader is None:
            return
        loader_id = id(loader)
        self.invalidate_loader(loader=loader)
        if loader_id in self._retired_loaders:
            return
        self._retired_loaders[loader_id] = loader
        if self._stopping:
            return
        worker = self._ensure_worker()
        if worker is None:
            return
        worker.submit_retire(_RetireTask(loader_id=loader_id, loader=loader))

    def _on_loader_closed(self, loader_id: int) -> None:
        self._retired_loaders.pop(loader_id, None)

    @staticmethod
    def _close_loader_sync(loader) -> None:
        PlotAddWorker._close_loader(loader)

    def finish_retire_cleanup(self) -> int:
        """MainWindow closeEvent 在 VarInfo/加载线程 join 之后调用：兜底关闭
        仍未由 worker 完成的 retire loader。返回关闭数量。"""
        remaining = list(self._retired_loaders.values())
        self._retired_loaders.clear()
        for loader in remaining:
            self._close_loader_sync(loader)
        return len(remaining)

    # ------------------------------------------------------------------
    # shutdown / 测试等待
    # ------------------------------------------------------------------

    def shutdown(self, timeout_ms: int | None = None) -> bool:
        """置停止、清普通队列与 pending、丢弃在途结果、等待 worker join。

        顺序（复审 N3）：先停止接收/清普通队列/pending（清理状态栏与搜索栏
        标记）→ worker.request_stop()（其循环先排空 retire close 任务再退出，
        在途 job 完成后结果回 UI 被丢弃）→ 用统一等待门控 join（泵事件，
        3 s/10 s 只告警，不 terminate）→ 再泵一次事件让 loader_closed 槽回收
        强引用。剩余 retire 强引用留给 finish_retire_cleanup() 在 VarInfo /
        数据加载线程 join 之后由 UI 线程补关。
        """
        if self._shutdown_complete:
            return True
        self._stopping = True
        active = self._active_request
        if active is not None:
            active.cancelled = True
            active.cancel_event.set()
        for req in self._job_queue:
            req.cancelled = True
            req.cancel_event.set()
            req.cached_y_map.clear()
        self._job_queue.clear()
        self._clear_all_pending()
        worker = self._worker
        if worker is not None:
            worker.request_stop()
            from src.ui.qt_thread_wait import wait_qthread_gracefully

            warn_after_s = (
                timeout_ms / 1000.0
                if timeout_ms and timeout_ms > 0
                else None
            )
            wait_qthread_gracefully(
                worker,
                label="绘图添加读取线程",
                warn_after_s=warn_after_s,
                pump_events=True,
                log=logger,
            )
            app = QApplication.instance()
            if app is not None:
                app.processEvents(
                    QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                )
        if self._active_request is active:
            self._active_request = None
        if active is not None:
            active.cached_y_map.clear()
            active.cancel_event.set()
        self._inflight_job = None
        self._shutdown_complete = True
        self.pending_changed.emit(0, "")
        return True

    def wait_idle(self, timeout_ms: int = 5000) -> bool:
        """测试辅助：泵事件直到无在途/队列/pending/retire 强引用。"""
        deadline = time.monotonic() + max(0, timeout_ms) / 1000.0
        app = QApplication.instance()
        while time.monotonic() < deadline:
            if app is not None:
                app.processEvents()
            worker_busy = False
            if self._worker is not None:
                try:
                    worker_busy = (
                        self._worker.pending_job_count() > 0
                        or self._worker.pending_retire_count() > 0
                    )
                except Exception:
                    worker_busy = False
            done = (
                self._inflight_job is None
                and self._active_request is None
                and not self._job_queue
                and not self._pending_items
                and not self._retired_loaders
                and not worker_busy
            )
            if done:
                return True
            time.sleep(0.002)
        return False


def resolve_async_coordinator(main_window, plot_widget):
    """两入口共用的异步可用条件判定；返回 coordinator 或 None（回退同步）。"""
    if main_window is None or plot_widget is None:
        return None
    if not getattr(config_module, "PLOT_ADD_ASYNC_ENABLED", True):
        return None
    if getattr(main_window, "_is_being_destroyed", False):
        return None
    coordinator = getattr(main_window, "plot_add_coordinator", None)
    if coordinator is None:
        return None
    plot_context = getattr(plot_widget, "plot_context", None)
    loader = (
        getattr(plot_context, "loader", None)
        if plot_context is not None
        else None
    )
    if loader is None or not callable(getattr(loader, "get_xy_arrays", None)):
        return None
    if getattr(main_window, "loader", None) is not loader:
        return None
    return coordinator


def cancel_pending_for_plot(main_window, plot_widget) -> None:
    """某子图内容作废后取消其异步添加（目标不存在/无 coordinator 时 no-op）。"""
    if main_window is None or plot_widget is None:
        return
    coordinator = getattr(main_window, "plot_add_coordinator", None)
    purge = getattr(coordinator, "purge_plot", None)
    if callable(purge):
        try:
            purge(plot_widget)
        except RuntimeError:
            pass  # 已销毁的 Qt 包装器安全兜底


def cancel_pending_for_page(main_window, page) -> None:
    """整页内容作废后取消该页全部子图的异步添加。"""
    if main_window is None or page is None:
        return
    coordinator = getattr(main_window, "plot_add_coordinator", None)
    purge = getattr(coordinator, "purge_page", None)
    if callable(purge):
        try:
            purge(page)
        except RuntimeError:
            pass


def cancel_pending_for_all_plots(main_window) -> None:
    """清全部页/模板：逐页 purge_page；无 pages 的旧替身退化为逐容器 purge_plot。"""
    if main_window is None:
        return
    coordinator = getattr(main_window, "plot_add_coordinator", None)
    if coordinator is None:
        return
    pages = list(getattr(main_window, "pages", None) or [])
    if pages and callable(getattr(coordinator, "purge_page", None)):
        for page in pages:
            cancel_pending_for_page(main_window, page)
        return
    for container in list(getattr(main_window, "plot_widgets", None) or []):
        pw = getattr(container, "plot_widget", container)
        cancel_pending_for_plot(main_window, pw)
