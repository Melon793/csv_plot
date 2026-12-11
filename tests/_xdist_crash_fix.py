# -*- coding: utf-8 -*-
"""pytest-xdist 3.8.0 崩溃恢复补丁 + 全量会话看门狗（测试基础设施）。

背景（调查见 ``tmp/2026-12-11/hang-flake-investigation.md``）：

- xdist 3.8.0 的 ``LoadFileScheduling.remove_node()`` 会把崩溃 worker 的
  **整个 workload（含已完成 unit）** 回填 workqueue；replacement worker
  收到空 ``runtests`` 后不产生事件，控制器永远等不到 ``tests_finished``。
- Qt/GIL 锁序死锁时主线程可能持 GIL 等 Qt mutex，``--timeout-method=thread``
  和 worker 内看门狗都无法打断；控制器只能靠独立线程兜底。

本模块做两件事，均只作用于测试基础设施，不改产品代码：

1. 仅当 ``--dist loadfile`` 且 pytest-xdist 恰为 3.8.0 时，用
   :class:`PatchedLoadFileScheduling` 覆盖上游 master 已修复的四处调度行为；
2. 控制器侧看门狗：会话开始后若超过 ``CSV_PLOT_TEST_WATCHDOG_SECONDS``
   （默认 180，0=关闭）没有任何测试报告，打印调度器状态并以退出码 3
   主动结束，避免静默挂起。

调度器回补的四个方法改编自 pytest-xdist master（MIT License）在 3.8.0
之后的崩溃恢复修复；本项目只在测试基础设施内本地回补。

Portions adapted from pytest-xdist:
Copyright (c) 2010 Holger Krekel and contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

xdist 发布包含上述修复的正式版本后，删除本文件与 ``tests/conftest.py``
中的注册即可。
"""

from __future__ import annotations

import importlib.metadata
import os
import sys
import threading
import time

import pytest
from xdist.scheduler.loadfile import LoadFileScheduling
from xdist.workermanage import WorkerController

#: 本补丁针对的 xdist 版本；其它版本不覆盖调度器（避免内部 API 漂移）。
PATCHED_XDIST_VERSION = "3.8.0"

#: 看门狗阈值环境变量（秒）。0 或负数关闭。
WATCHDOG_ENV = "CSV_PLOT_TEST_WATCHDOG_SECONDS"
DEFAULT_WATCHDOG_SECONDS = 180.0

#: 会话挂起约定的退出码；CI 可据此与普通失败区分。
WATCHDOG_EXIT_CODE = 3


class PatchedLoadFileScheduling(LoadFileScheduling):
    """pytest-xdist master（post-3.8.0）崩溃恢复行为的本地回补。

    只覆盖四个方法，其余继承 ``LoadFileScheduling``。上游修复要点：

    - ``remove_node``：只把仍有未完成 item 的 work unit 放回队列；
    - ``_reschedule``：replacement worker 尚未完成 collection 时不派活；
    - ``_assign_work_unit``：空 unit 直接抛错，不向 worker 发空 runtests；
    - ``schedule``：collection 已完成时连续两次 reschedule；初次分发只
      使用已完成 collection 的节点，并正确关闭多余节点。
    """

    def remove_node(self, node: WorkerController) -> str | None:
        workload = self.assigned_work.pop(node)
        if not self._pending_of(workload):
            return None

        crashitem = None
        for work_unit in workload.values():
            for nodeid, completed in work_unit.items():
                if not completed:
                    crashitem = nodeid
                    break
            if crashitem is not None:
                break
        if crashitem is None:
            raise RuntimeError(
                "Unable to identify crashitem on a workload with pending items"
            )

        # 只重排未完成的 unit；已完成 unit 不得重新入队（上游 #1378）。
        for scope, work_unit in workload.items():
            if any(not completed for completed in work_unit.values()):
                self.workqueue[scope] = work_unit

        for other in self.assigned_work:
            self._reschedule(other)

        return crashitem

    def _reschedule(self, node: WorkerController) -> None:
        if node.shutting_down:
            return
        # replacement 还在 collection，尚不能把 nodeid 映射到 index。
        if node not in self.registered_collections:
            return
        if not self.workqueue:
            node.shutdown()
            return
        if self._pending_of(self.assigned_work[node]) > 2:
            return
        self._assign_work_unit(node)

    def _assign_work_unit(self, node: WorkerController) -> None:
        assert self.workqueue

        scope, work_unit = self.workqueue.popitem(last=False)
        self.assigned_work.setdefault(node, {})[scope] = work_unit

        worker_collection = self.registered_collections[node]
        indexes = [
            worker_collection.index(nodeid)
            for nodeid, completed in work_unit.items()
            if not completed
        ]
        if not indexes:
            # 空 runtests 会让 worker 静默等待、控制器永久挂起（上游 #1323）。
            raise RuntimeError(
                "Trying to assign a work unit with no pending items to a node"
            )
        node.send_runtest_some(indexes)

    def schedule(self) -> None:
        assert self.collection_is_completed

        if self.collection is not None:
            for node in self.nodes:
                self._reschedule(node)
            # restarted worker 第一次 reschedule 时还没有 "next item"，
            # 需要第二次派发才能同时持有当前项与下一项。
            for node in self.nodes:
                self._reschedule(node)
            return

        if not self._check_nodes_have_same_collection():
            self.log("**Different tests collected, aborting run**")
            return

        self.collection = list(next(iter(self.registered_collections.values())))
        if not self.collection:
            return

        unsorted_workqueue: dict[str, dict[str, bool]] = {}
        for nodeid in self.collection:
            scope = self._split_scope(nodeid)
            work_unit = unsorted_workqueue.setdefault(scope, {})
            work_unit[nodeid] = False

        if self.config.option.loadscopereorder:
            for scope, nodeids in sorted(
                unsorted_workqueue.items(), key=lambda item: -len(item[1])
            ):
                self.workqueue[scope] = nodeids
        else:
            for scope, nodeids in unsorted_workqueue.items():
                self.workqueue[scope] = nodeids

        # 崩溃发生在初次分发前时，replacement 可能还在 collection。
        nodes = [
            node for node in self.nodes
            if node in self.registered_collections
        ]

        extra_nodes = len(nodes) - len(self.workqueue)
        if extra_nodes > 0:
            self.log(f"Shutting down {extra_nodes} nodes")
            for unused_node in nodes[-extra_nodes:]:
                del self.assigned_work[unused_node]
                self.log(f"Shutting down unused node {unused_node}")
                unused_node.shutdown()
            nodes = nodes[:-extra_nodes]

        for node in nodes:
            self._assign_work_unit(node)

        # 每个 node 至少持有两个 unit（上游 #277）。
        for node in nodes:
            self._reschedule(node)

        if not self.workqueue:
            for node in self.nodes:
                node.shutdown()


def _xdist_version() -> str:
    try:
        return importlib.metadata.version("pytest-xdist")
    except importlib.metadata.PackageNotFoundError:
        return ""


def _patch_applicable(config) -> bool:
    try:
        dist = config.getvalue("dist")
    except (ValueError, KeyError):
        return False
    return dist == "loadfile" and _xdist_version() == PATCHED_XDIST_VERSION


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_make_scheduler(config, log):
    """仅 loadfile + 3.8.0 时替换调度器；其余交回 xdist 默认实现。"""
    if not _patch_applicable(config):
        return None
    return PatchedLoadFileScheduling(config, log)


# ---------------------------------------------------------------------------
# 控制器侧会话看门狗
# ---------------------------------------------------------------------------


def _watchdog_seconds() -> float:
    raw = os.environ.get(WATCHDOG_ENV)
    if raw is None or raw == "":
        return DEFAULT_WATCHDOG_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_WATCHDOG_SECONDS
    return 0.0 if value <= 0 else value


def _pending_of(workload: dict) -> int:
    return sum(
        1
        for work_unit in (workload or {}).values()
        for completed in work_unit.values()
        if not completed
    )


def _scheduler_state(config) -> str:
    dsession = config.pluginmanager.getplugin("dsession")
    sched = getattr(dsession, "sched", None)
    if sched is None:
        return "scheduler=<未创建>"
    workqueue = getattr(sched, "workqueue", {}) or {}
    assigned = getattr(sched, "assigned_work", {}) or {}
    active = getattr(dsession, "_active_nodes", set()) or set()
    parts = [
        f"collection={len(getattr(sched, 'collection', None) or [])}",
        f"workqueue_units={len(workqueue)}",
        f"workqueue_pending={_pending_of(workqueue)}",
        f"active_nodes={len(active)}",
    ]
    for node, workload in assigned.items():
        node_id = getattr(getattr(node, "gateway", None), "id", str(node))
        parts.append(f"node[{node_id}]pending={_pending_of(workload)}")
    return " ".join(parts)


class _SessionWatchdog:
    """独立线程：控制器长时间收不到测试报告时输出诊断并退出。"""

    def __init__(self, config, threshold: float):
        self._config = config
        self._threshold = threshold
        self._last = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="csv-plot-session-watchdog",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def touch(self) -> None:
        self._last = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        interval = 1.0 if self._threshold < 10 else 5.0
        while not self._stop.wait(interval):
            idle = time.monotonic() - self._last
            if idle < self._threshold:
                continue
            # 诊断输出本身失败也必须退出：否则又会回到静默挂起。
            try:
                print(
                    "[pytest-watchdog] 会话已 "
                    f"{idle:.0f}s 没有任何测试报告，判定挂起；"
                    f"退出码 {WATCHDOG_EXIT_CODE}。",
                    file=sys.stderr,
                    flush=True,
                )
                print(
                    "[pytest-watchdog] 调度状态: "
                    + _scheduler_state(self._config),
                    file=sys.stderr,
                    flush=True,
                )
                print(
                    "[pytest-watchdog] 排查建议: worker 崩溃 / Qt 与 GIL 锁序 / "
                    "pytest-xdist 调度；见 "
                    "tmp/2026-12-11/hang-flake-investigation.md",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                # 跳过 pytest 收尾，避免卡在同一个死锁；flock 由 OS 释放。
                # 活跃 worker 的 stdin 随控制器退出而 EOF，会自行结束；
                # 若仍残留，需按 PID 精确清理（不要 pkill -f pytest）。
                os._exit(WATCHDOG_EXIT_CODE)


_watchdog: _SessionWatchdog | None = None


def _is_controller(config) -> bool:
    return getattr(config, "workerinput", None) is None


def _xdist_active(config) -> bool:
    try:
        numprocesses = config.getvalue("numprocesses")
    except (ValueError, KeyError):
        return False
    return numprocesses not in (None, 0, "0")


def install(config) -> None:
    """注册看门狗（幂等）。由 ``pytest_configure`` 或 conftest 调用。

    conftest 在注册插件前会设置 ``_csv_plot_watchdog_defer``：pluggy 会在
    ``register()`` 时立即回放插件的 ``pytest_configure``，若不推迟，看门狗
    会在抢全量锁之前启动（``LOCK_WAIT`` 很长时误判为会话挂起）。
    """
    global _watchdog
    if getattr(config, "_csv_plot_watchdog_installed", False):
        return
    if getattr(config, "_csv_plot_watchdog_defer", False):
        return
    config._csv_plot_watchdog_installed = True
    if not _is_controller(config) or not _xdist_active(config):
        return
    if getattr(config.option, "collectonly", False):
        return
    threshold = _watchdog_seconds()
    if threshold <= 0:
        return
    if config.getvalue("dist") == "loadfile" and not _patch_applicable(
        config
    ):
        print(
            "[pytest-xdist-fix] 当前 pytest-xdist 版本为 "
            f"{_xdist_version() or '<未知>'}，不是 {PATCHED_XDIST_VERSION}；"
            "已跳过调度器回补，请确认上游是否已修复。",
            file=sys.stderr,
            flush=True,
        )
    _watchdog = _SessionWatchdog(config, threshold)
    _watchdog.start()


def touch() -> None:
    if _watchdog is not None:
        _watchdog.touch()


def stop() -> None:
    if _watchdog is not None:
        _watchdog.stop()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config) -> None:
    install(config)


def pytest_collection_finish(session) -> None:
    touch()


def pytest_xdist_node_collection_finished(node, ids) -> None:
    """每个 worker collection 完成都算活动：长 collection 不触发看门狗。"""
    touch()


def pytest_runtest_logreport(report) -> None:
    touch()


def pytest_unconfigure(config) -> None:
    stop()
