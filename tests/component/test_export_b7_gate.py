"""P0-B：导出结果失效竞态回归门（late-result / 提交前失效）。

标注黄金用例已随标注体系移除；本文件保留与标注无关的两个失效门：
worker 迟到结果与 GUI 提交前失效都必须终态取消、不落盘、不污染剪贴板。
"""

from __future__ import annotations

from dataclasses import replace
import threading

import pytest
from PySide6.QtCore import QMimeData
from PySide6.QtWidgets import QApplication, QWidget
from shiboken6 import isValid

from src.core.export_models import (
    CanvasPreset,
    CanvasSpec,
    CommitStatus,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    Size2D,
)
from src.ui.export import export_worker
from src.ui.export.export_controller import ExportController
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp")
_CONTROLLERS = []
_RELEASES = []


def _new_controller() -> ExportController:
    controller = ExportController()
    _CONTROLLERS.append(controller)
    return controller


@pytest.fixture(autouse=True)
def _cleanup_controllers(qapp):
    yield
    for release in _RELEASES:
        release.set()
    for controller in _CONTROLLERS:
        if isValid(controller):
            controller.shutdown()
    _CONTROLLERS.clear()
    _RELEASES.clear()


def _canvas() -> CanvasSpec:
    return CanvasSpec(
        # 本文件断言 96DPI 物理尺寸；样式缩放另测。
        scale_styles=False,
        size=Size2D(101.6, 57.15),
        preset=CanvasPreset.CUSTOM,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=PlotFrame(0.0, 0.0, 101.6, 57.15),
        margin_mm=0.0,
    )


@pytest.mark.parametrize("format", [OutputFormat.PNG, OutputFormat.SVG, "clipboard"])
@pytest.mark.parametrize("operation", ["cancel", "refresh", "close"])
def test_all_output_paths_reject_late_results_after_invalidation(
    qtbot, tmp_path, monkeypatch, format, operation
) -> None:
    snapshot = make_export_snapshot()
    refreshed = make_export_snapshot(revision=2)
    source = QWidget()
    controller = _new_controller()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(
            lambda _source, *, revision, capture_reason: (
                snapshot if revision == 1 else refreshed
            )
        ),
    )
    controller.capture(source)
    entered = threading.Event()
    release = threading.Event()
    _RELEASES.append(release)
    action = ExportAction.CLIPBOARD if format == "clipboard" else ExportAction.FILE
    output_format = OutputFormat.PNG if format == "clipboard" else format
    target = tmp_path / (
        "Demo.png" if output_format == OutputFormat.PNG else "Demo.svg"
    )
    target.write_bytes(b"old-target")
    output = OutputSpec(
        output_format,
        action,
        dpi=96.0,
        target_path=None if action == ExportAction.CLIPBOARD else target,
    )
    if action == ExportAction.CLIPBOARD:
        previous = QMimeData()
        previous.setData("image/png", b"previous-image")

        class FakeClipboard:
            def setMimeData(self, mime: QMimeData) -> None:
                nonlocal previous
                previous = mime

        monkeypatch.setattr(
            QApplication.instance(), "clipboard", lambda: FakeClipboard()
        )
        real_encode = export_worker.ExportWorker._encode_png

        def blocked_encode(worker, request):
            entered.set()
            assert release.wait(5.0)
            return real_encode(worker, request)

        monkeypatch.setattr(export_worker.ExportWorker, "_encode_png", blocked_encode)
    else:
        real_write = export_worker.write_temp_bytes

        def blocked_write(path, data):
            entered.set()
            assert release.wait(5.0)
            return real_write(path, data)

        monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)

    finished = []
    cleaned = []
    controller.task_finished.connect(finished.append)
    controller.task_cleaned.connect(cleaned.append)
    controller.start_export(_canvas(), output)
    assert entered.wait(2.0)
    if operation == "cancel":
        controller.cancel()
    elif operation == "refresh":
        assert controller.refresh().revision == 2
    else:
        controller.close()
    qtbot.waitUntil(lambda: bool(finished), timeout=1000)
    assert finished[-1][0].status == CommitStatus.CANCELLED
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    qtbot.waitUntil(lambda: not controller.busy, timeout=1000)
    assert target.read_bytes() == b"old-target"
    assert not list(tmp_path.glob(".*.tmp"))
    if action == ExportAction.CLIPBOARD:
        assert bytes(previous.data("image/png")) == b"previous-image"
    if isValid(controller):
        controller.shutdown()


@pytest.mark.parametrize("format", [OutputFormat.PNG, OutputFormat.SVG, "clipboard"])
@pytest.mark.parametrize("operation", ["cancel", "refresh", "close"])
def test_invalidation_after_worker_success_before_gui_commit_is_terminal_once(
    qtbot, tmp_path, monkeypatch, format, operation
) -> None:
    snapshot = make_export_snapshot()
    source = QWidget()
    controller = _new_controller()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(
            lambda _source, *, revision, capture_reason: (
                snapshot if revision == 1 else make_export_snapshot(revision=2)
            )
        ),
    )
    controller.capture(source)
    action = ExportAction.CLIPBOARD if format == "clipboard" else ExportAction.FILE
    output_format = OutputFormat.PNG if format == "clipboard" else format
    target = tmp_path / (
        "Demo.png" if output_format == OutputFormat.PNG else "Demo.svg"
    )
    target.write_bytes(b"old-target")
    output = OutputSpec(
        output_format,
        action,
        dpi=96.0,
        target_path=None if action == ExportAction.CLIPBOARD else target,
    )
    previous = QMimeData()
    previous.setData("image/png", b"previous-image")

    class FakeClipboard:
        def setMimeData(self, mime: QMimeData) -> None:
            nonlocal previous
            previous = mime

    monkeypatch.setattr(QApplication.instance(), "clipboard", lambda: FakeClipboard())
    prepared = threading.Event()
    real_run = export_worker.ExportWorker.run

    def completed_run(worker, request):
        real_run(worker, request)
        prepared.set()

    monkeypatch.setattr(export_worker.ExportWorker, "run", completed_run)
    finished = []
    cleaned = []
    controller.task_finished.connect(finished.append)
    controller.task_cleaned.connect(cleaned.append)
    controller.start_export(_canvas(), output)
    # 主线程不处理事件，确保成功结果只排在 GUI 队列中、尚未提交。
    assert prepared.wait(2.0)
    if operation == "cancel":
        controller.cancel()
    elif operation == "refresh":
        assert controller.refresh().revision == 2
    else:
        controller.close()
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=1000)
    qtbot.waitUntil(lambda: len(cleaned) == 1, timeout=1000)
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    assert bytes(previous.data("image/png")) == b"previous-image"
    assert not list(tmp_path.glob(".*.tmp"))
