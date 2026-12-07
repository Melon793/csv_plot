"""B6 高清 PNG 剪贴板：MIME、DPI、取消与 Office 提示。"""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QMimeData, QThread
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QWidget
from shiboken6 import isValid

from src.core.export_math import pixels_per_meter_to_dpi
from src.core.export_models import (
    CanvasPreset,
    CanvasSpec,
    ClipboardCommitResult,
    CommitStatus,
    ExportAction,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    RasterBudget,
    Size2D,
)
from src.core.export_png import parse_png
from src.ui.export import export_worker
from src.ui.export.export_controller import ExportController
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.output_panel import OutputPanel
from tests.fixtures.data_factory import make_export_snapshot
from tests.fixtures.waits import flush_deferred_deletes


def _canvas() -> CanvasSpec:
    return CanvasSpec(
        Size2D(20.0, 10.0),
        CanvasPreset.CUSTOM,
        LengthUnit.MM,
        True,
        PlotFrame(0.0, 0.0, 20.0, 10.0),
    )


def _clipboard_output(*, dpi: float = 96.0) -> OutputSpec:
    return OutputSpec(
        OutputFormat.PNG,
        ExportAction.CLIPBOARD,
        dpi=dpi,
    )


class FakeClipboard:
    def __init__(self) -> None:
        self.mime: QMimeData | None = None
        self.calls = 0
        self.threads = []
        self.on_set = None

    def setMimeData(self, mime: QMimeData) -> None:
        self.threads.append(QThread.currentThread())
        self.mime = mime
        self.calls += 1
        if self.on_set is not None:
            self.on_set()


@pytest.fixture(autouse=True)
def reset_service(qapp, monkeypatch):
    preferences = {"raw": "", "sync_ok": True}
    settings = SimpleNamespace(
        get_value=lambda _key, default=None: preferences["raw"] or default,
        set_value=lambda _key, value: preferences.__setitem__("raw", value),
        sync=lambda: preferences["sync_ok"],
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: settings)
    ExportWorkbenchService._reset_for_tests()
    yield
    ExportWorkbenchService._reset_for_tests()
    flush_deferred_deletes()


@pytest.fixture
def make_controller(monkeypatch):
    def capture(_source, *, revision, capture_reason):
        return make_export_snapshot(
            revision=revision,
            snapshot_id=f"snapshot-{revision}",
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    controllers = []
    sources = []

    def create():
        source = QWidget()
        controller = ExportController()
        controller.capture(source)
        controllers.append(controller)
        sources.append(source)
        return controller

    yield create
    for controller in controllers:
        if isValid(controller):
            controller.shutdown()
    for source in sources:
        source.deleteLater()


def test_clipboard_matches_file_png_and_preserves_image_dpi(
    qapp, qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    clipboard = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    controller = make_controller()
    finished = []
    controller.task_finished.connect(finished.append)

    task = controller.start_export(_canvas(), _clipboard_output(dpi=300.0))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)

    assert task.output.action == ExportAction.CLIPBOARD
    assert finished[0][0].status == CommitStatus.COMMITTED
    assert clipboard.calls == 1
    assert clipboard.mime is not None
    png_data = bytes(clipboard.mime.data("image/png"))
    parsed = parse_png(png_data)
    assert (parsed.width, parsed.height) == (236, 118)
    assert parsed.has_srgb
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_x) == pytest.approx(
        300.0, abs=0.02
    )
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_y) == pytest.approx(
        300.0, abs=0.02
    )
    image = clipboard.mime.imageData()
    assert isinstance(image, QImage)
    assert (image.width(), image.height()) == (parsed.width, parsed.height)
    assert pixels_per_meter_to_dpi(image.dotsPerMeterX()) == pytest.approx(
        300.0, abs=0.02
    )
    assert pixels_per_meter_to_dpi(image.dotsPerMeterY()) == pytest.approx(
        300.0, abs=0.02
    )

    target = tmp_path / "Demo.png"
    controller.start_export(
        _canvas(),
        OutputSpec(
            OutputFormat.PNG,
            ExportAction.FILE,
            dpi=300.0,
            target_path=target,
        ),
    )
    qtbot.waitUntil(lambda: len(finished) == 2, timeout=5000)
    assert finished[1][0].status == CommitStatus.COMMITTED
    assert target.read_bytes() == png_data
    assert not list(tmp_path.glob(".Demo.*.tmp"))
    controller.shutdown()


@pytest.mark.parametrize("invalidate", ["cancel", "close", "refresh"])
def test_invalidated_clipboard_task_never_replaces_previous_image(
    qapp, qtbot, monkeypatch, make_controller, invalidate
) -> None:
    clipboard = FakeClipboard()
    previous = QMimeData()
    previous.setImageData(QImage(2, 2, QImage.Format.Format_ARGB32))
    previous.setData("image/png", b"previous")
    clipboard.mime = previous
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    controller = make_controller()
    finished = []
    cleaned = []
    controller.task_finished.connect(finished.append)
    controller.task_cleaned.connect(cleaned.append)
    entered = threading.Event()
    release = threading.Event()
    real_encode = export_worker.ExportWorker._encode_png

    def blocked_encode(request):
        entered.set()
        assert release.wait(5.0)
        return real_encode(request)

    monkeypatch.setattr(
        export_worker.ExportWorker, "_encode_png", staticmethod(blocked_encode)
    )
    controller.start_export(_canvas(), _clipboard_output())
    assert entered.wait(2.0)
    getattr(controller, invalidate)()
    release.set()

    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    qtbot.waitUntil(
        lambda: not controller._lifetimes and not controller._lifetimes_by_task,
        timeout=5000,
    )
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert clipboard.calls == 0
    assert clipboard.mime is previous
    assert bytes(clipboard.mime.data("image/png")) == b"previous"
    controller.shutdown()


def test_clipboard_commit_blocks_reentrant_export(
    qapp, qtbot, monkeypatch, make_controller
) -> None:
    clipboard = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    controller = make_controller()
    finished = []
    controller.task_finished.connect(finished.append)
    reentrant_errors = []

    def try_reentrant_export() -> None:
        try:
            controller.start_export(_canvas(), _clipboard_output())
        except RuntimeError as exc:
            reentrant_errors.append(str(exc))

    clipboard.on_set = try_reentrant_export
    controller.start_export(_canvas(), _clipboard_output())
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)

    assert reentrant_errors == ["正在提交导出结果，请稍后再导出"]
    assert finished[0][0].status == CommitStatus.COMMITTED
    assert clipboard.calls == 1
    assert not controller.busy
    controller.shutdown()


def test_cancel_during_clipboard_commit_emits_one_terminal_result(
    qapp, qtbot, monkeypatch, make_controller
) -> None:
    clipboard = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    controller = make_controller()
    finished = []
    controller.task_finished.connect(finished.append)
    reentrant_errors = []

    def cancel_during_commit() -> None:
        controller.cancel()
        try:
            controller.start_export(_canvas(), _clipboard_output())
        except RuntimeError as exc:
            reentrant_errors.append(str(exc))

    clipboard.on_set = cancel_during_commit
    controller.start_export(_canvas(), _clipboard_output())
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)

    assert len(finished) == 1
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert reentrant_errors == ["正在提交导出结果，请稍后再导出"]
    assert clipboard.calls == 1
    assert not controller.busy
    controller.shutdown()


def test_clipboard_worker_failure_keeps_previous_image(
    qapp, qtbot, monkeypatch, make_controller
) -> None:
    clipboard = FakeClipboard()
    previous = QMimeData()
    previous.setData("image/png", b"previous")
    clipboard.mime = previous
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    controller = make_controller()
    finished = []
    controller.task_finished.connect(finished.append)

    def fail_encode(_request):
        raise RuntimeError("编码失败")

    monkeypatch.setattr(
        export_worker.ExportWorker, "_encode_png", staticmethod(fail_encode)
    )
    controller.start_export(_canvas(), _clipboard_output())
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)

    assert finished[0][0].status == CommitStatus.FAILED
    assert "编码失败" in finished[0][0].error
    assert clipboard.calls == 0
    assert clipboard.mime is previous
    controller.shutdown()


def test_clipboard_rejects_svg_and_runs_encoding_off_gui_thread(
    qapp, qtbot, monkeypatch, make_controller
) -> None:
    clipboard = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    controller = make_controller()
    with pytest.raises(ValueError, match="剪贴板"):
        controller.start_export(
            _canvas(),
            OutputSpec(OutputFormat.SVG, ExportAction.CLIPBOARD),
        )

    worker_threads = []
    real_encode = export_worker.ExportWorker._encode_png

    def record_thread(request):
        worker_threads.append(QThread.currentThread())
        return real_encode(request)

    monkeypatch.setattr(
        export_worker.ExportWorker, "_encode_png", staticmethod(record_thread)
    )
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _clipboard_output())
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)

    assert worker_threads
    assert worker_threads[0] is not QApplication.instance().thread()
    assert clipboard.calls == 1
    assert clipboard.threads == [QApplication.instance().thread()]
    controller.shutdown()


@pytest.mark.parametrize("width", [1400, 900])
def test_copy_button_uses_png_and_shows_collapsible_office_notice(
    qapp, qtbot, monkeypatch, width
) -> None:
    def capture(_source, *, revision, capture_reason):
        return make_export_snapshot(
            revision=revision,
            snapshot_id=f"snapshot-{revision}",
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    clipboard = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.resize(width, 900)
    wb.show()
    qapp.processEvents()
    assert wb.canvas_host.width() == wb.width()
    assert not hasattr(wb, "right_panel")
    wb.output_panel.load_format(OutputFormat.SVG.value)
    wb.output_panel.load_dpi(220.0)
    budget = RasterBudget(pixel_limit=45_000_000, headroom_ratio=1.4)
    wb.output_panel.set_budget(budget)
    started = []
    service.controller.task_started.connect(started.append)
    notice = wb.output_panel.office_notice
    assert not notice.isVisible()

    wb.ribbon.copy_button.click()
    qtbot.waitUntil(lambda: clipboard.calls == 1, timeout=5000)
    qtbot.waitUntil(lambda: not service.controller.busy, timeout=5000)

    parsed = parse_png(bytes(clipboard.mime.data("image/png")))
    assert started[0].output.budget == budget
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_x) == pytest.approx(
        220.0, abs=0.02
    )
    assert "已复制" in wb.status_bar.currentMessage()
    assert wb.ribbon.copy_button.isEnabled()
    assert notice.isVisible()
    assert not notice.header_button.isChecked()
    notice.header_button.setChecked(True)
    assert notice.content.isVisible()
    labels = notice.content.findChildren(QLabel)
    text = "\n".join(label.text() for label in labels)
    assert "高保真" in text
    assert "不压缩图像" in text
    assert "PNG" in text
    assert "300 DPI" in text
    assert "深色" in text
    assert "静态" in text
    assert "目标文稿" in text


def test_cancel_during_clipboard_commit_restores_service_ui(
    qapp, qtbot, monkeypatch
) -> None:
    def capture(_source, *, revision, capture_reason):
        return make_export_snapshot(
            revision=revision,
            snapshot_id=f"snapshot-{revision}",
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    clipboard = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: clipboard)
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.resize(1400, 900)
    wb.show()
    qapp.processEvents()
    clipboard.on_set = service.cancel_export

    wb.ribbon.copy_button.click()
    qtbot.waitUntil(lambda: clipboard.calls == 1, timeout=5000)
    qtbot.waitUntil(lambda: not service.controller.busy, timeout=5000)

    assert "复制已取消" in wb.status_bar.currentMessage()
    assert not wb._export_busy
    assert service._cancel_export_button is None


def test_stale_completion_does_not_clear_new_busy_state(qapp) -> None:
    service = ExportWorkbenchService.get_instance()
    wb = service.open(None)
    controller = service.controller
    wb.set_export_busy(True)
    try:
        service._controller = SimpleNamespace(busy=True)
        service._on_export_finished(
            service._controller,
            (
                ClipboardCommitResult(
                    OutputFormat.PNG,
                    CommitStatus.COMMITTED,
                ),
            ),
        )
        assert wb._export_busy
    finally:
        service._controller = controller
        wb.set_export_busy(False)


def test_stale_controller_finished_does_not_touch_new_session_ui(qapp) -> None:
    service = ExportWorkbenchService.get_instance()
    wb = service.open(None)
    wb.set_export_busy(True)
    try:
        stale_controller = SimpleNamespace(busy=False)
        service._on_export_finished(
            stale_controller,
            (
                ClipboardCommitResult(
                    OutputFormat.PNG,
                    CommitStatus.COMMITTED,
                ),
            ),
        )
        # 身份不匹配的迟到结果不能恢复新会话的忙碌态。
        assert wb._export_busy
    finally:
        wb.set_export_busy(False)


def test_file_export_success_also_reveals_office_notice(
    qapp, qtbot, tmp_path, monkeypatch
) -> None:
    def capture(_source, *, revision, capture_reason):
        return make_export_snapshot(
            revision=revision,
            snapshot_id=f"snapshot-{revision}",
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    target = tmp_path / "Demo.png"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_args: (str(target), "PNG 图像 (*.png)")),
    )
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    wb.resize(1400, 900)
    wb.show()
    qapp.processEvents()
    assert not wb.output_panel.office_notice.isVisible()

    wb.ribbon.export_button.click()
    qtbot.waitUntil(lambda: not service.controller.busy, timeout=5000)

    assert target.exists()
    assert wb.output_panel.office_notice.isVisible()
    assert "已导出" in wb.status_bar.currentMessage()


def test_office_notice_dismissal_persists_across_workbench_recreation(
    qapp, qtbot, monkeypatch
) -> None:
    preferences = {"raw": "", "sync_ok": True}
    settings = SimpleNamespace(
        get_value=lambda _key, default=None: preferences["raw"] or default,
        set_value=lambda _key, value: preferences.__setitem__("raw", value),
        sync=lambda: preferences["sync_ok"],
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: settings)

    def capture(_source, *, revision, capture_reason):
        return make_export_snapshot(
            revision=revision,
            snapshot_id=f"snapshot-{revision}",
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    source = QWidget()
    qtbot.addWidget(source)
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    notice = wb.output_panel.office_notice
    notice.show_notice()
    notice.dismiss_check.setChecked(True)
    assert not notice.isVisible()
    assert json.loads(preferences["raw"])["office_notice_dismissed"] is True

    ExportWorkbenchService._reset_for_tests()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(source)
    assert wb.output_panel.office_notice.is_dismissed
    wb.output_panel.office_notice.show_notice()
    assert not wb.output_panel.office_notice.isVisible()


def test_output_panel_copy_budget_is_independent_of_svg_selection(qtbot) -> None:
    panel = OutputPanel()
    qtbot.addWidget(panel)
    panel.set_canvas(replace(_canvas(), size=Size2D(500.0, 500.0)))
    panel.load_format(OutputFormat.SVG.value)
    panel.load_dpi(2400.0)
    assert panel.can_copy is False
    panel.load_dpi(150.0)
    assert panel.can_copy is True
