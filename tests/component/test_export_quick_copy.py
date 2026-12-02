"""QuickPageCopy：偏好映射、边界与控制器生命周期。"""

from __future__ import annotations

import threading

import pytest
from PySide6.QtCore import QMimeData
from shiboken6 import isValid

from src.core.export_models import (
    CanvasPreset,
    ExportScope,
    OutputFormat,
    RasterBudget,
)
from src.core.export_settings import (
    ExportPreferences,
    export_preferences_to_json,
)
from src.ui.export import export_worker
from src.ui.export.export_controller import ExportController
from src.ui.export.quick_copy import QuickPageCopy
from src.ui.export.snapshot_service import SnapshotCaptureError
from tests.fixtures.data_factory import make_export_snapshot
from tests.fixtures.waits import flush_deferred_deletes


class FakeClipboard:
    def __init__(self) -> None:
        self.mime: QMimeData | None = None
        self.calls = 0

    def setMimeData(self, mime: QMimeData) -> None:
        self.mime = mime
        self.calls += 1


class FakeSettings:
    def __init__(self, raw: str = "") -> None:
        self.raw = raw
        self.writes: list[str] = []

    def get_value(self, _key, default=None):
        return self.raw or default

    def set_value(self, _key, value) -> None:
        self.raw = value
        self.writes.append(value)

    def sync(self) -> bool:
        return True


@pytest.fixture
def settings(monkeypatch):
    holder = FakeSettings()
    monkeypatch.setattr("src.ui.export.quick_copy.AppSettings", lambda: holder)
    return holder


@pytest.fixture
def clipboard(qapp, monkeypatch):
    holder = FakeClipboard()
    monkeypatch.setattr(qapp, "clipboard", lambda: holder)
    return holder


@pytest.fixture
def quick(qapp):
    instance = QuickPageCopy()
    yield instance
    instance.shutdown()
    instance.deleteLater()
    flush_deferred_deletes()


@pytest.fixture
def captured(monkeypatch):
    calls: list[ExportScope] = []

    def capture(self, source, *, scope=ExportScope.CURRENT_PLOT, **kwargs):
        calls.append(scope)
        self._snapshot = make_export_snapshot()
        return self._snapshot

    monkeypatch.setattr(ExportController, "capture", capture)
    return calls


def _record(quick: QuickPageCopy):
    finished: list[tuple] = []
    started: list[str] = []
    quick.finished.connect(lambda *args: finished.append(args))
    quick.started.connect(started.append)
    return finished, started


def _wait(finished, qtbot, timeout=5000):
    qtbot.waitUntil(lambda: bool(finished), timeout=timeout)
    return finished


def _preferences(**overrides) -> str:
    return export_preferences_to_json(ExportPreferences(**overrides))


def test_copy_uses_saved_preferences(qapp, qtbot, quick, settings, clipboard, captured):
    settings.raw = _preferences(dpi=200.0)
    finished, started = _record(quick)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    ok, message, cancelled = finished[0]
    assert ok is True
    assert cancelled is False
    assert "200 DPI" in message
    assert "×" in message
    assert "透明背景" in message
    assert "使用默认参数" not in message
    assert started and "200 DPI" in started[0]
    assert captured == [ExportScope.VISIBLE_PAGE]
    assert clipboard.calls == 1
    assert clipboard.mime is not None
    assert clipboard.mime.hasFormat("image/png")


def test_svg_preference_still_exports_png(
    qapp, qtbot, quick, settings, clipboard, captured
):
    settings.raw = _preferences(format=OutputFormat.SVG)
    finished, _started = _record(quick)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    ok, message, _cancelled = finished[0]
    assert ok is True
    assert "SVG" not in message.upper()
    assert clipboard.calls == 1
    assert clipboard.mime.hasFormat("image/png")


def test_no_visible_plot_reports_error(qapp, qtbot, quick, settings, monkeypatch):
    settings.raw = _preferences()
    finished, started = _record(quick)

    def fail(self, source, *, scope=ExportScope.CURRENT_PLOT, **kwargs):
        raise SnapshotCaptureError("当前页没有可见子图")

    monkeypatch.setattr(ExportController, "capture", fail)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    ok, message, cancelled = finished[0]
    assert ok is False
    assert cancelled is False
    assert "当前页没有可见子图" in message
    assert started == []


def test_budget_exceeded_does_not_start_export(
    qapp, qtbot, quick, settings, captured, monkeypatch
):
    settings.raw = _preferences(
        preset=CanvasPreset.PPT_16_9,
        budget=RasterBudget(pixel_limit=1),
    )
    finished, started = _record(quick)
    started_calls: list[object] = []

    def fail_start(self, canvas, output, **kwargs):
        started_calls.append(canvas)
        raise AssertionError("超预算时不应启动导出")

    monkeypatch.setattr(ExportController, "start_export", fail_start)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    ok, message, cancelled = finished[0]
    assert ok is False
    assert cancelled is False
    assert "预算" in message
    assert started_calls == []
    assert started == []


def test_second_start_while_busy_is_rejected(
    qapp, quick, settings, clipboard, captured, monkeypatch
):
    settings.raw = _preferences()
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

    try:
        assert quick.start(object()) is True
        assert entered.wait(5.0)
        assert quick.busy is True
        assert quick.start(object()) is False
    finally:
        release.set()
        quick.shutdown()


def test_cancel_reports_cancelled(
    qapp, qtbot, quick, settings, clipboard, captured, monkeypatch
):
    settings.raw = _preferences()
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
    finished, _started = _record(quick)

    try:
        assert quick.start(object()) is True
        assert entered.wait(5.0)
        quick.cancel()
        qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    finally:
        release.set()

    ok, message, cancelled = finished[0]
    assert ok is False
    assert cancelled is True
    assert message == "复制已取消"


def test_controller_is_disposed_after_finish(
    qapp, qtbot, quick, settings, clipboard, captured
):
    settings.raw = _preferences()
    finished, _started = _record(quick)

    assert quick.start(object()) is True
    controller = quick._controller
    assert controller is not None
    _wait(finished, qtbot)

    assert quick._controller is None
    flush_deferred_deletes()
    assert isValid(controller) is False


def test_default_preferences_are_flagged(
    qapp, qtbot, quick, settings, clipboard, captured
):
    settings.raw = ""
    finished, _started = _record(quick)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    ok, message, _cancelled = finished[0]
    assert ok is True
    assert "使用默认参数" in message


def test_start_export_failure_does_not_emit_started(
    qapp, qtbot, quick, settings, captured, monkeypatch
):
    settings.raw = _preferences()
    finished, started = _record(quick)

    def fail_start(self, canvas, output, **kwargs):
        raise RuntimeError("已有导出任务正在进行")

    monkeypatch.setattr(ExportController, "start_export", fail_start)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    ok, message, cancelled = finished[0]
    assert ok is False
    assert cancelled is False
    assert "已有导出任务正在进行" in message
    assert started == []


def test_shutdown_while_busy_does_not_emit_finished(
    qapp, quick, settings, clipboard, captured, monkeypatch
):
    settings.raw = _preferences()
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
    finished, _started = _record(quick)

    try:
        assert quick.start(object()) is True
        assert entered.wait(5.0)
        release.set()
        quick.shutdown()
    finally:
        release.set()

    flush_deferred_deletes()
    assert finished == []


def test_quick_copy_does_not_persist_settings(
    qapp, qtbot, quick, settings, clipboard, captured
):
    settings.raw = _preferences(dpi=200.0)
    finished, _started = _record(quick)

    assert quick.start(object()) is True
    _wait(finished, qtbot)

    assert settings.writes == []
