"""A2.5 最小导出会话：刷新/关闭/取消失效与迟到结果清理。"""

from __future__ import annotations

import errno
import gc
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QMimeData, QThread, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QGraphicsScene, QWidget
from shiboken6 import delete, isValid

from src.core.export_math import pixels_per_meter_to_dpi
from src.core.export_models import (
    CanvasPreset,
    CanvasSpec,
    CaptureReason,
    CommitStatus,
    CurveSnapshot,
    ExportAction,
    ExportSnapshot,
    ExportScope,
    ExportTask,
    LayoutSnapshot,
    LengthUnit,
    OutputFormat,
    OutputSpec,
    PlotFrame,
    PlotSnapshot,
    Size2D,
    SourceSignature,
)
from src.core.export_png import parse_png
from src.core.export_svg import parse_svg
from src.ui.export import export_worker
from src.ui.export.export_controller import ExportController, _TaskLifetime
from src.ui.export.renderer import CanvasPainter
from src.ui.export.snapshot_scene import SnapshotScene
from src.ui.export.snapshot_service import SnapshotCaptureError
from tests.fixtures.data_factory import make_export_snapshot


def _snapshot(revision: int = 1) -> ExportSnapshot:
    curve = CurveSnapshot(
        "curve-1",
        "signal_a",
        np.array([0.0, 1.0, 2.0]),
        np.array([1.0, 2.0, 1.5]),
    )
    plot = PlotSnapshot(
        "plot-1",
        (curve,),
        (0.0, 2.0),
        (0.0, 3.0),
    )
    signature = SourceSignature(
        1,
        ("curve-1",),
        (("plot-1", 0.0, 2.0, 0.0, 3.0),),
        (1, 1, (1.0,)),
        (320, 240),
    )
    return ExportSnapshot(
        f"snapshot-{revision}",
        revision,
        1,
        ExportScope.CURRENT_PLOT,
        (plot,),
        LayoutSnapshot(1, 1, (1.0,), ("plot-1",)),
        signature,
        CaptureReason.OPENED,
    )


def _canvas() -> CanvasSpec:
    return CanvasSpec(
        Size2D(20.0, 10.0),
        CanvasPreset.CUSTOM,
        LengthUnit.MM,
        True,
        PlotFrame(0.0, 0.0, 20.0, 10.0),
    )


def _output(
    target, *, dpi: float = 96.0, format=OutputFormat.PNG, action=ExportAction.FILE
) -> OutputSpec:
    return OutputSpec(
        format,
        action,
        dpi=dpi,
        target_path=target,
    )


def _install_capture(monkeypatch, snapshots=()):
    queued = list(snapshots)

    def capture(_source, *, revision, capture_reason):
        if revision != 1:
            assert capture_reason == CaptureReason.MANUAL_REFRESH
        if queued:
            return queued.pop(0)
        return _snapshot(revision)

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )


def _assert_no_temp(target) -> None:
    assert not list(target.parent.glob(f".{target.stem}.*.tmp"))


class _FakePage:
    """整页范围捕获用的最小页替身（不涉及真实绘图）。"""

    def __init__(self) -> None:
        self.widget = QWidget()
        self.disposed = False

    def visible_containers(self):
        return [self.widget]

    def flush_axis_width_sync(self, *, force: bool = False) -> None:
        return None


class _FakeSource:
    def __init__(self, page) -> None:
        self.plot_widget = SimpleNamespace(page=page)


@pytest.fixture
def make_controller():
    """即使断言失败，也先停掉 worker，避免 Qt 线程随测试对象回收而崩溃。"""

    controllers = []

    def create():
        controller = ExportController()
        controllers.append(controller)
        return controller

    yield create
    for controller in controllers:
        if isValid(controller):
            controller.shutdown()


def test_capture_flushes_page_axis_width_before_snapshot(
    qapp, make_controller, monkeypatch
):
    order = []
    page = SimpleNamespace(
        flush_axis_width_sync=lambda *, force=False: order.append("flush")
    )

    class FakeSource:
        plot_widget = SimpleNamespace(page=page)

    def capture(_source, *, revision, capture_reason):
        order.append("capture")
        return _snapshot(revision)

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    controller = make_controller()
    controller.capture(FakeSource())
    assert order == ["flush", "capture"]


def test_capture_tolerates_page_without_axis_width_flush(
    qapp, make_controller, monkeypatch
):
    _install_capture(monkeypatch)

    class FakeSource:
        plot_widget = SimpleNamespace(page=SimpleNamespace())

    controller = make_controller()
    snapshot = controller.capture(FakeSource())
    assert snapshot.revision == 1


def test_render_without_image_releases_task(
    qapp, tmp_path, make_controller, monkeypatch
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    monkeypatch.setattr(
        CanvasPainter, "render_png_image", lambda _self, **_kwargs: None
    )
    finished = []
    controller.task_finished.connect(finished.append)

    controller.start_export(_canvas(), _output(tmp_path / "Demo.png"))

    assert not controller.busy
    assert finished and finished[0][0].status == CommitStatus.CANCELLED


def test_export_runs_worker_off_gui_thread_and_commits_valid_png(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    source = QWidget()
    controller.capture(source)
    target = tmp_path / "Demo.png"
    worker_threads = []
    commit_threads = []
    real_write = export_worker.write_temp_bytes

    def record_write(path, data):
        worker_threads.append(QThread.currentThread())
        real_write(path, data)

    import src.ui.export.export_controller as controller_module

    real_commit = controller_module.commit_prepared_many

    def record_commit(files, *, is_current=None):
        commit_threads.append(QThread.currentThread())
        return real_commit(files, is_current=is_current)

    monkeypatch.setattr(export_worker, "write_temp_bytes", record_write)
    monkeypatch.setattr(controller_module, "commit_prepared_many", record_commit)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    results = finished[0]

    assert len(results) == 1
    assert results[0].status == CommitStatus.COMMITTED
    parsed = parse_png(target.read_bytes())
    assert (parsed.width, parsed.height) == (76, 38)
    assert parsed.has_srgb
    assert pixels_per_meter_to_dpi(parsed.pixels_per_meter_x) == pytest.approx(
        96.0, abs=0.02
    )
    assert worker_threads and worker_threads[0] is not QApplication.instance().thread()
    assert commit_threads == [QApplication.instance().thread()]
    _assert_no_temp(target)
    controller.shutdown()


def test_export_runs_worker_off_gui_thread_and_commits_valid_svg(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.svg"
    output = OutputSpec(
        OutputFormat.SVG,
        ExportAction.FILE,
        dpi=300.0,
        target_path=target,
        overwrite_existing=False,
    )
    worker_threads = []
    real_write = export_worker.write_temp_bytes

    def record_write(path, data):
        worker_threads.append(QThread.currentThread())
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", record_write)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), output)
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.COMMITTED
    info = parse_svg(target.read_bytes(), _canvas())
    assert info.has_path
    assert worker_threads and worker_threads[0] is not QApplication.instance().thread()
    _assert_no_temp(target)
    controller.shutdown()


@pytest.mark.parametrize(
    ("output_format", "action"),
    [
        (OutputFormat.PNG, ExportAction.FILE),
        (OutputFormat.SVG, ExportAction.FILE),
        (OutputFormat.PNG, ExportAction.CLIPBOARD),
    ],
)
def test_worker_starts_only_after_snapshot_scene_is_cleared(
    qtbot, tmp_path, monkeypatch, make_controller, output_format, action
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    scenes = []
    cleared_ids = []
    real_scene = SnapshotScene
    real_clear = QGraphicsScene.clear

    def record_scene(*args, **kwargs):
        scene = real_scene(*args, **kwargs)
        scenes.append(scene)
        return scene

    def record_clear(scene):
        real_clear(scene)
        cleared_ids.append(id(scene))

    monkeypatch.setattr("src.ui.export.export_controller.SnapshotScene", record_scene)
    monkeypatch.setattr(QGraphicsScene, "clear", record_clear)
    cleared_before_start = []
    real_start = _TaskLifetime.start

    def record_start(lifetime, request):
        cleared_before_start.append(id(scenes[0].scene) in cleared_ids)
        real_start(lifetime, request)

    # 只在 worker 的 I/O 处检查会漏掉“clear 被挪到线程启动之后”的回归。
    monkeypatch.setattr(_TaskLifetime, "start", record_start)
    worker_saw_cleared = []
    if action == ExportAction.CLIPBOARD:
        clipboard = QMimeData()

        class FakeClipboard:
            def setMimeData(self, mime: QMimeData) -> None:
                nonlocal clipboard
                clipboard = mime

        monkeypatch.setattr(
            QApplication.instance(), "clipboard", lambda: FakeClipboard()
        )
        real_encode = export_worker.ExportWorker._encode_png

        def record_clipboard(request):
            worker_saw_cleared.append(id(scenes[0].scene) in cleared_ids)
            return real_encode(request)

        monkeypatch.setattr(
            export_worker.ExportWorker, "_encode_png", staticmethod(record_clipboard)
        )
    else:
        real_write = export_worker.write_temp_bytes

        def record_write(path, data):
            worker_saw_cleared.append(id(scenes[0].scene) in cleared_ids)
            real_write(path, data)

        monkeypatch.setattr(export_worker, "write_temp_bytes", record_write)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(
        _canvas(),
        _output(
            None if action == ExportAction.CLIPBOARD else tmp_path / "Demo.out",
            format=output_format,
            action=action,
        ),
    )
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.COMMITTED, finished[0][0].error
    assert cleared_before_start == [True]
    assert worker_saw_cleared == [True]
    controller.shutdown()


def test_export_freezes_preview_ranges_and_renders_them_to_png(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    canvas = _canvas()
    target = tmp_path / "current-view.png"
    output = _output(target)
    ranges = {"plot-1": (0.5, 1.5, 0.75, 1.75)}
    expected_scene = SnapshotScene(
        controller.snapshot,
        canvas,
        include_elements=output.include_elements,
        view_ranges=ranges,
    )
    expected = CanvasPainter(expected_scene, canvas, output).render_png_image()
    x_range, y_range = expected_scene.plot_items["plot-1"].getViewBox().viewRange()
    assert x_range == pytest.approx(ranges["plot-1"][:2])
    assert y_range == pytest.approx(ranges["plot-1"][2:])
    original = CanvasPainter(
        SnapshotScene(
            controller.snapshot, canvas, include_elements=output.include_elements
        ),
        canvas,
        output,
    ).render_png_image()
    assert expected != original, "测试范围必须产生不同的画面"

    rendered = []
    real_render = CanvasPainter.render_png_image

    def record_render(painter, **kwargs):
        image = real_render(painter, **kwargs)
        rendered.append(image)
        return image

    monkeypatch.setattr(CanvasPainter, "render_png_image", record_render)
    finished = []
    controller.task_finished.connect(finished.append)
    task = controller.start_export(canvas, output, view_ranges=ranges)
    ranges["plot-1"] = (0.0, 2.0, 0.0, 3.0)
    assert task.view_ranges == (("plot-1", 0.5, 1.5, 0.75, 1.75),)
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.COMMITTED

    actual = QImage()
    assert actual.loadFromData(target.read_bytes())
    assert len(rendered) == 1
    # QImage.loadFromData 会附带解码色彩空间等元数据，QImage.__eq__ 不等同
    # 像素相等；统一转换格式后按 ARGB 字节验证 PNG 未改变绘制结果。
    actual_rgba = actual.convertToFormat(QImage.Format.Format_RGBA8888)
    rendered_rgba = rendered[0].convertToFormat(QImage.Format.Format_RGBA8888)
    actual_pixels = np.frombuffer(actual_rgba.bits(), dtype=np.uint8).reshape(
        actual_rgba.height(), actual_rgba.bytesPerLine()
    )
    rendered_pixels = np.frombuffer(rendered_rgba.bits(), dtype=np.uint8).reshape(
        rendered_rgba.height(), rendered_rgba.bytesPerLine()
    )
    assert np.array_equal(
        actual_pixels[:, : actual_rgba.width() * 4],
        rendered_pixels[:, : rendered_rgba.width() * 4],
    ), "原子提交不得改变 GUI 绘制的 PNG 像素"
    assert rendered[0] != original, "导出不能退回快照打开时的旧范围"
    controller.shutdown()


@pytest.mark.parametrize(
    "ranges",
    [
        {},
        {"plot-1": (0.0, 2.0, 0.0, 3.0), "plot-extra": (0.0, 1.0, 0.0, 1.0)},
        {"plot-1": (float("nan"), 2.0, 0.0, 3.0)},
        {"plot-1": (2.0, 0.0, 0.0, 3.0)},
        {"plot-1": (0.0, 2.0, 3.0, 0.0)},
        {"plot-1": (0.0, 2.0, 0.0)},
    ],
)
def test_invalid_preview_ranges_are_rejected_before_export(
    qtbot, tmp_path, monkeypatch, make_controller, ranges
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "invalid.png"
    with pytest.raises(ValueError, match="预览范围"):
        controller.start_export(_canvas(), _output(target), view_ranges=ranges)
    assert not controller.busy
    assert not target.exists()
    controller.shutdown()


@pytest.mark.parametrize("operation", ["refresh", "cancel", "close"])
def test_invalidation_cancels_active_task_and_late_temp_is_cleaned(
    qtbot, tmp_path, monkeypatch, operation, make_controller
) -> None:
    _install_capture(monkeypatch, (_snapshot(1), _snapshot(2)))
    controller = make_controller()
    source = QWidget()
    first = controller.capture(source)
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    controller.start_export(_canvas(), _output(target))
    assert entered.wait(2.0)
    generation = controller.generation
    finished = []
    controller.task_finished.connect(finished.append)

    if operation == "refresh":
        second = controller.refresh()
        assert second.revision == 2
        assert controller.snapshot is second
    elif operation == "cancel":
        controller.cancel()
        assert controller.snapshot is first
    else:
        controller.close()
        assert controller.closed
        assert controller.snapshot is first
    qtbot.waitUntil(lambda: bool(finished), timeout=1000)
    results = finished[0]
    assert results[0].status == CommitStatus.CANCELLED
    assert controller.generation == generation + 1
    assert not controller.busy

    cleaned = []
    controller.task_cleaned.connect(cleaned.append)
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)
    controller.shutdown()


def test_source_destruction_keeps_old_snapshot_exportable_but_blocks_refresh(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    source = QWidget()
    snapshot = controller.capture(source)
    source_ref = weakref.ref(source)
    source.deleteLater()
    qtbot.waitUntil(lambda: not controller.source_available)
    del source
    gc.collect()
    assert source_ref() is None
    assert controller.snapshot is snapshot

    with pytest.raises(SnapshotCaptureError, match="旧快照仍可导出"):
        controller.refresh()
    target = tmp_path / "Demo.png"
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    results = finished[0]
    assert results[0].status == CommitStatus.COMMITTED
    assert parse_png(target.read_bytes()).width == 76
    controller.shutdown()


def test_failed_refresh_preserves_snapshot_and_invalidates_active_task(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    source = QWidget()
    snapshot = controller.capture(source)
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    controller.start_export(_canvas(), _output(target))
    assert entered.wait(2.0)
    finished = []
    controller.task_finished.connect(finished.append)

    def fail_capture(*_args, **_kwargs):
        raise SnapshotCaptureError("数据正在重载")

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(fail_capture),
    )
    with pytest.raises(SnapshotCaptureError, match="数据正在重载"):
        controller.refresh()
    assert controller.snapshot is snapshot
    qtbot.waitUntil(lambda: bool(finished), timeout=1000)
    results = finished[0]
    assert results[0].status == CommitStatus.CANCELLED
    cleaned = []
    controller.task_cleaned.connect(cleaned.append)
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)
    controller.shutdown()


def test_unexpected_capture_error_is_wrapped_for_display(
    make_controller, monkeypatch
) -> None:
    """捕获期的非预期异常应转成可展示的 SnapshotCaptureError（P2-04）。"""

    _install_capture(monkeypatch)
    controller = make_controller()
    source = QWidget()
    controller.capture(source)

    def boom(*_args, **_kwargs):
        raise ValueError("空数据曲线")

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(boom),
    )
    with pytest.raises(SnapshotCaptureError, match="导出快照捕获失败"):
        controller.refresh()


def test_change_scope_capture_failure_keeps_refresh_usable(
    monkeypatch, make_controller
) -> None:
    controller = make_controller()
    page = _FakePage()
    source = _FakeSource(page)

    def capture_page(_page, *, revision, capture_reason):
        return replace(_snapshot(revision), scope=ExportScope.VISIBLE_PAGE)

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_page",
        staticmethod(capture_page),
    )
    first = controller.capture(source, scope=ExportScope.VISIBLE_PAGE)
    assert controller.page() is page

    def fail_capture(*_args, **_kwargs):
        raise SnapshotCaptureError("切子图失败")

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(fail_capture),
    )
    with pytest.raises(SnapshotCaptureError, match="切子图失败"):
        controller.capture(source, scope=ExportScope.CURRENT_PLOT)

    # 失败的切范围不得丢掉旧快照依赖的页引用，刷新仍可自愈。
    assert controller.page() is page
    assert controller.snapshot is first
    refreshed = controller.refresh()
    assert refreshed.scope is ExportScope.VISIBLE_PAGE
    assert refreshed.revision == first.revision + 1


def test_refresh_visible_page_falls_back_to_source_page(
    monkeypatch, make_controller
) -> None:
    controller = make_controller()
    page = _FakePage()
    source = _FakeSource(page)

    def capture_page(_page, *, revision, capture_reason):
        return replace(_snapshot(revision), scope=ExportScope.VISIBLE_PAGE)

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_page",
        staticmethod(capture_page),
    )
    controller.capture(source, scope=ExportScope.VISIBLE_PAGE)
    controller._page_ref = None

    refreshed = controller.refresh()

    assert refreshed.scope is ExportScope.VISIBLE_PAGE
    assert controller.page() is page


@pytest.mark.parametrize("output_format", [OutputFormat.PNG, OutputFormat.SVG])
def test_disk_full_preserves_old_target_and_releases_task(
    qtbot, tmp_path, monkeypatch, make_controller, output_format
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / f"Demo.{output_format.value}"
    target.write_bytes(b"old-target")

    def fail_write(_path, _data):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(export_worker, "write_temp_bytes", fail_write)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target, format=output_format))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    qtbot.waitUntil(lambda: not controller._lifetimes, timeout=5000)
    results = finished[0]
    assert results[0].status == CommitStatus.FAILED
    assert "OSError" in results[0].error
    assert "No space left on device" in results[0].error
    assert not controller.busy
    assert not controller._lifetimes
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)
    controller.shutdown()


def test_temp_creation_permission_failure_preserves_target_and_releases_task(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")

    def fail_create(_path):
        raise PermissionError(errno.EACCES, "Permission denied", str(target))

    monkeypatch.setattr(export_worker, "create_temp_file", fail_create)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    qtbot.waitUntil(lambda: not controller._lifetimes, timeout=5000)
    result = finished[0][0]
    assert result.status == CommitStatus.FAILED
    assert "PermissionError" in result.error
    assert "Permission denied" in result.error
    assert not controller.busy
    assert not controller._lifetimes
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)
    controller.shutdown()


def test_invalid_svg_worker_validation_preserves_existing_target(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.svg"
    target.write_bytes(b"old-target")
    monkeypatch.setattr(
        CanvasPainter, "render_svg_bytes", lambda *_args, **_kwargs: b"<svg/>"
    )
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target, format=OutputFormat.SVG))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.FAILED
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)
    controller.shutdown()


def test_start_export_rejects_worker_thread_before_allocating_scene(
    tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())

    def unexpected_scene(*_args, **_kwargs):
        raise AssertionError("worker 不应创建快照场景")

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotScene", unexpected_scene
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            controller.start_export,
            _canvas(),
            _output(tmp_path / "Demo.png"),
        )
        with pytest.raises(RuntimeError, match="GUI 线程"):
            future.result()
    controller.shutdown()


def test_shutdown_drains_prepared_signal_and_removes_temp(
    tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    validated = threading.Event()
    real_run = export_worker.ExportWorker.run

    def record_run(worker, request):
        real_run(worker, request)
        # run() 返回前 prepared.emit 已完成；GUI 仍未处理该排队信号。
        validated.set()

    monkeypatch.setattr(export_worker.ExportWorker, "run", record_run)
    controller.start_export(_canvas(), _output(target))
    # 阻塞 GUI 事件循环，确保成功 prepared 已排队但尚未提交。
    assert validated.wait(2.0)
    controller.shutdown()
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


def test_shutdown_interrupts_blocked_worker_without_deadlock(
    tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    entered = threading.Event()
    release = threading.Event()

    def blocked_write(_path, _data):
        entered.set()
        release.wait(5.0)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    controller.start_export(_canvas(), _output(target))
    assert entered.wait(2.0)
    timer = threading.Timer(0.05, release.set)
    timer.start()
    try:
        controller.shutdown()
    finally:
        timer.cancel()
        release.set()
    assert controller.closed
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


def test_refresh_reentry_cannot_start_export_with_old_snapshot(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch, (_snapshot(1), _snapshot(2)))
    controller = make_controller()
    source = QWidget()
    controller.capture(source)
    old_target = tmp_path / "Old.png"
    old_target.write_bytes(b"old-target")
    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_old_write(path, data):
        if ".Old." in path.name:
            entered.set()
            assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_old_write)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(old_target))
    assert entered.wait(2.0)
    reentry_errors = []

    def try_reentry(_results):
        try:
            controller.start_export(_canvas(), _output(tmp_path / "Reentry.png"))
        except RuntimeError as exc:
            reentry_errors.append(str(exc))

    controller.task_finished.connect(try_reentry)
    cleaned = []
    controller.task_cleaned.connect(cleaned.append)
    try:
        refreshed = controller.refresh()
        assert refreshed.revision == 2
        assert controller.snapshot is refreshed
        assert reentry_errors == ["正在刷新导出快照，请稍后再导出"]
        assert old_target.read_bytes() == b"old-target"
    finally:
        release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    assert not controller.busy
    assert old_target.read_bytes() == b"old-target"
    assert not (tmp_path / "Reentry.png").exists()
    _assert_no_temp(old_target)

    controller.task_finished.disconnect(try_reentry)
    new_target = tmp_path / "New.png"
    controller.start_export(_canvas(), _output(new_target))
    qtbot.waitUntil(lambda: len(finished) >= 2, timeout=5000)
    assert finished[-1][0].status == CommitStatus.COMMITTED
    assert parse_png(new_target.read_bytes()).width == 76
    assert old_target.read_bytes() == b"old-target"
    _assert_no_temp(old_target)


def test_retired_worker_does_not_clear_new_task_or_commit_old_temp(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    old_target = tmp_path / "Old.png"
    old_target.write_bytes(b"old-target")
    new_target = tmp_path / "New.png"
    entered = threading.Event()
    new_entered = threading.Event()
    release = threading.Event()
    new_release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_old_write(path, data):
        if ".Old." in path.name:
            entered.set()
            assert release.wait(5.0)
        elif ".New." in path.name:
            new_entered.set()
            assert new_release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_old_write)
    old_task = controller.start_export(_canvas(), _output(old_target))
    assert entered.wait(2.0)
    controller.cancel()
    new_task = controller.start_export(_canvas(), _output(new_target))
    cleaned = []
    controller.task_cleaned.connect(cleaned.append)
    finished = []
    controller.task_finished.connect(finished.append)
    assert new_entered.wait(2.0)
    release.set()
    qtbot.waitUntil(lambda: bool(cleaned), timeout=5000)
    assert cleaned == [old_task]
    assert cleaned[0].task_id != new_task.task_id
    assert controller.busy
    assert old_target.read_bytes() == b"old-target"
    assert not new_target.exists()
    _assert_no_temp(old_target)

    new_release.set()
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.COMMITTED
    assert parse_png(new_target.read_bytes()).width == 76
    assert old_target.read_bytes() == b"old-target"
    _assert_no_temp(old_target)


def test_worker_base_exception_reports_failure_and_releases_task(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")

    def fail_validation(_path):
        raise BaseException("injected fatal")

    monkeypatch.setattr(export_worker, "_validate_png", fail_validation)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    assert finished[0][0].status == CommitStatus.FAILED
    assert "BaseException" in finished[0][0].error
    assert not controller.busy
    assert not controller._lifetimes
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


def test_worker_cleanup_failure_still_reports_original_failure_and_exits(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")

    def fail_write(_path, _data):
        raise OSError("disk full")

    def fail_cleanup(_path):
        raise PermissionError("cleanup denied")

    monkeypatch.setattr(export_worker, "write_temp_bytes", fail_write)
    monkeypatch.setattr("src.ui.export.file_commit.cleanup_temp", fail_cleanup)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    result = finished[0][0]
    assert result.status == CommitStatus.FAILED
    assert "disk full" in result.error
    assert "临时文件清理失败" in result.error
    assert "PermissionError" in result.error
    assert not controller.busy
    assert not controller._lifetimes
    assert target.read_bytes() == b"old-target"
    assert len(list(tmp_path.glob(".Demo.*.tmp"))) == 1


def test_worker_failure_flag_false_maps_to_failed(tmp_path) -> None:
    worker = export_worker.ExportWorker()
    events = []
    worker.prepared.connect(
        lambda _task, _files, error, cancelled: events.append((error, cancelled))
    )
    task = ExportTask(
        task_id="task-1",
        generation=1,
        snapshot_id="snapshot-1",
        canvas=_canvas(),
        output=_output(tmp_path / "Demo.png"),
    )
    worker._emit_failure(task, [], "OSError: disk full")
    assert events == [("OSError: disk full", False)]


def test_cancel_with_cleanup_failure_still_reports_cancelled(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    def fail_cleanup(_path):
        raise PermissionError("cleanup denied")

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    monkeypatch.setattr("src.ui.export.file_commit.cleanup_temp", fail_cleanup)
    finished = []
    controller.task_finished.connect(finished.append)
    task = controller.start_export(_canvas(), _output(target))
    assert entered.wait(2.0)

    # 直接请求 worker 线程中断，但保持任务仍是当前任务：模拟取消态经由
    # 真实 _TaskLifetime 转发链回到控制器。
    lifetime = controller._lifetimes_by_task[task.task_id]
    lifetime.thread.requestInterruption()
    release.set()

    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    result = finished[0][0]
    assert result.status == CommitStatus.CANCELLED
    assert "任务已取消" in result.error
    # 清理失败只追加详情，不得把取消态退化成失败态。
    assert "临时文件清理失败" in result.error
    assert not controller.busy
    controller.shutdown()


def test_commit_and_cleanup_failure_still_finish_task_with_both_errors(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")

    def fail_replace(_source, _target):
        raise PermissionError("replace denied")

    def fail_cleanup(_path):
        raise PermissionError("cleanup denied")

    monkeypatch.setattr("src.ui.export.file_commit.os.replace", fail_replace)
    monkeypatch.setattr("src.ui.export.file_commit.cleanup_temp", fail_cleanup)
    finished = []
    controller.task_finished.connect(finished.append)
    controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: bool(finished), timeout=5000)
    qtbot.waitUntil(lambda: not controller._lifetimes, timeout=5000)
    result = finished[0][0]
    assert result.status == CommitStatus.FAILED
    assert "replace denied" in result.error
    assert "cleanup denied" in result.error
    assert "临时文件清理失败" in result.error
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    assert len(list(tmp_path.glob(".Demo.*.tmp"))) == 1


def test_late_gui_cleanup_failure_does_not_block_thread_exit(
    qtbot, tmp_path, monkeypatch, caplog, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    prepared = threading.Event()
    real_run = export_worker.ExportWorker.run

    def record_run(worker, request):
        real_run(worker, request)
        prepared.set()

    monkeypatch.setattr(export_worker.ExportWorker, "run", record_run)
    controller.start_export(_canvas(), _output(target))
    assert prepared.wait(2.0)
    thread = controller._lifetimes[0].thread
    controller.cancel()

    def fail_cleanup(_path):
        raise PermissionError("cleanup denied")

    monkeypatch.setattr("src.ui.export.file_commit.cleanup_temp", fail_cleanup)
    cleaned = []
    controller.task_cleaned.connect(cleaned.append)
    qtbot.waitUntil(lambda: not isValid(thread) or not thread.isRunning(), timeout=5000)
    assert not controller._lifetimes
    assert cleaned == []
    assert target.read_bytes() == b"old-target"
    assert len(list(tmp_path.glob(".Demo.*.tmp"))) == 1
    assert "导出临时文件清理失败" in caplog.text


def test_controller_deletion_cancels_running_worker_and_cleans_temp(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    entered = threading.Event()
    release = threading.Event()
    real_write = export_worker.write_temp_bytes

    def blocked_write(path, data):
        entered.set()
        assert release.wait(5.0)
        real_write(path, data)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    controller.start_export(_canvas(), _output(target))
    assert entered.wait(2.0)
    lifetime = controller._lifetimes[0]
    thread = lifetime.thread
    # 保留 Python wrapper，只删除 C++ 对象，模拟会话先于 worker 销毁。
    delete(controller)
    release.set()
    qtbot.waitUntil(lambda: not isValid(thread) or not thread.isRunning(), timeout=5000)
    assert not isValid(thread)
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


def test_refresh_rejects_source_whose_cpp_object_is_already_deleted(
    qtbot, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    source = QWidget()
    snapshot = controller.capture(source)
    delete(source)
    assert not isValid(source)
    assert controller.source_available is False
    with pytest.raises(SnapshotCaptureError, match="旧快照仍可导出"):
        controller.refresh()
    assert controller.snapshot is snapshot


@pytest.mark.parametrize(
    "output_format", [OutputFormat.PNG, OutputFormat.SVG, "clipboard"]
)
def test_gui_render_failure_finishes_once_and_releases_task(
    qtbot, tmp_path, monkeypatch, make_controller, output_format
) -> None:
    snapshot = make_export_snapshot()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(lambda _source, *, revision, capture_reason: snapshot),
    )
    controller = make_controller()
    controller.capture(QWidget())
    action = (
        ExportAction.CLIPBOARD if output_format == "clipboard" else ExportAction.FILE
    )
    format = OutputFormat.PNG if output_format == "clipboard" else output_format
    target = tmp_path / ("Demo.png" if format == OutputFormat.PNG else "Demo.svg")
    target.write_bytes(b"old-target")
    output = OutputSpec(
        format,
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

    def fail_render(*_args, **_kwargs):
        raise OSError("render failed")

    if format == OutputFormat.SVG:
        monkeypatch.setattr(CanvasPainter, "render_svg_bytes", fail_render)
    else:
        monkeypatch.setattr(CanvasPainter, "render_png_image", fail_render)
    finished = []
    controller.task_finished.connect(finished.append)

    task = controller.start_export(_canvas(), output)

    assert task.task_id
    assert len(finished) == 1
    assert finished[0][0].status == CommitStatus.FAILED
    assert "render failed" in finished[0][0].error
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    assert bytes(previous.data("image/png")) == b"previous-image"
    _assert_no_temp(target)


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
def test_gui_render_base_exception_cleans_task_before_rethrow(
    qtbot, tmp_path, monkeypatch, make_controller, error_type
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")

    def interrupt_render(*_args, **_kwargs):
        raise error_type("render interrupted")

    monkeypatch.setattr(CanvasPainter, "render_png_image", interrupt_render)
    finished = []
    controller.task_finished.connect(finished.append)

    with pytest.raises(error_type, match="render interrupted"):
        controller.start_export(_canvas(), _output(target))

    assert len(finished) == 1
    assert finished[0][0].status == CommitStatus.FAILED
    assert error_type.__name__ in finished[0][0].error
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


@pytest.mark.parametrize(
    "output_format", [OutputFormat.PNG, OutputFormat.SVG, "clipboard"]
)
@pytest.mark.parametrize("phase", ["worker", "prepared", "commit"])
def test_source_destruction_never_invalidates_frozen_snapshot_task(
    qtbot, tmp_path, monkeypatch, make_controller, output_format, phase
) -> None:
    snapshot = make_export_snapshot()
    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(lambda _source, *, revision, capture_reason: snapshot),
    )
    controller = make_controller()
    source = QWidget()
    controller.capture(source)
    action = (
        ExportAction.CLIPBOARD if output_format == "clipboard" else ExportAction.FILE
    )
    format = OutputFormat.PNG if output_format == "clipboard" else output_format
    target = tmp_path / ("Demo.png" if format == OutputFormat.PNG else "Demo.svg")
    target.write_bytes(b"old-target")
    output = OutputSpec(
        format,
        action,
        dpi=96.0,
        target_path=None if action == ExportAction.CLIPBOARD else target,
    )
    previous = QMimeData()
    previous.setData("image/png", b"previous-image")

    class FakeClipboard:
        def setMimeData(self, mime: QMimeData) -> None:
            nonlocal previous
            if phase == "commit":
                delete(source)
            previous = mime

    monkeypatch.setattr(QApplication.instance(), "clipboard", lambda: FakeClipboard())
    entered = threading.Event()
    release = threading.Event()
    if phase == "worker":
        if action == ExportAction.CLIPBOARD:
            real_encode = export_worker.ExportWorker._encode_png

            def blocked_encode(worker, request):
                entered.set()
                assert release.wait(5.0)
                return real_encode(request)

            monkeypatch.setattr(
                export_worker.ExportWorker, "_encode_png", blocked_encode
            )
        else:
            real_write = export_worker.write_temp_bytes

            def blocked_write(path, data):
                entered.set()
                assert release.wait(5.0)
                real_write(path, data)

            monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    elif phase == "prepared":
        real_run = export_worker.ExportWorker.run

        def completed_run(worker, request):
            real_run(worker, request)
            entered.set()

        monkeypatch.setattr(export_worker.ExportWorker, "run", completed_run)
    else:
        import src.ui.export.export_controller as controller_module

        real_commit = controller_module.commit_prepared_many

        def delete_before_commit(files, *, is_current=None):
            delete(source)
            return real_commit(files, is_current=is_current)

        monkeypatch.setattr(
            controller_module, "commit_prepared_many", delete_before_commit
        )
    finished = []
    controller.task_finished.connect(finished.append)

    controller.start_export(_canvas(), output)
    if phase == "worker":
        assert entered.wait(2.0)
        delete(source)
        release.set()
    elif phase == "prepared":
        assert entered.wait(2.0)
        delete(source)
    qtbot.waitUntil(lambda: not controller.source_available, timeout=2000)
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=5000)

    assert finished[0][0].status == CommitStatus.COMMITTED, finished[0][0].error
    assert not controller.busy
    with pytest.raises(SnapshotCaptureError, match="旧快照仍可导出"):
        controller.refresh()
    if action == ExportAction.CLIPBOARD:
        assert bytes(previous.data("image/png")) != b"previous-image"
    else:
        assert target.read_bytes() != b"old-target"
    _assert_no_temp(target)


@pytest.mark.parametrize("output_format", [OutputFormat.PNG, OutputFormat.SVG])
@pytest.mark.parametrize("operation", ["cancel", "refresh", "close"])
def test_invalidation_during_gui_render_finishes_once(
    qtbot, tmp_path, monkeypatch, make_controller, output_format, operation
) -> None:
    _install_capture(monkeypatch, (_snapshot(1), _snapshot(2)))
    controller = make_controller()
    source = QWidget()
    first = controller.capture(source)
    target = tmp_path / (
        "Demo.png" if output_format == OutputFormat.PNG else "Demo.svg"
    )
    target.write_bytes(b"old-target")
    finished = []
    controller.task_finished.connect(finished.append)

    if operation == "cancel":
        QTimer.singleShot(0, controller.cancel)
    elif operation == "refresh":
        QTimer.singleShot(0, controller.refresh)
    else:
        QTimer.singleShot(0, controller.close)

    controller.start_export(_canvas(), _output(target, format=output_format))
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=2000)

    assert finished[0][0].status == CommitStatus.CANCELLED
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)
    if operation == "refresh":
        assert controller.snapshot.revision == 2
    else:
        assert controller.snapshot is first


def test_worker_start_failure_finishes_once_and_releases_task(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")

    def fail_start(_lifetime, _request):
        raise OSError("thread start failed")

    monkeypatch.setattr(
        "src.ui.export.export_controller._TaskLifetime.start", fail_start
    )
    finished = []
    controller.task_finished.connect(finished.append)

    task = controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=2000)

    assert task.task_id
    assert finished[0][0].status == CommitStatus.FAILED
    assert "thread start failed" in finished[0][0].error
    assert not controller.busy
    assert not controller._lifetimes
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


def test_task_started_reentry_cancel_finishes_once(
    qtbot, tmp_path, monkeypatch, make_controller
) -> None:
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    target.write_bytes(b"old-target")
    finished = []
    controller.task_finished.connect(finished.append)
    controller.task_started.connect(lambda _task: controller.cancel())

    task = controller.start_export(_canvas(), _output(target))
    qtbot.waitUntil(lambda: len(finished) == 1, timeout=2000)

    assert task.task_id
    assert finished[0][0].status == CommitStatus.CANCELLED
    assert not controller.busy
    assert target.read_bytes() == b"old-target"
    _assert_no_temp(target)


def test_shutdown_returns_within_a_bounded_time(
    qapp, tmp_path, monkeypatch, make_controller
) -> None:
    """退出时不得无界等待卡住的 worker。

    worker 只在步骤间检查 requestInterruption，fsync / SVG 校验 / PNG 重编码
    都不可中断：文件系统卡住时无超时等待会让 GUI 线程无限期挂死，用户只能
    强杀。停止必须带超时兜底。
    """
    _install_capture(monkeypatch)
    controller = make_controller()
    controller.capture(QWidget())
    target = tmp_path / "Demo.png"
    entered = threading.Event()
    release = threading.Event()

    def blocked_write(_path, _data):
        entered.set()
        release.wait(15.0)

    monkeypatch.setattr(export_worker, "write_temp_bytes", blocked_write)
    controller.start_export(_canvas(), _output(target))
    assert entered.wait(2.0)

    started = time.monotonic()
    try:
        controller.shutdown()
    finally:
        release.set()
    elapsed = time.monotonic() - started

    assert elapsed < 6.0, f"退出等待不应无界（实际 {elapsed:.1f}s）"


@pytest.mark.slow_timing
def test_timeout_abandon_exits_cleanly_without_sigabrt(tmp_path) -> None:
    """导出 worker 超时放弃等待后退出进程：不得触发 QThread 析构 SIGABRT（P0-A）。"""
    import os
    import subprocess
    import sys
    from pathlib import Path

    target = tmp_path / "Demo_timeout.png"
    repo_root = str(Path(__file__).resolve().parents[2])
    script = """
import os, sys, threading, time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, sys.argv[1])

from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication
from src.core.export_models import (
    CanvasPreset, CanvasSpec, ExportAction, ExportTask,
    LengthUnit, OutputFormat, OutputSpec, PlotFrame, Size2D,
)
from src.ui.export import export_controller as ec
from src.ui.export import export_worker as ew

app = QApplication(sys.argv[:1])
entered = threading.Event()

def blocked_write(_path, _data):
    entered.set()
    time.sleep(10.0)

ew.write_temp_bytes = blocked_write

canvas = CanvasSpec(
    Size2D(20.0, 10.0), CanvasPreset.CUSTOM, LengthUnit.MM, True,
    PlotFrame(0.0, 0.0, 20.0, 10.0),
)
target = Path(sys.argv[2])
output = OutputSpec(OutputFormat.PNG, ExportAction.FILE, dpi=96.0, target_path=target)
task = ExportTask(task_id="t1", generation=0, snapshot_id="s1", canvas=canvas, output=output)

ctrl = ec.ExportController()
img = QImage(40, 20, QImage.Format.Format_ARGB32)
img.fill(0xFFFFFFFF)
req = ew.PngExportRequest(task=task, image=img, output=output, target_path=target)

lt = ec._TaskLifetime(ctrl)
lt.start(req)
assert entered.wait(10.0), "worker did not reach blocked write"
QTimer.singleShot(0, app.quit)
rc = app.exec()
sys.exit(rc)
"""
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    proc = subprocess.run(
        [sys.executable, "-c", script, repo_root, str(target)],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "QThread: Destroyed while thread" not in proc.stderr
