"""状态栏文字大小三键：不改主窗口、不重捕快照、状态矩阵与持久化。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QMessageBox, QWidget
from shiboken6 import delete

from src.core.report_annotation import ReportAnnotation
from src.core.settings import ConfigKey
from src.ui.export.export_workbench_service import ExportWorkbenchService
from tests.fixtures.data_factory import make_export_snapshot

pytestmark = pytest.mark.usefixtures("qapp", "app_settings")


@pytest.fixture(autouse=True)
def clean_export_preferences(app_settings):
    app_settings.set_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, "")
    app_settings.sync()
    yield


@pytest.fixture(autouse=True)
def reset_service(qapp):
    ExportWorkbenchService._reset_for_tests()
    yield
    ExportWorkbenchService._reset_for_tests()
    qapp.processEvents()


@pytest.fixture
def capture_spy(monkeypatch):
    state = SimpleNamespace(calls=0)

    def capture(_source, *, revision, capture_reason):
        state.calls += 1
        return make_export_snapshot(
            revision=revision, snapshot_id=f"snapshot-{revision}"
        )

    monkeypatch.setattr(
        "src.ui.export.export_controller.SnapshotService.capture_single",
        staticmethod(capture),
    )
    return state


@pytest.fixture
def host(qtbot):
    widget = QWidget()
    widget.setGeometry(100, 100, 600, 450)
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _open_source(qtbot, host=None):
    source = QWidget()
    qtbot.addWidget(source)
    app = ExportWorkbenchService.get_instance()
    if host is None:
        return app.open(source), source
    return app.open(source, main_window=host), source


def test_text_scale_step_and_reset_without_touching_source(
    qapp, qtbot, capture_spy, host
) -> None:
    app = ExportWorkbenchService.get_instance()
    wb, _source = _open_source(qtbot, host)
    snapshot = app.controller.snapshot
    assert snapshot is not None
    size = host.size()
    calls = capture_spy.calls

    assert wb.ribbon.text_smaller_button.isEnabled()
    assert wb.ribbon.text_larger_button.isEnabled()
    assert not wb.ribbon.text_reset_button.isEnabled()
    assert wb.text_scale_label.text() == "文字 100%"

    wb.ribbon.text_larger_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert wb.text_scale_label.text() == "文字 110%"
    assert host.size() == size
    assert capture_spy.calls == calls
    assert app.controller.snapshot is snapshot
    assert wb.ribbon.text_reset_button.isEnabled()

    wb.ribbon.text_reset_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.0)
    assert wb.text_scale_label.text() == "文字 100%"
    assert not wb.ribbon.text_reset_button.isEnabled()


def test_text_scale_bounds_disable_arrows(qapp, qtbot, capture_spy, host) -> None:
    wb, _source = _open_source(qtbot, host)
    for _ in range(3):
        wb.ribbon.text_larger_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(1.3)
    assert not wb.ribbon.text_larger_button.isEnabled()
    assert "已到最大" in wb.ribbon.text_larger_button.toolTip()

    for _ in range(5):
        wb.ribbon.text_smaller_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(0.8)
    assert not wb.ribbon.text_smaller_button.isEnabled()
    assert "已到最小" in wb.ribbon.text_smaller_button.toolTip()


def test_text_scale_fixed_mode_disables_controls(qapp, qtbot, capture_spy, host) -> None:
    wb, _source = _open_source(qtbot, host)
    wb.canvas_panel.scale_styles_check.setChecked(False)
    assert wb.text_scale_label.text() == "文字 固定"
    for button in (
        wb.ribbon.text_smaller_button,
        wb.ribbon.text_larger_button,
        wb.ribbon.text_reset_button,
    ):
        assert not button.isEnabled()
        assert "固定 96DPI" in button.toolTip()

    wb.canvas_panel.scale_styles_check.setChecked(True)
    assert wb.text_scale_label.text() == "文字 100%"
    assert wb.ribbon.text_larger_button.isEnabled()


def test_text_scale_controls_need_a_canvas(qapp, qtbot) -> None:
    app = ExportWorkbenchService.get_instance()
    wb = app.open(None)
    assert wb.canvas_view is None
    assert wb.text_scale_label.text() == "文字 —"
    for button in (
        wb.ribbon.text_smaller_button,
        wb.ribbon.text_larger_button,
        wb.ribbon.text_reset_button,
    ):
        assert not button.isEnabled()
        assert "先捕获快照" in button.toolTip()


def test_text_scale_survives_source_closed_with_old_snapshot(
    qapp, qtbot, capture_spy
) -> None:
    wb, source = _open_source(qtbot)
    delete(source)
    qapp.processEvents()
    assert wb.canvas_view is not None
    assert wb.ribbon.text_larger_button.isEnabled()


def test_text_scale_with_annotations_does_not_refresh_or_prompt(
    qapp, qtbot, monkeypatch, capture_spy, host
) -> None:
    app = ExportWorkbenchService.get_instance()
    wb, _source = _open_source(qtbot, host)
    controller = wb.canvas_view.annotation_controller
    annotation = ReportAnnotation.create(
        "rect", ((20, 40), (40, 60)), plot_id="plot-demo"
    )
    controller.history = controller.history.add(annotation)
    controller._sync_items()
    snapshot = app.controller.snapshot
    calls = capture_spy.calls

    def _no_dialog(*_args, **_kwargs):
        raise AssertionError("文字大小变化不应弹确认框")

    monkeypatch.setattr(QMessageBox, "question", staticmethod(_no_dialog))
    wb.ribbon.text_larger_button.click()
    qapp.processEvents()

    assert capture_spy.calls == calls
    assert app.controller.snapshot is snapshot
    assert controller.history.items == (annotation,)


def test_text_scale_works_on_maximized_host(qapp, qtbot, capture_spy, host) -> None:
    host.showMaximized()
    qapp.processEvents()
    assert host.isMaximized()
    wb, _source = _open_source(qtbot, host)
    assert wb.ribbon.text_larger_button.isEnabled()
    assert wb.ribbon.text_smaller_button.isEnabled()
    wb.ribbon.text_larger_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)


def test_text_scale_persists_in_preferences(
    qapp, qtbot, monkeypatch, capture_spy
) -> None:
    state = {"raw": ""}
    fake_settings = SimpleNamespace(
        get_value=lambda _key, default=None: state["raw"] or default,
        set_value=lambda _key, value: state.__setitem__("raw", value),
        sync=lambda: True,
    )
    monkeypatch.setattr("src.ui.export.workbench.AppSettings", lambda: fake_settings)
    wb, _source = _open_source(qtbot)
    wb.ribbon.text_larger_button.click()

    assert json.loads(state["raw"])["text_scale"] == pytest.approx(1.1)

    ExportWorkbenchService._reset_for_tests()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(_source)
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert wb.text_scale_label.text() == "文字 110%"
