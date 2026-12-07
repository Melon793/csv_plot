"""文字大小行：不改主窗口、不重捕快照、状态矩阵与持久化。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QWidget
from shiboken6 import delete

from src.core.settings import ConfigKey
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.text_scale_row import HINT_FIXED, HINT_SCALING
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
    row = wb.canvas_panel.text_scale_row

    assert row.smaller_button.isEnabled()
    assert row.larger_button.isEnabled()
    assert not row.reset_button.isEnabled()
    assert row.value_label.text() == "100%"

    row.larger_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert row.value_label.text() == "110%"
    assert host.size() == size
    assert capture_spy.calls == calls
    assert app.controller.snapshot is snapshot
    assert row.reset_button.isEnabled()

    row.reset_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.0)
    assert row.value_label.text() == "100%"
    assert not row.reset_button.isEnabled()


def test_text_scale_bounds_disable_arrows(qapp, qtbot, capture_spy, host) -> None:
    wb, _source = _open_source(qtbot, host)
    row = wb.canvas_panel.text_scale_row
    for _ in range(3):
        row.larger_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(1.3)
    assert not row.larger_button.isEnabled()
    assert "已到最大" in row.larger_button.toolTip()

    for _ in range(5):
        row.smaller_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(0.8)
    assert not row.smaller_button.isEnabled()
    assert "已到最小" in row.smaller_button.toolTip()


def test_text_scale_fixed_mode_disables_controls(qapp, qtbot, capture_spy, host) -> None:
    wb, _source = _open_source(qtbot, host)
    row = wb.canvas_panel.text_scale_row
    wb.canvas_panel.scale_styles_check.setChecked(False)
    assert row.value_label.text() == "固定"
    assert row.hint_label.text() == HINT_FIXED
    for button in (row.smaller_button, row.larger_button, row.reset_button):
        assert not button.isEnabled()
        assert "固定 96DPI" in button.toolTip()

    wb.canvas_panel.scale_styles_check.setChecked(True)
    assert row.value_label.text() == "100%"
    assert row.hint_label.text() == HINT_SCALING
    assert row.larger_button.isEnabled()


def test_text_scale_controls_need_a_canvas(qapp, qtbot) -> None:
    app = ExportWorkbenchService.get_instance()
    wb = app.open(None)
    row = wb.canvas_panel.text_scale_row
    assert wb.canvas_view is None
    assert row.isVisibleTo(wb) is False
    assert row.value_label.text() == "—"
    for button in (row.smaller_button, row.larger_button, row.reset_button):
        assert not button.isEnabled()
        assert "先捕获快照" in button.toolTip()


def test_text_scale_survives_source_closed_with_old_snapshot(
    qapp, qtbot, capture_spy
) -> None:
    wb, source = _open_source(qtbot)
    delete(source)
    qapp.processEvents()
    assert wb.canvas_view is not None
    assert wb.canvas_panel.text_scale_row.larger_button.isEnabled()


def test_text_scale_works_on_maximized_host(qapp, qtbot, capture_spy, host) -> None:
    host.showMaximized()
    qapp.processEvents()
    assert host.isMaximized()
    wb, _source = _open_source(qtbot, host)
    row = wb.canvas_panel.text_scale_row
    assert row.larger_button.isEnabled()
    assert row.smaller_button.isEnabled()
    row.larger_button.click()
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
    row = wb.canvas_panel.text_scale_row
    row.larger_button.click()

    assert json.loads(state["raw"])["text_scale"] == pytest.approx(1.1)

    ExportWorkbenchService._reset_for_tests()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(_source)
    row = wb.canvas_panel.text_scale_row
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert row.value_label.text() == "110%"


def test_text_scale_row_hides_hint_when_narrow(qapp, qtbot, capture_spy) -> None:
    """窄窗（<720pt）只收行内说明，步进器仍在。"""

    wb, _source = _open_source(qtbot)
    wb.resize(640, 560)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    row = wb.canvas_panel.text_scale_row
    assert row.isVisible()
    assert row.hint_label.isHidden()
    assert row.larger_button.isVisible()
    assert row.larger_button.isEnabled()

    wb.resize(900, 620)
    for _ in range(4):
        qapp.processEvents()
    assert row.hint_label.isVisible()


def test_canvas_button_label_does_not_append_text_scale(qapp, qtbot, capture_spy) -> None:
    """D3：倍率搬进独立行后，顶栏「画布」文案恒为 preset · 宽×高 单位。"""

    wb, _source = _open_source(qtbot)
    button = wb.ribbon.canvas_menu_button
    assert "·" in button.text()
    assert "%" not in button.text()
    wb.canvas_panel.text_scale_row.larger_button.click()
    qapp.processEvents()
    assert "%" not in button.text()
