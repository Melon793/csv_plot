"""文字大小行：不改主窗口、不重捕快照、状态矩阵与持久化。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QWidget
from shiboken6 import delete

from src.core.settings import ConfigKey
from src.ui.export.export_workbench_service import ExportWorkbenchService
from src.ui.export.text_scale_card import HINT_FIXED, HINT_SCALING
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
    card = wb.canvas_panel.text_scale_card

    assert card.smaller_button.isEnabled()
    assert card.larger_button.isEnabled()
    assert not card.reset_button.isEnabled()
    assert card.value_label.text() == "100%"

    card.larger_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert card.value_label.text() == "110%"
    assert host.size() == size
    assert capture_spy.calls == calls
    assert app.controller.snapshot is snapshot
    assert card.reset_button.isEnabled()

    card.reset_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.0)
    assert card.value_label.text() == "100%"
    assert not card.reset_button.isEnabled()


def test_text_scale_bounds_disable_arrows(qapp, qtbot, capture_spy, host) -> None:
    wb, _source = _open_source(qtbot, host)
    card = wb.canvas_panel.text_scale_card
    for _ in range(3):
        card.larger_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(1.3)
    assert not card.larger_button.isEnabled()
    assert "已到最大" in card.larger_button.toolTip()

    for _ in range(5):
        card.smaller_button.click()
    assert wb.canvas_spec.text_scale == pytest.approx(0.8)
    assert not card.smaller_button.isEnabled()
    assert "已到最小" in card.smaller_button.toolTip()


def test_text_scale_fixed_mode_disables_controls(qapp, qtbot, capture_spy, host) -> None:
    wb, _source = _open_source(qtbot, host)
    card = wb.canvas_panel.text_scale_card
    wb.canvas_panel.scale_styles_check.setChecked(False)
    assert card.value_label.text() == "固定"
    assert card.hint_label.text() == HINT_FIXED
    for button in (card.smaller_button, card.larger_button, card.reset_button):
        assert not button.isEnabled()
        assert "固定 96DPI" in button.toolTip()

    wb.canvas_panel.scale_styles_check.setChecked(True)
    assert card.value_label.text() == "100%"
    assert card.hint_label.text() == HINT_SCALING
    assert card.larger_button.isEnabled()


def test_text_scale_controls_need_a_canvas(qapp, qtbot) -> None:
    app = ExportWorkbenchService.get_instance()
    wb = app.open(None)
    card = wb.canvas_panel.text_scale_card
    assert wb.canvas_view is None
    # 没有画布就没有倍率概念：入口按钮禁用，卡片本身收起。
    assert not wb.ribbon.text_scale_button.isEnabled()
    assert wb.ribbon.text_scale_button.text() == "字号/线宽"
    assert card.isHidden()
    assert card.value_label.text() == "—"
    for button in (card.smaller_button, card.larger_button, card.reset_button):
        assert not button.isEnabled()
        assert "先捕获快照" in button.toolTip()


def test_text_scale_survives_source_closed_with_old_snapshot(
    qapp, qtbot, capture_spy
) -> None:
    wb, source = _open_source(qtbot)
    delete(source)
    qapp.processEvents()
    assert wb.canvas_view is not None
    assert wb.canvas_panel.text_scale_card.larger_button.isEnabled()


def test_text_scale_works_on_maximized_host(qapp, qtbot, capture_spy, host) -> None:
    host.showMaximized()
    qapp.processEvents()
    assert host.isMaximized()
    wb, _source = _open_source(qtbot, host)
    card = wb.canvas_panel.text_scale_card
    assert card.larger_button.isEnabled()
    assert card.smaller_button.isEnabled()
    card.larger_button.click()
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
    card = wb.canvas_panel.text_scale_card
    card.larger_button.click()

    assert json.loads(state["raw"])["text_scale"] == pytest.approx(1.1)

    ExportWorkbenchService._reset_for_tests()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(_source)
    card = wb.canvas_panel.text_scale_card
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert card.value_label.text() == "110%"


def test_text_scale_hint_stays_in_popover(qapp, qtbot, capture_spy) -> None:
    """说明文字在固定宽度的浮层里，窄窗不再收起；浮层打开后可见。"""

    wb, _source = _open_source(qtbot)
    wb.resize(640, 560)
    wb.show()
    for _ in range(4):
        qapp.processEvents()
    card = wb.canvas_panel.text_scale_card
    assert card.hint_label.isHidden() is False
    assert card.larger_button.isEnabled()

    wb.ribbon.text_scale_button.click()
    assert wb.text_scale_popover.isVisible()
    assert card.hint_label.isVisible()
    assert card.larger_button.isVisible()

    wb.resize(900, 620)
    for _ in range(4):
        qapp.processEvents()
    assert card.hint_label.isHidden() is False


def test_line_width_tier_switches_and_updates_top_bar(
    qapp, qtbot, capture_spy, host
) -> None:
    """线宽三档：切档写进 spec，顶栏按钮带出档位名。"""

    wb, _source = _open_source(qtbot, host)
    card = wb.canvas_panel.text_scale_card
    button = wb.ribbon.text_scale_button
    assert wb.canvas_spec.line_width_scale == pytest.approx(1.0)
    assert button.text() == "字号/线宽 · 100%"
    assert card.tier_row.buttons[1.0].isChecked()

    card.tier_row.buttons[1.4].click()
    qapp.processEvents()
    assert wb.canvas_spec.line_width_scale == pytest.approx(1.4)
    assert card.tier_row.buttons[1.4].isChecked()
    assert not card.tier_row.buttons[1.0].isChecked()
    assert button.text() == "字号/线宽 · 100% · 粗"

    card.tier_row.buttons[0.7].click()
    qapp.processEvents()
    assert wb.canvas_spec.line_width_scale == pytest.approx(0.7)
    assert button.text() == "字号/线宽 · 100% · 细"


def test_line_width_tier_is_independent_of_text_scale(
    qapp, qtbot, capture_spy, host
) -> None:
    """两个控件互不牵制：步进字号不动线宽档位。"""

    wb, _source = _open_source(qtbot, host)
    card = wb.canvas_panel.text_scale_card
    card.tier_row.buttons[1.4].click()
    qapp.processEvents()
    card.larger_button.click()
    qapp.processEvents()
    assert wb.canvas_spec.text_scale == pytest.approx(1.1)
    assert wb.canvas_spec.line_width_scale == pytest.approx(1.4)
    assert card.value_label.text() == "110%"


def test_line_width_tier_persists_in_preferences(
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
    wb.canvas_panel.text_scale_card.tier_row.buttons[1.4].click()

    assert json.loads(state["raw"])["line_width_scale"] == pytest.approx(1.4)

    ExportWorkbenchService._reset_for_tests()
    service = ExportWorkbenchService.get_instance()
    wb = service.open(_source)
    assert wb.canvas_spec.line_width_scale == pytest.approx(1.4)
    assert wb.canvas_panel.text_scale_card.tier_row.buttons[1.4].isChecked()


def test_canvas_button_label_shows_preset_only(qapp, qtbot, capture_spy) -> None:
    """顶栏「画布」只留比例名；精确尺寸常驻状态栏右下。"""

    wb, _source = _open_source(qtbot)
    button = wb.ribbon.canvas_menu_button
    assert "·" not in button.text()
    assert "mm" not in button.text()
    readout = wb.size_readout.text()
    assert "×" in readout
    assert "mm" in readout
    wb.canvas_panel.text_scale_card.larger_button.click()
    qapp.processEvents()
    assert "·" not in button.text()
    assert "%" not in button.text()


def test_text_scale_button_shows_current_scale(qapp, qtbot, capture_spy) -> None:
    """顶栏「字号/线宽」按钮带当前倍率，固定态标「固定」。"""

    wb, _source = _open_source(qtbot)
    button = wb.ribbon.text_scale_button
    assert button.text() == "字号/线宽 · 100%"
    wb.canvas_panel.text_scale_card.larger_button.click()
    qapp.processEvents()
    assert button.text() == "字号/线宽 · 110%"
    wb.canvas_panel.scale_styles_check.setChecked(False)
    qapp.processEvents()
    assert button.text() == "字号/线宽 · 固定"
