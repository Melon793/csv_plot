"""多屏二级窗口定位组件测试。

统一通过 monkeypatch ``window_placement.current_available_rects`` 注入假多屏，
不依赖真实第二块显示器；覆盖无记忆默认落点、离屏回退、部分越界 clamp、
锚点 clamp 与导出工作台首次定位状态机。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from PySide6.QtCore import QByteArray, QPoint, QRect
from PySide6.QtWidgets import QApplication, QWidget

from src.core.settings import ConfigKey
from src.ui import window_placement as wp
from src.ui.mark_stats import MarkStatsWindow
from src.ui.table_dialog import DataTableDialog
from src.ui.dialogs.variable_info_dialog import VariableInfoDialog
from src.ui.dialogs.time_correction import TimeCorrectionDialog
from src.ui.dialogs.log_window import LogWindow
from src.ui.dialogs.file_detail_dialog import FileDetailDialog
from src.ui.dialogs.help import HelpDialog
from src.ui.widgets.curve_shelf import CurveShelfDialog
from src.ui.export.workbench import ExportWorkbench
from src.ui.export.export_workbench_service import ExportWorkbenchService
from tests.fixtures.data_factory import make_export_snapshot
from tests.fixtures.waits import flush_deferred_deletes

PRIMARY = QRect(0, 0, 1920, 1080)
SECONDARY = QRect(1920, 0, 2560, 1440)
LEFT_SCREEN = QRect(-1920, 0, 1920, 1080)
TWO_SCREENS = [PRIMARY, SECONDARY]


class _FakeMainWindow(QWidget):
    """带二级窗口几何槽位/loader 判定的最小宿主。"""

    def __init__(self, geometry: QRect):
        super().__init__()
        self.loader = None
        self.data_table_geometry = None
        self.mark_stats_geometry = None
        self.time_correction_geometry = None
        self.var_info_geometry = None
        self.setGeometry(geometry)


@pytest.fixture()
def screens(monkeypatch):
    def _inject(rects):
        monkeypatch.setattr(wp, "current_available_rects", lambda: list(rects))

    _inject(TWO_SCREENS)
    return _inject


@pytest.fixture()
def hosts(qapp):
    created: list[QWidget] = []

    def _make(geometry: QRect):
        host = _FakeMainWindow(geometry)
        created.append(host)
        host.show()
        qapp.processEvents()
        return host

    yield _make
    for widget in created:
        try:
            widget.close()
            widget.deleteLater()
        except RuntimeError:
            pass
    qapp.processEvents()
    flush_deferred_deletes()


@pytest.fixture()
def saved_offscreen_blob(qapp):
    """生成一个落在 offscreen 实际屏幕 (100,80,400,300) 的 saveGeometry。"""
    widget = QWidget()
    widget.setGeometry(100, 80, 400, 300)
    widget.show()
    qapp.processEvents()
    blob = widget.saveGeometry()
    widget.close()
    widget.deleteLater()
    qapp.processEvents()
    return blob


class TestMarkStatsPlacement:
    def test_default_centers_on_host_secondary(self, screens, hosts):
        # 宿主放在副屏中部，1200 宽的统计窗可完整居中而不触发屏幕边界 clamp
        host = hosts(QRect(2400, 150, 600, 400))
        win = MarkStatsWindow(host)
        try:
            win.load_geom()
            win.show()
            QApplication.processEvents()
            frame = win.frameGeometry()
            assert SECONDARY.contains(frame)
            assert abs(frame.center().x() - host.frameGeometry().center().x()) <= 2
        finally:
            win.hide()
            win.deleteLater()

    def test_offscreen_geometry_falls_back_to_host_screen(
        self, screens, hosts, saved_offscreen_blob
    ):
        host = hosts(QRect(2100, 150, 600, 400))
        host.mark_stats_geometry = saved_offscreen_blob
        screens([SECONDARY])  # 存档所在的 (100,80) 屏幕已不存在
        win = MarkStatsWindow(host)
        try:
            win.load_geom()
            assert SECONDARY.contains(win.frameGeometry())
        finally:
            win.hide()
            win.deleteLater()

    def test_partial_offscreen_geometry_is_clamped(
        self, screens, hosts, saved_offscreen_blob
    ):
        avail = QRect(100, 50, 450, 350)
        screens([avail])
        host = hosts(QRect(100, 50, 450, 350))
        host.mark_stats_geometry = saved_offscreen_blob
        win = MarkStatsWindow(host)
        try:
            win.load_geom()
            assert avail.contains(win.frameGeometry())
        finally:
            win.hide()
            win.deleteLater()


class TestDataTablePlacement:
    def test_default_centers_on_host_secondary(self, screens, hosts):
        host = hosts(QRect(2100, 150, 600, 400))
        dlg = DataTableDialog(host)
        try:
            frame = dlg.frameGeometry()
            assert SECONDARY.contains(frame)
            assert abs(frame.center().x() - host.frameGeometry().center().x()) <= 2
        finally:
            dlg.set_skip_close_confirmation(True)
            dlg.close()
            dlg.deleteLater()

    def test_offscreen_geometry_falls_back_and_restores_once(
        self, screens, hosts, saved_offscreen_blob, monkeypatch
    ):
        host = hosts(QRect(2100, 150, 600, 400))
        host.data_table_geometry = saved_offscreen_blob
        screens([SECONDARY])
        calls = []
        original = wp.restore_geometry_on_screen

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(wp, "restore_geometry_on_screen", spy)
        dlg = DataTableDialog(host)
        try:
            assert len(calls) == 1
            dlg.load_geom()  # 已初始化，不得再次 restoreGeometry
            assert len(calls) == 1
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.set_skip_close_confirmation(True)
            dlg.close()
            dlg.deleteLater()


class TestVariableInfoPlacement:
    def test_default_centers_on_host_secondary(self, screens, hosts):
        VariableInfoDialog._instance = None
        host = hosts(QRect(2100, 150, 600, 400))
        dlg = VariableInfoDialog(host)
        try:
            dlg.load_geom()
            dlg.show()
            QApplication.processEvents()
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.shutdown_worker()
            dlg.hide()
            dlg.deleteLater()
            flush_deferred_deletes()

    def test_offscreen_geometry_falls_back(
        self, screens, hosts, saved_offscreen_blob
    ):
        VariableInfoDialog._instance = None
        host = hosts(QRect(2100, 150, 600, 400))
        host.var_info_geometry = saved_offscreen_blob
        screens([SECONDARY])
        dlg = VariableInfoDialog(host)
        try:
            dlg.load_geom()
            dlg.show()
            QApplication.processEvents()
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.shutdown_worker()
            dlg.hide()
            dlg.deleteLater()
            flush_deferred_deletes()

    def test_no_main_window_noop(self, screens, qapp):
        VariableInfoDialog._instance = None
        dlg = VariableInfoDialog(None)
        try:
            before = dlg.geometry()
            dlg.load_geom()
            assert dlg.geometry() == before
        finally:
            dlg.shutdown_worker()
            dlg.hide()
            dlg.deleteLater()
            flush_deferred_deletes()


class TestTimeCorrectionAndHelp:
    def test_time_correction_default_secondary_and_close_saves(self, screens, hosts):
        host = hosts(QRect(2100, 150, 600, 400))
        dlg = TimeCorrectionDialog(1.0, 0.0, host)
        try:
            dlg.show()
            QApplication.processEvents()
            assert SECONDARY.contains(dlg.frameGeometry())
            dlg.close()
            assert host.time_correction_geometry is not None
        finally:
            dlg.deleteLater()

    def test_time_correction_offscreen_falls_back(
        self, screens, hosts, saved_offscreen_blob
    ):
        host = hosts(QRect(2100, 150, 600, 400))
        host.time_correction_geometry = saved_offscreen_blob
        screens([SECONDARY])
        dlg = TimeCorrectionDialog(1.0, 0.0, host)
        try:
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.deleteLater()

    def test_help_uses_parent_screen(self, screens, hosts):
        host = hosts(QRect(2100, 150, 600, 400))
        dlg = HelpDialog(host)
        try:
            dlg.show()
            QApplication.processEvents()
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.deleteLater()


class TestLogWindowPlacement:
    @pytest.fixture(autouse=True)
    def _clean_log_geometry(self, app_settings):
        app_settings.set_value(ConfigKey.LOG_WINDOW_GEOMETRY, "")
        app_settings.sync()
        yield
        app_settings.set_value(ConfigKey.LOG_WINDOW_GEOMETRY, "")
        app_settings.sync()

    def test_default_centers_on_host_secondary(
        self, screens, hosts, app_settings
    ):
        LogWindow._instance = None
        host = hosts(QRect(2100, 150, 600, 400))
        win = LogWindow.get_instance(host)
        try:
            assert SECONDARY.contains(win.frameGeometry())
        finally:
            win.hide()
            LogWindow._instance = None
            win.deleteLater()
            flush_deferred_deletes()

    def test_offscreen_settings_geometry_falls_back(
        self, screens, hosts, app_settings, saved_offscreen_blob
    ):
        app_settings.set_log_window_geometry(saved_offscreen_blob)
        app_settings.sync()
        LogWindow._instance = None
        host = hosts(QRect(2100, 150, 600, 400))
        screens([SECONDARY])
        win = LogWindow.get_instance(host)
        try:
            assert SECONDARY.contains(win.frameGeometry())
        finally:
            win.hide()
            LogWindow._instance = None
            win.deleteLater()
            flush_deferred_deletes()

    def test_show_after_screen_removed_recovers(
        self, screens, hosts, app_settings
    ):
        LogWindow._instance = None
        host = hosts(QRect(2100, 150, 600, 400))
        win = LogWindow.get_instance(host)
        try:
            win.show()
            QApplication.processEvents()
            assert SECONDARY.contains(win.frameGeometry())
            win.hide()
            # 模拟隐藏期间副屏被拔掉，只剩主屏
            screens([PRIMARY])
            win.show()
            QApplication.processEvents()
            assert PRIMARY.contains(win.frameGeometry())
        finally:
            win.hide()
            LogWindow._instance = None
            win.deleteLater()
            flush_deferred_deletes()

    def test_maximized_reopen_keeps_maximized(self, screens, hosts):
        LogWindow._instance = None
        host = hosts(QRect(100, 100, 600, 400))
        screens([PRIMARY])
        win = LogWindow.get_instance(host)
        win.show()
        QApplication.processEvents()
        win.showMaximized()
        QApplication.processEvents()
        assert win.isMaximized() is True
        win.hide()
        QApplication.processEvents()
        LogWindow._instance = None
        win.deleteLater()
        flush_deferred_deletes()

        win2 = LogWindow.get_instance(host)
        try:
            win2.show()
            QApplication.processEvents()
            assert win2.isMaximized() is True
        finally:
            win2.hide()
            LogWindow._instance = None
            win2.deleteLater()
            flush_deferred_deletes()


class TestFileDetailPlacement:
    def test_first_open_centers_secondary_and_keeps_user_position(
        self, screens, hosts, monkeypatch
    ):
        import src.ui.dialogs.file_detail_dialog as detail_mod

        rows = [("键A", "值A")]
        monkeypatch.setattr(detail_mod, "build_file_detail_rows", lambda _loader: list(rows))
        host = hosts(QRect(2100, 150, 600, 400))
        dlg = FileDetailDialog(host)
        try:
            assert dlg.open_for(object()) is True
            assert SECONDARY.contains(dlg.frameGeometry())
            # 用户手动移到主屏，再次打开保持用户位置（仍在现存屏内）
            dlg.setGeometry(100, 100, 760, 600)
            QApplication.processEvents()
            moved = dlg.geometry()
            assert dlg.open_for(object()) is True
            assert dlg.geometry() == moved
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_maximized_reopen_keeps_maximized(self, screens, hosts, monkeypatch):
        import src.ui.dialogs.file_detail_dialog as detail_mod

        monkeypatch.setattr(
            detail_mod, "build_file_detail_rows", lambda _loader: [("k", "v")]
        )
        host = hosts(QRect(2100, 150, 600, 400))
        dlg = FileDetailDialog(host)
        try:
            assert dlg.open_for(object()) is True
            dlg.showMaximized()
            QApplication.processEvents()
            assert dlg.isMaximized() is True
            assert dlg.open_for(object()) is True
            QApplication.processEvents()
            assert dlg.isMaximized() is True
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_empty_content_does_not_mark_positioned(
        self, screens, hosts, monkeypatch
    ):
        import src.ui.dialogs.file_detail_dialog as detail_mod

        host = hosts(QRect(2100, 150, 600, 400))
        dlg = FileDetailDialog(host)
        try:
            monkeypatch.setattr(detail_mod, "build_file_detail_rows", lambda _loader: [])
            assert dlg.open_for(object()) is False
            assert dlg._positioned is False

            monkeypatch.setattr(
                detail_mod, "build_file_detail_rows", lambda _loader: [("k", "v")]
            )
            assert dlg.open_for(object()) is True
            assert dlg._positioned is True
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.close()
            dlg.deleteLater()


class TestCurveShelfPlacement:
    def _make_host(self, hosts, anchor: QPoint, geometry: QRect):
        host = hosts(geometry)
        host.curve_shelf_anchor_global = lambda: anchor
        return host

    def test_anchor_on_secondary_clamped(self, screens, hosts, app_settings):
        app_settings.set_curve_shelf_geometry(QByteArray())
        host = self._make_host(
            hosts, QPoint(2300, 120), QRect(2100, 80, 600, 400)
        )
        dlg = CurveShelfDialog(main_window=host, parent=host)
        try:
            frame = dlg.frameGeometry()
            assert SECONDARY.contains(frame)
            assert abs(dlg.geometry().right() - 2300) <= 2
            assert abs(dlg.geometry().top() - (120 + 6)) <= 2
        finally:
            dlg.hide()
            dlg.deleteLater()
            app_settings.set_curve_shelf_geometry(QByteArray())

    def test_anchor_on_negative_left_screen_clamped(self, screens, hosts, app_settings):
        app_settings.set_curve_shelf_geometry(QByteArray())
        host = self._make_host(
            hosts, QPoint(-500, 100), QRect(-900, 80, 600, 400)
        )
        screens([PRIMARY, LEFT_SCREEN])
        dlg = CurveShelfDialog(main_window=host, parent=host)
        try:
            assert LEFT_SCREEN.contains(dlg.frameGeometry())
            assert abs(dlg.geometry().right() - (-500)) <= 2
        finally:
            dlg.hide()
            dlg.deleteLater()
            app_settings.set_curve_shelf_geometry(QByteArray())

    def test_offscreen_saved_geometry_falls_back_to_anchor(
        self, screens, hosts, app_settings, saved_offscreen_blob
    ):
        app_settings.set_curve_shelf_geometry(saved_offscreen_blob)
        app_settings.sync()
        host = self._make_host(
            hosts, QPoint(2300, 120), QRect(2100, 80, 600, 400)
        )
        screens([SECONDARY])
        dlg = CurveShelfDialog(main_window=host, parent=host)
        try:
            assert SECONDARY.contains(dlg.frameGeometry())
        finally:
            dlg.hide()
            dlg.deleteLater()
            app_settings.set_curve_shelf_geometry(QByteArray())


class TestExportWorkbenchPlacement:
    @pytest.fixture(autouse=True)
    def _reset_service(self, qapp, monkeypatch):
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

    def test_ensure_initial_placement_uses_host_secondary(self, screens, hosts):
        host = hosts(QRect(2100, 150, 600, 400))
        wb = ExportWorkbench()
        try:
            wb.ensure_initial_placement(host)
            assert wb.parent() is None
            assert SECONDARY.contains(wb.frameGeometry())
            # 再次调用不重置仍在有效屏内的用户位置
            wb.move(2000, 120)
            QApplication.processEvents()
            moved = wb.geometry()
            wb.ensure_initial_placement(host)
            assert wb.geometry() == moved
        finally:
            wb.hide()
            wb.deleteLater()

    def test_direct_show_centers_primary_with_default_size(self, screens):
        wb = ExportWorkbench()
        try:
            # 即使 show 前显式改过尺寸，无宿主首次定位也统一重算默认尺寸并居中
            wb.resize(700, 520)
            wb.show()
            QApplication.processEvents()
            assert PRIMARY.contains(wb.frameGeometry())
            assert (wb.width(), wb.height()) == ExportWorkbench._default_size(PRIMARY)
        finally:
            wb.hide()
            wb.deleteLater()

    def test_direct_show_recomputes_default_for_smaller_screen(self, screens):
        wb = ExportWorkbench()
        small = QRect(0, 0, 800, 600)
        try:
            screens([small])
            wb.show()
            QApplication.processEvents()
            assert (wb.width(), wb.height()) == ExportWorkbench._default_size(small)
            assert small.contains(wb.frameGeometry())
        finally:
            wb.hide()
            wb.deleteLater()

    def test_service_open_uses_host_secondary_and_host_unchanged(
        self, screens, hosts, monkeypatch
    ):
        state = SimpleNamespace(revision=0)

        def capture(_source, *, revision, capture_reason, include_data=True):
            state.revision += 1
            return make_export_snapshot(
                revision=revision, snapshot_id=f"snapshot-{revision}"
            )

        monkeypatch.setattr(
            "src.ui.export.export_controller.SnapshotService.capture_single",
            staticmethod(capture),
        )
        host = hosts(QRect(2100, 150, 600, 400))
        host_geo = host.geometry()
        source = QWidget()
        service = ExportWorkbenchService.get_instance()
        wb = service.open(source, main_window=host)
        try:
            assert wb.parent() is None
            assert SECONDARY.contains(wb.frameGeometry())
            assert host.geometry() == host_geo
        finally:
            source.deleteLater()

    def test_service_no_host_first_open_locks_primary(
        self, screens, hosts, monkeypatch
    ):
        state = SimpleNamespace(revision=0)

        def capture(_source, *, revision, capture_reason, include_data=True):
            state.revision += 1
            return make_export_snapshot(
                revision=revision, snapshot_id=f"snapshot-{revision}"
            )

        monkeypatch.setattr(
            "src.ui.export.export_controller.SnapshotService.capture_single",
            staticmethod(capture),
        )
        host = hosts(QRect(2100, 150, 600, 400))
        source = QWidget()
        service = ExportWorkbenchService.get_instance()
        wb = service.open(source)
        try:
            assert PRIMARY.contains(wb.frameGeometry())
            # 同源早返回路径也要更新宿主绑定，但保持已定位位置不跳屏
            moved = wb.geometry()
            service.open(source, main_window=host)
            assert service._host_ref() is host
            assert wb.geometry() == moved
        finally:
            source.deleteLater()


class TestBatch2PlacementRegressions:
    """第 8 轮批 2：N-P1-06、N-P1-07、N-P2-02 回归锁定。"""

    def test_child_widget_global_rect_no_double_offset(self, qapp):
        parent = QWidget()
        parent.setGeometry(100, 100, 500, 400)
        child = QWidget(parent)
        child.setGeometry(80, 60, 200, 100)
        parent.show()
        qapp.processEvents()
        try:
            got = wp._widget_global_frame_rect(child)
            expected = child.mapToGlobal(QPoint(0, 0))
            assert got is not None
            assert (got.x(), got.y()) == (expected.x(), expected.y())
            assert (got.width(), got.height()) == (200, 100)
        finally:
            parent.close()
            parent.deleteLater()

    def test_export_workbench_reopen_after_screen_removed(self, screens, hosts, qapp):
        preferences = {"raw": "", "sync_ok": True}
        settings = SimpleNamespace(
            get_value=lambda _key, default=None: preferences["raw"] or default,
            set_value=lambda _key, value: preferences.__setitem__("raw", value),
            sync=lambda: preferences["sync_ok"],
        )
        old_app_settings = __import__(
            "src.ui.export.workbench", fromlist=["AppSettings"]
        ).AppSettings
        __import__("src.ui.export.workbench", fromlist=["AppSettings"]).AppSettings = (
            lambda: settings
        )
        host = hosts(QRect(2100, 150, 600, 400))
        wb = ExportWorkbench()
        try:
            wb.ensure_initial_placement(host)
            wb.show()
            qapp.processEvents()
            assert SECONDARY.contains(wb.frameGeometry())
            wb.hide()
            screens([PRIMARY])
            host.setGeometry(100, 100, 600, 400)
            wb.ensure_initial_placement(host)
            wb.show()
            qapp.processEvents()
            assert PRIMARY.contains(wb.frameGeometry())
        finally:
            wb.hide()
            wb.deleteLater()
            __import__("src.ui.export.workbench", fromlist=["AppSettings"]).AppSettings = (
                old_app_settings
            )

    def test_curve_shelf_reopen_after_screen_removed(self, screens, hosts, app_settings, qapp):
        app_settings.set_curve_shelf_geometry(QByteArray())
        host = hosts(QRect(2100, 80, 600, 400))
        host.curve_shelf_anchor_global = lambda: QPoint(2300, 120)
        dlg = CurveShelfDialog(main_window=host, parent=host)
        try:
            dlg.show()
            qapp.processEvents()
            assert SECONDARY.contains(dlg.frameGeometry())
            dlg.hide()
            screens([PRIMARY])
            host.setGeometry(100, 100, 600, 400)
            dlg.show()
            qapp.processEvents()
            assert PRIMARY.contains(dlg.frameGeometry())
        finally:
            dlg.hide()
            dlg.deleteLater()
            app_settings.set_curve_shelf_geometry(QByteArray())

    def test_time_correction_accept_and_reject_save_geometry(self, screens, hosts):
        host = hosts(QRect(100, 100, 600, 400))
        for action in ("accept", "reject"):
            host.time_correction_geometry = None
            dlg = TimeCorrectionDialog(1.0, 0.0, host)
            try:
                dlg.move(140, 160)
                getattr(dlg, action)()
                assert host.time_correction_geometry is not None
            finally:
                dlg.deleteLater()

    def test_ensure_window_on_screen_skips_minimized(self, screens, qapp):
        win = QWidget()
        win.setGeometry(5000, 5000, 300, 200)
        win.showMinimized()
        qapp.processEvents()
        try:
            before = win.geometry()
            wp.ensure_window_on_screen(win, None, available_rects=[PRIMARY])
            assert win.isMinimized() is True
            assert win.geometry() == before
        finally:
            win.close()
            win.deleteLater()

    def test_center_on_parent_offscreen_centers_primary_not_corner(self, screens, qapp):
        offscreen_parent = QWidget()
        offscreen_parent.setGeometry(5000, 5000, 600, 400)
        child = QWidget()
        child.resize(300, 200)
        try:
            wp.center_window_on_parent(
                child, offscreen_parent, available_rects=[PRIMARY]
            )
            center = child.frameGeometry().center()
            assert abs(center.x() - PRIMARY.center().x()) <= 2
            assert abs(center.y() - PRIMARY.center().y()) <= 2
        finally:
            offscreen_parent.deleteLater()
            child.deleteLater()

    def test_single_axis_overflow_keeps_fitting_axis_position(self, qapp):
        win = QWidget()
        win.setGeometry(400, 200, 200, 900)
        avail = QRect(0, 0, 1000, 500)
        try:
            orig_frame_x = wp.outer_frame_rect(win).x()
            target = wp.clamp_window_to_available(win, avail, allow_resize=False)
            assert target.y() == 0
            assert target.x() == orig_frame_x
        finally:
            win.deleteLater()

    def test_data_table_popup_does_not_overwrite_saved_before_show_and_recovers(
        self, screens, hosts, saved_offscreen_blob, qapp
    ):
        import pandas as pd

        host = hosts(QRect(2100, 150, 600, 400))
        host.data_table_geometry = saved_offscreen_blob
        # 仅保留副屏：saved_offscreen_blob 落在 (100,80) 已属离屏
        screens([SECONDARY])
        DataTableDialog._instance = None
        series = pd.Series([1.0, 2.0])
        dlg = DataTableDialog.popup("sig_a", series, parent=host)
        try:
            qapp.processEvents()
            assert host.data_table_geometry == saved_offscreen_blob
            assert SECONDARY.contains(dlg.frameGeometry())
            dlg.hide()
            screens([PRIMARY])
            host.setGeometry(100, 100, 600, 400)
            DataTableDialog.popup("sig_a", series, parent=host)
            qapp.processEvents()
            assert PRIMARY.contains(dlg.frameGeometry())
        finally:
            dlg.set_skip_close_confirmation(True)
            dlg.close()
            DataTableDialog._instance = None
            dlg.deleteLater()
            flush_deferred_deletes()

    def test_log_window_close_writes_once_and_skips_minimized(
        self, screens, hosts, app_settings, monkeypatch, qapp
    ):
        writes = []
        orig_set = app_settings.set_log_window_geometry

        def spy_set(blob):
            writes.append(blob)
            return orig_set(blob)

        monkeypatch.setattr(app_settings, "set_log_window_geometry", spy_set)
        monkeypatch.setattr("src.core.settings.AppSettings", lambda: app_settings)
        LogWindow._instance = None
        host = hosts(QRect(100, 100, 600, 400))
        win = LogWindow.get_instance(host)
        try:
            win.show()
            qapp.processEvents()
            writes.clear()
            win.close()
            qapp.processEvents()
            assert len(writes) == 1

            writes.clear()
            win.show()
            win.showMinimized()
            qapp.processEvents()
            win._save_geometry()
            assert writes == []
        finally:
            win.hide()
            LogWindow._instance = None
            win.deleteLater()
            flush_deferred_deletes()
