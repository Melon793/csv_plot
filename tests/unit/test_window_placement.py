"""统一二级窗口定位工具单测（纯几何 + offscreen QWidget 封装）。"""

from __future__ import annotations

import shiboken6

import pytest

from PySide6.QtCore import QByteArray, QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import QWidget

from src.ui import window_placement as wp

PRIMARY = QRect(0, 0, 1920, 1080)
SECONDARY = QRect(1920, 0, 2560, 1440)
LEFT_SCREEN = QRect(-1920, 0, 1920, 1080)
TWO_SCREENS = [PRIMARY, SECONDARY]


@pytest.fixture
def cleanup_widgets(qapp):
    widgets: list[QWidget] = []
    yield widgets
    for widget in widgets:
        try:
            if shiboken6.isValid(widget):
                widget.close()
                widget.deleteLater()
        except RuntimeError:
            pass
    qapp.processEvents()


def _make_widget(cleanup_widgets, *, geometry: QRect | None = None,
                 size: QSize | None = None) -> QWidget:
    widget = QWidget()
    cleanup_widgets.append(widget)
    if geometry is not None:
        widget.setGeometry(geometry)
    elif size is not None:
        widget.resize(size)
    return widget


class TestSelectAndClamp:
    def test_select_screen_by_largest_intersection(self):
        assert wp.select_screen_rect(
            QRect(100, 100, 300, 200), TWO_SCREENS
        ) == PRIMARY
        assert wp.select_screen_rect(
            QRect(2100, 100, 300, 200), TWO_SCREENS
        ) == SECONDARY
        # 跨屏但大部分在副屏
        assert wp.select_screen_rect(
            QRect(1800, 100, 500, 200), TWO_SCREENS
        ) == SECONDARY
        assert wp.select_screen_rect(
            QRect(1600, 100, 500, 200), TWO_SCREENS
        ) == PRIMARY

    def test_select_screen_tie_keeps_first(self):
        # 左右各一半：面积相等取列表靠前者
        rect = QRect(1800, 100, 240, 200)  # 与主屏交 120x200，与副屏交 120x200
        assert wp.select_screen_rect(rect, TWO_SCREENS) == PRIMARY

    def test_select_screen_zero_or_tangent_returns_none(self):
        assert wp.select_screen_rect(QRect(1920, 0, 100, 100), TWO_SCREENS) == SECONDARY
        assert wp.select_screen_rect(QRect(4480, 0, 100, 100), TWO_SCREENS) is None
        assert wp.select_screen_rect(QRect(-500, 0, 100, 100), TWO_SCREENS) is None
        assert wp.select_screen_rect(QRect(0, 2000, 100, 100), TWO_SCREENS) is None
        assert wp.select_screen_rect(QRect(0, 0, 100, 100), []) is None

    def test_clamp_rect_to_available(self):
        avail = QRect(0, 0, 800, 600)
        # 右侧/底部越界 -> 移回
        assert wp.clamp_rect_to_available(QRect(700, 500, 300, 200), avail) == QRect(
            500, 400, 300, 200
        )
        # 超屏 -> 收缩
        assert wp.clamp_rect_to_available(QRect(50, 50, 1000, 900), avail) == avail
        # 负坐标屏
        neg = QRect(-1920, 0, 1920, 1080)
        assert wp.clamp_rect_to_available(
            QRect(-2000, -20, 300, 200), neg
        ) == QRect(-1920, 0, 300, 200)
        # 1x1 保护
        assert wp.clamp_rect_to_available(QRect(0, 0, 0, 0), avail) == QRect(
            0, 0, 1, 1
        )
        # 无效可用区 -> 原样返回
        original = QRect(10, 20, 30, 40)
        assert wp.clamp_rect_to_available(original, QRect()) == original

    def test_rect_for_centered_window(self):
        avail = QRect(0, 0, 800, 600)
        reference = QRect(100, 50, 400, 300)
        assert wp.rect_for_centered_window(QSize(200, 100), reference, avail) == QRect(
            200, 150, 200, 100
        )
        # 大于可用区 -> 收缩到可用区
        assert wp.rect_for_centered_window(QSize(1000, 900), reference, avail) == avail
        # 负坐标副屏居中
        neg = QRect(-1920, 0, 1920, 1080)
        centered = wp.rect_for_centered_window(
            QSize(400, 300), QRect(-1920, 0, 800, 600), neg
        )
        assert centered == QRect(-1720, 150, 400, 300)


class TestResolverInjection:
    def test_point_contains_nearest_and_fallback(self, monkeypatch):
        monkeypatch.setattr(wp, "current_available_rects", lambda: TWO_SCREENS)
        assert wp.available_rect_at_point(QPoint(100, 100)) == PRIMARY
        assert wp.available_rect_at_point(QPoint(2000, 100)) == SECONDARY
        # 左屏外更近主屏左侧
        assert wp.available_rect_at_point(QPoint(-100, 100)) == PRIMARY
        # 显式注入覆盖 monkeypatch（只用注入列表）
        assert wp.available_rect_at_point(
            QPoint(100, 100), available_rects=[LEFT_SCREEN, SECONDARY]
        ) == LEFT_SCREEN
        # 空列表 -> 统一兜底矩形
        assert wp.available_rect_at_point(QPoint(10, 10), available_rects=[]) == wp.FALLBACK_AVAILABLE_RECT

    def test_screen_for_rect_uses_injected_or_current(self, monkeypatch):
        monkeypatch.setattr(wp, "current_available_rects", lambda: TWO_SCREENS)
        assert wp.screen_for_rect(QRect(2000, 100, 200, 200)) == SECONDARY
        assert wp.screen_for_rect(
            QRect(2000, 100, 200, 200), available_rects=[PRIMARY, LEFT_SCREEN]
        ) is None
        # 空列表走兜底矩形
        assert wp.screen_for_rect(QRect(10, 10, 50, 50), available_rects=[]) == wp.FALLBACK_AVAILABLE_RECT

    def test_available_rect_for_widget_secondary_and_destroyed(self, cleanup_widgets):
        host = _make_widget(cleanup_widgets, geometry=QRect(2100, 100, 600, 400))
        assert wp.available_rect_for_widget(host, available_rects=TWO_SCREENS) == SECONDARY
        assert wp.available_rect_for_widget(None, available_rects=TWO_SCREENS) == PRIMARY
        shiboken6.delete(host)
        assert wp.available_rect_for_widget(host, available_rects=TWO_SCREENS) == PRIMARY


class TestRestoreGeometry:
    def _save_blob(self, cleanup_widgets, *, geometry: QRect) -> QByteArray:
        widget = _make_widget(cleanup_widgets, geometry=geometry)
        widget.show()
        widget.ensurePolished()
        widget.move(geometry.topLeft())
        widget.resize(geometry.size())
        # 让平台边框稳定
        widget.winId()
        widget.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        return widget.saveGeometry()

    def test_restore_normal_and_clamp_partial(self, cleanup_widgets):
        blob = self._save_blob(cleanup_widgets, geometry=QRect(100, 80, 400, 300))
        target = _make_widget(cleanup_widgets)
        # 注入与保存位置有交集的屏幕，但窗口右侧越界 -> clamp 完整落入
        avail = QRect(300, 100, 500, 400)
        assert wp.restore_geometry_on_screen(
            target, blob, available_rects=[avail]
        ) is True
        target.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        frame = target.frameGeometry()
        assert avail.contains(frame), f"frame {frame} 未完整落入 {avail}"

    def test_restore_offscreen_returns_false_and_clears_state(self, cleanup_widgets):
        blob = self._save_blob(cleanup_widgets, geometry=QRect(100, 80, 400, 300))
        target = _make_widget(cleanup_widgets)
        assert wp.restore_geometry_on_screen(
            target, blob, available_rects=[QRect(5000, 5000, 800, 600)]
        ) is False
        assert target.windowState() == Qt.WindowState.WindowNoState

    def test_restore_invalid_types_do_not_raise(self, cleanup_widgets):
        target = _make_widget(cleanup_widgets)
        assert wp.restore_geometry_on_screen(target, None, available_rects=[PRIMARY]) is False
        assert wp.restore_geometry_on_screen(target, "bad", available_rects=[PRIMARY]) is False
        assert wp.restore_geometry_on_screen(
            target, QByteArray(b"garbage"), available_rects=[PRIMARY]
        ) is False
        assert wp.restore_geometry_on_screen(target, QByteArray(), available_rects=[PRIMARY]) is False
        assert wp.restore_geometry_on_screen(target, b"", available_rects=[PRIMARY]) is False

    def test_restore_maximized_clamps_normal_and_preserves_state(
        self, cleanup_widgets
    ):
        widget = _make_widget(cleanup_widgets, geometry=QRect(200, 150, 400, 300))
        widget.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        widget.setWindowState(Qt.WindowState.WindowMaximized)
        QApplication.processEvents()
        blob = widget.saveGeometry()

        target = _make_widget(cleanup_widgets)
        avail = QRect(0, 0, 300, 300)
        assert wp.restore_geometry_on_screen(
            target, blob, available_rects=[avail], allow_maximized=True
        ) is True
        assert target.isMaximized() is True
        normal = target.normalGeometry()
        # normalGeometry 为客户区；换算外框后应落入小屏
        left, top, right, bottom = wp.frame_margins(target)
        outer = QRect(
            normal.x() - left,
            normal.y() - top,
            normal.width() + left + right,
            normal.height() + top + bottom,
        )
        assert avail.contains(outer)

        target2 = _make_widget(cleanup_widgets)
        assert wp.restore_geometry_on_screen(
            target2, blob, available_rects=[avail], allow_maximized=False
        ) is True
        assert target2.isMaximized() is False

    def test_restore_maximized_removed_screen_returns_false(self, cleanup_widgets):
        widget = _make_widget(cleanup_widgets, geometry=QRect(200, 150, 400, 300))
        widget.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        widget.setWindowState(Qt.WindowState.WindowMaximized)
        QApplication.processEvents()
        blob = widget.saveGeometry()
        target = _make_widget(cleanup_widgets)
        assert wp.restore_geometry_on_screen(
            target, blob, available_rects=[QRect(5000, 5000, 800, 600)]
        ) is False
        assert target.windowState() == Qt.WindowState.WindowNoState

    def test_restore_minimized_dirty_blob_clears_state(self, cleanup_widgets):
        widget = _make_widget(cleanup_widgets, geometry=QRect(100, 80, 400, 300))
        widget.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        blob = widget.saveGeometry()
        target = _make_widget(cleanup_widgets)
        # offscreen 未必真正保留最小化态，明确模拟恢复后 isMinimized True
        target.restoreGeometry(blob)
        original_restore = target.restoreGeometry

        def fake_restore(data):
            ok = original_restore(data)
            target.setWindowState(Qt.WindowState.WindowMinimized)
            return ok

        target.restoreGeometry = fake_restore  # type: ignore[method-assign]
        assert wp.restore_geometry_on_screen(target, blob, available_rects=[PRIMARY]) is True
        assert target.isMinimized() is False


class TestCenterClampEnsure:
    def test_center_on_parent_in_injected_secondary_screen(self, cleanup_widgets):
        host = _make_widget(cleanup_widgets, geometry=QRect(2100, 150, 600, 400))
        child = _make_widget(cleanup_widgets, size=QSize(300, 200))
        wp.center_window_on_parent(child, host, available_rects=TWO_SCREENS)
        frame = child.frameGeometry()
        host_frame = host.frameGeometry()
        assert abs(frame.center().x() - host_frame.center().x()) <= 2
        assert abs(frame.center().y() - host_frame.center().y()) <= 2
        assert SECONDARY.contains(frame)

    def test_center_without_parent_primary_and_oversize_shrink(self, cleanup_widgets):
        child = _make_widget(cleanup_widgets, size=QSize(1000, 900))
        avail = QRect(0, 0, 800, 600)
        wp.center_window_on_parent(child, None, available_rects=[avail])
        assert avail.contains(child.frameGeometry())

    def test_min_size_larger_than_screen_keeps_topleft_visible(self, cleanup_widgets):
        child = _make_widget(cleanup_widgets, size=QSize(900, 700))
        child.setMinimumSize(900, 700)
        avail = QRect(100, 100, 500, 400)
        wp.center_window_on_parent(child, None, available_rects=[avail])
        frame = child.frameGeometry()
        assert frame.x() == avail.x()
        assert frame.y() == avail.y()

    def test_clamp_allow_resize_false_only_moves(self, cleanup_widgets):
        child = _make_widget(cleanup_widgets, size=QSize(400, 300))
        child.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        child.move(700, 500)
        QApplication.processEvents()
        before = child.frameGeometry()
        avail = QRect(0, 0, 800, 600)
        wp.clamp_window_to_available(child, avail, allow_resize=False)
        after = child.frameGeometry()
        assert after.size() == before.size()
        assert avail.contains(after)

    def test_ensure_window_on_screen_fallback_and_clamp(self, cleanup_widgets):
        parent = _make_widget(cleanup_widgets, geometry=QRect(2100, 100, 600, 400))
        child = _make_widget(cleanup_widgets, geometry=QRect(5000, 5000, 300, 200))
        child.show()
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()
        wp.ensure_window_on_screen(child, parent, available_rects=TWO_SCREENS)
        assert SECONDARY.contains(child.frameGeometry())

    def test_ensure_keeps_maximized_when_normal_outer_fits(self, cleanup_widgets):
        from PySide6.QtWidgets import QApplication

        child = _make_widget(cleanup_widgets, geometry=QRect(200, 150, 400, 300))
        child.show()
        QApplication.processEvents()
        child.setWindowState(Qt.WindowState.WindowMaximized)
        QApplication.processEvents()
        assert child.isMaximized() is True

        # 普通态外框 404x304 仍落在 500x400 内：直接对最大化外框 clamp
        # 会退出最大化，修复后必须保持最大化原状。
        wp.ensure_window_on_screen(child, available_rects=[QRect(0, 0, 500, 400)])
        assert child.isMaximized() is True

    def test_ensure_maximized_clamps_normal_and_restores_state(
        self, cleanup_widgets
    ):
        from PySide6.QtWidgets import QApplication

        child = _make_widget(cleanup_widgets, geometry=QRect(200, 150, 400, 300))
        child.show()
        QApplication.processEvents()
        child.setWindowState(Qt.WindowState.WindowMaximized)
        QApplication.processEvents()

        avail = QRect(0, 0, 300, 200)
        wp.ensure_window_on_screen(child, available_rects=[avail])
        assert child.isMaximized() is True
        left, top, right, bottom = wp.frame_margins(child)
        normal = child.normalGeometry()
        outer = QRect(
            normal.x() - left,
            normal.y() - top,
            normal.width() + left + right,
            normal.height() + top + bottom,
        )
        assert avail.contains(outer)

    def test_ensure_maximized_removed_screen_recenters_and_keeps_state(
        self, cleanup_widgets
    ):
        from PySide6.QtWidgets import QApplication

        child = _make_widget(cleanup_widgets, geometry=QRect(100, 100, 400, 300))
        child.show()
        QApplication.processEvents()
        child.setWindowState(Qt.WindowState.WindowMaximized)
        QApplication.processEvents()

        avail = QRect(2000, 100, 500, 400)
        wp.ensure_window_on_screen(child, available_rects=[avail])
        assert child.isMaximized() is True
        left, top, right, bottom = wp.frame_margins(child)
        normal = child.normalGeometry()
        outer = QRect(
            normal.x() - left,
            normal.y() - top,
            normal.width() + left + right,
            normal.height() + top + bottom,
        )
        assert avail.contains(outer)


class _FakeWindow:
    def __init__(self, *, minimized: bool = False, maximized: bool = False):
        self.minimized = minimized
        self.maximized = maximized
        self.saved_geometry = QByteArray(b"geom")

    def isMinimized(self) -> bool:
        return self.minimized

    def isMaximized(self) -> bool:
        return self.maximized

    def saveGeometry(self) -> QByteArray:
        return self.saved_geometry


class TestWindowGeometryMemoryFactory:
    def test_for_host_attr_read_write_and_none_host(self):
        class Host:
            pass

        host = Host()
        host.geom = "seed"
        memory = wp.WindowGeometryMemory.for_host_attr(lambda: host, "geom")
        assert memory._getter() == "seed"
        memory._setter("updated")
        assert host.geom == "updated"

        no_host = wp.WindowGeometryMemory.for_host_attr(lambda: None, "geom")
        assert no_host._getter() is None
        no_host._setter("ignored")

    def test_for_host_attr_missing_attr_and_require_attr(self):
        class Host:
            pass

        host = Host()
        optional = wp.WindowGeometryMemory.for_host_attr(lambda: host, "geom")
        assert optional._getter() is None
        optional._setter("created")
        assert host.geom == "created"

        class BareHost:
            pass

        bare = BareHost()
        strict = wp.WindowGeometryMemory.for_host_attr(
            lambda: bare, "geom", require_attr=True
        )
        strict._setter("ignored")
        assert not hasattr(bare, "geom")
        assert strict._getter() is None

    def test_for_settings_lazily_constructs_appsettings_per_access(self, monkeypatch):
        import src.core.settings as settings_module

        created: list[object] = []
        store = {"geom": None}

        class FakeSettings:
            def __init__(self):
                created.append(self)

            def get_geo(self):
                return store["geom"]

            def set_geo(self, value):
                store["geom"] = value

        monkeypatch.setattr(settings_module, "AppSettings", FakeSettings)
        memory = wp.WindowGeometryMemory.for_settings("get_geo", "set_geo")

        store["geom"] = "from-settings"
        assert memory._getter() == "from-settings"
        assert len(created) == 1

        memory._setter("to-settings")
        assert store["geom"] == "to-settings"
        assert len(created) == 2


class TestWindowGeometryMemorySave:
    def test_save_minimized_skips_by_default(self):
        written: list[object] = []
        memory = wp.WindowGeometryMemory(
            getter=lambda: None,
            setter=written.append,
            keep_maximized=True,
            clear_on_maximized=False,
        )
        window = _FakeWindow(minimized=True)
        assert memory.save(window) is False  # type: ignore[arg-type]
        assert written == []

    def test_save_minimized_clears_when_configured(self):
        written: list[object] = []
        memory = wp.WindowGeometryMemory(
            getter=lambda: None,
            setter=written.append,
            keep_maximized=True,
            clear_on_maximized=True,
        )
        window = _FakeWindow(minimized=True)
        assert memory.save(window) is True  # type: ignore[arg-type]
        assert written == [None]

    def test_save_maximized_skips_when_keep_maximized_false(self):
        written: list[object] = []
        memory = wp.WindowGeometryMemory(
            getter=lambda: None,
            setter=written.append,
            keep_maximized=False,
            clear_on_maximized=False,
        )
        window = _FakeWindow(maximized=True)
        assert memory.save(window) is False  # type: ignore[arg-type]
        assert written == []

    def test_save_maximized_clears_when_configured(self):
        written: list[object] = []
        memory = wp.WindowGeometryMemory(
            getter=lambda: None,
            setter=written.append,
            keep_maximized=False,
            clear_on_maximized=True,
        )
        window = _FakeWindow(maximized=True)
        assert memory.save(window) is True  # type: ignore[arg-type]
        assert written == [None]

    def test_save_maximized_when_keep_maximized_true(self):
        written: list[object] = []
        memory = wp.WindowGeometryMemory(
            getter=lambda: None,
            setter=written.append,
            keep_maximized=True,
            clear_on_maximized=False,
        )
        window = _FakeWindow(maximized=True)
        assert memory.save(window) is True  # type: ignore[arg-type]
        assert written == [window.saved_geometry]

    def test_save_normal_writes_save_geometry(self, cleanup_widgets):
        written: list[object] = []
        memory = wp.WindowGeometryMemory(
            getter=lambda: None,
            setter=written.append,
            keep_maximized=True,
        )
        window = _make_widget(cleanup_widgets, size=QSize(320, 240))
        assert memory.save(window) is True
        assert len(written) == 1
        blob = written[0]
        assert isinstance(blob, QByteArray)
        assert not blob.isEmpty()


class TestWindowGeometryMemoryRestore:
    def test_restore_none_returns_false_without_delegating(self, monkeypatch):
        calls: list[tuple] = []

        def fake_restore(*args, **kwargs):
            calls.append((args, kwargs))
            return True

        monkeypatch.setattr(wp, "restore_geometry_on_screen", fake_restore)
        memory = wp.WindowGeometryMemory(getter=lambda: None, setter=lambda _v: None)
        assert memory.restore(object()) is False  # type: ignore[arg-type]
        assert calls == []

    def test_restore_delegates_with_default_and_override(self, monkeypatch):
        calls: list[tuple] = []

        def fake_restore(window, geometry, *, available_rects=None, allow_maximized=True):
            calls.append((window, geometry, available_rects, allow_maximized))
            return True

        monkeypatch.setattr(wp, "restore_geometry_on_screen", fake_restore)
        window = object()
        geom = QByteArray(b"valid")
        rects = [PRIMARY]

        memory = wp.WindowGeometryMemory(
            getter=lambda: geom,
            setter=lambda _v: None,
            keep_maximized=False,
        )
        assert memory.restore(window) is True  # type: ignore[arg-type]
        assert calls[-1] == (window, geom, None, False)

        assert memory.restore(
            window,  # type: ignore[arg-type]
            allow_maximized=True,
            available_rects=rects,
        ) is True
        assert calls[-1] == (window, geom, rects, True)
