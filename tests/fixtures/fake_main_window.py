"""组件测试共享的 MainWindow 轻薄替身工厂（T-P2-8）。

收敛 3 组高度同构的 ``FakeMainWindow`` 定义（游标/绘图上下文、文件加载器、
异步添加协调器），均继承 ``MainWindowStateMixin`` 以对齐 R-16① 的显式状态契约。
4 份专用领域替身（``_vid_shared`` / ``exec_dialog_lifecycle`` /
``variable_actions_current_page`` / ``window_placement_multiscreen``）保持独立，
不做过度抽象。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QPushButton, QWidget

from src.ui.main_window_state import MainWindowStateMixin

_DEFAULT = object()


class FakeLayoutManagerStub:
    """最小 LayoutManager 占位：记录标记统计刷新调用次数。"""

    def __init__(self) -> None:
        self.refresh_calls = 0

    def request_mark_stats_refresh(self, *_args: Any, **_kwargs: Any) -> None:
        self.refresh_calls += 1


class FakeCursorSyncStub:
    """最小 CursorSyncManager 占位：公开入口与薄别名都提供空实现。"""

    def sync_min_xrange(self) -> None:
        pass

    def _sync_min_xrange(self) -> None:
        self.sync_min_xrange()


class FakeMainWindowBase(MainWindowStateMixin):
    """纯 Python 宿主基类：无 ``__slots__``，可被 ``weakref.ref`` 引用。"""

    def __init__(self, **overrides: Any) -> None:
        self._init_window_state()
        for key, value in overrides.items():
            setattr(self, key, value)


class FakeMainWindowWidget(QWidget, MainWindowStateMixin):
    """Qt ``QWidget`` 宿主基类：内置状态栏消息记录列表。"""

    def __init__(self, parent: QWidget | None = None, **overrides: Any) -> None:
        super().__init__(parent)
        self._init_window_state()
        self.status_messages: list[str] = []
        for key, value in overrides.items():
            setattr(self, key, value)

    def _show_status_message(self, message: str) -> None:
        self.status_messages.append(message)


def make_cursor_fake_main_window(
    *,
    cursor_sync_manager: Any = _DEFAULT,
    with_mark_region: bool = False,
    **overrides: Any,
) -> FakeMainWindowWidget:
    """游标 / 绘图上下文组预设替身。"""
    mw = FakeMainWindowWidget()
    mw.cursor_btn = QPushButton(mw)
    mw.cursor_btn.setCheckable(True)
    mw.cursor_btn.setChecked(True)
    mw.cursor_values_hidden = False
    mw.layout_manager = FakeLayoutManagerStub()
    mw.cursor_mode = "1 free cursor"
    mw.pinned_x_values = []
    mw._is_syncing_crosshair = False
    mw._pending_crosshair_x = None
    mw._crosshair_update_timer = QTimer(mw)
    mw.plot_widgets = []
    mw.loader = None
    mw.value_cache = OrderedDict()
    mw._baseline_density = 0.0
    mw._global_max_density = 0.0
    mw.cursor_sync_manager = (
        FakeCursorSyncStub()
        if cursor_sync_manager is _DEFAULT
        else cursor_sync_manager
    )
    if with_mark_region:
        mw.mark_stats_window = None
        mw.mark_region_btn = QPushButton(mw)
    for key, value in overrides.items():
        setattr(mw, key, value)
    return mw


def make_loader_fake_main_window(
    *,
    is_loading_new_data: bool = False,
    data_version: int = 0,
    buttons_enabled: bool = True,
    reload_btn: Any = None,
    **overrides: Any,
) -> FakeMainWindowWidget:
    """文件加载器按钮组预设替身。"""
    mw = FakeMainWindowWidget()
    mw.load_btn = QPushButton(mw)
    mw.reload_btn = reload_btn if reload_btn is not None else QPushButton(mw)
    if not buttons_enabled:
        mw.load_btn.setEnabled(False)
        mw.reload_btn.setEnabled(False)
    mw.plot_widgets = []
    mw.loader = None
    mw.load_state.is_loading_new_data = is_loading_new_data
    mw.load_state.data_version = data_version
    for key, value in overrides.items():
        setattr(mw, key, value)
    return mw


def make_coordinator_fake_main_window(
    loader: Any = None,
    **overrides: Any,
) -> FakeMainWindowBase:
    """异步添加协调器组预设替身（纯 Python，无 Qt 控件开销）。"""
    mw = FakeMainWindowBase(
        loader=loader,
        layout_manager=FakeLayoutManagerStub(),
        pages=[],
    )
    for key, value in overrides.items():
        setattr(mw, key, value)
    return mw
