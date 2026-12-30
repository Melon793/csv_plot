"""R-16③ `StatusBarController` 的单元守卫。

钉住四件事：
1. 4 份抽屉规约（`_DRAWER_SPECS`）与 `open_drawer` 的闸门次序 / keep 语义；
2. 懒建与复用（加载中、无数据时绝不建抽屉）；
3. 状态栏常量在 `main_window` 与 `status_bar_controller` 是**同一对象**；
4. 没有 `status_bar_controller` 的极简宿主（含 SimpleNamespace）调用
   `MainWindow` 的薄委托不报错、行为正确。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.ui import main_window as main_window_module
from src.ui import status_bar_controller as sbc
from src.ui.main_window import MainWindow
from src.ui.status_bar_controller import StatusBarController, _DRAWER_SPECS, _DrawerSpec


class _Drawer:
    """记录 open_for 入参的抽屉替身。"""

    def __init__(self, result: bool = True):
        self.result = result
        self.calls: list[tuple[tuple, dict]] = []

    def open_for(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


class _Timer:
    def __init__(self):
        self.started: list[int] = []
        self.stopped = 0

    def start(self, ms=0):
        self.started.append(ms)

    def stop(self):
        self.stopped += 1


class _Host:
    """只提供 controller 会碰到的成员的最小宿主（可弱引用）。"""

    def __init__(self, *, loading: bool = False, loader=None):
        self._loading = loading
        self.loader = loader
        self._last_load_elapsed = 1.25
        self.broadcasts: list[tuple[str, str]] = []
        self.gate_calls: list[str] = []
        self.closed: list[object] = []
        self.cleared = 0
        self.busy_cursor: list[bool] = []
        self.sync_calls = 0
        self._status_busy = False
        self._loading_path = ""
        self._load_elapsed_started = 0.0
        self._message_hide_timer = _Timer()
        self._load_elapsed_timer = _Timer()

    # --- 宿主薄委托的替身 ---
    def reject_when_loading(self, action: str) -> bool:
        self.gate_calls.append(action)
        if not self._loading:
            return False
        self._broadcast(f"正在加载数据，请稍候再{action}", level="warn")
        return True

    def _broadcast(self, message: str, level: str = "info") -> None:
        self.broadcasts.append((message, level))

    def _close_status_drawers(self, keep=None) -> None:
        self.closed.append(keep)

    def clear_status_message(self) -> None:
        self.cleared += 1

    def sync_action_buttons(self) -> None:
        self.sync_calls += 1

    def _set_busy_cursor(self, busy: bool) -> None:
        self.busy_cursor.append(busy)

    def _status_drawers(self) -> list:
        return [
            drawer
            for drawer in (
                getattr(self, "_file_info_drawer", None),
                getattr(self, "_axis_drawer", None),
                getattr(self, "_can_db_drawer", None),
            )
            if drawer is not None
        ]


def _ctrl(host: _Host) -> StatusBarController:
    return StatusBarController(host)


# ---------- 规约表 ----------

def test_drawer_specs_cover_four_keys():
    assert set(_DRAWER_SPECS) == {"file_info", "file_detail", "axis", "can"}
    for spec in _DRAWER_SPECS.values():
        assert isinstance(spec, _DrawerSpec)


def test_unknown_key_raises_key_error():
    host = _Host(loader=object())
    with pytest.raises(KeyError):
        _ctrl(host).open_drawer("__nope__")


# ---------- 闸门次序 ----------

def test_loading_gate_precedes_loader_check():
    """加载中且无 loader：只走加载闸门，不播"尚未加载数据文件"。"""
    host = _Host(loading=True, loader=None)
    _ctrl(host).open_drawer("file_info")

    assert host.gate_calls == ["查看文件信息"]
    assert host.broadcasts == [("正在加载数据，请稍候再查看文件信息", "warn")]
    assert not hasattr(host, "_file_info_drawer"), "加载期不该懒建抽屉"


def test_no_data_broadcasts_and_does_not_open():
    host = _Host(loader=None)
    _ctrl(host).open_drawer("axis")

    assert host.gate_calls == ["改 x 轴基准"]
    assert host.broadcasts == [("尚未加载数据文件", "warn")]
    assert host.closed == []
    assert not hasattr(host, "_axis_drawer")


def test_can_drawer_not_opened_without_data():
    host = _Host(loader=None)
    host._can_db_drawer = _Drawer()
    _ctrl(host).open_drawer("can")

    assert host.broadcasts == [("尚未加载数据文件", "warn")]
    assert host._can_db_drawer.calls == []


# ---------- 打开语义 ----------

def test_file_info_keeps_self_and_passes_elapsed():
    host = _Host(loader=object())
    drawer = _Drawer()
    host._file_info_drawer = drawer

    _ctrl(host).open_drawer("file_info")

    assert host.gate_calls == ["查看文件信息"]
    assert host.closed == [drawer]
    assert drawer.calls == [((host,), {"elapsed_s": 1.25})]
    assert host.broadcasts == []


def test_file_detail_closes_all_and_passes_loader():
    host = _Host(loader=object())
    dialog = _Drawer()
    host._file_detail_dialog = dialog

    _ctrl(host).open_drawer("file_detail")

    assert host.gate_calls == ["查看文件详情"]
    assert host.closed == [None]
    assert dialog.calls == [((host.loader,), {})]


def test_axis_and_can_keep_self():
    for key, action in (("axis", "改 x 轴基准"), ("can", "重选 CAN 数据库")):
        host = _Host(loader=object())
        drawer = _Drawer()
        setattr(host, "_axis_drawer" if key == "axis" else "_can_db_drawer", drawer)

        _ctrl(host).open_drawer(key)

        assert host.gate_calls == [action]
        assert host.closed == [drawer]
        assert drawer.calls == [((host,), {})]


@pytest.mark.parametrize(
    "key,action,failure",
    [
        ("file_info", "查看文件信息", "窗口高度不足，放大主窗口后再查看文件信息"),
        ("file_detail", "查看文件详情", "当前文件没有可展示的文件级信息"),
        ("axis", "改 x 轴基准", "窗口高度不足，放大主窗口后再设置 x 轴基准"),
        ("can", "重选 CAN 数据库", "窗口高度不足，放大主窗口后再查看 CAN 数据库"),
    ],
)
def test_open_failure_broadcasts_exact_message(key, action, failure):
    host = _Host(loader=object())
    drawer = _Drawer(result=False)
    attr = {
        "file_info": "_file_info_drawer",
        "file_detail": "_file_detail_dialog",
        "axis": "_axis_drawer",
        "can": "_can_db_drawer",
    }[key]
    setattr(host, attr, drawer)

    _ctrl(host).open_drawer(key)

    assert host.gate_calls == [action]
    assert host.broadcasts == [(failure, "warn")]


def test_file_detail_absent_from_status_drawers():
    host = _Host(loader=object())
    file_info, axis, can = _Drawer(), _Drawer(), _Drawer()
    host._file_info_drawer = file_info
    host._axis_drawer = axis
    host._can_db_drawer = can
    host._file_detail_dialog = _Drawer()

    assert _ctrl(host).status_drawers() == [file_info, axis, can]


# ---------- 懒建 / 复用 ----------

def test_lazy_drawers_are_created_once_and_reused(monkeypatch):
    created: list[object] = []

    class _FakeInfo:
        def __init__(self, mw):
            created.append(mw)

        def open_for(self, mw, elapsed_s=None):
            return True

    monkeypatch.setattr("src.ui.widgets.status_drawer.FileInfoDrawer", _FakeInfo)

    host = _Host(loader=object())
    ctrl = _ctrl(host)
    ctrl.open_drawer("file_info")
    first = host._file_info_drawer
    ctrl.open_drawer("file_info")

    assert isinstance(first, _FakeInfo)
    assert created == [host], "已有实例必须复用，不能重复懒建"
    assert host._file_info_drawer is first


def test_can_spec_has_no_factory():
    """CAN 抽屉开机即建（init_status_bar），规约里不该再有懒建工厂。"""
    assert _DRAWER_SPECS["can"].factory is None
    assert _DRAWER_SPECS["can"].keep_self is True
    for key in ("file_info", "file_detail", "axis"):
        assert _DRAWER_SPECS[key].factory is not None


# ---------- 常量同一对象 ----------

def test_status_constants_are_shared_objects():
    assert (
        main_window_module.STATUS_MESSAGE_TIMEOUT_MS
        is sbc.STATUS_MESSAGE_TIMEOUT_MS
    )
    assert (
        main_window_module.STATUS_MESSAGE_WIDTH_RATIO
        is sbc.STATUS_MESSAGE_WIDTH_RATIO
    )
    assert main_window_module.CAN_SEGMENT_RESERVE is sbc.CAN_SEGMENT_RESERVE


# ---------- 无 controller 的宿主 ----------

def test_announce_cleared_plots_on_bare_host():
    calls: list[tuple[str, str]] = []
    host = SimpleNamespace(_broadcast=lambda m, level="info": calls.append((m, level)))

    MainWindow._announce_cleared_plots(host, "已清除全部页", 7)
    MainWindow._announce_cleared_plots(host, "已清除当前子图", 0)

    assert calls == [("已清除全部页 · 7 条曲线", "info")]


def test_update_title_on_bare_host():
    titles: list[str] = []
    host = SimpleNamespace(defaultTitle="CSV Plot", setWindowTitle=titles.append)

    MainWindow._update_title(host, "/tmp/data.csv")
    MainWindow._update_title(host)

    assert titles == ["data.csv - CSV Plot", "CSV Plot"]


def test_axis_segment_text_on_bare_host():
    host = SimpleNamespace(loader=None, _factor_default=1)

    assert MainWindow._axis_segment_text(host, 1.0, 0.0) == "x轴：Index"
    assert MainWindow._axis_segment_text(host, 2.0, 0.0) == (
        "x轴：Index（比例系数:2, 偏移量:0）"
    )
    assert MainWindow._axis_segment_text(host, 1.0, 0.0, True) == (
        "x轴：Index（比例系数:1, 偏移量:0）"
    )


def test_guarded_delegates_are_safe_no_ops_without_controller():
    host = SimpleNamespace()

    assert MainWindow._status_drawers(host) == []
    MainWindow._reapply_status_elision(host)
    MainWindow._reposition_status_drawers(host)
    MainWindow._close_status_drawers(host)
    MainWindow._set_plot_add_pending(host, 3, "x")


# ---------- 覆写 spy 必须命中 ----------

def test_open_drawer_hits_overridden_close_and_broadcast():
    host = _Host(loader=object())
    host._axis_drawer = _Drawer(result=False)

    _ctrl(host).open_drawer("axis")

    assert host.closed == [host._axis_drawer]
    assert host.broadcasts == [("窗口高度不足，放大主窗口后再设置 x 轴基准", "warn")]


def test_begin_and_end_load_feedback_hit_host_hooks():
    host = _Host(loader=object())
    ctrl = _ctrl(host)

    ctrl.begin_load_feedback("/tmp/a.csv")

    assert host._status_busy is True
    assert host.sync_calls == 1
    assert host.closed == [None]
    assert host.broadcasts == [("正在加载 a.csv … 0s", "info")]
    assert host.busy_cursor == [True]
    assert host._load_elapsed_timer.started == [0]

    ctrl.end_load_feedback("完成", level="warn")
    assert host._status_busy is False
    assert host.broadcasts[-1] == ("完成", "warn")
    assert host.busy_cursor == [True, False]

    ctrl.end_load_feedback()
    assert host.cleared == 1, "无 hint 时必须走宿主的 clear_status_message"


def test_announce_helpers_hit_broadcast_spy():
    host = _Host(loader=object())
    ctrl = _ctrl(host)

    ctrl.announce_applied("套用模板", 0.87, ["a", "b"])
    ctrl.announce_applied("套用模板", 1.0, [])
    ctrl.announce_cleared_plots("已清除全部页", 3)
    ctrl.announce_cleared_plots("已清除全部页", 0)
    ctrl.show_status_message("导出完成")

    assert host.broadcasts == [
        ("套用模板 · 匹配 87%（2 个变量缺失）", "warn"),
        ("套用模板 · 匹配 100%", "info"),
        ("已清除全部页 · 3 条曲线", "info"),
        ("导出完成", "info"),
    ]


# ---------------------------------------------------------------------------
# R-16⑤：公开入口 + 跨 manager 私有调用静态守卫
# ---------------------------------------------------------------------------

def test_cursor_sync_public_entry_points_and_thin_aliases():
    """`refresh_baseline_density` / `sync_min_xrange` 是公开实现，旧名是薄别名。"""
    import inspect

    from src.ui.cursor_sync_manager import CursorSyncManager

    assert callable(CursorSyncManager.refresh_baseline_density)
    assert callable(CursorSyncManager.sync_min_xrange)

    alias_density = inspect.getsource(CursorSyncManager._compute_baseline_density)
    alias_xrange = inspect.getsource(CursorSyncManager._sync_min_xrange)
    assert "refresh_baseline_density" in alias_density
    assert "sync_min_xrange" in alias_xrange
    # 薄别名不得复制实现体
    assert alias_density.count("def ") == 1
    assert alias_xrange.count("def ") == 1


_CORE_MANAGER_FILES = (
    "file_loader_manager.py",
    "layout_manager.py",
    "cursor_sync_manager.py",
    "plot_config_manager.py",
    "plot_add_coordinator.py",
    "status_bar_controller.py",
    "page_controller.py",
)
_MANAGER_NAMES = {
    "file_loader_manager",
    "layout_manager",
    "cursor_sync_manager",
    "plot_config_manager",
}


def test_no_cross_manager_private_calls_in_core_files():
    """核心文件不得再经 manager 对象调私有方法（AST 静态守卫）。"""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    offenders: list[str] = []
    for name in _CORE_MANAGER_FILES:
        path = root / "src" / "ui" / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            attr = node.func.attr
            if not attr.startswith("_"):
                continue
            chain: list[str] = []
            cur = node.func.value
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                chain.append(cur.id)
            if _MANAGER_NAMES & set(chain):
                offenders.append(f"{name}:{node.lineno} -> {attr}")
    assert not offenders, f"仍有跨 manager 私有调用：{offenders}"

