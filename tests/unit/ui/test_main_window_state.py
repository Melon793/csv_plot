"""R-16①：MainWindow 状态契约与 MainWindowBaseManager 弱引用契约纯单测。

免 QApplication 验证：
1. 子进程零重依赖导入守卫（不得拉起 PySide6/shiboken6/numpy/pandas/main_window）；
2. LoadState / VarPaneState / MarkStatsState 18 字段双向同步、懒初始化与引用语义；
3. del _thread / del _progress 与 monkeypatch.setattr(..., raising=False) 兼容（B1）；
4. MainWindowBaseManager weakref 契约（存活/GC 断开/无循环引用）；
5. AST 静态守卫：4 个 manager 不再直接或经 getattr/setattr/hasattr 触碰这 18 个私有字段。
"""

from __future__ import annotations

import ast
import gc
import subprocess
import sys
import weakref
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.main_window_base_manager import MainWindowBaseManager  # noqa: E402
from src.ui.main_window_state import (  # noqa: E402
    LoadState,
    MainWindowStateMixin,
    MarkStatsState,
    VarPaneState,
)


class _Host(MainWindowStateMixin):
    pass


# 18 个字段映射：(兼容属性名, 状态容器属性名, 字段名, 测试值)
_FIELD_CASES = [
    ("_is_loading_new_data", "load_state", "is_loading_new_data", True),
    ("_data_version", "load_state", "data_version", 7),
    ("_is_being_destroyed", "load_state", "is_being_destroyed", True),
    ("_thread", "load_state", "thread", object()),
    ("_progress", "load_state", "progress", object()),
    ("_last_open_dir", "load_state", "last_open_dir", "/tmp/demo"),
    ("_saved_cursor_mode", "load_state", "saved_cursor_mode", "2 pinned"),
    ("_saved_pinned_x_values", "load_state", "saved_pinned_x_values", [1.0, 2.0]),
    ("_enum_text_maps", "load_state", "enum_text_maps", {"sig": {0: "off"}}),
    ("_var_pane_collapsed", "var_pane_state", "collapsed", True),
    ("_var_pane_saved_width", "var_pane_state", "saved_width", 320),
    ("_var_pane_collapse_announced", "var_pane_state", "collapse_announced", True),
    ("_var_pane_width_save_timer", "var_pane_state", "width_save_timer", object()),
    ("_var_pane_stack", "var_pane_state", "stack", object()),
    ("_is_syncing_mark_region", "mark_stats_state", "is_syncing_mark_region", True),
    ("_mark_stats_dirty", "mark_stats_state", "dirty", True),
    ("_mark_stats_last_flush", "mark_stats_state", "last_flush", 12.5),
    ("_mark_stats_timer", "mark_stats_state", "timer", object()),
]

_MANAGERS = (
    ROOT / "src" / "ui" / "file_loader_manager.py",
    ROOT / "src" / "ui" / "layout_manager.py",
    ROOT / "src" / "ui" / "cursor_sync_manager.py",
    ROOT / "src" / "ui" / "plot_add_coordinator.py",
)

_NON_DESTROY_PRIVATE_NAMES = {
    name for name, _, _, _ in _FIELD_CASES if name != "_is_being_destroyed"
}


# ---------- 1. 零重依赖导入守卫 ----------

def test_import_pulls_no_heavy_dependencies():
    code = (
        "import sys; import src.ui.main_window_state as m; "
        "assert m.MainWindowStateMixin is not None; "
        "bad = [n for n in ('PySide6', 'shiboken6', 'numpy', 'pandas', "
        "'src.ui.main_window') if n in sys.modules]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"子进程导入守卫失败:\n{proc.stdout}\n{proc.stderr}"


# ---------- 2. 双向同步 + 懒初始化 + 引用语义 ----------

@pytest.mark.parametrize("init_explicitly", [True, False])
@pytest.mark.parametrize("prop,container,field_name,value", _FIELD_CASES)
def test_compat_property_and_state_stay_in_sync(
    init_explicitly, prop, container, field_name, value
):
    host = _Host()
    if init_explicitly:
        host._init_window_state()

    # 兼容属性写 → state 可见
    setattr(host, prop, value)
    state = getattr(host, container)
    assert getattr(state, field_name) is value

    # state 写 → 兼容属性可见
    sentinel = object() if not isinstance(value, (bool, int, float, str, list, dict)) else value
    setattr(state, field_name, sentinel)
    assert getattr(host, prop) is sentinel


def test_defaults_and_lazy_types():
    host = _Host()
    assert isinstance(host.load_state, LoadState)
    assert isinstance(host.var_pane_state, VarPaneState)
    assert isinstance(host.mark_stats_state, MarkStatsState)
    # B2：saved_width 默认必须为 None（不得为 0 或硬编码 280）
    assert host.var_pane_state.saved_width is None
    assert host._var_pane_saved_width is None


def test_enum_text_maps_returns_live_dict_reference():
    host = _Host()
    host._init_window_state()
    ref = host._enum_text_maps
    assert ref is host.load_state.enum_text_maps
    ref["speed"] = {0: "idle", 1: "run"}
    assert host.load_state.enum_text_maps == {"speed": {0: "idle", 1: "run"}}


# ---------- 3. B1：deleter 与 monkeypatch 兼容 ----------

def test_delete_thread_and_progress_resets_to_none():
    host = _Host()
    host._init_window_state()
    host._thread = object()
    host._progress = object()

    del host._thread
    del host._progress

    assert host._thread is None
    assert host.load_state.thread is None
    assert host._progress is None
    assert host.load_state.progress is None


def test_monkeypatch_progress_roundtrip(monkeypatch):
    host = _Host()
    host._init_window_state()
    fake = object()
    with monkeypatch.context() as mp:
        mp.setattr(host, "_progress", fake, raising=False)
        assert host.load_state.progress is fake
    assert host.load_state.progress is None


# ---------- 4. MainWindowBaseManager weakref 契约 ----------

def test_base_manager_weakref_contract():
    host = _Host()
    host_ref = weakref.ref(host)
    mgr = MainWindowBaseManager(host)
    assert mgr.mw is host

    del host
    gc.collect()
    assert host_ref() is None
    with pytest.raises(RuntimeError, match="garbage collected"):
        _ = mgr.mw


# ---------- 5. AST 静态契约守卫 ----------

def _is_mw_receiver(expr: ast.expr) -> bool:
    """判定是否为 MainWindow 接收者（排除 PlotWidget 的 pw/plot）。"""
    if isinstance(expr, ast.Name) and expr.id in ("mw", "main_window"):
        return True
    if (
        isinstance(expr, ast.Attribute)
        and expr.attr in ("mw", "_mw")
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "self"
    ):
        return True
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "parent"
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id == "self"
        and not expr.args
    ):
        return True
    return False


def test_managers_do_not_access_migrated_private_fields():
    violations: list[str] = []
    for path in _MANAGERS:
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            # 1) 属性访问：17 个非销毁字段全局禁碰；_is_being_destroyed 仅禁 mw 接收者
            if isinstance(node, ast.Attribute):
                if node.attr in _NON_DESTROY_PRIVATE_NAMES:
                    violations.append(f"{rel}:{node.lineno} attr .{node.attr}")
                elif node.attr == "_is_being_destroyed" and _is_mw_receiver(node.value):
                    violations.append(
                        f"{rel}:{node.lineno} mw attr ._is_being_destroyed"
                    )
            # 2) getattr/setattr/hasattr/_close_progress_attr 字符串参数
            if isinstance(node, ast.Call):
                func_name = None
                if isinstance(node.func, ast.Name) and node.func.id in (
                    "getattr",
                    "setattr",
                    "hasattr",
                ):
                    func_name = node.func.id
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "_close_progress_attr"
                ):
                    func_name = node.func.attr
                if func_name is None or len(node.args) < 2:
                    continue
                target, attr_node = node.args[0], node.args[1]
                if not (
                    isinstance(attr_node, ast.Constant)
                    and isinstance(attr_node.value, str)
                ):
                    continue
                attr_name = attr_node.value
                if attr_name in _NON_DESTROY_PRIVATE_NAMES:
                    violations.append(
                        f"{rel}:{node.lineno} {func_name}(..., {attr_name!r})"
                    )
                elif attr_name == "_is_being_destroyed" and _is_mw_receiver(target):
                    violations.append(
                        f"{rel}:{node.lineno} {func_name}(mw, '_is_being_destroyed')"
                    )
    assert not violations, "以下位置仍访问了已迁移的私有字段:\n" + "\n".join(violations)
