"""打包配置的防回归守卫：spec 的 excludes 不得切断任何一条导入链。

背景
----
打包版前后出现过两次同源事故，都是「excludes 排掉了运行时真正需要的模块」：

1. ``asyncio`` 被排除，而 python-can 的 ``can/__init__.py`` 顶层就
   ``from .listener import ...`` / ``from .notifier import Notifier``，这两个
   模块顶层 ``import asyncio`` → 打包版 ``from can import BLFReader`` 抛
   ``ModuleNotFoundError: No module named 'asyncio'``，表现为「读不了 BLF」，
   而报错文案却写「python-can 库未安装」，根因与表象完全对不上。
2. ``PySide6.QtSvg`` 被排除，而 ``src/ui/export/renderer.py`` 顶层就
   ``from PySide6.QtSvg import QSvgGenerator`` → 打包版打开导出工作台直接崩：
   ``ModuleNotFoundError: No module named 'PySide6.QtSvg'``。

守卫方式
--------
两条互补的不变量：

- **应用自身**：扫 ``src/**.py`` 的绝对 import，断言 excludes 不覆盖其中任何一个
  （含其子模块）。这条能抓住上面第 2 次事故，以及未来任何新增的 PySide6 /
  第三方 import。
- **第三方传递依赖**：用 AST 静态分析算出 ``import can`` 的标准库依赖闭包，
  断言与 excludes 不相交。这条能抓住上面第 1 次事故 —— 应用代码里看不到
  ``asyncio``，只有顺着 python-can 的导入链才看得出来。

只守「被排除的包 vs 被 import 的模块」，不守「被排除的子模块 vs 它的父包」：
spec 故意逐个排除 23 个 ``can.interfaces.*`` 硬件后端，它们在
``can/interfaces/__init__.py`` 里只是 ``BACKENDS`` 字典中的名字、按需导入，
排除不影响 ``import can`` 本身。
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "scripts" / "csv_plot_pyinstaller.spec"
CAN_ROOT = "can"


def _spec_excludes() -> set[str]:
    """取出 spec 里 ``excludes=[...]`` 的内容。

    用 AST 解析而不是执行 spec：spec 需要 PyInstaller 才能跑，测试环境不该
    为了读一个字符串列表而依赖它。
    """
    tree = ast.parse(SPEC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "excludes":
                return set(ast.literal_eval(kw.value))
    raise AssertionError("spec 里找不到 excludes 列表")


def _app_imported_modules() -> dict[str, set[str]]:
    """``src/**.py`` 里所有绝对 import 的模块名 → 引入位置。"""
    used: dict[str, set[str]] = {}
    for py in sorted((ROOT / "src").rglob("*.py")):
        try:
            tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:  # pragma: no cover - 源码语法异常
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
                names += [f"{node.module}.{a.name}" for a in node.names]
            for name in names:
                if name.split(".")[0] in ("src", "__future__"):
                    continue
                used.setdefault(name, set()).add(
                    f"{py.relative_to(ROOT)}:{node.lineno}"
                )
    return used


def _can_package_dir() -> Path:
    """python-can 的安装目录（未安装则跳过 —— 它是项目依赖，正常都在）。"""
    spec = importlib.util.find_spec(CAN_ROOT)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("python-can 未安装，跳过打包依赖闭包检查")
    return Path(list(spec.submodule_search_locations)[0])


def _resolve_relative(mod: str, is_pkg: bool, node: ast.ImportFrom) -> str | None:
    """把 ``from .x import y`` 解析成绝对模块名；绝对导入直接返回 module。"""
    if not node.level:
        return node.module
    parts = mod.split(".")
    pkg_parts = parts if is_pkg else parts[:-1]
    keep = len(pkg_parts) - (node.level - 1)
    if keep < 0:
        return None
    prefix = pkg_parts[:keep]
    return ".".join(prefix + ([node.module] if node.module else []))


def _can_stdlib_closure() -> dict[str, set[str]]:
    """``import can`` 会拉进来的标准库顶层模块 → 引入位置（模块:行号）。"""
    pkg_dir = _can_package_dir()
    stdlib = set(sys.stdlib_module_names)
    seen: set[str] = set()
    stdlib_deps: dict[str, set[str]] = {}

    def path_of(mod: str) -> tuple[Path | None, bool]:
        rel = mod.split(".")[1:]
        p = pkg_dir.joinpath(*rel).with_suffix(".py")
        if p.exists():
            return p, False
        p = pkg_dir.joinpath(*rel) / "__init__.py"
        return (p, True) if p.exists() else (None, False)

    def walk(mod: str) -> None:
        if mod in seen:
            return
        seen.add(mod)
        path, is_pkg = path_of(mod)
        if path is None:
            return
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:  # pragma: no cover - 第三方源码异常
            return
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if alias.name == CAN_ROOT or alias.name.startswith(CAN_ROOT + "."):
                        walk(alias.name)
                    elif top in stdlib:
                        stdlib_deps.setdefault(top, set()).add(f"{mod}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_relative(mod, is_pkg, node)
                if not base:
                    continue
                if base == CAN_ROOT or base.startswith(CAN_ROOT + "."):
                    walk(base)
                    for alias in node.names:
                        sub = f"{base}.{alias.name}"
                        if path_of(sub)[0] is not None:
                            walk(sub)
                elif base.split(".")[0] in stdlib:
                    stdlib_deps.setdefault(
                        base.split(".")[0], set()
                    ).add(f"{mod}:{node.lineno}")

    walk(CAN_ROOT)
    return stdlib_deps


def test_asyncio_is_not_excluded():
    """asyncio 被排除 = 打包版读不了 BLF（can.listener / can.notifier 顶层要它）。"""
    assert "asyncio" not in _spec_excludes()


def test_qtsvg_is_not_excluded():
    """QtSvg 被排除 = 打包版打不开导出工作台（renderer.py 顶层要 QSvgGenerator）。"""
    assert "PySide6.QtSvg" not in _spec_excludes()


def test_excludes_does_not_cut_app_import_chain():
    """excludes 不得覆盖 src/ 里 import 的任何模块（含其子模块）。

    冲突判定：exclude E 与 import M 冲突，当且仅当 E == M 或 M 以 "E." 开头
    （排除一个包，它的子模块会一起消失）。反之，排除子模块不影响 import
    父包 —— spec 排除 23 个 ``can.interfaces.*`` 硬件后端靠的就是这条。
    """
    excludes = _spec_excludes()
    used = _app_imported_modules()
    conflicts: dict[str, list[str]] = {}
    for name in used:
        for e in excludes:
            if e == name or name.startswith(e + "."):
                conflicts.setdefault(e, []).append(name)
    assert not conflicts, (
        "spec 的 excludes 覆盖了应用代码真正 import 的模块，打包版会抛 "
        f"ModuleNotFoundError: {conflicts}"
    )


def test_excludes_does_not_cut_python_can_import_chain():
    """excludes 与 ``import can`` 的标准库依赖闭包不得相交。"""
    excludes = _spec_excludes()
    closure = _can_stdlib_closure()
    hit = sorted(m for m in closure if m in excludes)
    assert not hit, (
        "spec 的 excludes 排除了 python-can 运行时依赖的模块，"
        f"打包版会抛 ModuleNotFoundError: {hit}"
    )


def test_can_stdlib_closure_is_detected():
    """守卫自身要有效：闭包里必须真的能看到 asyncio，否则上面的断言是空转。"""
    closure = _can_stdlib_closure()
    assert "asyncio" in closure, "闭包分析没抓到 asyncio，守卫可能失效"
