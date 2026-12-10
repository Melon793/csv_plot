"""打包配置守卫：打包配置的排除项不得切断任何一条运行时导入链。

背景
----
打包版先后出过两次同源事故，都是「打包配置排掉了运行时真正需要的模块」：

1. ``asyncio`` 被排除 —— python-can 的 ``can/__init__.py`` 顶层就
   ``from .listener import ...`` / ``from .notifier import Notifier``，这两个
   模块顶层 ``import asyncio``。打包版 ``from can import BLFReader`` 直接抛
   ``ModuleNotFoundError: No module named 'asyncio'``，表现为「读不了 BLF」，
   而报错文案写的是「python-can 未安装」，根因与表象完全对不上。
2. ``PySide6.QtSvg`` 被排除 —— ``src/ui/export/renderer.py`` 顶层就
   ``from PySide6.QtSvg import QSvgGenerator``。打包版打开导出工作台直接崩：
   ``ModuleNotFoundError: No module named 'PySide6.QtSvg'``。

两次都是「能启动、点某个功能才崩」，且都在用户手里才暴露。守卫的目标是把它
前移到构建期：配置有问题就让构建失败，而不是产出一个坏包。

三处复用
--------
* ``scripts/csv_plot_pyinstaller.spec`` —— 构建**前**自检（配置层）。
* ``scripts/build_exe_pyinstaller`` / ``.bat`` —— 构建**后**扫 warn 文件复核
  （产物层：只有分析阶段才知道的东西，只有 warn 里能看到）。
* ``tests/unit/test_pyinstaller_spec.py`` —— 把不变量固化成单测。

冲突判定
--------
exclude E 与 import M 冲突，当且仅当 ``E == M`` 或 M 以 ``"E."`` 开头
（排除一个包，它的子模块会一起消失）。反之，排除子模块不影响 import 它的
父包 —— spec 故意逐个排除 23 个 ``can.interfaces.*`` 硬件后端就靠这条
（它们在 ``can/interfaces/__init__.py`` 里只是 ``BACKENDS`` 字典中的名字，
按需导入）。
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import sys
from pathlib import Path

CAN_ROOT = "can"

#: 允许被排除的模块（附理由）。
#: asammdf：Nuitka 路径（build_win.py）刻意不编译它，而是构建后把整个包复制
#: 进产物并编译成 .pyc；PyInstaller 路径没有这个机制，但同一条豁免对两条
#: 路径都成立，不会在 PyInstaller 侧误伤（那边根本没排除 asammdf）。
ALLOWED_EXCLUDES: dict[str, str] = {
    "asammdf": "Nuitka 路径由构建脚本复制 .pyc 进产物，见 build_win.py",
}


def spec_excludes(spec_path) -> set[str]:
    """取出 PyInstaller spec 里 ``excludes=[...]`` 的内容。

    用 AST 解析而不是执行 spec：spec 需要 PyInstaller 才能跑，检查本身不该
    依赖它。
    """
    tree = ast.parse(Path(spec_path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "excludes":
                return set(ast.literal_eval(kw.value))
    raise AssertionError("spec 里找不到 excludes 列表")


def app_imported_modules(src_dir) -> dict[str, set[str]]:
    """应用代码（``src/**.py``）里所有绝对 import 的模块名 -> 引入位置。"""
    used: dict[str, set[str]] = {}
    for py in sorted(Path(src_dir).rglob("*.py")):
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
                used.setdefault(name, set()).add(f"{py}:{node.lineno}")
    return used


def _resolve_relative(mod: str, is_pkg: bool, node) -> str | None:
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


def package_stdlib_closure(root: str) -> dict[str, set[str]]:
    """``import <root>`` 会拉进来的标准库顶层模块 -> 引入位置。"""
    spec = importlib.util.find_spec(root)
    if spec is None or not spec.submodule_search_locations:
        return {}
    pkg_dir = Path(list(spec.submodule_search_locations)[0])
    stdlib = set(sys.stdlib_module_names)
    seen: set[str] = set()
    deps: dict[str, set[str]] = {}

    def path_of(mod: str):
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
                    if alias.name == root or alias.name.startswith(root + "."):
                        walk(alias.name)
                    elif top in stdlib:
                        deps.setdefault(top, set()).add(f"{mod}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_relative(mod, is_pkg, node)
                if not base:
                    continue
                if base == root or base.startswith(root + "."):
                    walk(base)
                    for alias in node.names:
                        sub = f"{base}.{alias.name}"
                        if path_of(sub)[0] is not None:
                            walk(sub)
                elif base.split(".")[0] in stdlib:
                    deps.setdefault(base.split(".")[0], set()).add(f"{mod}:{node.lineno}")

    walk(root)
    return deps


def can_stdlib_closure() -> dict[str, set[str]]:
    """``import can`` 的标准库依赖闭包。"""
    return package_stdlib_closure(CAN_ROOT)


def find_conflicts(excludes, imported) -> dict[str, list[str]]:
    """找出「排除项」与「被 import 的模块」之间的冲突。"""
    conflicts: dict[str, list[str]] = {}
    for name in imported:
        for e in excludes:
            if e in ALLOWED_EXCLUDES:
                continue
            if e == name or name.startswith(e + "."):
                conflicts.setdefault(e, []).append(name)
    return conflicts


def warn_conflicts(warn_path, imported) -> list[str]:
    """扫 PyInstaller 的 warn 文件，找「被排除、却确实被需要」的模块。

    warn 里的 ``excluded module named X - imported by Y`` 是产物层的信号：分析
    阶段确认 X 被排除，且确实有模块 import 它。判定沿用配置层的同一把尺子，
    因此不会把「导入者自己也已被排除」的链条误报出来。
    """
    text = Path(warn_path).read_text(encoding="utf-8", errors="replace")
    hits: list[str] = []
    for line in text.splitlines():
        m = re.search(r"excluded module named ([\w.]+)", line)
        if not m:
            continue
        excluded = m.group(1)
        if excluded in ALLOWED_EXCLUDES:
            continue
        if find_conflicts({excluded}, imported):
            hits.append(line.strip())
    return hits


def collect_conflicts(spec_path, src_dir) -> dict[str, list[str]]:
    """配置层自检：spec 的 excludes 与应用导入链 / python-can 闭包的冲突。"""
    excludes = spec_excludes(spec_path)
    imported = dict(app_imported_modules(src_dir))
    conflicts = find_conflicts(excludes, imported)
    for key, names in find_conflicts(excludes, can_stdlib_closure()).items():
        conflicts.setdefault(key, names)
    return conflicts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="打包配置守卫")
    parser.add_argument("--spec", required=True, help="PyInstaller spec 路径")
    parser.add_argument("--src", default=None, help="应用源码目录（默认 <spec 上级>/src）")
    parser.add_argument("--warn", default=None, help="PyInstaller warn 文件路径")
    args = parser.parse_args(argv)

    spec_path = Path(args.spec).resolve()
    src_dir = Path(args.src).resolve() if args.src else spec_path.parent.parent / "src"

    conflicts = collect_conflicts(spec_path, src_dir)
    if conflicts:
        print("[打包守卫] 配置层冲突，构建中止：", file=sys.stderr)
        for excluded, names in sorted(conflicts.items()):
            print(f"  - excludes 里的 {excluded} 与 import {sorted(names)[:3]} 冲突",
                  file=sys.stderr)
        return 2

    if args.warn:
        imported = dict(app_imported_modules(src_dir))
        imported.update(can_stdlib_closure())
        hits = warn_conflicts(Path(args.warn), imported)
        if hits:
            print("[打包守卫] 产物层告警：以下模块被排除却仍被需要", file=sys.stderr)
            for line in hits:
                print(f"  - {line}", file=sys.stderr)
            return 2

    print("[打包守卫] 通过：excludes 未切断任何导入链")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
