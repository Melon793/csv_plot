"""打包配置的防回归守卫：spec 的 excludes 不得切断 python-can 的导入链。

背景
----
打包版曾把 ``asyncio`` 放进 PyInstaller 的 ``excludes``，而 python-can 的
``can/__init__.py`` 顶层就 ``from .listener import ...`` / ``from .notifier
import Notifier``，这两个模块顶层 ``import asyncio``。于是打包产物里
``from can import BLFReader`` 抛 ``ModuleNotFoundError: No module named
'asyncio'``，用户看到的却是「python-can 库未安装。请运行: uv add python-can」——
根因与表象完全对不上，排查成本极高（详见 .qoder/ 下的打包方案记录）。

守卫方式
--------
用 AST 静态分析算出 ``import can`` 会拉进来的**标准库**依赖闭包（只跟 can
包内部与标准库，第三方库不追），断言它与 spec 的 ``excludes`` 不相交。
以后谁再往 excludes 里加标准库模块，只要踩到 python-can 的依赖链就会立刻
失败，而不是等打包产物到用户手里才炸。

只守标准库、不守 can 包自身的模块：spec 故意逐个排除 23 个硬件后端子模块
（``can.interfaces.*``），它们在 ``can/interfaces/__init__.py`` 里只是
``BACKENDS`` 字典中的名字，按需导入，排除是安全的。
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
