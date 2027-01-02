"""打包配置的防回归守卫。

实现见 ``scripts/packaging_guard.py``（与 spec 的构建前自检、打包脚本的构建后
复核共用同一份逻辑）。这里只负责把不变量钉成单测。

背景
----
打包版前后出过两次同源事故，都是「打包配置排掉了运行时真正需要的模块」：

1. ``asyncio`` 被排除 —— python-can 的 ``can/__init__.py`` 顶层就
   ``from .listener import ...`` / ``from .notifier import Notifier``，这两个
   模块顶层 ``import asyncio`` → 打包版 ``from can import BLFReader`` 抛
   ``ModuleNotFoundError: No module named 'asyncio'``，表现为「读不了 BLF」，
   而报错文案写「python-can 未安装」，根因与表象完全对不上。
2. ``PySide6.QtSvg`` 被排除 —— ``src/ui/export/renderer.py`` 顶层就
   ``from PySide6.QtSvg import QSvgGenerator`` → 打包版打开导出工作台直接崩。

两次都是「能启动、点某个功能才崩」，且都在用户手里才暴露。所以守卫要同时
覆盖两条链：

* **应用自身**：扫 ``src/**.py`` 的绝对 import，断言 excludes 不覆盖其中任何
  一个（含其子模块）—— 抓住第 2 次事故，以及未来任何新增的 import。
* **第三方传递依赖**：算 ``import can`` 的标准库依赖闭包，断言与 excludes
  不相交 —— 抓住第 1 次事故（应用代码里看不到 asyncio，只有顺着 python-can
  的导入链才看得出来）。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.packaging_guard import (  # noqa: E402
    ALLOWED_EXCLUDES,
    app_imported_modules,
    can_stdlib_closure,
    find_conflicts,
    spec_excludes,
)

SPEC = ROOT / "scripts" / "csv_plot_pyinstaller.spec"
SRC = ROOT / "src"


def spec_hiddenimports(spec_path) -> set[str]:
    """取出 PyInstaller spec 里 ``hiddenimports=[...]`` 的内容。

    与 ``scripts/packaging_guard.spec_excludes`` 同口径：AST 解析而不是执行 spec
    （spec 需要 PyInstaller 才能跑，检查本身不该依赖它）。
    """
    import ast

    tree = ast.parse(Path(spec_path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == "hiddenimports":
                return set(ast.literal_eval(kw.value))
    raise AssertionError("spec 里找不到 hiddenimports 列表")


def test_core_config_submodules_in_hiddenimports():
    """R-15：config.py 拆出的 4 个子模块必须点名保底。

    它们只被 ``src.core.config`` 以 ``from ... import`` 拉进命名空间，PyInstaller
    静态分析能顺着 config 的导入找到；但 config 的兼容层是唯一入口，一旦漏打包
    就是「能启动、点某个功能才崩」，故与其它隐藏导入一样点名钉住。
    """
    hidden = spec_hiddenimports(SPEC)
    for name in (
        "src.core.qt_safety",
        "src.core.ui_metrics",
        "src.core.copy_text",
        "src.core.numeric",
    ):
        assert name in hidden, f"spec 的 hiddenimports 漏了 {name}"


def test_r17_extracted_modules_in_hiddenimports():
    """R-17：抽出的纯函数模块与合并后的 DropOverlay 模块必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    for name in ("src.ui.table_selection_analysis", "src.ui.drop_overlay"):
        assert name in hidden, f"spec 的 hiddenimports 漏了 {name}"


def test_r17_batch2_table_collaborators_in_hiddenimports():
    """R-17④（第 1 批）：抽出的两个协作模块必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    for name in (
        "src.ui.table_context_actions",
        "src.ui.table_frozen_controller",
    ):
        assert name in hidden, f"spec 的 hiddenimports 漏了 {name}"


def test_r17_batch2_table_tab_controller_in_hiddenimports():
    """R-17④（第 2 批）：抽出的 tab 模式协作模块必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    assert "src.ui.table_tab_controller" in hidden, (
        "spec 的 hiddenimports 漏了 src.ui.table_tab_controller"
    )


def test_r16_main_window_state_in_hiddenimports():
    """R-16①：MainWindow 状态契约模块必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    assert "src.ui.main_window_state" in hidden, (
        "spec 的 hiddenimports 漏了 src.ui.main_window_state"
    )


def test_r16_status_bar_controller_in_hiddenimports():
    """R-16③：抽出的状态栏控制器必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    assert "src.ui.status_bar_controller" in hidden, (
        "spec 的 hiddenimports 漏了 src.ui.status_bar_controller"
    )


def test_r16_extracted_widgets_in_hiddenimports():
    """R-16④：搬出的两个控件模块必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    for name in (
        "src.ui.widgets.status_bar_widgets",
        "src.ui.widgets.var_pane_chips",
    ):
        assert name in hidden, f"spec 的 hiddenimports 漏了 {name}"


def test_r16_page_controller_in_hiddenimports():
    """R-16②：抽出的页控制器必须点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    assert "src.ui.page_controller" in hidden, (
        "spec 的 hiddenimports 漏了 src.ui.page_controller"
    )


def test_asyncio_is_not_excluded():
    """asyncio 被排除 = 打包版读不了 BLF（can.listener / can.notifier 顶层要它）。"""
    assert "asyncio" not in spec_excludes(SPEC)


def test_qtsvg_is_not_excluded():
    """QtSvg 被排除 = 打包版打不开导出工作台（renderer.py 顶层要 QSvgGenerator）。"""
    assert "PySide6.QtSvg" not in spec_excludes(SPEC)


def test_excludes_does_not_cut_app_import_chain():
    """excludes 不得覆盖 src/ 里 import 的任何模块（含其子模块）。"""
    conflicts = find_conflicts(spec_excludes(SPEC), app_imported_modules(SRC))
    assert not conflicts, (
        "spec 的 excludes 覆盖了应用代码真正 import 的模块，打包版会抛 "
        f"ModuleNotFoundError: {conflicts}"
    )


def test_excludes_does_not_cut_python_can_import_chain():
    """excludes 与 ``import can`` 的标准库依赖闭包不得相交。"""
    closure = can_stdlib_closure()
    conflicts = find_conflicts(spec_excludes(SPEC), closure)
    assert not conflicts, (
        "spec 的 excludes 排除了 python-can 运行时依赖的模块，"
        f"打包版会抛 ModuleNotFoundError: {conflicts}"
    )


def test_can_stdlib_closure_is_detected():
    """守卫自身要有效：闭包里必须真的能看到 asyncio，否则上面的断言是空转。"""
    closure = can_stdlib_closure()
    assert "asyncio" in closure, "闭包分析没抓到 asyncio，守卫可能失效"


def test_guard_catches_reintroduced_exclusions():
    """反向自检：把两个肇事的排除项塞回去，守卫必须报冲突。"""
    app = app_imported_modules(SRC)
    assert find_conflicts({"PySide6.QtSvg"}, app), "守卫漏掉了 QtSvg"
    closure = can_stdlib_closure()
    assert find_conflicts({"asyncio"}, closure), "守卫漏掉了 asyncio"


def test_allowed_excludes_are_documented():
    """豁免项必须写明理由，否则后人会以为它是随手加的。"""
    for name, reason in ALLOWED_EXCLUDES.items():
        assert reason.strip(), f"{name} 的豁免没写理由"


def test_colbin_lazy_modules_and_lz4_in_hiddenimports():
    """COLBIN 惰性链条与 lz4.block 均在调用点惰性导入，必须显式点名保底。"""
    hidden = spec_hiddenimports(SPEC)
    excludes = spec_excludes(SPEC)
    for name in (
        "src.data.loader_caps",
        "src.data._column_cache",
        "src.data.temp_cache_dir",
        "src.data.colbin_converter",
        "src.data.colbin_lazy_loader",
        "src.data.loader_factory",
        "lz4",
        "lz4.block",
    ):
        assert name in hidden, f"spec 的 hiddenimports 漏了 {name}"
    assert "lz4" not in excludes
    assert "lz4.block" not in excludes


def test_nuitka_build_includes_lz4():
    """Nuitka 构建命令必须显式包含 lz4，且对传递依赖去重。"""
    from scripts.build_win import build_nuitka_cmd

    cmd_plain = build_nuitka_cmd([], [], set())
    assert cmd_plain.count("--include-package=lz4") == 1

    cmd_dedup = build_nuitka_cmd(["lz4"], [], set())
    assert cmd_dedup.count("--include-package=lz4") == 1
