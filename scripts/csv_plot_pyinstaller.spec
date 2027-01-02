# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 优化版 spec 文件
=============================
相比命令行参数方式, spec 文件提供更精细的打包控制:
- 明确的 hidden-imports (替代 --hidden-import)
- 排除未使用的标准库/第三方子模块 (替代多个 --exclude-module)
- 精确的数据文件映射
- 优化级别设置

使用方式:
    pyinstaller scripts/csv_plot_pyinstaller.spec
    或运行 scripts/build_exe_pyinstaller.bat (Windows)
    或运行 scripts/build_exe_pyinstaller (macOS/Linux)
"""

import sys
import os
from pathlib import Path

# ── 项目根 & 配置 ──────────────────────────────────────────────
PROJECT_DIR = Path(os.path.dirname(os.path.abspath(SPECPATH)))  # noqa: F821
NAME = "csv_plot"
ENTRY = str(PROJECT_DIR / "csv_plot.py")
ICON_WIN = str(PROJECT_DIR / "assets" / "icon.ico")
ICON_MAC = str(PROJECT_DIR / "assets" / "icon.icns")
ICON_PNG = str(PROJECT_DIR / "assets" / "icon.png")

is_win = sys.platform == "win32"

# ── 构建前自检：excludes 不得切断应用代码 / python-can 的导入链 ────────────
# 历史事故：asyncio（python-can 顶层依赖）与 PySide6.QtSvg（导出工作台的矢量
# 渲染）都曾被 excludes 排掉，产出一个「能启动、点某功能才崩」的包，两次都是
# 用户先发现、排查成本极高。这里让配置有问题时**构建直接失败**，而不是发出去。
# 守卫逻辑在 scripts/packaging_guard.py，与单测共用同一份实现。
sys.path.insert(0, str(PROJECT_DIR / "scripts"))
from packaging_guard import collect_conflicts  # noqa: E402

_guard_conflicts = collect_conflicts(SPEC, str(PROJECT_DIR / "src"))  # noqa: F821
if _guard_conflicts:
    raise SystemExit(
        "[打包守卫] excludes 与运行时导入链冲突，构建中止：\n"
        + "\n".join(
            f"  - excludes 里的 {k} 冲突于 import {sorted(v)[:3]}"
            for k, v in sorted(_guard_conflicts.items())
        )
    )


def _dist_license(dist_name, target_name):
    """取第三方包自带的许可证文件，产 ``(源, 包内目标)``；找不到则 None。

    LGPL-3.0 的 python-can（方案 §9 R3）要求分发产物附许可证，且用户能替换
    该包；前者靠这里的 datas，后者由 onedir 产物天然满足。放到 licenses/ 下而
    不是包目录，是为了不打乱包自身的文件布局。
    """
    try:
        import importlib.metadata as _md

        dist = _md.distribution(dist_name)
    except Exception:
        return None
    base = str(dist.locate_file(""))
    # PEP 639 新式包写在 ``*.dist-info/licenses/LICENSE.txt``，旧式直接是
    # ``*.dist-info/LICENSE``（canmatrix 就是），两种都兼容。
    wanted = ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.LESSER")
    for f in dist.files or ():
        name = str(f).replace("\\", "/")
        if name.rpartition("/")[2] not in wanted or ".dist-info" not in name:
            continue
        src = os.path.join(base, *name.split("/"))
        if os.path.isfile(src):
            return (src, f"licenses/{target_name}")
    return None


_datas = [
    (str(PROJECT_DIR / "assets" / "icon.ico"), "assets"),
    (str(PROJECT_DIR / "assets" / "icon.icns"), "assets"),
    (str(PROJECT_DIR / "assets" / "icon.png"), "assets"),
    (str(PROJECT_DIR / "README.md"), "."),
    (str(PROJECT_DIR / "docs" / "help.md"), "docs"),
]
for _dist, _as in (("python-can", "python-can-LICENSE.txt"),
                   ("canmatrix", "canmatrix-LICENSE")):
    _lic = _dist_license(_dist, _as)
    if _lic:
        _datas.append(_lic)
    else:
        print(f"[spec][WARN] 未找到 {_dist} 的 LICENSE，发布前需手工补附")

# ── Analysis ───────────────────────────────────────────────────
a = Analysis(
    [ENTRY],
    pathex=[],
    binaries=[],
    datas=_datas,
    hiddenimports=[
        # 本项目需要手动声明的隐藏导入
        "src",
        # 版本信息模块（_version.py 内 try-import，静态分析可能漏掉）
        "src._version",
        "src._build_info",
        "src.utils",
        "src.utils.paths",
        "src.core",
        "src.core.config",
        "src.core.qt_safety",
        "src.core.ui_metrics",
        "src.core.copy_text",
        "src.core.numeric",
        "src.core.data_types",
        "src.core.scheduler",
        "src.core.font_cache",
        "src.core.logger",
        "src.core.auto_save_manager",
        "src.core.storage",
        "src.core.plot_config",
        "src.core.template_models",
        "src.core.template_manager",
        "src.data",
        "src.data.loader",
        "src.data.loader_caps",
        "src.data.loader_factory",
        "src.data._column_cache",
        "src.data.temp_cache_dir",
        "src.data.colbin_converter",
        "src.data.colbin_lazy_loader",
        "src.data.mdf_lazy_loader",
        # BLF 链路（§4）：blf_loader 里对 `can` 是函数内惰性 import（启动性能
        # 约束），三个对话框 / banner 也都在函数内 import，一律点名保底。
        "src.data.blf_loader",
        "src.data.can_database",
        "src.data.can_decode",
        "src.ui.dialogs.can_db_selector",
        "src.ui.dialogs.can_unmatched_dialog",
        "src.ui.widgets.can_db_banner",
        "src.data.metadata",
        "src.ui",
        "src.ui.main_window_base_manager",
        "src.ui.main_window",
        "src.ui.main_window_state",
        "src.ui.status_bar_controller",
        "src.ui.page_controller",
        "src.ui.file_loader_manager",
        "src.ui.layout_manager",
        "src.ui.splash_screen",
        "src.ui.cursor_sync_manager",
        "src.ui.drag_drop",
        "src.ui.transfer_broadcast",
        "src.ui.widgets.curve_shelf",
        "src.ui.variable_list",
        "src.ui.mark_stats",
        "src.ui.table_dialog",
        "src.ui.table_context_actions",
        "src.ui.table_frozen_controller",
        "src.ui.table_tab_controller",
        "src.ui.table_selection_analysis",
        "src.ui.drop_overlay",
        "src.ui.plot_variable_editor",
        "src.ui.plot_config_manager",
        "src.app",
        "src.app.plot_context",
        "src.core.curve_strategy",
        "src.ui.dialogs",
        "src.ui.dialogs.help",
        "src.ui.dialogs.layout_grid_selector",
        "src.ui.dialogs.axis",
        "src.ui.dialogs.time_correction",
        "src.ui.dialogs.log_window",
        "src.ui.dialogs.template_manager_dialog",
        "src.ui.dialogs.template_editor_dialog",
        "src.ui.widgets",
        "src.ui.widgets.custom_viewbox",
        "src.ui.widgets.plot_container",
        "src.ui.widgets.plot_widget",
        "src.ui.widgets.base_manager",
        "src.ui.widgets.plot_ui_manager",
        "src.ui.widgets.axis_manager",
        "src.ui.widgets.plot_data_manager",
        "src.ui.widgets.multi_curve_manager",
        "src.ui.widgets.cursor_manager",
        "src.ui.widgets.mark_region_manager",
        "src.ui.widgets.event_handler",
        "src.ui.widgets.log_viewer",
        "src.ui.widgets.status_bar_widgets",
        "src.ui.widgets.var_pane_chips",
        # 第三方库中可能自动检测漏掉的
        "asammdf",
        # ── BLF / CAN 数据库（§4）───────────────────────────────
        # 只用到 BLFReader，但 `import can` 会拉起 can.io 整层；点名到
        # can.io.blf，避免产物里“能启动但导入 BLF 时 ModuleNotFoundError”。
        "can",
        "can.io",
        "can.io.blf",
        # python-can 顶层依赖 asyncio（can/__init__.py → can.listener /
        # can.notifier），显式点名，避免静态分析一旦漏掉就让产物读不了 BLF。
        "asyncio",
        "canmatrix",
        "canmatrix.formats",
        # canmatrix.formats 用 importlib.import_module("canmatrix.formats." + 名字)
        # 动态装载解析器，静态分析跟不到；而它自己把 ImportError 吞成一条 debug
        # 日志 —— 漏打包时产物表现为“BLF 导入后一个信号也没有”，极难归因。
        "canmatrix.formats.dbc",
        "canmatrix.formats.arxml",
        # arxml 解析器硬依赖 lxml（canmatrix[arxml] extra）
        "lxml",
        "lxml.etree",
        "chardet",
        "charset_normalizer",
        "ujson",
        # colbin_converter 直接依赖 lz4.block（函数内惰性导入），显式点名保底
        "lz4",
        "lz4.block",
        # PyQtGraph 内部依赖
        "pyqtgraph",
        "pyqtgraph.parametertree",
        "pyqtgraph.multiprocess",
        # pandas 内部依赖
        "pandas.io.formats.excel",
        "pandas.io.formats.csvs",
        "pandas.api.typing",
        "pandas.io.json",
        # numpy 内部依赖
        "numpy.core",
        "numpy.core._multiarray_umath",
        "numpy.core._dtype_ctypes",
        "numpy.random",
        # PySide6 内部依赖
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        # 导出工作台的矢量渲染要用 QtSvg（renderer.py 顶层 import），显式点名
        "PySide6.QtSvg",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # ── 我们的工具链 (不会被打包但声明排除更安全) ──
        "nuitka",
        "pyinstaller",
        "pytest",
        # ── 明显未使用的标准库模块 ──
        "tkinter",
        "turtle",
        "unittest",
        "test",
        "doctest",
        "distutils",
        "setuptools",
        "pip",
        "wheel",
        "ensurepip",
        "idlelib",
        "lib2to3",
        "xmlrpc",
        "mailcap",
        "smtpd",
        "email.mime",
        # 注意：asyncio **不能**排除。python-can 的 can/__init__.py 顶层就
        # `from .listener import ...` / `from .notifier import Notifier`，而
        # listener / notifier 顶层 `import asyncio`。排除掉之后，打包版
        # `from can import BLFReader` 会抛 ModuleNotFoundError: No module
        # named 'asyncio'，表现为「读不了 BLF」，且与报错文案完全对不上
        # （文案写的是「python-can 未安装」），几乎无法归因。
        "wsgiref",
        "cgi",
        "cgitb",
        "http.server",
        "socketserver",
        "webbrowser",
        # ── python-can 的硬件后端 ──
        # 读 BLF 只需 can.io.blf；can/ 下的 23 个接口模块都是纯硬件库封装。
        # 但只能逐个排除后端**子模块**：can/util.py 有一句
        # `from .interfaces import VALID_INTERFACES`，把 can.interfaces 整个排掉
        # 会让 `import can` 直接报错（实测：只排子模块时 BLFReader 正常可用，
        # 且零个后端被加载 —— 它们只在 BACKENDS 字典里以名字存在，延迟导入）。
        "can.interfaces.canalystii",
        "can.interfaces.cantact",
        "can.interfaces.etas",
        "can.interfaces.gs_usb",
        "can.interfaces.ics_neovi",
        "can.interfaces.iscan",
        "can.interfaces.ixxat",
        "can.interfaces.kvaser",
        "can.interfaces.neousys",
        "can.interfaces.nican",
        "can.interfaces.nixnet",
        "can.interfaces.pcan",
        "can.interfaces.robotell",
        "can.interfaces.seeedstudio",
        "can.interfaces.serial",
        "can.interfaces.slcan",
        "can.interfaces.socketcan",
        "can.interfaces.socketcand",
        "can.interfaces.systec",
        "can.interfaces.udp_multicast",
        "can.interfaces.usb2can",
        "can.interfaces.vector",
        "can.interfaces.virtual",
        # ── PySide6 中大概率未使用的子模块 ──
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebChannel",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtQml",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtBluetooth",
        "PySide6.QtNetwork",
        "PySide6.QtSql",
        # 注意：PySide6.QtSvg **不能**排除。src/ui/export/renderer.py 顶层
        # `from PySide6.QtSvg import QSvgGenerator`（矢量导出），pyqtgraph 的
        # SVGExporter 也依赖它。排除掉之后，打开导出工作台会直接崩：
        # ModuleNotFoundError: No module named 'PySide6.QtSvg'。
        "PySide6.QtSvgWidgets",
        "PySide6.QtTest",
        "PySide6.QtXml",
        "PySide6.QtHelp",
        "PySide6.QtLocation",
        "PySide6.QtPositioning",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtWebSockets",
        "PySide6.QtNfc",
        "PySide6.QtPrintSupport",
        "PySide6.QtDesigner",
        "PySide6.QtUiTools",
        "PySide6.QtAxContainer",
        "PySide6.QtTextToSpeech",
        "PySide6.QtDataVisualization",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DAnimation",
        "PySide6.Qt3DExtras",
        "PySide6.Qt3DLogic",
        "PySide6.QtCharts",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtStateMachine",
        "PySide6.QtVirtualKeyboard",
        "PySide6.QtHttpServer",
        "PySide6.QtSpatialAudio",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# ── PYZ (字节码归档) ─────────────────────────────────────────
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=None,
)

# ── EXE ────────────────────────────────────────────────────────
# `exclude_binaries=True` 是 onedir 的开关：EXE 只产出引导程序并写到 WORKPATH，
# binaries/datas 一律由下面的 COLLECT 收进 dist/csv_plot/_internal。
# 若漏掉它，PyInstaller 会按 onefile 处理，额外在 dist 根目录再落一个 70+ MB 的
# 全量 exe（api.py 里 "onefile mode - create executable in DISTPATH"），于是
# 每次打包都多出一份与文件夹内 exe 完全相同的副本，运行时也按 onefile 解包到
# %TEMP%\_MEIxxxx。Python-can 是 LGPL-3.0，分发要求用户可替换该包，这一点只有
# onedir 产物天然满足，所以删掉的是 EXE 里的载荷，而不是 COLLECT。
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=not is_win,     # 剥离符号表减小体积; Windows 无 GNU strip.exe, 开了构建必失败
    upx=False,             # 禁用 UPX 压缩, 避免解压开销
    upx_exclude=[
        "vcruntime140.dll",
        "python3.dll",
        "python312.dll",
    ],
    console=not is_win,    # Windows 下无控制台
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[ICON_WIN if is_win else ICON_MAC],
    runtime_tmpdir=None,
    uac_admin=False,
    uac_uiaccess=False,
)

# ── COLLECT (onedir 目录收集) ───────────────────────────────────
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=not is_win,  # 同 EXE: Windows 无 GNU strip.exe
    upx=False,
    upx_exclude=[],
    name=NAME,
)
