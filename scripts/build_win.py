import argparse
import importlib.metadata
import importlib.util
import os
import sys
import shutil
import subprocess
import py_compile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENTRY_FILE = PROJECT_ROOT / "csv_plot.py"
OUTPUT_NAME = "csv_plot"
REPORT_FILE = "report.xml"
ASSETS_DIR = "assets"
README_FILE = "README.md"
ICON_FILE = "assets/icon.ico"


def get_asammdf_path():
    print("[Build] 正在定位 asammdf 的 site-packages 路径...")
    try:
        import asammdf
        asammdf_path = Path(os.path.dirname(asammdf.__file__))
        if not asammdf_path.exists():
            raise FileNotFoundError(f"asammdf 路径不存在: {asammdf_path}")
        print(f"[Build] asammdf 路径: {asammdf_path}")
        return asammdf_path
    except ImportError:
        print("[ERROR] 无法导入 asammdf，请确认当前 Python 环境已安装 asammdf。")
        sys.exit(1)


PYPI_TO_IMPORT = {
    "python-dateutil": "dateutil",
    "typing-extensions": "typing_extensions",
}


def _resolve_import_name(pkg_name):
    pkg_name = pkg_name.split("[")[0].strip()
    if pkg_name in PYPI_TO_IMPORT:
        return PYPI_TO_IMPORT[pkg_name]
    try_name = pkg_name.replace("-", "_")
    return try_name


def discover_asammdf_deps():
    print("[Build] 正在扫描 asammdf 的传递依赖...")
    try:
        raw_requires = importlib.metadata.requires("asammdf")
    except importlib.metadata.PackageNotFoundError:
        print("[WARN] 无法读取 asammdf 元数据，跳过传递依赖扫描。")
        return [], [], set()

    include_packages = []
    include_modules = []
    hidden_excludes = set()

    for req_line in raw_requires or []:
        name = req_line.partition(";")[0].strip()
        pkg_name = name.partition(">=")[0].partition("<")[0].partition("==")[0].partition("~=")[0].strip()
        pkg_name = pkg_name.split("[")[0].strip()
        import_name = _resolve_import_name(pkg_name)

        if pkg_name in ("chardet", "numexpr", "numpy", "pandas"):
            continue

        try:
            spec = importlib.util.find_spec(import_name)
            if spec is None:
                continue
        except (ValueError, ModuleNotFoundError):
            continue

        if spec.submodule_search_locations is not None:
            include_packages.append(import_name)
        else:
            include_modules.append(import_name)

        if pkg_name == "lxml":
            hidden_excludes.add("lxml")

        print(f"  [Build] 已发现传递依赖: {import_name}")

    print(f"[Build] 共发现 {len(include_packages) + len(include_modules)} 个传递依赖")
    return include_packages, include_modules, hidden_excludes


def third_party_license_args():
    """把第三方许可证文件一并装进产物（方案 §9 R3：LGPL-3.0 的 python-can）。

    只要产物存在就附；没找到时给一句 WARN 而不是阻断构建（发版前人工兼顾）。
    """
    args = []
    wanted = ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING", "COPYING.LESSER")
    for dist_name, target in (("python-can", "python-can-LICENSE.txt"),
                              ("canmatrix", "canmatrix-LICENSE")):
        try:
            dist = importlib.metadata.distribution(dist_name)
        except importlib.metadata.PackageNotFoundError:
            print(f"[Build][WARN] 未安装 {dist_name}，跳过许可证附带")
            continue
        base = str(dist.locate_file(""))
        found = None
        for f in dist.files or ():
            name = str(f).replace("\\", "/")
            if name.rpartition("/")[2] not in wanted or ".dist-info" not in name:
                continue
            src = os.path.join(base, *name.split("/"))
            if os.path.isfile(src):
                found = src
                break
        if found is None:
            print(f"[Build][WARN] 未找到 {dist_name} 的 LICENSE，发布前需手工补附")
            continue
        args.append(f"--include-data-file={found}=licenses/{target}")
        print(f"[Build] 附带第三方许可证: {dist_name} -> licenses/{target}")
    return args


def build_nuitka_cmd(
    include_packages,
    include_modules,
    hidden_excludes,
    *,
    assume_yes_for_downloads: bool = False,
):
    pyside6_excludes = [
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtWebChannel",
        "PySide6.QtWebSockets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuick3D",
        "PySide6.QtQuickControls2",
        "PySide6.QtQuickWidgets",
        "PySide6.Qt3DAnimation",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DExtras",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DRender",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtGraphs",
        "PySide6.QtGraphsWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtSpatialAudio",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtSensors",
        "PySide6.QtSerialBus",
        "PySide6.QtSerialPort",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtHelp",
        "PySide6.QtLocation",
        "PySide6.QtPositioning",
        "PySide6.QtSql",
        "PySide6.QtDBus",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtStateMachine",
        "PySide6.QtTest",
        "PySide6.QtTextToSpeech",
        "PySide6.QtHttpServer",
        "PySide6.QtDesigner",
        "PySide6.QtUiTools",
    ]

    numpy_excludes = [
        "numpy.f2py",
        "numpy.polynomial",
        "numpy.fft",
        "numpy.testing",
    ]

    misc_excludes = [
        "nuitka",
        "pytest",
        "pyinstaller",
        "tkinter",
        "unittest",
        "test",
        "distutils",
        "setuptools",
        "pip",
        "wheel",
        "scipy",
        "PIL",
        "cv2",
        "matplotlib",
        "pandas.tests",
        "asammdf",
    ]

    cmd = [sys.executable, "-m", "nuitka", "--standalone"]
    if assume_yes_for_downloads:
        cmd.append("--assume-yes-for-downloads")

    py_ver = sys.version_info[:2]
    if py_ver >= (3, 13):
        print(f"[Build] Python {py_ver[0]}.{py_ver[1]} 检测到，Python 3.13+ 不支持 --mingw64，将使用 --clang 编译器")
        print("[Build] 提示: Python 3.13+ 官方发行版已内置 Clang，无需额外安装")
        cmd += ["--clang"]
    else:
        print(f"[Build] Python {py_ver[0]}.{py_ver[1]} 检测到，将使用 --mingw64 编译器")
        if shutil.which("gcc"):
            gcc_version = subprocess.check_output(["gcc", "-dumpversion"], text=True).strip()
            print(f"[Build] GCC 版本: {gcc_version}")
        else:
            print("[Build] 未检测到 GCC，编译可能失败。")
        cmd += ["--mingw64"]

    cmd += [
        f"--report={REPORT_FILE}",
        f"--output-filename={OUTPUT_NAME}",
        "--enable-plugin=pyside6",
        "--include-module=PySide6.QtOpenGL",
        "--include-module=PySide6.QtOpenGLWidgets",
        "--include-package=src",
        "--include-module=src.ui.main_window",
        "--include-module=src.ui.widgets.plot_widget",
        # 曲线暂存区：curve_shelf 为惰性导入（按钮首次点击才建窗），
        # 静态分析可能漏包，显式点名
        "--include-module=src.ui.widgets.curve_shelf",
        "--include-module=src.ui.transfer_broadcast",
        "--include-module=src.core.curve_strategy",
        # BLF / CAN 数据库（方案 §4）：python-can 不是 asammdf 的传递依赖，
        # 下面的依赖扫描追不到它，必须点名；canmatrix 虽然能被扫到，但它只在
        # 元数据可读时才会进来，而漏打包的代价是「BLF 导入后一个信号也没有」
        # （canmatrix.formats 把 ImportError 吞成 debug 日志），所以也显式写死。
        # can.interfaces.<后端> 无需排除：它们只在 BACKENDS 字典里以名字存在、
        # 按需 import，而 can/util.py 有 `from .interfaces import VALID_INTERFACES`。
        "--include-package=can",
        "--include-package=can.io",
        "--include-package=canmatrix",
        "--include-package=canmatrix.formats",
        "--include-package=lxml",
        "--include-package=numexpr",
        "--include-module=numpy",
        "--include-module=pandas",
        "--include-package=chardet",
        "--include-module=charset_normalizer",
        "--include-module=ujson",
        # colbin_converter 直接依赖 lz4.block 做列块压缩/解压，
        # 显式点名，避免仅依赖 asammdf 传递扫描而漏收。
        "--include-package=lz4",
        f"--include-data-dir={ASSETS_DIR}={ASSETS_DIR}",
        f"--include-data-file={README_FILE}={README_FILE}",
        "--include-data-file=docs/help.md=docs/help.md",
        "--include-data-file=docs/template.yaml=docs/template.yaml",
        *third_party_license_args(),
        "--follow-imports",
        "--no-deployment-flag=excluded-module-usage",
        "--lto=yes",
        "--jobs=8",
        "--windows-console-mode=disable",
        f"--windows-icon-from-ico={ICON_FILE}",
    ]

    explicit_packages = {
        arg.split("=", 1)[1]
        for arg in cmd
        if arg.startswith("--include-package=")
    }
    for pkg in include_packages:
        if pkg in explicit_packages:
            continue
        cmd.insert(-1, f"--include-package={pkg}")
        explicit_packages.add(pkg)
    for mod in include_modules:
        cmd.insert(-1, f"--include-module={mod}")

    cmd.append(str(ENTRY_FILE))

    for mod in pyside6_excludes:
        cmd.insert(-1, f"--nofollow-import-to={mod}")

    for mod in numpy_excludes:
        cmd.insert(-1, f"--nofollow-import-to={mod}")

    for mod in misc_excludes:
        if mod in hidden_excludes:
            continue
        cmd.insert(-1, f"--nofollow-import-to={mod}")

    return cmd


def generate_build_info():
    """生成 src/_build_info.py，注入版本号与编译时间（由 _version.py 运行时读取）。"""
    print("[Build] 正在生成构建信息 (_build_info.py)...")
    result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "generate_build_info.py")]
    )
    if result.returncode != 0:
        print("[ERROR] 构建信息生成失败!")
        sys.exit(result.returncode)


def cleanup_build_info():
    """构建结束后清理 src/_build_info.py，避免陈旧数据污染开发环境。"""
    target = PROJECT_ROOT / "src" / "_build_info.py"
    if target.exists():
        target.unlink()
        print("[Build] 已清理临时构建信息文件 src/_build_info.py")


def _stdin_is_tty() -> bool:
    return bool(
        sys.stdin is not None
        and hasattr(sys.stdin, "isatty")
        and sys.stdin.isatty()
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build csv_plot with Nuitka on Windows.")
    parser.add_argument(
        "--assume-yes-for-downloads",
        action="store_true",
        help=(
            "Pass --assume-yes-for-downloads to Nuitka so cold/CI non-interactive "
            "environments automatically download required toolchains "
            "(Dependency Walker / MinGW64)."
        ),
    )
    return parser.parse_args(argv)


def build(assume_yes_for_downloads: bool = False):
    os.chdir(PROJECT_ROOT)

    generate_build_info()

    try:
        _run_build(assume_yes_for_downloads=assume_yes_for_downloads)
    finally:
        cleanup_build_info()


def _run_build(assume_yes_for_downloads: bool = False):
    include_packages, include_modules, hidden_excludes = discover_asammdf_deps()

    cmd = build_nuitka_cmd(
        include_packages,
        include_modules,
        hidden_excludes,
        assume_yes_for_downloads=assume_yes_for_downloads,
    )

    if not assume_yes_for_downloads and sys.platform == "win32" and not _stdin_is_tty():
        print(
            "[Build][WARN] 检测到 Windows 非交互环境且未传 --assume-yes-for-downloads；"
            "若本机尚未缓存 Nuitka 工具链（Dependency Walker / MinGW64），"
            "编译分析后可能因无法交互确认而中止。如需自动下载，请追加 --assume-yes-for-downloads。"
        )

    print("[Build] ========================================")
    print(f"[Build] 开始 Nuitka 编译: {OUTPUT_NAME}")
    print("[Build] ========================================")
    print(f"[Build] 命令: {' '.join(cmd)}")
    print()

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print()
        print("[Build] ========================================")
        print("[ERROR] Nuitka 编译失败!")
        print("[Build] ========================================")
        sys.exit(result.returncode)

    print()
    print("[Build] ========================================")
    print("[Build] Nuitka 编译成功!")
    print("[Build] ========================================")

    dist_dir = PROJECT_ROOT / f"{OUTPUT_NAME}.dist"
    if not dist_dir.exists():
        print(f"[ERROR] 未找到输出目录: {dist_dir}")
        sys.exit(1)

    print(f"[Build] 输出目录: {dist_dir}")

    asammdf_src = get_asammdf_path()
    asammdf_dst = dist_dir / "asammdf"

    print(f"[Build] 开始复制 asammdf -> {asammdf_dst}")
    if asammdf_dst.exists():
        shutil.rmtree(asammdf_dst)
    shutil.copytree(asammdf_src, asammdf_dst)
    print("[Build] asammdf 复制完成")

    print("[Build] 正在将 asammdf 源码编译为 .pyc 字节码并清除 .py 源文件...")
    optimize = 2
    pyc_count = 0
    py_removed = 0
    pycache_dirs = []

    for root, dirs, files in os.walk(str(asammdf_dst)):
        for d in dirs:
            if d == "__pycache__":
                pycache_dirs.append(os.path.join(root, d))
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if not f.endswith(".py"):
                continue
            src = os.path.join(root, f)
            dst = os.path.join(root, f + "c")
            try:
                py_compile.compile(src, cfile=dst, dfile=f, optimize=optimize, quiet=1)
                pyc_count += 1
            except py_compile.PyCompileError as e:
                print(f"  [WARN] 编译失败, 保留源文件: {src} ({e})")
                continue
            os.remove(src)
            py_removed += 1

    for d in pycache_dirs:
        shutil.rmtree(d, ignore_errors=True)

    print(f"[Build] .pyc 编译与清理完成 (编译 {pyc_count} 个, 清理 {py_removed} 个 .py, 清理 {len(pycache_dirs)} 个 __pycache__)")

    print()
    print("[Build] ========================================")
    print("[Build] 混合打包完成!")
    print(f"[Build] 输出: {dist_dir / f'{OUTPUT_NAME}.exe'}")
    print("[Build] ========================================")


if __name__ == "__main__":
    args = parse_args()
    build(assume_yes_for_downloads=args.assume_yes_for_downloads)
