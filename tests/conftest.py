"""全局测试环境配置（Phase 1 测试基础设施）

职责：
1. 在任何 Qt / src import 之前设置 offscreen 平台与路径注入环境变量
2. 提供会话级 QApplication（qapp）
3. 提供 AppSettings 单例隔离 fixture
4. 按目录自动打 unit/component/e2e/perf marker
"""

import os
import sys
import tempfile

# ★ 必须在任何 Qt import 之前设置
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts=false")

# 会话级隔离根目录：配置 / 日志 / 模板全部重定向，避免污染真实用户环境
_TEST_ROOT = tempfile.mkdtemp(prefix="csv_plot_test_")
os.environ["CSV_PLOT_CONFIG_DIR"] = os.path.join(_TEST_ROOT, "config")
os.environ["CSV_PLOT_LOG_DIR"] = os.path.join(_TEST_ROOT, "logs")

# 并发上限兜底：xdist 仅在 -n auto 时读取该变量（显式 -n N 不受影响）。
# 互斥由 tests/pytest_lock.py 的全量锁负责；这里只防止两会话叠加时
# worker 数翻倍把机器吃满（本机 10 逻辑核，封顶 6 留余量给 GUI/编辑器）。
os.environ.setdefault(
    "PYTEST_XDIST_AUTO_NUM_WORKERS", str(min(os.cpu_count() or 4, 6))
)

# v0 偏好迁移的**源**也必须隔离（见 _isolate_v0_migration_source 夹具）。
# macOS 上 QSettings("CSVPlot", "AutoSave") 固定走 CFPreferences，
# setDefaultFormat / setPath 都改不动它 —— 会直接读到开发者真机偏好。
_NATIVE_PREFS_DIR = os.path.join(_TEST_ROOT, "native_prefs")
os.makedirs(_NATIVE_PREFS_DIR, exist_ok=True)

# 保证项目根目录在 sys.path 中（src.* 可导入）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pytest  # noqa: E402  # 环境变量必须先于任何 Qt/pytest import 设置

from tests.pytest_lock import (  # noqa: E402  # 依赖上面的 sys.path 注入
    LockBusy,
    acquire,
    classify_run,
    format_busy_message,
)


@pytest.fixture(scope="session")
def qapp():
    """会话级 QApplication（offscreen）。

    pytest-qt 的 qtbot 依赖已存在的 QApplication 实例，
    会话级作用域避免每个用例重复创建/销毁 QApplication。
    """
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    # Windows 的 offscreen 平台插件不带系统字体库（families() 为空），
    # 文字会退回极小/度量失真的内置字体，导致涉及文本布局的断言全平台漂移。
    # 注册系统字体并把应用字体对齐真实 windows 平台默认值。
    if sys.platform == "win32" and app.platformName() == "offscreen":
        from PySide6.QtGui import QFont, QFontDatabase

        if not QFontDatabase.families():
            font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
            for name in (
                "msyh.ttc",
                "msyhbd.ttc",
                "simsun.ttc",
                "simhei.ttf",
                "arial.ttf",
                "arialbd.ttf",
                "segoeui.ttf",
                "consola.ttf",
            ):
                path = os.path.join(font_dir, name)
                if os.path.isfile(path):
                    QFontDatabase.addApplicationFont(path)
            app.setFont(QFont("Microsoft YaHei UI", 9))
    app.setApplicationName("csv-plot-test")
    app.setOrganizationName("CSVPlotTest")
    yield app


@pytest.fixture
def app_settings(qapp):
    """隔离的 AppSettings 单例：每个用例前后重置，指向测试配置目录。

    ``auto_save/enabled`` 是持久开关：单测打开后会留在会话级 QSettings 里，
    泄漏给同 worker 后续的 e2e。下一个 MainWindow 加载数据时就会套用上一个
    用例关闭时写下的 ``auto_save.yaml``，结果依赖用例顺序。这里每例归零。
    """
    from src.core.settings import AppSettings

    AppSettings._reset_for_tests()
    settings = AppSettings()
    settings.set_auto_save_enabled(False)
    settings.sync()
    yield settings
    settings.set_auto_save_enabled(False)
    settings.sync()
    AppSettings._reset_for_tests()


@pytest.fixture(scope="session", autouse=True)
def _isolate_v0_migration_source():
    """把 v0 偏好迁移读的「原生 QSettings(CSVPlot/*)」源重定向到会话临时目录。

    ``AppSettings._migrate_from_v0`` 用 ``QSettings(org, app)`` 读旧版偏好。
    该形态在 macOS 上固定走 CFPreferences（``setDefaultFormat`` /
    ``setPath`` 对它无效，实测 fileName 仍落在
    ``~/Library/Preferences/com.csvplot.*.plist``），于是每个测试会话新建的
    临时 ``app.ini`` 都会被灌进开发者真机偏好：``auto_save/enabled``、
    ``template/last_id``、``log_window/geometry``、``font/mono_name``。

    后果：测试结果依赖本机状态 —— 真机开着自动保存的机器上，测试会走
    自动保存分支；干净 CI 机器上不会。这就是一类「跨用例全局状态污染」，
    且对 xdist 而言每个 worker 各自继承一份本机偏好。

    这里只改测试侧的读取源：显式 ``(path, format)`` 形态（AppSettings 自己的
    ini）原样放行，只有 ``(org, app)`` 形态被重定向到空的隔离 ini，
    迁移逻辑照旧执行、只是不再读得到真机数据。
    """
    from PySide6.QtCore import QSettings

    import src.core.settings as settings_mod

    real_qsettings = settings_mod.QSettings

    class _IsolatedQSettings(real_qsettings):
        """只拦 ``(org, app)`` 形态；其余构造原样转发。"""

        def __init__(self, *args, **kwargs):
            if (
                len(args) == 2
                and not kwargs
                and isinstance(args[0], str)
                and isinstance(args[1], str)
            ):
                super().__init__(
                    os.path.join(
                        _NATIVE_PREFS_DIR, f"{args[0]}.{args[1]}.ini"
                    ),
                    QSettings.Format.IniFormat,
                )
                return
            super().__init__(*args, **kwargs)

    settings_mod.QSettings = _IsolatedQSettings
    try:
        yield
    finally:
        settings_mod.QSettings = real_qsettings


# ---------------------------------------------------------------------------
# 全量测试互斥（见 tests/pytest_lock.py 的模块 docstring）
#
# 多个会话同时跑全量会叠加 xdist worker、互相拖死；这里给"全量"加全机锁。
# tryfirst：早于 xdist 的 pytest_configure(trylast) 和 sessionstart 建 worker。
# 子集运行 / 单例调试 / --collect-only 等不受影响，判定见 classify_run。
# ---------------------------------------------------------------------------


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    """全量运行抢全机锁；抢不到快速失败（退出码 75），并打印持有者信息。"""
    # xdist 崩溃恢复补丁 + 会话看门狗（见 tests/_xdist_crash_fix.py）。
    # 只有 xdist 插件在场才注册：本模块含 xdist-only hook，未安装/禁用
    # xdist 时无条件注册会让 pytest 以 unknown hook 直接 INTERNALERROR。
    crash_fix = None
    if config.pluginmanager.getplugin("xdist") is not None:
        from tests import _xdist_crash_fix

        crash_fix = _xdist_crash_fix
        plugin_name = "csv_plot_xdist_crash_fix"
        pluginmanager = config.pluginmanager
        if (
            pluginmanager.getplugin(plugin_name) is None
            and pluginmanager.getplugin("tests._xdist_crash_fix") is None
        ):
            # pluggy 在 register() 时立即回放 pytest_configure；推迟看门狗，
            # 等抢完全量锁后再 install()，避免 LOCK_WAIT 被误判成挂起。
            config._csv_plot_watchdog_defer = True
            pluginmanager.register(_xdist_crash_fix, plugin_name)

    if classify_run(config) != "full":
        if crash_fix is not None:
            config._csv_plot_watchdog_defer = False
            crash_fix.install(config)
        return
    try:
        config._csv_plot_test_lock = acquire()
    except LockBusy as exc:
        pytest.exit(format_busy_message(exc), returncode=75)
    except OSError as exc:
        # 锁文件不可用（如 TMPDIR 只读）时不阻断测试，明确告警即可
        print(
            f"[pytest_lock] 警告：无法创建全量测试锁（{exc}）；"
            "本次运行未受互斥保护",
            file=sys.stderr,
        )
    # 看门狗在抢锁之后安装：LOCK_WAIT 很长时不会被误判成会话挂起。
    if crash_fix is not None:
        config._csv_plot_watchdog_defer = False
        crash_fix.install(config)


def pytest_unconfigure(config):
    lock = getattr(config, "_csv_plot_test_lock", None)
    if lock is not None:
        lock.release()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """每个用例前清掉合成鼠标事件残留的应用级修饰键。

    QTest 带 Ctrl/Shift 的合成事件会写入全局修饰键缓存且不 release；
    ``QAbstractItemView.selectRow`` 没有事件对象可读，会回退读
    ``QGuiApplication.keyboardModifiers()``——残留 Shift 被当成扩选，
    选中区间为空。表现为 xdist 并行下固定几例（selectRow 后选中为空）
    随机失败，串行固定顺序恰好不触发。一次 NoModifier 合成点击即可复位。
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget

    app = QApplication.instance()
    if app is None or app.keyboardModifiers() == Qt.KeyboardModifier.NoModifier:
        return
    QTest.mouseClick(
        QWidget(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    )


def pytest_collection_modifyitems(items):
    """按测试文件所在目录自动打分层 marker。"""
    for item in items:
        path = str(item.fspath).replace(os.sep, "/")
        if "/unit/" in path:
            item.add_marker(pytest.mark.unit)
        elif "/component/" in path:
            item.add_marker(pytest.mark.component)
        elif "/e2e/" in path:
            item.add_marker(pytest.mark.e2e)
        elif "/perf/" in path:
            item.add_marker(pytest.mark.perf)


# ---------------------------------------------------------------------------
# 耗时护栏（C3）：有单例超过 SLOW_TEST_SECONDS 就在收尾时点名
#
# 回归口径：2026-09-22 优化后全量最慢单例 < 1.0s。若某次提交让某例越过这条线，
# 收尾区会红字列出 —— 优化被"吃回去"时能当场看见，不必等总时长报警。
# ---------------------------------------------------------------------------

SLOW_TEST_SECONDS = 1.0

_slow_tests: dict[str, float] = {}


def pytest_runtest_logreport(report):
    """记录超阈值用例；xdist 下控制器同样会收到各 worker 的报告。"""
    if report.when == "call" and report.duration > SLOW_TEST_SECONDS:
        _slow_tests[report.nodeid] = report.duration


def pytest_terminal_summary(terminalreporter):
    if not _slow_tests:
        return
    terminalreporter.write_sep(
        "=", f"耗时护栏：{len(_slow_tests)} 例超过 {SLOW_TEST_SECONDS:.1f}s", red=True
    )
    for nodeid, seconds in sorted(_slow_tests.items(), key=lambda kv: -kv[1]):
        terminalreporter.write_line(f"{seconds:6.2f}s  {nodeid}")
