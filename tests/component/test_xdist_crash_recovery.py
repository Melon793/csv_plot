# -*- coding: utf-8 -*-
"""xdist 崩溃恢复 + 会话看门狗回归（测试基础设施）。

两个子进程场景：

1. worker 在测试中 ``os._exit(1)``：修复前控制器会把已完成 unit 重新入队、
   replacement 收到空 runtests 而永久挂起；修复后应在秒级以失败退出，
   并保留 crashitem 报告。
2. 控制器超过看门狗阈值收不到任何测试报告：应打印调度状态并以退出码 3
   主动结束，而不是静默挂起。

两个场景都用最小 pytest 配置 + ``-p tests._xdist_crash_fix``，避免依赖
本仓库全量 conftest / 全量锁。
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.pytest_lock import HOLD_ENV, NO_LOCK_ENV

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN = "tests._xdist_crash_fix"
_WATCHDOG_ENV = "CSV_PLOT_TEST_WATCHDOG_SECONDS"


def _write_repro_tree(root: Path, *, boom: bool) -> Path:
    if boom:
        (root / "test_aa_ok.py").write_text(
            "import time\n"
            "import pytest\n"
            "\n"
            "@pytest.mark.parametrize('i', range(40))\n"
            "def test_a(i):\n"
            "    time.sleep(0.005)\n",
            encoding="utf-8",
        )
        (root / "test_bb_boom.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "\n"
            "MARKER = Path(__file__).with_name('boom_fired.marker')\n"
            "\n"
            "def test_boom():\n"
            "    if MARKER.exists():\n"
            "        return\n"
            "    MARKER.write_text('fired', encoding='ascii')\n"
            "    os._exit(1)\n",
            encoding="utf-8",
        )
        (root / "test_cc_ok.py").write_text(
            "import time\n"
            "import pytest\n"
            "\n"
            "@pytest.mark.parametrize('i', range(40))\n"
            "def test_c(i):\n"
            "    time.sleep(0.005)\n",
            encoding="utf-8",
        )
    else:
        (root / "test_hang.py").write_text(
            "import time\n"
            "\n"
            "def test_hang():\n"
            "    time.sleep(60)\n",
            encoding="utf-8",
        )
    ini = root / "pytest.ini"
    if boom:
        addopts = (
            "-n 2 --dist loadfile --timeout=20 --timeout-method=thread -ra"
        )
    else:
        addopts = (
            "-n 1 --dist loadfile --timeout=90 --timeout-method=thread -ra"
        )
    ini.write_text(
        "[pytest]\n"
        f"addopts = {addopts}\n"
        "testpaths = .\n",
        encoding="utf-8",
    )
    return ini


def _nested_env(*, watchdog_seconds: float | None = None) -> dict[str, str]:
    env = os.environ.copy()
    # 不继承外层 worker / 全量锁 / 插件开关，避免嵌套运行被误判或抢锁。
    for name in (
        "PYTEST_XDIST_WORKER",
        "PYTEST_XDIST_TESTRUNUID",
        "PYTEST_ADDOPTS",
        "PYTEST_CURRENT_TEST",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        HOLD_ENV,
    ):
        env.pop(name, None)
    env[NO_LOCK_ENV] = "1"
    env["PYTHONPATH"] = (
        str(_REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    ).rstrip(os.pathsep)
    # 嵌套输出统一 UTF-8：Windows cp1252/cp936 下中文会被转义成 \uXXXX。
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if watchdog_seconds is not None:
        env[_WATCHDOG_ENV] = str(watchdog_seconds)
    else:
        env.pop(_WATCHDOG_ENV, None)
    return env


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """超时清理：POSIX 杀进程组；Windows 用 taskkill /T 杀整棵树。"""
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            pass
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _run_nested(
    ini: Path, *, cap: float, env: dict[str, str]
) -> tuple[int, str, float]:
    command = [
        sys.executable,
        "-m",
        "pytest",
        str(ini.parent),
        "-c",
        str(ini),
        "-p",
        _PLUGIN,
        "-q",
        "-p",
        "no:cacheprovider",
    ]
    popen_kwargs: dict = {}
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True
    start = time.monotonic()
    proc = subprocess.Popen(
        command,
        cwd=str(ini.parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        **popen_kwargs,
    )
    try:
        output, _ = proc.communicate(timeout=cap)
        return proc.returncode, output, time.monotonic() - start
    except subprocess.TimeoutExpired as first:
        _kill_process_tree(proc)
        output = first.output or ""
        try:
            output, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                output, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                output = output or ""
        pytest.fail(
            f"嵌套 pytest 超过 {cap:.0f}s 未退出（疑似 xdist 调度挂起）\n"
            f"output tail:\n{output[-3000:]}"
        )


def test_xdist_crash_recovery_does_not_hang(tmp_path):
    ini = _write_repro_tree(tmp_path, boom=True)
    code, output, elapsed = _run_nested(
        ini, cap=45.0, env=_nested_env()
    )

    assert (tmp_path / "boom_fired.marker").exists(), output[-3000:]
    assert code != 0, output[-3000:]
    assert "test_boom" in output, output[-3000:]
    # 补丁路径实测 1 failed + 81 passed（crashitem 重跑一次并记 passed）；
    # --max-worker-restart=0 的 fail-fast 是 1 failed + 80 passed，必须区分。
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    assert passed and int(passed.group(1)) >= 81, output[-3000:]
    assert failed and int(failed.group(1)) >= 1, output[-3000:]
    assert elapsed < 30.0, (
        f"崩溃恢复耗时 {elapsed:.1f}s，疑似仍被已完成 unit 拖住\n"
        f"{output[-3000:]}"
    )


def test_session_watchdog_exits_with_code_3(tmp_path):
    ini = _write_repro_tree(tmp_path, boom=False)
    code, output, elapsed = _run_nested(
        ini, cap=45.0, env=_nested_env(watchdog_seconds=3)
    )

    assert code == 3, (
        f"看门狗未按约定退出（code={code}, {elapsed:.1f}s）\n"
        f"{output[-3000:]}"
    )
    assert "[pytest-watchdog]" in output, output[-3000:]
    assert "workqueue_units=" in output, output[-3000:]
    assert elapsed < 30.0, output[-3000:]
