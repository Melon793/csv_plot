"""tests/pytest_lock.py 的单元测试（不启动真实全量）。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.pytest_lock import (
    HOLD_ENV,
    NO_LOCK_ENV,
    LockBusy,
    acquire,
    classify_run,
    format_busy_message,
    read_holder,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

ARGS = pytest.Config.ArgsSource.ARGS
TESTPATHS = pytest.Config.ArgsSource.TESTPATHS
INVOCATION_DIR = pytest.Config.ArgsSource.INVOCATION_DIR


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """隔离外部环境：worker 会话会继承 HOLD_ENV / PYTEST_XDIST_WORKER。"""
    for name in (NO_LOCK_ENV, HOLD_ENV, "PYTEST_XDIST_WORKER"):
        monkeypatch.delenv(name, raising=False)


def _make_config(
    *,
    source,
    args=(),
    invocation_dir=None,
    testpaths=("tests",),
    keyword="",
    markexpr="",
    collectonly=False,
    lf=False,
    ff=False,
    stepwise=False,
    workerinput=None,
):
    option = SimpleNamespace(
        keyword=keyword,
        markexpr=markexpr,
        collectonly=collectonly,
        lf=lf,
        ff=ff,
        stepwise=stepwise,
    )
    return SimpleNamespace(
        option=option,
        args_source=source,
        args=list(args),
        invocation_params=SimpleNamespace(dir=invocation_dir or REPO_ROOT),
        rootpath=REPO_ROOT,
        getini=lambda name: list(testpaths),
        workerinput=workerinput,
    )


# ---------------------------------------------------------------------------
# classify_run：全量 / 子集判定
# ---------------------------------------------------------------------------


def test_classify_no_args_uses_testpaths_is_full():
    assert classify_run(_make_config(source=TESTPATHS)) == "full"


@pytest.mark.parametrize(
    "args",
    [
        ["tests"],
        ["tests/"],
        ["./tests"],
        ["."],  # 从仓库根裸跑，覆盖 testpaths
    ],
)
def test_classify_arg_covering_testpaths_is_full(args):
    assert classify_run(_make_config(source=ARGS, args=args)) == "full"


@pytest.mark.parametrize(
    "args",
    [
        ["tests/unit"],
        ["tests/unit/test_x.py::test_y"],
        ["tests/unit", "tests/component"],  # 未覆盖全集
    ],
)
def test_classify_subset_args_is_subset(args):
    assert classify_run(_make_config(source=ARGS, args=args)) == "subset"


def test_classify_bare_run_inside_tests_dir_is_full():
    config = _make_config(
        source=INVOCATION_DIR, invocation_dir=REPO_ROOT / "tests"
    )
    assert classify_run(config) == "full"


def test_classify_bare_run_inside_subdir_is_subset():
    config = _make_config(
        source=INVOCATION_DIR, invocation_dir=REPO_ROOT / "tests" / "unit"
    )
    assert classify_run(config) == "subset"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"keyword": "legend"},
        {"markexpr": "unit"},
        {"collectonly": True},
    ],
)
def test_classify_filters_are_subset(kwargs):
    assert classify_run(_make_config(source=TESTPATHS, **kwargs)) == "subset"


@pytest.mark.parametrize("flag", ["lf", "ff", "stepwise"])
def test_classify_last_failed_flags_are_not_exempt(flag):
    # 上一轮被中断的会话会在 lastfailed 里留下几乎所有用例，此时 --lf 等价
    # 全量（2026-12-10 实测 --lf 跑了 220s），因此不能豁免加锁。
    config = _make_config(source=TESTPATHS, **{flag: True})
    assert classify_run(config) == "full"


def test_classify_last_failed_with_subset_path_is_subset():
    config = _make_config(source=ARGS, args=["tests/unit"], lf=True)
    assert classify_run(config) == "subset"


def test_classify_worker_process_is_subset(monkeypatch):
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    assert classify_run(_make_config(source=TESTPATHS)) == "subset"


def test_classify_workerinput_is_subset():
    config = _make_config(source=TESTPATHS, workerinput=SimpleNamespace())
    assert classify_run(config) == "subset"


def test_classify_skip_envs_are_subset(monkeypatch):
    for name in (NO_LOCK_ENV, HOLD_ENV):
        monkeypatch.setenv(name, "1")
        assert classify_run(_make_config(source=TESTPATHS)) == "subset"
        monkeypatch.delenv(name)


# ---------------------------------------------------------------------------
# 锁原语
# ---------------------------------------------------------------------------


def test_acquire_release_reacquire(tmp_path):
    lock_path = tmp_path / "t.lock"
    holder_path = tmp_path / "t.holder.json"

    lock = acquire(0, lock_path=lock_path, holder_path=holder_path)
    try:
        payload = read_holder(holder_path)
        assert payload is not None
        assert payload["pid"] == os.getpid()
        assert payload["argv"]
        assert payload["cwd"]
    finally:
        lock.release()

    assert os.environ.get(HOLD_ENV) is None
    lock2 = acquire(0, lock_path=lock_path, holder_path=holder_path)
    lock2.release()


def test_busy_from_other_process_reports_holder(tmp_path):
    lock_path = tmp_path / "t.lock"
    holder_path = tmp_path / "t.holder.json"
    lock = acquire(0, lock_path=lock_path, holder_path=holder_path)
    try:
        child_code = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "from tests.pytest_lock import LockBusy, acquire\n"
            "try:\n"
            "    acquire(0, lock_path=Path(sys.argv[1]), holder_path=Path(sys.argv[2]))\n"
            "except LockBusy as exc:\n"
            "    print('BUSY ' + json.dumps(exc.holder))\n"
            "else:\n"
            "    print('ACQUIRED')\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", child_code, str(lock_path), str(holder_path)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.startswith("BUSY "), completed.stdout
        holder = json.loads(completed.stdout.split(" ", 1)[1])
        assert holder["pid"] == os.getpid()

        message = format_busy_message(LockBusy(holder))
        assert "PID" in message
        assert "已运行" in message
        assert "CSV_PLOT_TEST_LOCK_WAIT" in message
    finally:
        lock.release()


def test_wait_seconds_waits_until_holder_releases(tmp_path):
    lock_path = tmp_path / "t.lock"
    holder_path = tmp_path / "t.holder.json"
    child_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from tests.pytest_lock import acquire\n"
        "lock = acquire(0, lock_path=Path(sys.argv[1]), holder_path=Path(sys.argv[2]))\n"
        "print('READY', flush=True)\n"
        "time.sleep(0.8)\n"
        "lock.release()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, str(lock_path), str(holder_path)],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        started = time.monotonic()
        lock = acquire(10, lock_path=lock_path, holder_path=holder_path)
        elapsed = time.monotonic() - started
        lock.release()
        assert elapsed >= 0.4, f"acquire 未等待持有者释放（{elapsed:.2f}s）"
        assert proc.wait(timeout=60) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


def test_unusable_lock_path_raises_oserror(tmp_path):
    missing = tmp_path / "no_such_dir"
    with pytest.raises(OSError):
        acquire(
            0,
            lock_path=missing / "t.lock",
            holder_path=missing / "t.holder.json",
        )
