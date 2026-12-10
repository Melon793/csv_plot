"""全量测试互斥锁（跨进程 / 跨 worktree / 同机同用户唯一）。

为什么需要：多个 AI 会话会同时在同一仓库跑全量 pytest（``-n auto`` 各起
N 个 worker），叠加后 2N 个进程抢 CPU，``--timeout=120`` 会把"饿死"
放大成偶发超时失败，排查成本很高。这里给"全量"运行加一把全机文件锁：
抢不到就快速失败（退出码 75）并打印持有者信息，而不是无声地挤在一起。

设计约束：

- 锁必须在**全机**层面（临时目录），不能放仓库内 —— 否则每个 worktree
  各锁各的，等于没锁。
- 锁文件与持有者信息**分离**：Windows 的字节锁会阻止其他进程读取被锁
  区域，所以持有者信息放独立文件，原子替换写入。
- 只锁"全量"：子集运行、单例调试、``--collect-only``、``--lf/--ff/--sw``
  一律放行，判定见 :func:`classify_run`。
- 重入：拿到锁后设置环境变量 ``CSV_PLOT_TEST_LOCK_HELD``，子进程（含测试
  内嵌套 pytest）继承后跳过加锁，避免自死锁。
- 可观测：抢锁失败时读持有者文件，报出 PID / 开始时间 / 命令行 / 目录。

环境变量：

- ``CSV_PLOT_TEST_LOCK_WAIT``：抢不到锁时最多等待的秒数（默认 0，快速失败）。
- ``CSV_PLOT_TEST_NO_LOCK``：设为任意非空值则完全跳过加锁（仅限明确知情时使用）。
- ``CSV_PLOT_TEST_LOCK_HELD``：内部使用，标记"本进程持有锁"，由子进程继承。
"""

from __future__ import annotations

import json
import os
import socket
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import pytest

__all__ = [
    "HOLD_ENV",
    "LOCK_WAIT_ENV",
    "NO_LOCK_ENV",
    "LockBusy",
    "TestSuiteLock",
    "acquire",
    "classify_run",
    "format_busy_message",
    "read_holder",
]

NO_LOCK_ENV = "CSV_PLOT_TEST_NO_LOCK"
LOCK_WAIT_ENV = "CSV_PLOT_TEST_LOCK_WAIT"
HOLD_ENV = "CSV_PLOT_TEST_LOCK_HELD"

_LOCK_STEM = "csv_plot_pytest"
_POLL_INTERVAL_S = 0.2
_ARGV_MAX_CHARS = 300


class LockBusy(Exception):
    """锁被其他会话持有；``holder`` 是尽力读到的持有者信息（可能为 None）。"""

    def __init__(self, holder: dict | None):
        self.holder = holder
        super().__init__("another test session holds the full-suite lock")


class TestSuiteLock:
    """已持有的全量锁；``release()`` 幂等。"""

    def __init__(self, fd: int, lock_path: Path):
        self._fd = fd
        self.lock_path = lock_path
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            _unlock_fd(self._fd)
        finally:
            os.close(self._fd)
            os.environ.pop(HOLD_ENV, None)


def _uid_tag() -> str:
    try:
        return str(os.getuid())
    except AttributeError:  # Windows
        import getpass
        import hashlib

        digest = hashlib.sha256(getpass.getuser().encode("utf-8")).hexdigest()
        return digest[:8]


def default_lock_path() -> Path:
    return Path(tempfile.gettempdir()) / f"{_LOCK_STEM}-{_uid_tag()}.lock"


def default_holder_path() -> Path:
    return Path(tempfile.gettempdir()) / f"{_LOCK_STEM}-{_uid_tag()}.holder.json"


# ---------------------------------------------------------------------------
# 平台锁原语
# ---------------------------------------------------------------------------


def _try_lock(fd: int) -> bool:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock_fd(fd: int) -> None:
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _open_lock_file(path: Path) -> int:
    """打开锁文件，并确认 fd 与路径指向同一 inode。

    防 ``/tmp`` 清理把锁文件删掉后重建：若持有者锁的是旧 inode，新来者
    会在新 inode 上"成功"，互斥被绕过。发现不一致就重开重试。
    """
    for _ in range(5):
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fst = os.fstat(fd)
            st = os.stat(path)
        except FileNotFoundError:
            os.close(fd)
            continue
        if (fst.st_dev, fst.st_ino) == (st.st_dev, st.st_ino):
            if os.name == "posix":
                try:
                    os.fchmod(fd, 0o600)
                except OSError:
                    pass
            return fd
        os.close(fd)
    raise OSError(f"cannot open a stable lock file: {path}")


# ---------------------------------------------------------------------------
# 持有者信息
# ---------------------------------------------------------------------------


def _holder_payload() -> dict:
    return {
        "pid": os.getpid(),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": " ".join(sys.argv)[:_ARGV_MAX_CHARS],
        "cwd": os.getcwd(),
        "hostname": socket.gethostname(),
    }


def _write_holder(holder_path: Path, payload: dict) -> None:
    """原子写持有者文件；失败只告警（信息是 best-effort，不能拖垮加锁）。"""
    tmp = holder_path.with_name(f"{holder_path.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp, holder_path)
    except OSError as exc:
        print(f"[pytest_lock] 警告：持有者信息写入失败（{exc}）", file=sys.stderr)
        try:
            os.unlink(tmp)
        except OSError:
            pass


def read_holder(holder_path: Path | None = None) -> dict | None:
    path = holder_path or default_holder_path()
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def _format_elapsed(holder: dict) -> str | None:
    started = holder.get("started_at")
    if not isinstance(started, str):
        return None
    try:
        dt = datetime.fromisoformat(started)
    except ValueError:
        return None
    seconds = max(0, int((datetime.now(dt.tzinfo) - dt).total_seconds()))
    if seconds < 60:
        return f"{seconds} 秒"
    return f"{seconds // 60} 分 {seconds % 60} 秒"


def format_busy_message(exc: LockBusy) -> str:
    lines = [
        "另一个会话正在跑全量测试（全机互斥锁被占用），本次运行已快速退出。",
    ]
    holder = exc.holder
    if holder:
        elapsed = _format_elapsed(holder)
        lines.append(
            f"  持有者: PID {holder.get('pid')}   开始于 {holder.get('started_at')}"
            + (f"   已运行 {elapsed}" if elapsed else "")
        )
        lines.append(f"  命令: {holder.get('argv')}")
        lines.append(f"  目录: {holder.get('cwd')}  ({holder.get('hostname')})")
    else:
        lines.append("  （读不到持有者信息：可能对方刚拿到锁，或临时文件被清理）")
    lines.append("处理方式：")
    lines.append("  - 等待对方结束后再跑:  CSV_PLOT_TEST_LOCK_WAIT=120 uv run pytest")
    lines.append("  - 或只跑相关子集:      uv run pytest tests/unit -q")
    lines.append(
        f"  - 明确知情时跳过锁:    {NO_LOCK_ENV}=1 uv run pytest（不推荐）"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 加锁入口
# ---------------------------------------------------------------------------


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


def acquire(
    wait_seconds: float | None = None,
    *,
    lock_path: Path | None = None,
    holder_path: Path | None = None,
) -> TestSuiteLock:
    """抢全量锁；失败抛 :class:`LockBusy`，锁文件不可用抛 ``OSError``。

    ``wait_seconds=None`` 时读 ``CSV_PLOT_TEST_LOCK_WAIT``（默认 0，快速失败）。
    锁文件打开失败（如 TMPDIR 不可写）由调用方决定是否 fail-open。
    """
    if wait_seconds is None:
        wait_seconds = _env_seconds(LOCK_WAIT_ENV, 0.0)
    lock_path = lock_path or default_lock_path()
    holder_path = holder_path or default_holder_path()

    fd = _open_lock_file(lock_path)
    try:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while True:
            if _try_lock(fd):
                break
            if time.monotonic() >= deadline:
                raise LockBusy(read_holder(holder_path))
            time.sleep(_POLL_INTERVAL_S)
    except BaseException:
        os.close(fd)
        raise

    _write_holder(holder_path, _holder_payload())
    os.environ[HOLD_ENV] = str(lock_path)
    return TestSuiteLock(fd=fd, lock_path=lock_path)


# ---------------------------------------------------------------------------
# "全量"判定
# ---------------------------------------------------------------------------


def _resolved(path: str | Path, base: Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = base / p
    return p.resolve()


def classify_run(config) -> str:
    """把本次 pytest 运行分为 ``"full"`` 或 ``"subset"``。

    只有 full 才加锁。判定顺序：

    1. worker 进程（xdist）一律 subset —— 锁由控制器持有；
    2. 显式跳过（``NO_LOCK`` / ``LOCK_HELD``）、``-k`` / ``-m``、``--collect-only``
       一律 subset（``--lf/--ff/--sw`` 不豁免，见下方注释）；
    3. 其余按 ``config.args_source`` 归一化：
       - ``TESTPATHS``（没给位置参数）→ full；
       - ``ARGS``（给了路径）→ 与 testpaths 根目录集合比较，覆盖全集才算 full
         （``pytest tests``、``pytest .``）；
       - ``INVOCATION_DIR``（在子目录里裸跑）→ 位于某个 testpaths 根目录才 full
         （``cd tests && pytest``）。
    """
    if getattr(config, "workerinput", None) is not None:
        return "subset"
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return "subset"
    if os.environ.get(NO_LOCK_ENV) or os.environ.get(HOLD_ENV):
        return "subset"

    option = config.option
    if getattr(option, "keyword", "") or getattr(option, "markexpr", ""):
        return "subset"
    if getattr(option, "collectonly", False):
        return "subset"
    # 注意：--lf/--ff/--sw 不豁免。实测上一轮被中断的会话会在 lastfailed 里
    # 留下几乎所有用例，此时 --lf 等价于全量（2026-12-10 实测跑了 220s）。
    # 想在全量进行中拿快速反馈，请显式带子集路径，如
    # ``uv run pytest tests/unit --lf``（走 ARGS 分支判 subset）。

    sources = pytest.Config.ArgsSource
    rootpath = Path(config.rootpath).resolve()
    invocation_dir = Path(config.invocation_params.dir).resolve()

    roots = {_resolved(p, rootpath) for p in config.getini("testpaths")} or {rootpath}

    source = config.args_source
    if source is sources.TESTPATHS:
        return "full"
    if source is sources.ARGS:
        args = {_resolved(a, invocation_dir) for a in config.args}
        if not args:
            return "subset"
        # 每个 testpaths 根都被某个参数目录覆盖（相等或作为其后代）才算全量
        covered = all(
            any(root == arg or root.is_relative_to(arg) for arg in args)
            for root in roots
        )
        return "full" if covered else "subset"
    if source is sources.INVOCATION_DIR:
        return "full" if invocation_dir in roots else "subset"
    return "subset"
