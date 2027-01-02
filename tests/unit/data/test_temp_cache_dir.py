"""惰性转换临时目录管理（TempCacheDir）单元测试。"""

from __future__ import annotations

import ctypes
import errno
import os
import re
import sys
import time
import types

from src.data import temp_cache_dir as td
from src.data.temp_cache_dir import TempCacheDir

_NAME_RE = re.compile(r"^\d+_[0-9a-f]{8,}$")


class TestCreateAndCleanup:
    def test_create_makes_pid_dir_and_cleanup_is_idempotent(
        self, tmp_path, monkeypatch
    ):
        base = tmp_path / "base"
        monkeypatch.setattr(
            TempCacheDir, "base_dir", staticmethod(lambda: base)
        )

        temp = TempCacheDir.create()
        path = td.Path(temp.path())
        assert path.is_dir()
        assert path.parent == base
        assert _NAME_RE.match(path.name)
        assert path.name.startswith(f"{os.getpid()}_")

        temp.cleanup()
        assert not path.exists()
        temp.cleanup()
        assert not path.exists()

    def test_registers_in_live_dirs(self, tmp_path, monkeypatch):
        base = tmp_path / "base"
        monkeypatch.setattr(
            TempCacheDir, "base_dir", staticmethod(lambda: base)
        )
        temp = TempCacheDir.create()
        try:
            assert temp in td._live_dirs
        finally:
            temp.cleanup()
        assert temp not in td._live_dirs


class TestBaseDir:
    def test_uses_qt_cache_location_when_available(self, tmp_path, monkeypatch):
        cache_root = tmp_path / "qt_cache"
        fake_qcore = types.ModuleType("PySide6.QtCore")

        class FakeStandardPaths:
            class StandardLocation:
                CacheLocation = 0

            @staticmethod
            def writableLocation(_kind):
                return str(cache_root)

        fake_qcore.QStandardPaths = FakeStandardPaths
        monkeypatch.setitem(sys.modules, "PySide6.QtCore", fake_qcore)

        base = TempCacheDir.base_dir()
        assert base == cache_root / "CSVPlot" / "lazy_tmp"
        assert base.is_dir()

    def test_falls_back_when_qt_returns_empty(self, tmp_path, monkeypatch):
        fake_qcore = types.ModuleType("PySide6.QtCore")

        class FakeStandardPaths:
            class StandardLocation:
                CacheLocation = 0

            @staticmethod
            def writableLocation(_kind):
                return ""

        fake_qcore.QStandardPaths = FakeStandardPaths
        monkeypatch.setitem(sys.modules, "PySide6.QtCore", fake_qcore)
        fake_tmp = tmp_path / "system_tmp"
        monkeypatch.setattr(td.tempfile, "gettempdir", lambda: str(fake_tmp))

        base = TempCacheDir.base_dir()
        assert base == fake_tmp / "CSVPlot_lazy"
        assert base.is_dir()

    def test_falls_back_when_qt_import_fails(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "PySide6.QtCore", None)
        fake_tmp = tmp_path / "system_tmp"
        monkeypatch.setattr(td.tempfile, "gettempdir", lambda: str(fake_tmp))

        base = TempCacheDir.base_dir()
        assert base == fake_tmp / "CSVPlot_lazy"
        assert base.is_dir()

    def test_falls_back_when_cache_dir_creation_fails(
        self, tmp_path, monkeypatch
    ):
        blocker = tmp_path / "blocker"
        blocker.write_text("not a dir", encoding="utf-8")
        fake_qcore = types.ModuleType("PySide6.QtCore")

        class FakeStandardPaths:
            class StandardLocation:
                CacheLocation = 0

            @staticmethod
            def writableLocation(_kind):
                return str(blocker)

        fake_qcore.QStandardPaths = FakeStandardPaths
        monkeypatch.setitem(sys.modules, "PySide6.QtCore", fake_qcore)
        fake_tmp = tmp_path / "system_tmp"
        monkeypatch.setattr(td.tempfile, "gettempdir", lambda: str(fake_tmp))

        base = TempCacheDir.base_dir()
        assert base == fake_tmp / "CSVPlot_lazy"
        assert base.is_dir()


class TestSweepStale:
    def test_three_safeguards_and_reason_branches(self, tmp_path, monkeypatch):
        base = tmp_path / "base"
        base.mkdir()
        now = time.time()

        # 1) 文件（名字匹配但不是目录）
        matching_file = base / "55555_abcdef01"
        matching_file.write_text("x", encoding="utf-8")

        # 2) 名称不匹配的目录
        nonmatching = base / "not_a_pid"
        nonmatching.mkdir()
        short_hex = base / "55555_abc"
        short_hex.mkdir()
        non_hex = base / "55555_zzzzzzzz"
        non_hex.mkdir()

        # 3) 不递归：嵌套在子目录中的候选不应被扫描
        nested_parent = base / "container"
        nested_parent.mkdir()
        nested = nested_parent / "55555_abcdef02"
        nested.mkdir()

        # 存活且未超时 → 保留
        alive_pid = 424242
        alive_dir = base / f"{alive_pid}_a1b2c3d4"
        alive_dir.mkdir()
        os.utime(alive_dir, (now, now))

        # 死 PID → 删除
        dead_pid = 434343
        dead_dir = base / f"{dead_pid}_deadbeef"
        dead_dir.mkdir()
        os.utime(dead_dir, (now, now))

        # 存活但 > 72h → 删除
        stale_dir = base / f"{alive_pid}_cafebabe"
        stale_dir.mkdir()
        old = now - (td._STALE_AFTER_S + 3600)
        os.utime(stale_dir, (old, old))

        alive_pids = {alive_pid}
        monkeypatch.setattr(
            TempCacheDir,
            "_pid_alive",
            staticmethod(lambda pid: pid in alive_pids),
        )

        removed = TempCacheDir.sweep_stale(base)

        assert removed == 2
        assert matching_file.exists()
        assert nonmatching.is_dir()
        assert short_hex.is_dir()
        assert non_hex.is_dir()
        assert nested.is_dir()
        assert alive_dir.is_dir()
        assert not dead_dir.exists()
        assert not stale_dir.exists()

    def test_default_base_uses_base_dir(self, tmp_path, monkeypatch):
        base = tmp_path / "default_base"
        base.mkdir()
        dead = base / "55555_abcdef01"
        dead.mkdir()
        monkeypatch.setattr(
            TempCacheDir, "base_dir", staticmethod(lambda: base)
        )
        monkeypatch.setattr(
            TempCacheDir, "_pid_alive", staticmethod(lambda _pid: False)
        )
        assert TempCacheDir.sweep_stale() == 1
        assert not dead.exists()

    def test_missing_base_returns_zero(self, tmp_path):
        assert TempCacheDir.sweep_stale(tmp_path / "does_not_exist") == 0

    def test_current_pid_is_not_treated_as_dead(self, tmp_path, monkeypatch):
        base = tmp_path / "base"
        base.mkdir()
        own = base / f"{os.getpid()}_abcdef01"
        own.mkdir()
        monkeypatch.setattr(
            TempCacheDir,
            "_pid_alive",
            staticmethod(lambda _pid: False),
        )
        assert TempCacheDir.sweep_stale(base) == 0
        assert own.is_dir()


class TestTouch:
    def test_touch_refreshes_mtime(self, tmp_path):
        target = tmp_path / "dir" / "123_abcdef01"
        target.mkdir(parents=True)
        old = time.time() - 10000
        os.utime(target, (old, old))
        temp = TempCacheDir(target)

        temp.touch()
        assert target.stat().st_mtime > old + 5000

    def test_touch_missing_path_swallows_oserror(self, tmp_path):
        temp = TempCacheDir(tmp_path / "missing")
        temp.touch()

    def test_touch_all_live_refreshes_live_dirs(self, tmp_path, monkeypatch):
        base = tmp_path / "base"
        monkeypatch.setattr(
            TempCacheDir, "base_dir", staticmethod(lambda: base)
        )
        first = TempCacheDir.create()
        second = TempCacheDir.create()
        try:
            old = time.time() - 10000
            for item in (first, second):
                os.utime(item.path(), (old, old))
            TempCacheDir.touch_all_live()
            for item in (first, second):
                assert td.Path(item.path()).stat().st_mtime > old + 5000
        finally:
            first.cleanup()
            second.cleanup()


class TestAtexit:
    def test_register_atexit_is_idempotent(self, monkeypatch):
        monkeypatch.setattr(td, "_atexit_registered", False)
        calls = []
        monkeypatch.setattr(td.atexit, "register", lambda cb: calls.append(cb))

        TempCacheDir.register_atexit()
        TempCacheDir.register_atexit()

        assert len(calls) == 1
        assert calls[0] is td._cleanup_all_live

    def test_cleanup_callback_swallows_exceptions(self):
        class Broken:
            def cleanup(self):
                raise RuntimeError("boom")

        broken = Broken()
        td._live_dirs.add(broken)
        try:
            td._cleanup_all_live()
        finally:
            td._live_dirs.discard(broken)


class _Fn:
    """可设置 argtypes/restype 的假 ctypes 函数。"""

    def __init__(self, impl):
        self._impl = impl
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._impl(*args)


def _install_fake_windows_kernel32(monkeypatch, *, open_ok, open_error,
                                   exit_ok, exit_code, exit_error):
    calls = {"open": [], "exit": [], "close": [], "last_errors": []}
    last_error = {"value": 0}

    def open_process(access, inherit, pid):
        calls["open"].append((access, inherit, pid))
        if open_ok:
            return 12345
        last_error["value"] = open_error
        return 0

    def get_exit_code(handle, ptr):
        calls["exit"].append(handle)
        if not exit_ok:
            last_error["value"] = exit_error
            return 0
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value = (
            exit_code
        )
        return 1

    def close_handle(handle):
        calls["close"].append(handle)
        return 1

    kernel32 = types.SimpleNamespace(
        OpenProcess=_Fn(open_process),
        GetExitCodeProcess=_Fn(get_exit_code),
        CloseHandle=_Fn(close_handle),
    )

    def fake_win_dll(name, use_last_error=False):
        assert name == "kernel32"
        assert use_last_error is True
        return kernel32

    monkeypatch.setattr(td.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", fake_win_dll, raising=False)
    monkeypatch.setattr(
        ctypes, "get_last_error", lambda: last_error["value"], raising=False
    )
    return calls


class TestPidAlive:
    def test_non_positive_pid_is_dead_without_probing(self, monkeypatch):
        def forbidden(*_args):
            raise AssertionError("不应探测非正 PID")

        monkeypatch.setattr(td.os, "kill", forbidden)
        assert TempCacheDir._pid_alive(0) is False
        assert TempCacheDir._pid_alive(-5) is False

    def test_posix_branches_patch_os_kill(self, monkeypatch):
        monkeypatch.setattr(td.sys, "platform", "darwin")
        seen = []

        def make_kill(exc=None):
            def fake_kill(pid, sig):
                seen.append((pid, sig))
                if exc is not None:
                    raise exc

            return fake_kill

        monkeypatch.setattr(td.os, "kill", make_kill())
        assert TempCacheDir._pid_alive(1234) is True
        assert seen[-1] == (1234, 0)

        monkeypatch.setattr(
            td.os, "kill", make_kill(ProcessLookupError(errno.ESRCH, "gone"))
        )
        assert TempCacheDir._pid_alive(1234) is False

        monkeypatch.setattr(
            td.os, "kill", make_kill(PermissionError(errno.EPERM, "denied"))
        )
        assert TempCacheDir._pid_alive(1234) is True

        monkeypatch.setattr(
            td.os, "kill", make_kill(OSError(errno.EINVAL, "invalid"))
        )
        assert TempCacheDir._pid_alive(1234) is False

    def test_windows_open_access_denied_counts_as_alive(self, monkeypatch):
        calls = _install_fake_windows_kernel32(
            monkeypatch,
            open_ok=False,
            open_error=5,
            exit_ok=True,
            exit_code=0,
            exit_error=0,
        )
        monkeypatch.setattr(
            td.os,
            "kill",
            lambda *_a: (_ for _ in ()).throw(AssertionError("禁止 os.kill")),
        )
        assert TempCacheDir._pid_alive(4321) is True
        assert calls["open"] == [(0x1000, False, 4321)]
        assert calls["close"] == []

    def test_windows_open_failed_other_error_is_dead(self, monkeypatch):
        _install_fake_windows_kernel32(
            monkeypatch,
            open_ok=False,
            open_error=87,
            exit_ok=True,
            exit_code=0,
            exit_error=0,
        )
        assert TempCacheDir._pid_alive(4321) is False

    def test_windows_still_active_and_closes_handle(self, monkeypatch):
        calls = _install_fake_windows_kernel32(
            monkeypatch,
            open_ok=True,
            open_error=0,
            exit_ok=True,
            exit_code=259,
            exit_error=0,
        )
        assert TempCacheDir._pid_alive(4321) is True
        assert calls["open"] == [(0x1000, False, 4321)]
        assert calls["close"] == [12345]

    def test_windows_exited_process_is_dead_and_closes_handle(
        self, monkeypatch
    ):
        calls = _install_fake_windows_kernel32(
            monkeypatch,
            open_ok=True,
            open_error=0,
            exit_ok=True,
            exit_code=0,
            exit_error=0,
        )
        assert TempCacheDir._pid_alive(4321) is False
        assert calls["close"] == [12345]

    def test_windows_query_failure_access_denied_is_alive(self, monkeypatch):
        calls = _install_fake_windows_kernel32(
            monkeypatch,
            open_ok=True,
            open_error=0,
            exit_ok=False,
            exit_code=0,
            exit_error=5,
        )
        assert TempCacheDir._pid_alive(4321) is True
        assert calls["close"] == [12345]

    def test_windows_query_failure_conservatively_counts_as_alive(
        self, monkeypatch
    ):
        calls = _install_fake_windows_kernel32(
            monkeypatch,
            open_ok=True,
            open_error=0,
            exit_ok=False,
            exit_code=0,
            exit_error=87,
        )
        assert TempCacheDir._pid_alive(4321) is True
        assert calls["close"] == [12345]
