"""惰性转换临时目录管理（零重依赖，Qt 仅在需要时惰性导入）。

每个进程/会话创建唯一临时目录，退出时清理；启动时通过 ``sweep_stale``
回收已退出进程遗留的目录（三重保险：只扫一层、只认命名模式、双条件判定）。
"""

from __future__ import annotations

import atexit
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path

_STALE_AFTER_S = 72 * 3600
_DIR_NAME_RE = re.compile(r"^\d+_[0-9a-f]{8,}$")

_live_dirs: "weakref.WeakSet[TempCacheDir]" = weakref.WeakSet()
_lock = threading.RLock()
_atexit_registered = False


def _cleanup_all_live() -> None:
    """退出清理回调：任何异常都吞掉，绝不抛。"""
    try:
        for entry in list(_live_dirs):
            try:
                entry.cleanup()
            except Exception:
                pass
    except Exception:
        pass


class TempCacheDir:
    """单个惰性转换临时目录的生命周期封装。"""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    @staticmethod
    def base_dir() -> Path:
        """临时目录基路径：优先 Qt 缓存目录，失败回退系统临时目录。"""
        try:
            from PySide6.QtCore import QStandardPaths

            location = QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.CacheLocation
            )
            if location:
                candidate = Path(location) / "CSVPlot" / "lazy_tmp"
                candidate.mkdir(parents=True, exist_ok=True)
                return candidate
        except Exception:
            pass
        fallback = Path(tempfile.gettempdir()) / "CSVPlot_lazy"
        try:
            fallback.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        return fallback

    @classmethod
    def create(cls) -> "TempCacheDir":
        base = cls.base_dir()
        base.mkdir(parents=True, exist_ok=True)
        for _ in range(16):
            name = f"{os.getpid()}_{secrets.token_hex(4)}"
            path = base / name
            try:
                path.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                continue
            instance = cls(path)
            with _lock:
                _live_dirs.add(instance)
            return instance
        raise RuntimeError("无法创建唯一的惰性转换临时目录")

    def path(self) -> str:
        return str(self._path)

    def cleanup(self) -> None:
        shutil.rmtree(self._path, ignore_errors=True)
        with _lock:
            _live_dirs.discard(self)

    def touch(self) -> None:
        try:
            os.utime(self._path, None)
        except OSError:
            pass

    @staticmethod
    def touch_all_live() -> None:
        with _lock:
            entries = list(_live_dirs)
        for entry in entries:
            try:
                entry.touch()
            except Exception:
                pass

    @staticmethod
    def register_atexit() -> None:
        global _atexit_registered
        with _lock:
            if _atexit_registered:
                return
            _atexit_registered = True
        atexit.register(_cleanup_all_live)

    @staticmethod
    def sweep_stale(base: Path | None = None) -> int:
        """回收死进程或超 72h 的遗留目录，返回删除数量。"""
        root = Path(base) if base is not None else TempCacheDir.base_dir()
        try:
            if not root.is_dir():
                return 0
            entries = list(root.iterdir())
        except OSError:
            return 0

        now = time.time()
        current_pid = os.getpid()
        removed = 0
        for entry in entries:
            if not _DIR_NAME_RE.match(entry.name):
                continue
            try:
                if not entry.is_dir():
                    continue
            except OSError:
                continue
            try:
                pid = int(entry.name.split("_", 1)[0])
            except ValueError:
                continue
            dead = pid != current_pid and not TempCacheDir._pid_alive(pid)
            stale = False
            try:
                age = now - entry.stat().st_mtime
                stale = age > _STALE_AFTER_S
            except OSError:
                stale = False
            if dead or stale:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

    @staticmethod
    def _pid_alive_windows(pid: int) -> bool:
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, pid
        )
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_uint32(0)
            if not kernel32.GetExitCodeProcess(
                handle, ctypes.byref(exit_code)
            ):
                # 句柄有效但查不到退出码 → 保守判活（宁可漏删不可误删）
                return True
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)

    @staticmethod
    def _pid_alive_posix(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if sys.platform == "win32":
            try:
                return TempCacheDir._pid_alive_windows(pid)
            except Exception:
                # 探测异常时保守判活，防止误删其他存活实例的临时目录
                return True
        return TempCacheDir._pid_alive_posix(pid)
