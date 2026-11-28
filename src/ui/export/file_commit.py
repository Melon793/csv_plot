"""导出文件的同目录暂存、校验与逐文件原子提交。"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from src.core.export_models import CommitStatus, FileCommitResult, OutputFormat


@dataclass(frozen=True, slots=True)
class PreparedFile:
    format: OutputFormat
    target_path: Path
    temp_path: Path
    validator: Callable[[Path], None] = field(repr=False, compare=False)


def create_temp_file(target_path: Path) -> Path:
    """在目标同目录创建唯一临时文件并立即关闭句柄。"""

    target = Path(target_path)
    if not target.parent.is_dir():
        raise FileNotFoundError("输出目录不存在")
    fd, name = tempfile.mkstemp(
        prefix=f".{target.stem or 'export'}.",
        suffix=f".{target.suffix or '.tmp'}.tmp",
        dir=target.parent,
    )
    os.close(fd)
    return Path(name)


def write_temp_bytes(temp_path: Path, data: bytes) -> None:
    with Path(temp_path).open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def cleanup_temp(temp_path: Path) -> None:
    try:
        Path(temp_path).unlink()
    except FileNotFoundError:
        pass


def commit_prepared(
    prepared: PreparedFile,
    *,
    is_current: Callable[[], bool] | None = None,
) -> FileCommitResult:
    """校验暂存文件后替换目标；失败时保留旧目标并清理临时文件。"""

    temp = Path(prepared.temp_path)
    target = Path(prepared.target_path)
    try:
        if temp.parent.resolve() != target.parent.resolve():
            raise ValueError("临时文件必须与目标位于同一目录")
        if is_current is not None and not is_current():
            return FileCommitResult(
                prepared.format, target, CommitStatus.CANCELLED, "任务已失效"
            )
        if not temp.is_file():
            raise FileNotFoundError("临时文件不存在")
        prepared.validator(temp)
        os.replace(temp, target)
        return FileCommitResult(prepared.format, target, CommitStatus.COMMITTED)
    except Exception as exc:
        return FileCommitResult(
            prepared.format,
            target,
            CommitStatus.FAILED,
            f"{exc.__class__.__name__}: {exc}",
        )
    finally:
        if temp.exists():
            cleanup_temp(temp)


def commit_prepared_many(
    files: list[PreparedFile],
    *,
    is_current: Callable[[], bool] | None = None,
) -> list[FileCommitResult]:
    """双格式逐文件提交；一份失败不阻止另一份，也不宣称整体原子成功。"""

    return [commit_prepared(prepared, is_current=is_current) for prepared in files]
