"""导出文件的同目录暂存、校验与逐文件原子提交。"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.core.export_models import CommitStatus, FileCommitResult, OutputFormat


@dataclass(frozen=True, slots=True)
class PreparedFile:
    format: OutputFormat
    target_path: Path
    temp_path: Path
    validator: Callable[[Path], None] = field(repr=False, compare=False)
    validated: bool = False
    overwrite_existing: bool = True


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


def cleanup_temp_best_effort(temp_paths: Iterable[Path]) -> tuple[str, ...]:
    """逐个清理并返回失败；清理失败不能阻断任务终态或线程退出。"""

    errors: list[str] = []
    for temp_path in temp_paths:
        try:
            cleanup_temp(Path(temp_path))
        except OSError as exc:
            errors.append(f"{Path(temp_path).name}: {exc.__class__.__name__}: {exc}")
    return tuple(errors)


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
            result = FileCommitResult(
                prepared.format, target, CommitStatus.CANCELLED, "任务已失效"
            )
        elif not temp.is_file():
            raise FileNotFoundError("临时文件不存在")
        else:
            # 后台已校验过的文件不再在 GUI 线程重复整文件校验。
            if not prepared.validated:
                prepared.validator(temp)
            if prepared.overwrite_existing:
                os.replace(temp, target)
            else:
                # 硬链接把已完整校验的暂存文件原子发布为新目标；目标若被其他
                # 进程抢先创建，link 会失败，绝不能退回复核后覆盖。暂存链接
                # 统一交给 finally 清理，删除失败只告警，不推翻已发布事实。
                try:
                    os.link(temp, target)
                except OSError:
                    # FAT/exFAT U 盘、部分 SMB 网络盘不支持硬链接；改用独占
                    # 创建发布，仍保证「绝不覆盖并发新文件」。复制失败时删除
                    # 自己刚创建的目标，避免留下截断文件；若目标已被并发创建，
                    # open("xb") 抛 FileExistsError，目标原样保留。
                    published = open(target, "xb")
                    try:
                        with published, Path(temp).open("rb") as source:
                            shutil.copyfileobj(source, published, 1024 * 1024)
                            published.flush()
                            os.fsync(published.fileno())
                    except BaseException:
                        try:
                            target.unlink()
                        except OSError:
                            pass
                        raise
            result = FileCommitResult(
                prepared.format, target, CommitStatus.COMMITTED
            )
    except Exception as exc:
        result = FileCommitResult(
            prepared.format,
            target,
            CommitStatus.FAILED,
            f"{exc.__class__.__name__}: {exc}",
        )
    finally:
        cleanup_errors = cleanup_temp_best_effort((temp,))
    if cleanup_errors:
        detail = f"临时文件清理失败：{'；'.join(cleanup_errors)}"
        result = replace(
            result,
            error=f"{result.error}；{detail}" if result.error else detail,
        )
    return result


def commit_prepared_many(
    files: list[PreparedFile],
    *,
    is_current: Callable[[], bool] | None = None,
) -> list[FileCommitResult]:
    """双格式逐文件提交；一份失败不阻止另一份，也不宣称整体原子成功。"""

    return [commit_prepared(prepared, is_current=is_current) for prepared in files]
