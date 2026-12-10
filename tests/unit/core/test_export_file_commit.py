from __future__ import annotations

from pathlib import Path

import pytest

from src.core.export_models import CommitStatus, OutputFormat
from src.ui.export.file_commit import (
    PreparedFile,
    cleanup_temp,
    cleanup_temp_best_effort,
    commit_prepared,
    commit_prepared_many,
    create_temp_file,
    write_temp_bytes,
)


def test_commit_skips_validator_when_already_validated(tmp_path: Path) -> None:
    target = tmp_path / "plot.png"
    target.write_bytes(b"old")
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"new")
    validated = []
    prepared = PreparedFile(
        OutputFormat.PNG,
        target,
        temp,
        lambda path: validated.append(path),
        validated=True,
    )

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.COMMITTED
    assert target.read_bytes() == b"new"
    assert validated == []


def test_temp_file_is_same_directory_and_can_be_written(tmp_path: Path) -> None:
    target = tmp_path / "plot.png"
    temp = create_temp_file(target)

    assert temp.parent == target.parent
    assert temp != target
    write_temp_bytes(temp, b"png")
    assert temp.read_bytes() == b"png"
    cleanup_temp(temp)
    assert not temp.exists()


def test_best_effort_cleanup_continues_after_one_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocked = create_temp_file(tmp_path / "blocked.png")
    removable = create_temp_file(tmp_path / "removable.png")
    real_cleanup = cleanup_temp

    def flaky_cleanup(path: Path) -> None:
        if path == blocked:
            raise PermissionError("denied")
        real_cleanup(path)

    monkeypatch.setattr("src.ui.export.file_commit.cleanup_temp", flaky_cleanup)
    errors = cleanup_temp_best_effort((blocked, removable))

    assert len(errors) == 1
    assert "PermissionError" in errors[0]
    assert blocked.exists()
    assert not removable.exists()


def test_commit_replaces_target_only_after_validation(tmp_path: Path) -> None:
    target = tmp_path / "plot.png"
    target.write_bytes(b"old")
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"new")
    prepared = PreparedFile(
        OutputFormat.PNG,
        target,
        temp,
        lambda path: None if path.read_bytes() == b"new" else pytest.fail("内容错误"),
    )

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.COMMITTED
    assert target.read_bytes() == b"new"
    assert not temp.exists()


def test_no_overwrite_commit_atomically_publishes_new_target(tmp_path: Path) -> None:
    target = tmp_path / "plot.png"
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"new")
    prepared = PreparedFile(
        OutputFormat.PNG, target, temp, lambda _path: None, overwrite_existing=False
    )

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.COMMITTED
    assert target.read_bytes() == b"new"
    assert not temp.exists()


def test_no_overwrite_commit_rejects_target_created_after_confirmation(
    tmp_path: Path,
) -> None:
    target = tmp_path / "plot.png"
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"exported")
    target.write_bytes(b"concurrent")
    prepared = PreparedFile(
        OutputFormat.PNG, target, temp, lambda _path: None, overwrite_existing=False
    )

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.FAILED
    assert "FileExistsError" in result.error
    assert target.read_bytes() == b"concurrent"
    assert not temp.exists()


def test_published_target_stays_committed_when_temp_cleanup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "plot.png"
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"new")
    prepared = PreparedFile(
        OutputFormat.PNG, target, temp, lambda _path: None, overwrite_existing=False
    )
    real_unlink = Path.unlink

    def fail_first_temp_unlink(path: Path) -> None:
        if path == temp:
            monkeypatch.setattr(Path, "unlink", real_unlink)
            raise PermissionError("denied")
        real_unlink(path)

    monkeypatch.setattr(Path, "unlink", fail_first_temp_unlink)

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.COMMITTED
    assert target.read_bytes() == b"new"
    assert "PermissionError" in result.error
    assert temp.exists()
    cleanup_temp(temp)
    assert not temp.exists()


def test_validation_failure_keeps_old_target_and_cleans_temp(tmp_path: Path) -> None:
    target = tmp_path / "plot.png"
    target.write_bytes(b"old")
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"bad")

    def reject(_path: Path) -> None:
        raise ValueError("invalid png")

    result = commit_prepared(PreparedFile(OutputFormat.PNG, target, temp, reject))

    assert result.status is CommitStatus.FAILED
    assert "invalid png" in result.error
    assert target.read_bytes() == b"old"
    assert not temp.exists()


def test_stale_task_is_cancelled_without_replacing_target(tmp_path: Path) -> None:
    target = tmp_path / "plot.png"
    target.write_bytes(b"old")
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"new")

    result = commit_prepared(
        PreparedFile(OutputFormat.PNG, target, temp, lambda _path: None),
        is_current=lambda: False,
    )

    assert result.status is CommitStatus.CANCELLED
    assert target.read_bytes() == b"old"
    assert not temp.exists()


def test_replace_failure_keeps_old_target_and_cleans_temp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "plot.png"
    target.write_bytes(b"old")
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"new")

    def fail_replace(_source: Path, _target: Path) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr("src.ui.export.file_commit.os.replace", fail_replace)
    result = commit_prepared(
        PreparedFile(OutputFormat.PNG, target, temp, lambda _path: None)
    )

    assert result.status is CommitStatus.FAILED
    assert "PermissionError" in result.error
    assert target.read_bytes() == b"old"
    assert not temp.exists()


def test_double_format_commit_reports_partial_failure(tmp_path: Path) -> None:
    prepared: list[PreparedFile] = []
    for output_format, payload in ((OutputFormat.PNG, b"png"), (OutputFormat.SVG, b"svg")):
        target = tmp_path / f"plot.{output_format.value}"
        temp = create_temp_file(target)
        write_temp_bytes(temp, payload)

        def validate(path: Path) -> None:
            if path.read_bytes() == b"svg":
                raise ValueError("invalid svg")

        prepared.append(PreparedFile(output_format, target, temp, validate))

    results = commit_prepared_many(prepared)

    assert [item.status for item in results] == [
        CommitStatus.COMMITTED,
        CommitStatus.FAILED,
    ]
    assert (tmp_path / "plot.png").read_bytes() == b"png"
    assert not (tmp_path / "plot.svg").exists()
    assert list(tmp_path.iterdir()) == [tmp_path / "plot.png"]


def test_no_overwrite_commit_falls_back_when_hardlink_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FAT/exFAT/SMB 等不支持硬链接的卷仍能发布新文件（P1-01）。"""

    target = tmp_path / "plot.png"
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"exported")

    def unsupported(_source: Path, _target: Path) -> None:
        raise OSError("Operation not supported")

    monkeypatch.setattr("src.ui.export.file_commit.os.link", unsupported)
    prepared = PreparedFile(
        OutputFormat.PNG, target, temp, lambda _path: None, overwrite_existing=False
    )

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.COMMITTED
    assert target.read_bytes() == b"exported"
    assert not temp.exists()


def test_hardlink_fallback_removes_partial_target_on_copy_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """硬链接回退复制中途失败时，不留下截断的目标文件。"""

    target = tmp_path / "plot.png"
    temp = create_temp_file(target)
    write_temp_bytes(temp, b"exported")

    def unsupported(_source: Path, _target: Path) -> None:
        raise OSError("Operation not supported")

    def fail_copy(*_args, **_kwargs) -> None:
        raise OSError("No space left on device")

    monkeypatch.setattr("src.ui.export.file_commit.os.link", unsupported)
    monkeypatch.setattr("src.ui.export.file_commit.shutil.copyfileobj", fail_copy)
    prepared = PreparedFile(
        OutputFormat.PNG, target, temp, lambda _path: None, overwrite_existing=False
    )

    result = commit_prepared(prepared)

    assert result.status is CommitStatus.FAILED
    assert not target.exists()
    assert not temp.exists()


def test_temp_file_outside_target_directory_is_rejected(tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    temp = create_temp_file(other / "temp.bin")
    write_temp_bytes(temp, b"data")
    target = tmp_path / "plot.png"

    result = commit_prepared(
        PreparedFile(OutputFormat.PNG, target, temp, lambda _path: None)
    )

    assert result.status is CommitStatus.FAILED
    assert not target.exists()
    assert not temp.exists()
