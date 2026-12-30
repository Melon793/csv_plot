"""公开仓库隐私检查器单元测试（T-P2-6，全部使用合成占位符）。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import check_private_terms as checker

SCRIPT_PATH = Path(checker.__file__).resolve()


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "Demo"], check=True)
    subprocess.run(
        ["git", "-C", str(path), "config", "user.email", "demo@example.invalid"],
        check=True,
    )
    return path


def _commit_file(repo: Path, rel: str, content: str) -> None:
    target = repo / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", rel], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", f"add {rel}"], check=True)


def _run_cli(repo: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--repo", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )


class TestStructuralHits:
    @pytest.mark.parametrize(
        "line",
        [
            r"\\fileserver\team-share\demo.csv",
            "/Users/demo/project/file.csv",
            "file:///{resource_path('icon.ico')}",
            "https://github.com/example/repo",
        ],
    )
    def test_allows_synthetic_placeholders(self, line):
        assert checker.structural_hits(line) == []

    def test_blocks_real_like_patterns(self):
        # 运行期拼接字面量，避免本测试文件自身被结构型扫描误报
        assert checker.structural_hits("\\\\" + "corpbox" + "\\share\\a.csv")
        assert checker.structural_hits("/" + "Users" + "/someone/work/a.py")
        assert checker.structural_hits("file://" + "/var/secret.txt")
        assert checker.structural_hits("C:\\" + "Users" + "\\" + "alice" + "\\doc.csv")


class TestCliModes:
    def test_structural_only_passes_clean_repo_without_terms(self, tmp_path):
        repo = _init_repo(tmp_path / "clean")
        _commit_file(repo, "demo.txt", "hello world\n")
        res = _run_cli(repo, "--tree", "--structural-only")
        assert res.returncode == 0, res.stderr + res.stdout
        assert "structural-only" in res.stdout

    def test_structural_only_fails_on_suspicious_path(self, tmp_path):
        repo = _init_repo(tmp_path / "bad")
        _commit_file(repo, "demo.txt", "/" + "Users" + "/someone/secret.txt\n")
        res = _run_cli(repo, "--tree", "--structural-only")
        assert res.returncode == 1
        assert "本机用户" in res.stdout

    def test_missing_terms_exits_2_without_structural_only(self, tmp_path, monkeypatch):
        repo = _init_repo(tmp_path / "noterms")
        _commit_file(repo, "demo.txt", "hello\n")
        empty_dir = tmp_path / "empty_terms"
        empty_dir.mkdir()
        monkeypatch.delenv(checker.PRIVACY_ENV_VAR, raising=False)
        res = _run_cli(repo, "--tree", "--terms-dir", str(empty_dir))
        assert res.returncode == 2

    def test_terms_dir_detects_and_allowlist_exempts(self, tmp_path):
        repo = _init_repo(tmp_path / "terms")
        _commit_file(repo, "demo.txt", "token=SAMPLE_SECRET_TOKEN\n")
        terms_dir = tmp_path / "privacy"
        terms_dir.mkdir()
        (terms_dir / "private_terms.local.txt").write_text(
            "SAMPLE_SECRET_TOKEN\nOTHER_SYNTHETIC_TERM\n", encoding="utf-8"
        )

        hit = _run_cli(repo, "--tree", "--terms-dir", str(terms_dir))
        assert hit.returncode == 1
        assert "SAMPLE_SECRET_TOKEN" in hit.stdout

        (terms_dir / "private_terms.allow.txt").write_text(
            "SAMPLE_SECRET_TOKEN\n", encoding="utf-8"
        )
        ok = _run_cli(repo, "--tree", "--terms-dir", str(terms_dir))
        assert ok.returncode == 0, ok.stderr + ok.stdout


def test_resolve_terms_dir_finds_main_repo_from_worktree(tmp_path):
    main_repo = _init_repo(tmp_path / "main_repo")
    _commit_file(main_repo, "README.md", "demo\n")
    privacy_dir = main_repo / ".opencode" / "privacy"
    privacy_dir.mkdir(parents=True)
    (privacy_dir / "private_terms.local.txt").write_text(
        "SYNTHETIC_TERM\n", encoding="utf-8"
    )

    wt_dir = tmp_path / "linked_wt"
    subprocess.run(
        ["git", "-C", str(main_repo), "worktree", "add", "-b", "wt-branch", str(wt_dir)],
        check=True,
        capture_output=True,
    )
    resolved = checker.resolve_terms_dir(wt_dir)
    assert resolved == privacy_dir.resolve()
