"""`scripts/check_build_xref.py` 单元测试（全合成包与 report.xml）。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_build_xref.py"


def _make_synthetic_pkg(tmp_path: Path) -> Path:
    pkg = tmp_path / "fakepkg"
    (pkg / "gui").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "core_mod.py").write_text("import getpass\n", encoding="utf-8")
    (pkg / "gui" / "viewer.py").write_text("import natsort\n", encoding="utf-8")
    return tmp_path


def _write_report(path: Path, modules: list[str]) -> Path:
    body = "\n".join(f'  <module name="{m}" />' for m in modules)
    path.write_text(f"<nuitka-compilation-report>\n{body}\n</nuitka-compilation-report>\n", encoding="utf-8")
    return path


def _run_xref(pkg_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{existing}" if existing else str(pkg_root)
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--package", "fakepkg", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_core_missing_fails(tmp_path: Path):
    pkg_root = _make_synthetic_pkg(tmp_path)
    report = _write_report(tmp_path / "report.xml", ["os"])
    res = _run_xref(pkg_root, "--report", str(report))
    assert res.returncode == 1
    assert "getpass" in res.stdout


def test_gui_only_missing_passes_by_default(tmp_path: Path):
    pkg_root = _make_synthetic_pkg(tmp_path)
    report = _write_report(tmp_path / "report.xml", ["getpass"])
    res = _run_xref(pkg_root, "--report", str(report))
    assert res.returncode == 0
    assert "natsort" in res.stdout


def test_include_optional_fails_on_gui_missing(tmp_path: Path):
    pkg_root = _make_synthetic_pkg(tmp_path)
    report = _write_report(tmp_path / "report.xml", ["getpass"])
    res = _run_xref(pkg_root, "--report", str(report), "--include-optional")
    assert res.returncode == 1
    assert "natsort" in res.stdout


def test_all_covered_passes(tmp_path: Path):
    pkg_root = _make_synthetic_pkg(tmp_path)
    report = _write_report(tmp_path / "report.xml", ["getpass", "natsort"])
    res = _run_xref(pkg_root, "--report", str(report), "--include-optional")
    assert res.returncode == 0


def test_imports_only_lists_external_modules(tmp_path: Path):
    pkg_root = _make_synthetic_pkg(tmp_path)
    res = _run_xref(pkg_root, "--imports-only")
    assert res.returncode == 0
    assert "getpass" in res.stdout
    assert "natsort" in res.stdout
