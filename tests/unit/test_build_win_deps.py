"""scripts/build_win.py 传递依赖扫描防护单测（B-8 / R8F-P2-37）。"""

from __future__ import annotations

import importlib.metadata
import importlib.util
from pathlib import Path


def _load_build_win():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "build_win.py"
    spec = importlib.util.spec_from_file_location("build_win_under_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_discover_asammdf_deps_handles_none_requires(monkeypatch):
    build_win = _load_build_win()
    monkeypatch.setattr(importlib.metadata, "requires", lambda _name: None)

    include_packages, include_modules, hidden_excludes = (
        build_win.discover_asammdf_deps()
    )
    assert include_packages == []
    assert include_modules == []
    assert hidden_excludes == set()


def test_discover_asammdf_deps_returns_3_tuple_when_package_missing(monkeypatch):
    build_win = _load_build_win()

    def missing(_name):
        raise importlib.metadata.PackageNotFoundError("asammdf")

    monkeypatch.setattr(importlib.metadata, "requires", missing)

    include_packages, include_modules, hidden_excludes = (
        build_win.discover_asammdf_deps()
    )
    assert include_packages == []
    assert include_modules == []
    assert hidden_excludes == set()
