"""`create_loader` 统一路由工厂单元测试。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.settings import AppSettings
from src.data.colbin_converter import ColbinConversionError
from src.data.colbin_lazy_loader import ColbinLazyLoader
from src.data.loader import FastDataLoader
from src.data.loader_factory import create_loader
from src.data.temp_cache_dir import TempCacheDir


def _write_csv(path: Path, rows: int = 200) -> Path:
    lines = ["time,speed,mode", "s,km/h,-"]
    for i in range(rows):
        mode = "IDLE" if i % 3 == 0 else ("RUN" if i % 3 == 1 else "FAULT")
        lines.append(f"{i * 0.1:.1f},{i * 0.5:.2f},{mode}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_large_csv(path: Path, target_bytes: int = 2 * 1024 * 1024 + 128 * 1024) -> Path:
    header = "time,speed,mode\ns,km/h,-\n"
    sample = "0.100,123.456,RUNNING\n"
    repeats = (target_bytes - len(header)) // len(sample) + 1
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(header)
        chunk = sample * 500
        remaining = repeats
        while remaining >= 500:
            fh.write(chunk)
            remaining -= 500
        if remaining > 0:
            fh.write(sample * remaining)
    assert path.stat().st_size >= 2 * 1024 * 1024
    return path


@pytest.fixture()
def lazy_env(tmp_path, monkeypatch):
    base = tmp_path / "lazy_tmp"
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(TempCacheDir, "base_dir", staticmethod(lambda: base))

    settings = AppSettings()
    old_enabled = settings.is_lazy_csv_enabled()
    old_min_mb = settings.get_lazy_csv_min_mb()
    settings.set_lazy_csv_enabled(True)
    settings.set_lazy_csv_min_mb(2)
    try:
        yield base, settings
    finally:
        settings.set_lazy_csv_enabled(old_enabled)
        settings.set_lazy_csv_min_mb(old_min_mb)


class TestLoaderFactory:
    def test_small_csv_routes_to_fast_loader(self, tmp_path, lazy_env):
        base, _ = lazy_env
        csv_path = _write_csv(tmp_path / "small.csv", rows=50)

        loader = create_loader(str(csv_path), allow_lazy_convert=True)
        assert isinstance(loader, FastDataLoader)
        assert loader.df is not None
        assert list(base.iterdir()) == []

    def test_large_csv_async_routes_to_colbin_and_cleans_up(self, tmp_path, lazy_env):
        base, _ = lazy_env
        csv_path = _write_large_csv(tmp_path / "large.csv")

        loader = create_loader(str(csv_path), allow_lazy_convert=True)
        try:
            assert isinstance(loader, ColbinLazyLoader)
            assert loader.df is None
            assert len(list(base.iterdir())) == 1
        finally:
            loader.close()
        assert list(base.iterdir()) == []

    def test_sync_entry_never_converts_large_csv(self, tmp_path, lazy_env):
        base, _ = lazy_env
        csv_path = _write_large_csv(tmp_path / "large_sync.csv")

        loader = create_loader(str(csv_path), allow_lazy_convert=False)
        assert isinstance(loader, FastDataLoader)
        assert loader.df is not None
        assert list(base.iterdir()) == []

    def test_switch_off_routes_to_fast_loader(self, tmp_path, lazy_env):
        base, settings = lazy_env
        settings.set_lazy_csv_enabled(False)
        csv_path = _write_large_csv(tmp_path / "large_disabled.csv")

        loader = create_loader(str(csv_path), allow_lazy_convert=True)
        assert isinstance(loader, FastDataLoader)
        assert list(base.iterdir()) == []

    def test_excel_never_converts(self, tmp_path, lazy_env):
        base, _ = lazy_env
        xlsx = tmp_path / "demo.xlsx"
        xlsx.write_bytes(b"placeholder")
        calls = []

        class _FakeExcel:
            def __init__(self, path, **kwargs):
                calls.append((path, kwargs))
                self.path = path

        loader = create_loader(
            str(xlsx),
            is_excel=True,
            sheet_name="Sheet1",
            allow_lazy_convert=True,
            excel_loader_cls=_FakeExcel,
        )
        assert isinstance(loader, _FakeExcel)
        assert len(calls) == 1
        assert list(base.iterdir()) == []

    def test_d10_fallback_cleans_dir_and_attaches_reason(
        self, tmp_path, lazy_env, monkeypatch
    ):
        base, _ = lazy_env
        csv_path = _write_large_csv(tmp_path / "large_fail.csv")

        def _boom(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr("src.data.colbin_converter.convert_csv_to_colbin", _boom)

        loader = create_loader(str(csv_path), allow_lazy_convert=True)
        assert isinstance(loader, FastDataLoader)
        reason = getattr(loader, "_lazy_fallback_reason", "")
        assert "OSError" in reason
        assert "disk full" in reason
        assert list(base.iterdir()) == []

    def test_d10_fallback_handles_conversion_error(
        self, tmp_path, lazy_env, monkeypatch
    ):
        base, _ = lazy_env
        csv_path = _write_large_csv(tmp_path / "large_conv_err.csv")

        def _boom(*args, **kwargs):
            raise ColbinConversionError("bad header")

        monkeypatch.setattr("src.data.colbin_converter.convert_csv_to_colbin", _boom)

        loader = create_loader(str(csv_path), allow_lazy_convert=True)
        assert isinstance(loader, FastDataLoader)
        reason = getattr(loader, "_lazy_fallback_reason", "")
        assert "ColbinConversionError" in reason
        assert "bad header" in reason
        assert list(base.iterdir()) == []

    def test_passthrough_mdf_and_blf_stubs(self, tmp_path):
        mdf = tmp_path / "sample.mf4"
        mdf.write_bytes(b"")
        blf = tmp_path / "sample.blf"
        blf.write_bytes(b"")

        mdf_calls = []
        blf_calls = []

        class _FakeMdf:
            def __init__(self, path, **kwargs):
                mdf_calls.append((path, kwargs))

        class _FakeBlf:
            def __init__(self, path, **kwargs):
                blf_calls.append((path, kwargs))

        m_loader = create_loader(str(mdf), mdf_loader_cls=_FakeMdf)
        b_loader = create_loader(
            str(blf),
            db_paths=["demo.dbc"],
            blf_loader_cls=_FakeBlf,
        )
        assert isinstance(m_loader, _FakeMdf)
        assert isinstance(b_loader, _FakeBlf)
        assert mdf_calls == [(str(mdf), {})]
        assert blf_calls == [(str(blf), {"db_paths": ["demo.dbc"]})]
        assert isinstance(SimpleNamespace(), object)
