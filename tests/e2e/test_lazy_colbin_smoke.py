"""端到端烟雾测试：≥2 MB 合成 CSV 异步走 ColbinLazyLoader、D10 回退播报与开关关闭。"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import Qt

from src.core.settings import AppSettings
from src.data.colbin_lazy_loader import ColbinLazyLoader
from src.data.loader import FastDataLoader
from src.data.temp_cache_dir import TempCacheDir
from tests.fixtures.waits import settle


def _write_large_csv(path: Path, *, rows: int = 85_000) -> Path:
    """生成 > 2 MB 合成 CSV（含数值列与 D8 低基数文本枚举列）。"""
    header = "time,speed,mode\ns,km/h,-\n"
    labels = ("IDLE", "RUN_", "STOP")
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(header)
        buf: list[str] = []
        for i in range(rows):
            buf.append(f"{i * 0.01:08.2f},{i * 0.125:010.3f},{labels[(i // 50) % 3]}\n")
            if len(buf) >= 2000:
                fh.writelines(buf)
                buf.clear()
        if buf:
            fh.writelines(buf)
    assert path.stat().st_size >= 2 * 1024 * 1024
    return path


@pytest.fixture()
def lazy_smoke_env(tmp_path, monkeypatch):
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


def _trigger_load(main_window, dialog_stubs, qtbot, qapp, csv_path: Path, *, expected_cls):
    dialog_stubs["open_file"] = (str(csv_path), "CSV/TXT Files (*.csv)")
    qtbot.mouseClick(main_window.load_btn, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(
        lambda: isinstance(main_window.loader, expected_cls)
        and not main_window.load_state.is_loading_new_data,
        timeout=30000,
    )
    # 触发 _post_load_actions 的 singleShot(0)
    qapp.processEvents()
    settle()


def test_async_large_csv_loads_colbin_plots_reloads_and_cleans_up(
    main_window, dialog_stubs, qtbot, qapp, tmp_path, lazy_smoke_env
):
    base, _ = lazy_smoke_env
    csv_path = _write_large_csv(tmp_path / "smoke_large.csv")

    _trigger_load(
        main_window, dialog_stubs, qtbot, qapp, csv_path, expected_cls=ColbinLazyLoader
    )
    assert isinstance(main_window.loader, ColbinLazyLoader)
    assert main_window.data is None
    assert not dialog_stubs["critical"]
    assert len(list(base.iterdir())) == 1

    # 绘图（数值 + D8 枚举）
    pw = main_window.plot_widgets[0].plot_widget
    assert pw.plot_variable("speed")
    assert pw.add_variable_to_plot("mode")
    settle()
    assert {"speed", "mode"} <= set(pw.curves.keys())

    # 重载后曲线仍在，旧临时目录已释放，仅留新目录
    main_window.file_loader_manager.reload_data()
    qtbot.waitUntil(
        lambda: isinstance(main_window.loader, ColbinLazyLoader)
        and not main_window.load_state.is_loading_new_data,
        timeout=30000,
    )
    qapp.processEvents()
    settle()
    assert {"speed", "mode"} <= set(pw.curves.keys())
    assert len(list(base.iterdir())) == 1

    # 显式关闭当前 loader 后临时目录零残留
    main_window.loader.close()
    assert list(base.iterdir()) == []


def test_d10_fallback_broadcasts_without_modal_dialog(
    main_window, dialog_stubs, qtbot, qapp, tmp_path, lazy_smoke_env, monkeypatch
):
    base, _ = lazy_smoke_env
    csv_path = _write_large_csv(tmp_path / "smoke_fallback.csv")

    broadcasts: list[tuple[str, str]] = []
    orig_broadcast = main_window._broadcast

    def _capture(msg: str, level: str = "info"):
        broadcasts.append((msg, level))
        return orig_broadcast(msg, level=level)

    monkeypatch.setattr(main_window, "_broadcast", _capture)

    def _boom(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr("src.data.colbin_converter.convert_csv_to_colbin", _boom)

    _trigger_load(
        main_window, dialog_stubs, qtbot, qapp, csv_path, expected_cls=FastDataLoader
    )
    assert isinstance(main_window.loader, FastDataLoader)
    assert not dialog_stubs["critical"]
    assert not dialog_stubs["warning"]
    assert any("临时文件转换失败，本次已按内存模式加载" in msg for msg, _ in broadcasts), (
        f"未播报 D10 回退提示，实际播报: {broadcasts}"
    )
    assert list(base.iterdir()) == []


def test_switch_off_loads_large_csv_in_memory(
    main_window, dialog_stubs, qtbot, qapp, tmp_path, lazy_smoke_env
):
    base, settings = lazy_smoke_env
    settings.set_lazy_csv_enabled(False)
    csv_path = _write_large_csv(tmp_path / "smoke_disabled.csv")

    _trigger_load(
        main_window, dialog_stubs, qtbot, qapp, csv_path, expected_cls=FastDataLoader
    )
    assert isinstance(main_window.loader, FastDataLoader)
    assert not dialog_stubs["critical"]
    assert list(base.iterdir()) == []
