"""ColbinLazyLoader 在 UI / Core 层的组件测试（df=None 单表模式 + 枚举阶梯 + 跳转 + reload）。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QMouseEvent

from src.core.config import is_grouped_loader, is_lazy_loader, widget_alive
from src.core.data_types import DRAW_MODE_AUTO, DRAW_MODE_STEP_POST
from src.data.colbin_converter import convert_csv_to_colbin
from src.data.colbin_lazy_loader import ColbinLazyLoader
from src.data.temp_cache_dir import TempCacheDir
from src.ui.cursor_sync_manager import CursorSyncManager
from src.ui.table_dialog import DataTableDialog
from src.ui.variable_list import MyTableWidget
from tests.fixtures.waits import settle


def _make_colbin_loader(tmp_path: Path, monkeypatch, name: str = "demo.csv", *, extra_col: str | None = None):
    base = tmp_path / "lazy_tmp"
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(TempCacheDir, "base_dir", staticmethod(lambda: base))

    header = ["time", "speed", "mode", "const_v", "empty_v"]
    units = ["s", "km/h", "-", "V", "-"]
    if extra_col:
        header.append(extra_col)
        units.append("-")

    lines = [",".join(header), ",".join(units)]
    labels = ["IDLE", "RUN", "FAULT"]
    for i in range(60):
        row = [
            f"{i * 0.1:.1f}",
            f"{10.0 + i * 0.5:.2f}",
            labels[(i // 5) % len(labels)],
            "3.3",
            "",
        ]
        if extra_col:
            row.append(f"{i}")
        lines.append(",".join(row))

    src = tmp_path / name
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp_dir = TempCacheDir.create()
    convert_csv_to_colbin(str(src), temp_dir.path(), desc_rows=0, sep=",", has_unit=True)
    loader = ColbinLazyLoader(str(src), temp_dir)
    return loader, base


@pytest.fixture(autouse=True)
def _close_table_dialog():
    yield
    inst = DataTableDialog._instance
    if inst is not None and widget_alive(inst):
        inst.set_skip_close_confirmation(True)
        inst.close()
    DataTableDialog._instance = None


def test_predicates_and_single_table_dialog_flow(tmp_path, monkeypatch, qtbot, qapp):
    loader_a, base = _make_colbin_loader(tmp_path, monkeypatch, "a.csv", extra_col="only_a")
    loader_b, _ = _make_colbin_loader(tmp_path, monkeypatch, "b.csv")
    try:
        assert loader_a.df is None
        assert is_lazy_loader(loader_a) is True
        assert is_grouped_loader(loader_a) is False

        host = SimpleNamespace(loader=loader_a, units=loader_a.units, data=None)
        dlg = DataTableDialog(parent=None)
        dlg._resolve_loader = lambda: host.loader  # type: ignore[method-assign]

        # 单列拖入
        dlg._handle_dropped_variable("speed")
        assert dlg._tab_mode is False
        assert dlg.has_column("speed")

        # 批量拖入（含枚举列 + 不存在列）
        monkeypatch.setattr(
            "src.ui.table_dialog.QMessageBox.warning", lambda *a, **k: None
        )
        monkeypatch.setattr(
            "src.ui.table_dialog.QMessageBox.information", lambda *a, **k: None
        )
        dlg._handle_dropped_variables(["mode", "only_a", "missing_col"])
        assert dlg._tab_mode is False
        assert dlg.has_column("mode")
        assert dlg.has_column("only_a")
        assert not dlg.has_column("missing_col")

        # 重载切换至缺少 only_a 的 ColbinLazyLoader：保留 speed/mode，剔除 only_a，仍为单表模式
        host.loader = loader_b
        dlg.update_data(loader_b)
        assert dlg._tab_mode is False
        assert dlg.has_column("speed")
        assert dlg.has_column("mode")
        assert not dlg.has_column("only_a")
    finally:
        loader_a.close()
        loader_b.close()
    assert list(base.iterdir()) == []


def test_variable_list_double_click_opens_colbin_series(tmp_path, monkeypatch, qtbot, qapp):
    from PySide6.QtWidgets import QMainWindow

    loader, base = _make_colbin_loader(tmp_path, monkeypatch, "dbl.csv")
    win = QMainWindow()
    win.loader = loader  # type: ignore[attr-defined]
    win.units = loader.units  # type: ignore[attr-defined]
    win.data = None  # type: ignore[attr-defined]
    try:
        vlist = MyTableWidget(win)
        vlist.populate(loader.var_names, loader.units, loader.df_validity, loader=loader)
        win.setCentralWidget(vlist)
        win.resize(400, 300)
        win.show()
        qapp.processEvents()

        # 找到 speed 行并模拟双击
        row = next(
            r for r in range(vlist.rowCount())
            if vlist.item(r, 0).data(Qt.ItemDataRole.UserRole + 1) == "speed"
        )
        rect = vlist.visualItemRect(vlist.item(row, 0))
        pos = rect.center()
        ev = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            QPoint(pos),
            pos,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        vlist.mouseDoubleClickEvent(ev)
        settle()

        assert DataTableDialog._instance is not None
        assert DataTableDialog._instance._tab_mode is False
        assert DataTableDialog._instance.has_column("speed")
    finally:
        win.close()
        loader.close()
    assert list(base.iterdir()) == []


def test_plot_numeric_and_enum_step_post_and_jump(tmp_path, monkeypatch, plot_factory, qapp):
    loader, base = _make_colbin_loader(tmp_path, monkeypatch, "plot.csv")
    try:
        # 构造 df=None 绘图控件并挂接 ColbinLazyLoader
        pw = plot_factory(None)
        pw.plot_context.loader = loader
        pw.resize(800, 600)

        # plot_variable 验证数值列
        assert pw.plot_variable("speed")
        settle()
        assert "speed" in pw.curves
        assert pw.curves["speed"].draw_mode == DRAW_MODE_AUTO

        # add_variable_to_plot 验证 D8 枚举列自动阶梯 + enum_text_maps 文本映射
        assert pw.add_variable_to_plot("mode")
        settle()
        ci_mode = pw.curves["mode"]
        assert ci_mode.draw_mode == DRAW_MODE_STEP_POST
        assert ci_mode.curve.opts["stepMode"] == "right"
        text_map = pw.plot_context._enum_text_maps.get("mode", {})
        assert text_map == {0: "IDLE", 1: "RUN", 2: "FAULT"}

        # jump_to_data_impl 在 df=None 下按单表模式打开并定位
        main_win = pw.window()
        main_win.loader = loader
        main_win.units = loader.units
        main_win.data = None
        pw.jump_to_data_impl(5.0)
        settle()
        dlg = DataTableDialog._instance
        assert dlg is not None
        assert dlg._tab_mode is False
        assert dlg.has_column("speed")
        assert dlg.has_column("mode")
    finally:
        loader.close()
    assert list(base.iterdir()) == []


def test_cursor_sync_is_var_plottable_with_df_none(tmp_path, monkeypatch):
    class _Host:
        def __init__(self, ldr):
            self.loader = ldr

    loader, base = _make_colbin_loader(tmp_path, monkeypatch, "plottable.csv")
    try:
        mw = _Host(loader)
        mgr = CursorSyncManager(mw)
        names = set(loader.var_names)

        assert mgr._is_var_plottable("speed", var_names_set=names, is_lazy=True) is True
        assert mgr._is_var_plottable("mode", var_names_set=names, is_lazy=True) is True
        assert mgr._is_var_plottable("empty_v", var_names_set=names, is_lazy=True) is False
        assert mgr._is_var_plottable("missing", var_names_set=names, is_lazy=True) is False
        assert isinstance(loader.get_var_time_array("speed"), np.ndarray)
    finally:
        loader.close()
    assert list(base.iterdir()) == []
