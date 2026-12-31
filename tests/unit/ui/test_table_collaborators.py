"""R-17④：TableContextActions / TableFrozenController / TableTabController 契约守卫。

覆盖：weakref 生命周期、logger 单例复用、rows_to_tsv_lines 一致性、
XYScatterPlotDialog 与 tab 模式顶层符号的同对象 re-export、@staticmethod 薄转发，
以及启动惰性导入红线（三个协作模块只能由 src.ui.table_dialog 顶层拉入）。
"""

from __future__ import annotations

import gc
import inspect
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ui.table_context_actions import TableContextActions
from src.ui.table_frozen_controller import TableFrozenController
from src.ui.table_tab_controller import TableTabController

ROOT = Path(__file__).resolve().parents[3]


class _Host:
    """weakref 生命周期探针宿主：无需真实对话框。"""


def test_weakref_lifecycle_raises_after_host_collected():
    host = _Host()
    actions = TableContextActions(host)
    frozen = TableFrozenController(host)
    tabs = TableTabController(host)
    assert actions.dlg is host
    assert frozen.dlg is host
    assert tabs.dlg is host

    del host
    gc.collect()

    with pytest.raises(RuntimeError):
        actions.dlg
    with pytest.raises(RuntimeError):
        frozen.dlg
    with pytest.raises(RuntimeError):
        tabs.dlg


def test_loggers_share_table_dialog_singleton():
    import src.ui.table_context_actions as ctx_mod
    import src.ui.table_frozen_controller as frz_mod
    import src.ui.table_tab_controller as tab_mod

    expected = logging.getLogger("ui.table_dialog")
    assert ctx_mod.logger is expected
    assert frz_mod.logger is expected
    assert tab_mod.logger is expected


def test_rows_to_tsv_lines_delegate_matches():
    from src.ui.table_dialog import DataTableDialog

    df = pd.DataFrame({"a": [1.5, np.nan], "b": [np.nan, 2.0]})
    assert (
        DataTableDialog._rows_to_tsv_lines(df)
        == TableContextActions.rows_to_tsv_lines(df)
        == ["1.5\t", "\t2.0"]
    )


def test_tab_controller_top_level_symbols_reexported():
    """R-17④（第 2 批）：迁出的顶层符号在 table_dialog 必须是同对象 re-export。"""
    import src.ui.table_dialog as dlg_mod
    import src.ui.table_tab_controller as tab_mod

    for name in (
        "_GroupTabState",
        "_EMPTY_TIME",
        "_BULK_ADD_MAX_COLS",
        "_BULK_ADD_PROGRESS_COLS",
        "_BULK_ADD_MAX_EST_MB",
        "_nearest_time_row",
        "_state_time_array",
    ):
        assert getattr(dlg_mod, name) is getattr(tab_mod, name), name


def test_tab_controller_static_forwards_are_staticmethods():
    """类直接调用兼容：4 个 @staticmethod 薄转发必须仍是 staticmethod。"""
    from src.ui.table_dialog import DataTableDialog

    for name in ("_loader_identity", "_align_len", "_row_header_width", "_fmt_mem"):
        assert isinstance(
            inspect.getattr_static(DataTableDialog, name), staticmethod
        ), f"{name} 必须是 @staticmethod 薄转发"

    assert DataTableDialog._fmt_mem(1500.0) == TableTabController.fmt_mem(1500.0)
    assert DataTableDialog._loader_identity(None) is None


def test_xy_scatter_dialog_reexport_is_same_object():
    import src.ui.table_context_actions as ctx_mod
    import src.ui.table_dialog as dlg_mod

    assert dlg_mod.XYScatterPlotDialog is ctx_mod.XYScatterPlotDialog


@pytest.mark.parametrize(
    "module",
    ["src.ui.main_window", "src.ui.table_selection_analysis"],
)
def test_collaborators_not_imported_eagerly(module):
    """惰性导入红线：这两个模块不得提前拉入 table_dialog 及其协作类。"""
    code = (
        "import sys, importlib;"
        f"importlib.import_module({module!r});"
        "bad = [n for n in ("
        "'src.ui.table_dialog',"
        "'src.ui.table_context_actions',"
        "'src.ui.table_frozen_controller',"
        "'src.ui.table_tab_controller'"
        ") if n in sys.modules];"
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
