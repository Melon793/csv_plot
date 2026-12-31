"""R-17④（第 1 批）：TableContextActions / TableFrozenController 契约守卫。

覆盖：weakref 生命周期、logger 单例复用、rows_to_tsv_lines 一致性、
XYScatterPlotDialog re-export 同对象，以及启动惰性导入红线（两个协作模块
只能由 src.ui.table_dialog 顶层拉入）。
"""

from __future__ import annotations

import gc
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ui.table_context_actions import TableContextActions
from src.ui.table_frozen_controller import TableFrozenController

ROOT = Path(__file__).resolve().parents[3]


class _Host:
    """weakref 生命周期探针宿主：无需真实对话框。"""


def test_weakref_lifecycle_raises_after_host_collected():
    host = _Host()
    actions = TableContextActions(host)
    frozen = TableFrozenController(host)
    assert actions.dlg is host
    assert frozen.dlg is host

    del host
    gc.collect()

    with pytest.raises(RuntimeError):
        actions.dlg
    with pytest.raises(RuntimeError):
        frozen.dlg


def test_loggers_share_table_dialog_singleton():
    import src.ui.table_context_actions as ctx_mod
    import src.ui.table_frozen_controller as frz_mod

    expected = logging.getLogger("ui.table_dialog")
    assert ctx_mod.logger is expected
    assert frz_mod.logger is expected


def test_rows_to_tsv_lines_delegate_matches():
    from src.ui.table_dialog import DataTableDialog

    df = pd.DataFrame({"a": [1.5, np.nan], "b": [np.nan, 2.0]})
    assert (
        DataTableDialog._rows_to_tsv_lines(df)
        == TableContextActions.rows_to_tsv_lines(df)
        == ["1.5\t", "\t2.0"]
    )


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
        "'src.ui.table_frozen_controller'"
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
