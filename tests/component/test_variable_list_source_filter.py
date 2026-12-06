"""来源筛选列表层回归：隐藏维度不得清空结果（批量操作 → 勾回单值）。"""

import pytest
from PySide6.QtCore import Qt

from src.ui.variable_list import MyTableWidget
from src.ui.widgets.source_filter_popup import SourceFilterState, source_counts

NAMES = ["ch_a", "ch_b", "ch_c", "ch_d"]
UNITS = {name: "" for name in NAMES}
INDEX = {
    "ch_a": {"device": "DevA"},
    "ch_b": {"device": "DevA"},
    "ch_c": {"device": "DevB"},
    "ch_d": {"device": ""},
}


@pytest.mark.parametrize("batch", ["select_none", "invert"])
def test_batch_then_single_device_keeps_expected_rows(qapp, batch):
    table = MyTableWidget(None)
    table.populate(
        NAMES, UNITS, {name: -2 for name in NAMES}, source_index=INDEX
    )
    state = SourceFilterState()
    getattr(state, batch)(source_counts(INDEX))
    state.toggle_value("device", "DevA", True)

    table.hide_non_matching([], [], UNITS, source_filter=state.allows)

    visible = [
        table.item(row, 0).data(Qt.ItemDataRole.UserRole + 1)
        for row in range(table.rowCount())
        if not table.isRowHidden(row)
    ]
    assert set(visible) == {"ch_a", "ch_b"}
