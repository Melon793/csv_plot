"""三处有效性色块入口同色契约测试（R-1）。"""

from __future__ import annotations

import pytest

from src.data.var_info import CONST, INVALID, UNKNOWN, VALID
from src.ui.dialogs import variable_info_dialog
from src.ui.validity_visual import validity_color
from src.ui.variable_list import NoHoverDelegate
from src.ui.widgets.variable_search_bar import _CandidateItemDelegate


def _rgb(color):
    return None if color is None else (color.red(), color.green(), color.blue())


@pytest.mark.parametrize("validity", [VALID, CONST, INVALID, UNKNOWN, None, 99])
def test_all_validity_color_entries_match(validity):
    expected = _rgb(validity_color(validity))
    assert _rgb(NoHoverDelegate._get_validity_color(validity)) == expected
    assert _rgb(_CandidateItemDelegate._get_validity_color(validity)) == expected
    assert _rgb(variable_info_dialog._validity_color(validity)) == expected
