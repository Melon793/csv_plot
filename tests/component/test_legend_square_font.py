"""图例色块字体钉死（Windows）的结构测试。

口径：■/□ 是富文本字符；Windows 钉 Segoe UI Symbol 后由 6x6 提升到
约 9x9 逻辑 px，其它平台保持原 HTML 字节不变。导出链路的往返断言在
test_export_snapshot_service.py（toHtml → _physical_html → charFormat）。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.core.data_types import CurveInfo
from src.ui.widgets import multi_curve_manager as mcm
from src.ui.widgets.multi_curve_manager import MultiCurveManager


class _FakePW:
    """仅供 _build_legend_html 读取的最小伪 plot（curves + units）。"""


def _manager(*, visible: bool, hidden: bool) -> MultiCurveManager:
    pw = _FakePW()
    pw.units = {"var A": "rpm", "var B": ""}
    pw.curves = {}
    if visible:
        pw.curves["var A"] = CurveInfo(
            var_name="var A",
            curve=None,
            x_data=np.arange(3.0),
            y_data=np.arange(3.0),
            color="red",
            visible=True,
        )
    if hidden:
        pw.curves["var B"] = CurveInfo(
            var_name="var B",
            curve=None,
            x_data=np.arange(3.0),
            y_data=np.arange(3.0),
            color="blue",
            visible=False,
        )
    return MultiCurveManager(SimpleNamespace(pw=pw))


def test_square_font_css_exact_literals() -> None:
    """Windows 字面量必须逐字符锁定（双引号 + 结尾空格），macOS 为空串。"""
    assert (
        mcm._legend_square_font_css("win32")
        == 'font-family:"Segoe UI Symbol"; '
    )
    assert mcm._legend_square_font_css("darwin") == ""
    assert mcm._legend_square_font_css("linux") == ""


def test_build_legend_html_pins_square_font(monkeypatch) -> None:
    monkeypatch.setattr(
        mcm, "_LEGEND_SQUARE_FONT_CSS", mcm._legend_square_font_css("win32")
    )
    html = _manager(visible=True, hidden=True)._build_legend_html()

    assert html.count('font-family:"Segoe UI Symbol"; ') == 2
    assert (
        '<span style=\'font-family:"Segoe UI Symbol"; '
        "font-weight: bold;'>■</span>"
    ) in html
    assert (
        '<span style=\'font-family:"Segoe UI Symbol"; '
        "color: blue; opacity: 0.5;'>□</span>"
    ) in html


def test_build_legend_html_unchanged_without_pin(monkeypatch) -> None:
    """空常量分支必须与改动前逐字节一致（锁住 macOS 输出）。"""
    monkeypatch.setattr(mcm, "_LEGEND_SQUARE_FONT_CSS", "")
    html = _manager(visible=True, hidden=True)._build_legend_html()

    assert "<span style='font-weight: bold;'>■</span>" in html
    assert "<span style='color: blue; opacity: 0.5;'>□</span>" in html
