"""R-16④：从 `main_window.py` 搬出的 4 个控件的独立守卫。

搬出后它们必须能脱离主窗口独立构造（零项目内部依赖），所以这里全部用
「裸构造」验证，不再借宿主窗口。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QWidget

from src.core.config import VAR_PANE_RAIL_WIDTH
from src.ui import theme
from src.ui.widgets.status_bar_widgets import ElideStatusBar, StatusSegment
from src.ui.widgets.var_pane_chips import FunnelChip, VarCollapseChip


def test_elide_status_bar_never_pushes_window_minimum_width(qapp):
    """状态栏不参与窗口最小宽度：再长的段文案也不许顶宽窗口。"""
    bar = ElideStatusBar()
    bar.addWidget(QLabel("超长文案" * 200))
    assert bar.minimumSizeHint().width() == 0


def test_status_segment_only_left_click_emits_and_tip_is_applied(qapp):
    seg = StatusSegment("csv 文件", tip="点击查看文件信息")
    assert seg.toolTip() == "点击查看文件信息"
    hits: list[int] = []
    seg.clicked.connect(lambda: hits.append(1))

    QTest.mouseClick(seg, Qt.MouseButton.LeftButton)
    assert hits == [1], "左键必须触发 clicked"

    QTest.mouseClick(seg, Qt.MouseButton.RightButton)
    assert hits == [1], "右键不得触发 clicked"

    plain = StatusSegment("无提示")
    assert plain.toolTip() == "", "不传 tip 时不该凭空造 tooltip"


class _CollapseHost(QWidget):
    """提供 `_var_pane_collapsed` 的最小宿主（真窗口的同名状态字段）。"""

    def __init__(self, collapsed: bool):
        super().__init__()
        self._var_pane_collapsed = collapsed


def test_var_collapse_chip_is_rail_width_and_glyph_follows_state(qapp):
    # 宿主必须是活引用：临时 QWidget 被回收会连带 deleteLater 掉子控件
    expanded_host = _CollapseHost(False)
    collapsed_host = _CollapseHost(True)
    chip = VarCollapseChip(expanded_host)
    collapsed = VarCollapseChip(collapsed_host)

    assert chip.width() == VAR_PANE_RAIL_WIDTH
    assert chip._glyph_color() == QColor(theme.TEXT_PRIMARY), "展开态＝正文黑"
    assert collapsed._glyph_color() == QColor(theme.ACCENT), "折叠态＝品牌蓝"

    chip.setEnabled(False)
    assert chip._glyph_color() == QColor(theme.TEXT_MUTED), "禁用态＝muted"


def test_funnel_chip_set_active_is_idempotent(qapp):
    chip = FunnelChip()
    assert chip.is_active() is False
    chip.set_active(True)
    chip.set_active(True)
    assert chip.is_active() is True
    chip.set_active(False)
    chip.set_active(False)
    assert chip.is_active() is False
