"""ChromeButton 共享基类（C10a，M2）组件测试。

覆盖：state 映射契约（spy 最终 option，含 mac bevel 门槛位 State_Raised）、
壳像素＝同矩形原生 QPushButton（offscreen 只认 Fusion，计划 v1.1 §2 口径；
mac/vista 原生壳归真机抓屏）、glyph 钩子与禁用色语义、rail » 芯片迁移、
D-g 例外锁（×/＋ 保持 _FlatIconButton 扁平，不迁基类）。
"""

from __future__ import annotations

import sys

import pytest

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QPushButton, QStyle, QStyleFactory

from src.ui import theme
from src.ui.widgets.chrome_button import ChromeButton
from src.ui.widgets.plot_tabs import _CloseTabButton, _FlatIconButton, _NewPageButton
from src.ui.widgets.var_pane_rail import _RailExpandChip

S = QStyle.StateFlag


class _ShellOnly(ChromeButton):
    """只画壳不画 glyph：壳像素对照用。"""

    def _draw_glyph(self, painter, color):
        pass


class _GlyphSpy(ChromeButton):
    """记录 glyph 钩子收到的颜色。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.glyph_colors = []

    def _draw_glyph(self, painter, color):
        self.glyph_colors.append(QColor(color))


@pytest.fixture()
def fusion_style(qapp):
    """offscreen 像素对照只认 Fusion（mac/Win offscreen 默认均 Fusion，实测）。"""
    prev = qapp.style().objectName()
    qapp.setStyle(QStyleFactory.create("Fusion"))
    yield qapp
    qapp.setStyle(QStyleFactory.create(prev or "Fusion"))


def _img_diff(a: QImage, b: QImage, *, channel_tol: int = 0) -> int:
    assert a.size() == b.size()
    if channel_tol <= 0:
        return sum(
            1 for y in range(a.height()) for x in range(a.width())
            if a.pixel(x, y) != b.pixel(x, y)
        )
    diff = 0
    for y in range(a.height()):
        for x in range(a.width()):
            ca = a.pixelColor(x, y)
            cb = b.pixelColor(x, y)
            if (
                abs(ca.red() - cb.red()) > channel_tol
                or abs(ca.green() - cb.green()) > channel_tol
                or abs(ca.blue() - cb.blue()) > channel_tol
                or abs(ca.alpha() - cb.alpha()) > channel_tol
            ):
                diff += 1
    return diff


def _apply_mode(btn, mode):
    if mode in ("down", "checked"):
        btn.setCheckable(True)
    if mode == "hover":
        btn.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
    elif mode == "down":
        btn.setDown(True)
        btn.setChecked(True)
    elif mode == "checked":
        btn.setChecked(True)
    elif mode == "disabled":
        btn.setEnabled(False)


# ---------------------------------------------------------------------------
# state 映射契约（spy 最终 option）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,expect",
    [
        ("rest", {S.State_Enabled, S.State_Raised}),
        ("hover", {S.State_Enabled, S.State_Raised, S.State_MouseOver}),
        ("down", {S.State_Enabled, S.State_Raised, S.State_Sunken, S.State_On}),
        ("checked", {S.State_Enabled, S.State_Raised, S.State_On}),
        ("disabled", {S.State_Raised}),
    ],
)
def test_state_mapping_spy(qapp, mode, expect):
    """initFrom 不含 Sunken/On/Raised，paintEvent 手工补（P-N3 契约）。

    State_Raised 是 QMacStyle bevel 门槛位（qmacstyle_mac.mm:3912），
    不补则 mac 原生壳 rest/hover/disabled 空渲染（real-QPA 探针实测）。
    """
    btn = _ShellOnly()
    btn.setFixedSize(52, 24)
    btn.ensurePolished()
    _apply_mode(btn, mode)
    btn.grab()
    opt = btn._last_paint_option
    assert opt is not None
    bits = (
        S.State_Enabled, S.State_Raised, S.State_MouseOver,
        S.State_Sunken, S.State_On, S.State_HasFocus,
    )
    assert {f for f in bits if opt.state & f} == expect


def test_focus_state_spy(qapp, qtbot):
    btn = _ShellOnly()
    btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    qtbot.addWidget(btn)
    btn.show()
    btn.setFocus()
    QApplication.processEvents()
    btn.grab()
    assert btn._last_paint_option.state & S.State_HasFocus


def test_default_no_focus(qapp):
    """消费方默认 NoFocus：点完焦点留在原交互入口。"""
    assert _ShellOnly().focusPolicy() == Qt.FocusPolicy.NoFocus


# ---------------------------------------------------------------------------
# 壳像素＝同矩形原生 QPushButton（Fusion offscreen）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(24, 24), (24, 32), (52, 24), (52, 32)])  # F1/F2/F3 消费方几何
@pytest.mark.parametrize("mode", ["rest", "hover", "down", "checked", "disabled"])
def test_shell_pixels_match_native_pushbutton(fusion_style, size, mode):
    ref = QPushButton()
    ref.setAutoDefault(False)
    ref.setDefault(False)
    ref.setFixedSize(*size)
    btn = _ShellOnly()
    btn.setFixedSize(*size)
    for b in (ref, btn):
        b.ensurePolished()
        _apply_mode(b, mode)
    assert _img_diff(ref.grab().toImage(), btn.grab().toImage(), channel_tol=2) == 0


def test_rail_chip_shell_is_drawn_not_native(fusion_style, qapp):
    """rail » 芯片壳改为自绘描边壳（2026-12-09）。

    旧断言是「芯片壳与原生 QPushButton 逐像素相同」——自绘壳不再与平台壳
    对照，该断言失去对象，改验「壳由本控件自绘、与平台原生按钮不同」。
    描边壳与顶栏按钮同款的同族性由 test_left_pane_header.py 覆盖。
    """
    from src.ui.widgets.ribbon_button import SoftBarButton

    chip = _RailExpandChip()
    chip.setFixedSize(28, 28)
    chip.ensurePolished()
    assert isinstance(chip, SoftBarButton)
    ref = QPushButton()
    ref.setAutoDefault(False)
    ref.setDefault(False)
    ref.setFixedSize(28, 28)
    ref.ensurePolished()
    assert _img_diff(ref.grab().toImage(), chip.grab().toImage()) != 0


# ---------------------------------------------------------------------------
# glyph 钩子与颜色语义
# ---------------------------------------------------------------------------


def test_glyph_hook_receives_state_colors(qapp):
    btn = _GlyphSpy()
    btn.setFixedSize(24, 24)
    btn.ensurePolished()
    btn.grab()
    assert btn.glyph_colors[-1] == QColor(ChromeButton._COLOR_NORMAL)
    btn.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
    btn.grab()
    assert btn.glyph_colors[-1] == QColor(ChromeButton._COLOR_HOVER)
    btn.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
    btn.setEnabled(False)
    btn.grab()
    assert btn.glyph_colors[-1] == QColor(ChromeButton._COLOR_DISABLED)


def test_rail_chip_glyph_is_accent_content(qapp):
    """D-e：品牌蓝只作内容——glyph 恒 ACCENT（hover 不变色，状态交给壳）。"""
    chip = _RailExpandChip()
    chip.setFixedSize(24, 24)
    chip.ensurePolished()
    assert chip._glyph_color() == QColor(theme.ACCENT)
    chip.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, True)
    assert chip._glyph_color() == QColor(theme.ACCENT)
    chip.setEnabled(False)
    assert chip._glyph_color() == QColor(theme.TEXT_MUTED)
    chip.grab()  # 禁用态绘制不崩
    chip.setEnabled(True)
    chip.grab()


# ---------------------------------------------------------------------------
# D-g 例外锁：×/＋ 保持扁平自绘，不迁基类
# ---------------------------------------------------------------------------


def test_tab_strip_buttons_stay_flat(qapp):
    for cls in (_CloseTabButton, _NewPageButton):
        assert issubclass(cls, _FlatIconButton)
        assert not issubclass(cls, ChromeButton)


# ---------------------------------------------------------------------------
# rail 芯片迁移（C8b 旧 QSS 断言的新语义，计划 §5.1 披露）
# ---------------------------------------------------------------------------


def test_rail_chip_is_chrome_button(qapp):
    """rail » 芯片。

    2026-12-09（左栏工具条改造）：» 与标题行 « 换成同一个描边壳变体
    （« / » 是同一枚折叠按钮的两个态，必须同族），故不再走 ChromeButton
    原生壳：断言类改为 SoftBarButton、尺寸 24×24 → 28×28（rail 同宽），
    平台原生壳的 mac 尺寸档断言随之作废。
    """
    from src.ui.widgets.ribbon_button import SoftBarButton
    from src.ui.widgets.var_pane_rail import VarPaneRail

    rail = VarPaneRail()
    chip = rail.expand_btn
    assert isinstance(chip, SoftBarButton)
    assert not chip.styleSheet(), "芯片不带 QSS"
    assert chip.size() == QSize(28, 28)  # rail 同宽，与右侧顶栏按钮同高
    assert chip.toolTip() == "单击展开变量区 (Ctrl+B)"


@pytest.mark.skipif(
    sys.platform != "darwin",
    reason="WA_MacNormalSize/MiniSize 的互斥清位仅 macOS 生效；Windows 上两位可同时为真",
)
def test_mac_normal_size_attribute_on_consumers(qapp):
    """F4：基类置 WA_MacNormalSize 钉 Large 档壳高（QMacStyle 按 ContentsType
    猜档：CT_ToolButton 恒 Small→壳矮 4 逻辑 px）；四消费方全覆盖。
    F1 默认分支 Mini 优先级高于 Normal（探针 Normal+Mini==Mini-only），不误伤。
    """
    from src.ui.widgets.plot_tabs import _PageDirectoryButton, _ShelfCapsuleButton

    # 2026-12-09（左栏工具条改造）：rail » 芯片改为自绘描边壳，不再走平台
    # 原生壳，故不参与 mac 尺寸档（WA_MacNormalSize / WA_MacMiniSize）判定；
    # 其尺寸由 rail 同宽 28×28 决定。其余消费方断言不变。
    for w in (_PageDirectoryButton(), _ShelfCapsuleButton()):
        assert w.testAttribute(Qt.WidgetAttribute.WA_MacNormalSize)
        assert not w.testAttribute(Qt.WidgetAttribute.WA_MacMiniSize)
