"""透明滚动区 helper：去 QSS 透底、防 setWidget 重置与浅色 palette 锁定。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QFrame,
    QLabel,
    QLineEdit,
    QProxyStyle,
    QScrollArea,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from src.ui import theme
from src.ui.widgets.status_drawer import _BodyScroll


class _ScrollbarOverrideStyle(QProxyStyle):
    """测试专用代理样式：精确模拟 Overlay (transient=1) / Always-Show 滚动条。"""

    def __init__(self, *, transient: bool, extent: int = 16):
        super().__init__()
        self._transient = int(transient)
        self._extent = extent

    def styleHint(self, hint, option=None, widget=None, returnData=None):  # noqa: N802, N803
        if hint == QStyle.StyleHint.SH_ScrollBar_Transient:
            return self._transient
        return super().styleHint(hint, option, widget, returnData)

    def pixelMetric(self, metric, option=None, widget=None):  # noqa: N802
        if metric == QStyle.PixelMetric.PM_ScrollBarExtent:
            return self._extent
        return super().pixelMetric(metric, option, widget)


def _dark_palette() -> QPalette:
    pal = QPalette()
    dark = QColor("#1E1E1E")
    white = QColor("#FFFFFF")
    pal.setColor(QPalette.ColorRole.Base, dark)
    pal.setColor(QPalette.ColorRole.Window, dark)
    pal.setColor(QPalette.ColorRole.Text, white)
    pal.setColor(QPalette.ColorRole.WindowText, white)
    return pal


def _tall_widget(margins: tuple[int, int, int, int], *, rows: int = 20) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(*margins)
    lay.setSpacing(2)
    for i in range(rows):
        lay.addWidget(QLabel(f"Row {i}"))
    return w


def test_transparent_scroll_style_removed():
    """旧 QSS 辅助已移除，防止 QScrollArea > QWidget > QWidget 误伤滚动条。"""
    assert not hasattr(theme, "transparent_scroll_style")


def test_set_transparent_scroll_widget_clears_all_autofill(qapp):
    scroll = QScrollArea()
    content = QWidget()
    theme.set_transparent_scroll_widget(scroll, content)

    assert scroll.frameShape() == QFrame.Shape.NoFrame
    assert scroll.styleSheet() == ""
    assert scroll.autoFillBackground() is False
    assert scroll.viewport().autoFillBackground() is False
    assert content.autoFillBackground() is False


def test_light_surface_false_preserves_system_palette(qapp):
    scroll = QScrollArea()
    dark_pal = _dark_palette()
    scroll.setPalette(dark_pal)
    scroll.viewport().setPalette(dark_pal)
    scroll.verticalScrollBar().setPalette(dark_pal)
    scroll.horizontalScrollBar().setPalette(dark_pal)

    content = QWidget()
    theme.set_transparent_scroll_widget(scroll, content, light_surface=False)

    assert scroll.palette().color(QPalette.ColorRole.Base) == QColor("#1E1E1E")
    assert scroll.viewport().palette().color(QPalette.ColorRole.Base) == QColor("#1E1E1E")
    assert scroll.verticalScrollBar().palette().color(QPalette.ColorRole.Base) == QColor("#1E1E1E")


def test_light_surface_true_pins_base_and_window_to_bg(qapp):
    scroll = QScrollArea()
    dark_pal = _dark_palette()
    scroll.setPalette(dark_pal)
    scroll.viewport().setPalette(dark_pal)
    scroll.verticalScrollBar().setPalette(dark_pal)
    scroll.horizontalScrollBar().setPalette(dark_pal)

    content = QWidget()
    theme.set_transparent_scroll_widget(scroll, content, light_surface=True)

    expected = QColor(theme.BG)
    for target in (
        scroll,
        scroll.viewport(),
        scroll.verticalScrollBar(),
        scroll.horizontalScrollBar(),
    ):
        assert target.palette().color(QPalette.ColorRole.Base) == expected
        assert target.palette().color(QPalette.ColorRole.Window) == expected


def test_light_surface_true_pins_foreground_for_child_controls_under_dark_palette(
    qapp, monkeypatch
):
    """深色 palette 下成对钉浅底与前景色，防止白底浮层内子控件变白底白字。"""
    orig_pal = QPalette(qapp.palette())
    try:
        qapp.setPalette(_dark_palette())
        scroll = QScrollArea()
        content = QWidget()
        lay = QVBoxLayout(content)
        label = QLabel("标签")
        edit = QLineEdit("内容")
        lay.addWidget(label)
        lay.addWidget(edit)
        theme.set_transparent_scroll_widget(scroll, content, light_surface=True)
        scroll.show()
        qapp.processEvents()

        bg = QColor(theme.BG)
        ink = QColor(theme.TEXT_PRIMARY)
        muted = QColor(theme.TEXT_MUTED)
        for child in (label, edit):
            pal = child.palette()
            assert pal.color(QPalette.ColorRole.Base) == bg
            assert pal.color(QPalette.ColorRole.Window) == bg
            for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
                assert pal.color(group, QPalette.ColorRole.Text) == ink
                assert pal.color(group, QPalette.ColorRole.WindowText) == ink
            assert pal.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text) == muted
            assert (
                pal.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText)
                == muted
            )
            assert pal.color(QPalette.ColorRole.PlaceholderText) == muted
        scroll.close()
    finally:
        qapp.setPalette(orig_pal)


def test_body_scroll_replace_widget_preserves_original_margins_without_doubling(qapp):
    """溢出态二次 setWidget() 不得用旧 widget 边距覆写新 widget 或让右边距翻倍。"""
    scroll = _BodyScroll()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    proxy = _ScrollbarOverrideStyle(transient=True, extent=16)
    scroll.setStyle(proxy)
    scroll.resize(240, 100)
    try:
        w1 = _tall_widget((0, 0, 0, 0))
        scroll.setWidget(w1)
        scroll.show()
        qapp.processEvents()
        assert scroll.verticalScrollBar().maximum() > 0
        assert w1.layout().contentsMargins().right() == 16

        w2 = _tall_widget((8, 4, 8, 4))
        scroll.setWidget(w2)
        qapp.processEvents()
        assert scroll.verticalScrollBar().maximum() > 0
        m = w2.layout().contentsMargins()
        assert (m.left(), m.top(), m.right(), m.bottom()) == (8, 4, 8 + 16, 4)
        assert w2.autoFillBackground() is False
    finally:
        scroll.close()
        scroll.setStyle(None)


def test_body_scroll_transient_style_reserves_scrollbar_extent(qapp):
    """SH_ScrollBar_Transient=1 时：溢出预留 extent，非溢出恢复 0。"""
    scroll = _BodyScroll()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    proxy = _ScrollbarOverrideStyle(transient=True, extent=16)
    scroll.setStyle(proxy)
    try:
        w = _tall_widget((0, 0, 0, 0), rows=20)
        scroll.setWidget(w)
        scroll.resize(240, 100)
        scroll.show()
        qapp.processEvents()
        assert scroll.verticalScrollBar().maximum() > 0
        assert w.layout().contentsMargins().right() == 16

        # 拉高窗口消除溢出：右边距须自动归零
        scroll.resize(240, 1200)
        qapp.processEvents()
        assert scroll.verticalScrollBar().maximum() == 0
        assert w.layout().contentsMargins().right() == 0
    finally:
        scroll.close()
        scroll.setStyle(None)
