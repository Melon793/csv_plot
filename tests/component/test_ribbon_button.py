"""共享 RibbonButton：宽度公式 / 紧凑折叠 / 菜单弹出 / 占位槽不可用 / 焦点环。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage
from PySide6.QtWidgets import QApplication, QMenu, QToolButton, QWidget

from src.ui.widgets.ribbon_button import (
    BAR_ICON_GAP,
    BAR_ICON_SIZE,
    BAR_LABEL_POINT_SIZE,
    BAR_PADDING_X,
    COMPACT_WIDTH,
    RibbonButton,
)


def _expected_width(button: RibbonButton, label: str) -> int:
    """宽度公式用按钮自己的字体（不是 app 字体），否则离屏必然超差。"""

    font = QFont(button.font())
    font.setPointSizeF(BAR_LABEL_POINT_SIZE)
    metrics = QFontMetrics(font)
    return (
        BAR_PADDING_X
        + BAR_ICON_SIZE
        + BAR_ICON_GAP
        + metrics.horizontalAdvance(label)
        + BAR_PADDING_X
    )


def _render(widget) -> QImage:
    return widget.grab().toImage()


def _show_host(qtbot, *widgets):
    """把控件挂进一个已显示的宿主窗口（离屏环境才有真实几何）。

    返回的宿主必须由调用方持有引用：pytest-qt 只存弱引用，宿主被回收时
    连同子控件一起析构。
    """

    from PySide6.QtWidgets import QVBoxLayout

    host = QWidget()
    layout = QVBoxLayout(host)
    for widget in widgets:
        layout.addWidget(widget)
    qtbot.addWidget(host)
    host.show()
    QApplication.processEvents()
    return host


def test_bar_width_follows_formula(qtbot):
    """宽度 = 10 + 16 + 6 + 字宽 + 10。"""

    button = RibbonButton("行列", "grid", "设置本页可见行列 (Ctrl+L)")
    qtbot.addWidget(button)
    assert button.width() == pytest.approx(_expected_width(button, "行列"), abs=1)
    assert button.height() == 30


def test_set_label_recomputes_width(qtbot):
    button = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    qtbot.addWidget(button)
    before = button.width()
    button.set_label("显示游标")
    assert button.width() == pytest.approx(_expected_width(button, "显示游标"), abs=1)
    assert button.width() != before
    assert button.text() == "显示游标"


def test_compact_folds_to_icon_only(qtbot):
    """set_compact(True) → 30px 图标态；False 复原；indicator 不受影响。"""

    button = RibbonButton("行列", "grid", "设置本页可见行列 (Ctrl+L)", indicator=True)
    qtbot.addWidget(button)
    expanded = button.width()
    assert button.is_compact() is False

    button.set_compact(True)
    assert button.is_compact() is True
    assert button.width() == COMPACT_WIDTH
    assert button.indicator is True, "折叠不得改动角标状态"

    button.set_compact(False)
    assert button.is_compact() is False
    assert button.width() == pytest.approx(expanded, abs=1)
    assert button.indicator is True


def test_set_menu_forces_instant_popup(qtbot):
    """setMenu 之后必须 InstantPopup：点按钮体也要弹菜单。"""

    button = RibbonButton("模板", "template", "保存为模板 / 模板管理器")
    qtbot.addWidget(button)
    menu = QMenu(button)
    button.setMenu(menu)
    assert button.popupMode() == QToolButton.ToolButtonPopupMode.InstantPopup


def test_clicking_button_body_opens_menu(qtbot):
    """点按钮体触发菜单弹出（不只箭头区）。"""

    button = RibbonButton("模板", "template", "保存为模板 / 模板管理器")
    qtbot.addWidget(button)
    button.show()
    menu = QMenu(button)
    shown = []
    menu.aboutToShow.connect(lambda: shown.append(True))
    button.setMenu(menu)

    qtbot.mouseClick(button, Qt.MouseButton.LeftButton, pos=QPoint(5, 15))
    assert shown, "点按钮体未弹出菜单"
    menu.close()


def test_placeholder_is_disabled_and_not_focusable(qtbot):
    """占位槽：NoFocus + 不可用 + 无点击响应。"""

    button = RibbonButton(
        "", "undo", "（后期）撤销标注 ⌘Z — 功能尚未落地", variant="placeholder"
    )
    qtbot.addWidget(button)
    assert button.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert button.isEnabled() is False
    assert button.width() == 30 and button.height() == 30

    clicks = []
    button.clicked.connect(lambda: clicks.append(True))
    button.click()
    assert not clicks, "占位槽不得响应点击"


def test_placeholder_has_dashed_border_and_dim_glyph(qtbot):
    """占位槽：虚线描边边框 + 55% 不透明的字形。

    字形画在按钮底色之上，grab 出来的是混合色：55% 的 muted 叠在底色上
    会比纯 muted 更浅。故按「比纯 muted 浅」判定半透明，而非按 alpha。
    """

    from src.ui.theme import TEXT_MUTED

    button = RibbonButton(
        "", "undo", "（后期）撤销标注 ⌘Z — 功能尚未落地", variant="placeholder"
    )
    host = _show_host(qtbot, button)
    assert host is not None
    image = _render(button)

    muted = QColor(TEXT_MUTED)
    border_hits = sum(
        1
        for y in range(30)
        for x in range(30)
        if (x in (0, 29) or y in (0, 29))
        and image.pixelColor(x, y).name() == muted.name()
    )
    assert border_hits > 0, "占位槽缺虚线描边（边框应为 muted 实色）"

    glyph_hits = 0
    for y in range(6, 24):
        for x in range(6, 24):
            color = image.pixelColor(x, y)
            if color.name() == muted.name():
                continue
            # 非背景色即字形墨迹；55% 混合后比纯 muted 浅
            if color.lightness() > muted.lightness():
                glyph_hits += 1
    assert glyph_hits > 0, "占位槽缺字形"


def test_focus_ring_is_drawn(qtbot):
    """有焦点时自绘 1.5px ACCENT 焦点环。

    离屏 QPA 不给窗口真实焦点，故用子类覆写 hasFocus 走焦点环绘制分支。
    """

    class _FocusedButton(RibbonButton):
        def hasFocus(self) -> bool:  # noqa: N802 - Qt 命名
            return True

    button = _FocusedButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    host = _show_host(qtbot, button)
    assert host is not None
    assert button.focusPolicy() == Qt.FocusPolicy.StrongFocus

    image = _render(button)
    border_ink = sum(
        1
        for x in range(button.width())
        if image.pixelColor(x, 1).alpha() > 0
    )
    assert border_ink > 0, "未画出焦点环"


def test_accessible_name_tracks_text_and_tooltip(qtbot):
    """accessibleName 与可见文字、tooltip 同步。"""

    button = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    qtbot.addWidget(button)
    assert button.accessibleName() == "游标。切换游标显示 (Ctrl+R)"
    button.setToolTip("切换游标显示 (Ctrl+R)；已随窗口锁定")
    assert "已随窗口锁定" in button.accessibleName()


def test_status_variant_is_icon_only(qtbot):
    button = RibbonButton("", "zoom", "缩放预览", variant="status")
    qtbot.addWidget(button)
    assert button.width() == 30 and button.height() == 30
    assert button.text() == ""
