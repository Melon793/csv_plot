"""共享 RibbonButton：宽度公式 / 紧凑折叠 / 菜单弹出 / 占位槽不可用 / 描边外壳 / 焦点环。"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QImage
from PySide6.QtWidgets import QApplication, QMenu, QToolButton, QWidget

from src.ui import theme
from src.ui.glyphs import device_stroke_width
from src.ui.widgets.ribbon_button import (
    BAR_BUTTON_HEIGHT,
    BAR_ICON_GAP,
    BAR_ICON_SIZE,
    BAR_LABEL_POINT_SIZE,
    BAR_MIN_STROKE_WIDTH,
    BAR_PADDING_X,
    COMPACT_WIDTH,
    PLACEHOLDER_SIZE,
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


def _count_close(image: QImage, color: str, tol: int = 24) -> int:
    """数与目标色足够接近的像素数。

    1px 描边经抗锯齿后不是精确色值，只能按「足够接近」判定。
    """

    target = QColor(color)
    hits = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            if (
                abs(pixel.red() - target.red()) <= tol
                and abs(pixel.green() - target.green()) <= tol
                and abs(pixel.blue() - target.blue()) <= tol
            ):
                hits += 1
    return hits


def _accent_ink(image: QImage) -> int:
    """数「明显偏蓝」的像素：焦点环 / 蓝边 / 蓝字。

    灰边（含抗锯齿混合）蓝红差 ≤ 4，不会被计入；品牌蓝 #2F6FB4 蓝红差 133。
    """

    hits = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            if pixel.blue() - pixel.red() >= 50 and pixel.blue() >= 120:
                hits += 1
    return hits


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
    """宽度 = 10 + 20 + 6 + 字宽 + 10。"""

    button = RibbonButton("行列", "grid", "设置本页可见行列 (Ctrl+L)")
    qtbot.addWidget(button)
    assert button.width() == pytest.approx(_expected_width(button, "行列"), abs=1)
    assert button.height() == BAR_BUTTON_HEIGHT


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
    assert button.width() == PLACEHOLDER_SIZE and button.height() == PLACEHOLDER_SIZE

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
    edge = PLACEHOLDER_SIZE - 1
    border_hits = sum(
        1
        for y in range(PLACEHOLDER_SIZE)
        for x in range(PLACEHOLDER_SIZE)
        if (x in (0, edge) or y in (0, edge))
        and image.pixelColor(x, y).name() == muted.name()
    )
    assert border_hits > 0, "占位槽缺虚线描边（边框应为 muted 实色）"

    glyph_hits = 0
    for y in range(4, PLACEHOLDER_SIZE - 4):
        for x in range(4, PLACEHOLDER_SIZE - 4):
            color = image.pixelColor(x, y)
            if color.name() == muted.name():
                continue
            # 非背景色即字形墨迹；55% 混合后比纯 muted 浅
            if color.lightness() > muted.lightness():
                glyph_hits += 1
    assert glyph_hits > 0, "占位槽缺字形"


def test_bar_shell_draws_gray_border(qtbot):
    """常态＝白底 + 1px 灰边（作者定的 D3「描边浅蓝」外壳）。"""

    button = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    host = _show_host(qtbot, button)
    assert host is not None
    image = _render(button)
    # 壳内缩 2px：x=3 落在填充上，x=2 落在描边上
    assert image.pixelColor(3, 15).name().upper() == theme.BG.upper(), "常态填充应是白底"
    assert image.pixelColor(2, 15).name() != image.pixelColor(4, 15).name(), "常态缺 1px 灰边"
    assert _accent_ink(image) == 0, "常态不该出现蓝色元素"


def test_checked_bar_uses_tint_fill_and_accent(qtbot):
    """勾选态＝浅蓝底 + 蓝边 + 蓝字/蓝图标。"""

    button = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    button.setCheckable(True)
    button.setChecked(True)
    host = _show_host(qtbot, button)
    assert host is not None
    image = _render(button)
    assert (
        image.pixelColor(3, 15).name().upper() == theme.TINT_SOFT.upper()
    ), "勾选态填充应是浅蓝底"
    assert _accent_ink(image) > 0, "勾选态缺蓝色边框/图标"


def test_disabled_bar_draws_no_shell(qtbot):
    """禁用态不画壳：顶栏未加载数据时保持干净字面，不摆一排空框。"""

    button = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    button.setEnabled(False)
    host = _show_host(qtbot, button)
    assert host is not None
    image = _render(button)
    fill = image.pixelColor(3, 15).name().upper()
    assert fill != theme.BG.upper(), "禁用态不该画白底"
    assert fill != theme.TINT_SOFT.upper(), "禁用态不该画浅蓝底"
    assert _accent_ink(image) == 0, "禁用态不该出现蓝色元素"


def test_menu_button_draws_no_chevron(qtbot):
    """带菜单的按钮不画下拉三角（作者 2026-12-07 定：三角与角标在右缘打架）。

    菜单能力本身不变：点按钮体照样弹菜单（见 test_clicking_button_body_opens_menu）。
    """

    button = RibbonButton("模板", "template", "保存为模板 / 模板管理器")
    menu = QMenu(button)
    button.setMenu(menu)
    host = _show_host(qtbot, button)
    assert host is not None
    image = _render(button)
    # 三角原画在 x ∈ [width-8.5, width-2.5]、y 居中；该区现在应只剩白底
    ink = 0
    for y in range(8, 22):
        for x in range(button.width() - 9, button.width() - 4):
            pixel = image.pixelColor(x, y)
            if pixel.red() < 200 and pixel.green() < 200 and pixel.blue() < 200:
                ink += 1
    assert ink == 0, "模板按钮不该再画下拉三角"


def test_focus_ring_only_appears_for_keyboard_focus(qtbot):
    """焦点环只在键盘导航时出现：鼠标点过不留圈。

    鼠标点击给焦点是 MouseFocusReason（不画圈），Tab 导航是
    TabFocusReason（画圈）。未勾选的按钮上蓝像素只可能来自焦点环。
    """

    first = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    second = RibbonButton("标记", "mark", "切换标记区域 (Ctrl+T)")
    host = _show_host(qtbot, first, second)
    assert host is not None
    assert first.focusPolicy() == Qt.FocusPolicy.StrongFocus

    qtbot.mouseClick(first, Qt.MouseButton.LeftButton)
    assert first.hasFocus() is True
    assert first._focus_visible is False, "鼠标点击不应触发焦点环"
    assert _accent_ink(_render(first)) == 0, "鼠标点击后仍留焦点环"

    qtbot.keyClick(first, Qt.Key.Key_Tab)
    focused = QApplication.focusWidget()
    assert focused is not None and focused is not first
    assert focused._focus_visible is True, "键盘导航应触发焦点环"
    assert _accent_ink(_render(focused)) > 0, "键盘焦点缺焦点环"


def test_accessible_name_tracks_text_and_tooltip(qtbot):
    """accessibleName 与可见文字、tooltip 同步。"""

    button = RibbonButton("游标", "cursor", "切换游标显示 (Ctrl+R)")
    qtbot.addWidget(button)
    assert button.accessibleName() == "游标。切换游标显示 (Ctrl+R)"
    button.setToolTip("切换游标显示 (Ctrl+R)；已随窗口锁定")
    assert "已随窗口锁定" in button.accessibleName()


def test_status_variant_is_icon_only(qtbot):
    button = RibbonButton("", "fit", "缩放预览", variant="status")
    qtbot.addWidget(button)
    assert button.width() == 30 and button.height() == 30
    assert button.text() == ""


def test_bar_glyph_ink_is_taller_than_before(qtbot):
    """S1：图标实际墨迹不能还是 16px 时代的矮个子。

    字形画在 24 栅格里且四周留边，名义 20px 落到墨迹上只有约 12px；
    若墨迹退到 10px 以下，整条顶栏又会读成「字大图小」。
    """

    button = RibbonButton("行列", "grid", "设置本页可见行列 (Ctrl+L)")
    host = _show_host(qtbot, button)
    assert host is not None
    image = _render(button)

    rows = []
    for y in range(image.height()):
        for x in range(BAR_PADDING_X, BAR_PADDING_X + BAR_ICON_SIZE):
            if image.pixelColor(x, y).lightness() < 200:
                rows.append(y)
                break
    assert rows, "图标区没有墨迹"
    assert max(rows) - min(rows) + 1 >= 12, "图标墨迹过矮，与 13pt 汉字不成比例"


def test_bar_stroke_keeps_floor_on_low_dpi(qtbot):
    """S1：描边有 1.5px 保底，1x 屏（Windows 现场机）不发虚。"""

    assert device_stroke_width(BAR_ICON_SIZE, BAR_MIN_STROKE_WIDTH) >= 1.5
