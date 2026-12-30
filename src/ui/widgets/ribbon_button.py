"""共享图标按钮：bar（图标左 + 文字右）/ status（纯图标）。

与导出工作台 ribbon.py 的 ExportBarButton 同源，但只保留 bar/status 两种实心变体
（tool/swatch 及其依赖留在导出分支）。

要点：
- 内容全部自绘（系统箭头不画）；禁用时不画角标。
- 颜色只走 src.ui.theme 的 token。
- bar 变体的图标 20px / 描边 1.3px / 按钮高 32px：图标名义 20px 落在
  24 栅格里时实际墨迹只有约 14px，小于 13px 汉字的高度，整条顶栏会
  「字大图小」；32px 则与左侧原生按钮同高。
- bar 变体外壳走「描边浅蓝」（D3）：白底 + 1px 灰边；勾选态＝浅蓝底 + 蓝边 + 蓝字；
  禁用态不画壳（顶栏未加载数据时保持干净字面）。
- 焦点环 2px ACCENT 画在壳外圈，且**只在键盘导航时出现**（鼠标点击不留圈）；
  判据是 QFocusEvent.reason()（Tab/Backtab/Shortcut 才算键盘来源）。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QToolButton, QWidget

from src.ui import theme
from src.ui.glyphs import GLYPH_MIN_STROKE_WIDTH, draw_glyph

#: bar 变体的图标边长（像素）
BAR_ICON_SIZE = 20
#: bar 变体的按钮高（像素）
#: 顶栏行高固定 32px，这 28px ＋ 顶栏 layout 的上下各 2px 留白＝32px：
#: 按钮既不贴窗口上沿，也不压到页签栏顶边的「当前页强调线」（那条线画在
#: 页签顶边，间距为 0 时会被读成按钮边框的一部分）。
BAR_BUTTON_HEIGHT = 28
#: bar 变体的描边保底宽度（像素）：20px 图标等比缩放为 1.2917px（1.55 栅格描边），
#: 1.3px 保底在 dpr=1 屏（Windows 现场机）实测竖笔仍落 2 个物理像素、覆盖 168/255，
#: 不发虚；且与 13px 汉字笔画（实测中位 1.0px）齐平。
#: 注：保底只往上抬不往下压 —— 低于 1.2917px 的取值与自然缩放值等价，渲染结果完全相同。
BAR_MIN_STROKE_WIDTH = 1.3
#: status 变体的图标边长（像素）
STATUS_ICON_SIZE = 22
#: 折叠（紧凑）态的按钮宽（像素）
COMPACT_WIDTH = 30
#: 标签左右内边距（像素）
BAR_PADDING_X = 10
#: 图标与文字之间的间隙（像素）
BAR_ICON_GAP = 6
#: 标签字号（像素）
#: 必须用像素制：点制按平台逻辑 DPI 换算，Windows 96 DPI 下 13pt≈17.3px，
#: 会把定死 20px 的图标压成「字大图小」；macOS 72 DPI 下 13pt=13px，二者口径不同。
BAR_LABEL_PIXEL_SIZE = 13
#: bar 变体的外壳相对控件矩形内缩（像素）：给焦点环留出外圈
SHELL_INSET = 2.0
#: bar 变体外壳的圆角（像素）
SHELL_RADIUS = 6.0
#: 键盘焦点环线宽（像素）
FOCUS_RING_W = 2.0


class RibbonButton(QToolButton):
    """矢量图标按钮：图标与文字由本类自绘，按钮壳仍走当前平台 QStyle。

    variant:
    - ``bar``：顶栏按钮，图标左、文字右；
    - ``status``：纯图标按钮（状态栏紧凑按钮、顶栏右端的撤销 / 重做）。

    ``indicator`` 为右下角角标（ACCENT 小勾），供「自动恢复已开」这类状态提示；
    它与 ``set_compact`` 互不影响。
    """

    def __init__(
        self,
        text: str,
        icon_kind: str,
        tooltip: str,
        *,
        variant: str = "bar",
        with_text: bool = True,
        indicator: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.icon_kind = icon_kind
        self.variant = variant
        self.with_text = with_text
        self.indicator = indicator
        self._compact = False
        if variant == "bar":
            self.icon_size = BAR_ICON_SIZE
        elif variant == "status":
            self.icon_size = STATUS_ICON_SIZE
        else:
            self.icon_size = BAR_ICON_SIZE
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.setAutoRaise(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        if variant == "bar":
            self.setFixedHeight(BAR_BUTTON_HEIGHT)
        else:
            # status：纯图标按钮，固定 30×30（顶栏右端那两枚另按顶栏行高压高度）
            self.setFixedSize(COMPACT_WIDTH, COMPACT_WIDTH)
        self.setText(text)
        self.setToolTip(tooltip)
        #: 焦点是否来自键盘导航（Tab/Backtab/快捷键）：只有这种焦点才画焦点环
        self._focus_visible = False

    # -- 焦点来源 -------------------------------------------------------
    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        """焦点环只在键盘来源时出现（等同 CSS :focus-visible）。

        鼠标点击给焦点是 Qt.MouseFocusReason，此时不画圈：动作按钮点一下就
        戴一圈蓝框，会被读成「按钮还按着」。其余来源（Tab/Shift+Tab/快捷键）
        保留圈，键盘用户才看得见焦点在哪。
        """

        super().focusInEvent(event)
        self._focus_visible = event.reason() in (
            Qt.FocusReason.TabFocusReason,
            Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason,
        )
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().focusOutEvent(event)
        self._focus_visible = False
        self.update()

    # -- 尺寸与紧凑态 ---------------------------------------------------
    def is_compact(self) -> bool:
        """折叠态标记（与导出工作台的同名属性语义一致）。"""

        return self._compact

    def set_compact(self, compact: bool) -> None:
        if self.variant != "bar" or not self.with_text or self._compact == compact:
            return
        self._compact = compact
        self._apply_bar_width()
        self.update()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt 命名
        """QToolButton.setText 的覆写：宽度随文字走，避免图标条宽度漂移。"""

        super().setText(text)
        if getattr(self, "variant", None) == "bar":
            self._apply_bar_width()
        self._sync_accessible_name()
        self.update()

    def set_label(self, text: str) -> None:
        """更新按钮文字；顶栏按钮同步重算宽度。"""

        self.setText(text)

    def expanded_width(self) -> int:
        """展开态（带文字）的宽度：窄窗折叠阈值用它算「顶栏展开所需宽」。"""

        return self._bar_width(QFontMetrics(self._label_font()))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        """报实际固定尺寸：否则布局与「ΣsizeHint」口径都按 QToolButton 默认值算偏小。"""

        return QSize(self.width(), self.height())

    def _desired_width(self) -> int:
        """目标宽度（像素）：纯图标/紧凑态 30，带文字按公式算。"""

        if not self.with_text or self._compact:
            return COMPACT_WIDTH
        return self._bar_width(QFontMetrics(self._label_font()))

    def _apply_bar_width(self) -> None:
        self.setFixedWidth(self._desired_width())

    def _bar_width(self, metrics: QFontMetrics) -> int:
        return (
            BAR_PADDING_X
            + self.icon_size
            + BAR_ICON_GAP
            + metrics.horizontalAdvance(self.text())
            + BAR_PADDING_X
        )

    def _label_font(self) -> QFont:
        font = QFont(self.font())
        # 像素制：与图标 20px / 按钮 28px 同一坐标系，跨平台一致。
        font.setPixelSize(BAR_LABEL_PIXEL_SIZE)
        return font

    # -- 菜单与提示 -----------------------------------------------------
    def setMenu(self, menu) -> None:  # noqa: N802 - Qt 命名
        super().setMenu(menu)
        # QToolButton 默认 MenuButtonPopup：点按钮体不弹菜单，只有箭头区弹。
        # 顶栏按钮的菜单入口必须整体可点，故钉死 InstantPopup。
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt 命名
        super().setToolTip(text)
        self._sync_accessible_name()

    def _sync_accessible_name(self) -> None:
        label = self.text()
        tooltip = self.toolTip()
        self.setAccessibleName(f"{label}。{tooltip}" if label else tooltip)

    def set_indicator(self, enabled: bool) -> None:
        """右下角角标（ACCENT 小勾）：用于「自动恢复已开」这类状态提示。"""

        if self.indicator == enabled:
            return
        self.indicator = enabled
        self.update()

    # -- 绘制 -----------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            if self.variant == "status":
                self._paint_status(painter)
            else:
                self._paint_bar(painter)
        finally:
            painter.end()

    def _shell_rect(self) -> QRectF:
        """外壳矩形：相对控件矩形内缩，给焦点环留出外圈。"""

        return QRectF(self.rect()).adjusted(
            SHELL_INSET, SHELL_INSET, -SHELL_INSET, -SHELL_INSET
        )

    def _paint_chrome(self, painter: QPainter) -> None:
        """外壳：常态/hover/勾选态 + 键盘焦点环。

        bar 变体走「描边浅蓝」：白底 + 1px 灰边；勾选态＝浅蓝底 + 蓝边 + 蓝字。
        禁用态不画壳：顶栏未加载数据时保持干净字面，不摆一排空框。
        status 变体（预留）保留原来的「仅 hover/勾选底色」画法。
        """

        if self.variant != "bar":
            self._paint_chrome_flat(painter)
            return
        enabled = self.isEnabled()
        checked = enabled and self.isChecked()
        hovered = enabled and self.underMouse()
        if not enabled:
            self._paint_focus_ring(painter)
            return
        if checked:
            fill = QColor(theme.TINT_SOFT)
            border = QColor(theme.ACCENT)
        elif hovered or self.isDown():
            fill = QColor(theme.CHIP_OFF_BG)
            border = QColor(theme.CHIP_OFF_BD)
        else:
            fill = QColor(theme.BG)
            border = QColor(theme.CHIP_OFF_BD)
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(self._shell_rect(), SHELL_RADIUS, SHELL_RADIUS)
        self._paint_focus_ring(painter)

    def _paint_chrome_flat(self, painter: QPainter) -> None:
        """status 变体的旧画法：只有 hover/勾选底色，没有边框。"""

        enabled = self.isEnabled()
        checked = enabled and self.isChecked()
        hovered = enabled and self.underMouse()
        if checked or hovered or self.isDown():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.TINT_SOFT if checked else theme.CHIP_OFF_BG))
            painter.drawRoundedRect(
                QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0
            )
        self._paint_focus_ring(painter)

    def _paint_focus_ring(self, painter: QPainter) -> None:
        """键盘焦点环：2px ACCENT，画在壳外圈，不与按钮边框混成两重框。"""

        if not self._focus_visible:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(theme.ACCENT), FOCUS_RING_W))
        painter.drawRoundedRect(
            QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0), 5.0, 5.0
        )

    def _glyph_color(self) -> QColor:
        enabled = self.isEnabled()
        checked = enabled and self.isChecked()
        return QColor(
            theme.ACCENT
            if checked
            else (theme.TEXT_PRIMARY if enabled else theme.TEXT_MUTED)
        )

    def _paint_bar(self, painter: QPainter) -> None:
        self._paint_chrome(painter)
        glyph_color = self._glyph_color()
        icon_x = (
            float(BAR_PADDING_X)
            if self.with_text and not self._compact
            else (self.width() - self.icon_size) / 2.0
        )
        icon_y = (self.height() - self.icon_size) / 2.0
        painter.save()
        painter.translate(icon_x, icon_y)
        draw_glyph(
            painter,
            self.icon_kind,
            glyph_color,
            self.icon_size,
            min_stroke=BAR_MIN_STROKE_WIDTH,
        )
        painter.restore()
        if self.with_text and not self._compact:
            self._paint_bar_label(painter, glyph_color)
        # 折叠态只剩 30px 图标位，角标无处安放（会压住字形），故不画。
        if self.indicator and not self._compact:
            self._paint_indicator(painter)

    def _paint_status(self, painter: QPainter) -> None:
        self._paint_chrome(painter)
        glyph_color = self._glyph_color()
        painter.save()
        painter.translate(
            (self.width() - self.icon_size) / 2.0,
            (self.height() - self.icon_size) / 2.0,
        )
        draw_glyph(
            painter,
            self.icon_kind,
            glyph_color,
            self.icon_size,
            min_stroke=GLYPH_MIN_STROKE_WIDTH,
        )
        painter.restore()

    def _paint_bar_label(self, painter: QPainter, color: QColor) -> None:
        font = self._label_font()
        painter.setFont(font)
        painter.setPen(color)
        x = float(BAR_PADDING_X) + self.icon_size + BAR_ICON_GAP
        # 右内边距留给下拉角标：文字区不得越进右侧 10px。
        rect = QRectF(x, 0.0, self.width() - x - BAR_PADDING_X, float(self.height()))
        painter.drawText(
            rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )

    def _paint_indicator(self, painter: QPainter) -> None:
        """右下角角标：ACCENT 色小勾。

        「模板」按钮的「自动恢复已开」曾用这个角标表达，但与下拉三角挤在同一条
        右缘窄带里打架（作者 2026-12-07 反馈）；该状态现由模板菜单里的可勾选
        「自动恢复」项承担。角标机制本身保留（通用徽标位），当前没有调用方。
        """

        painter.save()
        painter.setPen(
            QPen(
                QColor(theme.ACCENT),
                1.6,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        left = self.width() - 9.0
        bottom = self.height() - 4.0
        painter.drawPolyline(
            [
                QPointF(left, bottom - 3.0),
                QPointF(left + 2.0, bottom),
                QPointF(left + 5.0, bottom - 5.0),
            ]
        )
        painter.restore()


class SoftBarButton(RibbonButton):
    """描边壳按钮的「软宽」版：宽度照常，但**不向布局贡献最小宽**。

    RibbonButton 用 setFixedWidth 落宽度，那会连带钉住 minimumWidth：
    左栏顶部三枚若照此落地，整窗最小宽会从 833 被顶到 852（收窄窗口被钳）。
    这里改走 setMinimumWidth(0) + setMaximumWidth(实际宽) + 尺寸策略
    （Preferred 带 ShrinkFlag，否则 qSmartMinSize 会改用 sizeHint，
    裁剪 minimumSizeHint 无效），并把 minimumSizeHint 的宽度裁到 0、
    sizeHint 报目标宽。

    覆写 _apply_bar_width 是必须的：基类版本走 setFixedWidth，
    会把 minimumWidth 钉回目标宽（set_compact 内部也会触发它）。

    fixed=True 用于纯图标钮（「？」/«）：宽度是语义（rail 同宽 28），
    不得被布局压缩 —— 实测 Preferred 策略下左栏收窄到 175px 时
    「？」被压到 21、「«」压到 22，会打破既有 ==28 断言；
    Fixed 策略下三枚恒为 28，且因 minimumSizeHint 宽度已裁 0、
    minimumWidth=0，最小宽贡献仍为 0（实测隐藏前后整窗 min 差 = 0）。
    带文字的「多开」用 Preferred：它需要能在窄栏下被压缩。
    """

    def __init__(
        self,
        text: str,
        icon_kind: str,
        tooltip: str,
        *,
        width: int | None = None,
        fixed: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        self._soft_width = width  # None＝跟随内容公式
        super().__init__(
            text,
            icon_kind,
            tooltip,
            variant="bar",
            with_text=bool(text),
            parent=parent,
        )
        self.setSizePolicy(
            QSizePolicy.Policy.Fixed if fixed else QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )
        self._apply_bar_width()

    def _desired_width(self) -> int:
        if self._soft_width is not None:
            return int(self._soft_width)
        return super()._desired_width()

    def _apply_bar_width(self) -> None:
        width = self._desired_width()
        self.setMinimumWidth(0)
        self.setMaximumWidth(width)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        return QSize(self._desired_width(), BAR_BUTTON_HEIGHT)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint

