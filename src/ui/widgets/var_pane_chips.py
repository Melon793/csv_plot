"""左栏标题行 / 单位行的两枚矢量小控件（R-16④）：从 `main_window.py` 搬出。

依赖只有 PySide6 + `src.core.config` + `src.ui.theme` + `ribbon_button`，
不反向依赖 `main_window`，因此可直接被单测独立构造。
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QSizePolicy,
    QStyle,
    QStyleOptionFocusRect,
    QToolButton,
)

from src.core.config import VAR_PANE_RAIL_WIDTH
from src.ui import theme
from src.ui.widgets.ribbon_button import SoftBarButton


class VarCollapseChip(SoftBarButton):
    """左栏标题行 «：与 rail » 同族的矢量双 chevron；展开黑、折叠蓝。

    颜色随态契约沿用旧 _TitleCollapseChip：展开＝正文黑（不抢注意力），
    折叠＝品牌蓝（与 rail » 同族）。« 只在展开态可见，折叠态的蓝是状态语义
    而非可见色。

    壳改为与右侧顶栏同一个描边壳变体（RibbonButton bar 变体）：
    原生 mac 大按钮（32px 高）会让整行撑到 44px，与右侧 32px 顶栏错位。
    """

    def __init__(self, parent=None):
        # 显式构造：SoftBarButton 的首参是 text，父对象必须走 keyword，
        # 否则 parent 会被当成 text 传进去。
        super().__init__(
            # 构造器里的 tooltip 只是占位短文案；创建处必须在构造后
            # setToolTip 覆盖，否则 test_var_pane_rail.py:422-423 的
            # Ctrl+B / Ctrl+O 断言会红。
            "",
            "collapse",
            "折叠变量区 (Ctrl+B)",
            width=VAR_PANE_RAIL_WIDTH,
            fixed=True,
            parent=parent,
        )

    def _glyph_color(self):
        if not self.isEnabled():
            return QColor(theme.TEXT_MUTED)
        collapsed = getattr(self.window(), "_var_pane_collapsed", False)
        return QColor(theme.ACCENT if collapsed else theme.TEXT_PRIMARY)


class FunnelChip(QToolButton):
    """单位行筛选入口：矢量漏斗＋常驻壳（白底 + 细边框）。

    不走 ``ChromeButton`` 的原生壳：28×23 落在 Mini 档，QMacStyle 的
    ``CE_PushButtonBevel`` 在这个尺寸下画不全（右/下有残线、左/上无边框），
    观感是"坏掉的方框"。这里自绘壳，沿用应用的 chip 描边语言：rest 为
    白底 + 细边框（与同行的单位输入框同款控件感），只画 glyph 会被当成
    装饰图标而忽略；hover 浅灰底、激活态浅蓝底 + 品牌蓝边。颜色只作状态
    提示，不引入第二套视觉语言。纯图标入口，语义依赖 tooltip 与
    accessibleName。
    """

    _COLOR_HOVER = "#1F2329"
    _COLOR_DISABLED = "#B5B5B5"
    #: 常驻壳（C2）：白底 + 细边框，与旁边输入框同款控件感；
    #: 只画 glyph 时会被当成装饰图标而忽略。
    _BG_REST = QColor(theme.BG)
    _BD_REST = QColor(theme.CHIP_OFF_BD)
    _BG_HOVER = QColor("#F5F6F8")
    _BD_HOVER = QColor("#C9CED6")
    _BG_ACTIVE = QColor(theme.TINT_SOFT)
    _BD_ACTIVE = QColor(theme.ACCENT)
    _BG_RADIUS = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self._active = False
        self.setToolTip("筛选变量（设备 / ECU）")
        self.setAccessibleName("筛选")
        self.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        # 纯图标入口需要键盘可达（焦点环见 paintEvent）
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active != self._active:
            self._active = active
            self.update()

    def is_active(self) -> bool:
        return self._active

    def _glyph_color(self) -> QColor:
        if not self.isEnabled():
            return QColor(self._COLOR_DISABLED)
        if self._active:
            return QColor(theme.ACCENT)
        return QColor(
            self._COLOR_HOVER if self.underMouse() else theme.TEXT_PRIMARY
        )

    def _draw_glyph(self, painter, color):
        center = QPointF(self.rect().center())
        pen = QPen(color, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        # 12×10.4：比初版（10.4×9）略放大，在小按钮里更饱满
        path = QPainterPath(center + QPointF(-6.0, -5.3))
        path.lineTo(center + QPointF(6.0, -5.3))
        path.lineTo(center + QPointF(1.8, 0.2))
        path.lineTo(center + QPointF(1.8, 5.1))
        path.lineTo(center + QPointF(-1.8, 3.7))
        path.lineTo(center + QPointF(-1.8, 0.2))
        path.closeSubpath()
        painter.drawPath(path)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._active:
            fill, border = self._BG_ACTIVE, self._BD_ACTIVE
        elif self.isEnabled() and (self.underMouse() or self.isDown()):
            fill, border = self._BG_HOVER, self._BD_HOVER
        else:
            fill, border = self._BG_REST, self._BD_REST
        painter.setBrush(fill)
        painter.setPen(QPen(border, 1))
        painter.drawRoundedRect(rect, self._BG_RADIUS, self._BG_RADIUS)
        self._draw_glyph(painter, self._glyph_color())
        if self.hasFocus():
            focus_opt = QStyleOptionFocusRect()
            focus_opt.initFrom(self)
            focus_opt.rect = rect.toRect()
            self.style().drawPrimitive(
                QStyle.PrimitiveElement.PE_FrameFocusRect,
                focus_opt,
                painter,
                self,
            )
        painter.end()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().leaveEvent(event)
        self.update()
