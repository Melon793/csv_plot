"""导出分体按钮：原生壳＋矢量内容，左段开工作台、右段弹菜单。

chrome 归平台（theme.py 教条）：壳仍走 :class:`ChromeButton` 的
``CE_PushButtonBevel`` 委托，QMacStyle / WindowsVista / Fusion 各自画自己的
按钮外形，与相邻原生 ``QPushButton`` 同族；品牌蓝只作内容（下载图标、文字、
箭头），分隔线用 palette Mid。

**为什么不用 QToolButton(MenuButtonPopup)**：QMacStyle 对 ``CT_ToolButton``
默认扁平无边框，与顶栏的 ``QPushButton`` 不是同一控件族（真机截图报障）。
本类把壳换成 push button bevel，视觉重量与邻钮一致。

**为什么不用 QToolButton::menu**：``ChromeButton.paintEvent`` 完全取代默认
绘制，``setMenu`` 会得到一个没有箭头的菜单按钮（基类 docstring 已禁止）。
这里自绘双命中区：主段发 ``workbench_requested``，箭头段 ``popup()`` 菜单。

焦点：默认 ``StrongFocus``，但只在键盘起因（Tab/Backtab/Shortcut）时画
``PE_FrameFocusRect``；鼠标点击清掉 ``State_HasFocus`` —— macOS 原生按钮
点击后不显示焦点环，Windows 原生按钮同样只在键盘导航时显示。
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
)

from src.ui import theme
from src.ui.widgets.chrome_button import ChromeButton


class ExportSplitButton(ChromeButton):
    """「导出」分体按钮：主段打开工作台，箭头段弹出动作菜单。

    Signals:
        workbench_requested: 主段被鼠标点击，或键盘 Space/Enter 触发。
    """

    workbench_requested = Signal()

    _ARROW_W = 18  # 箭头命中区宽（逻辑像素）
    _PADDING = 10  # 主段左右留白
    _ICON = 12  # 下载图标边长
    _GAP = 6  # 图标/文字/箭头之间的间距

    def __init__(self, menu: QMenu, parent=None):
        super().__init__(parent)
        self._menu = menu
        # 存平台自然高：sizeHint 不能用尚未布局的 self.height()；
        # 全局字体变化时在 changeEvent 里重算。
        self._height = self._natural_height()
        self.setFixedHeight(self._height)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("导出")
        self.setAccessibleDescription(
            "打开导出工作台；右侧箭头可复制当前页为图片或打开上次导出位置"
        )
        self._down_region: str | None = None
        self._hover_region: str | None = None
        self._focus_reason = Qt.FocusReason.OtherFocusReason

    # -- 几何 ----------------------------------------------------------
    def _natural_height(self) -> int:
        """与同文案原生按钮同高。

        ``native_push_height()`` 用空按钮测高：mac/Windows 原生样式下与带
        文字按钮一致，但 Fusion 的 CJK 文本会多 2px。顶栏邻钮都带文字，
        这里用同文案探针取高，保证任何样式下都不矮一截。
        """
        probe = QPushButton("导出")
        probe.setFont(self.font())
        return probe.sizeHint().height()

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        fm = QFontMetrics(self.font())
        text_w = fm.horizontalAdvance("导出")
        width = (
            self._PADDING * 2
            + self._ICON
            + self._GAP
            + text_w
            + self._GAP
            + self._ARROW_W
        )
        return QSize(width, self._height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        # 不参与窗口最小宽度（同 _CompactTitleButton 口径）
        return QSize(0, self._height)

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:
            # 全局字体变化时原生邻钮会变高，本钮不能锁死在旧档
            height = self._natural_height()
            # 基类构造期 setAttribute 也会触发 changeEvent，此时 _height 未就绪
            if height != getattr(self, "_height", None):
                self._height = height
                self.setFixedHeight(height)
            self.updateGeometry()
            self.update()

    # -- 焦点 ----------------------------------------------------------
    def focusInEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._focus_reason = event.reason()
        super().focusInEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._focus_reason = Qt.FocusReason.OtherFocusReason
        super().focusOutEvent(event)

    def _build_style_option(self) -> QStyleOptionButton:
        opt = super()._build_style_option()
        # 鼠标点击不画焦点环：mac/Win 原生按钮都只在键盘导航时显示
        if self._focus_reason == Qt.FocusReason.MouseFocusReason:
            opt.state &= ~QStyle.StateFlag.State_HasFocus
        return opt

    # -- 内容 ----------------------------------------------------------
    def _content_color(self) -> QColor:
        if not self.isEnabled():
            return QColor(theme.TEXT_MUTED)
        if self.isDown():
            # 原生按压 bevel 可能是蓝底/深底，品牌蓝文字对比度不足
            return self.palette().color(QPalette.ColorRole.ButtonText)
        return QColor(theme.ACCENT)

    def _arrow_color(self) -> QColor:
        if not self.isEnabled():
            return QColor(theme.TEXT_MUTED)
        if self._hover_region == "arrow":
            return QColor(theme.mix_hex(theme.ACCENT, "#000000", 0.15))
        return QColor(theme.ACCENT)

    def _draw_content(self, painter: QPainter) -> None:
        color = self._content_color()
        fm = QFontMetrics(self.font())
        text = "导出"
        text_w = fm.horizontalAdvance(text)
        main_w = self.width() - self._ARROW_W
        content_w = self._ICON + self._GAP + text_w
        x = (main_w - content_w) / 2
        cy = self.height() / 2

        rect = QRectF(x, cy - self._ICON / 2, self._ICON, self._ICON)
        self._draw_download_icon(painter, rect, color)
        painter.setPen(color)
        painter.drawText(
            QRectF(x + self._ICON + self._GAP, 0, text_w, self.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            text,
        )

        # 分隔线：内容层，不参与原生壳状态；关 AA + 半像素保证 1px 不发虚
        sep_x = main_w + 0.5
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Mid), 1.0))
        painter.drawLine(QPointF(sep_x, 5.0), QPointF(sep_x, self.height() - 5.0))
        painter.restore()

        arrow_cx = main_w + self._ARROW_W / 2
        self._draw_arrow(painter, QPointF(arrow_cx, cy), self._arrow_color())

    @staticmethod
    def _draw_download_icon(
        painter: QPainter, rect: QRectF, color: QColor
    ) -> None:
        pen = QPen(color, 1.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        cx = rect.center().x()
        # 竖线 + 箭头两翼 + 底横线
        painter.drawLine(
            QPointF(cx, rect.top() + 1.5), QPointF(cx, rect.top() + 8.0)
        )
        painter.drawLine(
            QPointF(cx - 3.0, rect.top() + 5.5), QPointF(cx, rect.top() + 8.5)
        )
        painter.drawLine(
            QPointF(cx + 3.0, rect.top() + 5.5), QPointF(cx, rect.top() + 8.5)
        )
        painter.drawLine(
            QPointF(rect.left() + 1.5, rect.bottom() - 1.5),
            QPointF(rect.right() - 1.5, rect.bottom() - 1.5),
        )

    @staticmethod
    def _draw_arrow(
        painter: QPainter, center: QPointF, color: QColor
    ) -> None:
        path = QPainterPath()
        path.moveTo(center.x() - 3.2, center.y() - 1.6)
        path.lineTo(center.x() + 3.2, center.y() - 1.6)
        path.lineTo(center.x(), center.y() + 1.8)
        path.closeSubpath()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        painter.drawPath(path)

    # -- 双命中区 ------------------------------------------------------
    def _region_at(self, pos: QPoint) -> str:
        return "arrow" if pos.x() >= self.width() - self._ARROW_W else "main"

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self._down_region = self._region_at(event.position().toPoint())
        self.setDown(True)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        region = self._region_at(event.position().toPoint())
        if region != self._hover_region:
            self._hover_region = region
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mouseReleaseEvent(event)
        region = self._down_region
        self._down_region = None
        self.setDown(False)
        pos = event.position().toPoint()
        # 跨区释放不触发：按下区必须等于释放区
        if (
            region is None
            or not self.rect().contains(pos)
            or region != self._region_at(pos)
        ):
            event.accept()
            return
        if region == "main":
            self.workbench_requested.emit()
        else:
            self._popup_menu()
        event.accept()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._down_region is not None:
            self._down_region = None
            self.setDown(False)
        if self._hover_region is not None:
            self._hover_region = None
            self.update()
        super().leaveEvent(event)

    def _popup_menu(self) -> None:
        if not self.isEnabled():
            return
        # 菜单弹出后可能收不到 leaveEvent，显式清掉箭头 hover 高亮
        if self._hover_region is not None:
            self._hover_region = None
            self.update()
        self._menu.popup(
            self.mapToGlobal(QPoint(self.width() - self._ARROW_W, self.height()))
        )

    # -- 键盘 ----------------------------------------------------------
    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.isAutoRepeat():
            event.accept()
            return
        key = event.key()
        if key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.workbench_requested.emit()
            event.accept()
            return
        if key == Qt.Key.Key_Down:  # Alt+Down 同分支（key 仍是 Down）
            self._popup_menu()
            event.accept()
            return
        super().keyPressEvent(event)
