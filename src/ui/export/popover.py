"""导出工作台浮层宿主：无边框、非模态、单实例开合。

只负责外壳（边框、圆角、定位、关闭策略）与互斥，不承载业务控件。
关闭策略优先级（按下鼠标时）：
1. 系统弹层（QComboBox 下拉等）或模态对话存在 → 不关；
2. 落点在锚点 → 不关（交给按钮 toggle）；
3. 落点在浮层自身或登记的自有窗口 → 不关；
4. 点不到本进程控件（例如切到别的应用）→ 无法判定，保持打开；
5. 其余外部点击 → 关。
"""

from __future__ import annotations

from typing import Literal
import weakref

from PySide6.QtCore import QEvent, QObject, QPoint, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

BORDER_COLOR = "#DFE3E8"
RADIUS = 10.0
ANCHOR_GAP = 8
CONTENT_MARGIN = 14
_BORDER_INSET = 1
_SCREEN_MARGIN = 24
_MIN_HEIGHT = 120


class Popover(QDialog):
    """挂在某个锚点下方的参数浮层；内容由调用方注入。"""

    def __init__(
        self,
        parent: QWidget,
        *,
        width: int,
        title: str | None = None,
        subtitle: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._width = width
        self._anchor_ref: weakref.ReferenceType | None = None
        self._align = "left"
        self._owned_refs: list[weakref.ReferenceType] = []
        self._app_filter = False
        self._screen = None
        self._fit_pending = False
        # 延迟适配高度的定时器挂在浮层自身：浮层被销毁时定时器随之销毁，
        # 不会在 C++ 对象已删除后再回调（singleShot 是全局队列，挡不住）。
        self._fit_timer: QTimer | None = None
        self.content: QWidget | None = None

        self._layout = QVBoxLayout(self)
        inset = CONTENT_MARGIN + _BORDER_INSET
        self._layout.setContentsMargins(inset, inset, inset, inset)
        self._layout.setSpacing(8)
        self.title_label: QLabel | None = None
        self._title_row: QWidget | None = None
        if title or subtitle is not None:
            # 标题与副标题同一行：副标题承载只读上下文（如捕获范围），
            # 不再占用内容区的表单行。
            self._title_row = QWidget(self)
            title_row = QHBoxLayout(self._title_row)
            title_row.setContentsMargins(0, 0, 0, 0)
            title_row.setSpacing(8)
            if title:
                self.title_label = QLabel(title, self._title_row)
                font = self.title_label.font()
                font.setBold(True)
                self.title_label.setFont(font)
                title_row.addWidget(self.title_label)
            title_row.addStretch(1)
            if subtitle is not None:
                subtitle.setParent(self._title_row)
                title_row.addWidget(
                    subtitle,
                    0,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                )
                # 调用方常把副标题建好后先隐藏（避免独立显示时浮在左上角），
                # 挂进标题行后才允许出现。
                subtitle.show()
            self._layout.addWidget(self._title_row)
        self._scroll = QScrollArea(self)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll.viewport().setAutoFillBackground(False)
        self._scroll.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._layout.addWidget(self._scroll, 1)
        self.setFixedWidth(width)
        parent.installEventFilter(self)

    # -- 内容 -----------------------------------------------------------
    def set_content(self, widget: QWidget) -> None:
        widget.setParent(self._scroll.viewport())
        self._scroll.setWidget(widget)
        # QScrollArea.setWidget 会强制 autoFillBackground=True，mac 上这会把
        # 内容区刷成窗口灰 #ECECEC；浮层壳本身已画白底，这里必须关掉。
        widget.setAutoFillBackground(False)
        widget.installEventFilter(self)
        self._scroll.viewport().installEventFilter(self)
        self.content = widget
        widget.show()
        self._fit_to_content()

    def add_owned_window(self, window: QWidget) -> None:
        """登记不属于浮层、但不应触发外部点击关闭的窗口（如元素对话框）。"""

        self._owned_refs.append(weakref.ref(window))

    # -- 开合 -----------------------------------------------------------
    def show_for(
        self, anchor: QWidget, *, align: Literal["left", "right"] = "left"
    ) -> None:
        self._anchor_ref = weakref.ref(anchor)
        self._align = align
        self._screen = anchor.screen() or QGuiApplication.primaryScreen()
        self._fit_to_content(self._screen)
        self._move_below(anchor, align)
        self.show()
        self.raise_()
        self._install_app_filter()

    def _fit_to_content(self, screen=None) -> None:
        """按内容高度调整浮层；超过屏幕可用高度时由内部滚动承接。"""

        self._layout.activate()
        limit = 600
        screen = screen or self._screen or self.screen()
        if screen is not None:
            limit = max(
                _MIN_HEIGHT,
                screen.availableGeometry().height() - _SCREEN_MARGIN,
            )
        self.setMaximumHeight(limit)
        hint = self.sizeHint().height()
        if self.content is not None:
            extra = 2 * (CONTENT_MARGIN + _BORDER_INSET) + 8
            if self._title_row is not None:
                extra += self._title_row.sizeHint().height() + 8
            content_hint = self.content.sizeHint().expandedTo(
                self.content.minimumSize()
            )
            hint = max(hint, content_hint.height() + extra)
        target = min(hint, limit)
        self.resize(self._width, max(_MIN_HEIGHT, target))

    def _schedule_fit(self) -> None:
        if self._fit_pending:
            return
        self._fit_pending = True
        if self._fit_timer is None:
            self._fit_timer = QTimer(self)
            self._fit_timer.setSingleShot(True)
            self._fit_timer.timeout.connect(self._apply_pending_fit)
        self._fit_timer.start(0)

    def _apply_pending_fit(self) -> None:
        self._fit_pending = False
        if not self.isVisible():
            return
        self._fit_to_content()
        anchor_ref = self._anchor_ref
        anchor = anchor_ref() if anchor_ref is not None else None
        if anchor is not None:
            self._move_below(anchor, self._align)

    def toggle_for(
        self, anchor: QWidget, *, align: Literal["left", "right"] = "left"
    ) -> None:
        if self.isVisible():
            self.close()
            return
        self.show_for(anchor, align=align)

    def _move_below(self, anchor: QWidget, align: str) -> None:
        origin = anchor.mapToGlobal(QPoint(0, anchor.height() + ANCHOR_GAP))
        width = self.width()
        x = origin.x() + anchor.width() - width if align == "right" else origin.x()
        y = origin.y()
        screen = self._screen or anchor.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            x = max(available.left(), min(x, available.right() - width + 1))
            y = max(
                available.top(),
                min(y, available.bottom() - self.height() + 1),
            )
        self.move(x, y)

    # -- 关闭策略 -------------------------------------------------------
    def _install_app_filter(self) -> None:
        app = QApplication.instance()
        if app is not None and not self._app_filter:
            app.installEventFilter(self)
            self._app_filter = True

    def _remove_app_filter(self) -> None:
        app = QApplication.instance()
        if app is not None and self._app_filter:
            app.removeEventFilter(self)
            self._app_filter = False

    def _has_active_py_popup(self) -> bool:
        return (
            QApplication.activePopupWidget() is not None
            or QApplication.activeModalWidget() is not None
        )

    def _is_ignored_target(self, target: QWidget | None) -> bool:
        if target is None:
            return True
        if target is self or self.isAncestorOf(target):
            return True
        anchor_ref = self._anchor_ref
        anchor = anchor_ref() if anchor_ref is not None else None
        if anchor is not None and (target is anchor or anchor.isAncestorOf(target)):
            return True
        for ref in tuple(self._owned_refs):
            window = ref()
            if window is not None and (
                target is window or window.isAncestorOf(target)
            ):
                return True
        return False

    def _handle_press(self, target: QWidget | None) -> None:
        if not self.isVisible():
            return
        if self._has_active_py_popup():
            return
        if self._is_ignored_target(target):
            return
        self.close()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt 命名
        if (
            watched in (self.content, self._scroll.viewport())
            and event.type() == QEvent.Type.LayoutRequest
        ):
            self._schedule_fit()
            return False
        if watched is self.parentWidget():
            if event.type() in {
                QEvent.Type.Move,
                QEvent.Type.Resize,
                QEvent.Type.Hide,
                QEvent.Type.Close,
            }:
                if self.isVisible():
                    self.close()
            return False
        if self._app_filter and event.type() == QEvent.Type.MouseButtonPress:
            position = event.globalPosition().toPoint()
            self._handle_press(QApplication.widgetAt(position))
        return False

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._remove_app_filter()
        self._anchor_ref = None
        super().closeEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._remove_app_filter()
        super().hideEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
            path = QPainterPath()
            path.addRoundedRect(rect, RADIUS, RADIUS)
            painter.fillPath(path, QColor("#FFFFFF"))
            painter.setPen(QPen(QColor(BORDER_COLOR), 1.0))
            painter.drawPath(path)
        finally:
            painter.end()


class PopoverGroup(QObject):
    """同一工作台下的浮层互斥：打开一个时关掉其余。"""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._popovers: list[Popover] = []

    @property
    def popovers(self) -> tuple[Popover, ...]:
        return tuple(self._popovers)

    def add(self, popover: Popover) -> None:
        if popover in self._popovers:
            return
        self._popovers.append(popover)
        popover.destroyed.connect(lambda _=None, item=popover: self._forget(item))

    def _forget(self, popover: Popover) -> None:
        if popover in self._popovers:
            self._popovers.remove(popover)

    def toggle(
        self,
        popover: Popover,
        anchor: QWidget,
        *,
        align: Literal["left", "right"] = "left",
    ) -> None:
        for other in tuple(self._popovers):
            if other is not popover and other.isVisible():
                other.close()
        popover.toggle_for(anchor, align=align)

    def close_all(self) -> None:
        for popover in tuple(self._popovers):
            if popover.isVisible():
                popover.close()