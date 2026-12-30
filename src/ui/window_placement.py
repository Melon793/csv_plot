"""二级窗口多屏定位与几何恢复工具。

统一处理：

- 解析现存屏幕的可用区域（支持注入矩形，便于多屏测试）；
- 按外框（含标题栏/边框）选屏、居中、收缩与 clamp；
- 恢复 ``QWidget.saveGeometry()`` 数据时校验屏幕有效性并 clamp；
- 无记忆/失效时居中于父窗口所在屏幕（而不是固定主屏）。

所有坐标均以 Qt 全局坐标（逻辑像素）计算。选屏/相交/clamp 使用窗口外框，
写入窗口前按 frame margins 换算为客户区坐标交给 ``setGeometry``。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Sequence

from PySide6.QtCore import QByteArray, QPoint, QRect, QSize, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

#: 无任何屏幕信息时的兜底可用区域（与导出工作台既有兜底一致）。
FALLBACK_AVAILABLE_RECT = QRect(0, 0, 1200, 800)


def _is_valid_rect(rect: QRect | None) -> bool:
    return (
        rect is not None
        and not rect.isNull()
        and rect.width() > 0
        and rect.height() > 0
    )


def _widget_alive(widget: QWidget | None) -> bool:
    if widget is None:
        return False
    try:
        return bool(isValid(widget))
    except (RuntimeError, TypeError):
        return False


# ---------------------------------------------------------------------------
# 屏幕解析
# ---------------------------------------------------------------------------


def current_available_rects() -> list[QRect]:
    """返回当前所有现存屏幕的 availableGeometry 列表。

    模块内**唯一**读取 QGuiApplication.screens() 的位置；测试可通过
    monkeypatch 本函数注入多屏矩形。
    """
    try:
        screens = QGuiApplication.screens()
    except (RuntimeError, AttributeError):
        return []
    rects: list[QRect] = []
    for screen in screens:
        if screen is None:
            continue
        try:
            available = screen.availableGeometry()
        except (RuntimeError, AttributeError):
            continue
        if _is_valid_rect(available):
            rects.append(QRect(available))
    return rects


def _resolve_rects(
    available_rects: Sequence[QRect] | None,
) -> list[QRect]:
    if available_rects is not None:
        rects = [
            QRect(rect)
            for rect in available_rects
            if _is_valid_rect(QRect(rect))
        ]
    else:
        rects = current_available_rects()
    if not rects:
        return [QRect(FALLBACK_AVAILABLE_RECT)]
    return rects


def select_screen_rect(
    rect: QRect, available_rects: Sequence[QRect]
) -> QRect | None:
    """从 available_rects 中选与 rect 正面积相交且面积最大者。

    并列时取列表靠前者；相切/零面积/无交集返回 None。
    """
    rect = QRect(rect)
    if not _is_valid_rect(rect):
        return None
    best_rect: QRect | None = None
    best_area = 0
    for candidate in available_rects:
        candidate = QRect(candidate)
        if not _is_valid_rect(candidate):
            continue
        inter = rect.intersected(candidate)
        if inter.width() <= 0 or inter.height() <= 0:
            continue
        area = inter.width() * inter.height()
        if area > best_area:
            best_area = area
            best_rect = candidate
    return QRect(best_rect) if best_rect is not None else None


def screen_for_rect(
    rect: QRect, available_rects: Sequence[QRect] | None = None
) -> QRect | None:
    """按屏幕可用区域选与 rect 最大相交的屏幕；无交集返回 None。"""
    rects = _resolve_rects(available_rects)
    return select_screen_rect(QRect(rect), rects)


def _point_distance_sq_to_rect(point: QPoint, rect: QRect) -> int:
    if rect.left() <= point.x() <= rect.right():
        dx = 0
    else:
        dx = min(abs(point.x() - rect.left()), abs(point.x() - rect.right()))
    if rect.top() <= point.y() <= rect.bottom():
        dy = 0
    else:
        dy = min(abs(point.y() - rect.top()), abs(point.y() - rect.bottom()))
    return dx * dx + dy * dy


def available_rect_at_point(
    point: QPoint, available_rects: Sequence[QRect] | None = None
) -> QRect:
    """返回全局点所在屏幕的可用区域（不包含时取最近屏幕；并列取靠前）。"""
    rects = _resolve_rects(available_rects)
    for rect in rects:
        if rect.contains(point):
            return QRect(rect)
    best = rects[0]
    best_dist = _point_distance_sq_to_rect(point, best)
    for rect in rects[1:]:
        dist = _point_distance_sq_to_rect(point, rect)
        if dist < best_dist:
            best = rect
            best_dist = dist
    return QRect(best)


def _widget_global_frame_rect(widget: QWidget | None) -> QRect | None:
    if not _widget_alive(widget):
        return None
    try:
        if widget.isWindow():
            frame = QRect(widget.frameGeometry())
            if _is_valid_rect(frame):
                return frame
            geom = QRect(widget.geometry())
            return geom if _is_valid_rect(geom) else None
        geom = QRect(widget.geometry())
        if _is_valid_rect(geom):
            # 非顶层子控件：geometry() 相对父控件，mapToGlobal() 接受自身
            # 局部坐标，传入 geom.topLeft() 会把局部偏移双重叠加。
            top_left = widget.mapToGlobal(QPoint(0, 0))
            return QRect(top_left, geom.size())
        return None
    except (RuntimeError, TypeError):
        return None


def available_rect_for_widget(
    widget: QWidget | None,
    available_rects: Sequence[QRect] | None = None,
) -> QRect:
    """返回 widget 所在屏幕的可用区域。

    优先以 widget 外框中心点选屏；未落入任何屏幕时取外框与屏幕最大相交者；
    仍无则取列表第一个（主屏兜底）。widget 为空/已销毁同样兜底第一项。
    """
    rects = _resolve_rects(available_rects)
    frame = _widget_global_frame_rect(widget)
    if frame is None or not _is_valid_rect(frame):
        return QRect(rects[0])
    center = frame.center()
    for rect in rects:
        if rect.contains(center):
            return QRect(rect)
    best = select_screen_rect(frame, rects)
    if best is not None:
        return QRect(best)
    return QRect(rects[0])


# ---------------------------------------------------------------------------
# 纯几何计算
# ---------------------------------------------------------------------------


def clamp_rect_to_available(rect: QRect, available: QRect) -> QRect:
    """把外框矩形收缩/移位到 available 内。

    - available 无效时返回原矩形；
    - 宽高不超过 available；
    - 位置完整落在 available 内；负坐标屏幕同样适用。
    """
    rect = QRect(rect)
    available = QRect(available)
    if not _is_valid_rect(available):
        return QRect(rect)
    width = max(1, rect.width())
    height = max(1, rect.height())
    width = min(width, available.width())
    height = min(height, available.height())
    width = max(1, width)
    height = max(1, height)
    min_x = available.x()
    min_y = available.y()
    max_x = available.x() + available.width() - width
    max_y = available.y() + available.height() - height
    x = max(min_x, min(rect.x(), max_x))
    y = max(min_y, min(rect.y(), max_y))
    return QRect(x, y, width, height)


def rect_for_centered_window(
    size: QSize, reference: QRect, available: QRect
) -> QRect:
    """以 reference 中心居中放置 size，再 clamp 到 available。"""
    width = max(1, size.width())
    height = max(1, size.height())
    if not _is_valid_rect(reference):
        reference = available
    if not _is_valid_rect(reference):
        return QRect(0, 0, width, height)
    x = reference.x() + (reference.width() - width) // 2
    y = reference.y() + (reference.height() - height) // 2
    return clamp_rect_to_available(QRect(x, y, width, height), available)


# ---------------------------------------------------------------------------
# 外框/客户区坐标换算
# ---------------------------------------------------------------------------


def outer_frame_rect(window: QWidget) -> QRect:
    """读取窗口外框（含标题栏/边框）的全局矩形。

    隐藏窗口在部分平台上 frameGeometry() 还未包含边框（与 geometry() 相等），
    此时触发一次 winId() 促生原生窗口后再读取；仍相等按零边框处理。
    """
    if not _widget_alive(window):
        return QRect()
    try:
        frame = QRect(window.frameGeometry())
        geom = QRect(window.geometry())
    except RuntimeError:
        return QRect()
    if not _is_valid_rect(frame):
        frame = QRect(geom)
    if not _is_valid_rect(geom):
        geom = QRect(frame)
    if not _is_valid_rect(frame):
        return QRect()
    try:
        is_visible = bool(window.isVisible())
    except RuntimeError:
        return QRect()
    if not is_visible and frame == geom:
        try:
            window.winId()
        except (RuntimeError, AttributeError):
            return frame
        try:
            frame2 = QRect(window.frameGeometry())
        except RuntimeError:
            return frame
        if _is_valid_rect(frame2):
            frame = frame2
    return frame


def frame_margins(window: QWidget) -> tuple[int, int, int, int]:
    """返回 (left, top, right, bottom) 外框相对客户区的边距。"""
    frame = outer_frame_rect(window)
    if not _is_valid_rect(frame):
        return (0, 0, 0, 0)
    try:
        geom = QRect(window.geometry())
    except RuntimeError:
        return (0, 0, 0, 0)
    if not _is_valid_rect(geom):
        return (0, 0, 0, 0)
    left = max(0, geom.left() - frame.left())
    top = max(0, geom.top() - frame.top())
    right = max(0, frame.right() - geom.right())
    bottom = max(0, frame.bottom() - geom.bottom())
    return (left, top, right, bottom)


def _client_rect_for_outer(window: QWidget, outer: QRect) -> QRect:
    left, top, right, bottom = frame_margins(window)
    width = max(1, outer.width() - left - right)
    height = max(1, outer.height() - top - bottom)
    return QRect(outer.x() + left, outer.y() + top, width, height)


def _set_outer_geometry(window: QWidget, outer: QRect) -> None:
    client = _client_rect_for_outer(window, outer)
    try:
        window.setGeometry(client)
    except RuntimeError:
        pass


def _minimum_outer_size(window: QWidget) -> tuple[int, int]:
    left, top, right, bottom = frame_margins(window)
    try:
        min_w = max(1, int(window.minimumWidth()))
        min_h = max(1, int(window.minimumHeight()))
    except RuntimeError:
        min_w = min_h = 1
    return (min_w + left + right, min_h + top + bottom)


def _fit_outer_rect(window: QWidget, desired_outer: QRect, available: QRect) -> QRect:
    """将期望外框收缩/移位到 available，尊重窗口最小尺寸。

    若最小外框仍大于可用区域，保留最小外框并保证其左上角在 available 内
    （至少标题栏/关闭按钮可见）。
    """
    available = QRect(available)
    desired = QRect(desired_outer)
    if not _is_valid_rect(available):
        return desired
    if not _is_valid_rect(desired):
        desired = QRect(available.x(), available.y(), 1, 1)
    min_outer_w, min_outer_h = _minimum_outer_size(window)
    width = max(desired.width(), min_outer_w)
    height = max(desired.height(), min_outer_h)
    if width > available.width():
        width = max(min_outer_w, available.width())
    if height > available.height():
        height = max(min_outer_h, available.height())
    if width > available.width():
        x = available.x()
    else:
        max_x = available.x() + available.width() - width
        x = max(available.x(), min(desired.x(), max_x))
    if height > available.height():
        y = available.y()
    else:
        max_y = available.y() + available.height() - height
        y = max(available.y(), min(desired.y(), max_y))
    return QRect(x, y, width, height)


# ---------------------------------------------------------------------------
# 窗口级操作
# ---------------------------------------------------------------------------


def center_window_on_parent(
    window: QWidget,
    parent: QWidget | None = None,
    *,
    available_rects: Sequence[QRect] | None = None,
    allow_resize: bool = True,
) -> None:
    """无记忆默认定位：父窗口存在则居中于父窗口外框，否则其可用区居中。

    最终外框限制在父窗口（或主屏）所在屏幕可用区内；不改变可见性。
    allow_resize=False 时只移动不收缩（保留调用方已设定的尺寸）。
    """
    if not _widget_alive(window):
        return
    rects = _resolve_rects(available_rects)
    parent_frame = _widget_global_frame_rect(parent)
    if (
        parent_frame is not None
        and _is_valid_rect(parent_frame)
        and select_screen_rect(parent_frame, rects) is not None
    ):
        available = available_rect_for_widget(parent, available_rects)
        reference = parent_frame
    else:
        available = QRect(rects[0])
        reference = QRect(available)
    try:
        client_size = window.size()
    except RuntimeError:
        return
    left, top, right, bottom = frame_margins(window)
    outer_w = max(1, client_size.width() + left + right)
    outer_h = max(1, client_size.height() + top + bottom)
    if _is_valid_rect(reference):
        x = reference.x() + (reference.width() - outer_w) // 2
        y = reference.y() + (reference.height() - outer_h) // 2
    else:
        x = available.x() + (available.width() - outer_w) // 2
        y = available.y() + (available.height() - outer_h) // 2
    desired = QRect(x, y, outer_w, outer_h)
    if allow_resize:
        fitted = _fit_outer_rect(window, desired, available)
    else:
        if outer_w > available.width():
            target_x = available.x()
        else:
            max_x = available.x() + available.width() - outer_w
            target_x = max(available.x(), min(x, max_x))
        if outer_h > available.height():
            target_y = available.y()
        else:
            max_y = available.y() + available.height() - outer_h
            target_y = max(available.y(), min(y, max_y))
        fitted = QRect(target_x, target_y, outer_w, outer_h)
    current = outer_frame_rect(window)
    if not _is_valid_rect(current) or fitted != current:
        _set_outer_geometry(window, fitted)


def clamp_window_to_available(
    window: QWidget,
    available: QRect,
    *,
    allow_resize: bool = True,
) -> QRect:
    """把窗口当前外框 clamp 到 available，返回最终外框。

    allow_resize=False 时保持外框尺寸只移动位置（用于锚点右对齐）；
    尺寸大于可用区时贴可用区左上角。
    """
    if not _widget_alive(window):
        return QRect()
    available = QRect(available)
    current = outer_frame_rect(window)
    if not _is_valid_rect(current) or not _is_valid_rect(available):
        return current
    if allow_resize:
        target = _fit_outer_rect(window, current, available)
    else:
        width = current.width()
        height = current.height()
        if width > available.width():
            x = available.x()
        else:
            max_x = available.x() + available.width() - width
            x = max(available.x(), min(current.x(), max_x))
        if height > available.height():
            y = available.y()
        else:
            max_y = available.y() + available.height() - height
            y = max(available.y(), min(current.y(), max_y))
        target = QRect(x, y, width, height)
    if target != current:
        _set_outer_geometry(window, target)
    return target


def restore_geometry_on_screen(
    window: QWidget,
    geometry: Any,
    *,
    available_rects: Sequence[QRect] | None = None,
    allow_maximized: bool = True,
) -> bool:
    """恢复窗口几何并在现存屏幕内校验/clamp。

    返回 True 表示恢复成功（几何有效且已限制在目标屏幕可用区域）；
    False 表示无存档/类型非法/恢复失败/完全不在现存屏幕，调用方应走默认定位。
    """
    if not _widget_alive(window):
        return False
    if not isinstance(geometry, (QByteArray, bytes, bytearray)):
        return False
    if isinstance(geometry, QByteArray):
        if geometry.isEmpty():
            return False
    elif len(geometry) == 0:
        return False
    try:
        restored = bool(window.restoreGeometry(geometry))
    except (TypeError, RuntimeError, ValueError):
        return False
    if not restored:
        return False
    try:
        was_maximized = bool(window.isMaximized())
        was_minimized = bool(window.isMinimized())
        normal_client = QRect(window.normalGeometry())
        if not _is_valid_rect(normal_client):
            normal_client = QRect(window.geometry())
        # 先回到普通态再读取 frame_margins，避免跨窗口态边距差异造成漂移。
        if was_maximized or was_minimized:
            window.setWindowState(Qt.WindowState.WindowNoState)
    except RuntimeError:
        return False
    left, top, right, bottom = frame_margins(window)
    normal_outer = QRect(
        normal_client.x() - left,
        normal_client.y() - top,
        max(1, normal_client.width() + left + right),
        max(1, normal_client.height() + top + bottom),
    )
    target = screen_for_rect(normal_outer, available_rects)
    if target is None:
        return False
    fitted = _fit_outer_rect(window, normal_outer, target)
    if not (was_maximized and allow_maximized and not was_minimized and fitted == normal_outer):
        _set_outer_geometry(window, fitted)
    if was_maximized and allow_maximized:
        try:
            window.setWindowState(Qt.WindowState.WindowMaximized)
        except RuntimeError:
            pass
    elif was_maximized and not allow_maximized:
        try:
            window.setWindowState(Qt.WindowState.WindowNoState)
        except RuntimeError:
            pass
    return True


def _outer_rect_from_client(window: QWidget, client: QRect) -> QRect:
    left, top, right, bottom = frame_margins(window)
    return QRect(
        client.x() - left,
        client.y() - top,
        max(1, client.width() + left + right),
        max(1, client.height() + top + bottom),
    )


def ensure_window_on_screen(
    window: QWidget,
    parent: QWidget | None = None,
    *,
    available_rects: Sequence[QRect] | None = None,
) -> None:
    """确保窗口当前外框落在某个现存屏幕内，不调用 restoreGeometry。

    最大化窗口不能直接对最大化外框 setGeometry（会退出最大化并丢失
    普通态尺寸）：改为按 normalGeometry 校验；普通态仍有效且无需调整时
    保持最大化原状，需要 clamp/回退时才退出最大化→应用普通态→再恢复。
    """
    if not _widget_alive(window):
        return
    try:
        maximized = bool(window.isMaximized())
        minimized = bool(window.isMinimized())
        fullscreen = bool(window.isFullScreen())
    except RuntimeError:
        return
    if fullscreen or minimized:
        return
    if maximized:
        try:
            normal_client = QRect(window.normalGeometry())
            if not _is_valid_rect(normal_client):
                normal_client = QRect(window.geometry())
        except RuntimeError:
            return
        normal_outer = _outer_rect_from_client(window, normal_client)
        target = screen_for_rect(normal_outer, available_rects)
        if target is not None:
            fitted = _fit_outer_rect(window, normal_outer, target)
            if fitted == normal_outer:
                return
            try:
                window.setWindowState(Qt.WindowState.WindowNoState)
            except RuntimeError:
                return
            _set_outer_geometry(window, fitted)
            try:
                window.setWindowState(Qt.WindowState.WindowMaximized)
            except RuntimeError:
                pass
            return
        # 普通态记忆落已不存在的屏幕：退出最大化后按父窗口屏幕回退，
        # 再恢复最大化偏好（最大化窗口在有效屏内铺满）。
        try:
            window.setWindowState(Qt.WindowState.WindowNoState)
        except RuntimeError:
            return
        center_window_on_parent(window, parent, available_rects=available_rects)
        try:
            window.setWindowState(Qt.WindowState.WindowMaximized)
        except RuntimeError:
            pass
        return
    outer = outer_frame_rect(window)
    target = screen_for_rect(outer, available_rects) if _is_valid_rect(outer) else None
    if target is not None:
        clamp_window_to_available(window, target, allow_resize=True)
    else:
        center_window_on_parent(window, parent, available_rects=available_rects)


# ---------------------------------------------------------------------------
# 几何记忆读写
# ---------------------------------------------------------------------------


class WindowGeometryMemory:
    """二级窗口几何保存与恢复的统一策略封装。"""

    def __init__(
        self,
        *,
        getter: Callable[[], Any],
        setter: Callable[[Any], None],
        keep_maximized: bool = True,
        clear_on_maximized: bool = False,
    ) -> None:
        self._getter = getter
        self._setter = setter
        self.keep_maximized = keep_maximized
        self.clear_on_maximized = clear_on_maximized

    @classmethod
    def for_host_attr(
        cls,
        host_getter: Callable[[], Any],
        attr_name: str,
        *,
        require_attr: bool = False,
        keep_maximized: bool = True,
        clear_on_maximized: bool = False,
    ) -> WindowGeometryMemory:
        """从宿主对象属性读写几何数据。"""

        def getter() -> Any:
            host = host_getter()
            if host is None:
                return None
            return getattr(host, attr_name, None)

        def setter(value: Any) -> None:
            host = host_getter()
            if host is None:
                return
            if require_attr and not hasattr(host, attr_name):
                return
            setattr(host, attr_name, value)

        return cls(
            getter=getter,
            setter=setter,
            keep_maximized=keep_maximized,
            clear_on_maximized=clear_on_maximized,
        )

    @classmethod
    def for_settings(
        cls,
        getter_name: str,
        setter_name: str,
        *,
        keep_maximized: bool = True,
        clear_on_maximized: bool = False,
    ) -> WindowGeometryMemory:
        """通过 AppSettings 读写几何数据（每次延迟构造以兼容测试重置）。"""

        def getter() -> Any:
            from src.core.settings import AppSettings

            settings = AppSettings()
            return getattr(settings, getter_name)()

        def setter(value: Any) -> None:
            from src.core.settings import AppSettings

            settings = AppSettings()
            getattr(settings, setter_name)(value)

        return cls(
            getter=getter,
            setter=setter,
            keep_maximized=keep_maximized,
            clear_on_maximized=clear_on_maximized,
        )

    def save(self, window: QWidget) -> bool:
        """按策略保存窗口几何，返回是否执行了写入。"""
        if window.isMinimized():
            if self.clear_on_maximized:
                self._setter(None)
                return True
            return False
        if window.isMaximized() and not self.keep_maximized:
            if self.clear_on_maximized:
                self._setter(None)
                return True
            return False
        self._setter(window.saveGeometry())
        return True

    def restore(
        self,
        window: QWidget,
        *,
        allow_maximized: bool | None = None,
        available_rects: Sequence[QRect] | None = None,
    ) -> bool:
        """读取几何并委托 restore_geometry_on_screen。"""
        geom = self._getter()
        if geom is None:
            return False
        return restore_geometry_on_screen(
            window,
            geom,
            available_rects=available_rects,
            allow_maximized=(
                self.keep_maximized if allow_maximized is None else allow_maximized
            ),
        )
