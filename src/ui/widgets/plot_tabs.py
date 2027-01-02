"""绘图区标签容器（PlotTabsWidget）。

设计文档 §4.4：选 ``QTabWidget`` 子类，可拖动 / 省略号；标签尾部放「＋」
新建页（平时跟随最后一个标签，页签放不下时停到暂存区胶囊左侧的预留槽）。
**不启用** ``setTabBarAutoHide(True)``：它会把「＋」一并隐藏，导致只有一页时
入口消失。

未加载数据时整个标签栏隐藏（同 VSCode：无文件即无标签栏），数据闸门
``set_new_page_enabled(True)`` 开启后显示且从此常显——空标签没有信息量，
加载前隐藏能让绘图区上移、入口心智更简单。

标签为 VSCode 扁平风：无圆角、激活页顶部 2px 强调线、标签相互贴合。关闭
按钮与「＋」均为 QPainter 矢量自绘：QSS 无法控制原生关闭图标的尺寸与对齐
（Windows 下贴右缘、竖直偏下），文本字形则随平台基线漂移；自绘后三平台
观感一致且任意 DPI 清晰。**例外声明（D-g，C10）**：×/＋ 的扁平 glyph＋
hover 灰圆底是 IDE tab strip 语言，与原生 bevel/autoRaise 冲突，故不迁
ChromeButton——例外覆盖字形＋hover 壳整体，不只字形（判据见 theme.py）。
角位 ⌄/胶囊则迁 ChromeButton 原生壳（C10b D-f）：chrome 归平台，品牌蓝
只作字形/计数内容。

「＋」的落位由 ``_TabsBar.tabLayoutChange`` 官方布局钩子驱动：插 / 删 /
拖动 / **重命名**等一切布局变化都会重算位置（PySide6 未暴露信号版
``tabLayoutChanged``，故经 ``setTabBar`` 挂入子类重写虚方法）。

原生滚动箭头不再显示（方向 B）：溢出导航由页签区滚轮（T4）与角位「▾」
页目录（T6）承担，右缘让位给页签。按钮本体保留为隐藏态——Qt 无公开滚动
API，滚轮经程序化 ``click()`` 驱动其内部偏移；Qt 每次布局会重新显示它们，
``tabLayoutChange`` 钩子里再藏回去。

本类只负责标签交互与信号转发，页对象的增删与切页时序由 MainWindow 掌握。
"""

from __future__ import annotations

import html

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QScrollArea,
    QStyle,
    QTabBar,
    QTabWidget,
    QToolTip,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.core.config import widget_alive
from src.ui import theme
from src.ui.drag_drop import SHELF_MIME_FORMAT
from src.ui.drag_visuals import DRAG_ACCENT, DRAG_ACCENT_SOFT
from src.ui.widgets.chrome_button import ChromeButton, native_push_height

#: 绘图页数量上限（设计文档 §4.4；2026-11-20 由 8 提升到 16）
MAX_PAGES = 16

#: 仅剩一页时的关闭说明（× / 右键 / 页目录行共用一份文案）。
#: 至少保留一页是硬不变量：交互侧不关页，只指向「清空当前页」这条重来路径。
LAST_PAGE_CLOSE_HINT = "仅剩一页，无法关闭；如需重来请用页签右键「清空当前页」"

#: 「＋」预留槽宽度：页签放不下时停到暂存区胶囊左侧，避免压住最后一个页签的关闭按钮
_PLUS_SLOT_WIDTH = 28

#: 页签宽度上限（V-A fit 语义）：VSCode 默认 fit 不压缩、按完整标签宽布局，
#: 放不下就溢出滚动。经典 fit 无上限，但本页名可为很长 CJK，故封顶 200px，
#: 超出截断＋T1 全名 tooltip 兜底。短签保持自然宽（main 口径，不人为撑宽）。
#: Windows 字体度量不同，常量合并前需复测。
_TAB_MAX_WIDTH = 200

#: 溢出指示条高度（V-A）：对齐 VSCode 标题栏滚动条默认 3px；仅指示不交互
_OVERFLOW_BAR_HEIGHT = 3

#: 指示条 auto-hide 延迟（对齐 VSCode HIDE_TIMEOUT=500）：停止滚动且鼠标
#: 不在页签栏上 500ms 后隐藏；鼠标在栏上期间常显，离开立即隐藏
_OVERFLOW_BAR_HIDE_MS = 500

#: 角位容器右缘留白（与胶囊保持视觉间距）
_CORNER_RIGHT_MARGIN = 2

#: 曲线暂存区入口回滚开关：False 时只保留 top_bar 旧按钮（MainWindow 同步读它）
_SHELF_CAPSULE_ENTRY = True

#: 角位胶囊尺寸（方案 A＋F1）：52×24 chip＝14px 字形＋4px 间距＋内联计数；
#: 宽度写死（G1/G4——角位只按 sizeHint 留位，且窄窗只剩 2px 余量）。
#: 高 24＝mac Mini 档默认高（qmacstyle_mac.mm:356 pushButtonDefaultHeight
#: {32,28,24}）：高度恰等于尺寸档默认高才画圆角 aqua，其余一律方 bezel
#: （cocoaControlType :1826）——对齐 Mini 档＋WA_MacMiniSize 后与顶栏
#: 原生钮同族圆角（F1，激活态实证）。Win/Fusion 忽略该属性。
_SHELF_CAPSULE_SIZE = QSize(52, 24)

#: 页目录按钮尺寸（T6＋F1 Mini 档同族）：角位变为 [＋槽 28][▾ 24][胶囊 52]；
#: G1 口径 sizeHint=fixedSize
_DIR_BUTTON_SIZE = QSize(24, 24)

#: 目录行高（含 footer 新建行）：固定值消除 Win/mac 字体度量差，列表节奏恒等
_DIR_ROW_HEIGHT = 26

#: 标签栏底色：角位容器与页签栏共用，保持右缘视觉连续
_TAB_BAR_BG = "#f3f3f3"

#: 激活页顶部强调线（与拖拽视觉同一份品牌蓝）
_ACCENT_COLOR = DRAG_ACCENT

#: 标签栏样式：VSCode 扁平风——选中页白底 + 顶部强调线，未选中透明，
#: 标签相互贴合，pane 顶边 1px 分隔线衔接绘图区。
#: 未选中页也画 2px 透明顶边占位，切换选中时高度不跳动。
#: 只作用于本控件的 QTabBar 内部，不影响页内容控件。
#: 注意：macOS 原生样式会在 QSS 之上再画一层 #bebebe 的 tab bar base，
#: 必须配合 ``tabBar().setDrawBase(False)`` 才看得到这里的底色。
_TABS_STYLE = f"""
QTabWidget::pane {{ border: 0; border-top: 1px solid #e5e5e5; }}
QTabBar {{ background: {_TAB_BAR_BG}; }}
QTabBar::tab {{
    background: transparent;
    color: #616161;
    padding: 4px 8px 4px 10px;
    margin: 0;
    border-top: 2px solid transparent;
}}
QTabBar::tab:hover:!selected {{ background: #eaeaea; }}
QTabBar::tab:selected {{
    background: #ffffff;
    color: #1f1f1f;
    border-top: 2px solid {_ACCENT_COLOR};
}}
"""


class _FlatIconButton(QToolButton):
    """扁平图标按钮基类：hover 圆角灰底 + 自绘字形（D-g 例外，仅 ×/＋）。

    不用 QIcon/QSS image：位图在 150% DPI 下模糊、qproperty-icon 无法随
    状态变色；直接在 paintEvent 里矢量绘制最稳。子类实现 ``_draw_glyph``。

    例外判据（theme.py / C10）：扁平 glyph＋hover 灰圆底是 IDE tab strip
    语言，与原生 bevel/autoRaise 冲突——例外覆盖字形＋hover 壳整体。
    角位「切换/容器入口」（⌄、胶囊）已迁 ChromeButton 原生壳（C10b）。
    """

    _COLOR_NORMAL = "#8a8a8a"
    _COLOR_HOVER = "#1f1f1f"
    _COLOR_DISABLED = "#b5b5b5"
    _BG_HOVER = QColor("#e0e0e0")
    _BG_PRESSED = QColor("#dcdcdc")
    _BG_RADIUS = 4

    #: 历史 chip 机制（C8b 白底圆角壳）已迁 ChromeButton；此位恒 False，
    #: 保留供「＋/× 保持扁平」断言（test_plot_tabs_widget）零改动存活。
    _CHIP_REST = False

    def __init__(self, parent=None):
        super().__init__(parent)
        # 不抢焦点：点完后焦点应留在原交互入口（如搜索框）
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def _base_color(self) -> str:
        """常态字形颜色，悬停/禁用时在 ``_glyph_color`` 里覆盖。"""
        return self._COLOR_NORMAL

    def _glyph_color(self) -> QColor:
        if not self.isEnabled():
            return QColor(self._COLOR_DISABLED)
        return QColor(self._COLOR_HOVER if self.underMouse() else self._base_color())

    def _draw_glyph(self, painter: QPainter, color: QColor) -> None:
        raise NotImplementedError

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.isEnabled() and self.underMouse():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._BG_PRESSED if self.isDown() else self._BG_HOVER)
            painter.drawRoundedRect(
                self.rect().adjusted(1, 1, -1, -1), self._BG_RADIUS, self._BG_RADIUS
            )
        self._draw_glyph(painter, self._glyph_color())
        painter.end()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().leaveEvent(event)
        self.update()


class _CloseTabButton(_FlatIconButton):
    """自绘关闭按钮：18×18 内画 10px 细「×」。

    字形颜色随所在页是否激活微调（VSCode 行为）。点击经所属
    PlotTabsWidget 直发 ``close_page_requested``；仅剩一页时由
    ``_sync_close_buttons`` 置灰（禁用色 + 无 hover 底），点击不发射。
    """

    _PEN_WIDTH = 1.4

    def _base_color(self) -> str:
        bar = self.parent()
        if isinstance(bar, QTabBar):
            for index in range(bar.count()):
                if bar.tabButton(index, QTabBar.ButtonPosition.RightSide) is self:
                    return "#5a5a5a" if index == bar.currentIndex() else self._COLOR_NORMAL
        return self._COLOR_NORMAL

    def _draw_glyph(self, painter: QPainter, color: QColor) -> None:
        center = QPointF(self.rect().center())
        half = 4.3  # 10px 字形：10/2 - 笔宽的一半留白
        pen = QPen(color, self._PEN_WIDTH)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(center + QPointF(-half, -half), center + QPointF(half, half))
        painter.drawLine(center + QPointF(half, -half), center + QPointF(-half, half))


class _NewPageButton(_FlatIconButton):
    """自绘「＋」：替代 16px 文本字形（Windows 基线漂移导致不居中）。"""

    _COLOR_NORMAL = "#555555"
    _COLOR_HOVER = "#111111"
    _BG_RADIUS = 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("newPageButton")

    def _draw_glyph(self, painter: QPainter, color: QColor) -> None:
        center = QPointF(self.rect().center())
        arm = 6.5  # 13px 十字
        pen = QPen(color, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawLine(center + QPointF(0, -arm), center + QPointF(0, arm))
        painter.drawLine(center + QPointF(-arm, 0), center + QPointF(arm, 0))


class _ShelfCapsuleButton(ChromeButton):
    """页签栏右端 52×24 胶囊的曲线暂存区入口：原生壳＋字形＋内联计数。

    chrome 归平台（C10b D-f）：壳走 ChromeButton 的 QStyle 委托，
    checked/hover/pressed/disabled 由 state 位免费；品牌蓝只作内容
    （checked/drop-hot 时字形与计数切 ACCENT）。几何保 52×24（G1＋F1 Mini 档）。

    它同时是 **drop 落点**：浮窗关着时也必须能收拖拽（否则退回"先开窗才能
    拖"的鸡生蛋）。只发信号、不持有 shelf 引用（分层见模块 docstring），
    由 MainWindow 同步消费 ``drop_requested`` 里那个原始 ``QDropEvent``。

    Signals:
        toggle_requested(bool): 点击切换浮窗，参数是点击后的勾选态。
        drop_requested(object): 可接收的拖拽落下，转发同一个 QDropEvent。
        drag_hovered(bool): 拖拽进入/离开（供悬停探出去重）。
    """

    toggle_requested = Signal(bool)
    drop_requested = Signal(object)
    drag_hovered = Signal(bool)

    _BADGE_MAX = 99

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("shelfCapsule")
        self.setCheckable(True)
        self.setAcceptDrops(True)
        # F3：高＝平台自然 push 高（与顶栏同高；F1 Mini 24 矮一档真机报障）；
        # mac 自然高＝Large 档默认高→圆角无需尺寸属性
        # G1：角位布局只认 sizeHint，setFixedSize 与 sizeHint 必须一致；
        # 不一致会让胶囊溢出右缘被裁（setFixedSize 单独用实测裁 7px）。
        self._chrome_size = QSize(_SHELF_CAPSULE_SIZE.width(), native_push_height())
        self.setFixedSize(self._chrome_size)
        self._count = 0
        self._drag_hot = False
        self.clicked.connect(self._on_clicked)
        self._sync_tooltip()
        # G3：数据闸门开启前不得露面（未加载数据时页签栏整体隐藏，角位不跟随）
        self.setVisible(False)

    # -- 几何 ----------------------------------------------------------
    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        return QSize(self._chrome_size)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        return QSize(self._chrome_size)

    # -- 对外状态 ------------------------------------------------------
    def set_count(self, count: int) -> None:
        self._count = max(0, int(count))
        self._sync_tooltip()
        self.update()

    def count(self) -> int:
        return self._count

    def _sync_tooltip(self) -> None:
        self.setToolTip(
            f"暂存区（{self._count} 条）：把图例/变量列表拖到这里，"
            "Ctrl+Shift+S 开关"
        )

    def _on_clicked(self, checked: bool) -> None:
        self.toggle_requested.emit(bool(checked))

    # -- 拖拽 ----------------------------------------------------------
    @staticmethod
    def _can_accept(mime) -> bool:
        """只收变量名拖拽；托盘自身 MIME 拖回胶囊必须拒绝（否则自己吃自己）。"""
        return (
            mime is not None
            and mime.hasText()
            and not mime.hasFormat(SHELF_MIME_FORMAT)
        )

    def _set_drag_hot(self, hot: bool) -> None:
        if hot == self._drag_hot:
            return
        self._drag_hot = hot
        self.update()
        self.drag_hovered.emit(hot)

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._can_accept(event.mimeData()):
            self._set_drag_hot(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._can_accept(event.mimeData()):
            self._set_drag_hot(True)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        # 依赖 layout_manager 的 DragLeave 定向放行才收得到（应用级过滤器默认吞掉）
        self._set_drag_hot(False)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        accepted = self._can_accept(event.mimeData())
        # 兜底复位：不能只指望 DragLeave——应用级过滤器会吞掉它（G6）
        self._set_drag_hot(False)
        if not accepted:
            event.ignore()
            return
        # accept 由接收方决定：MainWindow 把同一个 event 转给托盘 dropEvent
        self.drop_requested.emit(event)

    # -- 绘制 ----------------------------------------------------------
    def _glyph_color(self) -> QColor:
        # checked/drop-hot＝内容标记：字形与计数切 ACCENT（壳保持平台态）。
        # 优先级 checked/hot > disabled 沿袭 C8b 旧实现（评审 r1 P2-5 留痕）：
        # 浮窗开着时加载新数据会到 disabled+checked 态，禁用壳上仍画品牌蓝。
        if self.isChecked() or self._drag_hot:
            return QColor(_ACCENT_COLOR)
        return super()._glyph_color()

    def _draw_content(self, painter: QPainter) -> None:
        """内容层：整组居中布局→字形→计数（壳由基类画，drop 高亮＝内容色）。"""
        self._layout_content(painter)
        self._draw_glyph(painter, self._glyph_color())
        self._draw_count(painter)

    def _layout_content(self, painter: QPainter) -> None:
        """「14px 字形盒＋4px＋计数实测宽」整组水平居中。

        计数宽度随位数变化（0 / 12 / 99+），固定槽位会让单数字时右侧留
        死区、整组偏左（Windows 真机反馈的错位感）；按实测宽居中后左右
        留白恒等。
        """
        text = self._count_text()
        font = painter.font()
        font.setPixelSize(9 if len(text) > 2 else 11)
        font.setBold(True)
        tw = QFontMetrics(font).horizontalAdvance(text)
        group = 14 + 4 + tw
        left = (self.width() - group) / 2
        self._glyph_cx = left + 7
        self._count_rect = QRectF(left + 18, 0, tw, self.height())
        self._count_font = font

    def _count_text(self) -> str:
        return f"{self._BADGE_MAX}+" if self._count > self._BADGE_MAX else str(self._count)

    def _draw_glyph(self, painter: QPainter, color: QColor) -> None:
        """抽屉盒字形（C2）：盖＋盒＋把手三段横线，14px 盒、1.2px 线宽。

        语义＝临时存放的抽屉（多件暂存随取），取代旧「盒＋下箭头」
        （后者读作下载/导入动作）。居左配合 chip 内联计数。
        """
        cx = getattr(self, "_glyph_cx", 15)
        origin = QPointF(cx, self.height() / 2) - QPointF(7, 7)
        pen = QPen(color, 1.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(
            QRectF(origin.x() + 2, origin.y() + 2.4, 10, 3), 0.8, 0.8
        )
        painter.drawLine(
            QPointF(origin.x() + 3, origin.y() + 5.4),
            QPointF(origin.x() + 3, origin.y() + 11.6),
        )
        painter.drawLine(
            QPointF(origin.x() + 3, origin.y() + 11.6),
            QPointF(origin.x() + 11, origin.y() + 11.6),
        )
        painter.drawLine(
            QPointF(origin.x() + 11, origin.y() + 11.6),
            QPointF(origin.x() + 11, origin.y() + 5.4),
        )
        painter.drawLine(
            QPointF(origin.x() + 5.6, origin.y() + 8),
            QPointF(origin.x() + 8.4, origin.y() + 8),
        )

    def _draw_count(self, painter: QPainter) -> None:
        """chip 内联计数（字形右侧 4px，左对齐于整组居中槽）。"""
        painter.setFont(self._count_font)
        painter.setPen(self._glyph_color())
        painter.drawText(
            self._count_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._count_text(),
        )


class _PageDirectoryButton(ChromeButton):
    """角位「▾」页目录入口（T6）：原生壳＋矢量 chevron（C10b D-f）。"""

    _COLOR_NORMAL = "#5a5a5a"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("pageDirectoryButton")
        # F3：高＝平台自然 push 高（与顶栏/«/rail 芯片同高）；mac 自然高＝
        # Large 档默认高→圆角无需尺寸属性（F1 Mini 24 比顶栏矮，真机报障）
        self._chrome_size = QSize(_DIR_BUTTON_SIZE.width(), native_push_height())
        self.setFixedSize(self._chrome_size)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        return QSize(self._chrome_size)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt 命名
        return QSize(self._chrome_size)

    def _draw_glyph(self, painter: QPainter, color: QColor) -> None:
        center = QPointF(self.rect().center())
        pen = QPen(color, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.drawLine(
            QPointF(center.x() - 3.5, center.y() - 1.5),
            QPointF(center.x(), center.y() + 2.5),
        )
        painter.drawLine(
            QPointF(center.x(), center.y() + 2.5),
            QPointF(center.x() + 3.5, center.y() - 1.5),
        )


class _DirectoryRow(QWidget):
    """页目录单行：激活●＋页名＋布局角标＋hover 才现的 ×。"""

    def __init__(self, popup: "_PageDirectoryPopup", index: int,
                 title: str, badge: str, current: bool,
                 closable: bool = True):
        super().__init__(popup._rows_host)
        self._popup = popup
        self._index = index
        self.setObjectName("dirRow")
        self.setFixedHeight(_DIR_ROW_HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(8)
        dot = QLabel(self)
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(
            f"background: {_ACCENT_COLOR if current else 'transparent'};"
            " border-radius: 4px;"
        )
        lay.addWidget(dot)
        name = QLabel(self)
        if current:
            font = name.font()
            font.setBold(True)
            name.setFont(font)
        # 省略必须按最终字体（含加粗）度量：先算省略后加粗会让实际渲染
        # 宽于省略宽，长名行溢出 popup 右缘、挤掉角标与 ×
        fm = QFontMetrics(name.font())
        name.setText(
            fm.elidedText(title, Qt.TextElideMode.ElideRight, popup._NAME_ELIDE_WIDTH)
        )
        name.setToolTip(title)
        # 平台字体更宽时允许收缩裁剪，绝不把行撑出 popup
        name.setMinimumWidth(0)
        policy = name.sizePolicy()
        policy.setHorizontalPolicy(policy.Policy.Ignored)
        name.setSizePolicy(policy)
        lay.addWidget(name, 1)
        if badge:
            badge_label = QLabel(badge, self)
            badge_label.setStyleSheet(
                "color: #8a8a8a; background: #f0f2f5; border-radius: 4px;"
                " padding: 0 6px; font-size: 10px;"
            )
            lay.addWidget(badge_label)
        self._close = _CloseTabButton(self)
        self._close.setFixedSize(16, 16)
        self._close.setEnabled(closable)
        self._close.setToolTip(
            "关闭绘图页" if closable else LAST_PAGE_CLOSE_HINT
        )
        self._close.setVisible(False)
        self._close.clicked.connect(
            lambda _checked=False: popup._on_close(self._index)
        )
        lay.addWidget(self._close)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().paintEvent(event)
        if self.isEnabled() and self.underMouse():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(DRAG_ACCENT_SOFT))
            painter.drawRoundedRect(
                QRectF(self.rect()).adjusted(2, 2, -2, -2), 4, 4
            )
            painter.end()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._close.setVisible(True)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._close.setVisible(False)
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.button() == Qt.MouseButton.LeftButton:
            self._popup._on_select(self._index)
        super().mouseReleaseEvent(event)


class _PlusGlyph(QWidget):
    """纯绘制矢量＋（与角位 _NewPageButton 同源字形），不接收鼠标。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(13, 13)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._color = QColor(_ACCENT_COLOR)

    def set_color(self, color: QColor) -> None:
        self._color = color
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPointF(self.rect().center())
        pen = QPen(self._color, 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        arm = 6.5
        painter.drawLine(center + QPointF(0, -arm), center + QPointF(0, arm))
        painter.drawLine(center + QPointF(-arm, 0), center + QPointF(arm, 0))
        painter.end()


class _DirectoryNewRow(QWidget):
    """目录底部「新建绘图页」行：与目录行同构（同高／同内缩圆角 hover）。

    取代 QPushButton：后者 padding 14 比行 margin 8 高一截、hover 整条方角
    填色、＋ 用文本字形（Windows 基线漂移）——三病根一次根治。键盘可达性
    由 StrongFocus ＋ Enter/Space 补回。
    """

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dirNewRow")
        self.setFixedHeight(_DIR_ROW_HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        lay.setSpacing(8)
        self._glyph = _PlusGlyph(self)
        lay.addWidget(self._glyph)
        self._label = QLabel("新建绘图页", self)
        font = self._label.font()
        font.setBold(True)
        self._label.setFont(font)
        lay.addWidget(self._label, 1)
        self._sync_enabled()

    def _sync_enabled(self) -> None:
        color = _ACCENT_COLOR if self.isEnabled() else "#b5b5b5"
        self._label.setStyleSheet(f"color: {color};")
        self._glyph.set_color(QColor(color))

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802 - Qt 命名
        super().setEnabled(enabled)
        self._sync_enabled()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().paintEvent(event)
        if self.isEnabled() and self.underMouse():
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(DRAG_ACCENT_SOFT))
            painter.drawRoundedRect(
                QRectF(self.rect()).adjusted(2, 2, -2, -2), 4, 4
            )
            painter.end()

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self.isEnabled() and event.key() in (
            Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space
        ):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


class _PageDirectoryPopup(QWidget):
    """锚定在「▾」正下方右对齐的页目录（T6）。

    数据经 owner 的 ``page_list_provider`` 每次打开时实时求值（固定顺序，
    保空间记忆）；点行切页、行尾 × 关页、底部＋新建，全部转发 owner 既有
    信号。``Qt.Popup`` 自带点外关闭，Esc 在 keyPressEvent 补；超高 clamp＋
    滚动（小屏兜底）。不做过滤框与拖拽重排——横条拖拽仍在，16 项可扫读。
    """

    _MAX_WIDTH = 320
    _MIN_WIDTH = 200
    _NAME_ELIDE_WIDTH = 200

    def __init__(self, owner: "PlotTabsWidget"):
        super().__init__(
            owner, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint
        )
        self._owner = owner
        self.setObjectName("pageDirectoryPopup")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        # 不画圆角：本浮层是不透明顶层窗口，QSS 圆角只改描边路径，窗口四角仍
        # 按矩形刷白（同一现象见 theme.py 的 QToolTip 注释）。改透明窗承载圆角
        # 需真机验证阴影与文字渲染，先在 dev 分支试，main 暂用直角。
        self.setStyleSheet(
            "#pageDirectoryPopup { background: #ffffff;"
            " border: 1px solid #d5dbe3; }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(5, 5, 5, 5)
        outer.setSpacing(0)
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._rows_host = QWidget()
        self._rows_layout = QVBoxLayout(self._rows_host)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(0)
        # 白底浮层：去 QSS 透底并钉浅色 Base/Window，避免空心白胶囊与深色模式退化
        theme.set_transparent_scroll_widget(
            self._scroll, self._rows_host, light_surface=True
        )
        outer.addWidget(self._scroll)
        sep_wrap = QWidget(self)
        sep_lay = QHBoxLayout(sep_wrap)
        sep_lay.setContentsMargins(8, 4, 8, 4)
        sep_lay.setSpacing(0)
        sep = QWidget(sep_wrap)
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: #eceff3;")
        sep_lay.addWidget(sep)
        outer.addWidget(sep_wrap)
        self._new_row = _DirectoryNewRow(self)
        self._new_row.clicked.connect(self._on_new)
        outer.addWidget(self._new_row)

    def open_for(self, anchor: QWidget) -> None:
        provider = self._owner._page_list_provider
        if provider is not None:
            entries = list(provider())
        else:
            entries = [
                (self._owner.tabText(i), "", i == self._owner.currentIndex())
                for i in range(self._owner.count())
            ]
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()   # 先藏再删：DeferredDelete 回卷前不留同位幽灵行
                widget.deleteLater()
        for index, (title, badge, current) in enumerate(entries):
            self._rows_layout.addWidget(
                _DirectoryRow(
                    self, index, title, badge, current,
                    closable=not self._owner._close_blocked(),
                )
            )
        self._new_row.setEnabled(self._owner.new_page_enabled())
        self._rows_host.adjustSize()
        rows_height = self._rows_host.sizeHint().height()
        chrome = _DIR_ROW_HEIGHT + 9 + 10   # 新建行＋分隔线块(1+8)＋外 margin
        screen = QApplication.screenAt(
            anchor.mapToGlobal(QPoint(0, 0))
        ) or QApplication.primaryScreen()
        avail = screen.availableGeometry()
        anchor_top = anchor.mapToGlobal(QPoint(0, 0)).y()
        anchor_bottom = anchor.mapToGlobal(QPoint(0, anchor.height())).y()
        max_rows_height = max(120, avail.bottom() - anchor_bottom - 10 - chrome)
        rows_h = min(rows_height, max_rows_height)
        flip_up = anchor_bottom + 4 + rows_h + chrome > avail.bottom() - 4
        if flip_up:
            # 上翻后可视预算在锚点上方，不能再按下方剩余空间截行高
            max_rows_height = max(120, anchor_top - avail.top() - 10 - chrome)
            rows_h = min(rows_height, max_rows_height)
        overflowing = rows_h < rows_height
        bar = self._scroll.verticalScrollBar()
        transient = bool(
            self.style().styleHint(
                QStyle.StyleHint.SH_ScrollBar_Transient, None, bar
            )
        )
        sb_extent = max(
            12,
            self.style().pixelMetric(
                QStyle.PixelMetric.PM_ScrollBarExtent, None, bar
            ),
        )
        if overflowing:
            right_margin = sb_extent if transient else 4
            self._rows_layout.setContentsMargins(0, 0, right_margin, 0)
        else:
            self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_host.adjustSize()
        self._scroll.setFixedHeight(rows_h)
        # 显式定高定宽：adjustSize 会被 QScrollArea 的 expanding sizeHint
        # 干扰（单页时多撑 29px 全灌进分隔线块，形成死区）
        rows_width = self._rows_host.sizeHint().width()
        if overflowing and not transient:
            rows_width += sb_extent
        width = max(rows_width, self._new_row.sizeHint().width()) + 10
        self.setFixedWidth(min(max(width, self._MIN_WIDTH), self._MAX_WIDTH))
        self.setFixedHeight(rows_h + 9 + _DIR_ROW_HEIGHT + 10)
        pos = anchor.mapToGlobal(
            QPoint(anchor.width() - self.width(), anchor.height() + 4)
        )
        pos.setX(max(avail.left() + 4, min(pos.x(), avail.right() - self.width() - 4)))
        if flip_up:
            pos.setY(anchor_top - self.height() - 4)   # 下方放不下 → 上翻
        pos.setY(max(avail.top() + 4, pos.y()))
        self.move(pos)
        self.show()
        self.setFocus()

    def _on_select(self, index: int) -> None:
        self.hide()
        self._owner.page_selected.emit(index)

    def _on_close(self, index: int) -> None:
        self.hide()
        self._owner.close_page_requested.emit(index)

    def _on_new(self) -> None:
        self.hide()
        self._owner.new_page_requested.emit()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(event)


class _TabOverflowIndicator(QWidget):
    """页签栏底缘 3px 溢出指示条（V-A，VSCode 标题栏滚动条形态）。

    仅指示、不交互（``WA_TransparentForMouseEvents``）：拇指宽度＝可见比例、
    位置＝滚动偏移比例。Qt 无公开 scroll offset API，metrics 由
    ``tabRect`` 反推（首签 x 为负即偏移）。可拖拽版留二期（写偏移只能经
    隐藏按钮步进，会吸附页边界）。
    """

    _THUMB_COLOR = QColor("#c9c9c9")
    _MIN_THUMB = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFixedHeight(_OVERFLOW_BAR_HEIGHT)
        self._total = 0
        self._visible = 0
        self._offset = 0
        self.hide()

    def set_metrics(self, total: int, visible: int, offset: int) -> None:
        self._total = total
        self._visible = visible
        self._offset = offset
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if self._total <= self._visible or self._visible <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._THUMB_COLOR)
        width = self.width()
        thumb = max(self._MIN_THUMB, int(width * self._visible / self._total))
        thumb = min(thumb, width)
        span = self._total - self._visible
        x = int((width - thumb) * self._offset / span) if span > 0 else 0
        painter.drawRoundedRect(QRectF(x, 0, thumb, self.height()), 1.5, 1.5)
        painter.end()


class _TabsBar(QTabBar):
    """挂 ``tabLayoutChange`` 官方布局钩子的标签栏。

    PySide6 里 ``tabLayoutChanged`` 信号未暴露（同名属性是 protected 虚
    方法），故经 ``QTabWidget.setTabBar`` 挂入子类重写。重命名 ``setTabText``
    只改变标签宽度，不走插 / 删 / Resize 任何路径——「＋」位置会过期；
    此钩子在插 / 删 / 拖动 / 重命名等一切布局变化后都会触发，一处覆盖全部。
    「＋」不再挂在 tabBar 上，钩子只负责重算「跟随最后一个页签 / 停入预留槽」。
    """

    def __init__(self, owner: "PlotTabsWidget"):
        super().__init__()
        self._owner = owner

    def tabLayoutChange(self):  # noqa: N802 - Qt 命名
        super().tabLayoutChange()
        # Qt 每次布局都会重新显示原生滚动按钮；方向 B 不显示箭头，
        # 在官方布局钩子里藏回去（按钮保留隐藏态供滚轮程序化驱动）。
        self._owner._hide_scroll_buttons()
        self._owner._place_new_page_button()
        self._owner._sync_overflow_indicator()

    def paintEvent(self, event):  # noqa: N802 - Qt 命名
        super().paintEvent(event)
        # 滚动偏移变化不走 tabLayoutChange，但必然重绘 → 借重绘同步指示条
        self._owner._sync_overflow_indicator()

    def enterEvent(self, event):  # noqa: N802 - Qt 命名
        super().enterEvent(event)
        self._owner._on_bar_mouse_enter()

    def leaveEvent(self, event):  # noqa: N802 - Qt 命名
        super().leaveEvent(event)
        self._owner._on_bar_mouse_leave()

    def tabSizeHint(self, index):  # noqa: N802 - Qt 命名
        """V-A fit：自然宽封顶 ``_TAB_MAX_WIDTH``，超长名截断靠 tooltip 兜底。"""
        base = super().tabSizeHint(index)
        return QSize(min(base.width(), _TAB_MAX_WIDTH), base.height())

    def minimumTabSizeHint(self, index):  # noqa: N802 - Qt 命名
        """V-A fit：最小宽＝自然宽 → Qt 压不动 → 溢出滚动而非压缩页签。

        与曾回退的 T8 下限不同：这里不抬高低签，短签仍是 main 的自然宽。
        """
        return self.tabSizeHint(index)

    def wheelEvent(self, event):  # noqa: N802 - Qt 命名
        """T4：页签区滚轮＝横向滚动页签，不切页（QTabBar 默认会切页）。

        滚动仍由原生滚动按钮承担（一次一格＝一个页签）；按钮在 B 阶段
        隐藏后程序化 ``click()`` 依然驱动内部偏移。放得下时吞掉事件，
        既不切页也不漏给下层绘图区当缩放。
        """
        delta = event.angleDelta().y() or event.angleDelta().x()
        if delta != 0:
            direction = "left" if delta > 0 else "right"
            for button in self._owner._scroll_buttons():
                if direction in (button.objectName() or "").lower():
                    button.click()
                    break
        event.accept()


class PlotTabsWidget(QTabWidget):
    """多绘图页标签容器。

    Signals:
        new_page_requested: 点击标签尾部的「＋」。
        close_page_requested(int): 点标签关闭按钮或中键点击标签。
        rename_page_requested(int): 双击标签。
        duplicate_page_requested(int): 右键菜单「复制绘图页」。
        close_other_pages_requested(int): 右键菜单「关闭其他」。
        close_right_pages_requested(int): 右键菜单「关闭右侧」。
        page_selected(int): 页目录下拉里点选某页。
        clear_current_page_requested(): 右键菜单「清空当前页」。
        shelf_toggle_requested(bool): 点击右端暂存区胶囊。
        shelf_drop_requested(object): 拖拽落在胶囊上，参数为原始 QDropEvent。
        shelf_drag_hovered(bool): 拖拽进入/离开胶囊。
    """

    new_page_requested = Signal()
    close_page_requested = Signal(int)
    rename_page_requested = Signal(int)
    duplicate_page_requested = Signal(int)
    close_other_pages_requested = Signal(int)
    close_right_pages_requested = Signal(int)
    page_selected = Signal(int)
    clear_current_page_requested = Signal()
    shelf_toggle_requested = Signal(bool)
    shelf_drop_requested = Signal(object)
    shelf_drag_hovered = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mid_press_index: int | None = None
        self._mid_press_pos: QPoint | None = None
        # 页签全名 tooltip 的数据源（MainWindow 注入，hover 时实时求值，
        # 改名/换布局/增删曲线后无需任何同步点，不会过期）
        self._tab_info_provider = None
        # 页目录数据源（MainWindow 注入）：() -> [(title, badge, current), ...]
        self._page_list_provider = None
        # 「清空当前页」菜单项的可用态与禁用原因（由 MainWindow 的动作闸门驱动）
        self._clear_page_enabled = True
        self._clear_page_reason = ""
        # 必须在一切 tabBar() 使用之前挂入：布局钩子依赖自定义子类
        self.setTabBar(_TabsBar(self))
        self.setDocumentMode(True)
        self.setMovable(True)
        self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setUsesScrollButtons(True)
        # 不用 autoHide（它是"单页隐藏"语义，会把「＋」一起藏掉，加载后
        # 单页时新建入口消失）；改为"数据闸门驱动可见性"：
        # 未加载数据时整个标签栏隐藏，加载成功后显示且从此常显。
        self.setTabBarAutoHide(False)
        self.setStyleSheet(_TABS_STYLE)
        # macOS 原生样式会画 #bebebe 的 tab bar base，盖住 QSS 底色；
        # 关掉后由 QSS 的 #f3f3f3 接管（Windows/Fusion 本来没有这层）。
        self.tabBar().setDrawBase(False)
        # 溢出指示条（V-A）：页签栏底缘 3px，auto-hide（VSCode Auto 语义）
        self._overflow_bar = _TabOverflowIndicator(self)
        self._bar_mouse_over = False
        self._bar_last_offset = 0
        self._bar_was_overflow = False
        self._bar_hide_timer = QTimer(self)
        self._bar_hide_timer.setSingleShot(True)
        self._bar_hide_timer.setInterval(_OVERFLOW_BAR_HIDE_MS)
        self._bar_hide_timer.timeout.connect(self._hide_overflow_bar)
        self.tabBar().tabMoved.connect(lambda _f, _t: self._reveal_overflow_bar())

        self._new_page_allowed = False
        # 未加载数据：初始隐藏（set_new_page_enabled(True) 时显示）
        self.tabBar().setVisible(False)
        # 角位容器：[「＋」预留槽][▾ 页目录][暂存区胶囊]。
        # 「＋」不再挂在 tabBar 上：页签栏右侧必须永久留出槽位，页签再满也
        # 不会压住最后一个页签的关闭按钮。少量页签时「＋」仍紧跟
        # 最后一个页签，只是父控件换成这里，便于停入槽位。
        self._shelf_capsule = None
        self._corner_container = QWidget(self)
        # 角位容器默认露 QTabWidget 的 palette Window 色（Win/Fusion #efefef），
        # 与 tabBar QSS #f3f3f3 形成竖缝；刷成标签栏同色消除色差
        self._corner_container.setAutoFillBackground(True)
        corner_palette = self._corner_container.palette()
        corner_palette.setColor(QPalette.ColorRole.Window, QColor(_TAB_BAR_BG))
        self._corner_container.setPalette(corner_palette)
        corner_layout = QHBoxLayout(self._corner_container)
        corner_layout.setContentsMargins(0, 0, _CORNER_RIGHT_MARGIN, 0)
        corner_layout.setSpacing(0)
        self._plus_slot = QWidget(self._corner_container)
        self._plus_slot.setFixedWidth(_PLUS_SLOT_WIDTH)
        corner_layout.addWidget(self._plus_slot)
        # 页目录「▾」（T6）：停预留槽右侧、胶囊左侧；原生壳（C10b），
        # 与胶囊同一套 chrome 语言
        self._dir_btn = _PageDirectoryButton(self._corner_container)
        self._dir_btn.setVisible(False)
        self._dir_btn.installEventFilter(self)
        corner_layout.addWidget(self._dir_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self._dir_popup = _PageDirectoryPopup(self)
        self._dir_btn.clicked.connect(
            lambda: self._dir_popup.open_for(self._dir_btn)
        )
        if _SHELF_CAPSULE_ENTRY:
            self._shelf_capsule = _ShelfCapsuleButton(self._corner_container)
            self._shelf_capsule.toggle_requested.connect(
                self.shelf_toggle_requested
            )
            self._shelf_capsule.drop_requested.connect(self.shelf_drop_requested)
            self._shelf_capsule.drag_hovered.connect(self.shelf_drag_hovered)
            corner_layout.addWidget(
                self._shelf_capsule, 0, Qt.AlignmentFlag.AlignVCenter
            )
        self.setCornerWidget(
            self._corner_container, Qt.Corner.TopRightCorner
        )
        self._corner_container.setVisible(False)
        # 「＋」跟随最后一个标签；空间不足时停到胶囊左侧的预留槽
        self._new_page_btn = _NewPageButton(self)
        self._new_page_btn.setFixedSize(26, 24)
        self._new_page_btn.clicked.connect(self._on_new_page_clicked)
        self._new_page_btn.setVisible(False)

        self.tabCloseRequested.connect(self.close_page_requested)
        self.tabBarDoubleClicked.connect(self.rename_page_requested)
        self.tabBar().setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tabBar().customContextMenuRequested.connect(self._on_tab_context_menu)
        self.tabBar().installEventFilter(self)
        # 角位容器位置由 QTabWidget 在 tabBar resize 之后才更新；必须监听它
        # 自己的 Move/Resize，否则「＋」会沿用旧槽位（变宽浮在页签上、变窄被裁）。
        self._corner_container.installEventFilter(self)
        if self._shelf_capsule is not None:
            self._shelf_capsule.installEventFilter(self)
        self._sync_new_page_button()
        self._place_new_page_button()

    @property
    def new_page_button(self) -> QToolButton:
        """新建页按钮（测试与外部提示共用）。"""
        return self._new_page_btn

    @property
    def shelf_capsule(self) -> _ShelfCapsuleButton | None:
        """暂存区胶囊（测试、拖拽放行判据与托盘锚点共用）；回滚开关关闭时为 None。"""
        return self._shelf_capsule

    def set_tab_info_provider(self, provider) -> None:
        """注入 ``provider(index) -> str``：页签 hover tooltip 文案（可含换行）。

        返回空串则该页签不弹 tooltip。provider 在 hover 瞬间求值，页名/布局/
        曲线数永远取当前值，调用方无需在状态变化处补同步。
        """
        self._tab_info_provider = provider

    def set_page_list_provider(self, provider) -> None:
        """注入 ``provider() -> [(title, badge, current), ...]``：页目录数据源。

        每次打开下拉时实时求值；缺省回退为 tabText（无角标）。
        """
        self._page_list_provider = provider

    def _hide_scroll_buttons(self) -> None:
        """方向 B：原生滚动箭头永不显示，右缘让位给页签。

        按钮本体保留隐藏态——Qt 无公开滚动 API，滚轮（T4）经程序化
        ``click()`` 驱动其内部偏移。Qt 每次布局会重新显示它们，故挂在
        ``tabLayoutChange`` 里于布局之后藏回。
        """
        for button in self._scroll_buttons():
            if button.isVisible():
                button.hide()

    def _hidden_tab_counts(self) -> tuple[int, int]:
        """视野外左侧/右侧的页数（▾ tooltip 的溢出计数，T5 的 B 形态）。"""
        bar = self.tabBar()
        width = bar.width()
        left = right = 0
        for index in range(bar.count()):
            rect = bar.tabRect(index)
            # right()==0 / left()==width-1 时仍有一列像素可见，不算隐藏
            if rect.right() < 0:
                left += 1
            elif rect.left() >= width:
                right += 1
        return left, right

    def _sync_overflow_indicator(self) -> None:
        """按 tabRect 反推偏移/总量刷新指示条；auto-hide 由 reveal/hide 管理。

        reveal 触发：溢出 onset、滚动偏移变化、鼠标进入页签栏、拖拽重排。
        其余重绘只更新 metrics/几何，不改变显隐（避免把已淡出的条又点亮）。
        """
        indicator = getattr(self, "_overflow_bar", None)
        if indicator is None:
            return
        bar = self.tabBar()
        if not bar.isVisible() or bar.count() == 0 or bar.width() <= 0:
            indicator.hide()
            self._bar_hide_timer.stop()
            self._bar_was_overflow = False
            self._bar_last_offset = 0
            return
        first = bar.tabRect(0)
        last = bar.tabRect(bar.count() - 1)
        total = last.right() - first.x() + 1
        visible = bar.width()
        if total <= visible + 1:
            indicator.hide()
            self._bar_hide_timer.stop()
            self._bar_was_overflow = False
            self._bar_last_offset = 0
            return
        offset = max(0, -first.x())
        indicator.set_metrics(total, visible, offset)
        pos = bar.mapTo(self, QPoint(0, bar.height() - _OVERFLOW_BAR_HEIGHT))
        indicator.setGeometry(pos.x(), pos.y(), visible, _OVERFLOW_BAR_HEIGHT)
        onset = not self._bar_was_overflow
        scrolled = offset != self._bar_last_offset
        self._bar_was_overflow = True
        self._bar_last_offset = offset
        if onset or scrolled:
            self._reveal_overflow_bar()
        elif self._bar_mouse_over:
            indicator.show()
            indicator.raise_()

    def _reveal_overflow_bar(self) -> None:
        if not self._bar_was_overflow:
            return
        self._overflow_bar.show()
        self._overflow_bar.raise_()
        if self._bar_mouse_over:
            self._bar_hide_timer.stop()
        else:
            self._bar_hide_timer.start(_OVERFLOW_BAR_HIDE_MS)

    def _hide_overflow_bar(self) -> None:
        if not self._bar_mouse_over:
            self._overflow_bar.hide()

    def _on_bar_mouse_enter(self) -> None:
        self._bar_mouse_over = True
        self._reveal_overflow_bar()

    def _on_bar_mouse_leave(self) -> None:
        self._bar_mouse_over = False
        self._hide_overflow_bar()

    # ------------------------------------------------------------------
    # 暂存区胶囊：计数 / 勾选态 / 加载闸门（本类只转发，不认识 MainWindow）
    # ------------------------------------------------------------------
    def set_shelf_count(self, count: int) -> None:
        if self._shelf_capsule is not None:
            self._shelf_capsule.set_count(count)

    def set_shelf_active(self, active: bool) -> None:
        """同步浮窗开合态；blockSignals 防止回发 toggle 造成闭环。"""
        capsule = self._shelf_capsule
        if capsule is None:
            return
        capsule.blockSignals(True)
        try:
            capsule.setChecked(bool(active))
        finally:
            capsule.blockSignals(False)

    def set_shelf_enabled(self, enabled: bool) -> None:
        """加载闸门：加载中 / 加载失败无数据时置灰（与既有按钮同口径）。"""
        if self._shelf_capsule is not None:
            self._shelf_capsule.setEnabled(bool(enabled))

    def set_clear_page_enabled(self, enabled: bool, reason: str = "") -> None:
        """「清空当前页」菜单项的可用态与禁用原因（由 MainWindow 的动作闸门驱动）。"""

        self._clear_page_enabled = bool(enabled)
        self._clear_page_reason = reason or ""

    def close_button(self, index: int) -> QToolButton | None:
        """指定页的自绘关闭按钮（测试共用）。"""
        return self.tabBar().tabButton(index, QTabBar.ButtonPosition.RightSide)

    def _sync_corner_width(self) -> None:
        """按胶囊显隐同步角位容器宽度，保证隐藏时 52px 全额归还给页签栏。

        QTabWidget 只在自身布局周期读取角位控件宽度；胶囊单独 hide 不会让
        外层重新计算。这里显式定宽并 updateGeometry，随后页签栏会重新铺排。
        """
        container = getattr(self, "_corner_container", None)
        slot = getattr(self, "_plus_slot", None)
        if container is None or slot is None:
            return
        width = slot.width() + _CORNER_RIGHT_MARGIN
        dir_btn = getattr(self, "_dir_btn", None)
        if dir_btn is not None and dir_btn.isVisible():
            width += dir_btn.sizeHint().width()
        capsule = getattr(self, "_shelf_capsule", None)
        if capsule is not None and capsule.isVisible():
            width += capsule.sizeHint().width()
        if container.width() != width:
            container.setFixedWidth(width)
            container.updateGeometry()
            self.updateGeometry()

    def _place_new_page_button(self) -> None:
        """把「＋」放到最后一个标签右侧；放不下时停到胶囊左侧的预留槽。

        「＋」是 ``PlotTabsWidget`` 的子控件而非 tabBar 子控件：
        - 少量页签：紧跟最后一个页签右侧（保持既有交互）；
        - 页签满 / 末标签在屏外 / 右侧放不下：停到 ``_plus_slot``，
          槽位在 tabBar 之外，页签和关闭按钮永远不会被压住。

        角位容器由 [预留槽][▾][胶囊] 组成，tabBar 宽度天然扣掉这几段，
        因此不需要再按右缘做临时钳制。
        """
        # setTabBar 挂钩子后 Qt 会在构造期同步触发布局回调，此时「＋」
        # 尚未创建——直接跳过（__init__ 尾部会显式放置一次）。
        button = getattr(self, "_new_page_btn", None)
        slot = getattr(self, "_plus_slot", None)
        if button is None or slot is None:
            return
        bar = self.tabBar()
        if not bar.isVisible() or bar.count() == 0 or not button.isVisible():
            return
        container = getattr(self, "_corner_container", None)
        if (
            container is not None
            and bar.height() > 0
            and container.height() != bar.height()
        ):
            # 角位容器按页签栏高度定高，胶囊由布局垂直居中；只管高度，
            # 宽度仍由 [槽][胶囊] 的 sizeHint 决定（隐藏胶囊时归还 52px）。
            container.setFixedHeight(bar.height())
        bar_pos = bar.mapTo(self, QPoint(0, 0))
        last_rect = bar.tabRect(bar.count() - 1)
        slot_pos = slot.mapTo(self, QPoint(0, 0))
        slot_center = max(
            2, slot_pos.x() + (slot.width() - button.width()) // 2
        )
        # 方向 B 无可见箭头：紧跟末标签，放不下（含末标签在屏外）停预留槽
        following = (
            bar_pos.x() + last_rect.right() + 5 if last_rect.isValid() else 5
        )
        x = min(following, slot_center)
        y = bar_pos.y() + max(0, (bar.height() - button.height()) // 2)
        button.move(x, y)
        button.raise_()

    def _scroll_buttons(self) -> list[QToolButton]:
        """全部原生滚动按钮（含隐藏）：滚轮程序化驱动不依赖可见性。"""
        out = []
        for child in self.tabBar().children():
            if not child.isWidgetType():
                continue
            name = (child.objectName() or "").lower()
            if "scroll" in name:
                out.append(child)
        return out

    # ------------------------------------------------------------------
    # 自绘关闭按钮：逐页挂载，替换 Qt 原生关闭图标
    # ------------------------------------------------------------------
    def _close_blocked(self) -> bool:
        """单页不提供关闭：× / 右键 / 页目录行共用这一判据。

        判据取可见页签数而非 ``MainWindow.pages``：控件不认识页模型，
        且置灰态必须与用户看到的页签数一致（死控件页残留 tab 的失配
        边界见 MainWindow._on_tab_close_requested 注释）。
        """
        return self.count() <= 1

    def _sync_close_buttons(self) -> None:
        """按页数同步每枚 × 的可用态与 tooltip。

        置灰而不是隐藏：保留几何与说明锚点；禁用态字形走
        ``_FlatIconButton._glyph_color`` 的 ``_COLOR_DISABLED``，hover
        灰底被 ``paintEvent`` 的 ``isEnabled()`` 守卫挡掉。
        """
        bar = self.tabBar()
        closable = not self._close_blocked()
        tip = "关闭绘图页" if closable else LAST_PAGE_CLOSE_HINT
        for index in range(bar.count()):
            button = bar.tabButton(index, QTabBar.ButtonPosition.RightSide)
            if button is not None:
                button.setEnabled(closable)
                button.setToolTip(tip)

    def _attach_close_button(self, index: int) -> None:
        bar = self.tabBar()
        button = _CloseTabButton(bar)
        button.setFixedSize(18, 18)
        button.setToolTip("关闭绘图页")
        button.clicked.connect(
            lambda _checked=False, b=button: self._on_close_button_clicked(b)
        )
        bar.setTabButton(index, QTabBar.ButtonPosition.RightSide, button)

    def _on_close_button_clicked(self, button: _CloseTabButton) -> None:
        """点击时实时反查页索引：拖动重排后仍关闭正确的页。"""
        bar = self.tabBar()
        for index in range(bar.count()):
            if bar.tabButton(index, QTabBar.ButtonPosition.RightSide) is button:
                self.close_page_requested.emit(index)
                return

    # ------------------------------------------------------------------
    # 右键菜单（T2）：重命名 / 复制 / 关闭 / 关闭其他 / 关闭右侧
    # ------------------------------------------------------------------
    def _build_tab_menu(self, index: int) -> QMenu:
        menu = QMenu(self)
        # 置灰态需要 tooltip 说明原因（Qt6：QMenu 默认不显示 action tooltip）
        menu.setToolTipsVisible(True)
        action = menu.addAction("重命名")
        action.triggered.connect(lambda: self.rename_page_requested.emit(index))
        can_duplicate = self._can_add_page()
        action = menu.addAction("复制绘图页")
        action.setEnabled(can_duplicate)
        if not can_duplicate:
            action.setToolTip(f"已达上限（{MAX_PAGES} 页）")
        action.triggered.connect(lambda: self.duplicate_page_requested.emit(index))
        menu.addSeparator()
        action = menu.addAction("关闭")
        action.setEnabled(not self._close_blocked())
        if self._close_blocked():
            action.setToolTip(LAST_PAGE_CLOSE_HINT)
        action.triggered.connect(lambda: self.close_page_requested.emit(index))
        action = menu.addAction("关闭其他")
        action.setEnabled(self.count() > 1)
        action.triggered.connect(lambda: self.close_other_pages_requested.emit(index))
        action = menu.addAction("关闭右侧")
        action.setEnabled(index < self.count() - 1)
        action.triggered.connect(lambda: self.close_right_pages_requested.emit(index))
        action = menu.addAction("清空当前页")
        action.setEnabled(self._clear_page_enabled)
        if not self._clear_page_enabled:
            action.setToolTip(self._clear_page_reason or "当前不可清空")
        action.triggered.connect(lambda: self.clear_current_page_requested.emit())
        return menu

    def _on_tab_context_menu(self, pos: QPoint) -> None:
        index = self.tabBar().tabAt(pos)
        if index < 0:
            return
        menu = self._build_tab_menu(index)
        menu.exec(self.tabBar().mapToGlobal(pos))
        menu.deleteLater()   # 父对象常驻会逐次泄漏 QMenu（审查实测 5 次右键 5 个）

    # ------------------------------------------------------------------
    # 「＋」可用性：未加载数据 / 已达上限时禁用（决策 D-D / §4.4）
    # ------------------------------------------------------------------
    def set_new_page_enabled(self, enabled: bool) -> None:
        """外部闸门（是否已加载数据）；与页数上限共同决定按钮可用性。

        未加载数据时整个标签栏一并隐藏；开启后显示且从此常显（含单页）。
        """
        self._new_page_allowed = bool(enabled)
        self.tabBar().setVisible(enabled)
        # 角位容器 / 胶囊 / 「＋」不跟随页签栏隐藏（G3），必须显式同步，
        # 否则未加载数据时会露出一个可见可点的死按钮
        if self._corner_container is not None:
            self._corner_container.setVisible(bool(enabled))
        if self._shelf_capsule is not None:
            self._shelf_capsule.setVisible(bool(enabled))
        self._dir_btn.setVisible(bool(enabled))
        if not enabled:
            self._dir_popup.hide()
        self._new_page_btn.setVisible(bool(enabled))
        self._sync_corner_width()
        self._sync_new_page_button()
        self._place_new_page_button()
        self._sync_overflow_indicator()

    def new_page_enabled(self) -> bool:
        return self._can_add_page()

    def _can_add_page(self) -> bool:
        return self._new_page_allowed and self.count() < MAX_PAGES

    def _sync_new_page_button(self) -> None:
        enabled = self._can_add_page()
        self._new_page_btn.setEnabled(enabled)
        if not self._new_page_allowed:
            tip = "导入数据后可新建绘图页"
        elif self.count() >= MAX_PAGES:
            tip = "已达上限（%d 页）" % MAX_PAGES
        else:
            tip = "新建绘图页（最多 %d 页）" % MAX_PAGES
        self._new_page_btn.setToolTip(tip)

    def _on_new_page_clicked(self) -> None:
        if self._can_add_page():
            self.new_page_requested.emit()

    # 页增删后刷新按钮状态（不依赖 Qt 版本相关的 countChanged 信号）
    def tabInserted(self, index: int) -> None:  # noqa: N802 - Qt 命名
        super().tabInserted(index)
        self._attach_close_button(index)
        self._sync_close_buttons()
        self._sync_new_page_button()
        self._place_new_page_button()
        self._mid_press_index = None
        self._mid_press_pos = None

    def tabRemoved(self, index: int) -> None:  # noqa: N802 - Qt 命名
        super().tabRemoved(index)
        self._sync_close_buttons()
        self._sync_new_page_button()
        self._place_new_page_button()
        self._mid_press_index = None
        self._mid_press_pos = None

    # ------------------------------------------------------------------
    # 中键关闭 / 「＋」跟随标签重排
    # ------------------------------------------------------------------
    def eventFilter(self, obj, event):
        if obj is getattr(self, "_dir_btn", None):
            if event.type() == QEvent.Type.ToolTip:
                provider = self._page_list_provider
                count = len(provider()) if provider is not None else self.count()
                left, right = self._hidden_tab_counts()
                overflow = f" · 左隐 {left} / 右隐 {right}" if (left or right) else ""
                QToolTip.showText(
                    event.globalPos(), f"页目录（{count} 页）{overflow}", self._dir_btn
                )
                return True
        if obj is getattr(self, "_corner_container", None):
            if event.type() in (QEvent.Type.Move, QEvent.Type.Resize):
                # Win/Fusion 下 QTabWidget 按风格 hint 的区域（实测 44px）
                # 垂直居中角位容器，而真实 tab 条只有 28px → 容器被放低 8px，
                # chip 与页签错位。显式对齐到 tab 条顶边（mac 区域=条高，无操作）
                container = self._corner_container
                bar = self.tabBar()
                target_y = bar.mapTo(self, QPoint(0, 0)).y()
                if container.y() != target_y:
                    container.move(container.x(), target_y)
                self._place_new_page_button()
        if obj is getattr(self, "_shelf_capsule", None):
            if event.type() in (QEvent.Type.Hide, QEvent.Type.Show):
                self._sync_corner_width()
                self._place_new_page_button()
        if obj is self.tabBar():
            event_type = event.type()
            if event_type == QEvent.Type.ToolTip:
                provider = self._tab_info_provider
                # 第 6 轮 C11：销毁期残留 ToolTip 事件不得摸半销毁控件
                if provider is not None and widget_alive(self):
                    try:
                        index = self.tabBar().tabAt(event.pos())
                        text = provider(index) if index >= 0 else ""
                    except RuntimeError:
                        text = ""
                    if text:
                        # 第 6 轮 NB6：页标题用户可编辑含 <b> 等序列，
                        # 与 shelf/var_tooltip 同口径转义 + <qt> 还原
                        rich = "<qt>" + html.escape(text).replace("\n", "<br>") + "</qt>"
                        QToolTip.showText(event.globalPos(), rich, self.tabBar())
                    return True
            if event_type == QEvent.Type.MouseButtonPress:
                if event.button() == Qt.MouseButton.MiddleButton:
                    pos = event.position().toPoint()
                    self._mid_press_index = self.tabBar().tabAt(pos)
                    self._mid_press_pos = pos
                else:
                    self._mid_press_index = None
                    self._mid_press_pos = None
            if (
                event_type == QEvent.Type.MouseButtonDblClick
                and event.button() == Qt.MouseButton.MiddleButton
            ):
                self._mid_press_index = None
                self._mid_press_pos = None
                event.accept()
                return True
            if (
                event_type == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.MiddleButton
            ):
                pos = event.position().toPoint()
                pressed_index = self._mid_press_index
                press_pos = self._mid_press_pos
                self._mid_press_index = None
                self._mid_press_pos = None
                if (
                    pressed_index is not None
                    and pressed_index >= 0
                    and press_pos is not None
                    and self.tabBar().tabAt(pos) == pressed_index
                    and (pos - press_pos).manhattanLength()
                    < QApplication.startDragDistance()
                ):
                    self.close_page_requested.emit(pressed_index)
                return True
            if event_type in (
                QEvent.Type.Resize,
                QEvent.Type.LayoutRequest,
                QEvent.Type.Show,
                QEvent.Type.StyleChange,
            ):
                self._place_new_page_button()
        return super().eventFilter(obj, event)
