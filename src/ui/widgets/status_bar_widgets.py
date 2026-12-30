"""状态栏自绘控件（R-16④）：从 `main_window.py` 搬出的两个内联类。

只依赖 PySide6，零项目内部依赖 —— 谁都可以直接 import，不存在循环导入风险。
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QLabel, QStatusBar


class ElideStatusBar(QStatusBar):
    """状态栏不参与窗口最小宽度。

    QLabel 的 minimumSizeHint 等于整行文本宽度，播报与段文案长度不可控；
    若按默认行为，长文案会把 QMainWindow 的最小宽度顶起来，窗口在贴边宽度
    下会被突然拉宽。这里只裁掉宽度维度的最小值，高度维度保持原样，
    文本改由 MainWindow._status_elided 按可用宽度截断。
    """

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint


class StatusSegment(QLabel):
    """状态栏上的可点击段：整块 hover 底色 + 手型光标，点击发 clicked 信号。

    照 VS Code 状态栏的 item cell：色块占满整行高、文字两侧留内边距，hover 换
    底色而不是加下划线。下划线只有 1 px，实测 hover 前后仅 436 个像素不同
    （作者据此判定"看不出能点"）；整块底色既是反馈，也顺带把命中区从"必须点
    到字"扩成整个格子。

    底色走 ``palette(Highlight)`` 而不是样式表：状态栏坐在系统窗口条上，写死
    浅色会在深色模式里发刺；本仓样式表等 P2-6 统一 token 化，这里不新增色块。

    格子高 = 文字高（实测 17 / 状态栏 22）：VS Code 那种"占满整条"做不到 ——
    ``QStatusBar`` 给每个 item 带对齐标志地塞进布局，纵向 Expanding 实测无效，
    硬撑会把整条状态栏顶高，影响所有平台。
    """

    clicked = Signal()

    PAD_X = 6  # 左右内边距：VS Code 状态栏 item 的留白量级
    # 30%：cocoa 实测 mac 的 Highlight 反推约 #A4CBFD（本身就浅），18% 叠在
    # #ECECEC 上只挪动 R-13/G-6/B+3，肉眼几乎看不出；30% 得到 #D6E2F1
    HOVER_ALPHA = 0x4D

    def __init__(self, text: str = "", tip: str = "", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        # 内边距交给 contentsMargins，sizeHint 与绘制用同一套值：格子比文字宽，
        # 鼠标落在字缝里也点得动
        self.setContentsMargins(self.PAD_X, 0, self.PAD_X, 0)
        self._hovered = False
        if tip:
            self.setToolTip(tip)

    def paintEvent(self, event):
        if self._hovered:
            color = QColor(self.palette().color(QPalette.ColorRole.Highlight))
            color.setAlpha(self.HOVER_ALPHA)
            painter = QPainter(self)
            painter.fillRect(self.rect(), color)
            painter.end()
        super().paintEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)
