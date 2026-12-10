"""CanDbBanner - BLF 数据源的 CAN 数据库状态条（方案 §5.3）

放在 CAN 数据库抽屉顶部，常驻显示「当前这份 BLF 是用哪些数据库解出来的、
有没有没对上的报文 ID」。三态：

① 正常（绿）：全部报文都命中数据库；
② 截断（黄）：报文数超过 ``BLF_MAX_MESSAGES``，只扫了前一段；
③ 有未匹配（橙）：部分 CAN ID 在数据库里没有定义，因而没生成信号。

刻意做成**非阻塞反馈**：未匹配 ID 在真实日志里是常态（总线上有诊断帧、
其他厂商的报文），扫描完弹一个模态框会把人逼疯，所以这里只改横幅颜色并
给一个「查看」入口。
"""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget

from src.core.config import (
    BLF_BANNER_DB_NAME_LIMIT,
    BLF_BANNER_HEIGHT,
    BLF_BANNER_NAME_BUDGET,
    BLF_BANNER_NAME_ELLIDE_AT,
    BLF_BANNER_STYLE_NORMAL,
    BLF_BANNER_STYLE_TRUNCATED,
    BLF_BANNER_STYLE_UNMATCHED,
    BLF_BANNER_TEXT_MIN_WIDTH,
)
from src.core.logger import get_logger

logger = get_logger("ui.can_db_banner")


def _ellide(text: str, limit: int = BLF_BANNER_NAME_ELLIDE_AT) -> str:
    """数据库文件名过长时省略中段，保留扩展名（用户靠后缀判断类型）。"""
    if len(text) <= limit:
        return text
    # 下限 2 个字符：limit ≤ 1 时 text[-0:] 等于整个名字，截断会变成
    # "…整段名字"，横幅反而被撑宽（预算被改小时的雷）
    limit = max(2, limit)
    keep = limit - 1
    head = keep // 2
    tail = keep - head
    return f"{text[:head]}…{text[-tail:]}"


def _fit_names(names: list[str], budget: int) -> list[str]:
    """把 ``budget`` 个字符分给这些库名。

    轮流发牌：每个还没拿够的名字各拿一份，短名拿满就退出、份额让给长名。
    贪心「先到先得」会让第一个长名吃掉整份预算（实测 3 个长名变成
    「1 个完整 + 2 个残桩」），这里要的是**都认得出来**。
    """
    if not names:
        return []
    cap = BLF_BANNER_NAME_ELLIDE_AT
    lengths = [min(len(n), cap) for n in names]
    if sum(lengths) <= budget:
        return [_ellide(n, lengths[i]) for i, n in enumerate(names)]
    keep = [0] * len(names)
    remain = budget
    pending = list(range(len(names)))
    while pending and remain > 0:
        share = max(2, remain // len(pending))
        nxt: list[int] = []
        for i in pending:
            if remain <= 0:
                nxt.append(i)
                continue
            take = min(lengths[i] - keep[i], share)
            keep[i] += take
            remain -= take
            if keep[i] < lengths[i]:
                nxt.append(i)
        if len(nxt) == len(pending):
            break  # 这一轮没人拿满也没有进展 → 退出，防死循环
        pending = nxt
    return [_ellide(n, keep[i]) for i, n in enumerate(names)]


def _names_html(
    db_names: list[str] | None, limit: int = BLF_BANNER_DB_NAME_LIMIT
) -> str:
    """逗号拼接的库名（已转义），最多列 ``limit`` 个。

    ``info_label`` 是 RichText：文件名里的 ``&``、``<`` 不转义
    标签吞掉，用户看到的名字就和磁盘上的不一样了（评审 A8）。

    限个数 + 限整行字符预算：横幅文字格只有 ~450 px，一行塞下全部库名会被
    裁在半截（实测 7 个长名 ≈ 2250 px）。完整清单在抽屉的数据库表格与
    tooltip 里。

    预算与个数必须一起看：只调一个，这一行照样撑破文字格（评审 P1）。
    """
    names = list(db_names or [])
    limit = max(1, int(limit))
    shown = names[:limit]
    # 名字间的 ", " 与行尾 " …" 也占预算
    overhead = 2 * (len(shown) - 1) + (2 if len(names) > limit else 0)
    budget = max(0, BLF_BANNER_NAME_BUDGET - overhead)
    fitted = _fit_names(shown, budget)
    html = ", ".join(escape(n) for n in fitted)
    if len(names) > limit:
        html += " …"
    return html


class CanDbBanner(QWidget):
    """BLF 数据库状态横幅。非 BLF 数据源时 ``setVisible(False)`` 且不占位。"""

    #: 用户点击「查看」/未匹配详情链接
    view_unmatched_requested = Signal()
    #: 用户点击「重选…」
    reselect_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(BLF_BANNER_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        # 默认隐藏：只有 LOADER_TYPE == "blf" 时才由 main_window 显隐
        self.setVisible(False)
        self._state = ""
        self._unmatched_count = 0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 6, 2)
        layout.setSpacing(6)

        self.info_label = QLabel()
        self.info_label.setTextFormat(Qt.TextFormat.RichText)
        self.info_label.setWordWrap(False)
        # 文案里带 <a href> 链接（未匹配详情），必须开 links 且禁文本选择，
        # 否则点链接会被当成选词操作。
        self.info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextBrowserInteraction
        )
        self.info_label.setOpenExternalLinks(False)
        # Ignored：QLabel 的默认最小宽等于整段文字宽度，几个长库名就能把抽屉
        # body 顶到 2328 px（抽屉上限 600 px，且内容区不横向滚动）→ 横幅
        # 「重选…」与表格后几列全被裁出视口，用户以为「换库功能被删了」。
        # 显式最小宽兜住极窄窗口，免得状态文字被挤没（页脚提示文字、
        # ElidedLabel 同样处理）。
        # 必须在构造期设：改完策略要触发一次重排，已经被撑大的滚动区才会
        # 缩回（评审 P2）。
        self.info_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.info_label.setMinimumWidth(BLF_BANNER_TEXT_MIN_WIDTH)
        self.info_label.linkActivated.connect(self._on_link_activated)
        layout.addWidget(self.info_label, 1)

        self.view_btn = QPushButton("查看")
        self.view_btn.setFixedWidth(46)
        self.view_btn.clicked.connect(self.view_unmatched_requested.emit)
        self.view_btn.setVisible(False)
        layout.addWidget(self.view_btn, 0)

        self.reselect_btn = QPushButton("重选…")
        self.reselect_btn.setFixedWidth(58)
        self.reselect_btn.setToolTip("重新指定 DBC / ARXML（无需重新扫描报文）")
        self.reselect_btn.clicked.connect(self.reselect_requested.emit)
        layout.addWidget(self.reselect_btn, 0)

        self._apply_style(*BLF_BANNER_STYLE_NORMAL)

    # ------------------------------------------------------------------
    # 三态入口
    # ------------------------------------------------------------------

    def show_normal(
        self,
        *,
        db_count: int,
        frame_count: int,
        signal_count: int,
        db_names: list[str] | None = None,
    ) -> None:
        """状态①：全部报文命中数据库。"""
        line1 = (
            f"已加载 {db_count} 个数据库 · "
            f"{frame_count} 报文 / {signal_count} 信号"
        )
        names = _names_html(db_names)
        self._set_text(line1, names)
        self._set_names_tooltip(db_names)
        self._state = "normal"
        self._unmatched_count = 0
        self.view_btn.setVisible(False)
        self._apply_style(*BLF_BANNER_STYLE_NORMAL)
        self.setVisible(True)

    def show_truncated(
        self,
        *,
        limit: int,
        scanned: int,
        db_count: int,
        db_names: list[str] | None = None,
        reason: str = "messages",
    ) -> None:
        """状态②：报文数 / payload 字节数超过上限，后半段没生成信号。"""
        what = (
            f"报文数据超过 {limit // (1024 * 1024)} MB"
            if reason == "payload"
            else f"报文数超过 {limit:,}"
        )
        line1 = (
            f"{what}，仅扫描前 {scanned:,} 条"
            f" · 已用 {db_count} 个数据库"
        )
        self._set_text(line1, _names_html(db_names))
        self._set_names_tooltip(db_names)
        self._state = "truncated"
        self._unmatched_count = 0
        self.view_btn.setVisible(False)
        self._apply_style(*BLF_BANNER_STYLE_TRUNCATED)
        self.setVisible(True)

    def show_unmatched(
        self,
        *,
        unmatched_count: int,
        db_count: int,
        frame_count: int,
        signal_count: int,
        db_names: list[str] | None = None,
    ) -> None:
        """状态③：有 CAN ID 未定义，给「查看」入口。"""
        names = _names_html(db_names)
        line1 = (
            f'<a href="unmatched">{unmatched_count} 个报文 ID 未在数据库中定义</a>'
            f"（未生成信号）· {db_count} 库 / {frame_count} 报文 / {signal_count} 信号"
        )
        self.info_label.setText(f"{line1}<br>{names}" if names else line1)
        self._set_names_tooltip(db_names)
        self._state = "unmatched"
        self._unmatched_count = int(unmatched_count)
        self.view_btn.setVisible(unmatched_count > 0)
        self._apply_style(*BLF_BANNER_STYLE_UNMATCHED)
        self.setVisible(True)

    def hide_banner(self) -> None:
        """非 BLF 数据源：隐藏且不留占位（不动态增删控件，避免 splitter 抖动）。"""
        self._state = ""
        self._unmatched_count = 0
        self.setVisible(False)

    def _set_names_tooltip(self, db_names: list[str] | None) -> None:
        """tooltip 留全量库名：横幅只列前几个，完整清单从这里出。

        纯文本（不转义）：tooltip 按 AutoText 渲染，字符串不以 '<' 开头就按
        纯文本处理，库名里的 '&'/'<' 不会被当成标记；横幅正文（RichText）
        里的转义照旧。
        """
        self.info_label.setToolTip(", ".join(db_names or []))

    @property
    def state(self) -> str:
        return self._state

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _set_text(self, line1: str, line2: str) -> None:
        self.info_label.setText(f"{line1}<br>{line2}" if line2 else line1)

    def _apply_style(self, bg: str, fg: str) -> None:
        self.setStyleSheet(
            f"CanDbBanner {{ background-color: {bg}; border-radius: 3px; }}"
            f"CanDbBanner > QLabel {{ color: {fg}; background: transparent; border: none; }}"
        )
        self.info_label.setStyleSheet(f"color: {fg}; background: transparent;")

    def _on_link_activated(self, link: str) -> None:
        if link == "unmatched" and self._unmatched_count:
            self.view_unmatched_requested.emit()
        else:
            logger.debug("banner 链接忽略: %s", link)
