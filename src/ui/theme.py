"""界面色板与文字层级：「修改布局」网格选择器与状态栏抽屉共用。

值全部取自 ``src/ui/dialogs/layout_grid_selector.py`` 的既有实现 —— 那是本仓
唯一一处成体系的视觉语言，作者认可它并要求其他界面与之对齐。抽到这里的目的是
让抽屉不再自带一份颜色：全 app 的蓝色统一由 :data:`ACCENT` 派生（**全平台
固定品牌蓝**，2026-11-23 拍板 2A-iii 退休 Windows 系统强调色跟随），散落
字面量逐步收敛到这里的 token。

已知代价（选它而不是 ``palette()`` 自动跟随的理由）：这是一份**浅色主题**的
写死色板，网格选择器今天也是这样。同一屏上出现两套灰阶比深色主题下不一致更
刺眼，所以两处必须继续用同一份值。

**这里刻意不放按钮样式**（作者定）：抽屉那 9 枚方片与网格选择器的「取消」原先
各带一份 QSS，实测一带 ``border``/``background-color`` 就被 ``QStyleSheetStyle``
接管 —— 同一枚按钮在 macOS / Windows / Fusion 下尺寸一律 106x31、深浅 palette
两态像素不变，而顶栏原生按钮三档各不相同（78x33 / 100x30 / 80x27）且跟着变，
于是全应用只剩这两枚不跟随系统，成了第三套灰阶。现在它们都退回平台绘制。

**例外判据（2026-11-23 C10 成文）**：chrome 归平台（原生控件或当前 QStyle
委托，共享基类见 ``widgets/chrome_button.py``）；品牌色只作内容（glyph/图标/
面板 tint）；**仅当原生表达不了的信息通道才允许自绘 chrome**。据此保留的例外：
「修改布局」15 枚网格方块的三态色（当前布局与将要切换同框，原生布尔态表达
不了）；tab 条 ×/＋ 的扁平 glyph＋hover 灰圆底（IDE tab strip 语言，与原生
bevel/autoRaise 冲突，D-g——例外覆盖字形＋hover 壳整体）；_ColorSwatch 选中环
（当前色通道）；StatusSegment（状态栏内容面，palette hover）；左栏顶部工具条
（多开/？/«）与折叠态 rail 的 » 芯片——复用绘图区顶栏**同一个描边壳变体**
（``widgets/ribbon_button.RibbonButton`` bar 变体），不新增第二套壳语言，
只是把顶栏既有壳扩展到左栏同位置的同款按钮；原生 mac 大按钮（32px 高）
无法与 28px 顶栏逐像素同高同位（整行 44px vs 32px）。输入类 QSS
（搜索框/抽屉输入框）在按钮 scope 之外，不属本判据管辖。
"""

from __future__ import annotations

import colorsys
import sys

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QFrame, QScrollArea, QWidget

# === 强调色（accent） ===
# 全 app 只有一个蓝色源头：全平台固定品牌蓝。历史曾 Windows 跟随系统强调色
# （DWM AccentColor），真机证明系统强调色可以是深灰：实色芯片/手柄 hover 发黑、
# 混白浅底发灰，与设计稿和 mac 不一致（2026-11-23 作者拍板 2A-iii 退休跟随）。
# 解析链（_read_windows_accent / clamp_luminance）保留不接线，备个性化将来恢复。
BRAND_BLUE = "#2F6FB4"        # 全平台视觉锚点（原 CHIP_SEL_BD）
_MAX_ACCENT_LUM = 0.45        # 亮度上限：浅黄/浅粉等强调色压暗到线框可读


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _rgb_to_hex(rgb) -> str:
    return "#" + "".join(f"{max(0, min(255, round(c))):02X}" for c in rgb)


def mix_hex(base: str, other: str, t: float) -> str:
    """线性混合两色：t=0 全 base，t=1 全 other。"""
    a, b = _hex_to_rgb(base), _hex_to_rgb(other)
    return _rgb_to_hex(x + (y - x) * t for x, y in zip(a, b))


def lighten_hex(value: str, factor: float) -> str:
    """按 HSV 明度缩放（保留色相/饱和度）：factor>1 提亮，<1 压暗。"""
    rgb = [c / 255 for c in _hex_to_rgb(value)]
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    return _rgb_to_hex(
        c * 255 for c in colorsys.hsv_to_rgb(h, s, min(1.0, max(0.0, v * factor)))
    )


def relative_luminance(value: str) -> float:
    """WCAG 相对亮度（0=黑，1=白）。"""

    def channel(c: int) -> float:
        c = c / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = _hex_to_rgb(value)
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def clamp_luminance(value: str, max_lum: float = _MAX_ACCENT_LUM) -> str:
    """把过亮的颜色逐档压暗到亮度上限内（Windows 强调色可以是浅黄）。"""
    rgb = tuple(float(c) for c in _hex_to_rgb(value))
    while relative_luminance(_rgb_to_hex(rgb)) > max_lum and max(rgb) > 0:
        rgb = tuple(c * 0.9 for c in rgb)
    return _rgb_to_hex(rgb)


def _abgr_to_hex(dword: int) -> str:
    """DWM AccentColor 是 0xAABBGGRR：低位是 R，alpha 字节忽略。"""
    return _rgb_to_hex((dword & 0xFF, (dword >> 8) & 0xFF, (dword >> 16) & 0xFF))


def _read_windows_accent() -> str | None:
    """读 HKCU 下的 DWM AccentColor（Software/Microsoft/Windows/DWM），失败返回 None。"""
    if sys.platform != "win32":
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM"
        ) as key:
            dword, _ = winreg.QueryValueEx(key, "AccentColor")
    except OSError:
        return None
    if not isinstance(dword, int):
        return None
    return _abgr_to_hex(dword)


def resolve_accent() -> str:
    """当前平台强调色：全平台固定品牌蓝（2A-iii）。

    不再读 Windows DWM AccentColor：系统强调色可为深灰/浅黄等缺陷态，
    跟随便产出与设计稿不一致的 UI（真机报障）。rail/tab 选中/按钮激活
    同源于此，保证跨平台逐像素一致。
    """
    return BRAND_BLUE


def on_accent_for(value: str) -> str:
    """实色上的文字：在白字/深字中取对比度更高的一档（延迟取 TEXT_PRIMARY）。"""
    lum = relative_luminance(value)
    white_ratio = 1.05 / (lum + 0.05)
    dark_ratio = (lum + 0.05) / (relative_luminance(TEXT_PRIMARY) + 0.05)
    return "#FFFFFF" if white_ratio >= dark_ratio else TEXT_PRIMARY


ACCENT = resolve_accent()
BORDER_SOFT = mix_hex(ACCENT, "#FFFFFF", 0.5)   # 弱边框：hover/focus/分类格
TINT_SOFT = mix_hex(ACCENT, "#FFFFFF", 0.9)     # 白底上的 10% 浅底（不透明版）
TINT_ALPHA = 64        # 25%：半透明覆盖（标记区域/闪烁/按压/选中 tint）
TINT_SOFT_ALPHA = 26   # 10%：更弱的半透明覆盖（数值列表十字引导）


def accent_qcolor(alpha: int = 255) -> QColor:
    color = QColor(ACCENT)
    color.setAlpha(alpha)
    return color


def tint_qcolor(alpha: int = TINT_ALPHA) -> QColor:
    """accent 的半透明版本：盖在内容上必须透出底层。"""
    return accent_qcolor(alpha)


# === 色板 ===
BG = "#FFFFFF"
TEXT_PRIMARY = "#1F2329"
# 信息性次级文字（单位、来源、标签、页脚提示）：小字号必须满足 WCAG AA
# 4.5:1。取值比原 TEXT_MUTED 深一档，白底 5.37:1；实际会承载文字的浅色底
# （CHIP_OFF_BG 4.87、TINT_SOFT 4.71、页签 #F3F3F3 4.84、状态栏 #EFEFEF
# 4.67、SEP 4.54）也全部过线。
TEXT_SECONDARY = "#646B77"
# 仅禁用态/装饰：不再承载需要阅读的信息（原全应用次级色，白底仅 3.25:1）。
TEXT_MUTED = "#8A8F98"
SEP = "#EAECEF"

# 状态栏段间竖线。不能复用 SEP：抽屉坐在白底面板上，SEP 才有 1 px 发丝感；
# 状态栏坐在系统窗口条上（实测底色 #efefef），SEP 与它差 5/255，量出来
# "可见线列数 = 0"，等于没有线。这一档深到 #C9CDD4（对比度 13）。
SEP_ON_BAR = "#C9CDD4"

# 右键扫选预览带（提交态）。刻意不用 accent：选区蓝与曲线蓝同族（首色
# #1658DB，另有天蓝/深青），25% 蓝 tint + 1px 蓝边压上去边界会融进曲线。
# 中性灰膜 + 深灰 2px 边让蓝只表示数据；候选态仍是 accent 虚线。
# 实测对比度：边 vs 灰膜 6.3:1、vs 白底 8.0:1（accent 仅 4.0/5.1）。
SCAN_BAND_FILL = TEXT_PRIMARY     # 墨灰；12.5% 叠白底成 #E3E3E4
SCAN_BAND_FILL_ALPHA = 32         # 比通用 tint(25%) 轻、比十字引导(10%) 重
SCAN_BAND_BORDER = "#4A5058"
SCAN_BAND_BORDER_WIDTH = 2        # 逻辑像素；1px 在密集曲线上会被吞掉

# 网格方片三态（只有「修改布局」那 15 格用）：未选浅灰、当前淡蓝、新值实心蓝
CHIP_OFF_BG = "#F2F4F7"
CHIP_OFF_BD = "#DFE3E8"
CHIP_CUR_BG = TINT_SOFT
CHIP_CUR_BD = BORDER_SOFT
CHIP_SEL_BG_TOP = lighten_hex(ACCENT, 1.35)
CHIP_SEL_BG_BOT = lighten_hex(ACCENT, 0.87)
CHIP_SEL_BD = ACCENT

# 实色（accent）上的文字：白字对比度不足 4.5:1 时改用深字
ON_ACCENT = on_accent_for(ACCENT)

# 变量名悬停提示：Qt 对富文本提示不套默认内边距，字几乎贴框，必须显式 padding。
# QSS padding **不是 1:1**，各平台叠的底座不同（实测"文字墨迹→可见边框"）：
#   macOS   1px 2px → 6.5 / 6.5 / 6.5 / 6.5 pt
#   Windows 1px 2px → 6 / 7 / 6 / 8 px @96dpi（windowsvista，12px 字体）
# Windows 侧更紧（Windows 10 验证机实测），改数值前两个平台都要量，别按声明值想象。
#
# 刻意**不画边框和圆角**：QToolTip 的浮层是不透明方窗（实测
# WA_TranslucentBackground=False、windowOpacity=0.949），自绘圆角会在方窗里露出
# 四个直角，成为"直角套圆角"。外形交给平台：Windows 自带 1px 深色边框，
# macOS 是浅色边缘。
#
# 这是全应用唯一的应用级样式表，不违反上面"不放按钮 QSS"的决策：判据是规则有没有
# 命中原生控件，本规则只有 QToolTip 选择器。实测（tmp 里 check_qss_metric_leak.py）
# 加上它以后 QPushButton / QCheckBox / QComboBox / QLineEdit / QTabWidget 的
# sizeHint、表格行高、滚动条宽度全部不变。
TOOLTIP_QSS = f"""QToolTip {{
    padding: 1px 2px;
    background: {BG};
    color: {TEXT_PRIMARY};
}}"""

# === 度量 ===
R_FIELD = 4  # 值列字段框的圆角：框比按钮大一号，用更小一档才不显肿
F_MUTED_PX = 12  # 次级文字（标签、页脚提示、副文案）；禁用态不在此列
F_RESULT_PX = 18  # 大号结果行：网格选择器用 22px，抽屉要矮一档

# === 文字层级 ===


def muted_text(px: int = F_MUTED_PX) -> str:
    """次级文字：标签、页脚提示、副文案（承载信息，不是禁用态）。"""
    return f"color: {TEXT_SECONDARY}; font-size: {px}px;"


def value_text() -> str:
    """正文：键值表的值列。

    刻意**不写字号**：正文沿用应用字体（与变量列表、对话框一致），钉一个 px
    值会让同一屏出现两套正文尺寸；实测写 13px 之后长路径的可见字符数从 59 掉
    到 53 —— 字大了，一屏放下的信息反而更少。
    """
    return f"color: {TEXT_PRIMARY};"


def result_text(px: int = F_RESULT_PX) -> str:
    """大号结果行（预览）：与网格选择器的 "4 × 1" 同一层级。"""
    return f"color: {TEXT_PRIMARY}; font-size: {px}px; font-weight: 600;"


def field_style() -> str:
    """值列普通行（不可滚的短值）的字段框占位：透明描边 + 4 px 内边距。

    存在的唯一理由是对齐：三行路径字段用的是只读 QLineEdit（能拉选到框外，见
    ``path_field_style``），它的文本左沿天然不在 0；这一列要是没有同一套内边距，
    表格就会出现两条文字左沿。

    声明值 1px 描边 + 4px padding，实测每侧吃掉 5 px（``contentsRect`` 报
    ``(5,1,w-10,h-2)``），与声明一致。
    """
    return (
        f"QLabel {{ {value_text()}"
        f"border: 1px solid transparent;"
        f"border-radius: {R_FIELD}px;"
        f"padding: 0 4px; }}"
    )


def path_field_style() -> str:
    """三行路径字段：只读 QLineEdit 的底色、描边与内边距。

    用 QLineEdit 而不是 QLabel，是因为 QLabel **没有视口**：文本按控件宽度排一次
    版，超出部分根本没参与排版，所以框外那几个字符既看不见也选不到（实测同一条
    103 字符路径，只读 QLineEdit 的 home/end 两态差 12408 个像素 = 有视口能滚，
    QLabel 是 0）。

    ``padding`` 取 7 不是随手写的：QLabel 那列的首个墨列实测在第 9 px，QLineEdit
    原生在第 2 px，补 7 才能让整列文字左沿对齐。
    """
    return (
        f"QLineEdit {{ {value_text()}"
        f"background-color: {BG};"
        f"border: 1px solid transparent;"
        f"border-radius: {R_FIELD}px;"
        f"padding: 0 7px; }}"
        f"QLineEdit:hover {{ background-color: {CHIP_OFF_BG};"
        f"border: 1px solid {CHIP_CUR_BD}; }}"
        f"QLineEdit:focus {{ background-color: {BG};"
        f"border: 1px solid {CHIP_CUR_BD}; }}"
    )


def separator_style() -> str:
    """发丝分隔线：1px，比描边更浅（配合 WA_StyledBackground 使用）。"""
    return f"background-color: {SEP}; border: none;"


def panel_style(selector: str) -> str:
    """面板底色 + 发丝描边。

    必须带 id 或类型限定：在 ``QFrame`` 上直接写 ``QFrame {{ ... }}`` 会连带
    命中内部的 QScrollArea（它也是 QFrame），把滚动区的框一起画出来。
    """
    return (
        f"{selector} {{"
        f"background-color: {BG};"
        f"border: 1px solid {CHIP_OFF_BD};"
        f"}}"
    )


def _pin_light_surface_palette(widget: QWidget) -> None:
    """将控件的浅底背景与前景色成对钉住，防止暗色 palette 导致白底白字或滚动条隐形。"""
    pal = QPalette(widget.palette())
    light = QColor(BG)
    ink = QColor(TEXT_PRIMARY)
    muted = QColor(TEXT_MUTED)
    pal.setColor(QPalette.ColorRole.Base, light)
    pal.setColor(QPalette.ColorRole.Window, light)
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        pal.setColor(group, QPalette.ColorRole.Text, ink)
        pal.setColor(group, QPalette.ColorRole.WindowText, ink)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, muted)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, muted)
    pal.setColor(QPalette.ColorRole.PlaceholderText, muted)
    widget.setPalette(pal)


def apply_transparent_scroll_area(
    scroll: QScrollArea, *, light_surface: bool = False
) -> None:
    """让 QScrollArea 透出父级底色，同时保留平台原生滚动条。

    不用 QSS 的原因：
    1) ``QScrollArea > QWidget > QWidget`` 会误命中 ``qt_scrollarea_vcontainer``
       和 ``qt_scrollarea_hcontainer`` 内的 ``QScrollBar``，令 macOS 滚动条退化
       为 1px 黑框 + 复古箭头；
    2) ``QScrollArea { background: transparent; }`` 会让 ``QMacStyle`` 误判暗
       背景，把原生滚动条画成几乎隐形的空心白胶囊。

    ``QScrollArea.setWidget()`` 内部会把内容控件的 ``autoFillBackground`` 重置
    为 ``True``，因此须在 ``setWidget()`` 之后调用，或改用
    :func:`set_transparent_scroll_widget`。

    ``light_surface=True`` 仅用于硬编码白底面板（如 ``StatusDrawer``、
    ``_PageDirectoryPopup``、``Popover``、``SourceFilterPopup``）：``QMacStyle``
    依据 ``QPalette.ColorRole.Base`` 决定 Overlay 滚动条明暗，系统深色外观下
    白底面板若不显式钉浅色，滚动条会退化成白底白胶囊。跟随系统深浅色的原生
    ``QDialog`` 应保持默认 ``False``。
    """
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setAutoFillBackground(False)
    viewport = scroll.viewport()
    if viewport is not None:
        viewport.setAutoFillBackground(False)
    content = scroll.widget()
    if content is not None:
        content.setAutoFillBackground(False)
    if light_surface:
        _pin_light_surface_palette(scroll)
        if viewport is not None:
            _pin_light_surface_palette(viewport)
        for bar in (scroll.verticalScrollBar(), scroll.horizontalScrollBar()):
            if bar is not None:
                _pin_light_surface_palette(bar)


def set_transparent_scroll_widget(
    scroll: QScrollArea, widget: QWidget, *, light_surface: bool = False
) -> None:
    """先挂载内容控件再关闭三层 autoFillBackground，避免 setWidget() 重置陷阱。"""
    scroll.setWidget(widget)
    apply_transparent_scroll_area(scroll, light_surface=light_surface)


# 表格选中项：显式给出背景/文字色，让 QStyleSheetStyle 接管 item 绘制，
# 跳过 Windows 11 原生样式在选中项左缘画的 1px 强调色竖条（Qt 6.11 的
# PE_PanelItemViewRow，QTableView 每格调用一次，会压在首字符上）。
# 颜色走 palette(highlight)/palette(highlighted-text)，跟随系统强调色与
# 深浅模式；只命中 item，表头/滚动条/未选中项仍走平台绘制。
# outline: 0 关掉 Win11 焦点框（外黑内白圆角，PE_FrameFocusRect 不受
# ::item 规则约束），它原本会压住选中格四边并侵入文字区；当前格仍由
# 实心选中色标识。
TABLE_SELECTION_QSS = (
    "QTableWidget::item:selected, QTableView::item:selected {"
    " background-color: palette(highlight);"
    " color: palette(highlighted-text);"
    "}"
    " QTableWidget, QTableView { outline: 0; }"
)

# 底层样式名：必须在 QApplication.setStyleSheet 之前记录。设了应用级样式表
# 之后 app.style() 变成 QStyleSheetStyle 包装层，objectName()/name() 都是
# 空串，无法再区分底层样式（QStyleSheetStyle 也不暴露 baseStyle）。
_base_style_name = ""


def set_base_style_name(name: str) -> None:
    global _base_style_name
    _base_style_name = name or ""


def table_selection_qss() -> str:
    """表格选中接管规则：仅 windows11 样式返回规则，其余返回空串。

    竖条是 Windows 11 样式的行为，Win10（windowsvista）/macOS/Fusion 没有，
    不该跟着改选中观感；上游修复该样式或样式改名后本规则自动不再生效。
    """
    return TABLE_SELECTION_QSS if _base_style_name == "windows11" else ""


def item_view_outline_qss(selector: str = "QTableWidget, QTableView") -> str:
    """仅 windows11：关掉 item view 的焦点框（外黑内白圆角，会压住当前格）。

    组件自带 ::item:selected 样式时（如绘图变量编辑器），焦点框仍需单独
    关闭；非 Win11 样式没有这条框，返回空串。
    """
    return f"{selector} {{ outline: 0; }}" if _base_style_name == "windows11" else ""
