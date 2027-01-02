"""
MultiCurveManager - 曲线绘图管理（统一版）

负责 DraggableGraphicsLayoutWidget 的曲线绘图、样式和可见性管理功能：
- 曲线添加和移除（统一路径，无模式切换）
- 曲线样式管理
- 可见性切换
- 图例管理

单线/多线模式统一后，所有曲线均存储在 pw.curves 字典中。
"""

from __future__ import annotations
import contextlib
import html
import math
import sys
from collections import Counter
from copy import deepcopy
from typing import Any, TYPE_CHECKING
from urllib.parse import quote

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QMessageBox
from src.core.config import (
    CURVE_HIT_TOLERANCE_PX,
    DEFAULT_CURVE_COLORS,
    DEFAULT_LINE_WIDTH,
    HIGHLIGHT_CURVE_Z,
    PRESET_CURVE_Z,
    is_grouped_loader,
    safe_qt_op,
    widget_alive,
)
from src.core.data_types import (
    DRAW_MODES,
    DRAW_MODE_SOURCE_AUTO,
    DRAW_MODE_SOURCE_USER,
    DRAW_MODE_STEP_POST,
    LINE_PRESETS,
    LINE_PRESET_AUTO,
    SYMBOL_POLICIES,
    SYMBOL_POLICY_AUTO,
    CurveInfo,
    CurveStyle,
    name_with_unit,
    resolve_line_pen,
    resolve_symbol_show,
    step_mode_for,
)
from src.core.logger import get_logger
from src.core.curve_transform import (
    NON_NUMERIC_FORMATS,
    format_transform,
    project_y,
    reproject,
    unproject_x_array,
)
from src.ui.drag_drop import (
    ANCHOR_SCHEME,
    COLOR_SCHEME,
    parse_legend_anchor,
)
from src.ui.identity_labels import bare_name, source_short_label
from src.ui.widgets.axis_manager import y_autorange_preserved, y_follow_explicit

logger = get_logger("widget.multi_curve")

if TYPE_CHECKING:
    from src.ui.widgets.plot_data_manager import PlotDataManager


# 命中距离比较的数值护栏（像素）。仿射映射相对逐点 mapViewToScene 的偏差
# 实测 ≤1.9e-9px（评审 G7，含 ±1e6 极端 x 域），取其 ~500 倍作阈值：既吸收
# 噪声让"恰好容差 / 精确并列"的判定确定，又远小于任何可感知的像素差。
_HIT_DISTANCE_EPS_PX = 1e-6

# resolve_line_pen 的 style 字符串 → Qt 线型（core 层不依赖 Qt）
_PEN_STYLE_MAP = {
    "solid": Qt.PenStyle.SolidLine,
    "dash": Qt.PenStyle.DashLine,
    "dot": Qt.PenStyle.DotLine,
}


# 图例色块 ■/□ 是富文本字符，大小由平台默认 UI 字体的字形决定：
# zh-CN Windows 的 Microsoft YaHei UI 9pt 下 U+25A0 只有 0.50em / 0.67 帽高，
# macOS 的 SF 13pt 为 0.73em / 1.0 帽高（win10_env 与本机实测）。仅 Windows 把
# 色块字符钉到系统自带的 Segoe UI Symbol（0.75em / 1.0 帽高），9pt 下从 6x6
# 提升到约 9x9 逻辑 px（行高 15→16）；其它平台保持原 HTML 逐字节不变。
# CSS 值用双引号：外层 HTML 的 style 属性是单引号，不能再用单引号。
def _legend_square_font_css(platform: str) -> str:
    return 'font-family:"Segoe UI Symbol"; ' if platform == "win32" else ""


_LEGEND_SQUARE_FONT_CSS = _legend_square_font_css(sys.platform)


# 平直曲线（窗口内 min==max）的跨度阈值：小于它按单点判可见
_VISIBLE_FLAT_EPS = 1e-12


def _visible_in_window(x, y, x0: float, x1: float, view_y) -> bool:
    """曲线在「当前 X 窗口 ∩ Y 视野」内是否有可见数据（R5 事件式判据）。

    自实现掩码：``pw._get_y_range_in_x_window`` 一类 helper 在空窗时会回退
    全量数据（P1-1），会把"窗外数据"误判成可见。这里空窗一律返回 False。

    平直段（窗口内 min==max）按"点是否落在视野内"判定；否则要求与视野
    有正长度交集。非有限 y 不参与。
    """
    xa = np.ravel(np.asarray(x, dtype=float))
    ya = np.ravel(np.asarray(y, dtype=float))
    if xa.size == 0 or ya.size != xa.size:
        return False
    mask = (xa >= x0) & (xa <= x1) & np.isfinite(ya)
    if not mask.any():
        return False
    ys = ya[mask]
    lo = float(ys.min())
    hi = float(ys.max())
    vlo, vhi = float(view_y[0]), float(view_y[1])
    if hi - lo < _VISIBLE_FLAT_EPS:
        return vlo <= lo <= vhi
    return min(hi, vhi) > max(lo, vlo)


def _min_segment_distance_px(
    px: float,
    py: float,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
) -> float:
    """点 (px,py) 到**一批**线段的最短距离（scene 像素，向量化）。

    端点须已过滤非有限值（NaN/inf 段不参与，对齐游标取值的 NaN 纪律）；
    空数组返回 inf。退化段（a==b，重复 x 的竖直 riser 会出现）按点到点算：
    把分母 0 换成 1 再强制 t=0，避免 0/0 产生 NaN 污染 argmin。
    """
    if ax.size == 0:
        return math.inf
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    degenerate = len_sq <= 0.0
    safe = np.where(degenerate, 1.0, len_sq)
    t = ((px - ax) * dx + (py - ay) * dy) / safe
    t = np.clip(np.where(degenerate, 0.0, t), 0.0, 1.0)
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)).min())


def _view_scene_affine(view_box: Any) -> tuple[float, float, float, float]:
    """解出 ``mapViewToScene`` 的仿射系数 ``(ox, oy, sx, sy)``。

    pyqtgraph ViewBox 的 view→scene 是 QTransform 仿射（无旋转/剪切），
    两个基点即可定标：``scene = origin + scale * view``。据此把候选段一次性
    向量化映射，省掉每段 2~3 次 ``mapViewToScene`` 的 Python↔C++ 往返——
    高密度下 8px 容差带可达上万段，逐段映射会让单击明显卡顿。
    等价性由 test_view_scene_affine_matches_per_point_mapping 钉死。
    """
    p0 = view_box.mapViewToScene(QPointF(0.0, 0.0))
    p1 = view_box.mapViewToScene(QPointF(1.0, 1.0))
    return p0.x(), p0.y(), p1.x() - p0.x(), p1.y() - p0.y()


def hit_test_curve(pw: Any, scene_pos: QPointF) -> str | None:
    """plot 点击命中检测：容差内最近的可见曲线胜出（R1 / D5）。

    纯函数（只读 pw），便于独立单测。口径：

    - 只遍历 ``pw.curves``：失效占位无曲线对象，不参与（R9）；隐藏曲线
      不参与（点不到的东西不该被选中）；
    - **候选窗口由像素容差反推**（rev3 设计变更，见下）：先把
      ``CURVE_HIT_TOLERANCE_PX`` 换算成 x 域宽度 ``dx_tol``，再用两次
      ``searchsorted`` 取出 x 区间与 ``[vx-dx_tol, vx+dx_tol]`` 相交的段。
      这是"距离可能 < 容差"的**必要条件**（最近点必落在段的 x 区间内），
      因此不漏命中；复杂度 O(曲线数 × (log n + k))，k = 容差带内采样数；
    - 端点缓存 ``ci.x_min/x_max`` 只做 **halo 粗筛**（各向外扩 dx_tol），
      不再是严格闭区间；
    - 距离在 **scene（像素）坐标** 算，容差为逻辑像素（Qt 已归一 DPI，
      两平台同口径）；映射走 ``_view_scene_affine`` + numpy 向量化；
    - 阶梯曲线额外测 L 形拐角两段，否则竖直 riser 点不中（风险 #6）。
      几何以 ``curve.opts['stepMode']`` 为渲染真相：'right'（step-post）
      = 旧值保持到 x1 再跳变，即 (x0,y0)→(x1,y0)→(x1,y1)；'left'
      （step-pre）= 跳变提前到 x0，即 (x0,y0)→(x0,y1)→(x1,y1)
      （语义经 test_step_mode_semantics_geometry 顶点序列钉死）；
    - 比较口径 ``d < best_d - _HIT_DISTANCE_EPS_PX``：容差边界严格小于，
      **浮点精度内并列取 curves 插入序在前者**。仿射映射与逐点
      ``mapViewToScene`` 有 ~1e-9px 级偏差，无护栏时"恰好 8.000px"与
      "精确等距"这两个测度为零的边界会随视图量级翻转（评审 NB-12）；
      护栏比噪声大 3 个量级、比可感知像素差小 6 个量级，判定因此确定。

    前提：``ci.x_data`` 非降序（真实路径恒成立——CSV 为 1..n 行号，时间轴
    经 ``offset + factor * index`` 单调映射；重复 x 允许，float32 量化与
    同 tick 多帧都会产生，容差带窗口天然覆盖）。

    rev3 设计变更（用户授权，取代计划 §3.3 原"严格 x 域粗筛 + (idx-1,idx)
    两线段邻域 + O(log n)"）——原口径有两处必然漏命中，探针实证：

    1. 固定 ±2 采样邻域与像素容差不同量纲：24.7 行/px 时 8px ≈ 198 行，
       尖峰侧面 1px 处最近段在 28 采样外 → 漏（r1_out_hit_edges B2 漏 66/126）；
    2. 严格 ``[x_min, x_max]`` 闭区间既吃掉首/尾点外侧 8px 的墨水（halo），
       又因 float32 往返误差拒绝**精确端点点击**（vx=60.00000000000001 >
       x_max=60.0）→ 56 次端点点击漏 13 次（r1_out_hit_quantify C2/C3）。
    """
    view_box = getattr(pw, "view_box", None)
    if view_box is None:
        return None
    curves = getattr(pw, "curves", None) or {}
    if not curves:
        return None
    vx = view_box.mapSceneToView(scene_pos).x()
    px, py = scene_pos.x(), scene_pos.y()
    ox, oy, sx, sy = _view_scene_affine(view_box)
    # sx==0（退化视图）时 dx_tol=inf → 窗口退化为全扫描，语义仍正确
    dx_tol = CURVE_HIT_TOLERANCE_PX / abs(sx) if sx else math.inf
    best_name: str | None = None
    best_d = float(CURVE_HIT_TOLERANCE_PX)

    for var_name, ci in curves.items():
        if not ci.visible or ci.curve is None:
            continue
        x_data, y_data = ci.x_data, ci.y_data
        if x_data is None or y_data is None or len(x_data) < 2:
            continue
        if not (ci.x_min - dx_tol <= vx <= ci.x_max + dx_tol):
            continue
        n = len(x_data)
        lo = max(0, int(np.searchsorted(x_data, vx - dx_tol, side="left")) - 1)
        hi = min(n - 1, int(np.searchsorted(x_data, vx + dx_tol, side="right")))
        if hi <= lo:
            continue
        xs = np.asarray(x_data[lo:hi + 1], dtype=np.float64)
        ys = np.asarray(y_data[lo:hi + 1], dtype=np.float64)
        x0, y0, x1, y1 = xs[:-1], ys[:-1], xs[1:], ys[1:]
        finite = (
            np.isfinite(x0) & np.isfinite(y0) & np.isfinite(x1) & np.isfinite(y1)
        )
        if not finite.any():
            continue
        x0, y0, x1, y1 = x0[finite], y0[finite], x1[finite], y1[finite]
        ax, ay = ox + sx * x0, oy + sy * y0
        bx, by = ox + sx * x1, oy + sy * y1
        step_mode = ci.curve.opts.get("stepMode")
        if step_mode == "right":
            cx, cy = bx, ay          # 拐角 (x1, y0)
        elif step_mode == "left":
            cx, cy = ax, by          # 拐角 (x0, y1)
        else:
            cx = cy = None
        if cx is None:
            d = _min_segment_distance_px(px, py, ax, ay, bx, by)
        else:
            # 阶梯只测 L 形两段，**不含对角线 (a,b)**：对角线穿过 L 的凹口，
            # 会把凹口里的空中点误判为命中（评审复跑实测误命中 255/4800）。
            d = min(
                _min_segment_distance_px(px, py, ax, ay, cx, cy),
                _min_segment_distance_px(px, py, cx, cy, bx, by),
            )
        if d < best_d - _HIT_DISTANCE_EPS_PX:
            best_d = d
            best_name = var_name
    return best_name


def curve_display_text(
    var_name: str,
    unit: str,
    display_name: str,
    *,
    loader=None,
    source: str = "",
) -> str:
    """Legend 显示名口径（D2/R7）：自定义名非空整串替换（不追加单位/来源），
    空回落 ``裸名 (unit)`` / ``裸名``；``source`` 仅在 R7 开关命中同名时传入。
    内部锚点/引用仍用 var_name，界面不展示 ``_G``。"""
    if display_name:
        return display_name
    base = bare_name(var_name, loader) if loader is not None else var_name
    text = name_with_unit(base, unit)
    return f"{text} ·{source}" if source else text


class MultiCurveManager:
    """负责曲线绘图和样式管理（统一版）"""

    def __init__(self, plot_data_manager: PlotDataManager):
        if plot_data_manager is None:
            raise ValueError(
                "MultiCurveManager requires a valid PlotDataManager instance"
            )
        self._data_manager = plot_data_manager

    @property
    def pw(self) -> Any:
        dm = self._data_manager
        if dm is None:
            raise RuntimeError(
                "MultiCurveManager: dependency chain broken (_data_manager is None)"
            )
        return dm.pw

    def _assign_curve_color(self, preferred_color: str | None = None) -> str:
        """为曲线分配颜色。

        - 首条曲线固定色板首色（无 preferred_color 时）
        - 指定 preferred_color 时使用该颜色
        - 否则按 curve_colors 顺序轮转
        - 索引在所有分支统一推进（含 preferred_color 场景），
          避免 reload 恢复 N 条曲线后索引停留导致颜色碰撞
        """
        pw = self.pw
        is_first_curve = len(pw.curves) == 0

        palette = getattr(pw, "curve_colors", None) or DEFAULT_CURVE_COLORS
        if preferred_color:
            color = preferred_color
        elif is_first_curve:
            color = palette[0]
        else:
            color = palette[pw.current_color_index % len(palette)]

        pw.current_color_index = max(pw.current_color_index + 1, 1)
        return color

    def _update_header_for_curves(self):
        """统一的图例更新逻辑

        始终使用 HTML 图例格式（颜色方块 + 文字），支持点击切换可见性。
        判空口径含失效占位（§6.1）：纯占位页也要渲染图例，否则占位条目永远不显示。
        """
        pw = self.pw
        curve_count = len(pw.curves)
        invalid_count = len(getattr(pw, "invalid_curves", {}) or {})
        logger.debug(
            "[HEADER] _update_header_for_curves: curve_count=%d, invalid_count=%d, 显示模式=%s",
            curve_count, invalid_count, "图例" if (curve_count + invalid_count) > 0 else "空",
        )

        if curve_count + invalid_count > 0:
            self.update_legend()
        else:
            pw.update_legend_label("channel name")

    def _legend_identity_context(self) -> tuple[object, dict[str, str]]:
        """图例身份上下文：``(loader, 同名来源标签)``。

        - loader 始终尽量返回：默认图例也要显示裸名（不泄漏 ``_G``）；
        - 来源标签只在宿主开启 ``_legend_append_source`` 时生成，且仅覆盖
          “裸名计数 > 1”的曲线（非同名不追加，手动改名在渲染侧不受影响）。
        """
        pw = self.pw
        try:
            host = pw.window()
        except (AttributeError, RuntimeError):
            return None, {}
        loader = getattr(host, "loader", None)
        if loader is None:
            return None, {}
        if not getattr(host, "_legend_append_source", False):
            return loader, {}

        names = list(pw.curves)
        names += list(getattr(pw, "invalid_curves", {}) or {})
        counts = Counter(bare_name(name, loader) for name in names)
        siblings = [
            name
            for name in names
            if counts.get(bare_name(name, loader), 0) > 1
        ]
        if not siblings:
            return loader, {}
        index: dict = {}
        get_index = getattr(loader, "get_source_index", None)
        if callable(get_index):
            try:
                index = get_index() or {}
            except (KeyError, AttributeError, RuntimeError):
                index = {}
        labels = {}
        for name in siblings:
            label = source_short_label(loader, name, index)
            if label:
                labels[name] = label
        return loader, labels

    def _build_legend_html(self) -> str:
        """构建图例 HTML（唯一样式来源，供显示与测试复用）

        锚点拆分（图例快速改色方案 §2.2）：色块 ■/□ 用 color:/// 锚点
        （左键弹调色板），名称用 curve:/// 锚点（左键切显隐），每条目
        产出两个锚点。失效占位条目保持单锚点 curve:/// 不变（✕ 仍走
        状态栏提示路径，中键可删占位）。
        """
        pw = self.pw
        # R7：loader 用于裸名；来源标签仅在开关开启且同名时非空
        loader, source_labels = self._legend_identity_context()
        legend_items = []
        for var_name, ci in pw.curves.items():
            color = ci.color
            unit = pw.units.get(var_name, "")
            # D2：自定义名整串替换；空回落 裸名 (unit)。锚点仍用内部名
            legend_text = html.escape(
                curve_display_text(
                    var_name,
                    unit,
                    ci.display_name,
                    loader=loader,
                    source=source_labels.get(var_name, ""),
                )
            )
            encoded = quote(var_name, safe="")

            if ci.visible:
                legend_items.append(
                    f"<a href='{COLOR_SCHEME}:///{encoded}' "
                    f"style='color: {color}; text-decoration: none;'>"
                    f"<span style='{_LEGEND_SQUARE_FONT_CSS}"
                    f"font-weight: bold;'>■</span></a>&nbsp;"
                    f"<a href='{ANCHOR_SCHEME}:///{encoded}' "
                    f"style='color: {color}; text-decoration: none;'>"
                    f"{legend_text}</a>"
                )
            else:
                legend_items.append(
                    f"<a href='{COLOR_SCHEME}:///{encoded}' "
                    f"style='text-decoration: none;'>"
                    f"<span style='{_LEGEND_SQUARE_FONT_CSS}"
                    f"color: {color}; opacity: 0.5;'>□</span></a>&nbsp;"
                    f"<a href='{ANCHOR_SCHEME}:///{encoded}' "
                    f"style='text-decoration: none;'>"
                    f"<span style='color: gray;'>{legend_text}</span></a>"
                )

        # 失效占位条目（§6.1）：置尾部，保留原色块但整体降透明度 + 灰名 +（缺失）后缀。
        # 图例是 QLabel setHtml，不涉场景写入，隐藏页刷新安全。
        invalid_curves = getattr(pw, "invalid_curves", {}) or {}
        for var_name, ref in invalid_curves.items():
            unit = pw.units.get(var_name, "")
            # 占位分支同样不得泄漏 _G：裸名 +（缺失），来源按开关追加
            legend_text = html.escape(
                curve_display_text(
                    var_name, unit, getattr(ref, "display_name", ""),
                    loader=loader,
                )
            ) + "（缺失）"
            source = source_labels.get(var_name)
            if source:
                legend_text += f" ·{html.escape(source)}"
            encoded = quote(var_name, safe="")
            legend_items.append(
                f"<a href='{ANCHOR_SCHEME}:///{encoded}' "
                f"style='text-decoration: none; opacity: 0.35;'>"
                f"<span style='color: {ref.color};'>✕</span>&nbsp;"
                f"<span style='color: gray;'>{legend_text}</span></a>"
            )
        return " | ".join(legend_items)

    def update_legend(self):
        """更新图例显示（多行自适应 + 锚点点击切换显隐）"""
        pw = self.pw
        legend_html = self._build_legend_html()
        if legend_html:
            pw.update_legend_label(legend_html)
        else:
            pw.update_legend_label("channel name")
        # 可见曲线集合变化会影响列宽候选（reload 也经此收尾）：静默后重算
        page = getattr(pw, "page", None)
        schedule = getattr(page, "schedule_axis_width_sync", None)
        if callable(schedule):
            schedule(context=True)

    def toggle_curve_visibility_by_name(self, var_name: str, *, is_user: bool = True):
        """通过变量名切换曲线可见性（图例名称点击/拖拽恢复共用入口）。

        统一走 ``_apply_visibility``：差量更新 + 单次刷新 + 一次
        curves_changed，与编辑器复选框共享同一语义（评审 P0-3 parity）。

        Args:
            var_name: 要切换可见性的变量名
            is_user: True=用户点击图例名称；False=程序化调用（图例拖拽
                落位后恢复可见性），程序化路径不入撤销栈。

        Returns:
            用户路径返回「切换前的可见性」，供调用方入栈；程序化路径返回 None。
        """
        pw = self.pw
        if var_name not in pw.curves:
            return None
        before = pw.curves[var_name].visible
        self._apply_visibility({var_name: not before})
        return before if is_user else None

    def apply_curve_visibility(self, var_name: str, visible: bool) -> bool:
        """设置单曲线显隐的显式值入口（编辑器复选框等显式动作，F5）。

        与 toggle 同源，区别只在语义是「设为某值」而非取反；隐藏/显示都会
        按可见集合重算 Y limits（显示允许扩张视野，隐藏不拉远用户视野）。

        Returns:
            是否实际应用。变量不存在或可见性未变化返回 False。
        """
        pw = self.pw
        ci = pw.curves.get(var_name)
        if ci is None or ci.visible == bool(visible):
            return False
        return self._apply_visibility({var_name: bool(visible)})

    def can_solo(self, var_name: str) -> bool:
        """「仅显示 var_name」是否会改变可见性（供菜单决定该项是否置灰）

        当前可见集合恰为 [var_name] 时该动作是空操作 → 置灰。单曲线
        plot 同样按「是否生效」判定，不做曲线数量特判。
        """
        pw = self.pw
        if var_name not in pw.curves:
            return False
        visible = [n for n, ci in pw.curves.items() if ci.visible]
        return visible != [var_name]

    def can_show_all(self) -> bool:
        """「显示全部变量」是否会改变可见性（存在隐藏曲线时才可点）"""
        return any(not ci.visible for ci in self.pw.curves.values())

    def _apply_visibility(self, targets: dict[str, bool]) -> bool:
        """批量应用可见性：差量更新 + 单次刷新（solo / show all / toggle /
        编辑器复选框共用）。

        只动需要变化的曲线，收尾一次性刷新（legend + 轴 + 光标标签），
        避免逐条切换导致的 N 次重绘。收尾 emit 一次 ``curves_changed``
        （批量窗口内抑制），让编辑器复选框/图例与真实态同步；编辑器回填
        一律 QSignalBlocker，不会形成「编辑器↔plot」信号回环（评审 P0-3：
        推翻此前「不 emit」的契约）。``_recreate_curve`` 稀有路径会经
        add_variable_to_plot 额外触发一次 emit，不影响语义。

        Args:
            targets: 变量名 → 期望可见性（无需变化的项由本函数内部过滤）

        Returns:
            是否有曲线的可见性发生了变化
        """
        pw = self.pw
        changes = {
            name: want
            for name, want in targets.items()
            if name in pw.curves and pw.curves[name].visible != want
        }
        if not changes:
            return False
        for name, vis in changes.items():
            ci = pw.curves[name]
            ci.visible = vis
            if ci.curve is None:
                continue
            try:
                if ci.curve.scene() is not None:
                    ci.curve.setVisible(vis)
                else:
                    self._recreate_curve(name)
            except Exception:
                self._recreate_curve(name)
        self.update_legend()
        # 只要本次有曲线被显示就允许扩张；仅隐藏时不拉远用户视野
        self._update_axes_for_multi_curve(
            allow_y_expand=any(changes.values())
        )
        if pw.vline.isVisible():
            pw.update_cursor_label()
        if not getattr(pw, "_batch_adding", False):
            pw.curves_changed.emit()
            safe_qt_op(pw.notify_source_candidate, "曲线显隐")
        return True

    def solo_curve_visibility(self, var_name: str) -> bool:
        """仅显示 var_name，其余全部隐藏（恢复全部见 show_all_curves）"""
        pw = self.pw
        if var_name not in pw.curves:
            return False
        return self._apply_visibility({n: n == var_name for n in pw.curves})

    def show_all_curves(self) -> bool:
        """恢复所有曲线可见"""
        return self._apply_visibility({n: True for n in self.pw.curves})

    def _finalize_batch_add(
        self,
        *,
        update_header: bool = True,
        vline_fallback: tuple[float, float] | None = None,
        sync_min_xrange: bool = True,
        scene: bool = True,
        allow_y_expand: bool = True,
    ) -> None:
        """批量添加收尾：补偿 _batch_adding 模式跳过的副作用（唯一权威实现）。

        普通批量添加（add_variables_to_plot）与 reload 批量重建
        （cursor_sync_manager.replots_after_loading）共用，避免双实现漂移。

        Args:
            update_header: 是否刷新 legend/header（调用方已刷新时传 False）
            vline_fallback: 无可见曲线（全隐藏）时的 vline bounds 回退范围；
                不传则保持原 bounds 不变（普通批量路径行为）
            sync_min_xrange: 是否触发全局 minXRange 同步（reload 路径在
                所有 plot 重建后统一触发一次，传 False）
            scene: 是否允许写场景（游标 item / 标签）。非活动页传 False，
                保持默认 True 以兼容既有单页调用。
            allow_y_expand: 是否允许按窗口内数据扩张 Y 视野。撤销 / 重做
                回放传 False：回放只还原状态，不得把用户放大的视野拉远。
        """
        pw = self.pw
        if update_header:
            self._update_header_for_curves()

        self._update_axes_for_multi_curve(allow_y_expand=allow_y_expand)

        x_arrays = pw._collect_visible_curve_arrays('x_data')
        if x_arrays:
            combined = np.concatenate(x_arrays)
            min_x, max_x = np.nanmin(combined), np.nanmax(combined)
        else:
            min_x, max_x = vline_fallback if vline_fallback is not None else (None, None)

        if min_x is not None:
            if scene:
                pw._set_vline_bounds([min_x, max_x])
                pw._update_cursor_after_plot(min_x, max_x)
            else:
                # 静默设 bounds：setBounds 内部 setValue(value()) 会把越界的
                # vline 钳到新边界并 emit sigPositionChanged，pinned 状态下
                # on_vline_position_changed 会把钳制值写回全局 pinned_x_values
                # （契约 2：隐藏页恢复/补 bounds 必须信号阻断 + 抑制回写）。
                from contextlib import ExitStack

                from PySide6.QtCore import QSignalBlocker

                previous = getattr(pw, "_suppress_pin_update", False)
                pw._suppress_pin_update = True
                try:
                    with ExitStack() as stack:
                        for attr in ("vline", "vline2"):
                            line = getattr(pw, attr, None)
                            if line is None:
                                continue
                            try:
                                stack.enter_context(QSignalBlocker(line))
                            except TypeError:
                                # 组件测试替身非 QObject：抑制标志仍生效
                                pass
                        pw._set_vline_bounds([min_x, max_x])
                finally:
                    pw._suppress_pin_update = previous

        if scene:
            if pw.vline.isVisible():
                pw.update_cursor_label()
        else:
            pw.mark_dirty_for_activation()

        pw._recalc_max_point_density()

        if sync_min_xrange:
            main_window = pw.window()
            if main_window is not None and hasattr(main_window, 'cursor_sync_manager'):
                main_window.cursor_sync_manager._sync_min_xrange()

    def _announce_auto_step(self, var_names: list, *, batch: bool = False) -> None:
        """播报本批新增曲线中自动判为阶梯的枚举通道（仅 'auto' 来源）。

        交互入口（拖入/编辑器添加）调用；quiet 程序化路径
        （reload/模板恢复/_recreate_curve 重建）不调用，避免刷屏。
        batch=True 时即使只有 1 条也用汇总文案（批量拖入语境）。
        """
        stepped = [
            n for n in var_names
            if (ci := self.pw.curves.get(n)) is not None
            and ci.draw_mode_source == DRAW_MODE_SOURCE_AUTO
            and ci.draw_mode == DRAW_MODE_STEP_POST
        ]
        if not stepped:
            return
        main_window = self.pw.window()
        show = getattr(main_window, "_show_status_message", None)
        if not callable(show):
            return
        if not batch and len(stepped) == 1:
            show(f"通道 {stepped[0]} 为枚举量，已用阶梯显示（枚举无中间态）")
        else:
            show(f"{len(stepped)} 个枚举通道已用阶梯显示（枚举无中间态）")

    def _recreate_curve(self, var_name: str):
        """重新创建失效的曲线"""
        pw = self.pw
        old_ci = None
        old_curve = None
        old_was_in_scene = False
        old_removed = False

        def restore_old_curve():
            if old_ci is None:
                return
            current = pw.curves.get(var_name)
            if current is not old_ci:
                if current is not None and current.curve is not None:
                    if current.curve.scene() is not None:
                        pw.plot_item.removeItem(current.curve)
                pw.curves[var_name] = old_ci
            if (
                old_removed
                and old_was_in_scene
                and old_curve is not None
                and old_curve.scene() is None
            ):
                old_curve.setParentItem(pw.plot_item.vb.childGroup)
                pw.plot_item.addItem(old_curve)

        try:
            if var_name in pw.curves:
                ci = pw.curves[var_name]
                old_ci, old_curve = ci, ci.curve
                # 保留用户钉住的绘制方式（source=='user' 时记录；
                # 'auto' 来源让重建按元数据重新判定，与 reload 同构）
                pinned_mode = (
                    ci.draw_mode
                    if ci.draw_mode_source == DRAW_MODE_SOURCE_USER
                    else None
                )
                pinned_preset = (
                    ci.line_preset
                    if getattr(ci, "line_preset", LINE_PRESET_AUTO) != LINE_PRESET_AUTO
                    else None
                )
                # 第 6 轮 P1-C：数据点策略与显隐同属用户钉住状态，重建不得
                # 静默重置（add_variable_to_plot 新建 CurveInfo 回落 auto/可见）。
                # 与 reload 接力（cursor_sync_manager saved_state）同族保真。
                pinned_policy = (
                    ci.symbol_policy
                    if getattr(ci, "symbol_policy", SYMBOL_POLICY_AUTO) != SYMBOL_POLICY_AUTO
                    else None
                )
                pinned_visible = ci.visible
                # 编辑器强化轮 D3/D6：显示名/换算同属用户设置，重建不得丢
                pinned_display_name = ci.display_name
                pinned_factor = ci.factor
                pinned_offset = ci.offset
                pinned_transform = pinned_factor != 1.0 or pinned_offset != 0.0
                # 先移除旧项，避免重建期信号观察到同名双曲线；失败由上方回填。
                if old_curve is not None and old_curve.scene() is not None:
                    old_was_in_scene = True
                    old_removed = True
                    pw.plot_item.removeItem(old_curve)
                success = self.add_variable_to_plot(
                    var_name,
                    skip_existence_check=True,
                    preferred_color=ci.color,
                    announce_step=False,
                    quiet=True,
                )
                if success and var_name in pw.curves:
                    new_ci = pw.curves[var_name]
                    new_ci.display_name = pinned_display_name
                    if pinned_transform:
                        new_ci.factor = pinned_factor
                        new_ci.offset = pinned_offset
                        # 重投影只从 y_raw 出发；setData 无条件补（下方
                        # pinned_mode 分支不覆盖无钉住绘制方式的场景）
                        reproject(new_ci)
                        if new_ci.curve is not None:
                            try:
                                new_ci.curve.setData(
                                    new_ci.x_data, new_ci.y_data,
                                    stepMode=step_mode_for(new_ci.draw_mode),
                                )
                            except Exception:
                                logger.debug(
                                    "重建恢复换算失败: %s", var_name, exc_info=True
                                )
                    if pinned_policy:
                        new_ci.symbol_policy = pinned_policy
                    if not pinned_visible:
                        new_ci.visible = False
                        if new_ci.curve is not None:
                            new_ci.curve.setVisible(False)
                    if pinned_preset:
                        new_ci.line_preset = pinned_preset
                    if (pinned_preset or pinned_policy) and new_ci.curve is not None:
                        try:
                            x_min, x_max = pw.view_box.viewRange()[0]
                            show = resolve_symbol_show(new_ci, x_max - x_min)
                            pw._apply_curve_style(var_name, show)
                        except Exception:
                            logger.debug(
                                "重建恢复样式预设/数据点策略失败: %s", var_name, exc_info=True
                            )
                    # add 路径按默认换算（raw）定过 limits；恢复换算后必须按
                    # 投影数据重算。必须放在 visible/policy/preset 全部恢复后：
                    # 重建瞬间 add 置 visible=True，提前重算会把已隐藏曲线的
                    # 投影值计入 limits（评审 P1-2）
                    if pinned_transform:
                        try:
                            self._update_axes_for_multi_curve(allow_y_expand=False)
                        except Exception:
                            logger.debug(
                                "重建恢复换算后 Y 范围重算失败: %s",
                                var_name, exc_info=True,
                            )
                elif old_ci is not None:
                    restore_old_curve()
                if success and pinned_mode and var_name in pw.curves:
                    new_ci = pw.curves[var_name]
                    new_ci.draw_mode = pinned_mode
                    new_ci.draw_mode_source = DRAW_MODE_SOURCE_USER
                    if new_ci.curve is not None:
                        try:
                            new_ci.curve.setData(
                                new_ci.x_data, new_ci.y_data,
                                stepMode=step_mode_for(pinned_mode),
                            )
                        except Exception:
                            logger.debug(
                                "重建恢复绘制方式失败: %s", var_name, exc_info=True
                            )
                if success and var_name in pw.curves and (
                    not pinned_visible or pinned_policy or pinned_preset or pinned_mode
                    or pinned_transform or pinned_display_name
                ):
                    # 评审 B-1/NB-1：全部恢复（含 draw_mode）完成后再刷一次
                    # legend 与 curves_changed，避免订阅者看到瞬态 auto/可见态。
                    # 刷新殿后：避免 legend 异常连带跳过 mode 恢复（NB-3）。
                    if not getattr(pw, "_batch_adding", False):
                        self.update_legend()
                        pw.curves_changed.emit()
        except Exception:
            restore_old_curve()
            logger.warning("重建曲线 '%s' 失败", var_name, exc_info=True)

    def _collect_visible_curve_arrays(self, key: str) -> list:
        """收集可见曲线的数据数组"""
        pw = self.pw
        arrays = []
        if not getattr(pw, "curves", None):
            return arrays
        for ci in pw.curves.values():
            if not ci.visible:
                continue
            data = getattr(ci, key, None)
            if data is None:
                continue
            arr = np.asarray(data)
            if arr.size == 0:
                continue
            arrays.append(arr)
        return arrays

    def _collect_visible_curve_pairs(self) -> list:
        """收集可见曲线的 x-y 数据对"""
        pw = self.pw
        pairs = []
        if not getattr(pw, "curves", None):
            return pairs
        for ci in pw.curves.values():
            if not ci.visible:
                continue
            x_data = ci.x_data
            y_data = ci.y_data
            if x_data is None or y_data is None:
                continue
            x_arr = np.asarray(x_data)
            y_arr = np.asarray(y_data)
            if x_arr.size == 0 or y_arr.size == 0:
                continue
            pairs.append((x_arr, y_arr))
        return pairs

    def _get_x_window_intersected(self, x_values) -> tuple:
        """计算用户当前 X viewRange 与新数据范围的交集。

        v5.x 修复问题 B：reload 后 Y viewRange 应基于"用户可见窗口与新数据的交集"，
        而非旧的 X viewRange（可能包含已不存在的数据范围）。
        交集为空时返回 (min > max) 的反转范围，使 _get_y_range_in_x_window
        内部 mask 为空，触发其回退逻辑（基于全数据范围）。
        """
        pw = self.pw
        try:
            data_x_min = float(np.min(x_values))
            data_x_max = float(np.max(x_values))
            view_x_min, view_x_max = pw.view_box.viewRange()[0]
            x_min = max(float(view_x_min), data_x_min)
            x_max = min(float(view_x_max), data_x_max)
            if x_min > x_max:
                # 交集为空：返回反转范围使 mask 为空，触发全数据回退
                return data_x_max + 1.0, data_x_min - 1.0
            return x_min, x_max
        except Exception:
            # 异常时返回反转范围，触发全数据回退（保守策略）
            try:
                return float(np.max(x_values)) + 1.0, float(np.min(x_values)) - 1.0
            except Exception:
                return 1.0, 0.0

    def get_curve_x_limits(self, curves_filter: str = "visible") -> tuple:
        """获取曲线 X 轴限制（统一版：始终从 curves 字典获取）

        Args:
            curves_filter: "visible" — 仅可见曲线；"all" — 所有曲线（含隐藏）

        Returns:
            (min_x, max_x) 或 (None, None) 当无数据时
        """
        pw = self.pw
        mins = []
        maxs = []

        for ci in pw.curves.values():
            if curves_filter == "visible" and not ci.visible:
                continue
            mins.append(ci.x_min)
            maxs.append(ci.x_max)

        if not mins:
            return (None, None)
        return (min(mins), max(maxs))

    def _apply_y_view_expand_only(
        self,
        pre_view_y: tuple[float, float],
        data_range: tuple[float, float] | None = None,
    ) -> None:
        """按「只扩不缩」更新 Y 视野（单量添加 / 显隐切换 / 批量重建共用）。

        调用方必须在会覆盖视野的 ``_set_safe_y_range`` 之前捕获
        ``pre_view_y``：该函数无条件 setYRange，之后再读 viewRange 只会
        拿到被污染的全量范围。

        Args:
            pre_view_y: 覆盖前的用户视野
            data_range: 希望纳入视野的数据范围；None 或含非有限值时只还原
                用户视野（窗口内看不到的数据不扩张视野）
        """
        pw = self.pw
        if data_range is not None:
            data_min_y, data_max_y = data_range
            if np.isfinite(data_min_y) and np.isfinite(data_max_y):
                final_min_y = min(pre_view_y[0], data_min_y)
                final_max_y = max(pre_view_y[1], data_max_y)
                if final_min_y < pre_view_y[0] or final_max_y > pre_view_y[1]:
                    pw._set_safe_y_range(
                        final_min_y, final_max_y, set_limits=False
                    )
                    return
        # 无需扩张：全量调用已覆盖过视野，用 padding=0 精确还原，
        # 避免把已含 padding 的视野再 pad 一次
        pw.view_box.setYRange(pre_view_y[0], pre_view_y[1], padding=0)

    def _update_axes_for_multi_curve(
        self,
        _update_x_range: bool = False,
        *,
        allow_y_expand: bool = True,
    ):
        """为多曲线更新坐标轴范围。

        计算所有可见曲线的数据范围，并更新坐标轴显示范围。
        只考虑 visible=True 的曲线，忽略隐藏的曲线。

        Y 视野遵循「只扩不缩」：隐藏曲线不缩小用户视野（显隐切换不再
        重设视野），新可见曲线在窗口内的数据超出视野时才扩张。

        Args:
            allow_y_expand: 是否允许按窗口内数据扩张 Y 视野。隐藏曲线、
                删除曲线等「未新增可见数据」的场景传 False：只重算
                limits，视野原值还原，避免把用户放大的视野拉远。

        注意:
            limits 随可见集合收缩时（隐藏/删除曲线后），若用户视野完全落在
            剩余曲线 limits 之外，pyqtgraph 会把视野钳制回 limits —— 这属
            预期：此时用户停留在已不可见数据的区间，需拉回仍可查看的范围。
            _update_x_range 参数已废弃（保留仅为 API 兼容）。
            X 轴 limits 由 compute_global_x_limits 统一管理。
        """
        pw = self.pw

        if not pw.curves:
            return

        pairs = self._collect_visible_curve_pairs()
        if not pairs:
            return
        x_values = np.concatenate([p[0] for p in pairs])
        y_values = np.concatenate([p[1] for p in pairs])
        if x_values.size == 0 or y_values.size == 0:
            return

        # P1-N（上轮 P1-12）：下方 _set_safe_y_range / setYRange 会按 pyqtgraph
        # 默认语义关掉 Y autoRange——用户显式开启的 Ctrl+Y 跟随会被显隐/删除/
        # 批量重建静默废除。y_autorange_preserved 只复原标记不强制重算
        # （与 zoom_x 的既有用法一致）。
        with y_autorange_preserved(pw.view_box):
            # 先捕获用户视野：下方 set_limits=True 的全量调用会覆盖它
            pre_view_y = tuple(pw.view_box.viewRange()[1])

            all_data_min_y = np.nanmin(y_values)
            all_data_max_y = np.nanmax(y_values)
            self.pw._set_safe_y_range(
                all_data_min_y, all_data_max_y, set_limits=True
            )

            if not allow_y_expand:
                # 隐藏/删除等未新增可见数据的场景：limits 已重算完毕，
                # 跳过 special_limits 与窗口交集的扫描，视野原值还原即可
                self._apply_y_view_expand_only(pre_view_y, None)
                return

            special_limits = self._data_manager.handle_single_point_limits(
                x_values, y_values
            )
            if special_limits:
                min_x, max_x, min_y, max_y = special_limits
                self._apply_y_view_expand_only(pre_view_y, (min_y, max_y))
            else:
                # v5.x 修复问题 B：用 viewRange 与新数据范围的交集，而非旧 viewRange
                x_min, x_max = self._get_x_window_intersected(x_values)

                # 逐曲线取窗口内有效数据范围：窗口内无采样点或 y 全无效的曲线
                # 不参与（_get_y_range_in_x_window 会回退到其全量范围，而窗口内
                # 看不到这些数据，不应借它扩张视野）
                ranges: list[tuple[float, float]] = []
                if x_min <= x_max:
                    for x_arr, y_arr in pairs:
                        mask = (x_arr >= x_min) & (x_arr <= x_max)
                        if not mask.any() or not np.isfinite(y_arr[mask]).any():
                            continue
                        ranges.append(
                            pw._get_y_range_in_x_window(x_arr, y_arr, x_min, x_max)
                        )

                data_range = None
                if ranges:
                    data_range = (
                        float(min(r[0] for r in ranges)),
                        float(max(r[1] for r in ranges)),
                    )
                self._apply_y_view_expand_only(pre_view_y, data_range)

    def apply_curve_color(self, var_name: str, color_name: str) -> bool:
        """将指定曲线的颜色更新为给定颜色（编辑器与图例调色板共用入口）。

        从 plot_variable_editor._apply_color_to_curve 整体下沉（刷新链
        逐项不变）：ci.color → pen（按预设+当前 symbol/选中态解析）→
        symbol pen/brush → 清缓存 pen key → update_legend → 立即 UI 刷新
        → 清游标项 → 重置游标节流 → 游标标签。

        Args:
            var_name: 变量名
            color_name: 颜色名（预设色名或 QColor.name()）

        Returns:
            是否实际应用。变量不存在时静默返回 False（守卫），调用方按
            返回值决定自身后续刷新（编辑器表格色块样式等）。
        """
        pw = self.pw
        if var_name not in pw.curves:
            return False
        ci = pw.curves[var_name]
        ci.color = color_name
        if ci.curve is not None:
            curve_obj = ci.curve
            # 宽度/线型由预设解析（单一真相源），不再从 old_pen 读宽：
            # 必须按当前 symbol 态 + 选中态解析，否则选中态改色会丢 hl 宽度，
            # 且后续热路径受 _is_interacting 门控可能长期不补刷
            x_min, x_max = pw.view_box.viewRange()[0]
            show_symbols = resolve_symbol_show(ci, x_max - x_min)
            highlighted = ci.visible and var_name in (
                getattr(pw, "_legend_selection", ()) or ()
            )
            width, style = resolve_line_pen(ci, show_symbols, highlighted)
            curve_obj.setPen(
                pg.mkPen(color=color_name, width=width, style=_PEN_STYLE_MAP[style])
            )

            # 如果curve当前有symbols，也需要更新symbol的颜色
            if hasattr(curve_obj, "_has_symbols") and curve_obj._has_symbols:
                curve_obj.setSymbolPen(color_name)
                curve_obj.setSymbolBrush(color_name)

            # 清除缓存标志，强制下次刷新时重新应用样式
            if hasattr(curve_obj, "_cached_pen_key"):
                delattr(curve_obj, "_cached_pen_key")

        pw.update_legend()
        # 重新应用样式以确保symbol/线宽保持一致
        if hasattr(pw, "_queue_ui_refresh"):
            pw._queue_ui_refresh(immediate=True)
        pw._clear_cursor_items()
        if hasattr(pw, "_last_cursor_update_time"):
            pw._last_cursor_update_time = 0
        if pw.vline.isVisible():
            pw.update_cursor_label()
        # 与其余 style 入口（draw_mode/symbol/preset/display_name/transform）
        # 同口径：通知编辑器就地刷色块/摘要；批量窗口内由调用方收尾统一 emit
        if not getattr(pw, "_batch_adding", False):
            pw.curves_changed.emit()
        return True

    def _refresh_curve_style_now(self, var_name: str, ci) -> None:
        """按当前可见 X 范围立即重刷单曲线样式（不走交互防抖守卫）。"""
        pw = self.pw
        x_min, x_max = pw.view_box.viewRange()[0]
        show = resolve_symbol_show(ci, x_max - x_min)
        pw._apply_curve_style(var_name, show)

    def _apply_curve_style_field(
        self,
        var_name: str,
        *,
        field: str,
        value: str,
        allowed,
        log_tag: str,
        error_msg: str,
        apply_fn,
        extra_updates: dict | None = None,
    ) -> bool:
        """单曲线样式字段统一应用入口：校验 → 备份旧值 → 尝试应用 → 失败回滚 → emit。"""
        pw = self.pw
        if value not in allowed:
            logger.warning("[%s] 非法取值: %s", log_tag, value)
            return False
        ci = pw.curves.get(var_name)
        if ci is None or ci.curve is None:
            return False
        updates = {field: value, **(extra_updates or {})}
        old_values = {k: getattr(ci, k) for k in updates}
        for k, v in updates.items():
            setattr(ci, k, v)
        try:
            apply_fn(ci)
        except Exception:
            # 异常回滚全部已写字段：防先写后试残留钉住值，避免重试被同值守卫吞掉
            for k, old_v in old_values.items():
                setattr(ci, k, old_v)
            logger.error(error_msg, var_name, value, exc_info=True)
            return False
        # 曲线集合不变，但已打开的变量编辑器下拉需要就地回填新值；
        # 批量搬运窗口内抑制逐条 emit，由批量收尾统一发一次。
        if not getattr(pw, "_batch_adding", False):
            pw.curves_changed.emit()
        return True

    def apply_curve_draw_mode(self, var_name: str, draw_mode: str) -> bool:
        """切换单曲线绘制方式：直线 / 阶梯后（step-post）/ 阶梯前（step-pre）。

        通过 ``ci.curve.setData(x, y, stepMode=...)`` 重建路径；pen/symbol/
        connect 等既有 opts 不受影响（symbol 仍画在原始数据点上）。
        'auto' → stepMode=None（回到直线）。

        与线色同口径：会话内存活；reload 经 saved_state 恢复用户钉住值
        （source=='user'），'auto' 来源按新数据元数据重新判定。
        应用失败时同时回滚 ``draw_mode`` 与 ``draw_mode_source``。

        Returns:
            是否实际应用。变量不存在或 draw_mode 非法时返回 False。
        """
        return self._apply_curve_style_field(
            var_name,
            field="draw_mode",
            value=draw_mode,
            allowed=DRAW_MODES,
            log_tag="DRAW_MODE",
            error_msg="切换绘制方式失败: var=%s, mode=%s",
            apply_fn=lambda ci: ci.curve.setData(
                ci.x_data, ci.y_data, stepMode=step_mode_for(draw_mode)
            ),
            # 用户显式选择：来源钉住为 'user'，本会话内不被枚举自动判定覆盖
            extra_updates={"draw_mode_source": DRAW_MODE_SOURCE_USER},
        )

    def apply_curve_symbol_policy(self, var_name: str, policy: str) -> bool:
        """切换单曲线 symbol 策略：自动 / 始终显示 / 始终隐藏。

        只写 ``ci.symbol_policy`` 并按当前可见区间立即应用一次
        （resolve_symbol_show 共用逐曲线判定；显式用户动作不走
        update_plot_style 的交互/重载守卫——编辑器/菜单操作时防抖
        残留的 ``_is_interacting`` 不应吞掉即时反馈）。后续缩放/滚动
        仍由 update_plot_style 热路径按同口径自动重判。
        应用失败时回滚 ``symbol_policy``。

        Returns:
            是否实际应用。变量不存在或 policy 非法时返回 False。
        """
        return self._apply_curve_style_field(
            var_name,
            field="symbol_policy",
            value=policy,
            allowed=SYMBOL_POLICIES,
            log_tag="SYMBOL_POLICY",
            error_msg="应用 symbol 策略失败: var=%s, policy=%s",
            apply_fn=lambda ci: self._refresh_curve_style_now(var_name, ci),
        )

    def apply_curve_line_preset(self, var_name: str, preset: str) -> bool:
        """切换单曲线样式预设：默认 / 粗实线 / 虚线 / 点线。

        只写 ``ci.line_preset`` 并按当前可见区间立即应用一次
        （与 apply_curve_symbol_policy 同口径：显式用户动作不走交互守卫）。
        后续缩放/滚动由 update_plot_style 热路径经 resolve_line_pen 保持。
        应用失败时回滚 ``line_preset``。

        Returns:
            是否实际应用。变量不存在或 preset 非法时返回 False。
        """
        return self._apply_curve_style_field(
            var_name,
            field="line_preset",
            value=preset,
            allowed=LINE_PRESETS,
            log_tag="LINE_PRESET",
            error_msg="应用样式预设失败: var=%s, preset=%s",
            apply_fn=lambda ci: self._refresh_curve_style_now(var_name, ci),
        )

    def apply_curve_display_name(self, var_name: str, display_name: str) -> bool:
        """设置单曲线自定义 Legend 显示名（编辑器/右键重置共用入口，D2）。

        空串 = 恢复默认 ``var (unit)``；非空整串替换（不追加单位）。
        失效占位同样支持（D6）。内部锚点仍用 var_name，改名不破坏引用。
        播报文案与重置口径收口在本入口（兄弟路径 parity）。

        Returns:
            是否实际应用。变量/占位不存在或同值时返回 False。
        """
        pw = self.pw
        ci = pw.curves.get(var_name)
        target = ci if ci is not None else (
            (getattr(pw, "invalid_curves", {}) or {}).get(var_name)
        )
        if target is None:
            return False
        name = str(display_name or "")
        if target.display_name == name:
            return False
        target.display_name = name
        if not getattr(pw, "_batch_adding", False):
            pw.update_legend()
            pw.curves_changed.emit()
            show = getattr(pw.window(), "_show_status_message", None)
            if callable(show):
                if name:
                    show(f"已修改 {var_name} 显示名：{name}")
                else:
                    show(f"已重置 {var_name} 显示名")
        return True

    def apply_curve_transform(
        self,
        var_name: str,
        factor: float,
        offset: float,
        *,
        allow_y_rescue: bool = True,
    ) -> bool:
        """设置单曲线线性换算 y' = factor·y + offset（D3，共享入口）。

        重投影只从 ``ci.y_raw`` 出发（防叠乘）；setData 后走改色同族刷新链
        （UI 立即刷新含 Y 轴/统计 → 清游标项 → 节流清零 → 游标标签），
        游标读数/标记统计跟随变换后值。枚举/日期/纯时间（enum/date/s）与
        失效占位拒收；非有限数拒收；同值 no-op。

        R5：换算把曲线整体移出当前视野时，自动执行本子图的「基于 X 调整 Y
        轴」（``auto_y_in_x_range`` 叶子入口；页级 Ctrl+Y 的跨子图联动不在
        此列）并冻结 Y（``_rescue_y_after_transform``），播报合并进既有一条。

        Args:
            allow_y_rescue: 是否允许 R5 救援。单条搬运（batch=False 也会走本
                入口）必须显式传 False：搬运不应抢目标图的用户视野。

        Returns:
            是否实际应用。拒收/不存在/同值/setData 失败返回 False。
        """
        pw = self.pw
        ci = pw.curves.get(var_name)
        if ci is None or ci.curve is None:
            return False
        if ci.y_format in NON_NUMERIC_FORMATS:
            return False
        try:
            f = float(factor)
            o = float(offset)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(f) and math.isfinite(o)):
            return False
        if ci.factor == f and ci.offset == o:
            return False
        # R5：判据要用「换算前视野 + 换算前显示值」，必须在重投影与
        # limits/Y 重算之前判定（ci.y_data 此刻仍是旧投影；隐藏曲线不参与）
        pre_visible = False
        if allow_y_rescue and ci.visible and ci.y_data is not None:
            x0, x1 = pw.view_box.viewRange()[0]
            pre_visible = _visible_in_window(
                ci.x_data, ci.y_data, x0, x1, pw.view_box.viewRange()[1]
            )
        ci.factor, ci.offset = f, o
        reproject(ci)
        try:
            ci.curve.setData(ci.x_data, ci.y_data, stepMode=step_mode_for(ci.draw_mode))
        except Exception:
            logger.error(
                "应用换算失败: var=%s, factor=%s, offset=%s",
                var_name, f, o, exc_info=True,
            )
            return False
        # F4（D15）：limits 按投影后数据重算；视野落在新 limits 内则原样保留
        # （连续调参不跳视图），超出则由 pyqtgraph 按新 limits 夹紧
        try:
            self._update_axes_for_multi_curve(allow_y_expand=False)
        except Exception:
            logger.debug("变换后 Y 范围重算失败: %s", var_name, exc_info=True)
        rescued = False
        if pre_visible and not getattr(pw, "_batch_adding", False):
            rescued = self._rescue_y_after_transform(ci)
        if not getattr(pw, "_batch_adding", False):
            pw.curves_changed.emit()
        if hasattr(pw, "_queue_ui_refresh"):
            pw._queue_ui_refresh(immediate=True)
        pw._clear_cursor_items()
        if hasattr(pw, "_last_cursor_update_time"):
            pw._last_cursor_update_time = 0
        if pw.vline.isVisible():
            pw.update_cursor_label()
        if not getattr(pw, "_batch_adding", False):
            show = getattr(pw.window(), "_show_status_message", None)
            if callable(show):
                # D22：救援提示合并进既有一条播报，不二次播报
                suffix = "（超出视野，已适配 Y）" if rescued else ""
                if f == 1.0 and o == 0.0:
                    show(f"已重置 {var_name} 换算{suffix}")
                else:
                    show(f"已修改 {var_name} 换算：y' = {format_transform(f, o)}{suffix}")
        return True

    def _rescue_y_after_transform(self, ci: CurveInfo) -> bool:
        """R5：换算后曲线整体移出视野时救援 Y 并冻结（D21–D24）。

        判据是事件式的：换算前该曲线在 X 窗口内可见，且换算后与非空 Y
        视野完全无交集才出手（A/E/F 等负例除 D15 的 limits 夹紧外不额外
        动视野）。判定只看被编辑曲线，执行走本子图 ``auto_y_in_x_range``
        的可见曲线并集（D23；页级 Ctrl+Y 入口会遍历整页子图并播报，此处
        不调用，避免双播报）。X 视野全程不动。

        冻结顺序：``updateAutoRange`` 同步落实后先关 Y autoRange、再
        ``setAutoVisible``——后者会排队一次重算，若此时 autoRange 仍开着，
        那次重算按全量数据（autoVisibleOnly 已被置 False）把视野拉回整条
        曲线范围，救援就白做了。
        """
        pw = self.pw
        try:
            vb = pw.view_box
            # 用户已开启「Y 跟随可见段」：setData 已排队重算，下一帧会自动
            # 适配，"移出视野"只是同步视图的假象，救援反而会静默关掉跟随。
            if vb.state["autoRange"][1]:
                return False
            x0, x1 = vb.viewRange()[0]
            if _visible_in_window(ci.x_data, ci.y_data, x0, x1, vb.viewRange()[1]):
                return False
            pw.auto_y_in_x_range()
            vb.updateAutoRange()  # 排队更新在 offscreen/无 paint 时不可靠（P2）
            vb.disableAutoRange(axis=vb.YAxis)  # D24：先冻结，防粘滞
            vb.setAutoVisible(x=False, y=False)
            return True
        except Exception:
            logger.debug(
                "换算后 Y 轴救援失败: %s",
                getattr(ci, "var_name", "?"),
                exc_info=True,
            )
            return False

    def _on_legend_anchor_clicked(self, url):
        """锚点点击按 scheme 分发（图例快速改色方案 §2.3）

        - color:///（色块）：弹曲线快捷面板（色板 + 绘制方式 + 数据
          点）——anchorClicked 在 release 处理
          器链内发出，QMenu.exec 不得嵌套其中，singleShot(0) 延迟（与
          右键菜单 singleShot 同构）；
        - curve:///（名称）：切换显隐；失效占位仅状态栏提示、不切换
          显隐（§12.1 已拍板，无曲线可切）。

        变量名存放在 URL path 部分：QUrl 会将 host 强制转小写并对非
        ASCII 做 IDNA 编码，故用 toString + unquote 解析（封装在
        parse_legend_anchor，与 legend 拖拽发起端共用）。
        """
        parsed = parse_legend_anchor(url.toString())
        if not parsed:
            return
        action, var_name = parsed
        pw = self.pw
        if action == "color":
            if var_name in pw.curves:
                label = pw.legend_label
                QTimer.singleShot(
                    0, lambda: label._exec_curve_panel(var_name, QCursor.pos())
                )
            return
        if var_name in pw.curves:
            before = self.toggle_curve_visibility_by_name(var_name)
            if before is not None:
                from src.ui.undo_commands import (
                    CurveVisibleCommand,
                    push_undo_command,
                )

                push_undo_command(
                    pw.window(),
                    CurveVisibleCommand(
                        f"切换 {var_name} 显隐", pw, var_name, before, not before
                    ),
                )
        elif var_name in (getattr(pw, "invalid_curves", {}) or {}):
            main_window = pw.window()
            show = getattr(main_window, "_show_status_message", None)
            if callable(show):
                show(f"变量 {var_name} 不在当前数据中（失效占位）")

    def _apply_curve_style(self, var_name: str, show_symbols: bool):
        """单曲线粒度应用样式：细线+symbol 或 粗线无 symbol（含 pen 缓存）。

        每条曲线只按自身的 symbol 开关刷 pen/点标记；pen 与 symbol 均有
        缓存短路（``_cached_pen_key`` / ``_has_symbols``），热路径缩放/滚动
        中无变化的曲线零开销。曲线不存在（刚被删除/替换）时静默跳过。

        选中联动：``var_name`` 在 ``pw._legend_selection`` 内且曲线可见时
        走加粗态（pen key 追加 ``_hl`` 维度 + 临时提 Z）。判定内置于本函数，
        故三个调用点（update_plot_style 热路径 / symbol 策略 / 委托入口）
        自动保持高亮，缩放重刷不会丢。隐藏曲线只 tint 不加粗（显隐正交）。
        """
        pw = self.pw
        ci = pw.curves.get(var_name)
        if ci is None or ci.curve is None:
            return
        try:
            curve = ci.curve
            color = ci.color
            highlighted = ci.visible and var_name in (
                getattr(pw, "_legend_selection", ()) or ()
            )
            hl_suffix = "_hl" if highlighted else ""
            preset = getattr(ci, "line_preset", LINE_PRESET_AUTO)
            width, style = resolve_line_pen(ci, show_symbols, highlighted)

            if show_symbols:
                cache_key = f'thin_{color}_{preset}{hl_suffix}'
                if not hasattr(curve, '_cached_pen_key') or curve._cached_pen_key != cache_key:
                    pen = pg.mkPen(color=color, width=width, style=_PEN_STYLE_MAP[style])
                    curve.setPen(pen)
                    curve._cached_pen_key = cache_key
                    # symbol 尺寸随生效宽度联动（width+2），高亮/预设切换
                    # 改宽时已存在的 symbol 也要跟着缩放，否则埋进粗线
                    if getattr(curve, '_has_symbols', False):
                        curve.setSymbolSize(width + 2)

                if not hasattr(curve, '_has_symbols') or not curve._has_symbols:
                    curve.setSymbol('s')
                    curve.setSymbolSize(width + 2)
                    curve.setSymbolPen(color)
                    curve.setSymbolBrush(color)
                    curve._has_symbols = True
            else:
                cache_key = f'thick_{color}_{preset}{hl_suffix}'
                if not hasattr(curve, '_cached_pen_key') or curve._cached_pen_key != cache_key:
                    pen = pg.mkPen(color=color, width=width, style=_PEN_STYLE_MAP[style])
                    curve.setPen(pen)
                    curve._cached_pen_key = cache_key

                if not hasattr(curve, '_has_symbols') or curve._has_symbols:
                    curve.setSymbol(None)
                    curve._has_symbols = False

            # z 同步：同样进缓存判定，未变化不调 setZValue（避免无谓重绘）。
            # 三层：默认 0 < 钉住预设 PRESET_CURVE_Z < 选中 HIGHLIGHT_CURVE_Z。
            # 钉住预设提 Z 消除"重合段谁盖谁随添加顺序"的不稳定语义。
            target_z = (
                HIGHLIGHT_CURVE_Z if highlighted
                else PRESET_CURVE_Z if preset != LINE_PRESET_AUTO
                else 0
            )
            if getattr(curve, "_cached_hl_z", 0) != target_z:
                curve.setZValue(target_z)
                curve._cached_hl_z = target_z
        except Exception as e:
            logger.error("应用曲线样式时出错: var=%s, %s", var_name, e)

    def refresh_selection_emphasis(self) -> None:
        """选择集 → 曲线加粗投影（第二投影，与 legend tint 并列）。

        全量迭代 + pen 缓存短路：选择变化是离散动作，未变化的曲线零开销，
        不新增逐帧成本。symbol 判定与 update_plot_style 热路径同口径
        （resolve_symbol_show + 当前可见 x 跨度）。

        守卫口径：只查 ``_is_updating_data`` / ``_is_being_destroyed`` /
        控件存活——这三者覆盖"曲线对象正在被销毁重建"的危险窗口。

        **刻意不查 ``_is_loading_new_data``**（评审 r3 A5）：该锁只存在于
        MainWindow（pw 上没有这个属性），且它门控的是"逐帧样式刷新"。
        选择是离散动作，与不查 ``_is_interacting`` 同理（评审 NB-2）；更要紧
        的是**两投影必须同进同退**：legend tint 不受该锁门控，若加粗受门控，
        加载期点击就会出现"图例已染色、曲线不加粗"的脱节，大文件下可持续
        数秒。reload 期间的陈旧选择由 refresh_selection_highlight 的 prune
        + 图例重放兜底，重建后的加粗由 ``_refresh_selection_after_rebuild``
        在锁清之后补刷（BL-2）。
        """
        pw = self.pw
        if (
            getattr(pw, "_is_updating_data", False)
            or getattr(pw, "_is_being_destroyed", False)
        ):
            return
        if not widget_alive(pw):
            return
        view_box = getattr(pw, "view_box", None)
        if view_box is None:
            return
        try:
            x_min, x_max = view_box.viewRange()[0]
            x_width = x_max - x_min
            for var_name, ci in pw.curves.items():
                pw._apply_curve_style(var_name, resolve_symbol_show(ci, x_width))
            safe_qt_op(pw.notify_source_candidate, "曲线样式")
        except Exception as e:
            logger.error("刷新选中曲线加粗时出错: %s", e)

    def _prepare_variables_for_add(self, names, *, check_duplicates: bool):
        """批量添加/替换共用校验与备数据；此阶段绝不修改场景或 curves。"""
        pw = self.pw
        invalid_vars = []
        duplicate_vars = []
        variables_data = []

        for var_name in names:
            try:
                is_valid, _ = pw._validate_plot_data(var_name)
                if not is_valid:
                    invalid_vars.append(var_name)
                    continue

                success, _, x_array, y_array, y_format = pw._prepare_plot_data(var_name)
                if not success:
                    invalid_vars.append(var_name)
                    continue
            except Exception:
                logger.warning("准备变量 %s 失败", var_name, exc_info=True)
                invalid_vars.append(var_name)
                continue

            # 替换会先清空旧曲线，因此目标已有同名变量不是重复跳过项。
            if check_duplicates and var_name in pw.curves:
                duplicate_vars.append(var_name)
                continue

            variables_data.append((var_name, x_array, y_array, y_format))

        return invalid_vars, duplicate_vars, variables_data

    def _format_batch_feedback_message(
        self,
        invalid_vars,
        duplicate_vars,
        *,
        replacement: bool = False,
        success_count: int = 0,
    ) -> str:
        """构造批量添加/替换后的统一反馈文案（同步与异步提交共用）。"""
        if replacement:
            if not (invalid_vars or duplicate_vars):
                return ""
            msg_parts = []
            if success_count:
                msg_parts.append(
                    f"已替换当前子图，成功 {success_count} 个变量，"
                    f"失败 {len(invalid_vars)} 个"
                )
            else:
                msg_parts.append("当前子图未更改")
            if invalid_vars:
                msg_parts.append(
                    f"以下 {len(invalid_vars)} 个变量没有有效数据:\n"
                    + "\n".join(invalid_vars)
                )
            if duplicate_vars:
                msg_parts.append(
                    f"以下 {len(duplicate_vars)} 个变量已跳过:\n"
                    + "\n".join(duplicate_vars)
                )
            return "\n\n".join(msg_parts)
        if not invalid_vars and not duplicate_vars:
            return ""
        msg_parts = []
        if invalid_vars:
            msg_parts.append(
                "以下变量没有有效数据:\n" + "\n".join(invalid_vars)
            )
        if duplicate_vars:
            msg_parts.append(
                "以下变量已在绘图中:\n" + "\n".join(duplicate_vars)
            )
        return "\n\n".join(msg_parts)

    def _show_batch_feedback(
        self,
        invalid_vars,
        duplicate_vars,
        *,
        replacement: bool = False,
        success_count: int = 0,
    ) -> None:
        message = self._format_batch_feedback_message(
            invalid_vars,
            duplicate_vars,
            replacement=replacement,
            success_count=success_count,
        )
        if not message:
            return
        if replacement:
            QMessageBox.information(self.pw, "替换结果", message)
        else:
            QMessageBox.information(self.pw, "提示", message)

    def _finish_prepared_batch(
        self,
        success_vars,
        invalid_vars,
        duplicate_vars,
        *,
        batch: bool = True,
        scene: bool = True,
    ) -> None:
        """分块批量提交收尾：一次 finalize + 汇总播报 + 统一反馈（非替换）。

        与同步 _add_prepared_variables 的收尾动作一致；每块提交时只应用
        曲线并保持 _batch_adding 仅在该同步回调内为 True（保留外层取值）。
        batch 仅决定 _announce_auto_step 的量词：来自多条原始批的请求若实际
        只新增 1 条成功，调用方传 False 使用单条“通道 … 为枚举量 …”文案；
        _show_batch_feedback 的签名/行为不变；非活动页传入 scene=False。
        """
        pw = self.pw
        if success_vars:
            previous_batch = getattr(pw, "_batch_adding", False)
            pw._batch_adding = True
            try:
                self._finalize_batch_add(scene=scene)
            finally:
                pw._batch_adding = previous_batch
        self._announce_auto_step(success_vars, batch=batch)
        self._show_batch_feedback(
            invalid_vars,
            duplicate_vars,
            replacement=False,
            success_count=len(success_vars),
        )

    def _add_prepared_variables(
        self,
        variables_data,
        invalid_vars,
        duplicate_vars,
        *,
        replacement: bool = False,
        defer_feedback: bool = False,
        finalize: bool = True,
    ):
        """提交已备好的数据；普通添加、Shift 替换与异步提交共用同一绘制路径。

        variables_data 元素可为旧式 4 元组 (var_name, x_array, y_array, y_format)
        或 PreparedVariableData（异步提交：直接使用其 x/y/draw_mode，不重跑
        decide_initial_draw_mode）。defer_feedback=True 供 256 MB 预算分块提交
        由协调器在最后统一弹一次汇总框；finalize=False 时由协调器在所有块应用
        完成后调用 _finish_prepared_batch 统一收尾。
        """
        pw = self.pw
        success_vars = []
        previous_batch = getattr(pw, "_batch_adding", False)
        pw._batch_adding = True
        try:
            if variables_data:
                # 分组数据源的时间轴保 float64（float32 会抹平毫秒级采样，
                # 见 plot_data_manager.plot_variable 同处说明）
                loader = getattr(getattr(pw, "plot_context", None), "loader", None)
                grouped_x = is_grouped_loader(loader)
                for entry in variables_data:
                    if isinstance(entry, tuple):
                        var_name, x_array, y_array, y_format = entry
                        initial_mode = None
                    else:
                        # PreparedVariableData：提交路径不重跑 loader/准备/draw_mode
                        var_name = entry.var_name
                        x_array = entry.x_array
                        y_array = entry.y_array
                        y_format = entry.y_format
                        initial_mode = entry.draw_mode
                    x_dtype = (
                        np.float64
                        if (grouped_x or getattr(x_array, "dtype", None) == np.float64)
                        else np.float32
                    )
                    original_index = np.ascontiguousarray(x_array, dtype=x_dtype)
                    x_values = pw.offset + pw.factor * original_index
                    y_contiguous = np.ascontiguousarray(y_array)

                    # 占位复活：批量拖入的同名变量先查占位取色/可见性偏好
                    revive_ref = self._data_manager._consume_invalid_ref(var_name)
                    revive_color = revive_ref.color if revive_ref is not None else None
                    # 颜色分配（统一方法）
                    color = self._assign_curve_color(revive_color)
                    logger.debug(
                        "[COLOR] 批量添加颜色分配: var=%s, color=%s, revived=%s",
                        var_name, color, revive_ref is not None,
                    )

                    revive_style = CurveStyle.from_invalid_ref(revive_ref)
                    initial_visible = revive_style.visible
                    # 编辑器强化轮 D3/D6：复活带回显示名/换算，投影收口构造点
                    y_plot = project_y(
                        y_contiguous, revive_style.factor, revive_style.offset, y_format or ''
                    )
                    pen = pg.mkPen(color=color, width=DEFAULT_LINE_WIDTH)
                    # 枚举通道自动阶梯（legacy 元组按元数据现算；Prepared 用其值）
                    if initial_mode is None:
                        initial_mode = self._data_manager.decide_initial_draw_mode(
                            pw, var_name, y_format or ''
                        )
                    # 默认 connect='auto'：全有限数据走 'all'+skipFiniteCheck
                    # 快速路径；含 NaN（ragged CSV 尾部补 NaN）自动断线，
                    # 避免 NaN 坐标进入 Qt 光栅化产生横线伪影。
                    curve = pw.plot_item.plot(
                        x_values, y_plot, pen=pen, name=var_name,
                        stepMode=step_mode_for(initial_mode),
                    )

                    pw.curves[var_name] = CurveInfo(
                        var_name=var_name,
                        curve=curve,
                        x_data=x_values,
                        y_data=y_plot,
                        y_raw=y_contiguous,
                        display_name=revive_style.display_name,
                        factor=revive_style.factor,
                        offset=revive_style.offset,
                        original_index=original_index,
                        color=color,
                        y_format=y_format or '',
                        visible=initial_visible,
                        draw_mode=initial_mode,
                        symbol_policy=revive_style.symbol_policy,
                        line_preset=revive_style.line_preset,
                    )
                    if revive_ref is not None and (
                        revive_style.line_preset != LINE_PRESET_AUTO
                        or revive_style.symbol_policy != SYMBOL_POLICY_AUTO
                    ):
                        apply_style = getattr(pw, "_apply_curve_style", None)
                        if callable(apply_style):
                            try:
                                _xr = pw.view_box.viewRange()[0]
                                _xw = float(_xr[1] - _xr[0])
                            except Exception:
                                _xw = 0.0
                            apply_style(
                                var_name,
                                resolve_symbol_show(pw.curves[var_name], _xw),
                            )
                    if not initial_visible and curve is not None:
                        try:
                            if curve.scene() is not None:
                                curve.setVisible(False)
                        except Exception:
                            logger.debug("复活曲线可见性恢复失败: %s", var_name, exc_info=True)

                    success_vars.append(var_name)

            if success_vars and finalize:
                self._finalize_batch_add()
        finally:
            # try/finally 保证异常路径也恢复外层 flag（对齐 cursor_sync_manager
            # 批量重建路径）：否则 flag 残留 True 会使后续单曲线添加/
            # 显隐切换静默跳过 header/vline/密度等全部刷新，或冲掉外层批量态。
            pw._batch_adding = previous_batch

        if finalize:
            # 批量拖入：枚举自动阶梯汇总播报（单条，不逐条刷屏；
            # 只统计本次新建曲线，已在图上的重复项不计入）
            self._announce_auto_step(success_vars, batch=True)
            if not defer_feedback:
                self._show_batch_feedback(
                    invalid_vars,
                    duplicate_vars,
                    replacement=replacement,
                    success_count=len(success_vars),
                )
        return success_vars

    def add_variables_to_plot(self, var_names: list[str]):
        """批量添加变量到当前绘图区（统一版）"""
        names = [
            name.strip()
            for name in (var_names or [])
            if isinstance(name, str) and name.strip()
        ]
        if not names:
            return

        if len(names) > 1:
            invalid_vars, duplicate_vars, variables_data = self._prepare_variables_for_add(
                names, check_duplicates=True
            )
            self._add_prepared_variables(variables_data, invalid_vars, duplicate_vars)
        else:
            self.pw.plot_variable(names[0])

    def _snapshot_plot_replacement(self) -> dict[str, Any]:
        """保存 Shift 替换前的本地资产；不是通用撤销栈。"""
        pw = self.pw
        scene = pw.plot_item.scene() if pw.plot_item is not None else None
        return {
            "curves": dict(pw.curves),
            "invalid": dict(getattr(pw, "invalid_curves", {}) or {}),
            "view_state": deepcopy(pw.view_box.state),
            "color_index": pw.current_color_index,
            "legend_selection": set(
                getattr(pw, "_legend_selection", set()) or set()
            ),
            "legend_sel_anchor": getattr(pw, "_legend_sel_anchor", None),
            # plot_item.plot 若在写入 curves 前抛错，可能留下孤儿场景项。
            "scene_plot_items": (
                {item for item in scene.items() if isinstance(item, pg.PlotDataItem)}
                if scene is not None else set()
            ),
        }

    def _restore_plot_replacement(self, state: dict[str, Any]) -> bool:
        """恢复替换前曲线/占位/视野；返回核心资产是否完整恢复。"""
        pw = self.pw
        old_curves: dict[str, CurveInfo] = state["curves"]
        try:
            scene = pw.plot_item.scene() if pw.plot_item is not None else None
            if scene is not None:
                for item in list(scene.items()):
                    if (
                        isinstance(item, pg.PlotDataItem)
                        and item not in state["scene_plot_items"]
                    ):
                        if item in pw.plot_item.items:
                            pw.plot_item.removeItem(item)
                        else:
                            scene.removeItem(item)
                            item.setParentItem(None)
            for ci in list(pw.curves.values()):
                curve = ci.curve
                if curve is not None and curve.scene() is not None:
                    pw.plot_item.removeItem(curve)

            # 保留字典对象本身，避免持有旧引用的订阅者看到替换后的新容器。
            pw.curves.clear()
            pw.curves.update(old_curves)
            pw.invalid_curves.clear()
            pw.invalid_curves.update(state["invalid"])
            pw.current_color_index = state["color_index"]
            # 清空占位会清掉图例选择；先恢复真相源，再由下方刷新重放高亮。
            selection = getattr(pw, "_legend_selection", None)
            if selection is not None:
                selection.clear()
                selection.update(state["legend_selection"])
            pw._legend_sel_anchor = state["legend_sel_anchor"]

            for ci in old_curves.values():
                curve = ci.curve
                if curve is None:
                    continue
                curve.setData(
                    ci.x_data, ci.y_data, stepMode=step_mode_for(ci.draw_mode)
                )
                if curve.scene() is None:
                    if curve in pw.plot_item.items:
                        pw.plot_item.removeItem(curve)
                    curve.setParentItem(pw.plot_item.vb.childGroup)
                    pw.plot_item.addItem(curve)
                curve.setVisible(ci.visible)
        except Exception:
            logger.exception("Shift 替换失败后恢复旧曲线资产失败")
            return False

        # 核心资产已恢复；刷新失败只记录，不再把异常抛回 dropEvent。
        refresh_ok = True
        try:
            pw.view_box.setState(state["view_state"])
            x_width = pw.view_box.viewRange()[0][1] - pw.view_box.viewRange()[0][0]
            for name, ci in old_curves.items():
                pw._apply_curve_style(name, resolve_symbol_show(ci, x_width))
            self._update_header_for_curves()
            self._update_axes_for_multi_curve(allow_y_expand=False)
            pw._cursor_manager._update_vline_bounds_from_data()
            pw._axis_manager._recalc_max_point_density()
        except Exception:
            refresh_ok = False
            logger.exception("Shift 替换失败后恢复旧图刷新未完成")

        # 上面的轴/游标刷新可能改动视野；即使刷新中断也独立兜底还原视野。
        view_restored = True
        try:
            pw.view_box.setState(state["view_state"])
            if pw.vline.isVisible():
                pw.update_cursor_label()
        except Exception:
            view_restored = False
            logger.exception("Shift 替换失败后恢复旧图视野未完成")
        return refresh_ok and view_restored

    def replace_variables_in_plot(self, var_names: list[str]) -> bool:
        """Shift 拖入：先校验并备好至少一条曲线，再替换当前子图。

        有效项（包括与旧曲线同名项）按拖入顺序绘制；无效项跳过并汇总反馈。
        空载荷或全部失败时不清空、不重置坐标，也不发出成功播报。清空或提交
        异常时恢复替换前资产并返回 False，不把半成品当作成功替换。
        """
        from src.ui.undo_commands import clear_undo_stack

        # Shift 替换自带快照回滚，但栈里的旧命令仍引用被替换掉的曲线：
        # 不清栈则撤销会把旧曲线搬回来（需求 §2.2 / FR8）
        clear_undo_stack(self.pw.window(), "Shift 拖入替换")
        names = list(dict.fromkeys(
            name.strip()
            for name in (var_names or [])
            if isinstance(name, str) and name.strip()
        ))
        if not names:
            QMessageBox.information(
                self.pw, "替换结果", "拖入载荷为空，当前子图未更改。"
            )
            return False

        invalid_vars, _, variables_data = self._prepare_variables_for_add(
            names, check_duplicates=False
        )
        if not variables_data:
            self._add_prepared_variables([], invalid_vars, [], replacement=True)
            return False

        state = self._snapshot_plot_replacement()
        try:
            self.pw.clear_plot_item(clear_invalid=True, strict=True)
            self._add_prepared_variables(
                variables_data, invalid_vars, [], replacement=True
            )
        except Exception:
            logger.exception("Shift 替换当前子图失败")
            restored = self._restore_plot_replacement(state)
            self.pw.curves_changed.emit()
            QMessageBox.information(
                self.pw,
                "替换失败",
                "替换失败：当前子图未完成替换，"
                + (
                    "已恢复替换前的曲线、占位和视野。"
                    if restored
                    else "旧曲线已尝试恢复，但部分曲线、占位或视野状态未完成，"
                         "请重新加载数据。"
                ),
            )
            return False
        return list(self.pw.curves) == [item[0] for item in variables_data]

    def _resolve_curve_arrays(self, var_name: str, x_values, y_values, y_format: str | None,
                              original_index, *, x_dtype
                              ) -> tuple[bool, np.ndarray | None, np.ndarray | None,
                                         str | None, np.ndarray | None, str]:
        """备好曲线的 x/y 数组与 original_index。

        返回 ``(ok, x_values, y_values, y_format, original_index, error_msg)``。
        **本方法内严禁弹 QMessageBox**：弹框会开嵌套事件循环，占位可能在半态
        下丢失。备数据失败只返回 ``(False, None, None, y_format,
        original_index, error_msg)``，由 ``add_variable_to_plot`` 先归还
        ``revive_ref`` 占位，再按 ``quiet`` 记日志或弹框。
        """
        pw = self.pw
        if x_values is None or y_values is None:
            success, error_msg, x_array, y_array, y_format = pw._prepare_plot_data(var_name)
            if not success:
                # 备数据失败：本方法内不弹框（弹框开嵌套事件循环，占位可能
                # 丢失半态），只把 error_msg 带回 add_variable_to_plot
                return False, None, None, y_format, original_index, error_msg
            original_index = np.ascontiguousarray(x_array, dtype=x_dtype)
            x_values = pw.offset + pw.factor * original_index
            y_values = np.ascontiguousarray(y_array)
        else:
            # 外部传入的 x_values 已含 factor/offset；内部异步提交可显式
            # 传入 prepared.x_array 作为 original_index（避免反算精度差），
            # 其余调用方保持原反算口径不变。
            if original_index is not None:
                original_index = np.ascontiguousarray(original_index, dtype=x_dtype)
            else:
                original_index = unproject_x_array(
                    x_values, pw.factor, pw.offset, dtype=x_dtype
                )

        return True, x_values, y_values, y_format, original_index, ""

    def _create_and_register_curve(self, var_name: str, *, x_values, y_values,
                                   y_format: str | None, original_index, color: str,
                                   revive_ref, initial_mode: str | None) -> np.ndarray:
        """建曲线并登记 CurveInfo，返回投影后的 ``y_plot``。

        复活样式（显示名/换算/预设/可见性）在这里一次带回；
        ``y_format`` 允许为 None，3 处 ``y_format or ''`` 原样保留。
        """
        pw = self.pw
        revive_style = CurveStyle.from_invalid_ref(revive_ref)
        initial_visible = revive_style.visible
        # 编辑器强化轮 D3/D6：复活带回显示名/换算，投影收口构造点
        y_plot = project_y(
            y_values, revive_style.factor, revive_style.offset, y_format or ''
        )
        pen = pg.mkPen(color=color, width=DEFAULT_LINE_WIDTH)
        # 枚举通道自动阶梯（O(1) 元数据查表，CSV/Excel 恒 'auto'）；
        # PreparedVariableData 提交路径直接复用准备阶段的 draw_mode。
        if initial_mode is None:
            initial_mode = self._data_manager.decide_initial_draw_mode(
                pw, var_name, y_format or ''
            )
        # 默认 connect='auto'：全有限数据走 'all'+skipFiniteCheck 快速路径；
        # 含 NaN（ragged CSV 尾部补 NaN）自动断线，避免 NaN 坐标进入 Qt
        # 光栅化产生横线伪影。
        curve = pw.plot_item.plot(
            x_values, y_plot,
            pen=pen,
            name=var_name,
            stepMode=step_mode_for(initial_mode),
        )

        pw.curves[var_name] = CurveInfo(
            var_name=var_name,
            curve=curve,
            x_data=x_values,
            y_data=y_plot,
            y_raw=y_values,
            display_name=revive_style.display_name,
            factor=revive_style.factor,
            offset=revive_style.offset,
            original_index=original_index,
            color=color,
            y_format=y_format or '',
            visible=initial_visible,
            draw_mode=initial_mode,
            symbol_policy=revive_style.symbol_policy,
            line_preset=revive_style.line_preset,
        )
        if revive_ref is not None and (
            revive_style.line_preset != LINE_PRESET_AUTO
            or revive_style.symbol_policy != SYMBOL_POLICY_AUTO
        ):
            apply_style = getattr(pw, "_apply_curve_style", None)
            if callable(apply_style):
                try:
                    _xr = pw.view_box.viewRange()[0]
                    _xw = float(_xr[1] - _xr[0])
                except Exception:
                    _xw = 0.0
                apply_style(
                    var_name,
                    resolve_symbol_show(pw.curves[var_name], _xw),
                )
        if not initial_visible and curve is not None:
            try:
                if curve.scene() is not None:
                    curve.setVisible(False)
            except Exception:
                logger.debug("复活曲线可见性恢复失败: %s", var_name, exc_info=True)
        logger.debug(
            "[ADD_VAR] CurveInfo 已创建: var_name=%s, x_shape=%s, y_shape=%s, color=%s, revived=%s",
            var_name,
            x_values.shape if x_values is not None else None,
            y_values.shape if y_values is not None else None,
            color,
            revive_ref is not None,
        )
        return y_plot

    def _update_y_range_after_add(self, x_values: np.ndarray, y_plot: np.ndarray) -> None:
        """单曲线添加后的 header 刷新与 Y 轴视野处理（仅非 batch 调用）。

        ``_update_header_for_curves()`` 在 ``with y_guard:`` 之前；
        ``with y_guard:`` 上下文完整保留在本方法内，不跨 with 边界。
        """
        pw = self.pw
        self._update_header_for_curves()
        # P1-N：多曲线上添加不得静默关掉用户的 Ctrl+Y 跟随。首条
        # 曲线（图内没有别的曲线）时 autoRange 标志多半还是建图
        # 默认的「开」而非用户意图，无条件保留会让首绘后 Y 轴
        # 滞留 autoRange（X 缩放联动拉 Y 视野），故不加守卫。
        # 但用户**显式**按过 Ctrl+Y 时（set_y_autorange 打了标记），
        # 那就是用户意图而非建图默认，必须保住跟随。
        y_guard = (
            y_autorange_preserved(pw.view_box)
            if len(pw.curves) > 1 or y_follow_explicit(pw.view_box)
            else contextlib.nullcontext()
        )
        with y_guard:
            # 先捕获用户当前 Y 视野：下方全量 _set_safe_y_range 会无条件
            # setYRange 覆盖视野，之后再读 viewRange 只会拿到被污染的
            # 全量范围，使 has_other_curves 并集退化成全量数据范围
            pre_view_y = tuple(pw.view_box.viewRange()[1])
            y_arrays = pw._collect_visible_curve_arrays('y_data')
            if y_arrays:
                combined_y = np.concatenate(y_arrays)
                if combined_y.size:
                    all_data_min_y = np.nanmin(combined_y)
                    all_data_max_y = np.nanmax(combined_y)
                    pw._set_safe_y_range(all_data_min_y, all_data_max_y, set_limits=True)

            # F4（D15）：视图扩张/单点兜底同样按投影后的 y_plot 计算
            special_limits = pw.handle_single_point_limits(x_values, y_plot)
            if special_limits:
                min_x, max_x, min_y, max_y = special_limits
                has_other_curves = len(pw.curves) > 1

                if not has_other_curves:
                    pw._set_safe_y_range(min_y, max_y, set_limits=False)
                else:
                    self._apply_y_view_expand_only(pre_view_y, (min_y, max_y))
            else:
                # v5.x 修复问题 B：用 viewRange 与新数据范围的交集，而非旧 viewRange
                x_min, x_max = self._get_x_window_intersected(x_values)
                # 交集为空、窗口内无采样点、或窗口内 y 全无效时，
                # _get_y_range_in_x_window 会回退到新曲线全量范围；
                # 窗口内看不到这些数据，不应以其全量范围扩张视野
                window_mask = (x_values >= x_min) & (x_values <= x_max)
                window_has_data = x_min <= x_max and bool(
                    np.any(np.isfinite(y_plot[window_mask]))
                    if window_mask.any() else False
                )

                new_min_y, new_max_y = pw._get_y_range_in_x_window(x_values, y_plot, x_min, x_max)
                has_other_curves = len(pw.curves) > 1

                if not has_other_curves:
                    pw._set_safe_y_range(new_min_y, new_max_y, set_limits=False)
                else:
                    self._apply_y_view_expand_only(
                        pre_view_y,
                        (new_min_y, new_max_y) if window_has_data else None,
                    )

    def _sync_after_single_curve_add(self, var_name: str, x_values: np.ndarray, *,
                                     announce_step: bool, quiet: bool) -> None:
        """单曲线添加后的 vline bounds / cursor / 密度 / minXRange 同步（仅非 batch）。"""
        pw = self.pw
        x_arrays = pw._collect_visible_curve_arrays('x_data')
        if x_arrays:
            combined_x = np.concatenate(x_arrays)
            min_x, max_x = np.nanmin(combined_x), np.nanmax(combined_x)
        else:
            min_x, max_x = np.min(x_values), np.max(x_values)
        pw._set_vline_bounds([min_x, max_x])

        pw._update_cursor_after_plot(min_x, max_x)

        if pw.vline.isVisible():
            pw.update_cursor_label()

        pw._recalc_max_point_density()
        main_window = pw.window()
        if main_window is not None and hasattr(main_window, 'cursor_sync_manager'):
            main_window.cursor_sync_manager._sync_min_xrange()

        # 枚举通道自动阶梯播报（交互入口；quiet/批量/重建路径静默）
        if announce_step and not quiet:
            self._announce_auto_step([var_name])


    def add_variable_to_plot(self, var_name: str, x_values: np.ndarray = None, y_values: np.ndarray = None,
                             y_format: str = None, skip_existence_check: bool = False,
                             show_duplicate_warning: bool = True, preferred_color: str | None = None,
                             quiet: bool = False, announce_step: bool = True,
                             initial_mode: str | None = None,
                             original_index: np.ndarray | None = None) -> bool:
        """添加变量到曲线绘图（统一版：无模式切换，始终写入 curves 字典）

        ``quiet=True`` 供 reload/模板套用等程序化批量路径使用：失败不弹
        模态框（调用方负责降级为占位并汇总播报），只落日志。
        ``announce_step=False`` 供程序化重建（_recreate_curve）抑制
        枚举自动阶梯的状态栏播报。
        """
        pw = self.pw
        logger.debug(
            "[ADD_VAR] add_variable_to_plot 入口: var_name=%s, 当前 curves 数量=%d, "
            "preferred_color=%s, skip_existence_check=%s",
            var_name, len(pw.curves), preferred_color, skip_existence_check,
        )
        revive_ref = None
        try:
            # 占位复活：变量在 invalid_curves 中时取其颜色作 preferred_color、
            # 恢复其可见性偏好，并从占位侧原子移除（用户手动添加同名变量 = 显式复活）
            revive_ref = self._data_manager._consume_invalid_ref(var_name)
            if revive_ref is not None and preferred_color is None:
                preferred_color = revive_ref.color

            loader = getattr(getattr(pw, "plot_context", None), "loader", None)
            x_dtype = (
                np.float64
                if (
                    is_grouped_loader(loader)
                    or getattr(loader, "datalength", 0) > (1 << 24)
                )
                else np.float32
            )
            ok, x_values, y_values, y_format, original_index, error_msg = (
                self._resolve_curve_arrays(
                    var_name, x_values, y_values, y_format, original_index,
                    x_dtype=x_dtype,
                )
            )
            if not ok:
                # 复活失败（数据仍不可用）：先归还占位，再弹框 —— 弹框会开
                # 嵌套事件循环，占位不能在半态下丢失
                if revive_ref is not None:
                    pw.invalid_curves[var_name] = revive_ref
                if quiet:
                    logger.warning(
                        "[ADD_VAR] 备数据失败（quiet）: %s — %s", var_name, error_msg
                    )
                else:
                    QMessageBox.warning(pw, "错误", error_msg)
                return False

            # 统一重复检测：始终检查 curves 字典
            if not skip_existence_check and var_name in pw.curves:
                # 复活失败（重复）：把占位还回去
                if revive_ref is not None:
                    pw.invalid_curves[var_name] = revive_ref
                if show_duplicate_warning and not quiet:
                    QMessageBox.information(pw, "提示", f"变量 {var_name} 已在绘图中")
                return False

            # 颜色分配（统一方法，含 preferred_color 场景）
            color = self._assign_curve_color(preferred_color)
            logger.debug(
                "[COLOR] 颜色分配: var=%s, preferred=%s, assigned=%s, next_index=%d",
                var_name, preferred_color, color, self.pw.current_color_index,
            )

            y_plot = self._create_and_register_curve(
                var_name,
                x_values=x_values,
                y_values=y_values,
                y_format=y_format,
                original_index=original_index,
                color=color,
                revive_ref=revive_ref,
                initial_mode=initial_mode,
            )

            batch_adding = getattr(pw, '_batch_adding', False)
            # batch 模式下 header/legend 由调用方在批量循环后统一刷新，
            # 避免逐曲线重拼 legend 的 O(N²) 开销
            if not batch_adding:
                self._update_y_range_after_add(x_values, y_plot)
                self._sync_after_single_curve_add(
                    var_name, x_values, announce_step=announce_step, quiet=quiet
                )


            return True

        except Exception as e:
            # 复活失败（异常）：把占位还回去，避免资产丢失（未成功进 curves 才还）
            if revive_ref is not None and var_name not in pw.curves:
                pw.invalid_curves[var_name] = revive_ref
            if quiet:
                logger.error(
                    "[ADD_VAR] 添加变量异常（quiet）: %s — %s", var_name, e,
                    exc_info=True,
                )
            else:
                QMessageBox.critical(pw, "绘图错误", f"添加变量时发生错误: {str(e)}")
            return False
