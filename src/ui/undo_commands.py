"""撤销 / 重做命令与回放器。

命令负责「改回去」，栈（``src/core/undo_stack.py``）只管顺序；两者都不碰
UI 状态栏播报——播报出口在主窗口（需求 v0.7 §5.5）。

三条硬约束：

- **回放期抑制**：整段回放包在 :func:`undo_replay_guard` 里，期间所有
  push 入口直接 return。回放全在主线程，故用模块级计数判定，不看线程。
- **弱引用目标**：命令只弱引用它作用的页 / 子图；目标失效则整条命令作废，
  不得让已 dispose 的页被栈强引用住。
- **不复制 numpy**：资产快照只存引用（``dict`` 浅拷贝 + ``CurveInfo`` 引用）。
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
)

from src.core.config import safe_qt_op, widget_alive
from src.core.undo_stack import in_undo_replay, undo_replay_guard

#: 回放守卫住在 ``src/core/undo_stack.py``（栈在执行命令时用它包住整段回放，
#: 期间所有 push 入口一律 return）；此处转出以保持 UI 侧单一入口。
__all__ = [
    "CommandBase",
    "CurveAddCommand",
    "CurveColorResetCommand",
    "CurveDisplayCommand",
    "CurveOrderCommand",
    "CurveRemoveCommand",
    "CurveStyleCommand",
    "CurveVisibleBatchCommand",
    "CurveVisibleCommand",
    "InvalidRemoveCommand",
    "InvalidReplaceCommand",
    "PageArrangeCommand",
    "PageLayoutState",
    "PageRenameCommand",
    "PageReorderCommand",
    "PageVisibilityCommand",
    "PlotAssets",
    "clear_undo_stack",
    "focus_in_text_editor",
    "in_undo_replay",
    "push_asset_command",
    "push_undo_command",
    "push_visibility_command",
    "restore_page_layout",
    "restore_plot_assets",
    "snapshot_page_layout",
    "snapshot_plot_assets",
    "style_state",
    "undo_replay_guard",
]


def focus_in_text_editor() -> bool:
    """当前焦点是否落在文本编辑控件上（撤销 / 重做快捷键的让位判据）。

    离屏 probe 实测 QLineEdit / QSpinBox / QTextEdit 聚焦时，
    ApplicationShortcut 的 Ctrl+Z 不触发——控件走自己的 StandardKey.Undo。
    但离屏结论不等于真机结论，且 probe 没覆盖可编辑 QComboBox、
    QPlainTextEdit 与表格内嵌编辑器，故 handler 里再兜一层白名单早退。
    """
    widget = QApplication.focusWidget()
    if widget is None:
        return False
    if isinstance(widget, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
        return True
    if isinstance(widget, QComboBox) and widget.isEditable():
        return True
    return False


class CommandBase:
    """命令基类：弱引用持有目标页 / 子图，任一目标失效则整条命令作废。

    ``targets_alive()`` 由栈在执行前判定：目标没了（页被关、子图被销毁）
    就不该回放这条命令——回放会摸到死控件。
    """

    def __init__(self, label: str, *, pages=None, widgets=None) -> None:
        self.label = label
        self._page_refs = [weakref.ref(page) for page in (pages or ())]
        self._widget_refs = [weakref.ref(widget) for widget in (widgets or ())]

    def targets_alive(self) -> bool:
        """目标是否全部存活。"""
        for ref in self._page_refs:
            if ref() is None:
                return False
        for ref in self._widget_refs:
            widget = ref()
            if widget is None or not widget_alive(widget):
                return False
        return True

    def undo(self) -> bool:  # pragma: no cover - 基类不实现
        raise NotImplementedError

    def redo(self) -> bool:  # pragma: no cover - 基类不实现
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 资产快照：增 / 删 / 行序改的都是同一批资产，故共用一套快照与恢复链
# ---------------------------------------------------------------------------


@dataclass
class PlotAssets:
    """子图「命令相关资产」的快照（浅拷贝 + 引用，不复制 numpy）。

    ``curves`` 的键序即行序；``invalid`` 是失效占位。``color_index`` 是
    取色游标，删空子图时会被归零，撤销要还原。``legend_selection`` 与
    ``legend_sel_anchor`` 是图例选中态，``table_selection`` 是编辑器表格
    选中名，``x_axis_locked`` 是 X 轴锁态（删空子图会自动解锁）。
    """

    curves: dict = field(default_factory=dict)
    invalid: dict = field(default_factory=dict)
    color_index: int = 0
    legend_selection: set = field(default_factory=set)
    legend_sel_anchor: object = None
    x_axis_locked: bool = False
    table_selection: list = field(default_factory=list)


def _editors_for(pw) -> list:
    """作用在该子图上的编辑器实例（可能多个：编辑器是非模态独立窗口）。"""
    from src.ui.plot_variable_editor import open_editors

    return [editor for editor in open_editors() if editor.plot_widget is pw]


def snapshot_plot_assets(pw) -> PlotAssets:
    """抓取子图当前的资产状态。"""
    table_selection: list[str] = []
    for editor in _editors_for(pw):
        try:
            table_selection = sorted(editor._selected_var_names())
        except (AttributeError, RuntimeError):
            table_selection = []
        break
    main_window = pw.window()
    return PlotAssets(
        curves=dict(pw.curves),
        invalid=dict(getattr(pw, "invalid_curves", {}) or {}),
        color_index=int(getattr(pw, "current_color_index", 0) or 0),
        legend_selection=set(getattr(pw, "_legend_selection", set()) or set()),
        legend_sel_anchor=getattr(pw, "_legend_sel_anchor", None),
        x_axis_locked=bool(getattr(main_window, "_x_axis_locked", False)),
        table_selection=table_selection,
    )


def _view_x_width(pw) -> float:
    """当前视野的 X 跨度（symbol 判定用）。"""
    try:
        rng = pw.view_box.viewRange()[0]
        return float(rng[1]) - float(rng[0])
    except (AttributeError, RuntimeError, TypeError, IndexError):
        return 0.0


def _sync_min_xrange(pw) -> None:
    main_window = pw.window()
    sync = getattr(getattr(main_window, "cursor_sync_manager", None), "_sync_min_xrange", None)
    if callable(sync):
        sync()


def _refresh_mark_stats(pw) -> None:
    main_window = pw.window()
    request = getattr(getattr(main_window, "layout_manager", None), "request_mark_stats_refresh", None)
    if callable(request):
        request(immediate=True)


def _is_current_page(pw) -> bool:
    """子图是否在当前页（隐藏页只写状态，场景留到切页补建）。"""
    main_window = pw.window()
    page = getattr(pw, "page", None)
    current = getattr(main_window, "current_page", None)
    if page is None or current is None:
        return True
    return page is current


def _refit_y_if_view_blind(pw) -> None:
    """回放后兜底：Y 视野与全量可见数据毫无交集时按数据重新贴合。

    撤销 / 重做按 FR3 不还原 Y 视野，但回放前后的数据范围可能量级错位
    （删空后 limits 被重置成 (0, 1)、换算撤销后投影变回原始量纲）。此时
    「还原用户视野」物理上做不到，pyqtgraph 会按新 limits 把请求压宽并
    平移贴边，恢复出来的曲线完全不可见。

    只在视野与可见数据**毫无交集**时贴合数据；相交（哪怕只重叠一部分）
    一律不动 —— 恢复的曲线落在视野外属预期（需求 B8）。Y autoRange 开着
    时跳过：跟随会自行适配，setYRange 反而会静默关掉它。
    """
    try:
        vb = pw.view_box
        if vb.state["autoRange"][1]:
            return
        y_arrays = pw._collect_visible_curve_arrays("y_data")
        if not y_arrays:
            return
        combined = np.concatenate(y_arrays)
        finite = combined[np.isfinite(combined)]
        if finite.size == 0:
            return
        dmin = float(np.min(finite))
        dmax = float(np.max(finite))
        y0, y1 = (float(v) for v in vb.viewRange()[1])
        if y1 < dmin or y0 > dmax:
            pw._set_safe_y_range(dmin, dmax, set_limits=False)
    except Exception:
        return


def restore_plot_assets(pw, assets: PlotAssets) -> bool:
    """把子图资产恢复成快照状态，并跑完刷新链。

    结构类命令的恢复入口：曲线 / 占位字典、色索引、图例选中、X 轴锁态
    一并还原；Y 视野不还原（需求 FR3），只重算 limits。

    Returns:
        True 表示恢复完成；False 表示刷新链中断（现场可能部分变更，
        按需求 FR1 的结构类分级处理：不入栈 + 播报）。
    """
    from src.core.data_types import resolve_symbol_show, step_mode_for

    try:
        # 快照里没有的曲线：连同场景项一起清掉
        for name, ci in list(pw.curves.items()):
            if name in assets.curves:
                continue
            curve = ci.curve
            if curve is not None and curve.scene() is not None:
                pw.plot_item.removeItem(curve)
        # 保留的曲线先摘出场景，随后按快照顺序统一重新入场景
        for ci in list(pw.curves.values()):
            curve = ci.curve
            if curve is not None and curve.scene() is not None:
                pw.plot_item.removeItem(curve)
        # 用快照覆盖两个字典（保留字典对象本身：持有旧引用的订阅者不能失效）
        pw.curves.clear()
        pw.curves.update(assets.curves)
        invalid = getattr(pw, "invalid_curves", None)
        if invalid is not None:
            invalid.clear()
            invalid.update(assets.invalid)
        pw.current_color_index = assets.color_index
        selection = getattr(pw, "_legend_selection", None)
        if selection is not None:
            selection.clear()
            selection.update(assets.legend_selection)
        pw._legend_sel_anchor = assets.legend_sel_anchor
        # 逐条重新入场景
        for ci in assets.curves.values():
            curve = ci.curve
            if curve is None:
                continue
            if getattr(ci, "x_data", None) is not None:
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
        return False

    # 刷新链：样式重放 → 图例 / 轴 / vline / 密度 / 最小 X 范围
    try:
        x_width = _view_x_width(pw)
        for name, ci in assets.curves.items():
            pw._apply_curve_style(name, resolve_symbol_show(ci, x_width))
        if not assets.curves:
            # 子图被清空（撤销「新增」的最后一条）：与删除链同口径重置
            # limits 与 vline bounds，否则 Y 视野残留上一条曲线的范围
            pw._reset_plot_limits()
            pw._update_vline_bounds_from_data()
        previous_batch = getattr(pw, "_batch_adding", False)
        pw._batch_adding = True
        try:
            pw._finalize_batch_add(
                scene=_is_current_page(pw),
                allow_y_expand=False,
            )
        finally:
            pw._batch_adding = previous_batch
    except Exception:
        return False

    pw.curves_changed.emit()
    notify = getattr(pw, "notify_source_candidate", None)
    if callable(notify):
        safe_qt_op(notify, "曲线")
    _refresh_mark_stats(pw)
    _restore_table_selection(pw, assets.table_selection)
    _restore_x_axis_lock(pw, assets.x_axis_locked)
    _refit_y_if_view_blind(pw)
    return True


def _restore_table_selection(pw, names) -> None:
    """恢复编辑器表格的选中行（表格重建后选中会丢）。"""
    wanted = set(names or ())
    for editor in _editors_for(pw):
        try:
            editor.load_current_curves()
            editor._reselect_rows_by_names(wanted)
        except (AttributeError, RuntimeError):
            continue


def _restore_x_axis_lock(pw, locked: bool) -> None:
    """还原 X 轴锁态（删空子图会自动解锁，撤销要还原）。"""
    main_window = pw.window()
    setter = getattr(main_window, "set_x_axis_locked", None)
    if not callable(setter):
        return
    if bool(getattr(main_window, "_x_axis_locked", False)) == bool(locked):
        return
    setter(bool(locked))


# ---------------------------------------------------------------------------
# 命令类
# ---------------------------------------------------------------------------


class _AssetCommand(CommandBase):
    """以「子图资产快照」为 before/after 的命令（增 / 删 / 行序 / 占位替换）。

    这几类动作改的都是同一批资产（曲线字典及其键序、占位、色索引、图例
    选中、X 轴锁态、表格选中），故共用同一套快照与同一套恢复链。
    """

    def __init__(self, label: str, before: PlotAssets, after: PlotAssets, pw) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._before = before
        self._after = after

    @property
    def pw(self):
        return self._pw_ref()

    def undo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return restore_plot_assets(pw, self._before)

    def redo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return restore_plot_assets(pw, self._after)


class CurveAddCommand(_AssetCommand):
    """新增曲线（撤销＝把曲线撤掉，重做＝放回来）。"""


class CurveRemoveCommand(_AssetCommand):
    """删除曲线（撤销＝放回来，重做＝再删一次）。"""


class CurveOrderCommand(_AssetCommand):
    """行序调整（撤销＝还原键序）。"""


class InvalidReplaceCommand(_AssetCommand):
    """占位「替换变量…」（新增 + 删占位的复合命令）。"""


class InvalidRemoveCommand(CommandBase):
    """删除失效占位。

    占位删除**绕过**删除链（直接 ``del invalid[name]`` + header + 一次
    emit），故单独成命令：撤销只把占位放回字典原位并刷一次图例。
    """

    def __init__(self, label: str, pw, var_name: str, ref, position: int) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._var_name = var_name
        self._ref = ref
        self._position = position

    @property
    def pw(self):
        return self._pw_ref()

    def _place(self) -> None:
        pw = self.pw
        if pw is None:
            return
        invalid = getattr(pw, "invalid_curves", None)
        if invalid is None:
            return
        invalid.pop(self._var_name, None)
        # 放回原位：占位恒在字典尾部，但删除前的相对顺序要还原
        items = list(invalid.items())
        position = max(0, min(self._position, len(items)))
        items.insert(position, (self._var_name, self._ref))
        invalid.clear()
        invalid.update(items)

    def undo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        self._place()
        pw._update_header_for_curves()
        pw.curves_changed.emit()
        _refresh_mark_stats(pw)
        return True

    def redo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        invalid = getattr(pw, "invalid_curves", None)
        if invalid is None or self._var_name not in invalid:
            return False
        del invalid[self._var_name]
        pw._update_header_for_curves()
        pw.curves_changed.emit()
        _refresh_mark_stats(pw)
        return True


def _apply_visibility_state(pw, states: dict) -> bool:
    """把一批曲线的显隐写回（撤销 / 重做回放专用）。

    与 ``_apply_visibility`` 的差别有两点：回放**不得扩张 Y 视野**
    （``allow_y_expand=False``），且一次 emit 收口。
    """
    from src.core.data_types import resolve_symbol_show

    changed: dict[str, bool] = {}
    invalid_changed = False
    for name, want in states.items():
        ci = pw.curves.get(name)
        if ci is not None:
            if ci.visible != want:
                changed[name] = want
            continue
        invalid = getattr(pw, "invalid_curves", None) or {}
        ref = invalid.get(name)
        if ref is not None:
            if ref.visible_preference != want:
                ref.visible_preference = bool(want)
                invalid_changed = True
    if not changed and not invalid_changed:
        return True

    for name, visible in changed.items():
        ci = pw.curves[name]
        ci.visible = visible
        curve = ci.curve
        if curve is not None and curve.scene() is not None:
            curve.setVisible(visible)

    x_width = _view_x_width(pw)
    for name in changed:
        ci = pw.curves.get(name)
        if ci is not None:
            pw._apply_curve_style(name, resolve_symbol_show(ci, x_width))
    pw.update_legend()
    pw._update_axes_for_multi_curve(allow_y_expand=False)
    _refit_y_if_view_blind(pw)
    if pw.vline.isVisible():
        pw.update_cursor_label()
    pw._recalc_max_point_density()
    _sync_min_xrange(pw)
    pw.curves_changed.emit()
    _refresh_mark_stats(pw)
    return True


class CurveVisibleCommand(CommandBase):
    """单条曲线显隐（标量类：失败必须零改动）。"""

    def __init__(self, label: str, pw, var_name: str, before: bool, after: bool) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._var_name = var_name
        self._before = before
        self._after = after

    @property
    def pw(self):
        return self._pw_ref()

    def undo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_visibility_state(pw, {self._var_name: self._before})

    def redo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_visibility_state(pw, {self._var_name: self._after})


class CurveVisibleBatchCommand(CommandBase):
    """批量显隐（标量类：失败必须零改动）。"""

    def __init__(self, label: str, pw, before: dict, after: dict) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._before = dict(before)
        self._after = dict(after)

    @property
    def pw(self):
        return self._pw_ref()

    def undo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_visibility_state(pw, self._before)

    def redo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_visibility_state(pw, self._after)


# ---------------------------------------------------------------------------
# 样式 / 显示名 / 换算
# ---------------------------------------------------------------------------

#: 样式命令写回的字段集合：显隐归显隐命令、显示名与换算归显示命令，
#: 各命令只写自己那几项，避免撤销顺序交错时互相覆盖。
_STYLE_FIELDS = (
    "color",
    "draw_mode",
    "symbol_policy",
    "draw_mode_source",
    "line_preset",
)


def style_state(ci) -> dict:
    """抓一条曲线的样式字段（不取显隐 / 显示名 / 换算）。"""
    return {name: getattr(ci, name) for name in _STYLE_FIELDS}


def _apply_style_state(pw, var_name: str, state: dict) -> bool:
    """把一条曲线的样式字段写回并重刷样式（标量类：失败零改动）。"""
    from src.core.data_types import resolve_symbol_show, step_mode_for

    ci = pw.curves.get(var_name)
    if ci is None:
        return False
    old = {name: getattr(ci, name) for name in state}
    for name, value in state.items():
        setattr(ci, name, value)
    if ci.curve is not None:
        try:
            ci.curve.setData(
                ci.x_data, ci.y_data, stepMode=step_mode_for(ci.draw_mode)
            )
        except Exception:
            # 回滚字段：标量类失败必须零改动
            for name, value in old.items():
                setattr(ci, name, value)
            return False
    # symbol 判定必须按当前视野宽度现算：show_symbols 不缓存
    pw._apply_curve_style(var_name, resolve_symbol_show(ci, _view_x_width(pw)))
    return True


class CurveStyleCommand(CommandBase):
    """曲线样式：色 / 绘制方式 / 数据点 / 样式预设（标量类）。

    ``before`` / ``after`` 都是 {变量名: 样式字段字典}，单条与批量同构。
    """

    def __init__(self, label: str, pw, before: dict, after: dict) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._before = {name: dict(state) for name, state in before.items()}
        self._after = {name: dict(state) for name, state in after.items()}

    @property
    def pw(self):
        return self._pw_ref()

    def _apply(self, states: dict) -> bool:
        pw = self.pw
        if pw is None:
            return False
        try:
            for name, state in states.items():
                if not _apply_style_state(pw, name, state):
                    return False
        except Exception:
            return False
        pw.update_legend()
        pw.curves_changed.emit()
        _refresh_mark_stats(pw)
        return True

    def undo(self) -> bool:
        return self._apply(self._before)

    def redo(self) -> bool:
        return self._apply(self._after)


def _apply_display_state(pw, var_name: str, fields: dict) -> bool:
    """写回显示名 / 换算（真曲线与失效占位两分支，标量类）。

    真曲线：换算变更要重投影并重设数据；占位只存字段（无曲线可投影）。
    """
    from src.core.curve_transform import reproject
    from src.core.data_types import step_mode_for

    ci = pw.curves.get(var_name)
    if ci is not None:
        old = {key: getattr(ci, key) for key in fields}
        for key, value in fields.items():
            setattr(ci, key, value)
        if "factor" in fields or "offset" in fields:
            reproject(ci)
            if ci.curve is not None:
                try:
                    ci.curve.setData(
                        ci.x_data, ci.y_data, stepMode=step_mode_for(ci.draw_mode)
                    )
                except Exception:
                    # 回滚字段与重投影：标量类失败必须零改动
                    for key, value in old.items():
                        setattr(ci, key, value)
                    reproject(ci)
                    return False
            pw._update_axes_for_multi_curve(allow_y_expand=False)
            _refit_y_if_view_blind(pw)
    else:
        invalid = getattr(pw, "invalid_curves", None) or {}
        ref = invalid.get(var_name)
        if ref is None:
            return False
        for key, value in fields.items():
            setattr(ref, key, value)
    pw.update_legend()
    pw.curves_changed.emit()
    return True


class CurveDisplayCommand(CommandBase):
    """显示名 / 换算（标量类）。

    ``before`` / ``after`` 是 {字段名: 值}，只含本次改动的那几项
    （显示名与换算互不覆盖）。
    """

    def __init__(self, label: str, pw, var_name: str, before: dict, after: dict) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._var_name = var_name
        self._before = dict(before)
        self._after = dict(after)

    @property
    def pw(self):
        return self._pw_ref()

    def undo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_display_state(pw, self._var_name, self._before)

    def redo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_display_state(pw, self._var_name, self._after)


def _apply_color_state(pw, states: dict) -> bool:
    """批量写回曲线颜色（标量类）。"""
    mcm = pw._multi_curve_manager
    previous_batch = getattr(pw, "_batch_adding", False)
    pw._batch_adding = True
    try:
        for name, color in states.items():
            if name not in pw.curves:
                continue
            mcm.apply_curve_color(name, color)
    finally:
        pw._batch_adding = previous_batch
    pw.curves_changed.emit()
    return True


class CurveColorResetCommand(CommandBase):
    """批量重排曲线颜色（标量类）。"""

    def __init__(self, label: str, pw, before: dict, after: dict) -> None:
        super().__init__(label, widgets=[pw])
        self._pw_ref = weakref.ref(pw)
        self._before = dict(before)
        self._after = dict(after)

    @property
    def pw(self):
        return self._pw_ref()

    def undo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_color_state(pw, self._before)

    def redo(self) -> bool:
        pw = self.pw
        if pw is None:
            return False
        return _apply_color_state(pw, self._after)


# ---------------------------------------------------------------------------
# 推栈出口
# ---------------------------------------------------------------------------


def push_undo_command(main_window, command) -> bool:
    """把命令推进主窗口的撤销栈。

    回放期直接返回：回放触发的副作用不得再入栈（双保险——命令自身的
    undo/redo 里已用 ``undo_replay_guard`` 包住）。
    """
    if in_undo_replay():
        return False
    stack = getattr(main_window, "undo_stack", None)
    if stack is None:
        return False
    stack.push(command)
    return True


def push_asset_command(main_window, pw, before: PlotAssets, command_cls, label: str) -> bool:
    """以「资产快照」为 before/after 的命令入栈（增 / 删 / 行序 / 占位替换）。

    ``before`` 由调用方在**动作发生前**抓取；after 在动作后即时抓取。
    """
    after = snapshot_plot_assets(pw)
    return push_undo_command(main_window, command_cls(label, before, after, pw))


def push_visibility_command(main_window, pw, label: str, before: dict, after: dict) -> bool:
    """批量显隐命令入栈。"""
    return push_undo_command(
        main_window, CurveVisibleBatchCommand(label, pw, before, after)
    )


def clear_undo_stack(main_window, reason: str) -> None:
    """清空主窗口的撤销栈（结构性动作之后，幂等）。

    结构性动作改了「命令快照依赖的状态」，栈里的旧命令一律作废
    （需求 FR8：禁止「既不入栈也不清栈」）。
    宿主替身没有撤销栈时静默跳过。
    """
    clear = getattr(main_window, "_clear_undo_stack", None)
    if callable(clear):
        clear(reason)



# ---------------------------------------------------------------------------
# 页级可见性 / 行列 / 行高
# ---------------------------------------------------------------------------


@dataclass
class PageLayoutState:
    """页级布局快照：可见行列 + 逐行行高。

    **不含 ``saved_mark_range``**：那是 mw 级全局量，页级命令写它会波及
    他页 region，且 ``restore_mark_regions`` 会回读覆盖（需求 F36 / Q11）。
    """

    rows_current: int = 1
    cols_current: int = 1
    row_height_factors: dict = field(default_factory=dict)


def snapshot_page_layout(page) -> PageLayoutState | None:
    """抓一页的可见行列与逐行行高。"""
    if page is None:
        return None
    try:
        return PageLayoutState(
            rows_current=int(getattr(page, "rows_current", 1) or 1),
            cols_current=int(getattr(page, "cols_current", 1) or 1),
            row_height_factors=dict(getattr(page, "row_height_factors", {}) or {}),
        )
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None


def _refresh_mark_stats_for_page(page) -> None:
    services = getattr(page, "services", None)
    request = getattr(
        getattr(services, "layout_manager", None),
        "request_mark_stats_refresh",
        None,
    )
    if callable(request):
        request(immediate=True)


def restore_page_layout(page, state: PageLayoutState) -> bool:
    """把一页的可见行列与行高恢复成快照状态。

    顺序：**先写回逐行行高**，再 ``apply_visibility`` —— 后者内部的
    ``adjust_stretch_and_range`` 会按 ``row_height_factors`` 重算 rowStretch，
    顺序反了行高会被覆盖（需求 F23）。

    已建矩阵只增不减，故 ``_built_rows`` / ``_built_cols`` 不还原：还原后
    可见区与行高与执行前一致，多出来的隐藏格不可见也不影响渲染。
    """
    if page is None:
        return False
    try:
        factors = dict(state.row_height_factors or {})
        page.row_height_factors.clear()
        page.row_height_factors.update(factors)
        # set_row_height 内部按整份 row_height_factors 重算各行 stretch：
        # 调一次即可让所有行归位（它会把触发行补进 dict，之后再还原精确内容）
        page.set_row_height(0, int(factors.get(0, 100)))
        page.row_height_factors.clear()
        page.row_height_factors.update(factors)
        page.apply_visibility(int(state.rows_current), int(state.cols_current))
    except Exception:
        return False
    _refresh_mark_stats_for_page(page)
    return True


class PageVisibilityCommand(CommandBase):
    """可见性 / 行列 / 行高（结构类）。"""

    def __init__(self, label: str, page, before: PageLayoutState, after: PageLayoutState) -> None:
        super().__init__(label, pages=[page])
        self._page_ref = weakref.ref(page)
        self._before = before
        self._after = after

    @property
    def page(self):
        return self._page_ref()

    def undo(self) -> bool:
        return restore_page_layout(self.page, self._before)

    def redo(self) -> bool:
        return restore_page_layout(self.page, self._after)


# ---------------------------------------------------------------------------
# 重排（页级结构命令）
# ---------------------------------------------------------------------------


class PageArrangeCommand(CommandBase):
    """重排子图（结构类）。

    before / after 都是「排列置换表」（``plot_arrange_commit`` 的
    ``ArrangePermutation``），撤销/重做按表把各页各格复位。

    **不复用 ``apply_arrangement``**：那条链带曲线名指纹校验，且只认对话框
    打开时的快照，无法用于「搬回某个历史排列」（需求 D13）。
    """

    def __init__(self, label: str, before, after, pages=None) -> None:
        super().__init__(label, pages=list(pages or ()))
        self._before = before
        self._after = after

    def undo(self) -> bool:
        from src.ui.widgets.plot_arrange_commit import restore_arrangement

        return restore_arrangement(self._before)

    def redo(self) -> bool:
        from src.ui.widgets.plot_arrange_commit import restore_arrangement

        return restore_arrangement(self._after)


# ---------------------------------------------------------------------------
# 页签改名 / 页签拖动
# ---------------------------------------------------------------------------


class PageRenameCommand(CommandBase):
    """页签改名（标量类）。"""

    def __init__(self, label: str, mw, page, before: str, after: str) -> None:
        super().__init__(label, pages=[page])
        self._mw_ref = weakref.ref(mw)
        self._page_ref = weakref.ref(page)
        self._before = before
        self._after = after

    def _apply(self, title: str) -> bool:
        page = self._page_ref()
        mw = self._mw_ref()
        if page is None or mw is None:
            return False
        page.title = title
        tabs = getattr(mw, "plot_tabs", None)
        if tabs is not None:
            index = tabs.indexOf(getattr(page, "widget", None))
            if index >= 0:
                tabs.setTabText(index, title)
        return True

    def undo(self) -> bool:
        return self._apply(self._before)

    def redo(self) -> bool:
        return self._apply(self._after)


class PageReorderCommand(CommandBase):
    """页签拖动（页序，标量类）。

    页序用**弱引用列表**记：页被关掉后命令由栈按「目标失效」丢弃，
    不让已 dispose 的页被强引用住。

    撤销通过 ``tabBar().moveTab`` 搬运：``moveTab`` 会触发 ``tabMoved``
    → ``_on_tab_moved`` → ``pages`` 顺序自动同步，两边始终一致。
    回放期有 ``undo_replay_guard``，搬运引发的同步不会再推一条命令。
    """

    def __init__(self, label: str, mw, before: list, after: list) -> None:
        super().__init__(label, pages=list(before) + list(after))
        self._mw_ref = weakref.ref(mw)
        self._before = [weakref.ref(page) for page in before]
        self._after = [weakref.ref(page) for page in after]

    def _apply(self, refs: list) -> bool:
        mw = self._mw_ref()
        if mw is None:
            return False
        order = [ref() for ref in refs]
        if any(page is None for page in order):
            return False
        tabs = getattr(mw, "plot_tabs", None)
        if tabs is None:
            return False
        bar = tabs.tabBar()
        for target_index, page in enumerate(order):
            widget = getattr(page, "widget", None)
            if widget is None:
                continue
            current = tabs.indexOf(widget)
            if current < 0 or current == target_index:
                continue
            bar.moveTab(current, target_index)
        # 页序直接还原：moveTab 只在真搬动时才发 tabMoved，
        # 页签本就在目标位时不会触发，pages 会留在旧序。
        pages = getattr(mw, "pages", None)
        if isinstance(pages, list):
            pages[:] = order
        return True

    def undo(self) -> bool:
        return self._apply(self._before)

    def redo(self) -> bool:
        return self._apply(self._after)
