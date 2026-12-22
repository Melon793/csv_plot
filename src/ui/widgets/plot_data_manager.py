"""
PlotDataManager - 绘图和数据管理（统一版）

负责 DraggableGraphicsLayoutWidget 的绘图和数据管理功能：
- 曲线绘制（统一路径：始终写入 curves 字典）
- 数据准备、验证
- 时间修正（统一从 CurveInfo.original_index 重算）
- 数据清除

单线/多线模式统一后，所有曲线均以 CurveInfo 存储在 pw.curves 字典中。
"""

from __future__ import annotations
import contextlib
from collections import OrderedDict
from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker

from src.core.config import (
    DEFAULT_CURVE_COLOR,
    DEFAULT_LINE_WIDTH,
    DEFAULT_PADDING_VAL_X,
    DEFAULT_PADDING_VAL_Y,
    _evaluate_float32_safety,
    compute_global_x_limits,
    safe_qt_op,
    is_grouped_loader,
)
from src.core.data_types import (
    CurveInfo,
    DRAW_MODE_AUTO,
    InvalidCurveRef,
    LINE_PRESET_AUTO,
    SYMBOL_POLICY_AUTO,
    decide_draw_mode,
    resolve_symbol_show,
    step_mode_for,
)
from src.core.logger import get_logger
from src.core.curve_transform import project_y
from src.ui.widgets.axis_manager import y_autorange_preserved, y_follow_explicit

logger = get_logger("widget.plot_data")

_VALUE_CACHE_MAX = 128


def _first_palette_color(pw) -> str:
    """当前 plot 色板的首色（首绘曲线用）。

    **不能用 config.DEFAULT_CURVE_COLOR**：那个常量恒等于**出厂**色板的
    首色（#1658DB 钴蓝）。main 上色板还不可配置，两者恰好相同；一旦色板
    可配（设置窗口），它就会与用户设置脱节 —— 首绘曲线忽略用户设置。

    pw.curve_colors 才是当前 plot 的色板（建图期取自色板来源），与
    multi_curve_manager._assign_curve_color 同一口径。
    """
    palette = getattr(pw, "curve_colors", None) or ()
    if palette:
        return str(palette[0])
    return DEFAULT_CURVE_COLOR


def _lru_cache_put(cache: OrderedDict, key: str, value: tuple) -> None:
    """OrderedDict LRU 写入：已存在则移到末尾，超限则淘汰最旧条目。"""
    if key in cache:
        cache.move_to_end(key)
    else:
        if len(cache) >= _VALUE_CACHE_MAX:
            cache.popitem(last=False)
    cache[key] = value

class PlotDataManager:
    """负责绘图和数据管理（统一路径：始终写入 curves 字典）"""

    def __init__(self, axis_manager: Any):
        if axis_manager is None:
            raise ValueError("PlotDataManager requires a valid AxisManager instance")
        self._axis_manager = axis_manager

    def decide_initial_draw_mode(self, pw, var_name: str, y_format: str = "") -> str:
        """按通道元数据判定曲线初始绘制方式（供三处 CurveInfo 构造点共用）。

        O(1) 元数据查表（decide_draw_mode），不扫描数据：loader 无
        get_metadata（CSV/Excel）恒 'auto'；查询异常按 'auto' 兜底，
        不让绘制方式判定影响加曲线主流程。判定规则与保守边界见
        src/core/data_types.py::decide_draw_mode。
        """
        try:
            loader = (
                getattr(pw.plot_context, "loader", None)
                if getattr(pw, "plot_context", None) is not None
                else None
            )
            get_meta = getattr(loader, "get_metadata", None)
            if get_meta is None:
                return DRAW_MODE_AUTO
            meta = get_meta(var_name)
        except Exception:
            return DRAW_MODE_AUTO
        return decide_draw_mode(meta, y_format or "")

    @property
    def pw(self) -> Any:
        am = self._axis_manager
        if am is None:
            raise RuntimeError(
                "PlotDataManager: dependency chain broken (_axis_manager is None)"
            )
        return am.pw

    def plot_variable(
        self,
        var_name: str,
        show_duplicate_warning: bool = True,
        preferred_color: str | None = None,
        quiet: bool = False,
        scene: bool = True,
    ) -> bool:
        """绘制变量到图表（统一版）
    
        空 plot 时创建首条曲线（色板首色）写入 curves 字典；
        已有曲线时转交 add_variable_to_plot 路径。

        ``preferred_color`` 供模板应用/占位复活指定首绘颜色（缺省色板首色，向后兼容）。
        首绘分支同样接住失效占位复活：变量在 ``invalid_curves`` 中时取其颜色与
        可见性偏好复活（§4.1），保证"手动添加同名变量 = 显式复活（同色）"。
    
        Args:
            var_name: 要绘制的变量名称
            show_duplicate_warning: 是否显示重复变量警告
            preferred_color: 首绘指定颜色（None 时按占位/色板首色规则）
            quiet: 程序化批量路径（reload/模板套用）传 True：失败不弹
                模态框，只落日志（调用方负责降级为占位并汇总播报）
            scene: ``False`` 供非活动页的数据重建（暂存区退回原图）使用：
                空图首绘跳过游标/标签/bounds/密度/minXRange 等场景尾，
                由 ``_finalize_batch_add(scene=False)`` 静默收尾；数据与
                Y 范围照常写入。已有曲线分支仍由 ``_batch_adding`` 守卫。
    
        Returns:
            bool: 绘制是否成功
        """
        pw = self.pw
        logger.debug(
            "[PLOT_VAR] plot_variable 入口: var_name=%s, 当前 curves=%s",
            var_name, list(pw.curves.keys()),
        )
    
        is_valid, error_msg = self._validate_plot_data(var_name)
        if not is_valid:
            if quiet:
                logger.warning("[PLOT_VAR] 校验失败（quiet）: %s — %s", var_name, error_msg)
            else:
                from PySide6.QtWidgets import QMessageBox
    
                QMessageBox.warning(pw, "错误", error_msg)
            return False
    
        (
            success,
            error_msg,
            x_array,
            y_array,
            y_format,
            safe_for_float32,
            abs_max_plot,
        ) = self._prepare_plot_data_ex(var_name)
        if not success:
            if quiet:
                logger.warning("[PLOT_VAR] 备数据失败（quiet）: %s — %s", var_name, error_msg)
            else:
                from PySide6.QtWidgets import QMessageBox
    
                QMessageBox.warning(pw, "错误", error_msg)
            return False
    
        try:
            # 已有曲线时，转交 add_variable_to_plot 路径（由后者负责 emit curves_changed
            # 与占位复活）
            if pw.curves:
                x_values = pw.offset + pw.factor * x_array
                return pw.add_variable_to_plot(
                    var_name,
                    x_values,
                    y_array,
                    y_format,
                    show_duplicate_warning=show_duplicate_warning,
                    preferred_color=preferred_color,
                    quiet=quiet,
                )
    
            # === 统一路径：始终写入 curves 字典 ===
            # 占位复活：curves 为空但可能存在同名失效占位，取出其颜色/可见性偏好
            revive_ref = self._consume_invalid_ref(var_name)
            if scene:
                pw._clear_cursor_items(hide_only=False)
            else:
                # 隐藏页只建数据层；游标 item 由切页 restore_scene 统一补建
                pw.mark_dirty_for_activation()
            self._safe_clear_plot_items()
            pw.curves.clear()
            pw.current_color_index = 0
    
            # 性能优化：保持 ascontiguousarray + float32 动态选择；
            # 分组数据源（MDF/BLF）的时间轴必须先保 float64 —— float32 在
            # t≈1370 s 时 ULP≈0.12 ms，长录制会抹平毫秒级采样，小数位加长后
            # 显示的全是量化噪声
            loader = getattr(getattr(pw, "plot_context", None), "loader", None)
            x_dtype = np.float64 if is_grouped_loader(loader) else np.float32
            original_index = np.ascontiguousarray(x_array, dtype=x_dtype)
            # 复用 _prepare_plot_data_ex 已完成的 float32 安全评估结果：
            # 不再对同一 y 做第二次全量扫描，keep_float64 口径保持一致。
            keep_float64 = (
                y_format in ["s", "date"]
                or not safe_for_float32
                or (abs_max_plot is not None and abs_max_plot > 1e8)
            )
            target_y_dtype = np.float64 if keep_float64 else np.float32
            y_contiguous = np.ascontiguousarray(y_array, dtype=target_y_dtype)
            x_values = pw.offset + pw.factor * original_index
    
            # 颜色优先级：占位复活色 > 显式 preferred_color > 色板首色
            if revive_ref is not None:
                color = revive_ref.color
            elif preferred_color:
                color = preferred_color
            else:
                color = _first_palette_color(pw)
            initial_visible = True if revive_ref is None else revive_ref.visible_preference
            # 编辑器强化轮 D3/D6：复活带回显示名/换算；投影收口在构造点
            # （y_raw 持原始值，重投影只从 y_raw 出发防叠乘）
            _dn = revive_ref.display_name if revive_ref is not None else ""
            _f = revive_ref.factor if revive_ref is not None else 1.0
            _o = revive_ref.offset if revive_ref is not None else 0.0
            _sp = (
                getattr(revive_ref, "symbol_policy", SYMBOL_POLICY_AUTO)
                if revive_ref is not None else SYMBOL_POLICY_AUTO
            )
            _lp = (
                (getattr(revive_ref, "line_preset", LINE_PRESET_AUTO) or LINE_PRESET_AUTO)
                if revive_ref is not None else LINE_PRESET_AUTO
            )
            y_plot = project_y(y_contiguous, _f, _o, y_format or '')
            _pen = pg.mkPen(color=color, width=DEFAULT_LINE_WIDTH)
            # 枚举通道自动阶梯（decide_initial_draw_mode：O(1) 元数据查表，
            # CSV/Excel 恒 'auto'）。构造时直接传 stepMode，避免事后 setData
            # 重建路径的二次刷新
            initial_mode = self.decide_initial_draw_mode(pw, var_name, y_format)
            # 不显式传 connect/skipFiniteCheck，使用 pyqtgraph 默认 connect='auto'：
            # 数据全有限时自动降级为 'all'+skipFiniteCheck=True（快速路径，性能与
            # 原行为一致）；含 NaN（ragged CSV 短通道尾部补 NaN）时自动切 'finite'
            # 断线，避免 NaN 坐标进入 Qt 光栅化产生平台相关的横线伪影。
            curve = pw.plot_item.plot(
                x_values, y_plot, pen=_pen, name=var_name,
                stepMode=step_mode_for(initial_mode),
            )
    
            # 写入 curves 字典（统一数据源）
            pw.curves[var_name] = CurveInfo(
                var_name=var_name,
                curve=curve,
                x_data=x_values,
                y_data=y_plot,
                y_raw=y_contiguous,
                display_name=_dn,
                factor=_f,
                offset=_o,
                original_index=original_index,
                color=color,
                y_format=y_format or '',
                visible=initial_visible,
                draw_mode=initial_mode,
                symbol_policy=_sp,
                line_preset=_lp,
            )
            if revive_ref is not None and (
                _lp != LINE_PRESET_AUTO or _sp != SYMBOL_POLICY_AUTO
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
            pw.current_color_index = 1  # 后续曲线从颜色循环第 2 色开始
            logger.debug(
                "[PLOT_VAR] CurveInfo 已创建: var_name=%s, x_shape=%s, y_shape=%s, "
                "y_dtype=%s, color=%s, revived=%s",
                var_name, x_values.shape, y_contiguous.shape,
                y_contiguous.dtype, color, revive_ref is not None,
            )
    
            pw._queue_ui_refresh(cursor=scene)
    
            if scene:
                pw._update_header_for_curves()
    
            # F4（D15）：limits/视野一律按投影后的 y_plot 计算，否则复活
            # 带回换算时限制仍按 raw 收紧，右键自动 Y 会被陈旧 limits 钳制
            y_guard = (
                y_autorange_preserved(pw.view_box)
                if y_follow_explicit(pw.view_box)
                else contextlib.nullcontext()
            )
            with y_guard:
                special_limits = self.handle_single_point_limits(x_values, y_plot)
                if special_limits:
                    min_x, max_x, min_y, max_y = special_limits
                    self._axis_manager._set_safe_y_range(min_y, max_y)
                else:
                    data_min_y = np.nanmin(y_plot)
                    data_max_y = np.nanmax(y_plot)
                    self._axis_manager._set_safe_y_range(data_min_y, data_max_y, set_limits=True)

                    # v5.x 修复问题 B：Y viewRange 基于“用户当前 viewRange 与新数据范围的交集”计算。
                    # 保留用户的 X viewRange 不变，但 Y 范围只反映用户可见窗口内实际存在的数据。
                    # 交集为空时 _get_y_range_in_x_window 内部会回退到全数据范围。
                    data_x_min = float(np.min(x_values))
                    data_x_max = float(np.max(x_values))
                    view_x_min, view_x_max = pw.view_box.viewRange()[0]
                    x_min = max(view_x_min, data_x_min)
                    x_max = min(view_x_max, data_x_max)
                    min_y, max_y = self._get_y_range_in_x_window(
                        x_values, y_plot, x_min, x_max
                    )
                    self._axis_manager._set_safe_y_range(min_y, max_y, set_limits=False)
                    logger.debug(
                        "[PLOT_VAR] Y轴范围计算: limits=(%.6g, %.6g), view=(%.6g, %.6g)",
                        data_min_y, data_max_y, min_y, max_y,
                    )
    
            if scene:
                min_x, max_x = np.min(x_values), np.max(x_values)
                self._axis_manager._set_vline_bounds([min_x, max_x])
                pw.plot_item.update()
                pw._update_cursor_after_plot(min_x, max_x)

                self._axis_manager._recalc_max_point_density()
                if not getattr(pw, "_is_updating_data", False):
                    main_window = pw.window()
                    if main_window is not None and hasattr(
                        main_window, "cursor_sync_manager"
                    ):
                        main_window.cursor_sync_manager._sync_min_xrange()
            else:
                # 非活动页：vline bounds（信号阻断）、密度、minXRange 与
                # mark_dirty 统一由 _finalize_batch_add(scene=False) 收尾。
                # 尤其不能调 _update_cursor_after_plot：其 scene=False 分支
                # 仍裸调 setBounds，会把钳制值写回全局 pinned。
                pw.mark_dirty_for_activation()
    
            logger.debug("[PLOT_VAR] plot_variable 完成: var_name=%s, 数据点=%d", var_name, len(y_contiguous))
            # 空图首绘路径的枚举自动阶梯播报（有曲线时经 add_variable_to_plot
            # 尾部播报；quiet 程序化路径静默）
            if not quiet:
                pw._multi_curve_manager._announce_auto_step([var_name])
            return True
    
        except Exception as e:
            if quiet:
                logger.error(
                    "[PLOT_VAR] 绘制变量异常（quiet）: %s — %s", var_name, e,
                    exc_info=True,
                )
            else:
                from PySide6.QtWidgets import QMessageBox
    
                QMessageBox.critical(pw, "绘图错误", f"绘制变量时发生错误: {str(e)}")
            return False

    def _validate_plot_data(self, var_name: str) -> tuple[bool, str]:
        """验证绘图数据的有效性

        Args:
            var_name: 要验证的变量名称

        Returns:
            tuple: (是否有效, 错误信息)
        """
        pw = self.pw

        if not isinstance(var_name, str) or not var_name.strip():
            return False, "变量名无效"

        if (
            pw.plot_context
            and hasattr(pw.plot_context, "loader")
            and pw.plot_context.loader is not None
        ):
            loader = pw.plot_context.loader
            if is_grouped_loader(loader):
                return True, ""

        if not hasattr(pw, "data") or pw.data is None:
            return False, "没有可用的数据"

        if not hasattr(pw.data, "columns"):
            return False, "数据格式无效"

        if var_name not in pw.data.columns:
            return False, f"变量 {var_name} 不存在"

        return True, ""

    def _get_x_data_for_variable(self, y_len: int) -> np.ndarray:
        return np.arange(1, y_len + 1, dtype=np.float32)

    def _format_raw_values(self, var_name: str, raw_values, text_map):
        """把原始值序列归类为 (y_values, y_format)，并写入 value_cache / 枚举表。

        口径与原 get_value_from_name 完全一致：枚举文本表命中先返回；数值
        Series/数组原样返回；bool 转 int32；时间通道按 time_channels_info 解析
        为 date/s；其余走 pd.to_numeric(errors="coerce") 且要求至少一个有限值。
        """
        import pandas as pd

        pw = self.pw

        if text_map:
            y_values = raw_values
            y_format = "enum"
            if pw.plot_context:
                if hasattr(pw.plot_context, "_enum_text_maps"):
                    pw.plot_context._enum_text_maps[var_name] = text_map
                if hasattr(pw.plot_context, "value_cache"):
                    _lru_cache_put(
                        pw.plot_context.value_cache, var_name, (y_values, y_format)
                    )
            return y_values, y_format

        dtype_kind = raw_values.dtype.kind
        y_values = None
        y_format = "number"

        if dtype_kind in "iuf":
            y_values = raw_values
        elif dtype_kind == "b":
            y_values = raw_values.astype(np.int32)
        elif var_name in pw.time_channels_info:
            fmt = pw.time_channels_info[var_name]
            try:
                # 纯时间通道的 fmt 以 %H:%M:%S 开头（日期/datetime 类 fmt 不以此开头，
                # 旧写法 "%H:%M:%S" in fmt 会把 "%Y-%m-%d %H:%M:%S" 误判为纯时间列）
                if fmt.startswith("%H:%M:%S"):
                    times = pd.to_datetime(raw_values, format=fmt, errors="coerce")
                    today = pd.Timestamp.today().normalize()
                    time_deltas = times - times.dt.normalize()
                    dt_values = today + time_deltas
                    y_values = self.datetime_to_unix_seconds(dt_values)
                    y_format = "s"
                else:
                    dt_values = pd.to_datetime(raw_values, format=fmt, errors="coerce")
                    y_values = self.datetime_to_unix_seconds(dt_values)
                    y_format = "date"
            except (ValueError, TypeError):
                return None, None
        else:
            try:
                numeric_values = pd.to_numeric(raw_values, errors="coerce")
            except Exception:
                numeric_values = None

            if numeric_values is not None:
                finite_mask = np.isfinite(
                    numeric_values.to_numpy(dtype=np.float64)
                )
                if finite_mask.any():
                    y_values = numeric_values
                else:
                    return None, None
            else:
                return None, None

        if y_values is None:
            return None, None

        if pw.plot_context:
            if hasattr(pw.plot_context, "value_cache"):
                _lru_cache_put(
                    pw.plot_context.value_cache, var_name, (y_values, y_format)
                )
        return y_values, y_format

    def _resolve_y(self, var_name: str):
        """解析绘图 y 值：返回 (y_values, y_format, x_from_xy)。

        - value_cache 命中：只返回缓存值，x_from_xy 为 None（需要 x 时由调用方
          通过 loader 的 xy/时间缓存获取，不触发无谓 MDF.get）；
        - 带 get_xy_arrays 的 loader（MDFLazyLoader）：单次 xy 调用同时拿 x/y，
          y 包装为 pd.Series 以保持与原 loader.get_series 返回类型一致，并按
          原口径写 value_cache / _enum_text_maps；
        - 其余 loader（BLF/CSV/Excel/测试替身）：完全回退原 get_series +
          枚举探测 + pw.data 路径。
        """
        import pandas as pd

        pw = self.pw

        if not pw.plot_context:
            return None, None, None
        if var_name in pw.plot_context.value_cache:
            pw.plot_context.value_cache.move_to_end(var_name)
            y_values, y_format = pw.plot_context.value_cache[var_name]
            return y_values, y_format, None

        loader = (
            pw.plot_context.loader
            if hasattr(pw.plot_context, "loader")
            else None
        )
        if loader is not None:
            get_xy_arrays = getattr(loader, "get_xy_arrays", None)
            if callable(get_xy_arrays):
                x_array, raw_y, _unit, text_map = get_xy_arrays(var_name)
                # value_cache 写入的必须是原始 y_values（pd.Series），不能是
                # _prepare_plot_data 转换后的 y_array。
                raw_values = pd.Series(raw_y, name=var_name)
                y_values, y_format = self._format_raw_values(
                    var_name, raw_values, text_map
                )
                return y_values, y_format, x_array

        if is_grouped_loader(loader):
            raw_values = loader.get_series(var_name)
        else:
            raw_values = pw.data[var_name]

        text_map = None
        if (
            loader is not None
            and hasattr(loader, "get_value_from_name")
            and is_grouped_loader(loader)
        ):
            try:
                _, _, _, text_map = loader.get_value_from_name(var_name)
            except KeyError:
                pass  # var_name 无枚举映射，继续正常取值流程

        y_values, y_format = self._format_raw_values(
            var_name, raw_values, text_map
        )
        return y_values, y_format, None

    def _get_x_for_xy_loader(self, loader, var_name: str):
        """value_cache 命中时只为 x 取数：优先走 loader 时间缓存，避免读 y。"""
        get_gi = getattr(loader, "get_var_group_index", None)
        get_time = getattr(loader, "get_group_time_array", None)
        if callable(get_gi) and callable(get_time):
            group_index = get_gi(var_name)
            return get_time(group_index)
        x_array, _, _, _ = loader.get_xy_arrays(var_name)
        return x_array

    def _prepare_plot_data(
        self, var_name: str
    ) -> tuple[bool, str, np.ndarray, np.ndarray, str]:
        """准备绘图数据（兼容入口：保持 5 元组返回签名）

        Args:
            var_name: 变量名称

        Returns:
            tuple: (是否成功, 错误信息, x数组, y数组, y格式)
        """
        prepared = self._prepare_plot_data_ex(var_name)
        return prepared[:5]

    def _prepare_plot_data_ex(
        self, var_name: str
    ) -> tuple[bool, str, np.ndarray, np.ndarray, str, bool, float | None]:
        """准备绘图数据，并附带已完成的 float32 安全评估结果。

        返回 7 元组供 plot_variable 空图首绘复用安全评估（避免同一 y 被
        _evaluate_float32_safety 全量扫描两次）；公共 _prepare_plot_data 仍
        通过切片保持原 5 元组签名。

        Returns:
            tuple: (是否成功, 错误信息, x数组, y数组, y格式,
                    float32_safe, abs_max)
        """
        pw = self.pw

        import pandas as pd

        try:
            y_values, y_format, x_from_xy = self._resolve_y(var_name)

            if y_values is None or len(y_values) == 0:
                return False, f"变量 {var_name} 没有有效数据", None, None, "", False, None

            if isinstance(y_values, pd.Series):
                array_source = y_values.to_numpy()
                safety_source = y_values
            else:
                array_source = np.asarray(y_values)
                safety_source = array_source

            float32_safe, abs_max = _evaluate_float32_safety(safety_source)
            is_time_data = bool(abs_max is not None and abs_max > 1e8)
            prefer_float64 = is_time_data or not float32_safe
            target_dtype = np.float64 if prefer_float64 else np.float32

            conversion_fallback = False
            try:
                if isinstance(y_values, pd.Series):
                    y_array = y_values.to_numpy(dtype=target_dtype)
                else:
                    y_array = np.asarray(array_source, dtype=target_dtype)
            except (OverflowError, ValueError, TypeError):
                conversion_fallback = True
                if isinstance(y_values, pd.Series):
                    y_array = y_values.to_numpy(dtype=np.float64)
                else:
                    y_array = np.asarray(array_source, dtype=np.float64)

            if target_dtype == np.float32 and np.any(np.isinf(y_array)):
                if isinstance(y_values, pd.Series):
                    y_array = y_values.to_numpy(dtype=np.float64)
                else:
                    y_array = np.asarray(array_source, dtype=np.float64)

            # 过滤 CAN/Automotive 哨兵值（约 -2^127 ≈ -1.7e38，表示"无效"信号状态）
            # 这类值会将 Y 轴范围撑到 1e38 量级，导致 QTransform 浮点精度丢失，
            # 进而使 InfiniteLine 的 mapFromScene 失效，cursor 无法被鼠标选中。
            SENTINEL_THRESHOLD = -1e30
            sentinel_replaced = False
            if y_array.dtype.kind == "f":
                sentinel_mask = y_array < SENTINEL_THRESHOLD
                if np.any(sentinel_mask):
                    sentinel_replaced = True
                    sentinel_count = int(np.sum(sentinel_mask))
                    logger.debug(
                        "变量 %s 检测到 %d 个哨兵值（< %.1e），已替换为 NaN",
                        var_name,
                        sentinel_count,
                        SENTINEL_THRESHOLD,
                    )
                    y_array = y_array.copy()
                    y_array[sentinel_mask] = np.nan

            if np.all(np.isnan(y_array)):
                return False, f"变量 {var_name} 的数据全为无效值", None, None, "", False, None

            # x 解析：带 get_xy_arrays 的 loader 冷路径随 y 一次取到 x；value_cache
            # 命中/仅缺 x 时走时间缓存（不重读 y）；其余 loader 完全沿用原回退口径。
            loader = None
            if getattr(pw, "plot_context", None) is not None and hasattr(
                pw.plot_context, "loader"
            ):
                loader = pw.plot_context.loader
            if x_from_xy is not None:
                x_array = x_from_xy
            elif callable(getattr(loader, "get_xy_arrays", None)):
                try:
                    x_array = self._get_x_for_xy_loader(loader, var_name)
                except KeyError:
                    x_array = self._get_x_data_for_variable(len(y_array))
            elif (
                pw.plot_context
                and hasattr(pw.plot_context, "loader")
                and hasattr(pw.plot_context.loader, "get_value_from_name")
            ):
                try:
                    x_array, _, _, _ = pw.plot_context.loader.get_value_from_name(
                        var_name
                    )
                except KeyError:
                    x_array = self._get_x_data_for_variable(len(y_array))
            else:
                x_array = self._get_x_data_for_variable(len(y_array))
            x_array = x_array[: len(y_array)]

            # 安全评估复用：常规路径直接沿用首次结果；仅当数组值在首次评估后
            # 确实被改写（哨兵替换 / dtype 回退）时才按原口径重评，保证最终
            # keep_float64 判定与旧实现逐位一致。
            if sentinel_replaced or conversion_fallback:
                float32_safe_plot, abs_max_plot = _evaluate_float32_safety(y_array)
            else:
                float32_safe_plot, abs_max_plot = float32_safe, abs_max
            return (
                True,
                "",
                x_array,
                y_array,
                y_format,
                float32_safe_plot,
                abs_max_plot,
            )

        except Exception as e:
            logger.warning(
                "准备绘图数据时出错: %s", e, exc_info=True
            )
            return False, f"处理数据时出错: {str(e)}", None, None, "", False, None

    def _compute_valid_min_max(self, values) -> tuple[float | None, float | None]:
        """Safely compute min/max ignoring NaN/INF values."""
        if values is None:
            return None, None

        import pandas as pd

        try:
            if isinstance(values, pd.Series):
                arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
            else:
                arr = np.asarray(values, dtype=np.float64)
        except (ValueError, TypeError):
            try:
                arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(
                    dtype=np.float64
                )
            except Exception:
                return None, None

        if arr.size == 0:
            return None, None

        finite_mask = np.isfinite(arr)
        if not finite_mask.any():
            return None, None

        finite_values = arr[finite_mask]
        return float(np.min(finite_values)), float(np.max(finite_values))

    def _get_y_range_in_x_window(
        self, x_values: np.ndarray, y_values: np.ndarray, x_min: float, x_max: float
    ):
        """计算在指定x轴范围内的y值范围

        Args:
            x_values: X轴数据数组
            y_values: Y轴数据数组
            x_min: X轴范围最小值
            x_max: X轴范围最大值

        Returns:
            tuple: (min_y, max_y)
        """
        try:
            mask = (x_values >= x_min) & (x_values <= x_max)
            if not np.any(mask):
                bounds = self._compute_valid_min_max(y_values)
            else:
                y_in_range = y_values[mask]
                bounds = self._compute_valid_min_max(y_in_range)
                if bounds[0] is None or bounds[1] is None:
                    bounds = self._compute_valid_min_max(y_values)

            if bounds[0] is None or bounds[1] is None:
                return 0.0, 1.0
            return bounds
        except Exception:
            logger.warning(
                "Y 范围计算失败，回退默认值 (0.0, 1.0)", exc_info=True
            )
            return 0.0, 1.0

    def handle_single_point_limits(
        self, x_values: np.ndarray, y_values: np.ndarray
    ) -> tuple | None:
        """处理单点或所有点x坐标相同的特殊情况，避免x轴范围为0

        Args:
            x_values: x坐标数组
            y_values: y坐标数组

        Returns:
            tuple: (min_x, max_x, min_y, max_y) 或 None（正常情况不需要特殊处理）
        """
        pw = self.pw

        if (
            x_values is None
            or len(x_values) == 0
            or y_values is None
            or len(y_values) == 0
        ):
            return None

        if len(x_values) == 1:
            x = x_values[0]
            min_x, max_x = self._axis_manager._get_safe_x_range(x, x)
            if len(y_values) == 1:
                y = y_values[0]
                min_y = y - 0.5 if y != 0 else -0.5
                max_y = y + 0.5 if y != 0 else 0.5
            else:
                min_y = np.nanmin(y_values)
                max_y = np.nanmax(y_values)
            return min_x, max_x, min_y, max_y
        else:
            # 长度 > 1：判断是否全部相等。旧实现 set(x_values) 会为每个点构造
            # Python 对象（2.93M 点约 0.32 s），这里改用 C 级 min/max 比较；
            # 保持原 set 等价口径：NaN 视为不等（仅 list/tuple 中同一 NaN 对象
            # 重复时旧 set 因身份折叠判全等，保留该旁路）、同号 ±inf 全等、±0 全等。
            x_min = np.min(x_values)
            x_max = np.max(x_values)
            if x_min == x_max:
                x = x_min
                min_x, max_x = self._axis_manager._get_safe_x_range(x, x)
                min_y = np.nanmin(y_values)
                max_y = np.nanmax(y_values)
                return min_x, max_x, min_y, max_y

            if isinstance(x_values, (list, tuple)) and len(x_values) > 1:
                first = x_values[0]
                if (
                    isinstance(first, (float, np.floating))
                    and bool(np.isnan(first))
                    and all(item is first for item in x_values)
                ):
                    min_x, max_x = self._axis_manager._get_safe_x_range(
                        first, first
                    )
                    min_y = np.nanmin(y_values)
                    max_y = np.nanmax(y_values)
                    return min_x, max_x, min_y, max_y
            return None

    def clear_value_cache(self):
        """清除值缓存"""
        pw = self.pw
        if pw.plot_context and hasattr(pw.plot_context, "value_cache"):
            pw.plot_context.value_cache.clear()

    def datetime_to_unix_seconds(self, series: Any) -> Any:
        """将datetime Series转换为Unix时间戳（秒，float64精度）"""
        dtype_str = str(series.dtype)
        if "ns" in dtype_str:
            return (series.astype("int64") / 10**9).astype("float64")
        elif "us" in dtype_str:
            return (series.astype("int64") / 10**6).astype("float64")
        elif "ms" in dtype_str:
            return (series.astype("int64") / 10**3).astype("float64")
        elif "[s]" in dtype_str:
            # 秒精度（如 calamine 引擎输出 datetime64[s]）
            return series.astype("int64").astype("float64")
        else:
            raise ValueError(f"Unsupported datetime dtype: {series.dtype}")

    def get_value_from_name(self, var_name: str) -> tuple | None:
        """根据变量名获取值和格式（公共签名与返回口径保持不变）"""
        y_values, y_format, _x_from_xy = self._resolve_y(var_name)
        return y_values, y_format

    def update_time_correction(
        self,
        new_factor: float,
        new_offset: float,
        *,
        scene: bool = True,
        sync_min_xrange: bool = True,
    ):
        """更新时间修正参数（统一版：始终从 CurveInfo.original_index 重算）

        ``scene=False``（非活动页）只做数据层重算（setData / x_data / x_range /
        局部密度），X limits、vline bounds 与标记区 setRegion 这些场景写入留给
        切页时补建（设计文档 §6.7 时间修正落地顺序）。

        ``sync_min_xrange`` 只控制当前页的全局 minXRange 汇总。批量修正所有页时
        逐图传 ``False``，待全部页的局部密度都刷新后由协调者统一同步一次，避免
        读到半新半旧的跨页密度、也避免反复 setLimits。
        """
        pw = self.pw
        pw._suppress_pin_update = True
        try:
            old_factor = pw.factor
            old_offset = pw.offset
            pw.factor = new_factor
            pw.offset = new_offset
            logger.debug(
                "[TIME_CORR] update_time_correction: factor %.6g -> %.6g, "
                "offset %.6g -> %.6g, 影响曲线数=%d",
                old_factor, new_factor, old_offset, new_offset, len(pw.curves),
            )

            # 统一路径：遍历所有曲线，从 original_index 重算 x_data（消除反算精度问题）
            for var_name, ci in pw.curves.items():
                if ci.curve is None or ci.y_data is None:
                    continue
                if ci.original_index is not None:
                    new_x = pw.offset + pw.factor * ci.original_index
                else:
                    # 兜底：无 original_index 时用 arange 重建（不应发生）
                    logger.warning(
                        "[TIME_CORR] 曲线 %s 缺少 original_index，使用 arange 兜底", var_name
                    )
                    new_x = pw.offset + pw.factor * np.arange(
                        1, len(ci.y_data) + 1, dtype=np.float32
                    )
                # stepMode 透传：阶梯曲线在时间修正重算 x 后保持
                # step-post/step-pre 语义（'auto' → None = 直线）
                ci.curve.setData(
                    new_x, ci.y_data, stepMode=step_mode_for(ci.draw_mode)
                )
                ci.x_data = new_x
                ci.update_x_range()

            # 密度 = N / x跨度，随 factor 反比缩放；局部缓存必须随 x_data 一起刷新。
            # minXRange 实际读的是 plot_context._global_max_density，批量调用方传
            # sync_min_xrange=False，待所有页的局部密度都刷新后由协调者统一汇总一次。
            self._axis_manager._recalc_max_point_density()

            # 统一 X limits 计算：始终基于全局数据范围（loader.datalength / global_time_range），
            # 避免使用 per-plot 曲线长度导致与 reload/auto_range 路径不一致
            loader = (
                pw.plot_context.loader
                if pw.plot_context is not None
                and hasattr(pw.plot_context, "loader")
                else None
            )
            global_result = compute_global_x_limits(
                loader, factor=pw.factor, offset=pw.offset
            )
            if not scene:
                # 非活动页：场景写入全部延后（激活时按全局基准重建）
                pw.mark_dirty_for_activation()
                return
            if sync_min_xrange:
                # 必须放在 _set_x_limits_with_min_range 之前：当前页 limits 要按
                # 新全局密度判定 minXRange 扩张，而不是按上一轮的旧密度。
                main_window = pw.window()
                if main_window is not None:
                    cursor_sync = getattr(main_window, "cursor_sync_manager", None)
                    if cursor_sync is not None:
                        cursor_sync._sync_min_xrange()
            if global_result is not None:
                _, _, limits_xMin, limits_xMax = global_result
                self._axis_manager._set_x_limits_with_min_range(limits_xMin, limits_xMax)
            # 统一走 CursorManager 版本（含可见曲线过滤、NaN 保护与异常处理），
            # 避免与 plot_widget 转发路径行为不一致
            self.pw._cursor_manager._update_vline_bounds_from_data()
            if (
                pw.mark_region is not None
                and pw.plot_context
                and pw is pw.plot_context.plot_widgets[0].plot_widget
            ):
                old_min, old_max = pw.mark_region.getRegion()
                if old_factor != 0:
                    index_min = (old_min - old_offset) / old_factor
                    index_max = (old_max - old_offset) / old_factor
                    new_min = new_offset + new_factor * index_min
                    new_max = new_offset + new_factor * index_max
                    # 用 with 持有 QSignalBlocker，确保阻塞覆盖 setRegion 全过程，
                    # 避免临时对象被提前回收导致 sigRegionChanged 触发递归同步
                    with QSignalBlocker(pw.mark_region):
                        pw.mark_region.setRegion([new_min, new_max])
                        pw.plot_context.sync_mark_regions(pw.mark_region)
        finally:
            if pw.plot_context is not None:
                if not getattr(pw, "_is_being_destroyed", False):
                    pw.plot_context.request_mark_stats_refresh()
            pw._suppress_pin_update = False

    def _safe_clear_plot_items(self, *, strict: bool = False):
        """安全地清理所有 plot items；strict 模式不得吞掉逐项清理异常。"""
        pw = self.pw
        if not hasattr(pw, "plot_item") or pw.plot_item is None:
            return

        if strict:
            self._clear_items_from_scene(pw.plot_item, strict=True)
        else:
            safe_qt_op(lambda: self._clear_items_from_scene(pw.plot_item))

    # ========================================================================
    # 失效占位（方案 B2）：demote / 复活
    # ========================================================================

    def _consume_invalid_ref(self, var_name: str):
        """复活取出：从 invalid_curves 原子移除并返回该占位引用（无则 None）。

        三个复活入口（add_variable_to_plot / plot_variable 首绘 /
        add_variables_to_plot 批量）共用，保证"从占位侧移除→加入 curves 侧"
        的原子性与同名不重复不变量。
        """
        pw = self.pw
        invalid = getattr(pw, "invalid_curves", None)
        if not invalid or var_name not in invalid:
            return None
        return invalid.pop(var_name)

    def demote_to_invalid(
        self, var_name: str, color: str, visible_preference: bool = True,
        *, display_name: str | None = None,
        factor: float | None = None, offset: float | None = None,
        symbol_policy: str | None = None,
        line_preset: str | None = None,
    ) -> None:
        """把不可绘制的变量降级为失效占位（reload / 模板应用调用）。

        仅当变量确认不可绘制（不存在 / ``df_validity == INVALID``）时调用：
        从 ``curves`` 移除条目（若有）→ 存入 ``invalid_curves``。不建
        PlotDataItem、不写场景。reload 场景下曲线项已被 ``_safe_clear_plot_items``
        + ``curves.clear()`` 清掉，demote 在重建循环内按 saved_state 的
        color/visible 落 dict，时序自洽。逐条不 emit curves_changed（防循环内
        信号回环），由调用方在收尾统一补发（§4.5）。

        编辑器强化轮 D6：display_name/factor/offset 显式传入优先（reload
        场景曲线已清空，靠 saved_state 接力）；缺省时从仍在 curves 里的
        旧 ci 捕获（模板应用场景），再缺省落默认值。
        """
        pw = self.pw
        invalid = pw.invalid_curves
        # 开发期不变量断言：同名不可同时在两侧
        assert not (var_name in pw.curves and var_name in invalid), (
            f"变量 {var_name} 同时在 curves 与 invalid_curves"
        )
        old_ci = pw.curves.get(var_name)
        if display_name is None:
            display_name = old_ci.display_name if old_ci is not None else ""
        if factor is None:
            factor = old_ci.factor if old_ci is not None else 1.0
        if offset is None:
            offset = old_ci.offset if old_ci is not None else 0.0
        if symbol_policy is None:
            symbol_policy = (
                old_ci.symbol_policy if old_ci is not None else SYMBOL_POLICY_AUTO
            )
        if line_preset is None:
            line_preset = (
                getattr(old_ci, "line_preset", LINE_PRESET_AUTO)
                if old_ci is not None else LINE_PRESET_AUTO
            )
        line_preset = line_preset or LINE_PRESET_AUTO
        if var_name in pw.curves:
            # 非 reload 场景（模板应用）可能曲线仍在：先轻量移除
            self._remove_single_curve_light(var_name)
        invalid[var_name] = InvalidCurveRef(
            var_name=var_name,
            color=color or "gray",
            visible_preference=bool(visible_preference),
            display_name=display_name,
            factor=factor,
            offset=offset,
            symbol_policy=symbol_policy,
            line_preset=line_preset,
        )
        # F4：删曲线后按剩余可见集合收缩 Y limits（模板 scene 混有 demote
        # 的格子；reload/隐藏页在批量窗口内由收尾统一重算，此处跳过）
        if not getattr(pw, "_batch_adding", False):
            mcm = getattr(pw, "_multi_curve_manager", None)
            if mcm is not None:
                try:
                    mcm._update_axes_for_multi_curve(allow_y_expand=False)
                except Exception:
                    logger.debug(
                        "demote 后 Y 范围重算失败: %s", var_name, exc_info=True
                    )
        logger.debug(
            "[INVALID] demote_to_invalid: var=%s, color=%s, visible_pref=%s",
            var_name, color, visible_preference,
        )

    def _plot_item_candidates(self, plot_item):
        """场景与 PlotItem/ViewBox 注册表的并集，包含已离场景的孤儿项。"""
        scene = plot_item.scene()
        registries = (
            plot_item.items,
            plot_item.dataItems,
            plot_item.curves,
            getattr(plot_item.vb, "addedItems", ()),
        )
        candidates = list(plot_item.items)
        for registry in registries[1:]:
            candidates.extend(registry)
        if scene is not None:
            candidates.extend(scene.items())
        return list(dict.fromkeys(candidates))

    def _clear_items_from_scene(self, plot_item, *, strict: bool = False):
        """清理场景与注册表中的 plot item；strict 模式将异常交给事务回滚。"""
        current_scene = plot_item.scene()
        for item in self._plot_item_candidates(plot_item):
            if strict:
                self._clear_single_item(item, current_scene, plot_item)
            else:
                safe_qt_op(
                    lambda: self._clear_single_item(item, current_scene, plot_item)
                )

    def _clear_single_item(self, item, current_scene, plot_item):
        """清理单个 plot item"""
        item_scene = item.scene()
        registries = (
            plot_item.items,
            plot_item.dataItems,
            plot_item.curves,
            getattr(plot_item.vb, "addedItems", ()),
        )
        registered = any(item in registry for registry in registries)
        if item_scene is not None and item_scene is not current_scene:
            return
        if item_scene is None and not registered:
            return
        should_remove = False
        if hasattr(item, "getData") and hasattr(item, "opts"):
            if not hasattr(item, "setLabel"):
                should_remove = True
                if hasattr(item, "_cached_pen_key"):
                    delattr(item, "_cached_pen_key")
                if hasattr(item, "_has_symbols"):
                    delattr(item, "_has_symbols")
                try:
                    item.clear()
                except Exception:
                    logger.debug("清理 plot item.clear() 异常", exc_info=True)
        if should_remove:
            # 必须走 PlotItem.removeItem：仅 scene.removeItem 会遗留
            # items/dataItems/curves 与 ViewBox.addedItems 注册表。
            if item in plot_item.items:
                plot_item.removeItem(item)
            elif registered:
                # 兼容已从 items 掉队、却仍卡在其余注册表的损坏状态。
                plot_item.vb.removeItem(item)
                for registry in registries:
                    if item in registry:
                        registry.remove(item)
                plot_item.updateDecimation()
                plot_item.updateParamList()
            elif item_scene is current_scene:
                current_scene.removeItem(item)

    def _clear_plot_data(self, clear_invalid: bool = False, *, strict: bool = False):
        """清除绘图数据（统一版：仅操作 curves 字典）

        ``clear_invalid`` 为 True 时连带清 ``invalid_curves`` 占位（用户显式
        清空 / 模板完整还原）；缺省 False 保留占位（reload 跨清空存活）。
        ``strict=True`` 供 Shift 替换使用：清空失败必须向上抛，禁止吞掉异常
        后把新曲线叠到未清干净的旧图上；调用方负责恢复替换前快照。
        """
        pw = self.pw
        try:
            cleared_count = len(pw.curves)
            previous_plot_items = (
                {
                    item for item in self._plot_item_candidates(pw.plot_item)
                    if isinstance(item, pg.PlotDataItem)
                }
                if pw.plot_item is not None else set()
            )
            pw._clear_cursor_items(hide_only=False)
            self._safe_clear_plot_items(strict=strict)
            if strict:
                plot_item = pw.plot_item
                registries = (
                    plot_item.items,
                    plot_item.dataItems,
                    plot_item.curves,
                    getattr(plot_item.vb, "addedItems", ()),
                )
                leftovers = [
                    item for item in previous_plot_items
                    if item.scene() is not None
                    or any(item in registry for registry in registries)
                ]
                if leftovers:
                    raise RuntimeError(
                        f"严格清空仍有 {len(leftovers)} 个旧曲线项留在场景或注册表"
                    )
            pw.axis_y.setLabel(text="")
            pw.update_legend_label("channel name")

            for var_name, ci in pw.curves.items():
                if ci.curve is not None:
                    curve = ci.curve
                    if hasattr(curve, "_cached_pen_key"):
                        delattr(curve, "_cached_pen_key")
                    if hasattr(curve, "_has_symbols"):
                        delattr(curve, "_has_symbols")
                    try:
                        curve.clear()
                    except Exception:
                        logger.debug("清理曲线时异常: %s", var_name)

            pw.curves.clear()
            if clear_invalid:
                invalid = getattr(pw, "invalid_curves", None)
                if invalid:
                    invalid.clear()
            pw.current_color_index = 0
            logger.debug("[CLEAR] _clear_plot_data: 已清除 %d 条曲线", cleared_count)

            self._axis_manager._recalc_max_point_density()
            if not getattr(pw, "_is_updating_data", False):
                main_window = pw.window()
                if main_window is not None and hasattr(main_window, "cursor_sync_manager"):
                    main_window.cursor_sync_manager._sync_min_xrange()

            # 本图已无曲线：游标域回到全局数据域，而不是放开成无界
            self._axis_manager.apply_cursor_x_domain()
        except Exception:
            if strict:
                logger.warning("严格清理绘图数据失败", exc_info=True)
                raise
            logger.debug("清理绘图数据时异常", exc_info=True)

    def clear_plot_item(self, clear_invalid: bool = False, *, strict: bool = False):
        """清除绘图项

        ``clear_invalid`` 语义见 ``_clear_plot_data``：reload 不传（占位存活），
        模板应用 / 用户显式清空传 True（完整还原，不留孤儿占位）。
        ``strict`` 仅 Shift 替换开启，语义见 ``_clear_plot_data``。
        """
        self._axis_manager._reset_plot_limits()
        self._clear_plot_data(clear_invalid=clear_invalid, strict=strict)

    # ========================================================================
    # 变量移除（权威实现，设计文档 §3.5）
    # ========================================================================

    def _remove_single_curve_light(self, var_name: str) -> bool:
        """轻量移除单条曲线（removeItem + del curves，不含刷新链）"""
        pw = self.pw
        if var_name not in pw.curves:
            return False
        ci = pw.curves[var_name]
        if ci.curve is not None:
            try:
                if ci.curve.scene() is not None:
                    pw.plot_item.removeItem(ci.curve)
            except RuntimeError:
                logger.debug("曲线 C++ 对象已销毁，跳过 removeItem: %s", var_name)
        del pw.curves[var_name]
        return True

    def _post_remove_refresh(self):
        """变量移除后的统一完整刷新链（单量/批量共用，与编辑器原删除逻辑逐条对齐）"""
        pw = self.pw
        pw._update_header_for_curves()
        pw._update_vline_bounds_from_data()
        if pw.vline.isVisible():
            pw.update_cursor_label()
        if not pw.curves:
            # D4（review M1）：移除末变量使本子图清空 → 自动解锁+播报
            # （与 clear_current_plot 同族；批量移除共用此刷新链）
            win = pw.window() if hasattr(pw, "window") else None
            unlock = getattr(win, "set_x_axis_locked", None)
            if unlock is not None:
                unlock(False, reason="末变量已移除")
            pw.current_color_index = 0
            # 先重置 Y 轴范围（与 clear_plot_item 顺序一致：先 reset 再 clear）
            pw._reset_plot_limits()
            # 完全清除对象池，避免复用异常状态的 items
            pw._clear_cursor_items(hide_only=False)
            pw._safe_clear_plot_items()
        else:
            # 剩余曲线：重算 Y limits，使「最大可调范围」随可见集合收缩，
            # 不残留已删曲线的旧值（否则可缩放到已无数据的区间）。
            # 删除未新增可见数据 → 禁扩张，视野保持原值。
            # 若剩余曲线全部被隐藏，_update_axes_for_multi_curve 内部提前
            # 返回，limits 保持原值；重新显示任一曲线时会重算。
            pw._update_axes_for_multi_curve(allow_y_expand=False)
        pw._recalc_max_point_density()
        main_window = pw.window()
        if main_window is not None and hasattr(main_window, "cursor_sync_manager"):
            main_window.cursor_sync_manager._sync_min_xrange()

    def remove_variable_from_plot(
        self, var_name: str, *, emit_changed: bool = True
    ) -> bool:
        """从 plot 移除单个变量（legend 移动拖拽专用：完整刷新链 + 条件 emit）

        emit_changed 为 True 且曲线集合实际变化时发射 curves_changed
        （与项目其他 emit 站点一致的无条件发射），联动编辑器/搜索栏增量刷新。
        """
        pw = self.pw
        if not self._remove_single_curve_light(var_name):
            return False
        self._post_remove_refresh()
        if emit_changed:
            pw.curves_changed.emit()
        return True

    def remove_variables_from_plot(self, var_names: list[str]) -> list[str]:
        """批量移除变量（编辑器多选删除/清空专用）

        内部逐个执行轻量删除（removeItem + del curves），末尾统一执行一次
        完整刷新链；不 emit curves_changed（由调用方按需触发，防信号回环）。
        保持编辑器多选删除的现有性能特征（N 选删除 = 1 次全量刷新）。

        两侧都查（§6.3）：变量名可能命中 curves（真实曲线）或 invalid_curves
        （失效占位）——编辑器"删除选中"须能销毁占位资产。

        Returns:
            实际删除成功的变量名列表
        """
        pw = self.pw
        invalid = getattr(pw, "invalid_curves", None)
        removed: list[str] = []
        for var_name in var_names or []:
            if self._remove_single_curve_light(var_name):
                removed.append(var_name)
            elif invalid is not None and var_name in invalid:
                del invalid[var_name]
                removed.append(var_name)
        if removed:
            self._post_remove_refresh()
        return removed

    def reset_plot(self, index_xMin: float, index_xMax: float):
        """重置绘图"""
        pw = self.pw

        # D4：清除绘图/移除末变量会重置数据域，冻结的 X 数值失效 →
        # 自动解锁+播报。逐子图触发，set_x_axis_locked 同状态 no-op 不重复播报
        win = pw.window() if hasattr(pw, "window") else None
        unlock = getattr(win, "set_x_axis_locked", None)
        if unlock is not None:
            unlock(False, reason="绘图已重置")

        pw.plot_item.setLimits(xMin=None, xMax=None)
        pw.plot_item.setLimits(yMin=None, yMax=None)

        # 优先用全局 oracle（compute_global_x_limits）落 limits/range：入参 index
        # 在 MDF 下已是时间，再乘 factor 会双重换算，且 per-plot limits 偏窄
        # 会让后续 XLink 同步被钳制。oracle 不可用时保留原 index 逻辑。
        global_limits = None
        if hasattr(self._axis_manager, "_global_x_limits"):
            global_limits = self._axis_manager._global_x_limits()

        if global_limits is not None:
            xMin = float(global_limits[0])
            xMax = float(global_limits[1])
            limits_xMin = float(global_limits[2])
            limits_xMax = float(global_limits[3])
            self._axis_manager._set_x_limits_with_min_range(limits_xMin, limits_xMax)
            pw.view_box.setXRange(xMin, xMax, padding=DEFAULT_PADDING_VAL_X)
        else:
            xMin = float(pw.offset + pw.factor * index_xMin)
            xMax = float(pw.offset + pw.factor * index_xMax)

            if not (np.isnan(xMax) or np.isinf(xMax)):
                xMin, xMax = self._axis_manager._get_safe_x_range(xMin, xMax)

                # 先设 limits
                padding_xVal = DEFAULT_PADDING_VAL_X
                limits_xMin = xMin - padding_xVal * (xMax - xMin)
                limits_xMax = xMax + padding_xVal * (xMax - xMin)
                self._axis_manager._set_x_limits_with_min_range(limits_xMin, limits_xMax)
                # 再设 range
                pw.view_box.setXRange(xMin, xMax, padding=DEFAULT_PADDING_VAL_X)

        pw.view_box.setYRange(0, 1, padding=DEFAULT_PADDING_VAL_Y)
        # 游标域回到全局数据域（按当前 factor/offset 现算）。这里曾经是
        # _set_vline_bounds([None, None])：无界会让空 plot 的游标能拖到数据之外。
        self._axis_manager.apply_cursor_x_domain()
        pw._clear_cursor_items(hide_only=False)
        self._safe_clear_plot_items()
        pw.axis_y.setLabel(text="")
        pw.update_legend_label("channel name")

        pw.curves.clear()
        pw.current_color_index = 0
