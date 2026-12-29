"""零 Qt 变量数据准备核心（从 plot_data_manager 迁出，R-14）。

不含 QWidget / loader / Page 引用，也不导入 PySide6 / pyqtgraph：
- 后台 worker（``PlotAddWorker``）可直接导入本模块而无需依赖 UI widget 模块；
- ``tests/unit/core/`` 可在无 ``QApplication`` 的环境下直接单测全部准备分支；
- ``plot_data_manager.py`` 保留同名 re-export，兼容既有导入与 patch 点。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.core.config import _evaluate_float32_safety, is_grouped_loader
from src.core.data_types import DRAW_MODE_AUTO, decide_draw_mode
from src.core.logger import get_logger

logger = get_logger("core.variable_data")


@dataclass
class PreparedVariableData:
    """纯数据准备结果（Phase 2 2B-1 / 计划 §3.2）。

    不含 QWidget/loader/Page 引用，可跨线程经 Qt queued signal 传递：
    worker 只填字段；缓存写入（value_cache/_enum_text_maps）由 UI 线程提交时
    通过 PlotDataManager._commit_formatted_cache 按同步顺序执行。
    """

    var_name: str
    ok: bool = False
    error_msg: str = ""
    # 写 value_cache 的原始值（保持同步类型：pd.Series / ndarray）
    y_values: Any = None
    y_format: str = ""
    # 最终 plot 用 y（dtype 转换/哨兵替换/全 NaN 检查之后）
    y_array: np.ndarray | None = None
    # loader 返回的时间轴，长度与 y_array 严格一致
    x_array: np.ndarray | None = None
    # 枚举文本映射（UI 提交写 _enum_text_maps）
    text_map: dict | None = None
    unit: str = ""
    # decide_draw_mode(meta, y_format) 结果，提交时替代 decide_initial_draw_mode
    draw_mode: str = DRAW_MODE_AUTO
    float32_safe: bool = False
    abs_max: float | None = None
    from_value_cache: bool = False
    # 同步 _format_raw_values 曾成功写缓存（即使后续 all-NaN 等判定失败）
    cache_write: bool = False
    n_points: int = 0
    approx_bytes: int = 0
    # 错误分类："" | "invalid" | "loader_closed" | "exception"（stale 判定辅助）
    error_kind: str = ""


def _datetime_to_unix_seconds(series: Any) -> Any:
    """将 datetime Series 转换为 Unix 时间戳（秒，float64 精度）。"""
    dtype_str = str(series.dtype)
    if "ns" in dtype_str:
        return (series.astype("int64") / 10 ** 9).astype("float64")
    elif "us" in dtype_str:
        return (series.astype("int64") / 10 ** 6).astype("float64")
    elif "ms" in dtype_str:
        return (series.astype("int64") / 10 ** 3).astype("float64")
    elif "[s]" in dtype_str:
        return series.astype("int64").astype("float64")
    else:
        raise ValueError(f"Unsupported datetime dtype: {series.dtype}")


def _format_raw_values_pure(
    var_name: str,
    raw_values,
    text_map,
    time_channels_info: dict | None,
) -> tuple[Any, str | None, bool, dict | None]:
    """_format_raw_values 的纯逻辑部分（不触碰 pw / 缓存）。

    Returns:
        (y_values, y_format, wrote_cache, enum_text_map)
        wrote_cache=True 表示同步路径此时会写入 value_cache（text_map 时同时
        写入 _enum_text_maps），即使后续 _prepare_plot_data_ex 因 all-NaN 等
        判定失败，该副作用也应保持一致（复审 N4）。
    """
    import pandas as pd

    if text_map:
        return raw_values, "enum", True, text_map

    dtype_kind = raw_values.dtype.kind
    y_values = None
    y_format = "number"

    if dtype_kind in "iuf":
        y_values = raw_values
    elif dtype_kind == "b":
        y_values = raw_values.astype(np.int32)
    elif time_channels_info and var_name in time_channels_info:
        fmt = time_channels_info[var_name]
        try:
            if fmt.startswith("%H:%M:%S"):
                times = pd.to_datetime(raw_values, format=fmt, errors="coerce")
                today = pd.Timestamp.today().normalize()
                time_deltas = times - times.dt.normalize()
                dt_values = today + time_deltas
                y_values = _datetime_to_unix_seconds(dt_values)
                y_format = "s"
            else:
                dt_values = pd.to_datetime(raw_values, format=fmt, errors="coerce")
                y_values = _datetime_to_unix_seconds(dt_values)
                y_format = "date"
        except (ValueError, TypeError):
            return None, None, False, None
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
                return None, None, False, None
        else:
            return None, None, False, None

    if y_values is None:
        return None, None, False, None
    return y_values, y_format, True, None


def _resolve_draw_mode_from_loader(loader, var_name: str, y_format: str = "") -> str:
    """按 loader 元数据判定绘制方式（与 decide_initial_draw_mode 逐字同口径）。

    提交路径直接用 PreparedVariableData.draw_mode，不再重跑本函数；
    仅在准备阶段调用一次（元数据无锁快路径）。
    """
    try:
        get_meta = getattr(loader, "get_metadata", None)
        if get_meta is None:
            return DRAW_MODE_AUTO
        meta = get_meta(var_name)
    except Exception:
        return DRAW_MODE_AUTO
    return decide_draw_mode(meta, y_format or "")


def _get_x_data_for_variable(y_len: int) -> np.ndarray:
    return np.arange(1, y_len + 1, dtype=np.float32)


def _get_x_for_xy_loader_pure(
    loader, var_name: str, expected_len: int | None = None
):
    """value_cache 命中时只为 x 取数（与 PlotDataManager._get_x_for_xy_loader 同口径）。"""
    get_var_time = getattr(loader, "get_var_time_array", None)
    if callable(get_var_time):
        return get_var_time(var_name, expected_len=expected_len)
    get_gi = getattr(loader, "get_var_group_index", None)
    get_time = getattr(loader, "get_group_time_array", None)
    if callable(get_gi) and callable(get_time):
        group_index = get_gi(var_name)
        return get_time(group_index)
    x_array, _, _, _ = loader.get_xy_arrays(var_name)
    return x_array


def _resolve_y_pure(
    loader,
    var_name: str,
    *,
    time_channels_info: dict | None,
    data_frame,
    cached_y: tuple | None,
) -> tuple[Any, str | None, Any, bool, dict | None, str]:
    """y 值解析纯逻辑（不写 value_cache/_enum_text_maps，不触碰 pw）。

    Returns:
        (y_values, y_format, x_from_xy, wrote_cache, enum_text_map, unit)
    """
    import pandas as pd

    if cached_y is not None:
        y_values, y_format = cached_y
        return y_values, y_format, None, False, None, ""

    get_xy_arrays = getattr(loader, "get_xy_arrays", None) if loader is not None else None
    if callable(get_xy_arrays):
        x_array, raw_y, unit, text_map = get_xy_arrays(var_name)
        raw_values = pd.Series(raw_y, name=var_name)
        y_values, y_format, wrote, enum_map = _format_raw_values_pure(
            var_name, raw_values, text_map, time_channels_info
        )
        return y_values, y_format, x_array, wrote, enum_map, unit

    if is_grouped_loader(loader):
        raw_values = loader.get_series(var_name)
    else:
        raw_values = data_frame[var_name]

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

    y_values, y_format, wrote, enum_map = _format_raw_values_pure(
        var_name, raw_values, text_map, time_channels_info
    )
    return y_values, y_format, None, wrote, enum_map, ""


def prepare_xy_core(
    loader,
    var_name: str,
    *,
    time_channels_info: dict | None = None,
    cached_y: tuple | None = None,
    data_frame=None,
) -> PreparedVariableData:
    """纯准备核心（Phase 2 2B-1 / 计划 §6.2）：不接收 pw、不写 UI 缓存。

    与同步 _prepare_plot_data_ex 共用同一套规则/文案：value_cache 命中走
    cached_y（x 经 loader 时间缓存读取，不读 y）；冷路径走 get_xy_arrays；
    非 xy loader 回退 get_series/pw.data + get_value_from_name 的原序列完全
    保留（由调用方传入 data_frame）。输出 PreparedVariableData 携带最终
    plot 用 x/y/dtype/float32_safe/abs_max 与 draw_mode。
    """
    import pandas as pd

    time_info = time_channels_info or {}
    from_cache = cached_y is not None
    # 记录格式化阶段已产生的缓存副作用（即使后续失败也要对齐同步缓存语义）
    fmt_y_values: Any = None
    fmt_y_format = ""
    fmt_write = False
    fmt_text_map: dict | None = None
    try:
        y_values, y_format, x_from_xy, wrote, enum_map, unit = _resolve_y_pure(
            loader,
            var_name,
            time_channels_info=time_info,
            data_frame=data_frame,
            cached_y=cached_y,
        )
        fmt_y_values = y_values
        fmt_y_format = y_format or ""
        fmt_write = bool(wrote)
        fmt_text_map = enum_map

        def _invalid(message: str) -> PreparedVariableData:
            return PreparedVariableData(
                var_name=var_name,
                ok=False,
                error_msg=message,
                y_values=fmt_y_values,
                y_format=fmt_y_format if (wrote or from_cache) else "",
                text_map=fmt_text_map,
                from_value_cache=from_cache,
                cache_write=fmt_write,
                error_kind="invalid",
            )

        if y_values is None or len(y_values) == 0:
            return _invalid(f"变量 {var_name} 没有有效数据")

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
            return _invalid(f"变量 {var_name} 的数据全为无效值")

        # x 解析：带 get_xy_arrays 的 loader 冷路径随 y 一次取到 x；value_cache
        # 命中/仅缺 x 时走时间缓存（不重读 y）；其余 loader 完全沿用原回退口径。
        if x_from_xy is not None:
            x_array = x_from_xy
        elif callable(getattr(loader, "get_xy_arrays", None)):
            try:
                x_array = _get_x_for_xy_loader_pure(
                    loader, var_name, expected_len=len(y_array)
                )
            except KeyError:
                x_array = _get_x_data_for_variable(len(y_array))
        elif (
            loader is not None
            and hasattr(loader, "get_value_from_name")
        ):
            try:
                x_array, _, _, _ = loader.get_value_from_name(var_name)
            except KeyError:
                x_array = _get_x_data_for_variable(len(y_array))
        else:
            x_array = _get_x_data_for_variable(len(y_array))
        if len(x_array) != len(y_array):
            logger.warning(
                "变量 %s 的时间轴长度(%d)与样本长度(%d)不匹配，已跳过绘制以避免时间错位",
                var_name,
                len(x_array),
                len(y_array),
            )
            return _invalid(
                f"变量 {var_name} 的时间轴与数据长度不匹配（x={len(x_array)}, y={len(y_array)}）"
            )

        if sentinel_replaced or conversion_fallback:
            float32_safe_plot, abs_max_plot = _evaluate_float32_safety(y_array)
        else:
            float32_safe_plot, abs_max_plot = float32_safe, abs_max

        draw_mode = _resolve_draw_mode_from_loader(loader, var_name, y_format or "")
        n_points = int(len(y_array))
        approx_bytes = int(y_array.nbytes + (x_array.nbytes if x_array is not None else 0))
        return PreparedVariableData(
            var_name=var_name,
            ok=True,
            y_values=fmt_y_values,
            y_format=fmt_y_format,
            y_array=y_array,
            x_array=x_array,
            text_map=fmt_text_map,
            unit=unit,
            draw_mode=draw_mode,
            float32_safe=float32_safe_plot,
            abs_max=abs_max_plot,
            from_value_cache=from_cache,
            cache_write=fmt_write,
            n_points=n_points,
            approx_bytes=approx_bytes,
        )
    except Exception as e:
        closed = bool(getattr(loader, "_closed", False))
        kind = "loader_closed" if closed else "exception"
        if isinstance(e, KeyError) and "已关闭" in str(e):
            kind = "loader_closed"
        logger.warning("准备绘图数据时出错: %s", e, exc_info=True)
        return PreparedVariableData(
            var_name=var_name,
            ok=False,
            error_msg=f"处理数据时出错: {str(e)}",
            y_values=fmt_y_values,
            y_format=fmt_y_format if (fmt_write or from_cache) else "",
            text_map=fmt_text_map,
            from_value_cache=from_cache,
            cache_write=fmt_write,
            error_kind=kind,
        )
