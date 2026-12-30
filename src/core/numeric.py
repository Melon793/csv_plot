"""float32 安全表示范围与精度护栏检测（R-15 自 src/core/config.py 拆出）

numpy / pandas 必须继续保留在**函数内惰性 import**：独立导入本模块不得拉起
numpy / pandas（冷启动与打包守卫依赖这条）。
本模块不得 import src.core.config，也不导入任何兄弟子模块。
"""

from __future__ import annotations

from typing import Any

FLOAT32_REPRESENTABLE_MAX = 3.4028234663852886e+38

# —— float32 下转换的**精度**护栏（全仓审查 P1-8）——
# 只判「能不能表示」不够：float32 尾数 24 位，量级越大间距越粗。
# epoch 秒（~1.7e9）下转换后间距约 128 s，毫秒时间戳会被整体抹平成同一秒 ——
# 数值仍在范围内、不报错，但用户看到的读数已经错位。故下转换前还要确认
# 舍入间距不吃掉数据自身的分辨率。
FLOAT32_EXACT_INTEGER_MAX = float(2 ** 24)  # float32 能连续精确表示的整数上限
FLOAT32_ULP_GUARD_MARGIN = 4.0  # 要求 ulp 至少比全列最小间隔小 4 倍


def _min_positive_gap(values) -> "float | None":
    """计算全列不同取值之间的最小正间距（= 数据自身的分辨率）。

    返回 ``None`` 表示列里只有一个取值（常量列）—— 没有「间距」可言，
    此时只要该值本身能精确表示就可以下转换。
    """
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    uniq = np.unique(arr)
    if uniq.size < 2:
        return None
    return float(np.diff(uniq).min())


def _float32_spacing_preserves_resolution(arr, abs_max: float) -> bool:
    """float32 在该量级上的间距，是否不吃掉数据自身的分辨率。

    判据：``ulp(abs_max) * FLOAT32_ULP_GUARD_MARGIN <= 全列最小正间距``。
    常量列没有间距可言，改为要求该值在 float32 下**逐位精确**。
    """
    import numpy as np

    if abs_max == 0.0:
        return True
    ulp = float(np.spacing(np.float32(abs_max)))
    if not np.isfinite(ulp) or ulp <= 0:
        return False

    gap = _min_positive_gap(arr)
    if gap is None:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return False
        value = float(finite[0])
        return float(np.float32(value).astype(np.float64)) == value
    return ulp * FLOAT32_ULP_GUARD_MARGIN <= gap


def evaluate_float32_safety(values: Any) -> tuple[bool, float | None]:
    """
    判断数值是否能安全表示为 float32。

    两层判据（全仓审查 P1-8）：
    1. **能表示** —— 绝对值最大值不超过 float32 上界；
    2. **不丢分辨率** —— float32 在该量级的间距不会抹掉数据自身的最小正间距。
       只看第 1 条会漏掉真正危险的场景：epoch 秒（~1.7e9）的 float32 间距约
       128 s，毫秒时间戳下转换后被整体抹平，数值不溢出、不报错，读数却错了。

    参数:
        values: pandas Series、NumPy 数组或其它可迭代的数值序列。

    返回:
        tuple[bool, float | None]: (是否安全、绝对值最大值)
            当数据中不存在有限值时，绝对值最大值为 None。
    """
    if values is None:
        return False, None

    import numpy as np
    import pandas as pd

    try:
        if not isinstance(values, (np.ndarray, pd.Series, list, tuple)):
            values = tuple(values)
        integer_source = values
        source_kind = getattr(getattr(integer_source, "dtype", None), "kind", "")
        if source_kind and source_kind in "iu":
            if integer_source.size:
                integer_abs_max = max(
                    abs(int(integer_source.min())), abs(int(integer_source.max()))
                )
                if integer_abs_max > 2**53:
                    return False, float(integer_abs_max)
        has_large_object_integer = source_kind in ("", "O") and any(
            isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53
            for value in integer_source
        )
        if isinstance(values, np.ndarray):
            # 快速路径：已经是 numpy 数组，避免冗余 float64 拷贝
            if values.dtype == np.float32:
                if values.size == 0:
                    return True, 0.0
                # float32 输入：只需检查是否有 inf/nan
                finite_mask = np.isfinite(values)
                if not finite_mask.any():
                    return False, None
                abs_max = float(np.max(np.abs(values[finite_mask])))
                # float32 值必然 <= FLOAT32_REPRESENTABLE_MAX，且本身就是
                # float32 表示 → 不存在进一步的下转换损失
                return abs_max <= FLOAT32_REPRESENTABLE_MAX, abs_max
            elif values.dtype == np.float64:
                if values.size == 0:
                    return True, 0.0
                finite_mask = np.isfinite(values)
                if not finite_mask.any():
                    return False, None
                abs_max = float(np.max(np.abs(values[finite_mask])))
                if abs_max > FLOAT32_REPRESENTABLE_MAX:
                    return False, abs_max
                # 整数型取值（kind 是 f 但值都是整数）量级超过 float32 的连续
                # 整数上限时同样会被抹平，统一交给间距判据
                # 大整数即使间距很大，单个值也可能落在 float32 两个可表示值之间。
                finite_values = values[finite_mask]
                large_ints = finite_values[
                    (np.abs(finite_values) > FLOAT32_EXACT_INTEGER_MAX)
                    & (finite_values == np.trunc(finite_values))
                ]
                if large_ints.size and not np.array_equal(
                    large_ints, large_ints.astype(np.float32).astype(np.float64)
                ):
                    return False, abs_max
                return (
                    _float32_spacing_preserves_resolution(finite_values, abs_max),
                    abs_max,
                )
            else:
                # 其他 dtype（int 等），转 float64 检查
                arr = values.astype(np.float64)
        elif isinstance(values, pd.Series):
            arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
        else:
            try:
                arr = np.asarray(values, dtype=np.float64)
            except (ValueError, TypeError, OverflowError):
                arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(
                    dtype=np.float64
                )
    except Exception:
        return False, None

    if arr.size == 0:
        return True, 0.0

    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return False, None

    finite_values = arr[finite_mask]
    abs_max = float(np.max(np.abs(finite_values)))
    if abs_max > FLOAT32_REPRESENTABLE_MAX or has_large_object_integer:
        return False, abs_max
    large_ints = finite_values[
        (np.abs(finite_values) > FLOAT32_EXACT_INTEGER_MAX)
        & (finite_values == np.trunc(finite_values))
    ]
    if large_ints.size and not np.array_equal(
        large_ints, large_ints.astype(np.float32).astype(np.float64)
    ):
        return False, abs_max
    return _float32_spacing_preserves_resolution(finite_values, abs_max), abs_max

# 兼容别名：既有调用点与测试仍按私有名从 src.core.config 导入
_evaluate_float32_safety = evaluate_float32_safety
