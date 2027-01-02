"""ColbinLazyLoader —— 基于 COLBIN 列式缓存的惰性 CSV 数据加载器。

数据在加载阶段已被转换为 ``data.colbin`` + ``meta.json``；本类只常驻内存
元数据，列数据按需读取并经 :class:`ColumnCache` 做线程安全的 LRU 缓存。
它不提供全局 DataFrame（``df`` 恒为 ``None``），属于 ``is_lazy_loader``
语义，但不像 MDF/BLF 那样按组组织（``is_grouped_loader`` 为 ``False``）。
"""

from __future__ import annotations

import json
import os
import threading

import numpy as np
import pandas as pd

from src.data._column_cache import ColumnCache
from src.data.colbin_converter import (
    COLBIN_FILENAME,
    COLBIN_MAGIC,
    META_FILENAME,
    read_colbin_column_raw,
)
from src.data.metadata import UNKNOWN, VarMetadata
from src.data.temp_cache_dir import TempCacheDir


class ColbinLazyLoader:
    """惰性列式 CSV 加载器（列数据按需从 ``data.colbin`` 读取）。"""

    LOADER_TYPE = "csv_lazy"
    IS_LAZY = True
    # float32 能精确表示的连续整数上界（2^24）。超过此行数的时间轴索引
    # 会自动升级为 float64，避免索引被静默抹平。
    _FLOAT32_EXACT_INT_MAX = 16_777_216

    def __init__(
        self,
        src_path: str,
        cache_dir: TempCacheDir,
        *,
        max_cache_bytes: int | None = None,
    ):
        # 并发锁与生命周期状态必须先于任何可能抛异常的步骤初始化：
        # 构造中途失败时 __del__ -> close() 仍会执行，若属性缺失会二次抛错。
        self._access_lock = threading.RLock()
        self._closed = False
        self._cache = ColumnCache(max_bytes=max_cache_bytes)
        self._cache_dir = cache_dir
        self._path = str(src_path)

        cache_root = cache_dir.path()
        self._colbin_path = os.path.join(cache_root, COLBIN_FILENAME)
        meta_path = os.path.join(cache_root, META_FILENAME)

        if not os.path.exists(self._colbin_path):
            raise FileNotFoundError(f"COLBIN 数据文件不存在: {self._colbin_path}")
        with open(self._colbin_path, "rb") as fh:
            magic = fh.read(len(COLBIN_MAGIC))
        if magic != COLBIN_MAGIC:
            raise ValueError("无效的 COLBIN 文件头（魔数不匹配）")

        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"COLBIN 元数据文件不存在: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)

        self._rows = int(meta.get("rows", 0) or 0)
        self._var_names_all = list(meta.get("var_names_all", []) or [])
        self._var_names = list(meta.get("var_names", []) or [])
        self._units = dict(meta.get("units", {}) or {})
        self._date_formats = dict(meta.get("date_formats", {}) or {})
        self._validity = dict(meta.get("validity", {}) or {})
        self._dtype_repairs = dict(meta.get("dtype_repairs", {}) or {})
        self._fffd_unit_fixes = int(meta.get("fffd_unit_fixes", 0) or 0)
        self._columns = dict(meta.get("columns", {}) or {})
        self._enum_labels = {
            str(name): list(labels or [])
            for name, labels in (meta.get("enum_labels", {}) or {}).items()
        }

        source = meta.get("source", {}) or {}
        file_size = source.get("file_size")
        if file_size is None:
            file_size = source.get("size")
        if file_size is None:
            try:
                file_size = os.stat(self._path).st_size
            except OSError:
                file_size = 0
        self._source = {
            "encoding_used": source.get("encoding", ""),
            "sep": source.get("sep", ","),
            "desc_rows": int(source.get("desc_rows", 0) or 0),
            "has_unit": bool(source.get("has_unit", True)),
            "file_size": int(file_size or 0),
        }

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 只读属性（对齐 BaseDataLoader）
    # ------------------------------------------------------------------

    @property
    def df(self):
        return None

    @property
    def path(self) -> str:
        return self._path

    @property
    def file_size(self) -> int:
        return int(self._source.get("file_size", 0) or 0)

    @property
    def datalength(self) -> int:
        return self._rows

    @property
    def row_count(self) -> int:
        return self._rows

    @property
    def column_count(self) -> int:
        return len(self._var_names)

    @property
    def max_row_count(self) -> int:
        return self._rows

    @property
    def units(self) -> dict[str, str]:
        return dict(self._units)

    @property
    def var_names(self) -> list[str]:
        return list(self._var_names)

    @property
    def df_validity(self) -> dict[str, int]:
        return dict(self._validity)

    @property
    def time_column_name(self):
        return None

    @property
    def time_channels_info(self) -> dict[str, str]:
        return dict(self._date_formats)

    @property
    def date_formats(self) -> dict[str, str]:
        return dict(self._date_formats)

    @property
    def time_axis_label(self) -> str:
        return "Index"

    @property
    def default_time_values(self) -> pd.Series:
        return pd.Series(
            np.arange(1, self._rows + 1), name="index"
        )

    @property
    def time_values(self) -> pd.Series:
        return self.default_time_values

    @property
    def global_time_range(self) -> tuple[float, float]:
        return (1.0, float(self._rows))

    @property
    def baseline_density(self) -> float:
        return 1.0

    @property
    def encoding_used(self) -> str:
        return str(self._source.get("encoding_used", "") or "")

    @property
    def sep(self) -> str:
        return str(self._source.get("sep", ","))

    @property
    def desc_rows(self) -> int:
        return int(self._source.get("desc_rows", 0) or 0)

    @property
    def has_unit(self) -> bool:
        return bool(self._source.get("has_unit", True))

    @property
    def fffd_unit_fixes(self) -> int:
        return int(self._fffd_unit_fixes)

    @property
    def dtype_repairs(self) -> dict[str, int]:
        return dict(self._dtype_repairs)

    # ------------------------------------------------------------------
    # 零 I/O 元数据接口
    # ------------------------------------------------------------------

    def has_column(self, name: str) -> bool:
        return name in self._columns

    def get_column_meta(self, name: str) -> dict:
        with self._access_lock:
            self._ensure_open()
            if name not in self._columns:
                raise KeyError(f"变量 '{name}' 不存在")
            return dict(self._columns[name])

    def get_enum_map(self, name: str) -> dict[int, str]:
        with self._access_lock:
            self._ensure_open()
            labels = self._enum_labels.get(name)
            if labels is None:
                return {}
            return {i: lbl for i, lbl in enumerate(labels)}

    def get_metadata(self, name: str) -> VarMetadata:
        with self._access_lock:
            self._ensure_open()
            if name not in self._columns:
                raise KeyError(f"变量 '{name}' 不存在")
            col_meta = self._columns[name]
            kind = col_meta.get("kind")
            fmt = self._date_formats.get(name, "")
            is_time_of_day = fmt.startswith("%H:%M:%S")
            is_date = bool(fmt) and not is_time_of_day
            return VarMetadata(
                name=name,
                original_name=name,
                unit=self._units.get(name, "-"),
                sample_count=self._rows,
                is_enum=(kind == "enum"),
                is_date=is_date,
                is_time_of_day=is_time_of_day,
                validity=self._validity.get(name, UNKNOWN),
                enum_map=self.get_enum_map(name),
            )

    # ------------------------------------------------------------------
    # 读取接口
    # ------------------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise KeyError("惰性 CSV 数据源已关闭")

    def _build_time_index(self, n: int | None = None) -> np.ndarray:
        length = self._rows if n is None else int(n)
        dtype = (
            np.float64
            if length > self._FLOAT32_EXACT_INT_MAX
            else np.float32
        )
        return np.arange(1, length + 1, dtype=dtype)

    def _cached_series(self, name: str) -> pd.Series | None:
        return self._cache.get(f"s:{name}")

    def get_series(self, name: str) -> pd.Series:
        with self._access_lock:
            self._ensure_open()
            if name not in self._columns:
                raise KeyError(f"变量 '{name}' 不存在")
            cached = self._cached_series(name)
            if cached is not None:
                return cached

            col_meta = self._columns[name]
            kind = col_meta.get("kind")
            raw = read_colbin_column_raw(self._colbin_path, col_meta, self._rows)

            if kind == "numeric":
                series = pd.Series(raw, name=name)
            elif kind == "enum":
                labels = self._enum_labels.get(name, [])
                codes = np.asarray(raw, dtype=np.int32)
                series = pd.Series(
                    pd.Categorical.from_codes(codes, categories=labels),
                    name=name,
                )
            elif kind == "date":
                series = pd.Series(raw, name=name, dtype="str")
            elif kind == "category":
                series = pd.Series(raw, name=name, dtype="category")
            else:
                raise ValueError(f"未知的 colbin 列类型: {kind!r}")

            self._cache.put(f"s:{name}", series)
            return series

    def _get_enum_codes_for_plot(self, name: str, col_meta: dict) -> np.ndarray:
        cached = self._cache.get(f"e:{name}")
        if cached is not None:
            return cached
        raw = read_colbin_column_raw(self._colbin_path, col_meta, self._rows)
        codes = np.asarray(raw, dtype=np.int32)
        if np.any(codes < 0):
            plot_values = codes.astype(np.float32)
            plot_values[codes < 0] = np.nan
        else:
            plot_values = codes
        self._cache.put(f"e:{name}", plot_values)
        return plot_values

    def get_value_from_name(self, name: str):
        with self._access_lock:
            self._ensure_open()
            if name not in self._columns:
                raise KeyError(f"变量 '{name}' 不存在")
            col_meta = self._columns[name]
            x_index = np.arange(1, self._rows + 1, dtype=np.float64)
            unit = self._units.get(name, "-")
            if col_meta.get("kind") == "enum":
                values = self._get_enum_codes_for_plot(name, col_meta)
                return x_index, values, unit, self.get_enum_map(name)
            return x_index, self.get_series(name), unit, {}

    def get_var_time_array(
        self, name: str, expected_len: int | None = None
    ) -> np.ndarray:
        with self._access_lock:
            self._ensure_open()
            if name not in self._columns:
                raise KeyError(f"变量 '{name}' 不存在")
            n = self._rows if expected_len is None else int(expected_len)
            return self._build_time_index(n)

    def get_xy_arrays(self, name: str):
        with self._access_lock:
            self._ensure_open()
            if name not in self._columns:
                raise KeyError(f"变量 '{name}' 不存在")
            col_meta = self._columns[name]
            x_array = self.get_var_time_array(name)
            if col_meta.get("kind") == "enum":
                raw_y = self._get_enum_codes_for_plot(name, col_meta)
                text_map = self.get_enum_map(name)
            elif col_meta.get("kind") == "numeric":
                raw_y = self.get_series(name).to_numpy()
                text_map = {}
            else:
                raw_y = self.get_series(name)
                text_map = {}
            unit = self._units.get(name, "-")
            return x_array, raw_y, unit, text_map

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def close(self) -> None:
        with self._access_lock:
            self._closed = True
            try:
                self._cache.clear()
            except Exception:
                pass
            try:
                self._cache_dir.cleanup()
            except Exception:
                pass

    def release_memory(self) -> None:
        self.close()
