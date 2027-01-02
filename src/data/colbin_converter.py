"""COLBIN 列式缓存转换器。

把 CSV 解析结果按列写成 ``data.colbin`` + ``meta.json``，供后续惰性加载器
复用。解析语义与 :class:`FastDataLoader` 共用 ``probe_csv_schema`` 单一真源。
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import lz4.block
import numpy as np
import pandas as pd

from src.core.config import _evaluate_float32_safety
from src.data.base_loader import BaseDataLoader
from src.data.loader import FastDataLoader, SchemaProbe, probe_csv_schema

COLBIN_MAGIC = b"COLBIN01"
COLBIN_FORMAT_VERSION = 1
ENUM_LABEL_MAX = 200
TARGET_CHUNK_BYTES = 32 * 1024 * 1024
MIN_FREE_BYTES = 500 * 1024 * 1024
COLBIN_FILENAME = "data.colbin"
META_FILENAME = "meta.json"
_STR_NULL_SENTINEL = 0xFFFFFFFF
_PACK_U32 = struct.Struct("<I").pack
_NULL_BYTES = _PACK_U32(_STR_NULL_SENTINEL)


class ColbinConversionError(Exception):
    """转换期失败信号（调用方可据此清理输出目录并回退 FastDataLoader）。"""


@dataclass(frozen=True)
class ColbinConvertResult:
    colbin_path: str
    meta_path: str
    rows: int
    columns: list[str]
    elapsed_s: float
    disk_bytes: int


def compute_chunksize(n_cols: int) -> int:
    """按列数估算分块行数，使单块原始数值约 32MB，并钳制在 [8e3, 1.5e5]。"""
    return max(
        8_000,
        min(150_000, int(TARGET_CHUNK_BYTES / (max(1, n_cols) * 8))),
    )


def encode_str_block(values) -> bytes:
    """把文本序列编码为 ``<I`` 长度前缀块；缺失值写 0xFFFFFFFF。"""
    pack_u32 = _PACK_U32
    null_bytes = _NULL_BYTES
    na_obj = pd.NA
    nat_obj = pd.NaT
    parts: list[bytes] = []
    append = parts.append
    for v in values:
        if v is None or v is na_obj or v is nat_obj:
            append(null_bytes)
            continue
        if isinstance(v, str):
            raw = v.encode("utf-8")
            append(pack_u32(len(raw)))
            append(raw)
            continue
        if isinstance(v, float):
            if v != v:
                append(null_bytes)
                continue
        else:
            try:
                if bool(pd.isna(v)):
                    append(null_bytes)
                    continue
            except (TypeError, ValueError):
                pass
        raw = str(v).encode("utf-8")
        append(pack_u32(len(raw)))
        append(raw)
    return b"".join(parts)


def decode_str_block(buf: bytes) -> list[str | None]:
    """解码 :func:`encode_str_block` 的输出；截断/越界抛 ``ValueError``。"""
    result: list[str | None] = []
    pos = 0
    n = len(buf)
    while pos < n:
        if n - pos < 4:
            raise ValueError("字符串块截断：缺少长度前缀")
        (length,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        if length == _STR_NULL_SENTINEL:
            result.append(None)
            continue
        if pos + length > n:
            raise ValueError("字符串块截断：字节长度越界")
        raw = bytes(buf[pos:pos + length])
        pos += length
        result.append(raw.decode("utf-8"))
    return result


def _read_lz4_chunk(fh, offset: int, nbytes: int) -> bytes:
    fh.seek(int(offset))
    comp = fh.read(int(nbytes))
    if len(comp) != int(nbytes):
        raise ValueError("colbin 数据块截断")
    return lz4.block.decompress(comp)


def read_colbin_column_raw(
    colbin_path: str | Path,
    col_meta: dict,
    total_rows: int,
) -> np.ndarray | list[str | None]:
    """按列元数据读出一列原始数据（数值 ndarray / 枚举 int32 / 文本列表）。"""
    kind = col_meta.get("kind")
    chunks = col_meta.get("chunks", []) or []

    with open(colbin_path, "rb") as fh:
        magic = fh.read(len(COLBIN_MAGIC))
        if magic != COLBIN_MAGIC:
            raise ValueError("无效的 COLBIN 文件头（魔数不匹配）")

        if kind == "numeric":
            if chunks:
                dtypes = [str(c[2]) for c in chunks]
                has_int = any(np.dtype(d).kind in "iu" for d in dtypes)
                if "float64" in dtypes or ("float32" in dtypes and has_int):
                    out_dtype = np.dtype("float64")
                elif "float32" in dtypes:
                    out_dtype = np.dtype("float32")
                else:
                    out_dtype = np.dtype(dtypes[0])
            else:
                out_dtype = np.dtype(col_meta.get("dtype", "float64"))
            out = np.empty(int(total_rows), dtype=out_dtype)
            if int(total_rows) == 0:
                return out
            pos = 0
            for offset, nbytes, dtype_str, n_rows in chunks:
                buf = _read_lz4_chunk(fh, offset, nbytes)
                arr = np.frombuffer(buf, dtype=np.dtype(str(dtype_str)))
                if arr.size != int(n_rows):
                    raise ValueError("colbin 数值块行数与元数据不一致")
                end = pos + arr.size
                if end > out.size:
                    raise ValueError("colbin 数值块超出总行数")
                out[pos:end] = arr
                pos = end
            if pos != int(total_rows):
                raise ValueError("colbin 数值块总行数与元数据不一致")
            return out

        if kind == "enum":
            out = np.empty(int(total_rows), dtype=np.int32)
            if int(total_rows) == 0:
                return out
            pos = 0
            for offset, nbytes, dtype_str, n_rows in chunks:
                buf = _read_lz4_chunk(fh, offset, nbytes)
                arr = np.frombuffer(buf, dtype=np.dtype(str(dtype_str)))
                if arr.size != int(n_rows):
                    raise ValueError("colbin 枚举块行数与元数据不一致")
                end = pos + arr.size
                if end > out.size:
                    raise ValueError("colbin 枚举块超出总行数")
                out[pos:end] = arr
                pos = end
            if pos != int(total_rows):
                raise ValueError("colbin 枚举块总行数与元数据不一致")
            return out

        if kind in ("date", "category"):
            if int(total_rows) == 0:
                return []
            if not chunks and col_meta.get("all_empty"):
                return [None] * int(total_rows)
            result: list[str | None] = []
            for offset, nbytes, _dtype_str, n_rows in chunks:
                buf = _read_lz4_chunk(fh, offset, nbytes)
                values = decode_str_block(buf)
                if len(values) != int(n_rows):
                    raise ValueError("colbin 文本块行数与元数据不一致")
                result.extend(values)
            if len(result) != int(total_rows):
                raise ValueError("colbin 文本块总行数与元数据不一致")
            return result

        raise ValueError(f"未知的 colbin 列类型: {kind!r}")


def _append_block(fh, payload: bytes) -> tuple[int, int]:
    """把字节块追加到文件末尾（显式 seek END，防止回读后指针停在中间）。"""
    fh.seek(0, os.SEEK_END)
    offset = fh.tell()
    fh.write(payload)
    return offset, len(payload)


def _is_all_missing_series(series: pd.Series) -> bool:
    if len(series) == 0:
        return True
    if isinstance(series.dtype, pd.CategoricalDtype):
        if len(series.cat.categories) == 0:
            return True
        return not bool(np.any(series.cat.codes.to_numpy() >= 0))
    return bool(series.isna().all())


def _is_numeric_like_series(series: pd.Series) -> bool:
    if isinstance(series.dtype, pd.CategoricalDtype):
        if len(series.cat.categories) == 0:
            return False
        return bool(pd.api.types.is_numeric_dtype(series.cat.categories.dtype))
    return bool(pd.api.types.is_numeric_dtype(series.dtype))


def _to_text_values(series: pd.Series) -> list[str | None]:
    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories
        if len(cats) == 0:
            return [None] * len(series)
        cats_str = [str(c) for c in cats]
        raw_codes = series.cat.codes.to_numpy().tolist()
        return [None if c < 0 else cats_str[c] for c in raw_codes]
    isna = series.isna().to_numpy().tolist()
    vals = series.tolist()
    return [None if m else str(v) for v, m in zip(vals, isna)]


def _read_numeric_arrays_as_text(fh, chunks: list[list]) -> list[list[str | None]]:
    fh.flush()
    out_chunks: list[list[str | None]] = []
    for offset, nbytes, dtype_str, n_rows in chunks:
        buf = _read_lz4_chunk(fh, offset, nbytes)
        arr = np.frombuffer(buf, dtype=np.dtype(str(dtype_str)))
        if arr.size != int(n_rows):
            raise ValueError("colbin 数值块行数与元数据不一致")
        if arr.dtype.kind == "f":
            out_chunks.append(
                [None if (v != v) else str(v) for v in arr.tolist()]
            )
        else:
            out_chunks.append([str(v) for v in arr.tolist()])
    return out_chunks


def _numeric_validity_like_fast(labels: list[str]) -> int:
    """严格复刻 BaseDataLoader._postprocess_columns 非数值分支的 validity 口径。"""
    try:
        numeric = pd.to_numeric(pd.Series(labels), errors="raise").to_numpy()
        if numeric.dtype.kind in "iu":
            valid = numeric
        elif numeric.dtype.kind == "f":
            valid = numeric[~np.isnan(numeric)]
        else:
            # 例如 -2^127 超大整数溢出成 object，对齐 BaseDataLoader → -1
            return -1
        if valid.size == 0:
            return -1
        return 0 if np.unique(valid).size == 1 else 1
    except (ValueError, TypeError, OverflowError):
        return -1


def _compress_bytes(raw: bytes) -> bytes:
    return lz4.block.compress(raw, store_size=True)


def _write_text_chunk(fh, values: list[str | None]) -> list:
    comp = _compress_bytes(encode_str_block(values))
    offset, nbytes = _append_block(fh, comp)
    return [offset, nbytes, "str", len(values)]


def _read_int32_enum_arrays(fh, chunks: list[list]) -> list[np.ndarray]:
    fh.flush()
    arrays: list[np.ndarray] = []
    for offset, nbytes, dtype_str, n_rows in chunks:
        buf = _read_lz4_chunk(fh, offset, nbytes)
        arr = np.frombuffer(buf, dtype=np.dtype(str(dtype_str)))
        if arr.size != int(n_rows):
            raise ValueError("colbin 枚举块行数与元数据不一致")
        arrays.append(np.array(arr, dtype=np.int32, copy=True))
    return arrays


def _reset_category_tracker(state: dict) -> None:
    state["cat_ok"] = True
    state["cat_has_num"] = False
    state["cat_min"] = None
    state["cat_max"] = None
    state["cat_has_nonmissing"] = False


def _feed_category_tracker(state: dict, values: list[str | None]) -> None:
    """按 FastDataLoader 同口径在线累计文本列数值有效性。"""
    nonmissing = [v for v in values if v is not None]
    if not nonmissing:
        return
    state["cat_has_nonmissing"] = True
    if not state["cat_ok"]:
        return
    try:
        nums = pd.to_numeric(pd.Series(nonmissing), errors="raise").to_numpy()
    except (ValueError, TypeError):
        state["cat_ok"] = False
        return

    if nums.dtype.kind == "f":
        nums = nums[~np.isnan(nums)]
    elif nums.dtype.kind not in "iu":
        state["cat_ok"] = False
        return
    if nums.size == 0:
        return
    cmin = nums.min()
    cmax = nums.max()
    state["cat_has_num"] = True
    if state["cat_min"] is None:
        state["cat_min"] = cmin
        state["cat_max"] = cmax
    else:
        if cmin < state["cat_min"]:
            state["cat_min"] = cmin
        if cmax > state["cat_max"]:
            state["cat_max"] = cmax


def _category_validity(state: dict) -> int:
    if not state.get("cat_ok", False) or not state.get("cat_has_num", False):
        return -1
    return 0 if state["cat_min"] == state["cat_max"] else 1


def convert_csv_to_colbin(
    src_path: str,
    outdir: str | Path,
    *,
    desc_rows: int = 0,
    sep: str = ",",
    has_unit: bool = True,
    encoding: str | None = None,
    max_rows_infer: int = 200,
    usecols: list[str] | None = None,
    chunksize: int | None = None,
    downcast_float: bool = True,
    enable_enum: bool = True,
    progress_cb: Callable[[int], None] | None = None,
) -> ColbinConvertResult:
    """将 CSV 流式转换为 ``data.colbin`` + ``meta.json``。"""
    started = time.perf_counter()
    try:
        return _convert_impl(
            src_path=src_path,
            outdir=Path(outdir),
            desc_rows=desc_rows,
            sep=sep,
            has_unit=has_unit,
            encoding=encoding,
            max_rows_infer=max_rows_infer,
            usecols=usecols,
            chunksize=chunksize,
            downcast_float=downcast_float,
            enable_enum=enable_enum,
            progress_cb=progress_cb,
            started=started,
        )
    except ColbinConversionError:
        raise
    except Exception as exc:
        raise ColbinConversionError(f"CSV 转 COLBIN 失败: {exc}") from exc


def _convert_impl(
    *,
    src_path: str,
    outdir: Path,
    desc_rows: int,
    sep: str,
    has_unit: bool,
    encoding: str | None,
    max_rows_infer: int,
    usecols: list[str] | None,
    chunksize: int | None,
    downcast_float: bool,
    enable_enum: bool,
    progress_cb: Callable[[int], None] | None,
    started: float,
) -> ColbinConvertResult:
    # 1. 文件检查与磁盘空间预检
    file_size = os.path.getsize(src_path)
    outdir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(outdir).free
    required = max(MIN_FREE_BYTES, int(file_size * 0.5))
    if free < required:
        raise ColbinConversionError(
            f"磁盘空间不足：可用 {free} 字节，至少需要 {required} 字节"
        )

    # 2. Schema 探测（与 FastDataLoader 共用单一真源）
    probe: SchemaProbe = probe_csv_schema(
        src_path,
        desc_rows=desc_rows,
        sep=sep,
        has_unit=has_unit,
        encoding=encoding,
        max_rows_infer=max_rows_infer,
        usecols=usecols,
    )
    if progress_cb is not None:
        progress_cb(10)

    var_names = list(probe.var_names)
    date_cols = set(probe.date_formats)
    expected_numeric = set(FastDataLoader._expected_numeric_columns(probe.dtype_map))

    states: dict[str, dict] = {}
    for col in var_names:
        if col in date_cols:
            states[col] = {
                "kind": "date",
                "dtype": "str",
                "mode": "date",
                "chunks": [],
            }
        elif col in expected_numeric:
            states[col] = {
                "kind": "numeric",
                "dtype": None,
                "mode": "numeric",
                "chunks": [],
                "min_v": None,
                "max_v": None,
                "valid_count": 0,
                "seen_float64": False,
                "seen_float32": False,
                "first_dtype": None,
            }
        else:
            state = {
                "kind": "enum" if enable_enum else "category",
                "dtype": "category",
                "mode": "enum" if enable_enum else "category",
                "chunks": [],
                "label_to_code": {},
                "labels": [],
                "seen_nonmissing": False,
                "empty_prefix_rows": 0,
            }
            _reset_category_tracker(state)
            states[col] = state

    base_skiprows = (2 + desc_rows) if probe.has_unit else (1 + desc_rows)
    actual_chunksize = (
        int(chunksize)
        if chunksize is not None
        else compute_chunksize(len(var_names))
    )

    read_kwargs: dict = {
        "names": var_names,
        "encoding": probe.encoding_used,
        "usecols": usecols,
        "sep": sep,
        "na_values": BaseDataLoader._NA_VALUES,
        "keep_default_na": True,
        "on_bad_lines": "skip",
        "low_memory": False,
        "chunksize": actual_chunksize,
    }

    colbin_path = outdir / COLBIN_FILENAME
    meta_path = outdir / META_FILENAME
    total_rows = 0
    dtype_repairs: dict[str, int] = {}
    chunk_no = 0

    with open(colbin_path, "w+b") as fh:
        fh.write(COLBIN_MAGIC)

        def process_chunk(chunk: pd.DataFrame, *, fallback: bool) -> None:
            nonlocal chunk_no
            if len(chunk) == 0:
                return
            if fallback:
                for col in expected_numeric:
                    if col not in chunk.columns:
                        continue
                    series = chunk[col]
                    if pd.api.types.is_numeric_dtype(series):
                        continue
                    numeric = pd.to_numeric(series, errors="coerce")
                    bad = int((numeric.isna() & series.notna()).sum())
                    chunk[col] = numeric
                    dtype_repairs[col] = dtype_repairs.get(col, 0) + bad

            for col in var_names:
                if col not in chunk.columns:
                    continue
                series = chunk[col]
                state = states[col]

                if state["mode"] == "date":
                    values = _to_text_values(series)
                    state["chunks"].append(_write_text_chunk(fh, values))
                    continue

                if state["mode"] == "numeric":
                    _process_numeric_chunk(fh, state, series, downcast_float)
                    continue

                if state["mode"] == "delayed_numeric":
                    if _is_all_missing_series(series):
                        nan_s = pd.Series(
                            np.full(len(series), np.nan, dtype=np.float32)
                        )
                        _process_numeric_chunk(fh, state, nan_s, downcast_float)
                    elif _is_numeric_like_series(series):
                        num_s = pd.Series(series.to_numpy(dtype=np.float64))
                        _process_numeric_chunk(fh, state, num_s, downcast_float)
                    else:
                        # 后续块混入非数值文本 → 尝试整块转数值，否则回退 category
                        vals = _to_text_values(series)
                        old_text_chunks = _read_numeric_arrays_as_text(
                            fh, state["chunks"]
                        )
                        new_chunks: list[list] = []
                        _reset_category_tracker(state)
                        for old_vals in old_text_chunks:
                            _feed_category_tracker(state, old_vals)
                            new_chunks.append(_write_text_chunk(fh, old_vals))
                        _feed_category_tracker(state, vals)
                        new_chunks.append(_write_text_chunk(fh, vals))
                        state["chunks"] = new_chunks
                        state["kind"] = "category"
                        state["dtype"] = "category"
                        state["mode"] = "category"
                        state["seen_nonmissing"] = True
                    continue

                if not state["seen_nonmissing"]:
                    if _is_all_missing_series(series):
                        state["empty_prefix_rows"] += len(series)
                        continue
                    prefix_rows = state["empty_prefix_rows"]
                    state["empty_prefix_rows"] = 0
                    state["seen_nonmissing"] = True
                    if _is_numeric_like_series(series):
                        state["mode"] = "delayed_numeric"
                        state["kind"] = "numeric"
                        state["dtype"] = None
                        state["min_v"] = None
                        state["max_v"] = None
                        state["valid_count"] = 0
                        state["seen_float64"] = False
                        state["seen_float32"] = False
                        state["first_dtype"] = None
                        if prefix_rows > 0:
                            nan_s = pd.Series(
                                np.full(prefix_rows, np.nan, dtype=np.float32)
                            )
                            _process_numeric_chunk(
                                fh, state, nan_s, downcast_float
                            )
                        num_s = pd.Series(series.to_numpy(dtype=np.float64))
                        _process_numeric_chunk(
                            fh, state, num_s, downcast_float
                        )
                        continue
                    if prefix_rows > 0:
                        if state["mode"] == "enum":
                            pad_codes = np.full(
                                prefix_rows, -1, dtype=np.int32
                            )
                            comp = _compress_bytes(pad_codes.tobytes())
                            off, nb = _append_block(fh, comp)
                            state["chunks"].append(
                                [off, nb, "int32", prefix_rows]
                            )
                        else:
                            state["chunks"].append(
                                _write_text_chunk(fh, [None] * prefix_rows)
                            )

                if state["mode"] == "enum":
                    _process_enum_chunk(fh, state, series)
                    continue

                # category
                values = _to_text_values(series)
                _feed_category_tracker(state, values)
                state["chunks"].append(_write_text_chunk(fh, values))

            chunk_no += 1
            if progress_cb is not None:
                progress_cb(min(90, 10 + chunk_no))

        typed = True
        skiprows = base_skiprows
        dtype_arg: dict | None = probe.dtype_map

        while True:
            def _handle_dtype_error(exc: ValueError) -> bool:
                nonlocal typed, skiprows, dtype_arg
                # P1-6：后段脏文本撞上采样推断的数值 dtype。释放旧异常栈帧后
                # 续读；已成功写入的前序块保留。
                if (
                    not typed
                    or not expected_numeric
                    or not FastDataLoader._is_dtype_conversion_error(exc)
                ):
                    return False
                exc = exc.with_traceback(None)
                typed = False
                dtype_arg = None
                # 约束说明：在 on_bad_lines="skip" 未实际跳行的正常续读中，
                # 已写行数 == 已消费物理行数，从 base_skiprows + total_rows
                # 续读可保证单遍不丢前序块；若前面确有坏行被跳过，skiprows
                # 会按已写行数而非物理行数定位（按任务单约定采用此最稳妥口径）。
                skiprows = base_skiprows + total_rows
                return True

            try:
                reader = pd.read_csv(
                    src_path,
                    skiprows=skiprows,
                    dtype=dtype_arg,
                    **read_kwargs,
                )
            except ValueError as exc:
                if _handle_dtype_error(exc):
                    continue
                raise

            restart = False
            while True:
                try:
                    chunk = next(reader)
                except StopIteration:
                    break
                except ValueError as exc:
                    if _handle_dtype_error(exc):
                        restart = True
                        try:
                            reader.close()
                        except Exception:
                            pass
                        break
                    raise
                process_chunk(chunk, fallback=not typed)
                total_rows += len(chunk)
                del chunk

            if restart:
                continue
            break

        # 逐列收尾
        validity: dict[str, int] = {}
        enum_labels: dict[str, list[str]] = {}
        columns_meta: dict[str, dict] = {}

        for col in var_names:
            state = states[col]

            if state["mode"] == "date":
                validity[col] = 1
                all_empty = total_rows == 0

            elif state["mode"] in ("numeric", "delayed_numeric"):
                if state["valid_count"] == 0:
                    validity[col] = -1
                elif state["min_v"] == state["max_v"]:
                    validity[col] = 0
                else:
                    validity[col] = 1
                all_empty = state["valid_count"] == 0
                chunk_dtypes = [str(c[2]) for c in state["chunks"]]
                has_int = any(np.dtype(d).kind in "iu" for d in chunk_dtypes)
                if state["seen_float64"] or (state["seen_float32"] and has_int):
                    state["dtype"] = "float64"
                elif state["seen_float32"]:
                    state["dtype"] = "float32"
                elif state["first_dtype"] is not None:
                    state["dtype"] = state["first_dtype"]
                else:
                    state["dtype"] = probe.dtype_map.get(col, "float64")

            elif state["mode"] == "enum":
                labels: list[str] = state["labels"]
                if not state["seen_nonmissing"] or len(labels) == 0:
                    # 全空列：零字节落盘快路径（chunks=[] + all_empty=True）
                    state["chunks"] = []
                    state["kind"] = "category"
                    state["dtype"] = "category"
                    state["mode"] = "category"
                    validity[col] = -1
                    all_empty = True
                else:
                    all_finite_numeric = True
                    for lbl in labels:
                        try:
                            fval = float(lbl)
                        except (TypeError, ValueError, OverflowError):
                            all_finite_numeric = False
                            break
                        if not math.isfinite(fval):
                            all_finite_numeric = False
                            break

                    if all_finite_numeric:
                        # 数值字符串防误判护栏：回读转写为 category 文本块，
                        # validity 严格复刻 BaseDataLoader._postprocess_columns
                        # （覆盖 -2^127 溢出成 object → -1 的边界）。
                        old_arrays = _read_int32_enum_arrays(fh, state["chunks"])
                        new_chunks = []
                        for arr in old_arrays:
                            vals = [
                                None if int(code) < 0 else labels[int(code)]
                                for code in arr
                            ]
                            new_chunks.append(_write_text_chunk(fh, vals))
                        state["chunks"] = new_chunks
                        state["kind"] = "category"
                        state["dtype"] = "category"
                        state["mode"] = "category"
                        validity[col] = _numeric_validity_like_fast(labels)
                        all_empty = False
                    else:
                        state["kind"] = "enum"
                        state["dtype"] = "enum_i32"
                        validity[col] = 0 if len(labels) == 1 else 1
                        enum_labels[col] = list(labels)
                        all_empty = False

            else:  # category
                if not state["seen_nonmissing"]:
                    state["chunks"] = []
                    validity[col] = -1
                    all_empty = True
                else:
                    validity[col] = _category_validity(state)
                    all_empty = not state.get("cat_has_nonmissing", False)

            columns_meta[col] = {
                "kind": state["kind"],
                "dtype": state["dtype"],
                "chunks": state["chunks"],
                "all_empty": bool(all_empty),
            }

        meta = {
            "format_version": COLBIN_FORMAT_VERSION,
            "rows": total_rows,
            "byteorder": sys.byteorder,
            "var_names_all": list(var_names),
            "var_names": list(var_names),
            "units": dict(probe.units),
            "date_formats": dict(probe.date_formats),
            "fffd_unit_fixes": probe.fffd_unit_fixes,
            "validity": validity,
            "dtype_repairs": dtype_repairs,
            "columns": columns_meta,
            "enum_labels": enum_labels,
            "source": {
                "path": str(src_path),
                "size": int(file_size),
                "encoding": probe.encoding_used,
                "sep": sep,
                "desc_rows": desc_rows,
                "has_unit": probe.has_unit,
            },
        }

    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, ensure_ascii=False, separators=(",", ":"))

    if progress_cb is not None:
        progress_cb(95)

    elapsed = time.perf_counter() - started
    disk_bytes = os.path.getsize(colbin_path)
    return ColbinConvertResult(
        colbin_path=str(colbin_path),
        meta_path=str(meta_path),
        rows=total_rows,
        columns=list(var_names),
        elapsed_s=elapsed,
        disk_bytes=disk_bytes,
    )


def _process_numeric_chunk(fh, state: dict, series: pd.Series, downcast_float: bool) -> None:
    arr = series.to_numpy(copy=True)

    if arr.dtype == np.float64 and downcast_float:
        finite_mask = np.isfinite(arr)
        can_downcast, _abs_max = _evaluate_float32_safety(arr)
        if can_downcast:
            if finite_mask.all():
                arr = arr.astype(np.float32)
            else:
                target = np.empty(arr.shape, dtype=np.float32)
                np.copyto(target, arr, where=finite_mask)
                target[~finite_mask] = np.float32(np.nan)
                arr = target
        elif not finite_mask.all():
            arr[~finite_mask] = np.nan
    elif arr.dtype == np.float32 and downcast_float:
        finite_mask = np.isfinite(arr)
        if not finite_mask.all():
            arr = arr.copy()
            arr[~finite_mask] = np.nan

    if arr.dtype.kind == "f":
        mask = ~np.isnan(arr)
        n_valid = int(np.count_nonzero(mask))
        if n_valid:
            vals = arr[mask]
            cmin = float(vals.min())
            cmax = float(vals.max())
        else:
            cmin = cmax = None
    elif arr.dtype.kind in "iu":
        n_valid = int(arr.size)
        if n_valid:
            cmin = arr.min()
            cmax = arr.max()
        else:
            cmin = cmax = None
    else:
        arr = pd.to_numeric(series, errors="coerce").to_numpy(copy=True)
        mask = ~np.isnan(arr)
        n_valid = int(np.count_nonzero(mask))
        if n_valid:
            vals = arr[mask]
            cmin = float(vals.min())
            cmax = float(vals.max())
        else:
            cmin = cmax = None

    state["valid_count"] += n_valid
    if n_valid:
        if state["min_v"] is None:
            state["min_v"] = cmin
            state["max_v"] = cmax
        else:
            if cmin < state["min_v"]:
                state["min_v"] = cmin
            if cmax > state["max_v"]:
                state["max_v"] = cmax

    if arr.dtype == np.float64:
        state["seen_float64"] = True
    elif arr.dtype == np.float32:
        state["seen_float32"] = True
    if state["first_dtype"] is None:
        state["first_dtype"] = str(arr.dtype)

    raw = np.ascontiguousarray(arr).tobytes()
    comp = _compress_bytes(raw)
    offset, nbytes = _append_block(fh, comp)
    state["chunks"].append([offset, nbytes, str(arr.dtype), int(arr.size)])


def _overflow_enum_to_category(
    fh, state: dict, values: list[str | None], labels: list[str]
) -> None:
    new_chunks: list[list] = []
    old_values: list[str | None] = []
    if state["chunks"]:
        # 仅在已有 int32 历史块时才回读转写；首块直接溢出则零回读短路
        old_arrays = _read_int32_enum_arrays(fh, state["chunks"])
        for arr in old_arrays:
            vals = [
                None if int(code) < 0 else labels[int(code)]
                for code in arr.tolist()
            ]
            old_values.extend(vals)
            new_chunks.append(_write_text_chunk(fh, vals))
    new_chunks.append(_write_text_chunk(fh, values))

    _reset_category_tracker(state)
    if old_values:
        _feed_category_tracker(state, old_values)
    _feed_category_tracker(state, values)

    state["chunks"] = new_chunks
    state["kind"] = "category"
    state["dtype"] = "category"
    state["mode"] = "category"


def _process_enum_chunk(fh, state: dict, series: pd.Series) -> None:
    labels: list[str] = state["labels"]
    label_to_code: dict[str, int] = state["label_to_code"]

    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories
        cats_str = [str(c) for c in cats]
        raw_codes = series.cat.codes.to_numpy()
        lut = np.full(len(cats_str), -1, dtype=np.int32)
        overflow = False
        # 按「首次出现顺序」登记枚举标签，保持与逐行版本完全一致的码值分配
        nonneg_mask = raw_codes >= 0
        if nonneg_mask.any():
            uniq_vals, first_idx = np.unique(
                raw_codes[nonneg_mask], return_index=True
            )
            ordered_cat_ids = uniq_vals[np.argsort(first_idx)].tolist()
        else:
            ordered_cat_ids = []
        for cat_id in ordered_cat_ids:
            lbl = cats_str[cat_id]
            code = label_to_code.get(lbl)
            if code is None:
                code = len(labels)
                label_to_code[lbl] = code
                labels.append(lbl)
                if len(labels) > ENUM_LABEL_MAX:
                    overflow = True
                    break
            lut[cat_id] = code
        if overflow:
            values = [
                None if c < 0 else cats_str[c] for c in raw_codes.tolist()
            ]
            _overflow_enum_to_category(fh, state, values, labels)
            return
        if len(cats_str) == 0:
            codes = np.full(raw_codes.shape, -1, dtype=np.int32)
        else:
            codes = np.where(
                raw_codes < 0, -1, lut[np.maximum(raw_codes, 0)]
            ).astype(np.int32)
        raw = np.ascontiguousarray(codes).tobytes()
        comp = _compress_bytes(raw)
        offset, nbytes = _append_block(fh, comp)
        state["chunks"].append(
            [offset, nbytes, str(codes.dtype), int(codes.size)]
        )
        return

    values = _to_text_values(series)
    codes = np.empty(len(values), dtype=np.int32)
    for i, value in enumerate(values):
        if value is None:
            codes[i] = -1
            continue
        code = label_to_code.get(value)
        if code is None:
            code = len(labels)
            label_to_code[value] = code
            labels.append(value)
        codes[i] = code

    if len(labels) > ENUM_LABEL_MAX:
        _overflow_enum_to_category(fh, state, values, labels)
        return

    raw = np.ascontiguousarray(codes).tobytes()
    comp = _compress_bytes(raw)
    offset, nbytes = _append_block(fh, comp)
    state["chunks"].append([offset, nbytes, str(codes.dtype), int(codes.size)])
