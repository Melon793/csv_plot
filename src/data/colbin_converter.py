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
MIN_FREE_BYTES = 500 * 1024 * 1024
COLBIN_FILENAME = "data.colbin"
META_FILENAME = "meta.json"
_STR_NULL_SENTINEL = 0xFFFFFFFF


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
    """按列数估算分块行数，使单块原始数值约 64MB，并钳制在 [1e4, 2e5]。"""
    return max(10_000, min(200_000, int((64 * 1024 * 1024) / (max(1, n_cols) * 8))))


def encode_str_block(values) -> bytes:
    """把文本序列编码为 ``<I`` 长度前缀块；缺失值写 0xFFFFFFFF。"""
    out = bytearray()
    for v in values:
        if v is None:
            out += struct.pack("<I", _STR_NULL_SENTINEL)
            continue
        try:
            missing = bool(pd.isna(v))
        except (TypeError, ValueError):
            missing = False
        if missing:
            out += struct.pack("<I", _STR_NULL_SENTINEL)
            continue
        raw = str(v).encode("utf-8")
        out += struct.pack("<I", len(raw))
        out += raw
    return bytes(out)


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
            result: list[str | None] = []
            for offset, nbytes, _dtype_str, n_rows in chunks:
                buf = _read_lz4_chunk(fh, offset, nbytes)
                values = decode_str_block(buf)
                if len(values) != int(n_rows):
                    raise ValueError("colbin 文本块行数与元数据不一致")
                result.extend(values)
            return result

        raise ValueError(f"未知的 colbin 列类型: {kind!r}")


def _append_block(fh, payload: bytes) -> tuple[int, int]:
    """把字节块追加到文件末尾（显式 seek END，防止回读后指针停在中间）。"""
    fh.seek(0, os.SEEK_END)
    offset = fh.tell()
    fh.write(payload)
    return offset, len(payload)


def _is_missing_scalar(v) -> bool:
    if v is None:
        return True
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _to_text_values(series: pd.Series) -> list[str | None]:
    values: list[str | None] = []
    for v in series.tolist():
        if _is_missing_scalar(v):
            values.append(None)
        else:
            values.append(str(v))
    return values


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

            elif state["mode"] == "numeric":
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
                if len(labels) == 0:
                    # 全空列：转写为文本 None 块，按 category/-1 收尾
                    old_arrays = _read_int32_enum_arrays(fh, state["chunks"])
                    new_chunks = []
                    for arr in old_arrays:
                        vals = [None] * int(arr.size)
                        new_chunks.append(_write_text_chunk(fh, vals))
                    state["chunks"] = new_chunks
                    state["kind"] = "category"
                    state["dtype"] = "category"
                    state["mode"] = "category"
                    _reset_category_tracker(state)
                    _feed_category_tracker(state, [])
                    validity[col] = -1
                    all_empty = True
                else:
                    all_finite_numeric = True
                    parsed_floats: list[float] = []
                    for lbl in labels:
                        try:
                            fval = float(lbl)
                        except (TypeError, ValueError, OverflowError):
                            all_finite_numeric = False
                            break
                        if not math.isfinite(fval):
                            all_finite_numeric = False
                            break
                        parsed_floats.append(fval)

                    if all_finite_numeric:
                        # 数值字符串防误判护栏：本质是延迟出现的数值文本，
                        # 回读转写为 category 文本块，不判为 D8 枚举。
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
                        validity[col] = (
                            0 if min(parsed_floats) == max(parsed_floats) else 1
                        )
                        all_empty = False
                    else:
                        state["kind"] = "enum"
                        state["dtype"] = "enum_i32"
                        validity[col] = 0 if len(labels) == 1 else 1
                        enum_labels[col] = list(labels)
                        all_empty = False

            else:  # category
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


def _process_enum_chunk(fh, state: dict, series: pd.Series) -> None:
    values = _to_text_values(series)
    labels: list[str] = state["labels"]
    label_to_code: dict[str, int] = state["label_to_code"]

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
        # 枚举基数溢出：回读已写入的 int32 码值块并转写为文本块
        old_arrays = _read_int32_enum_arrays(fh, state["chunks"])
        new_chunks: list[list] = []
        old_values: list[str | None] = []
        for arr in old_arrays:
            vals = [
                None if int(code) < 0 else labels[int(code)]
                for code in arr
            ]
            old_values.extend(vals)
            new_chunks.append(_write_text_chunk(fh, vals))
        new_chunks.append(_write_text_chunk(fh, values))

        _reset_category_tracker(state)
        _feed_category_tracker(state, old_values)
        _feed_category_tracker(state, values)

        state["chunks"] = new_chunks
        state["kind"] = "category"
        state["dtype"] = "category"
        state["mode"] = "category"
        return

    raw = np.ascontiguousarray(codes).tobytes()
    comp = _compress_bytes(raw)
    offset, nbytes = _append_block(fh, comp)
    state["chunks"].append([offset, nbytes, str(codes.dtype), int(codes.size)])
