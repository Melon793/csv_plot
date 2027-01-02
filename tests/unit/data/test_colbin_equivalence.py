"""`colbin_converter` 与 `FastDataLoader` 的等价性测试（全合成数据）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.colbin_converter import (
    convert_csv_to_colbin,
    read_colbin_column_raw,
)
from src.data.loader import FastDataLoader


def _load_meta(result) -> dict:
    return json.loads(Path(result.meta_path).read_text(encoding="utf-8"))


def _ref_text_values(series) -> list[str | None]:
    out: list[str | None] = []
    for v in series.tolist():
        try:
            missing = v is None or bool(pd.isna(v))
        except (TypeError, ValueError):
            missing = False
        out.append(None if missing else str(v))
    return out


def _assert_equivalent(
    tmp_path: Path,
    src: str,
    *,
    chunksize: int = 13,
    out_name: str = "out",
    **kwargs,
):
    loader = FastDataLoader(src, **kwargs)
    res = convert_csv_to_colbin(
        src, tmp_path / out_name, chunksize=chunksize, **kwargs
    )
    meta = _load_meta(res)

    assert meta["format_version"] == 1
    assert meta["var_names"] == loader.var_names == res.columns
    assert meta["var_names_all"] == loader.var_names
    assert meta["units"] == loader.units
    assert meta["date_formats"] == loader.date_formats
    assert meta["fffd_unit_fixes"] == loader.fffd_unit_fixes
    assert meta["source"]["encoding"] == loader.encoding_used
    assert meta["source"]["has_unit"] == loader.has_unit
    assert meta["rows"] == loader.datalength == res.rows
    assert meta["columns"].keys() == set(loader.var_names)
    assert set(meta["validity"].keys()) == set(loader.var_names)

    d8_enum_cols = set(meta["enum_labels"].keys())

    for col in loader.var_names:
        cmeta = meta["columns"][col]
        raw = read_colbin_column_raw(res.colbin_path, cmeta, meta["rows"])
        c_validity = meta["validity"][col]
        l_validity = loader.df_validity[col]
        if col in d8_enum_cols:
            assert l_validity == -1, f"{col}: D8 枚举列 loader validity 应为 -1"
            assert c_validity in (0, 1)
        else:
            assert c_validity == l_validity, f"{col}: validity 不一致"

        series = loader.df[col]
        kind = cmeta["kind"]
        if kind == "numeric":
            arr = np.asarray(raw)
            ref = np.asarray(series.to_numpy())
            assert arr.shape == ref.shape, f"{col}: 行数不一致"
            c_missing = (
                np.isnan(arr)
                if arr.dtype.kind == "f"
                else np.zeros(arr.shape, dtype=bool)
            )
            r_missing = np.asarray(pd.isna(ref), dtype=bool)
            np.testing.assert_array_equal(
                c_missing, r_missing, err_msg=f"{col}: NaN 掩码不一致"
            )
            keep = ~r_missing
            if keep.any():
                a = arr[keep]
                r = ref[keep]
                if not np.array_equal(a, r):
                    np.testing.assert_allclose(
                        a.astype(np.float64),
                        r.astype(np.float64),
                        rtol=1e-6,
                        atol=1e-6,
                        err_msg=f"{col}: 数值超出精度口径不一致",
                    )
        elif kind == "enum":
            labels = meta["enum_labels"][col]
            codes = np.asarray(raw)
            assert codes.dtype == np.int32
            decoded = [
                None if int(c) < 0 else labels[int(c)] for c in codes.tolist()
            ]
            assert decoded == _ref_text_values(series), f"{col}: 枚举解码不一致"
        elif kind in ("date", "category"):
            assert raw == _ref_text_values(series), f"{col}: 文本列不一致"
        else:
            raise AssertionError(f"未知列类型: {kind}")

    return loader, res, meta


def _write_bytes(path: Path, text: str, encoding: str = "utf-8") -> str:
    path.write_bytes(text.encode(encoding))
    return str(path)


def test_standard_matrix_equivalence(tmp_path: Path):
    lines = ["Time,Date,Speed,Const,Empty,Status,Tag", "s,s,km/h,V,-,-,-"]
    statuses = ["RUN", "IDLE", "ERR"]
    special_speed = {
        3: "NA",
        4: "data err",
        5: "",
        6: "----",
        7: "null ",
        8: "#N/A",
        9: "inf",
        10: "-inf",
        11: "Infinity",
        12: "nan",
        13: "1.#INF",
    }
    for i in range(240):
        t = "" if i == 25 else f"12:00:{i % 60:02d}.{i % 1000:03d}"
        d = "" if i == 25 else "2024-01-02"
        speed = special_speed.get(i, f"{i * 0.5:.2f}")
        status = "" if i % 11 == 0 else statuses[i % 3]
        empty = "NA" if i % 2 == 0 else ""
        tag = f"tag_{i:04d}"
        lines.append(
            ",".join([t, d, speed, "42", empty, status, tag])
        )
    src = _write_bytes(
        tmp_path / "standard.csv", "\n".join(lines) + "\n", "utf-8"
    )
    _loader, _res, meta = _assert_equivalent(
        tmp_path, src, chunksize=13, has_unit=True, encoding="utf-8"
    )
    # 高基数 Tag 溢出降级为 category；状态列保持枚举
    assert meta["columns"]["Tag"]["kind"] == "category"
    assert meta["columns"]["Status"]["kind"] == "enum"
    assert meta["columns"]["Empty"]["kind"] == "category"


def test_duplicate_header_and_fffd_unit_equivalence(tmp_path: Path):
    lines = ["A,A,A_1,", "\ufffdC,rpm,°C,-"]
    for i in range(25):
        lines.append(f"{i},{i * 2},{i * 3},{i * 0.25}")
    src = _write_bytes(
        tmp_path / "dup_fffd.csv", "\n".join(lines) + "\n", "utf-8"
    )
    _loader, _res, meta = _assert_equivalent(
        tmp_path, src, chunksize=6, has_unit=True, encoding="utf-8"
    )
    assert meta["fffd_unit_fixes"] == 1
    assert len(meta["var_names"]) == len(set(meta["var_names"]))


def test_desc_rows_tab_crlf_equivalence(tmp_path: Path):
    lines = ["Meta1=Demo", "Meta2=Test", "Ch1\tCh2\tState", "s\tV\t-"]
    states = ["OK", "FAIL", ""]
    for i in range(28):
        lines.append(f"{i}\t{i * 2.5}\t{states[i % 3]}")
    src = _write_bytes(
        tmp_path / "desc_tab_crlf.txt",
        "\r\n".join(lines) + "\r\n",
        "utf-8",
    )
    _assert_equivalent(
        tmp_path,
        src,
        chunksize=7,
        desc_rows=2,
        sep="\t",
        has_unit=True,
        encoding="utf-8",
    )


def test_cp1252_explicit_encoding_equivalence(tmp_path: Path):
    lines = ["Temp,Note", "°C,-"]
    notes = ["café", "naïve", "résumé", ""]
    for i in range(20):
        lines.append(f"{i * 1.5},{notes[i % len(notes)]}")
    src = _write_bytes(
        tmp_path / "cp1252.csv", "\n".join(lines) + "\n", "cp1252"
    )
    _loader, _res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=4,
        has_unit=True,
        encoding="cp1252",
    )
    assert meta["source"]["encoding"] == "cp1252"
    assert meta["units"] == {"Temp": "°C", "Note": "-"}


def test_gb18030_explicit_encoding_equivalence(tmp_path: Path):
    lines = ["通道,速度,状态", "-,km/h,-"]
    states = ["正常", "故障", ""]
    for i in range(24):
        lines.append(f"{i},{i * 2.5},{states[i % 3]}")
    src = _write_bytes(
        tmp_path / "gb18030.csv", "\n".join(lines) + "\n", "gb18030"
    )
    _loader, _res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=5,
        has_unit=True,
        encoding="gb18030",
    )
    assert meta["source"]["encoding"] == "gb18030"
    assert meta["var_names"] == ["通道", "速度", "状态"]


def test_late_dirty_text_equivalence(tmp_path: Path):
    lines = ["Idx,Val,State"]
    states = ["OK", "FAIL", ""]
    for i in range(1, 26):
        val = str(i)
        if i == 15:
            val = "ERR"
        elif i == 23:
            val = "BAD"
        lines.append(f"{i},{val},{states[i % 3]}")
    src = _write_bytes(
        tmp_path / "dirty.csv", "\n".join(lines) + "\n", "utf-8"
    )
    loader, _res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=5,
        max_rows_infer=5,
        has_unit=False,
        encoding="utf-8",
    )
    assert meta["dtype_repairs"] == {"Val": 2}
    assert meta["dtype_repairs"] == loader.dtype_repairs


def test_cross_chunk_large_number_equivalence(tmp_path: Path):
    lines = ["X", "-"]
    for i in range(7):
        lines.append(repr(0.1 * (i + 1)))
    large = [1_700_000_000_000.0 + i * 2.0 for i in range(23)]
    for v in large:
        lines.append(repr(v))
    src = _write_bytes(
        tmp_path / "large.csv", "\n".join(lines) + "\n", "utf-8"
    )
    _loader, res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=7,
        has_unit=True,
        encoding="utf-8",
    )
    col = meta["columns"]["X"]
    assert col["dtype"] == "float64"
    assert col["chunks"][0][2] == "float32"
    assert any(chunk[2] == "float64" for chunk in col["chunks"])
    raw = read_colbin_column_raw(res.colbin_path, col, meta["rows"])
    assert raw.dtype == np.float64
    np.testing.assert_array_equal(
        raw[7:], np.array(large, dtype=np.float64)
    )


def test_delayed_numeric_signed_zero_equivalence(tmp_path: Path):
    """回归：前 200 行全空、后段出现 -0.00 / 0.00 的延迟数值列应原生升格 numeric 并与 FastDataLoader 等价。"""
    lines = ["Idx,Val"]
    for i in range(1, 221):
        lines.append(f"{i},")
    tail = ["-0.02", "-0.01", "-0.00", "0.00", "0.02", "0.04"] * 5
    for i, val in enumerate(tail, 221):
        lines.append(f"{i},{val}")
    src = _write_bytes(
        tmp_path / "delayed_zero.csv", "\n".join(lines) + "\n", "utf-8"
    )
    _loader, _res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=230,
        max_rows_infer=200,
        has_unit=False,
        encoding="utf-8",
    )
    assert meta["columns"]["Val"]["kind"] == "numeric"
    assert "Val" not in meta["enum_labels"]


def test_int128_sentinel_string_validity_matches_fast(tmp_path: Path):
    """回归：含 -2^127 超大整数哨兵字符串列须与 FastDataLoader 同为 validity=-1，不得误判为枚举。"""
    sentinel = "-170141183460469230000000000000000000000"
    # 单值哨兵与多值（哨兵 + 正常值）
    lines = ["SingleS,MixedS"]
    for i in range(20):
        mixed = sentinel if i % 4 == 0 else str(100 + i)
        lines.append(f"{sentinel},{mixed}")
    src = _write_bytes(
        tmp_path / "int128_sentinel.csv", "\n".join(lines) + "\n", "utf-8"
    )
    loader, _res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=7,
        has_unit=False,
        encoding="utf-8",
    )
    assert loader.df_validity["SingleS"] == -1
    assert meta["validity"]["SingleS"] == -1
    assert "SingleS" not in meta["enum_labels"]
    assert loader.df_validity["MixedS"] == -1
    assert meta["validity"]["MixedS"] == -1
    assert "MixedS" not in meta["enum_labels"]


def test_all_empty_column_zero_bytes_and_single_chunk_enum_shortcircuit(
    tmp_path: Path,
):
    """回归：全空列零字节落盘；单块即超 200 唯一值的文本列短路直写 category。"""
    lines = ["Empty,HighCard"]
    for i in range(250):
        lines.append(f",item_{i:04d}")
    src = _write_bytes(
        tmp_path / "empty_and_high.csv", "\n".join(lines) + "\n", "utf-8"
    )
    _loader, _res, meta = _assert_equivalent(
        tmp_path,
        src,
        chunksize=300,
        has_unit=False,
        encoding="utf-8",
    )
    empty_meta = meta["columns"]["Empty"]
    assert empty_meta["all_empty"] is True
    assert empty_meta["chunks"] == []
    hc_meta = meta["columns"]["HighCard"]
    assert hc_meta["kind"] == "category"
    assert len(hc_meta["chunks"]) == 1
    assert hc_meta["chunks"][0][2] == "str"
