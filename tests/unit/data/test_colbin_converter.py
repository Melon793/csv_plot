"""`colbin_converter` 单元测试。"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.data import colbin_converter as cc
from src.data.colbin_converter import (
    COLBIN_MAGIC,
    ColbinConversionError,
    compute_chunksize,
    convert_csv_to_colbin,
    decode_str_block,
    encode_str_block,
    read_colbin_column_raw,
)
from src.data.loader import FastDataLoader


def _write_csv(path: Path, text: str, *, encoding: str = "utf-8") -> str:
    path.write_bytes(text.encode(encoding))
    return str(path)


def _load_meta(result) -> dict:
    return json.loads(Path(result.meta_path).read_text(encoding="utf-8"))


class TestPrimitives:
    def test_magic_header_and_corrupt_magic(self, tmp_path: Path):
        src = _write_csv(tmp_path / "basic.csv", "A\ns\n1.0\n2.0\n")
        res = convert_csv_to_colbin(src, tmp_path / "out", encoding="utf-8")
        meta = _load_meta(res)
        raw_file = Path(res.colbin_path).read_bytes()
        assert raw_file[:8] == COLBIN_MAGIC
        arr = read_colbin_column_raw(
            res.colbin_path, meta["columns"]["A"], meta["rows"]
        )
        np.testing.assert_array_equal(arr, np.array([1.0, 2.0], dtype=np.float32))

        bad = tmp_path / "bad.colbin"
        bad.write_bytes(b"BADMAGIC" + raw_file[8:])
        with pytest.raises(ValueError):
            read_colbin_column_raw(bad, meta["columns"]["A"], meta["rows"])

    def test_encode_decode_str_block_roundtrip(self):
        values = [
            None,
            "",
            "line\nbreak",
            "cr\rreturn",
            "nul\x00byte",
            "中文状态",
            "°C ± µ Ω #!@[]{}",
        ]
        decoded = decode_str_block(encode_str_block(values))
        assert decoded == values

        # 数值 NaN / pandas NA 也走缺失哨兵
        assert decode_str_block(encode_str_block([float("nan"), np.nan])) == [
            None,
            None,
        ]

    @pytest.mark.parametrize(
        "blob",
        [
            b"\x01\x02",
            encode_str_block(["abc"])[:-1],
            encode_str_block(["abc"])[:4],
            encode_str_block([None])[:-1],
        ],
    )
    def test_decode_str_block_truncated_raises(self, blob: bytes):
        with pytest.raises(ValueError):
            decode_str_block(blob)

    def test_compute_chunksize_clamps(self):
        # 窄表：32MB / (1*8) 远超上限 → 钳到 150k
        assert compute_chunksize(1) == 150_000
        assert compute_chunksize(0) == 150_000
        # 宽表：32MB / (10000*8) 远低于下限 → 钳到 8k
        assert compute_chunksize(10_000) == 8_000
        # 中间值保持公式（4194304 / 500 = 8388）
        assert compute_chunksize(500) == 8_388


class TestConversion:
    def test_disk_space_insufficient_raises(self, tmp_path: Path, monkeypatch):
        src = _write_csv(tmp_path / "d.csv", "A\ns\n1\n2\n")

        class _Usage:
            free = 1024

        monkeypatch.setattr(cc.shutil, "disk_usage", lambda _p: _Usage())
        with pytest.raises(ColbinConversionError):
            convert_csv_to_colbin(src, tmp_path / "out", encoding="utf-8")

    def test_zero_row_csv(self, tmp_path: Path):
        src = _write_csv(tmp_path / "empty.csv", "A,B\ns,rpm\n")
        loader = FastDataLoader(src, has_unit=True, encoding="utf-8")
        res = convert_csv_to_colbin(
            src, tmp_path / "out", has_unit=True, encoding="utf-8"
        )
        meta = _load_meta(res)

        assert res.rows == 0
        assert meta["rows"] == 0
        assert meta["validity"] == loader.df_validity
        assert meta["var_names"] == loader.var_names
        for col in meta["var_names"]:
            raw = read_colbin_column_raw(
                res.colbin_path, meta["columns"][col], meta["rows"]
            )
            assert raw == []
            assert meta["columns"][col]["chunks"] == []

    def test_enum_single_and_missing_values(self, tmp_path: Path):
        src = _write_csv(
            tmp_path / "enum_single.csv",
            "State\n-\nRUN\nRUN\nNA\nRUN\n",
        )
        res = convert_csv_to_colbin(
            src, tmp_path / "out", chunksize=2, encoding="utf-8"
        )
        meta = _load_meta(res)
        col = meta["columns"]["State"]
        assert col["kind"] == "enum"
        assert col["dtype"] == "enum_i32"
        assert meta["enum_labels"] == {"State": ["RUN"]}
        assert meta["validity"]["State"] == 0
        codes = read_colbin_column_raw(res.colbin_path, col, meta["rows"])
        assert codes.dtype == np.int32
        assert codes.tolist() == [0, 0, -1, 0]

    def test_enum_multiple_labels_with_missing(self, tmp_path: Path):
        rows = ["RUN", "IDLE", "NA", "ERR", "RUN", "n/a", "IDLE"]
        src = _write_csv(
            tmp_path / "enum_multi.csv",
            "State\n-\n" + "\n".join(rows) + "\n",
        )
        res = convert_csv_to_colbin(
            src, tmp_path / "out", chunksize=2, encoding="utf-8"
        )
        meta = _load_meta(res)
        labels = meta["enum_labels"]["State"]
        assert labels == ["RUN", "IDLE", "ERR"]
        assert meta["validity"]["State"] == 1
        codes = read_colbin_column_raw(
            res.colbin_path, meta["columns"]["State"], meta["rows"]
        )
        decoded = [None if int(c) < 0 else labels[int(c)] for c in codes]
        assert decoded == ["RUN", "IDLE", None, "ERR", "RUN", None, "IDLE"]

    def test_enum_overflow_rewrites_to_category(self, tmp_path: Path):
        values = [f"L{i:04d}" for i in range(260)]
        src = _write_csv(
            tmp_path / "overflow.csv",
            "Tag\n-\n" + "\n".join(values) + "\n",
        )
        res = convert_csv_to_colbin(
            src,
            tmp_path / "out",
            chunksize=50,
            encoding="utf-8",
            max_rows_infer=200,
        )
        meta = _load_meta(res)
        col = meta["columns"]["Tag"]
        assert col["kind"] == "category"
        assert col["dtype"] == "category"
        assert "Tag" not in meta["enum_labels"]
        assert meta["validity"]["Tag"] == -1
        assert len(col["chunks"]) == 6
        assert all(chunk[2] == "str" for chunk in col["chunks"])
        raw = read_colbin_column_raw(res.colbin_path, col, meta["rows"])
        assert raw == values

    def test_numeric_string_guard_not_enum(self, tmp_path: Path):
        lines = ["Id,N"]
        for i in range(1, 221):
            lines.append(f"{i},")
        for i in range(40):
            lines.append(f"{220 + i + 1},{1 + (i % 2)}")
        src = _write_csv(tmp_path / "guard.csv", "\n".join(lines) + "\n")
        kwargs = dict(
            has_unit=False, encoding="utf-8", max_rows_infer=200
        )
        loader = FastDataLoader(src, **kwargs)
        res = convert_csv_to_colbin(
            src, tmp_path / "out", chunksize=40, **kwargs
        )
        meta = _load_meta(res)
        col = meta["columns"]["N"]
        assert col["kind"] in ("numeric", "category")
        assert "N" not in meta["enum_labels"]
        assert meta["validity"]["N"] == loader.df_validity["N"]
        raw = read_colbin_column_raw(res.colbin_path, col, meta["rows"])
        if col["kind"] == "numeric":
            assert np.isnan(raw[:220]).all()
            np.testing.assert_array_equal(
                raw[220:], np.array([1.0, 2.0] * 20, dtype=raw.dtype)
            )
        else:
            assert raw[:220] == [None] * 220
            assert raw[220:] == ["1", "2"] * 20

    def test_cross_chunk_precision_upgrade_to_float64(self, tmp_path: Path):
        small = [0.1, 0.2, 0.3, 0.4, 0.5]
        large = [1_700_000_000_123.0 + i for i in range(5)]
        values = small + large
        src = _write_csv(
            tmp_path / "precision.csv",
            "X\n" + "\n".join(repr(v) for v in values) + "\n",
        )
        res = convert_csv_to_colbin(
            src,
            tmp_path / "out",
            has_unit=False,
            chunksize=5,
            encoding="utf-8",
        )
        meta = _load_meta(res)
        col = meta["columns"]["X"]
        assert col["kind"] == "numeric"
        assert col["dtype"] == "float64"
        assert [chunk[2] for chunk in col["chunks"]] == ["float32", "float64"]
        raw = read_colbin_column_raw(res.colbin_path, col, meta["rows"])
        assert raw.dtype == np.float64
        np.testing.assert_array_equal(
            raw[5:], np.array(large, dtype=np.float64)
        )
        np.testing.assert_allclose(
            raw[:5], np.array(small, dtype=np.float64), rtol=1e-6, atol=1e-7
        )

    def test_late_dirty_text_fallback_repairs(self, tmp_path: Path):
        vals = [str(i) for i in range(1, 26)]
        vals[14] = "ERR"   # 第 15 行
        vals[22] = "BAD"   # 第 23 行
        src = _write_csv(
            tmp_path / "dirty.csv",
            "Val\n" + "\n".join(vals) + "\n",
        )
        res = convert_csv_to_colbin(
            src,
            tmp_path / "out",
            has_unit=False,
            encoding="utf-8",
            max_rows_infer=5,
            chunksize=5,
        )
        meta = _load_meta(res)
        assert res.rows == 25
        assert meta["dtype_repairs"] == {"Val": 2}
        col = meta["columns"]["Val"]
        assert col["kind"] == "numeric"
        raw = read_colbin_column_raw(res.colbin_path, col, meta["rows"])
        assert raw.shape == (25,)
        assert np.isnan(raw[14]) and np.isnan(raw[22])
        expected = np.array(
            [float(v) if v not in ("ERR", "BAD") else np.nan for v in vals]
        )
        keep = ~np.isnan(expected)
        np.testing.assert_array_equal(raw[keep], expected[keep])
        mask = ~np.isfinite(raw)
        assert np.flatnonzero(mask).tolist() == [14, 22]

    def test_progress_callback_monotonic(self, tmp_path: Path):
        rows = [f"x{i},v{i * 0.5}" for i in range(30)]
        src = _write_csv(
            tmp_path / "progress.csv",
            "Tag,Val\n-,V\n" + "\n".join(rows) + "\n",
        )
        seen: list[int] = []
        res = convert_csv_to_colbin(
            src,
            tmp_path / "out",
            chunksize=5,
            encoding="utf-8",
            progress_cb=seen.append,
        )
        assert math.isfinite(res.elapsed_s)
        assert res.disk_bytes > 0
        assert seen[0] == 10
        assert seen[-1] == 95
        assert seen == sorted(seen)
        assert all(10 <= p <= 95 for p in seen)
        assert any(10 < p <= 90 for p in seen)

    def test_disk_usage_called_with_outdir(self, tmp_path: Path, monkeypatch):
        src = _write_csv(tmp_path / "u.csv", "A\ns\n1\n")
        calls: list[Path] = []
        real = shutil.disk_usage

        def _fake(path):
            calls.append(Path(path))
            return real(path)

        monkeypatch.setattr(cc.shutil, "disk_usage", _fake)
        out = tmp_path / "new_out"
        convert_csv_to_colbin(src, out, encoding="utf-8")
        assert calls and calls[0] == out
