"""``ColbinLazyLoader`` 单元测试（合成 CSV + 真实转换产物）。"""

from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.config import is_grouped_loader, is_lazy_loader
from src.core.data_types import decide_draw_mode
from src.core.variable_data import prepare_xy_core
from src.data import colbin_lazy_loader as ccl
from src.data.colbin_converter import COLBIN_FILENAME, META_FILENAME
from src.data.colbin_converter import convert_csv_to_colbin
from src.data.colbin_lazy_loader import ColbinLazyLoader
from src.data.loader import FastDataLoader
from src.data.temp_cache_dir import TempCacheDir


def _standard_csv(n: int = 40) -> str:
    lines = ["Time,Date,Speed,Const,Empty,Status,Tag", "s,-,km/h,V,-,-,-"]
    states = ["RUN", "IDLE", "ERR"]
    for i in range(n):
        time_text = "" if i == 5 else f"12:00:{i % 60:02d}.{i % 1000:03d}"
        date_text = "" if i == 5 else f"2024-01-{i % 28 + 1:02d}"
        speed = "" if i == 7 else f"{i * 0.5:.2f}"
        empty = "NA" if i % 2 == 0 else ""
        status = "" if i % 11 == 0 else states[i % 3]
        tag = f"tag_{i:04d}"
        lines.append(
            ",".join([time_text, date_text, speed, "42", empty, status, tag])
        )
    return "\n".join(lines) + "\n"


def _open_loader(
    tmp_path: Path,
    csv_text: str | None = None,
    *,
    name: str = "sample.csv",
    enable_enum: bool = True,
    chunksize: int = 13,
):
    src = tmp_path / name
    src.write_text(csv_text if csv_text is not None else _standard_csv(), encoding="utf-8")
    cache = TempCacheDir.create()
    res = convert_csv_to_colbin(
        str(src),
        cache.path(),
        has_unit=True,
        sep=",",
        encoding="utf-8",
        chunksize=chunksize,
        enable_enum=enable_enum,
    )
    loader = ColbinLazyLoader(str(src), cache)
    return loader, cache, res, src


class TestCapabilitiesAndAttributes:
    def test_loader_constants_and_capability_predicates(self, tmp_path: Path):
        assert ColbinLazyLoader.LOADER_TYPE == "csv_lazy"
        assert ColbinLazyLoader.IS_LAZY is True
        loader, cache, _res, _src = _open_loader(tmp_path)
        try:
            assert is_lazy_loader(loader) is True
            assert is_grouped_loader(loader) is False
            assert loader.df is None
        finally:
            loader.close()

    def test_readonly_properties_match_fast_loader(self, tmp_path: Path):
        csv_text = _standard_csv()
        src = tmp_path / "parity.csv"
        src.write_text(csv_text, encoding="utf-8")
        fast = FastDataLoader(str(src), has_unit=True, sep=",", encoding="utf-8")

        cache = TempCacheDir.create()
        convert_csv_to_colbin(
            str(src),
            cache.path(),
            has_unit=True,
            sep=",",
            encoding="utf-8",
            chunksize=13,
            enable_enum=False,
        )
        loader = ColbinLazyLoader(str(src), cache)
        try:
            assert loader.path == fast.path
            assert loader.file_size == fast.file_size
            assert loader.datalength == fast.datalength == 40
            assert loader.row_count == fast.row_count == 40
            assert loader.column_count == fast.column_count == 7
            assert loader.max_row_count == fast.max_row_count == 40
            assert loader.var_names == fast.var_names
            assert loader.units == fast.units
            assert loader.df_validity == fast.df_validity
            assert loader.time_column_name is None
            assert loader.time_channels_info == fast.time_channels_info
            assert loader.time_axis_label == "Index"
            assert loader.encoding_used == fast.encoding_used == "utf-8"
            assert loader.sep == fast.sep == ","
            assert loader.desc_rows == fast.desc_rows == 0
            assert loader.has_unit is fast.has_unit is True
            assert loader.fffd_unit_fixes == fast.fffd_unit_fixes == 0
            assert loader.dtype_repairs == fast.dtype_repairs == {}

            ts_default = loader.default_time_values
            ts_values = loader.time_values
            assert ts_default.name == "index"
            assert ts_default.tolist() == list(range(1, 41))
            pd.testing.assert_series_equal(ts_default, ts_values)
            assert loader.global_time_range == (1.0, 40.0)
            assert loader.baseline_density == 1.0

            # 返回副本，外部修改不得污染内部元数据
            units = loader.units
            units["Speed"] = "tampered"
            assert loader.units["Speed"] == "km/h"
            names = loader.var_names
            names.clear()
            assert len(loader.var_names) == 7
            validity = loader.df_validity
            validity.clear()
            assert len(loader.df_validity) == 7
            time_info = loader.time_channels_info
            time_info.clear()
            assert loader.time_channels_info == fast.time_channels_info
        finally:
            loader.close()

    def test_has_column_and_column_meta_are_zero_io(self, tmp_path: Path, monkeypatch):
        loader, _cache, _res, _src = _open_loader(tmp_path)
        try:
            def _forbid(*_args, **_kwargs):
                raise AssertionError("元数据接口不得读取磁盘")

            monkeypatch.setattr(ccl, "read_colbin_column_raw", _forbid)

            assert loader.has_column("Speed") is True
            assert loader.has_column("Missing") is False
            meta = loader.get_column_meta("Speed")
            assert meta["kind"] == "numeric"
            assert meta["all_empty"] is False
            meta["kind"] = "tampered"
            assert loader.get_column_meta("Speed")["kind"] == "numeric"
            with pytest.raises(KeyError, match="不存在"):
                loader.get_column_meta("Missing")
            assert loader.get_enum_map("Speed") == {}
        finally:
            loader.close()


class TestSeriesCacheAndDualEntry:
    def test_get_series_cache_hit_avoids_disk_reread(self, tmp_path: Path, monkeypatch):
        loader, _cache, _res, _src = _open_loader(tmp_path)
        try:
            real_read = ccl.read_colbin_column_raw
            calls: list[str] = []

            def _counted(colbin_path, col_meta, total_rows):
                calls.append(str(col_meta.get("kind")))
                return real_read(colbin_path, col_meta, total_rows)

            monkeypatch.setattr(ccl, "read_colbin_column_raw", _counted)

            first = loader.get_series("Speed")
            second = loader.get_series("Speed")
            pd.testing.assert_series_equal(first, second)
            assert calls == ["numeric"]
            assert loader._cache.misses == 1
            assert loader._cache.hits == 1
        finally:
            loader.close()

    def test_enum_dual_entry_contract(self, tmp_path: Path):
        loader, _cache, _res, _src = _open_loader(tmp_path)
        try:
            series = loader.get_series("Status")
            assert isinstance(series.dtype, pd.CategoricalDtype)
            assert set(series.cat.categories.tolist()) == {"RUN", "IDLE", "ERR"}
            assert series.iloc[1] == "IDLE"
            assert series.iloc[2] == "ERR"
            assert series.iloc[3] == "RUN"
            assert bool(pd.isna(series.iloc[0])) is True

            x_vals, codes, unit, enum_map = loader.get_value_from_name("Status")
            assert x_vals.dtype == np.float64
            assert x_vals.tolist() == list(range(1, 41))
            assert unit == "-"
            assert sorted(enum_map.values()) == ["ERR", "IDLE", "RUN"]
            assert codes.dtype == np.float32
            assert bool(np.isnan(codes[0])) is True
            assert enum_map[int(codes[1])] == "IDLE"

            x_xy, raw_y, unit_xy, text_map = loader.get_xy_arrays("Status")
            assert x_xy.dtype == np.float32
            assert x_xy.tolist() == list(range(1, 41))
            assert unit_xy == "-"
            assert text_map == enum_map
            np.testing.assert_array_equal(raw_y, codes)

            meta = loader.get_metadata("Status")
            assert meta.is_enum is True
            assert meta.is_date is False
            assert meta.is_time_of_day is False
            assert meta.enum_map == enum_map
            assert meta.sample_count == 40
            assert meta.unit == "-"
            assert decide_draw_mode(meta) == "step-post"
        finally:
            loader.close()

    def test_enum_without_missing_keeps_int32_codes(self, tmp_path: Path):
        csv_text = "State\n-\nRUN\nIDLE\nRUN\n"
        loader, _cache, _res, _src = _open_loader(tmp_path, csv_text)
        try:
            _x, codes, _unit, enum_map = loader.get_value_from_name("State")
            assert codes.dtype == np.int32
            assert codes.tolist() == [0, 1, 0]
            assert enum_map == {0: "RUN", 1: "IDLE"}
        finally:
            loader.close()

    def test_date_metadata_and_prepare_xy_core_matches_fast(self, tmp_path: Path):
        csv_text = _standard_csv()
        src = tmp_path / "dates.csv"
        src.write_text(csv_text, encoding="utf-8")
        fast = FastDataLoader(str(src), has_unit=True, sep=",", encoding="utf-8")
        loader, _cache, _res, _src = _open_loader(tmp_path, csv_text, name="dates2.csv")
        try:
            meta_time = loader.get_metadata("Time")
            assert meta_time.is_time_of_day is True
            assert meta_time.is_date is False
            assert meta_time.is_enum is False
            meta_date = loader.get_metadata("Date")
            assert meta_date.is_date is True
            assert meta_date.is_time_of_day is False

            for col in ("Time", "Date"):
                prep_fast = prepare_xy_core(
                    fast,
                    col,
                    time_channels_info=fast.time_channels_info,
                    data_frame=fast.df,
                )
                prep_lazy = prepare_xy_core(
                    loader,
                    col,
                    time_channels_info=loader.time_channels_info,
                )
                assert prep_fast.ok is True
                assert prep_lazy.ok is True
                assert prep_lazy.y_format == prep_fast.y_format
                assert prep_lazy.draw_mode == prep_fast.draw_mode
                np.testing.assert_allclose(
                    prep_lazy.x_array, prep_fast.x_array, equal_nan=True
                )
                np.testing.assert_allclose(
                    prep_lazy.y_array, prep_fast.y_array, equal_nan=True
                )
        finally:
            loader.close()

    def test_build_time_index_upgrades_dtype_beyond_float32_exact_range(
        self, tmp_path: Path
    ):
        loader, _cache, _res, _src = _open_loader(tmp_path)
        try:
            small = loader._build_time_index(10)
            assert small.dtype == np.float32
            assert small[0] == 1 and small[-1] == 10

            big = loader._build_time_index(16_777_217)
            assert big.dtype == np.float64
            assert big[:3].tolist() == [1.0, 2.0, 3.0]
            assert big[-2:].tolist() == [16_777_216.0, 16_777_217.0]
            assert big[-1] - big[-2] == 1.0
            del big

            arr = loader.get_var_time_array("Speed", expected_len=5)
            assert arr.dtype == np.float32
            assert arr.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
        finally:
            loader.close()


class TestLifecycleAndFailureSafety:
    def test_concurrent_reads_and_close_are_race_safe(self, tmp_path: Path):
        loader, cache, _res, _src = _open_loader(tmp_path)
        cache_path = cache.path()
        barrier = threading.Barrier(9)
        errors: list[BaseException] = []
        outcomes: list[str] = []
        lock = threading.Lock()

        def _worker():
            try:
                barrier.wait()
                for _ in range(10):
                    try:
                        series = loader.get_series("Speed")
                        x_arr, raw_y, _unit, _text_map = loader.get_xy_arrays("Speed")
                        assert len(series) == 40
                        assert len(x_arr) == len(raw_y) == 40
                        with lock:
                            outcomes.append("ok")
                    except KeyError as exc:
                        assert "已关闭" in str(exc)
                        with lock:
                            outcomes.append("closed")
                        break
            except BaseException as exc:  # noqa: BLE001 - 线程内错误汇总断言
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(8)]
        for t in threads:
            t.start()
        barrier.wait()
        time.sleep(0.005)
        loader.close()
        for t in threads:
            t.join(timeout=10)
            assert not t.is_alive()

        assert errors == []
        assert outcomes
        assert not os.path.exists(cache_path)
        assert loader._closed is True

        with pytest.raises(KeyError, match="已关闭"):
            loader.get_series("Speed")
        with pytest.raises(KeyError, match="已关闭"):
            loader.get_xy_arrays("Speed")
        with pytest.raises(KeyError, match="已关闭"):
            loader.get_value_from_name("Speed")
        with pytest.raises(KeyError, match="已关闭"):
            loader.get_var_time_array("Speed")
        with pytest.raises(KeyError, match="已关闭"):
            loader.get_column_meta("Speed")

        # 幂等：重复 close / release_memory 不得抛异常
        loader.close()
        loader.release_memory()
        assert not os.path.exists(cache_path)

    def test_corrupt_magic_and_missing_meta_raise_without_del_error(
        self, tmp_path: Path
    ):
        csv_text = "A\ns\n1.0\n2.0\n"
        unraisable: list = []
        old_hook = sys.unraisablehook
        sys.unraisablehook = unraisable.append
        try:
            src = tmp_path / "bad_magic.csv"
            src.write_text(csv_text, encoding="utf-8")
            cache_bad = TempCacheDir.create()
            convert_csv_to_colbin(
                str(src), cache_bad.path(), has_unit=True, encoding="utf-8"
            )
            colbin_path = os.path.join(cache_bad.path(), COLBIN_FILENAME)
            with open(colbin_path, "wb") as fh:
                fh.write(b"BADMAGIC" + b"\x00" * 8)
            with pytest.raises(ValueError):
                ColbinLazyLoader(str(src), cache_bad)
            gc.collect()
            cache_bad.cleanup()

            cache_missing_meta = TempCacheDir.create()
            convert_csv_to_colbin(
                str(src),
                cache_missing_meta.path(),
                has_unit=True,
                encoding="utf-8",
            )
            os.remove(os.path.join(cache_missing_meta.path(), META_FILENAME))
            with pytest.raises(FileNotFoundError):
                ColbinLazyLoader(str(src), cache_missing_meta)
            gc.collect()
            cache_missing_meta.cleanup()

            cache_missing_data = TempCacheDir.create()
            with pytest.raises(FileNotFoundError):
                ColbinLazyLoader(str(src), cache_missing_data)
            gc.collect()
            cache_missing_data.cleanup()
        finally:
            sys.unraisablehook = old_hook

        assert unraisable == []

    def test_meta_without_explicit_size_falls_back_to_source_stat(self, tmp_path: Path):
        csv_text = "A\ns\n1.0\n2.0\n"
        src = tmp_path / "size_fallback.csv"
        src.write_text(csv_text, encoding="utf-8")
        cache = TempCacheDir.create()
        res = convert_csv_to_colbin(
            str(src), cache.path(), has_unit=True, encoding="utf-8"
        )
        meta_path = Path(res.meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["source"].pop("size", None)
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        loader = ColbinLazyLoader(str(src), cache)
        try:
            assert loader.file_size == os.stat(src).st_size
        finally:
            loader.close()
