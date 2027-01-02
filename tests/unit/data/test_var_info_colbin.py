"""COLBIN 惰性 CSV 的 var_info / file_info / file_detail 适配测试。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import colbin_lazy_loader as ccl
from src.data import file_info, var_info
from src.data.colbin_converter import convert_csv_to_colbin
from src.data.colbin_lazy_loader import ColbinLazyLoader
from src.data.file_detail import build_file_detail_rows
from src.data.file_info import build_file_rows
from src.data.loader import FastDataLoader
from src.data.temp_cache_dir import TempCacheDir
from src.data.var_info import format_size


def _colbin_csv(n: int = 240) -> str:
    lines = ["Time,Date,Speed,Empty,Status,Tag", "s,-,km/h,-,-,-"]
    states = ["RUN", "IDLE", "ERR"]
    for i in range(n):
        time_text = "" if i == 5 else f"12:00:{i % 60:02d}.{i % 1000:03d}"
        date_text = "" if i == 5 else f"2024-01-{i % 28 + 1:02d}"
        if i in (3, 7, 11):
            speed = "" if i != 7 else "nan"
        else:
            speed = f"{i * 0.25:.2f}"
        empty = "NA" if i % 2 == 0 else ""
        status = "" if i % 11 == 0 else states[i % 3]
        tag = f"tag_{i:04d}"
        lines.append(
            ",".join([time_text, date_text, speed, empty, status, tag])
        )
    return "\n".join(lines) + "\n"


@pytest.fixture
def colbin_env(tmp_path: Path):
    csv_text = _colbin_csv()
    src = tmp_path / "colbin.csv"
    src.write_text(csv_text, encoding="utf-8")
    fast = FastDataLoader(str(src), has_unit=True, sep=",", encoding="utf-8")
    cache = TempCacheDir.create()
    convert_csv_to_colbin(
        str(src),
        cache.path(),
        has_unit=True,
        sep=",",
        encoding="utf-8",
        chunksize=37,
    )
    loader = ColbinLazyLoader(str(src), cache)
    try:
        yield loader, fast, cache
    finally:
        loader.close()
        cache.cleanup()


class TestSnapshotZeroIO:
    def test_snapshot_all_column_kinds_without_disk_reads(
        self, colbin_env, monkeypatch
    ):
        loader, _fast, _cache = colbin_env

        def _forbid(*_args, **_kwargs):
            raise AssertionError("build_snapshot 不得读取 COLBIN 列数据")

        monkeypatch.setattr(ccl, "read_colbin_column_raw", _forbid)

        # 数值列
        snap_speed = var_info.build_snapshot(loader, "Speed")
        assert snap_speed.source_kind == "csv_lazy"
        assert snap_speed.length == 240
        assert snap_speed.unit == "km/h"
        assert snap_speed.is_numeric is True
        assert snap_speed.is_enum is False
        assert snap_speed.all_empty is False
        assert set(snap_speed.sections) == {"基本信息", "列信息", "文件信息"}
        assert snap_speed.sections["基本信息"][0] == ("变量名", "Speed")
        assert ("数据点总数", "240") in snap_speed.sections["基本信息"]
        speed_rows = dict(snap_speed.sections["列信息"])
        assert "说明" not in speed_rows

        # 全空列
        snap_empty = var_info.build_snapshot(loader, "Empty")
        assert snap_empty.all_empty is True
        assert snap_empty.is_numeric is False
        assert snap_empty.is_enum is False
        assert snap_empty.dtype == "object"
        empty_rows = dict(snap_empty.sections["列信息"])
        assert "全部为空值" in empty_rows["说明"]
        assert "共 240 行" in empty_rows["说明"]
        assert "非数值列" not in empty_rows["说明"]

        # 高基数文本列（枚举基数溢出后降级为 category）
        assert loader.get_column_meta("Tag")["kind"] == "category"
        snap_tag = var_info.build_snapshot(loader, "Tag")
        assert snap_tag.all_empty is False
        assert snap_tag.is_numeric is False
        assert snap_tag.is_enum is False
        tag_rows = dict(snap_tag.sections["列信息"])
        assert tag_rows["说明"] == "非数值列（category），不支持统计与绘图"

        # 日期 / 时间格式列
        time_snap = var_info.build_snapshot(loader, "Time")
        date_snap = var_info.build_snapshot(loader, "Date")
        for snap, name in ((time_snap, "Time"), (date_snap, "Date")):
            assert snap.is_numeric is False
            assert snap.is_enum is False
            assert snap.all_empty is False
            rows = dict(snap.sections["列信息"])
            assert rows["是否时间格式列"] == "是"
            assert rows["时间格式"] == loader.time_channels_info[name]
        assert loader.get_metadata("Time").is_time_of_day is True
        assert loader.get_metadata("Date").is_date is True

        # D8 枚举列
        snap_status = var_info.build_snapshot(loader, "Status")
        assert snap_status.is_enum is True
        assert snap_status.is_numeric is False
        assert snap_status.all_empty is False
        assert snap_status.dtype == "enum"
        status_rows = dict(snap_status.sections["列信息"])
        assert status_rows["枚举标签数"] == "3"
        assert (
            status_rows["说明"]
            == "低基数文本枚举列（支持阶梯绘图，不适用数值统计）"
        )

    def test_snapshot_file_info_matches_tabular_rows(self, colbin_env):
        loader, _fast, _cache = colbin_env
        snap = var_info.build_snapshot(loader, "Speed")
        rows = dict(snap.sections["文件信息"])
        assert rows[var_info.ROW_KEY_FILE_PATH].endswith("colbin.csv")
        assert rows["行数"] == "240"
        assert rows["列数"] == "6"
        assert rows["时间轴标签"] == "Index"
        assert rows["文件大小"] == format_size(loader.file_size)

    def test_snapshot_unknown_column_raises_keyerror(self, colbin_env):
        loader, _fast, _cache = colbin_env
        with pytest.raises(KeyError, match="不存在"):
            var_info.build_snapshot(loader, "NoSuchColumn")


class TestComputeStats:
    def test_numeric_stats_match_fast_loader(self, colbin_env):
        loader, fast, _cache = colbin_env
        lazy_stats = var_info.compute_stats(loader, "Speed")
        fast_stats = var_info.compute_stats(fast, "Speed")
        assert lazy_stats.computed is True
        assert fast_stats.computed is True
        for name in ("min", "max", "mean", "std"):
            assert getattr(lazy_stats, name) == pytest.approx(
                getattr(fast_stats, name), rel=1e-6, abs=1e-7
            )
        assert lazy_stats.nan_count == fast_stats.nan_count
        assert lazy_stats.inf_count == fast_stats.inf_count == 0
        assert lazy_stats.finite_count == fast_stats.finite_count
        assert lazy_stats.error == fast_stats.error == ""

    def test_enum_column_returns_zero_io_readable_error(
        self, colbin_env, monkeypatch
    ):
        loader, _fast, _cache = colbin_env

        def _forbid(*_args, **_kwargs):
            raise AssertionError("枚举列统计不得读取磁盘")

        monkeypatch.setattr(ccl, "read_colbin_column_raw", _forbid)
        stats = var_info.compute_stats(loader, "Status")
        assert stats.computed is False
        assert stats.error == "枚举类型（非数值），不适用统计"

    def test_high_cardinality_text_column_readable_error(self, colbin_env):
        loader, _fast, _cache = colbin_env
        stats = var_info.compute_stats(loader, "Tag")
        assert stats.computed is False
        assert stats.error == "非数值类型（category），不适用统计"

    def test_all_nan_numeric_column_readable_error(self):
        class _AllNanLoader:
            LOADER_TYPE = "csv_lazy"
            datalength = 3

            def get_column_meta(self, _name):
                return {"kind": "numeric", "dtype": "float32", "all_empty": True}

            def get_series(self, name):
                return pd.Series(
                    [np.nan, np.nan, np.nan], dtype="float32", name=name
                )

        stats = var_info.compute_stats(_AllNanLoader(), "Speed")
        assert stats.computed is False
        assert stats.error == "全部为 NaN/Inf，无有效样本"
        assert stats.nan_count == 3
        assert stats.finite_count == 0

    def test_zero_row_numeric_column_reports_empty(self):
        class _ZeroRowLoader:
            LOADER_TYPE = "csv_lazy"
            datalength = 0

            def get_column_meta(self, _name):
                return {"kind": "numeric", "dtype": "float32", "all_empty": True}

            def get_series(self, _name):
                raise AssertionError("0 行时不应读取列数据")

        stats = var_info.compute_stats(_ZeroRowLoader(), "Speed")
        assert stats.computed is False
        assert stats.error == "数据为空"

    def test_cancelled_stats_reports_cancelled(self, colbin_env):
        loader, _fast, _cache = colbin_env
        stats = var_info.compute_stats(
            loader, "Speed", should_cancel=lambda _name: True
        )
        assert stats.computed is False
        assert stats.error == "已取消"

    def test_closed_loader_returns_readable_error(self, colbin_env):
        loader, _fast, _cache = colbin_env
        loader.close()
        stats = var_info.compute_stats(loader, "Speed")
        assert stats.computed is False
        assert "已关闭" in stats.error


class TestFileRowsAdapters:
    def test_file_info_build_rows_for_csv_lazy(self, colbin_env):
        loader, _fast, _cache = colbin_env
        rows = dict(build_file_rows(loader, elapsed_s=1.2))
        assert "CSV 文本（惰性）" in rows["格式"]
        assert "编码：utf-8" in rows["格式"]
        assert "分隔符：','" in rows["格式"]
        assert rows["数据行数"] == "240 行"
        assert rows["加载耗时"] == "1.20 s"
        assert rows["文件大小"] == format_size(loader.file_size)
        assert rows[file_info.KEY_FILE_NAME] == "colbin.csv"

    def test_file_detail_rows_for_csv_lazy(self, colbin_env):
        loader, _fast, _cache = colbin_env
        rows = build_file_detail_rows(loader)
        values = dict(rows)
        assert [k for k, _ in rows] == [
            "文件路径",
            "文件大小",
            "行数",
            "列数",
            "时间轴标签",
        ]
        assert values["文件路径"].endswith("colbin.csv")
        assert os.path.isabs(values["文件路径"])
        assert values["文件大小"] == format_size(loader.file_size)
        assert values["行数"] == "240"
        assert values["列数"] == "6"
        assert values["时间轴标签"] == "Index"
        snap = var_info.build_snapshot(loader, "Speed")
        assert list(rows) == list(snap.sections["文件信息"])
