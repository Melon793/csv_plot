"""`probe_csv_schema` 单元测试：确保与 `FastDataLoader` 头部/schema 探测逐项一致。"""

from __future__ import annotations

from pathlib import Path

from src.data.loader import FastDataLoader, SchemaProbe, probe_csv_schema


def _write_csv(path: Path, text: str, *, encoding: str = "utf-8") -> str:
    path.write_bytes(text.encode(encoding))
    return str(path)


class TestProbeCsvSchema:
    def test_standard_with_unit_matches_fast_loader(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "std.csv",
            "Time,Speed,Temp\n"
            "s,rpm,degC\n"
            "0.0,1000,25.5\n"
            "0.1,1100,26.0\n",
        )
        probe = probe_csv_schema(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")

        assert isinstance(probe, SchemaProbe)
        assert probe.var_names == loader.var_names
        assert probe.units == loader.units
        assert probe.encoding_used == loader.encoding_used
        assert probe.has_unit == loader.has_unit
        assert probe.fffd_unit_fixes == loader.fffd_unit_fixes
        assert probe.date_formats == loader.date_formats
        assert probe.dtype_map == {"Time": "float64", "Speed": "float64", "Temp": "float64"}

    def test_without_unit_fills_dash(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "no_unit.csv",
            "A,B\n"
            "1.0,2.0\n"
            "3.0,4.0\n",
        )
        probe = probe_csv_schema(p, desc_rows=0, sep=",", has_unit=False, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=0, sep=",", has_unit=False, encoding="utf-8")

        assert probe.has_unit is False
        assert probe.units == {"A": "-", "B": "-"}
        assert probe.units == loader.units

    def test_desc_rows_and_tab_separator(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "desc_tab.txt",
            "Meta1=Demo\n"
            "Meta2=Test\n"
            "Ch1\tCh2\n"
            "10\t20\n"
            "30\t40\n",
        )
        probe = probe_csv_schema(p, desc_rows=2, sep="\t", has_unit=False, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=2, sep="\t", has_unit=False, encoding="utf-8")

        assert probe.var_names == ["Ch1", "Ch2"]
        assert probe.var_names == loader.var_names
        assert probe.units == loader.units

    def test_duplicate_and_trailing_empty_header(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "dup_empty.csv",
            "A,A,A_1,\n"
            "V,V,V,-\n"
            "1,2,3,4\n",
        )
        probe = probe_csv_schema(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")

        assert probe.var_names == loader.var_names
        assert len(probe.var_names) == len(set(probe.var_names))
        assert probe.var_names[-1].startswith("Unnamed: ")

    def test_date_and_time_columns_detected(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "dates.csv",
            "Date,Time,Val\n"
            "-,-,rpm\n"
            "2026-01-01,12:00:00.123,100\n"
            "2026-01-01,12:00:00.223,200\n",
        )
        probe = probe_csv_schema(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")

        assert probe.date_formats == {"Date": "%Y-%m-%d", "Time": "%H:%M:%S.%f"}
        assert probe.parse_dates == ["Date", "Time"]
        assert probe.date_formats == loader.date_formats

    def test_fffd_unit_fix_propagated(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "fffd.csv",
            "Temp,Speed\n"
            "\ufffdC,rpm\n"
            "25.0,1000\n",
        )
        probe = probe_csv_schema(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")

        assert probe.fffd_unit_fixes == 1
        assert probe.units["Temp"] == "°C"
        assert probe.fffd_unit_fixes == loader.fffd_unit_fixes
        assert probe.units == loader.units

    def test_bad_lines_skipped_without_crash(self, tmp_path: Path):
        # _load_header_units 默认 nrows=5，坏行放在前 5 行之后的样本窗口内，
        # 验证 probe_csv_schema 的 sample 读取（on_bad_lines="skip"）跳过坏行不崩。
        lines = ["A,B\n", "s,rpm\n"]
        lines.extend(f"{i},{i * 100}\n" for i in range(1, 6))
        lines.append("6,600,EXTRA,FIELDS\n")
        lines.append("7,700\n")
        p = _write_csv(tmp_path / "bad.csv", "".join(lines))
        probe = probe_csv_schema(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")
        loader = FastDataLoader(p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8")
        assert probe.var_names == ["A", "B"]
        assert probe.dtype_map == {"A": "float64", "B": "float64"}
        assert loader.datalength == 6

    def test_max_rows_infer_limits_sample_window(self, tmp_path: Path):
        lines = ["Val\n", "rpm\n"]
        # 前 5 行是数字，第 6 行起是文本：max_rows_infer=5 应判数值列
        lines.extend(f"{i}\n" for i in range(5))
        lines.extend("TEXT\n" for _ in range(20))
        p = _write_csv(tmp_path / "infer_cap.csv", "".join(lines))

        probe_small = probe_csv_schema(
            p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8", max_rows_infer=5
        )
        probe_large = probe_csv_schema(
            p, desc_rows=0, sep=",", has_unit=True, encoding="utf-8", max_rows_infer=25
        )
        assert probe_small.dtype_map["Val"] == "float64"
        assert probe_large.dtype_map["Val"] == "category"

    def test_on_header_loaded_hook_called_once(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "hook.csv",
            "A,B\n"
            "s,V\n"
            "1,2\n",
        )
        calls: list[int] = []
        probe_csv_schema(
            p,
            desc_rows=0,
            sep=",",
            has_unit=True,
            encoding="utf-8",
            _on_header_loaded=lambda: calls.append(1),
        )
        assert calls == [1]

    def test_usecols_filters_columns(self, tmp_path: Path):
        p = _write_csv(
            tmp_path / "usecols.csv",
            "A,B,C\n"
            "s,V,rpm\n"
            "1,2,3\n"
            "4,5,6\n",
        )
        probe = probe_csv_schema(
            p,
            desc_rows=0,
            sep=",",
            has_unit=True,
            encoding="utf-8",
            usecols=[0, 2],
        )
        assert probe.var_names == ["A", "C"]
        assert set(probe.units.keys()) == {"A", "C"}
        assert set(probe.dtype_map.keys()) == {"A", "C"}
