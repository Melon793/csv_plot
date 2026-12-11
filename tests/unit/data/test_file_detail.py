"""「文件详情」弹窗的数据层：``build_file_detail_rows`` 的口径钉死。

这些断言是这个功能的**回归护栏**：弹窗要替代变量信息窗口的
「文件信息 (HDBLOCK)」分区，两边必须逐行一致 —— 否则用户在弹窗里
看到的与在变量信息窗口里看到的会不一样。
"""

from __future__ import annotations

from src.data import var_info
from src.data.file_detail import build_file_detail_rows


class TestMdfRows:
    def test_matches_variable_info_section_row_by_row(self, attr4_loader):
        """弹窗内容与变量信息窗口的文件信息分区**逐行一致**。

        这是弹窗替代原分区的前提：两处看到的必须一样。
        """
        rows = build_file_detail_rows(attr4_loader)
        snap = var_info.build_snapshot(attr4_loader, "BMS_CellVolt082")
        window_rows = snap.sections["文件信息 (HDBLOCK)"]
        assert list(rows) == list(window_rows)

    def test_mdf_has_eleven_base_rows_plus_seven_hd_rows(self, attr4_loader):
        """MDF 恒为 11 行基础 + 7 行 HD 溯源 = 18 行。

        11 行基础行**恒出**（作者/部门/项目/主题 在真实文件里值全是
        "-"，但行仍在）；HD 溯源固定 7 行（HD_ATTRIBUTION_KEYS 共 7 键）。
        """
        rows = build_file_detail_rows(attr4_loader)
        assert len(rows) == 18
        keys = [k for k, _ in rows]
        assert keys[:11] == [
            "MDF 版本",
            "文件路径",
            "文件大小",
            "通道组数",
            "变量总数",
            "作者",
            "部门",
            "项目",
            "主题",
            "起始时间",
            "文件注释",
        ]
        assert keys[11:] == [
            "数据库（Database）",
            "试验（Experiment）",
            "工作空间（Workspace）",
            "设备清单（Devices）",
            "程序描述（Program Description）",
            "工作页（WP）",
            "参考页（RP）",
        ]

    def test_missing_fields_use_dash_placeholder(self, attr4_loader):
        """缺值用 "-" 占位（行仍在）。

        与抽屉的"缺字段不给行"是**相反**的纪律：抽屉要矮，弹窗要全。
        """
        rows = dict(build_file_detail_rows(attr4_loader))
        assert rows["作者"] == "-"
        assert rows["部门"] == "-"

    def test_file_path_is_absolute(self, attr4_loader):
        """路径行必须是绝对路径（用户会直接复制这一行）。"""
        import os

        rows = dict(build_file_detail_rows(attr4_loader))
        assert os.path.isabs(rows["文件路径"])


class TestBlfRows:
    def test_blf_format_and_start_time_are_present(self, blf_loader):
        """BLF 文件详情必须给出数据格式与起始时间，而不是恒为 "-"。

        ``BLFLazyLoader`` 的格式只在 ``get_channel_info()["version"]`` 里，
        起始时间只在私有 ``_start_time_string()`` 里；文件详情若按普通属性
        取，两行都会缺失。
        """
        rows = dict(build_file_detail_rows(blf_loader))
        assert rows["数据格式"] == "BLF"
        assert rows["起始时间"] != "-"


class TestGroupCountVocabulary:
    def test_mdf_uses_channel_group_not_message_bucket(self, attr4_loader):
        """MDF 叫「通道组数」，BLF 叫「报文桶数」 —— 两者口径不同，不得混用。

        抽屉那一侧把同一个数折进了「格式」行且行名是「通道组」（无"数"字），
        弹窗沿用**变量信息窗口**的行名，两侧判定依据也不同
        （LOADER_TYPE vs source_kind），故必须钉死。
        """
        rows = dict(build_file_detail_rows(attr4_loader))
        assert "通道组数" in rows
        assert "报文桶数" not in rows


class TestTabularRows:
    def test_csv_rows_match_variable_info_section(self, csv_loader):
        """CSV 路径同样与变量信息窗口逐行一致。"""
        rows = build_file_detail_rows(csv_loader)
        snap = var_info.build_snapshot(csv_loader, "speed")
        assert list(rows) == list(snap.sections["文件信息"])

    def test_csv_uses_data_row_count_vocabulary(self, csv_loader):
        """CSV 的行数是"实际读到的行数"，与 MDF/BLF 的口径不同。"""
        rows = dict(build_file_detail_rows(csv_loader))
        assert rows["行数"] == "3"
        assert rows["列数"] == "4"


class TestNoneLoader:
    def test_none_loader_yields_no_rows(self):
        """没有 loader 时不产出行（弹窗据此不打开）。"""
        assert build_file_detail_rows(None) == []


__all__ = [
    "TestMdfRows",
    "TestGroupCountVocabulary",
    "TestTabularRows",
    "TestNoneLoader",
]
