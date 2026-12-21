"""PlotConfig.group_fingerprints / group_ref 序列化与容错（C1，V14）。"""

from __future__ import annotations

from src.core.config import GROUP_FP_MAX_NAMES
from src.core.plot_config import (
    PlotConfig,
    parse_curve_identities,
    parse_group_fingerprints,
)

FP = {
    "acq_name": "100ms",
    "comment": "100ms time synchronous",
    "names_hash": ["0" * 16, "1" * 16],
    "truncated": False,
}


class TestRoundTrip:
    def test_roundtrip_keeps_fingerprint_and_ref(self):
        cfg = PlotConfig(
            curves=["Press_G2"],
            curve_identities={
                "Press_G2": {
                    "original_name": "Press",
                    "kind": "mdf",
                    "unit": "bar",
                    "group_ref": "g0",
                }
            },
            group_fingerprints={"g0": dict(FP)},
        )
        restored = PlotConfig.from_dict(cfg.to_dict())
        assert restored == cfg
        assert restored.curve_identities["Press_G2"]["group_ref"] == "g0"
        assert restored.group_fingerprints["g0"] == FP

    def test_to_dict_omits_when_empty(self):
        assert "group_fingerprints" not in PlotConfig(curves=["a"]).to_dict()

    def test_old_template_without_fields(self):
        cfg = PlotConfig.from_dict({"curves": ["a"]})
        assert cfg.group_fingerprints == {}
        assert cfg.curve_identities == {}

    def test_dangling_group_ref_kept(self):
        """指向不存在指纹由引擎视为无组指纹，解析层不丢身份条目。"""
        cfg = PlotConfig.from_dict(
            {
                "curves": ["Press"],
                "curve_identities": {
                    "Press": {
                        "original_name": "Press",
                        "kind": "mdf",
                        "group_ref": "g9",
                    }
                },
            }
        )
        assert cfg.curve_identities["Press"]["group_ref"] == "g9"


class TestParseCurveIdentitiesGroupRef:
    def test_non_empty_str_accepted_and_stripped(self):
        out = parse_curve_identities(
            {"P": {"original_name": "P", "kind": "mdf", "group_ref": " g1 "}}
        )
        assert out["P"]["group_ref"] == "g1"

    def test_empty_or_non_str_dropped(self):
        for bad in ("", "   ", None, 1, [], {}):
            out = parse_curve_identities(
                {"P": {"original_name": "P", "kind": "mdf", "group_ref": bad}}
            )
            assert "group_ref" not in out["P"]


class TestParseGroupFingerprints:
    def test_non_dict_returns_empty(self):
        for bad in (None, [], "x", 3):
            assert parse_group_fingerprints(bad) == {}

    def test_malformed_entries_dropped(self):
        out = parse_group_fingerprints(
            {
                "g0": "not-a-dict",
                None: {"acq_name": "x"},
                "g1": {},
            }
        )
        assert out == {}

    def test_fields_type_checked(self):
        out = parse_group_fingerprints(
            {
                "g0": {
                    "acq_name": 123,
                    "comment": ["x"],
                    "names_hash": "deadbeef",
                    "truncated": "yes",
                    "unknown": 1,
                }
            }
        )
        assert out == {}

    def test_names_hash_filters_and_truncates(self):
        names = [f"{i:016x}" for i in range(GROUP_FP_MAX_NAMES + 10)]
        names_with_junk = [None, "", 3, " "] + names
        out = parse_group_fingerprints({"g0": {"names_hash": names_with_junk}})
        assert len(out["g0"]["names_hash"]) == GROUP_FP_MAX_NAMES
        assert out["g0"]["names_hash"] == names[:GROUP_FP_MAX_NAMES]

    def test_truncated_bool_only(self):
        assert parse_group_fingerprints(
            {"g0": {"names_hash": ["a"], "truncated": True}}
        )["g0"]["truncated"] is True
        assert "truncated" not in parse_group_fingerprints(
            {"g0": {"names_hash": ["a"], "truncated": 1}}
        )["g0"]

    def test_roundtrip_stable(self):
        raw = {"g0": dict(FP)}
        assert parse_group_fingerprints(raw) == raw

    def test_truncated_only_shell_is_dropped(self):
        """P2-7：仅含 truncated 布尔值的空壳条目不得保留。"""
        assert parse_group_fingerprints({"g0": {"truncated": False}}) == {}
        assert parse_group_fingerprints({"g0": {"truncated": True}}) == {}

    def test_to_dict_deep_copies_group_fingerprints(self):
        """P2-7：修改序列化结果的 names_hash 列表不得污染原 PlotConfig。"""
        cfg = PlotConfig(curves=["Press"], group_fingerprints={"g0": dict(FP)})
        dumped = cfg.to_dict()
        dumped["group_fingerprints"]["g0"]["names_hash"].append("ffffffffffffffff")
        assert len(cfg.group_fingerprints["g0"]["names_hash"]) == len(FP["names_hash"])
