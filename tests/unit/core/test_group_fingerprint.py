"""组指纹构建与相似度（C1，需求 v2.1 §5.4）。"""

from __future__ import annotations

from src.core.config import GROUP_FP_MAX_NAMES
from src.core.group_fingerprint import (
    build_group_fingerprint,
    hash_name,
    jaccard,
)


class TestHashName:
    def test_deterministic_16_hex(self):
        h1 = hash_name("Press")
        assert h1 == hash_name("Press")
        assert len(h1) == 16
        int(h1, 16)  # 合法十六进制

    def test_different_names_differ(self):
        assert hash_name("Press") != hash_name("press")
        assert hash_name("Press") != hash_name("Press_G0")

    def test_unicode_name_stable(self):
        assert hash_name("电池电压") == hash_name("电池电压")
        assert len(hash_name("电池电压")) == 16


class TestBuildGroupFingerprint:
    def test_names_deduped_and_order_independent(self):
        a = build_group_fingerprint(["B", "A", "B"], "Grp", "comment")
        b = build_group_fingerprint(["A", "B"], "Grp", "comment")
        assert a["names_hash"] == b["names_hash"]
        assert len(a["names_hash"]) == 2

    def test_empty_names(self):
        fp = build_group_fingerprint([], "", "")
        assert fp == {
            "acq_name": "",
            "comment": "",
            "names_hash": [],
            "truncated": False,
        }

    def test_empty_and_none_names_filtered(self):
        fp = build_group_fingerprint(["", None, "A"], None, None)
        assert len(fp["names_hash"]) == 1
        assert fp["acq_name"] == ""
        assert fp["comment"] == ""

    def test_truncated_at_limit(self):
        names = [f"C{i}" for i in range(GROUP_FP_MAX_NAMES)]
        fp = build_group_fingerprint(names)
        assert len(fp["names_hash"]) == GROUP_FP_MAX_NAMES
        assert fp["truncated"] is False

    def test_truncated_over_limit(self):
        names = [f"C{i}" for i in range(GROUP_FP_MAX_NAMES + 1)]
        fp = build_group_fingerprint(names)
        assert len(fp["names_hash"]) == GROUP_FP_MAX_NAMES
        assert fp["truncated"] is True

    def test_truncation_is_deterministic(self):
        names = [f"C{i}" for i in range(GROUP_FP_MAX_NAMES + 20)]
        assert (
            build_group_fingerprint(names)["names_hash"]
            == build_group_fingerprint(list(reversed(names)))["names_hash"]
        )

    def test_acq_and_comment_preserved(self):
        fp = build_group_fingerprint(["A"], "100ms", "100ms time synchronous")
        assert fp["acq_name"] == "100ms"
        assert fp["comment"] == "100ms time synchronous"


class TestJaccard:
    def test_identical(self):
        assert jaccard(["a", "b"], ["b", "a"]) == 1.0

    def test_disjoint(self):
        assert jaccard(["a"], ["b"]) == 0.0

    def test_partial(self):
        assert jaccard(["a", "b", "c"], ["b", "c", "d"]) == 2 / 4

    def test_empty_side_is_zero(self):
        assert jaccard([], ["a"]) == 0.0
        assert jaccard(None, None) == 0.0
