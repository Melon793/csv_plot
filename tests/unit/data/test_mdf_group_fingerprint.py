"""MDF loader 组指纹与来源索引（C1，需求 v2.1 §5.4 / R5）。"""

from __future__ import annotations

import pytest

from src.core.config import GROUP_FP_MAX_NAMES
from src.data.mdf_lazy_loader import MDFLazyLoader
from tests.fixtures.data_factory import write_mdf


@pytest.fixture(scope="module")
def normal_first(tmp_path_factory):
    return write_mdf(
        tmp_path_factory.mktemp("fp_normal") / "syn.dat",
        version="4.10",
        n=8,
        press_si=True,
    )


@pytest.fixture(scope="module")
def dup_first(tmp_path_factory):
    return write_mdf(
        tmp_path_factory.mktemp("fp_dup") / "syn.dat",
        version="4.10",
        n=8,
        press_si=True,
        dup_group_first=True,
    )


@pytest.fixture(scope="module")
def big_group(tmp_path_factory):
    return write_mdf(
        tmp_path_factory.mktemp("fp_big") / "syn.dat",
        version="4.10",
        n=4,
        big_group_channels=GROUP_FP_MAX_NAMES + 2,
    )


@pytest.fixture()
def loader_a(normal_first):
    loader = MDFLazyLoader(str(normal_first))
    yield loader
    loader.close()


@pytest.fixture()
def loader_b(dup_first):
    loader = MDFLazyLoader(str(dup_first))
    yield loader
    loader.close()


class TestGroupFingerprint:
    def test_fingerprint_stable_across_group_order(self, loader_a, loader_b):
        """同一组在两份文件里 gi 不同 → names_hash 相同。

        显示名不再带组号，所以**同一个名字**在两份文件里的 gi 不同：
        组序对调后 NormalGroup 从 gi 0 挪到 gi 1，名字却稳如泰山。
        """
        gi_a = loader_a.get_var_group_index("Press_ECU_A_Dev1")  # NormalGroup
        gi_b = loader_b.get_var_group_index("Press_ECU_A_Dev1")  # NormalGroup
        assert gi_a != gi_b
        fp_a = loader_a.get_group_fingerprint(gi_a)
        fp_b = loader_b.get_group_fingerprint(gi_b)
        assert fp_a["names_hash"] == fp_b["names_hash"]
        assert fp_a["acq_name"] == fp_b["acq_name"] == "NormalGroup"
        assert fp_a["comment"] == fp_b["comment"] == "synthetic test group"

    def test_time_channel_excluded(self, loader_a):
        """主时间通道不进指纹：NormalGroup = Press + State + Label。"""
        fp = loader_a.get_group_fingerprint(
            loader_a.get_var_group_index("Press_ECU_A_Dev1")
        )
        assert len(fp["names_hash"]) == 3
        assert fp["truncated"] is False

    def test_duplicate_group_fingerprint_differs(self, loader_a):
        fp_normal = loader_a.get_group_fingerprint(
            loader_a.get_var_group_index("Press_ECU_A_Dev1")
        )
        fp_dup = loader_a.get_group_fingerprint(
            loader_a.get_var_group_index("Press_ECU_B_Dev2")
        )
        assert fp_normal["names_hash"] != fp_dup["names_hash"]
        assert fp_dup["acq_name"] == "DupGroup"

    def test_truncated_flag_over_limit(self, big_group):
        loader = MDFLazyLoader(str(big_group))
        try:
            gi = loader.get_var_group_index("Big_000")
            fp = loader.get_group_fingerprint(gi)
            assert fp["truncated"] is True
            assert len(fp["names_hash"]) == GROUP_FP_MAX_NAMES
        finally:
            loader.close()

    def test_returned_dict_is_copy(self, loader_a):
        gi = loader_a.get_var_group_index("Press_ECU_A_Dev1")
        fp = loader_a.get_group_fingerprint(gi)
        fp["names_hash"].append("junk")
        fp["acq_name"] = "mutated"
        fresh = loader_a.get_group_fingerprint(gi)
        assert "junk" not in fresh["names_hash"]
        assert fresh["acq_name"] == "NormalGroup"

    def test_invalid_group_raises_keyerror(self, loader_a):
        with pytest.raises(KeyError):
            loader_a.get_group_fingerprint(9999)


class TestSourceIndex:
    def test_si_fields_per_group(self, loader_a):
        index = loader_a.get_source_index()
        assert index["Press_ECU_A_Dev1"] == {
            "device": "Dev1",
            "ecu": "ECU_A",
            "group": "NormalGroup",
        }
        assert index["Press_ECU_B_Dev2"] == {
            "device": "Dev2",
            "ecu": "ECU_B",
            "group": "DupGroup",
        }

    def test_non_press_channels_have_group_only(self, loader_a):
        index = loader_a.get_source_index()
        assert index["State"] == {"group": "NormalGroup"}
        assert index["Label"] == {"group": "NormalGroup"}

    def test_v3_artifact_source_filtered(self, tmp_path):
        path = write_mdf(
            tmp_path / "v3.dat", version="3.30", n=4, press_si=True
        )
        loader = MDFLazyLoader(str(path))
        try:
            index = loader.get_source_index()
            # v3 无 SI 块概念 → 设备段不可用 → 显示名退到通道号形态
            assert "Press_~1" in index
            # v3 无 acq_name 概念，组名回退到 channel group 注释
            assert "ecu" not in index["Press_~1"]
            assert index["Press_~1"]["group"] == "synthetic test group"
        finally:
            loader.close()

    def test_returned_dict_is_copy(self, loader_a):
        first = loader_a.get_source_index()
        first["Press_ECU_A_Dev1"]["device"] = "mutated"
        first["Press_ECU_A_Dev1"]["extra"] = "x"
        second = loader_a.get_source_index()
        assert second["Press_ECU_A_Dev1"]["device"] == "Dev1"
        assert "extra" not in second["Press_ECU_A_Dev1"]

    def test_closed_loader_raises(self, normal_first):
        loader = MDFLazyLoader(str(normal_first))
        loader.close()
        with pytest.raises(KeyError):
            loader.get_source_index()
        with pytest.raises(KeyError):
            loader.get_group_fingerprint(0)
