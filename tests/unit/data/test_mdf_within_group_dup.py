"""MDF4 组内同名通道：命名、来源索引与逐通道寻址。

缺陷背景：同一 Channel Group 内多条同名通道在聚合时被塌缩成一条（旧实现
只用组号消歧，组内恒为同一个组号），用户因此「找不到有数据的那份」。
本文件用**合成**夹具（tests/fixtures/data_factory.py 的
with_within_group_dup，通道名 Torque）钉住修复后的行为，不含任何真实数据。

命名形态随 Step 5 改写：显示名**不含组号**（组号随文件漂移，进了名字
模板就不可移植），跨组/组内重名统一用「裸名 + 设备段」，设备不可用时
退到「裸名 + 通道号段」。
"""

from __future__ import annotations

import re

import pytest

from src.data.mdf_lazy_loader import MDFLazyLoader
from tests.fixtures.data_factory import write_mdf


def _torque_names(loader):
    return [name for name in loader.var_names if name.startswith("Torque")]


@pytest.fixture()
def loader_v4(tmp_path):
    """MDF4：两条同名通道带**可区分**的 SI 源块（设备 Dev3 / Dev4）。"""
    path = write_mdf(
        tmp_path / "within.dat",
        version="4.10",
        n=8,
        with_within_group_dup=True,
        press_si=True,
    )
    loader = MDFLazyLoader(str(path))
    yield loader
    loader.close()


@pytest.fixture()
def loader_v3(tmp_path):
    """MDF3：无 SI 块概念，设备标识不可用，改名退到通道号形态。"""
    path = write_mdf(
        tmp_path / "within3.dat",
        version="3.30",
        n=8,
        with_within_group_dup=True,
    )
    loader = MDFLazyLoader(str(path))
    yield loader
    loader.close()


class TestNaming:
    def test_within_group_duplicates_get_distinct_names(self, loader_v4):
        """两条同名兄弟必须拿到**两个**不同的显示名（不再塌缩成一条）。"""
        torque = _torque_names(loader_v4)
        assert len(torque) == 2
        assert len(set(torque)) == 2
        # 形状固定为 Torque_{ECU}_{设备}，**不含组号**
        for name in torque:
            assert re.fullmatch(r"Torque_ECU_[CD]_Dev[34]", name)

    def test_literal_names_are_never_rewritten(self, loader_v4):
        """全局唯一的字面名必须原样保留（守卫按通道判定）。"""
        assert "State" in loader_v4.var_names
        assert "Label" in loader_v4.var_names

    def test_cross_group_rename_carries_no_group_index(self, loader_v4):
        """跨组重名用「裸名 + 设备段」区分，**名字里不含组号**。

        组号随文件漂移：它进了名字，模板换个录制文件就失效（R3）。
        """
        press = [name for name in loader_v4.var_names if name.startswith("Press")]
        assert sorted(press) == ["Press_ECU_A_Dev1", "Press_ECU_B_Dev2"]
        assert not any("_G" in name for name in press)

    def test_v3_without_source_info_falls_back_to_channel_number(
        self, loader_v3
    ):
        """v3 无 SI 源块 -> 设备标识不可用 -> 退到通道号后缀。"""
        torque = _torque_names(loader_v3)
        assert len(torque) == 2
        assert len(set(torque)) == 2
        for name in torque:
            assert "~" in name
            assert loader_v3.get_metadata(name).rename_reason == (
                "channel_suffix"
            )


class TestAddressability:
    def test_every_channel_is_independently_addressable(self, loader_v4):
        """每条同名兄弟都能按显示名取到自己的数据（旧的塌缩键做不到）。"""
        for name in loader_v4.var_names:
            loader_v4.get_series(name)
        for name in _torque_names(loader_v4):
            assert len(loader_v4.get_series(name)) == 8

    def test_group_variables_lists_both_siblings(self, loader_v4):
        """按组列变量时两条兄弟都在，且顺序与文件一致。"""
        group_index = loader_v4.get_metadata(
            _torque_names(loader_v4)[0]
        ).group_index
        listed = loader_v4.get_group_variables(group_index)
        assert [_torque_names(loader_v4)[0], _torque_names(loader_v4)[1]] == [
            name for name in listed if name.startswith("Torque")
        ]


class TestSourceIndex:
    def test_source_index_covers_every_channel(self, loader_v4):
        """来源索引按通道建（不是按塌缩后的名字），条数不再缩水。"""
        index = loader_v4.get_source_index()
        for name in loader_v4.var_names:
            assert name in index

    def test_siblings_carry_distinguishable_devices(self, loader_v4):
        """两条兄弟的设备必须不同 —— 否则界面徽标也区分不出来。"""
        index = loader_v4.get_source_index()
        devices = {
            index[name].get("device") for name in _torque_names(loader_v4)
        }
        assert devices == {"Dev3", "Dev4"}


class TestRenameReason:
    def test_rename_reason_is_source_suffix_when_device_available(self, loader_v4):
        """有 SI 设备信息时，改名原因统一是「来源段」。"""
        reasons = {}
        for name in loader_v4.var_names:
            reasons[name] = loader_v4.get_metadata(name).rename_reason
        for name, reason in reasons.items():
            if name.startswith(("Torque", "Press")):
                assert reason == "source_suffix"
            else:
                assert reason == ""

    def test_rename_reason_is_channel_suffix_without_device(self, loader_v3):
        """无 SI 设备信息时，改名原因退到「通道号段」。"""
        for name in _torque_names(loader_v3):
            assert loader_v3.get_metadata(name).rename_reason == "channel_suffix"


class TestLiteralNameCollision:
    """字面名与派生名撞形时，**字面名必须保住**。

    唯一性守卫按通道判定（本通道的裸名全局唯一），而不是按名字字符串：
    派生名恰好与某个字面名同名时，要改的是派生名。
    """

    @staticmethod
    def _write(path, signals, acq_name="G0"):
        from asammdf import MDF

        mdf = MDF(version="4.10")
        mdf.append(signals, acq_name=acq_name, comment="synthetic")
        mdf.save(path)
        mdf.close()
        return path

    @staticmethod
    def _sig(value, name, source=None, n=6):
        import numpy as np
        from asammdf import Signal

        kwargs = {}
        if source is not None:
            kwargs["source"] = source
        t = np.arange(n, dtype=np.float64) * 0.1
        return Signal(
            np.linspace(value, value + 1.0, n).astype(np.float32),
            t,
            name=name,
            **kwargs,
        )

    @staticmethod
    def _source(ecu, device):
        from asammdf import Source

        return Source(
            name=ecu, path=device, comment="", source_type=1, bus_type=0
        )

    def test_literal_name_is_not_overwritten_by_derived_name(self, tmp_path):
        """字面 Foo_E1_Dev1 必须原样保留；撞形的派生名让位加序号。"""
        path = self._write(
            tmp_path / "collide.mf4",
            [
                self._sig(1.0, "Foo_E1_Dev1"),
                self._sig(2.0, "Foo", self._source("E1", "Dev1")),
                self._sig(3.0, "Foo", self._source("E2", "Dev2")),
            ],
        )
        loader = MDFLazyLoader(str(path))
        try:
            names = list(loader.var_names)
            assert len(names) == len(set(names)), "显示名重复"
            assert "Foo_E1_Dev1" in names, "字面名被改掉了"
            literal = loader.get_metadata("Foo_E1_Dev1")
            assert literal.original_name == "Foo_E1_Dev1"
            assert literal.rename_reason == ""
            derived = [
                n for n in names if n.startswith("Foo_E") and n != "Foo_E1_Dev1"
            ]
            assert sorted(derived) == ["Foo_E1_Dev1_C1", "Foo_E2_Dev2"]
        finally:
            loader.close()

    def test_original_name_containing_tilde_keeps_device_reason(self, tmp_path):
        """原名带 "~" 时不得误判成「通道号形态」（要看 token，不看显示名）。"""
        path = self._write(
            tmp_path / "tilde.mf4",
            [
                self._sig(1.0, "Odd~2", self._source("E1", "Dev1")),
                self._sig(2.0, "Odd~2", self._source("E2", "Dev2")),
            ],
        )
        loader = MDFLazyLoader(str(path))
        try:
            names = list(loader.var_names)
            assert len(names) == len(set(names)), "显示名重复"
            for name in names:
                meta = loader.get_metadata(name)
                assert meta.original_name == "Odd~2"
                assert meta.rename_reason == "source_suffix", (
                    "用的是设备标识，不该报通道号形态"
                )
        finally:
            loader.close()
