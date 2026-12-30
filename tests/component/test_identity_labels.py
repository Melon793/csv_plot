"""身份展示工具（C2）：裸名 / 来源标签 / tooltip 不含内部名。"""

from __future__ import annotations

from types import SimpleNamespace

from src.ui.identity_labels import (
    attribution_tooltip,
    bare_name,
    display_label,
    identity_line,
    identity_plain_line,
    load_source_index,
    source_info,
    source_short_label,
)
from src.ui.tooltip_text import identity_tooltip


class LabelLoader:
    def __init__(self, metas, index=None, channel_info=None):
        self._metas = metas
        self._index = index or {}
        self._channel_info = channel_info or {}
        self.index_calls = 0

    def get_metadata(self, name):
        return self._metas.get(name)

    def get_source_index(self):
        self.index_calls += 1
        return {key: dict(value) for key, value in self._index.items()}

    def get_channel_info(self, name):
        if name not in self._channel_info:
            raise KeyError(name)
        return self._channel_info[name]


def _meta(original, unit="bar", rate=100.0, points=428_000):
    return SimpleNamespace(
        original_name=original,
        unit=unit,
        effective_rate_hz=rate,
        sample_count=points,
    )


class TestBareName:
    def test_prefers_loader_original_name(self):
        loader = LabelLoader({"Press_G5": _meta("Press")})
        assert bare_name("Press_G5", loader) == "Press"

    def test_fallback_strips_suffix_without_meta(self):
        loader = LabelLoader({})
        assert bare_name("Press_G5", loader) == "Press"

    def test_no_loader(self):
        assert bare_name("Press_G5") == "Press"
        assert bare_name("Speed") == "Speed"


class TestSourceLabels:
    def test_none_loader_degrades(self):
        assert source_info(None, "Press") == {}
        assert source_short_label(None, "Press") == ""

    def test_ecu_and_device(self):
        loader = LabelLoader(
            {}, {"Press_G0": {"device": "Dev1", "ecu": "ECU_A", "group": "Grp"}}
        )
        assert source_short_label(loader, "Press_G0") == "ECU_A · Dev1"

    def test_group_fallback(self):
        loader = LabelLoader({}, {"Press_G0": {"group": "100ms"}})
        assert source_short_label(loader, "Press_G0") == "100ms"

    def test_index_param_avoids_refetch(self):
        loader = LabelLoader({}, {"Press_G0": {"ecu": "ECU_A"}})
        index = loader.get_source_index()
        loader.index_calls = 0
        assert source_short_label(loader, "Press_G0", index) == "ECU_A"
        assert loader.index_calls == 0


class TestDisplayLabel:
    def test_with_unit_and_badge(self):
        loader = LabelLoader(
            {"Press_G5": _meta("Press", unit="bar")},
            {"Press_G5": {"ecu": "ECU_A"}},
        )
        assert display_label(loader, "Press_G5") == "Press"
        assert display_label(loader, "Press_G5", with_unit=True) == "Press (bar)"
        assert (
            display_label(loader, "Press_G5", with_unit=True, with_badge=True)
            == "Press (bar) ·ECU_A"
        )

    def test_dash_unit_omitted(self):
        loader = LabelLoader({"X": _meta("X", unit="-")})
        assert display_label(loader, "X", with_unit=True) == "X"

    def test_no_badge_when_no_source(self):
        loader = LabelLoader({"X": _meta("X")}, {})
        assert display_label(loader, "X", with_badge=True) == "X"


class TestIdentityLine:
    def test_order_and_labels(self):
        loader = LabelLoader(
            {},
            {"Signal_X_G0": {
                "device": "Dev1", "ecu": "ECU_A", "group": "10ms",
            }},
        )
        assert identity_line(loader, "Signal_X_G0") == "ECU_A · Dev1 · 10ms"

    def test_skips_missing_fields(self):
        loader = LabelLoader({}, {"Signal_X_G0": {"group": "10ms"}})
        assert identity_line(loader, "Signal_X_G0") == "10ms"

    def test_no_source_degrades_to_empty(self):
        assert identity_line(None, "Signal_X") == ""
        assert identity_line(LabelLoader({}, {}), "Signal_X") == ""

    def test_index_param_avoids_refetch(self):
        loader = LabelLoader({}, {"Signal_X_G0": {"ecu": "ECU_A"}})
        index = loader.get_source_index()
        loader.index_calls = 0
        assert identity_line(loader, "Signal_X_G0", index) == "ECU_A"
        assert loader.index_calls == 0


class TestIdentityTooltip:
    def test_name_unit_and_source(self):
        loader = LabelLoader(
            {"Signal_X_G5": _meta("Signal_X", unit="bar")},
            {"Signal_X_G5": {
                "device": "Dev1", "ecu": "ECU_A", "group": "10ms",
            }},
        )
        text = identity_tooltip(loader, "Signal_X_G5", "bar")
        assert "<b>Signal_X</b>" in text
        assert "(bar)" in text
        assert "ECU_A · Dev1 · 10ms" in text
        assert "设备" not in text and "组 " not in text
        assert "_G" not in text
        # 采样率 / 点数不再进提示，避免提示过宽
        assert "100 Hz" not in text and "428k" not in text

    def test_no_unit_no_source_is_single_line(self):
        text = identity_tooltip(None, "Signal_X", "")
        assert "<b>Signal_X</b>" in text
        assert "<br>" not in text

    def test_dash_unit_omitted(self):
        text = identity_tooltip(None, "Signal_X", "-")
        assert "(" not in text

    def test_escapes_name_unit_and_source(self):
        loader = LabelLoader(
            {"A<B>&C_G0": _meta("A<B>&C", unit="d<g")},
            {"A<B>&C_G0": {"ecu": "E<U>", "group": "10<ms>"}},
        )
        text = identity_tooltip(loader, "A<B>&C_G0", "d<g")
        assert "&lt;" in text and "&amp;" in text
        assert "<B>" not in text and "<U>" not in text


class TestTooltips:
    def test_tooltip_contains_source_and_never_internal_name(self):
        loader = LabelLoader(
            {"Signal_X_G268": _meta("Signal_X", unit="bar")},
            {"Signal_X_G268": {
                "device": "DevA", "ecu": "EcuA", "group": "100ms",
            }},
        )
        text = identity_plain_line(loader, "Signal_X_G268")
        assert text.startswith("Signal_X · EcuA · DevA · 100ms")
        assert "100 Hz" in text
        assert "428k 点" in text
        assert "_G" not in text

    def test_tooltip_name_index_restores_bare_name_after_loader_gone(self):
        """name_index 是原始名索引，loader 失效后靠它还原裸名。

        来源索引（index）的值是 dict，查表取不到裸名；两个索引语义不同，
        不可互换。loader 关闭后 get_metadata 抛错，正则兜底剥不动来源段
        （_ECU_A_Dev1），内部名会原样漏给用户。
        """
        loader = _DestroyedLoader()
        name_index = {"Press_ECU_A_Dev1": "Press"}
        text = identity_plain_line(
            loader, "Press_ECU_A_Dev1", index={}, name_index=name_index
        )
        assert text.startswith("Press"), text
        assert "Press_ECU_A_Dev1" not in text, text

    def test_tooltip_without_name_index_still_degrades_safely(self):
        """不传 name_index 时行为不变：退正则兜底，不抛异常。"""
        loader = _DestroyedLoader()
        assert identity_plain_line(loader, "Press_G5") == "Press"

    def test_attribution_tooltip_reuses_rows(self):
        info = {
            "channel": {"name": "WaterTemp\\XCP:1"},
            "channel_group": {"acq_name": "100ms"},
            "source": {},
            "header": {"comment": ""},
        }
        loader = LabelLoader({}, channel_info={"WaterTemp\\XCP:1": info})
        text = attribution_tooltip(loader, "WaterTemp\\XCP:1")
        assert "设备 / 总线：XCP:1" in text
        assert "测量组 / 报文：100ms" in text
        assert "_G" not in text

    def test_attribution_tooltip_missing_channel(self):
        loader = LabelLoader({})
        assert attribution_tooltip(loader, "Ghost_G0") == ""
        assert attribution_tooltip(None, "Ghost_G0") == ""


class _DestroyedLoader:
    """模拟 loader 的 C++ 对象已析构：底层库抛 RuntimeError。"""

    def get_metadata(self, name):
        raise RuntimeError("Internal C++ object already deleted.")

    def get_source_index(self):
        raise RuntimeError("Internal C++ object already deleted.")


class TestDestroyedLoader:
    """析构后的 loader 不得让异常冒泡（绘制期尤其致命）。"""

    def test_bare_name_degrades_without_raising(self):
        assert bare_name("Press_G5", _DestroyedLoader()) == "Press"

    def test_source_info_degrades_without_raising(self):
        assert source_info(_DestroyedLoader(), "Press_G5") == {}
        assert source_short_label(_DestroyedLoader(), "Press_G5") == ""

    def test_display_label_and_tooltip_degrade(self):
        loader = _DestroyedLoader()
        assert display_label(loader, "Press_G5", with_badge=True) == "Press"
        assert identity_plain_line(loader, "Press_G5") == "Press"

class _BrokenAttrLoader:
    """属性访问本身就抛 RuntimeError（C++ 包装对象已析构）。"""

    def __getattr__(self, name):
        raise RuntimeError("Internal C++ object already deleted.")


class TestDestroyedLoaderAttrAccess:
    """连 getattr 都不能炸：getattr 本身也必须在 try 内。"""

    def test_bare_name_degrades(self):
        assert bare_name("Press_G5", _BrokenAttrLoader()) == "Press"

    def test_source_info_degrades(self):
        assert source_info(_BrokenAttrLoader(), "Press_G5") == {}

    def test_load_source_index_degrades(self):
        assert load_source_index(_BrokenAttrLoader()) == {}


def test_source_info_and_attribution_tooltip_degrade_on_oserror():
    """P2-9：loader 读盘抛 OSError 时不得冒泡到绘制/提示回调。"""
    from src.ui.identity_labels import attribution_tooltip

    class _OSErrorLoader:
        def get_source_index(self):
            raise OSError("disk unavailable")

        def get_channel_info(self, _name):
            raise OSError("disk unavailable")

    loader = _OSErrorLoader()
    assert source_info(loader, "Press") == {}
    assert attribution_tooltip(loader, "Press") == ""
