"""来源筛选状态（S1）纯逻辑测试。"""

from __future__ import annotations

from collections import Counter

from src.ui.widgets.source_filter_popup import (
    DIMENSION_KEYS,
    SourceFilterState,
    available_values,
    source_counts,
)


def _counts(**overrides):
    counts = {key: Counter() for key in DIMENSION_KEYS}
    base = {
        "device": Counter({"Dev1": 2, "Dev2": 1}),
        "ecu": Counter({"ECU_A": 2, "ECU_B": 1}),
    }
    counts.update(base)
    for key, value in overrides.items():
        counts[key] = Counter(value)
    return counts


def test_group_dimension_removed():
    """采集组 / 报文不再作为来源筛选维度；数据仍保留在 source_index。"""
    assert DIMENSION_KEYS == ("device", "ecu")
    counts = source_counts({"a": {"device": "Dev1", "group": "10ms"}})
    assert "group" not in counts
    assert counts["device"]["Dev1"] == 1


def test_default_allows_everything_and_has_no_badge():
    state = SourceFilterState()
    assert state.allows({"device": "Dev9", "ecu": "X", "group": "Y"})
    assert not state.has_active()


def test_enabled_dimension_filters_excluded_value():
    state = SourceFilterState()
    state.set_enabled("ecu", True)
    state.toggle_value("ecu", "ECU_B", included=False)

    assert state.has_active()
    assert state.allows({"ecu": "ECU_A"})
    assert not state.allows({"ecu": "ECU_B"})
    # 未启用维度不参与判断
    assert state.allows({"ecu": "ECU_A", "device": "Dev2"})


def test_disable_pauses_but_preserves_selection():
    state = SourceFilterState()
    state.set_enabled("device", True)
    state.toggle_value("device", "Dev2", included=False)
    assert not state.allows({"device": "Dev2"})

    state.set_enabled("device", False)
    assert state.allows({"device": "Dev2"})
    assert "Dev2" in state.excluded["device"]

    state.set_enabled("device", True)
    assert not state.allows({"device": "Dev2"})


def test_toggle_value_auto_enables_dimension():
    state = SourceFilterState()
    state.toggle_value("ecu", "ECU_B", included=False)
    assert state.enabled["ecu"] is True
    assert not state.allows({"ecu": "ECU_B"})


def test_select_all_invert_and_select_none():
    counts = _counts()
    state = SourceFilterState()

    state.select_all(counts)
    assert all(state.enabled[key] for key in DIMENSION_KEYS)
    assert all(not state.excluded[key] for key in DIMENSION_KEYS)
    assert not state.has_active()

    state.select_none(counts)
    assert all(state.enabled[key] for key in DIMENSION_KEYS)
    for key in DIMENSION_KEYS:
        assert state.excluded[key] == set(counts[key]) | {""}
    assert not state.allows({"device": "Dev1", "ecu": "ECU_A"})
    # 缺失来源也要被排除（全不选 = 结果为空）
    assert not state.allows({})

    state.reset()
    state.set_enabled("device", False)
    state.toggle_value("device", "Dev1", included=False)
    state.invert(counts)
    assert state.enabled["device"] is True
    # 原来排除 Dev1，反选后应只排除 Dev2
    assert state.excluded["device"] == {"Dev2"}


def test_batch_ops_skip_dimension_without_real_values():
    counts = _counts(ecu=Counter({"": 7}))
    state = SourceFilterState()

    state.select_all(counts)
    assert state.enabled["device"] is True
    assert state.enabled["ecu"] is False

    state.select_none(counts)
    assert state.enabled["ecu"] is False
    assert state.excluded["ecu"] == set()
    assert state.excluded["device"] == {"Dev1", "Dev2", ""}

    # 用户场景钢性回归：全不选后勾回单值，不得被隐藏维度清空
    state.toggle_value("device", "Dev1", True)
    assert state.allows({"device": "Dev1", "ecu": ""})
    assert not state.allows({"device": "Dev2", "ecu": ""})


def test_invert_skips_dimension_without_real_values():
    counts = _counts(ecu=Counter({"": 7}))
    state = SourceFilterState()
    state.invert(counts)
    assert state.enabled["device"] is True
    assert state.enabled["ecu"] is False
    assert state.excluded["ecu"] == set()
    # invert 只做 present - excluded，_counts 的 device 无 ""，故不含空值
    assert state.excluded["device"] == {"Dev1", "Dev2"}


def test_reconcile_resets_dimension_when_value_disappears():
    state = SourceFilterState()
    state.set_enabled("device", True)
    state.excluded["device"] = {"OldDev"}
    state.set_enabled("ecu", True)
    state.excluded["ecu"] = {"ECU_A"}

    removed = state.reconcile(_counts())

    assert "OldDev" in removed
    # 该维度恢复为全部（清空排除），而不是只删单值
    assert state.excluded["device"] == set()
    # 仍存在的值保留选择
    assert state.excluded["ecu"] == {"ECU_A"}
    assert state.enabled["device"] is True


def test_reconcile_disables_dimension_without_values():
    state = SourceFilterState()
    state.set_enabled("ecu", True)
    state.excluded["ecu"] = {"old"}

    removed = state.reconcile(_counts(ecu=Counter()))

    assert state.enabled["ecu"] is False
    assert state.excluded["ecu"] == set()
    assert "old" in removed


def test_filter_variables_refreshes_info_in_both_branches(qapp):
    """评审 P2：过滤后必须刷新信息条（空结果提示 / 已筛选计数）。"""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QLineEdit

    from src.ui.cursor_sync_manager import CursorSyncManager

    calls = []
    state_calls = []

    class _FakeMW:
        pass

    fake = _FakeMW()
    fake.var_names = ["a"]
    fake.filter_input = QLineEdit()
    fake.unit_filter_input = QLineEdit()
    fake.units = {}
    fake.list_widget = SimpleNamespace(
        show_all_rows=lambda: None,
        hide_non_matching=lambda *args, **kwargs: None,
    )
    fake._source_filter_state = SourceFilterState()
    fake._sync_filter_entry_state = lambda: state_calls.append(True)
    fake._update_variable_info = lambda: calls.append(True)
    manager = CursorSyncManager(fake)

    manager.filter_variables()  # 无过滤条件分支
    fake.filter_input.setText("zzz_no_match")
    manager.filter_variables()  # 关键词过滤分支
    assert len(calls) == 2
    assert len(state_calls) == 2


def test_source_counts_and_available_values_skip_empty_source():
    index = {
        "a": {"device": "Dev1", "ecu": "ECU_A"},
        "b": {"device": "Dev1", "ecu": ""},
        "c": {},
    }
    counts = source_counts(index)
    assert counts["device"]["Dev1"] == 2
    assert counts["device"][""] == 1
    available = available_values(counts)
    assert available["device"] == {"Dev1"}
    assert available["ecu"] == {"ECU_A"}
