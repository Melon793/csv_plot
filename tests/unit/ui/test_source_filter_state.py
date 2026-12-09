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
        "message": Counter({"Msg_A": 2, "Msg_B": 1}),
    }
    counts.update(base)
    for key, value in overrides.items():
        counts[key] = Counter(value)
    return counts


def test_group_stays_removed_but_message_is_a_dimension():
    """MDF 采集组仍不是筛选维度；BLF 报文是独立的新维度。"""
    assert DIMENSION_KEYS == ("device", "ecu", "message")
    counts = source_counts({
        "a": {"device": "Dev1", "group": "10ms", "message": "0x123 Msg"},
        "b": {"device": "Dev2"},
    })
    assert "group" not in counts
    assert counts["device"]["Dev1"] == 1
    assert counts["message"]["0x123 Msg"] == 1
    # 缺失 message 只计空值，不算真实可筛值
    assert counts["message"][""] == 1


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
    assert state.excluded["message"] == {"Msg_A", "Msg_B", ""}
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
    # message 显式置空：本用例只测 device/ecu 的“无真实值维度”语义
    counts = _counts(ecu=Counter({"": 7}), message=Counter())
    state = SourceFilterState()

    state.select_all(counts)
    assert state.enabled["device"] is True
    assert state.enabled["ecu"] is False
    assert state.enabled["message"] is False

    state.select_none(counts)
    assert state.enabled["ecu"] is False
    assert state.excluded["ecu"] == set()
    assert state.enabled["message"] is False
    assert state.excluded["message"] == set()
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
    # message 有真实值：首次反选 = 全部排除
    assert state.enabled["message"] is True
    assert state.excluded["message"] == {"Msg_A", "Msg_B"}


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
    # 缺失 message 也计空值（搜索提示必须把它当隐藏值处理）
    assert counts["message"][""] == 3
    available = available_values(counts)
    assert available["device"] == {"Dev1"}
    assert available["ecu"] == {"ECU_A"}
    assert available["message"] == set()

# ---------- 分组级「全选 / 反选」（dev/filter-popup-group-actions）----------


def test_select_all_in_only_touches_target_dimension():
    """分组全选只清目标维度的排除项，其他维度不受影响。"""
    counts = _counts()
    state = SourceFilterState()
    state.set_enabled("device", True)
    state.toggle_value("device", "Dev1", included=False)
    state.toggle_value("ecu", "ECU_A", included=False)

    state.select_all_in("device")

    assert state.excluded["device"] == set()
    assert state.excluded["ecu"] == {"ECU_A"}


def test_invert_in_flips_keep_and_exclude():
    """反选 = 保留 ↔ 排除互换。"""
    state = SourceFilterState()
    state.toggle_value("device", "Dev1", included=False)

    state.invert_in("device", {"Dev1", "Dev2"})

    assert state.excluded["device"] == {"Dev2"}

    state.invert_in("device", {"Dev1", "Dev2"})
    assert state.excluded["device"] == {"Dev1"}


def test_invert_in_is_idempotent_after_two_flips():
    """连续两次反选回到原状。"""
    state = SourceFilterState()
    state.toggle_value("ecu", "ECU_B", included=False)

    state.invert_in("ecu", {"ECU_A", "ECU_B"})
    state.invert_in("ecu", {"ECU_A", "ECU_B"})

    assert state.excluded["ecu"] == {"ECU_B"}


def test_group_batch_ops_do_not_change_enabled_state():
    """分组批量动作不自动启用维度：启停只由组头开关决定。"""
    state = SourceFilterState()
    assert state.enabled["device"] is False

    state.invert_in("device", {"Dev1", "Dev2"})
    assert state.enabled["device"] is False

    state.select_all_in("device")
    assert state.enabled["device"] is False


def test_invert_in_on_empty_present_is_noop():
    """维度无来源值时反选是 no-op，不能把已有排除项清空。"""
    state = SourceFilterState()
    state.toggle_value("device", "Dev1", included=False)

    state.invert_in("device", set())

    assert state.excluded["device"] == {"Dev1"}


def test_invert_in_covers_values_beyond_top_values_limit():
    """超过 TOP_VALUES(12) 的维度：反选后状态层仍是全量正确。"""
    values = {f"Dev{i}" for i in range(40)}
    state = SourceFilterState()

    state.invert_in("device", values)

    assert state.excluded["device"] == values
    # 再反选一次全部恢复保留
    state.invert_in("device", values)
    assert state.excluded["device"] == set()
