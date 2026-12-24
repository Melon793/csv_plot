"""整理布局纯模型测试（设计稿 v4 语义）。

覆盖：恒等式、可见区优先序补洞、L 形隐藏掩码、交换局部性、
块交换重叠不丢图、顶替一进一出、门禁与回填。
"""

from __future__ import annotations

from src.core.plot_arrange_model import (
    ArrangeState,
    PageState,
    backfill,
    can_commit,
    clone_state,
    insert_from_tray,
    kick_to_tray,
    move_within,
    ordered_ids,
    order_of,
    seat_visible,
    total_plots,
)


def make_state() -> ArrangeState:
    """3 页演示态：页1 3x3 可见2x2（L形隐藏）；页2 2x3 可见2x2；页3 1x3 全可见。"""
    page1 = PageState(
        "页1", rows=3, cols=3, vis_rows=2, vis_cols=2,
        cells=["a", "b", "c", None, "d", "e", "f", None, "g"],
    )
    page2 = PageState(
        "页2", rows=2, cols=3, vis_rows=2, vis_cols=2,
        cells=["h", "i", None, "j", "k", "l"],
    )
    page3 = PageState(
        "页3", rows=1, cols=3, vis_rows=1, vis_cols=3,
        cells=["m", None, "n"],
    )
    return ArrangeState([page1, page2, page3], [])


def test_total_plots_constant_after_kick_and_cross_page_insert():
    state = make_state()
    before = total_plots(state)
    assert before == 14
    kick_to_tray(state, 0, ["a"])
    kick_to_tray(state, 1, ["h"])  # 目标页腾出空位
    result = insert_from_tray(state, 1, ["a"], 0)
    assert result["ok"] is True
    assert total_plots(state) == before


def test_kick_compacts_in_visibility_first_order():
    state = make_state()
    page = state.pages[1]
    kick_to_tray(state, 1, ["h"])
    # 剩 4 图占可见序前 4 席（seat0/1/3/4）；右列 seat2 必须是空位
    assert page.cells[2] is None
    assert page.cells[3] is not None
    assert page.cells[4] is not None
    assert ordered_ids(page)[0] == "i"


def test_l_shaped_hidden_mask():
    page = make_state().pages[0]
    assert seat_visible(page, 2) is False   # 右列（1行3列）
    assert seat_visible(page, 6) is False   # 底行
    assert seat_visible(page, 3) is True    # 第二行第一列仍可见
    order = order_of(page)
    assert order[:4] == [0, 1, 3, 4]        # 可见区优先
    assert order[4:] == [2, 5, 6, 7, 8]     # 再隐藏区


def test_place_into_hole_only_moves_two_cells():
    state = make_state()
    page = state.pages[1]
    before = list(page.cells)
    move_within(state, 1, ["h"], 2)  # seat2 是空位
    assert page.cells[2] == "h"
    assert page.cells[0] is None
    assert page.cells[1] == before[1]
    assert page.cells[3] == before[3]


def test_in_page_swap_locality_2_2_to_2_3():
    """投诉案例：只动源/目标两格，隐藏右列不受牵连。"""
    state = make_state()
    page = state.pages[1]
    before = list(page.cells)
    move_within(state, 1, [before[4]], 5)
    diff = [i for i in range(len(before)) if before[i] != page.cells[i]]
    assert diff == [4, 5]
    assert page.cells[5] == before[4]
    assert page.cells[4] == before[5]


def test_full_page_replace_one_in_one_out():
    state = make_state()
    # 借页1一图把页3填满
    kick_to_tray(state, 0, ["a"])
    insert_from_tray(state, 2, ["a"], 1)
    assert len(ordered_ids(state.pages[2])) == 3
    kick_to_tray(state, 0, ["b"])
    occupant = state.pages[2].cells[0]
    result = insert_from_tray(state, 2, ["b"], 0)
    assert result["ok"] is True
    assert result["displaced"] == [occupant]
    assert state.tray == [occupant]
    assert len(ordered_ids(state.pages[2])) == 3


def test_non_full_page_replace_also_displaces():
    state = make_state()
    kick_to_tray(state, 0, ["a"])
    holes_before = sum(1 for c in state.pages[1].cells if c is None)
    occupant = state.pages[1].cells[0]
    result = insert_from_tray(state, 1, ["a"], 0)
    assert result["displaced"] == [occupant]
    assert state.tray == [occupant]
    holes_after = sum(1 for c in state.pages[1].cells if c is None)
    assert holes_after == holes_before


def test_backfill_fills_tail_holes():
    state = make_state()
    kick_to_tray(state, 0, ["a", "b"])
    placed = backfill(state, 0, allow_hidden=True)
    assert placed == 2
    assert len(ordered_ids(state.pages[0])) == 7
    assert state.tray == []


def test_backfill_default_does_not_spill_into_hidden_zone():
    """P1-14：默认 allow_hidden=False 时不把等候区图塞入隐藏格。"""
    page = PageState(
        "页",
        rows=2,
        cols=3,
        vis_rows=1,
        vis_cols=2,
        cells=["a", "b", None, None, None, None],
    )
    state = ArrangeState([page], ["x", "y"])
    assert backfill(state, 0) == 0
    assert state.tray == ["x", "y"]
    assert can_commit(state) is False
    assert all(
        page.cells[i] is None
        for i in range(len(page.cells))
        if not seat_visible(page, i)
    )

    page2 = PageState(
        "页",
        rows=2,
        cols=3,
        vis_rows=1,
        vis_cols=2,
        cells=["a", None, None, None, None, None],
    )
    state2 = ArrangeState([page2], ["x", "y"])
    assert backfill(state2, 0) == 1
    assert state2.tray == ["y"]
    assert page2.cells[1] == "x"
    assert all(
        page2.cells[i] is None
        for i in range(len(page2.cells))
        if not seat_visible(page2, i)
    )


def test_gate_requires_empty_tray():
    state = make_state()
    assert can_commit(state) is True
    kick_to_tray(state, 0, ["a"])
    assert can_commit(state) is False


def test_block_exchange_keeps_internal_order():
    state = make_state()
    page = state.pages[0]
    move_within(state, 0, ["a", "b"], 3)
    # 目标段 seat3/4 原本是 [None, 'd'] → 原图块回源段，块占目标段
    assert page.cells[3] == "a"
    assert page.cells[4] == "b"
    assert page.cells[0] == "d"
    assert page.cells[1] is None
    assert total_plots(state) == 14


def test_block_lands_in_visible_zone_order_not_hidden_column():
    """可见 2x2：块拖到 1-2 只填可见序 1-2、2-1，不跨进隐藏的 1-3。"""
    state = make_state()
    page = state.pages[1]  # 2x3 建，2x2 可见
    before = list(page.cells)
    result = move_within(state, 1, ["h", "i"], 1)  # 1-2 在格位 seat1
    assert result["ok"] is True
    assert page.cells[1] == "h"   # 1-2
    assert page.cells[3] == "i"   # 2-1（可见序下一个），不是隐藏的 1-3(seat2)
    assert page.cells[2] is None  # 隐藏右列原样
    assert page.cells[0] == before[3]  # 被顶下图的回到源段
    assert {c for c in page.cells if c} == {c for c in before if c}
    assert total_plots(state) == 14


def test_block_exchange_overlapping_source_and_target_keeps_all_plots():
    state = make_state()
    page = state.pages[0]
    ids_before = {c for c in page.cells if c}
    move_within(state, 0, ["a", "b"], 1)  # src seat0/1，可见序 tgt seat1/3
    assert page.cells[0] is None
    assert page.cells[1] == "a"
    assert page.cells[2] == "c"   # 隐藏右列不受影响
    assert page.cells[3] == "b"
    assert {c for c in page.cells if c} == ids_before
    assert total_plots(state) == 14


def test_block_over_hole_and_overlap_keeps_displaced_plot():
    """评审 P1 回归：目标段含空位且与源重叠时，被顶替图不得被覆盖丢失。"""
    page = PageState(
        "页", rows=2, cols=2, vis_rows=2, vis_cols=2,
        cells=["a", "X", None, "d"],
    )
    state = ArrangeState([page], [])
    result = move_within(state, 0, ["a", "d"], 0)
    assert result["ok"] is True
    assert page.cells[0] == "a" and page.cells[1] == "d"
    assert page.cells[3] == "X"      # 被顶替图回到源段中不在目标段的格
    assert page.cells[2] is None
    assert {c for c in page.cells if c} == {"a", "X", "d"}


def test_clone_state_is_deep():
    state = make_state()
    copied = clone_state(state)
    kicked = kick_to_tray(copied, 0, ["a"])
    assert kicked == 1
    assert "a" in state.pages[0].cells  # 原状态未被污染
    assert copied.pages[0].cells != state.pages[0].cells

# --------------------------------------------------------------------------
# Q1b：连续块刚性平移（anchor + bounds 才启用；散选回退打包）
# --------------------------------------------------------------------------
def _state(page: PageState) -> ArrangeState:
    return ArrangeState([page], [])


def test_rigid_vertical_block_moves_right_keeping_rows():
    page = PageState("页", rows=3, cols=2, vis_rows=3, vis_cols=2,
                     cells=["a", None, "b", None, "c", None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 1,
                         anchor="a", bounds=(3, 2))
    assert result["ok"] is True
    assert result["mode"] == "rigid"
    assert page.cells == [None, "a", None, "b", None, "c"]
    assert result["anchor_seat"] == 1
    assert result["clamped"] is False
    assert result["moved"] is True


def test_rigid_anchor_in_middle_lands_on_target():
    page = PageState("页", rows=3, cols=2, vis_rows=3, vis_cols=2,
                     cells=["a", None, "b", None, "c", None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 3,
                         anchor="b", bounds=(3, 2))
    assert result["mode"] == "rigid"
    assert result["anchor_seat"] == 3
    assert page.cells[1] == "a" and page.cells[3] == "b" and page.cells[5] == "c"


def test_rigid_clamps_at_edge_and_highlights_edge_seat():
    page = PageState("页", rows=3, cols=2, vis_rows=3, vis_cols=2,
                     cells=["a", None, "b", None, "c", None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 3,
                         anchor="a", bounds=(3, 2))
    assert result["mode"] == "rigid"
    assert result["clamped"] is True
    assert result["moved"] is True
    assert result["anchor_seat"] == 1   # row0 col1（贴边后停在这里）
    assert page.cells[1] == "a" and page.cells[3] == "b" and page.cells[5] == "c"


def test_rigid_no_displacement_when_already_at_edge():
    page = PageState("页", rows=3, cols=2, vis_rows=3, vis_cols=2,
                     cells=["a", None, "b", None, "c", None])
    before = list(page.cells)
    result = move_within(_state(page), 0, ["a", "b", "c"], 4,
                         anchor="a", bounds=(3, 2))
    assert result["mode"] == "rigid"
    assert result["clamped"] is True
    assert result["moved"] is False
    assert result["anchor_seat"] == 0
    assert page.cells == before


def test_rigid_horizontal_block_moves_whole_row():
    page = PageState("页", rows=2, cols=3, vis_rows=2, vis_cols=3,
                     cells=["a", "b", "c", None, None, None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 3,
                         anchor="a", bounds=(2, 3))
    assert result["mode"] == "rigid"
    assert page.cells[3:] == ["a", "b", "c"]
    assert page.cells[:3] == [None, None, None]


def test_rigid_full_rect_moves():
    page = PageState("页", rows=3, cols=3, vis_rows=3, vis_cols=3,
                     cells=["a", "b", None, "c", "d", None, None, None, None])
    result = move_within(_state(page), 0, ["a", "b", "c", "d"], 4,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "rigid"
    assert page.cells[4] == "a" and page.cells[5] == "b"
    assert page.cells[7] == "c" and page.cells[8] == "d"
    assert sorted(c for c in page.cells if c) == ["a", "b", "c", "d"]


def test_rigid_l_shape_keeps_shape():
    page = PageState("页", rows=3, cols=3, vis_rows=3, vis_cols=3,
                     cells=["a", "b", None, "c", None, None, None, None, None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 4,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "rigid"
    assert page.cells[4] == "a" and page.cells[5] == "b" and page.cells[7] == "c"


def test_rigid_ring_is_4_connected():
    page = PageState(
        "页", rows=3, cols=4, vis_rows=3, vis_cols=4,
        cells=["a", "b", "c", None, "d", None, "e", None,
               "f", "g", "h", None],
    )
    result = move_within(_state(page), 0, list("abcdefgh"), 3,
                         anchor="a", bounds=(3, 4))
    assert result["mode"] == "rigid"
    assert result["clamped"] is True
    assert result["anchor_seat"] == 1
    assert {c for c in page.cells if c} == set("abcdefgh")


def test_scatter_falls_back_to_packed():
    page = PageState("页", rows=3, cols=3, vis_rows=3, vis_cols=3,
                     cells=["a", None, None, None, None, None, None, None, "b"])
    result = move_within(_state(page), 0, ["a", "b"], 4,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "packed"
    assert page.cells[4] == "a" and page.cells[5] == "b"
    assert {c for c in page.cells if c} == {"a", "b"}


def test_diagonal_pair_falls_back_to_packed():
    page = PageState("页", rows=3, cols=3, vis_rows=3, vis_cols=3,
                     cells=["a", None, None, None, "b", None, None, None, None])
    result = move_within(_state(page), 0, ["a", "b"], 5,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "packed"


def test_index_adjacent_but_not_4_connected_falls_back():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=[None, "a", "b", None])
    result = move_within(_state(page), 0, ["a", "b"], 0,
                         anchor="a", bounds=(2, 2))
    assert result["mode"] == "packed"


def test_hidden_source_with_visible_bounds_falls_back():
    page = PageState("页", rows=3, cols=3, vis_rows=2, vis_cols=2,
                     cells=[None, None, "a", "x", "y", None, None, None, None])
    result = move_within(_state(page), 0, ["a"], 0,
                         anchor="a", bounds=(2, 2))
    assert result["mode"] == "packed"
    assert page.cells[1] is None and page.cells[3] == "x" and page.cells[4] == "y"


def test_full_bounds_allows_rigid_across_virtual_boundary():
    page = PageState("页", rows=3, cols=3, vis_rows=2, vis_cols=2,
                     cells=[None, None, None, "a", None, None, "b", None, None])
    result = move_within(_state(page), 0, ["a", "b"], 4,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "rigid"
    assert page.cells[4] == "a" and page.cells[7] == "b"


def test_rigid_overlap_down_puts_displaced_in_freed_source():
    page = PageState("页", rows=3, cols=2, vis_rows=3, vis_cols=2,
                     cells=["a", None, "b", None, "x", None])
    result = move_within(_state(page), 0, ["a", "b"], 4,
                         anchor="a", bounds=(3, 2))
    assert result["mode"] == "rigid"
    assert page.cells[0] == "x"      # 被顶图回到空出的源格
    assert page.cells[2] == "a" and page.cells[4] == "b"
    assert result["swapped"] == ["x"]


def test_rigid_mixed_holes_keeps_row_alignment():
    page = PageState("页", rows=3, cols=3, vis_rows=3, vis_cols=3,
                     cells=["a", "b", None, "d", "e", None, None, None, None])
    result = move_within(_state(page), 0, ["a", "b", "d", "e"], 5,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "rigid"
    assert page.cells[4] == "a" and page.cells[5] == "b"
    assert page.cells[7] == "d" and page.cells[8] == "e"
    assert page.cells[0] is None and page.cells[3] is None


def test_rigid_displaced_multiset_no_loss_no_duplicate():
    page = PageState("页", rows=3, cols=3, vis_rows=3, vis_cols=3,
                     cells=["a", "b", "c", "x", "y", "z", None, None, None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 3,
                         anchor="a", bounds=(3, 3))
    assert result["mode"] == "rigid"
    assert result["swapped"] == ["x", "y", "z"]
    assert page.cells[:3] == ["x", "y", "z"]
    assert page.cells[3:6] == ["a", "b", "c"]
    tokens = [c for c in page.cells if c]
    assert sorted(tokens) == sorted(["a", "b", "c", "x", "y", "z"])


def test_rigid_multi_displaced_fill_order():
    page = PageState("页", rows=2, cols=3, vis_rows=2, vis_cols=3,
                     cells=["a", "b", "x", "d", "e", "y"])
    result = move_within(_state(page), 0, ["a", "b", "d", "e"], 1,
                         anchor="a", bounds=(2, 3))
    assert result["mode"] == "rigid"
    assert result["swapped"] == ["x", "y"]
    assert page.cells[0] == "x" and page.cells[3] == "y"
    assert page.cells[1] == "a" and page.cells[2] == "b"
    assert page.cells[4] == "d" and page.cells[5] == "e"


def test_single_anchor_matches_legacy_packed_result():
    for target in (0, 4):
        page_new = PageState("页", rows=2, cols=3, vis_rows=2, vis_cols=2,
                             cells=["h", "i", None, "j", "k", "l"])
        page_old = PageState("页", rows=2, cols=3, vis_rows=2, vis_cols=2,
                             cells=["h", "i", None, "j", "k", "l"])
        new = move_within(_state(page_new), 0, ["h"], target,
                          anchor="h", bounds=(2, 2))
        old = move_within(_state(page_old), 0, ["h"], target)
        assert new["mode"] == "rigid"
        assert page_new.cells == page_old.cells
        assert new["swapped"] == old["swapped"]


def test_legacy_call_without_anchor_stays_packed():
    page = PageState("页", rows=3, cols=2, vis_rows=3, vis_cols=2,
                     cells=["a", None, "b", None, "c", None])
    result = move_within(_state(page), 0, ["a", "b", "c"], 1)
    assert result["mode"] == "packed"
    assert {"target_seats", "anchor_seat", "mode", "clamped", "moved"} <= set(result)


def test_invalid_anchor_falls_back_without_raising():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", "b", None, None])
    result = move_within(_state(page), 0, ["a", "b"], 2,
                         anchor="missing", bounds=(2, 2))
    assert result["ok"] is True
    assert result["mode"] == "packed"
    assert result["anchor_seat"] is None
    assert result["target_seats"] == [2, 3], "非法 anchor 回退 packed，仍有目标段"

    page2 = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                      cells=["a", "b", None, None])
    result2 = move_within(_state(page2), 0, ["a"], 2,
                          anchor="b", bounds=(2, 2))
    assert result2["mode"] == "packed"
    assert result2["anchor_seat"] is None
    assert result2["target_seats"] == [2]


def test_stride_uses_page_cols_not_visible_cols():
    page = PageState("页", rows=3, cols=3, vis_rows=2, vis_cols=2,
                     cells=["a", None, None, "b", None, None, None, None, None])
    result = move_within(_state(page), 0, ["a", "b"], 1,
                         anchor="a", bounds=(2, 2))
    assert result["mode"] == "rigid"
    assert result["anchor_seat"] == 1
    assert page.cells[1] == "a" and page.cells[4] == "b"
    assert page.cells[2] is None and page.cells[5] is None


def test_hidden_target_with_visible_bounds_falls_back():
    page = PageState("页", rows=3, cols=3, vis_rows=2, vis_cols=2,
                     cells=["a", None, None, None, None, None, None, None, None])
    result = move_within(_state(page), 0, ["a"], 2,   # seat2 在隐藏列
                         anchor="a", bounds=(2, 2))
    assert result["mode"] == "packed"
    assert page.cells[0] is None and page.cells[2] == "a"
    assert result["target_seats"] == [2]


def test_target_seats_rigid_horizontal_block():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", "b", "c", "d"])
    result = move_within(_state(page), 0, ["c", "d"], 1,
                         anchor="d", bounds=(2, 2))
    assert result["mode"] == "rigid"
    assert result["target_seats"] == [0, 1]
    assert result["anchor_seat"] == 1
    assert result["anchor_seat"] in result["target_seats"]


def test_target_seats_follow_block_not_pressed_cell():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", "b", "c", "d"])
    result = move_within(_state(page), 0, ["c", "d"], 1,
                         anchor="c", bounds=(2, 2))
    assert result["target_seats"] == [0, 1]
    assert result["anchor_seat"] == 0
    assert result["anchor_seat"] in result["target_seats"]


def test_target_seats_clamped_and_no_move():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", None, "c", None])
    result = move_within(_state(page), 0, ["a", "c"], 2,
                         anchor="a", bounds=(2, 2))
    assert result["mode"] == "rigid"
    assert result["clamped"] is True
    assert result["moved"] is False
    assert result["target_seats"] == [0, 2]
    assert result["anchor_seat"] == 0
    assert result["anchor_seat"] in result["target_seats"]


def test_target_seats_packed_scatter():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", "b", "c", None])
    result = move_within(_state(page), 0, ["b", "c"], 3,
                         anchor="b", bounds=(2, 2))
    assert result["mode"] == "packed"
    assert result["target_seats"] == [2, 3]
    assert result["anchor_seat"] == 2
    assert result["anchor_seat"] in result["target_seats"]


def test_target_seats_single_and_empty():
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", None, None, None])
    result = move_within(_state(page), 0, ["a"], 3,
                         anchor="a", bounds=(2, 2))
    assert result["target_seats"] == [3]
    assert result["anchor_seat"] == 3
    assert result["anchor_seat"] in result["target_seats"]

    page2 = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                      cells=["a", None, None, None])
    result2 = move_within(_state(page2), 0, ["missing"], 0,
                          anchor="missing", bounds=(2, 2))
    assert result2["ok"] is False
    assert result2["target_seats"] == []


# --------------------------------------------------------------------------
# P2-14：回填只写入按可见区优先序找到的真实空位，不压缩/搬动已有图
# --------------------------------------------------------------------------
def test_visible_and_backfill_seats_return_true_holes_in_reading_order():
    """短 cells 的缺失尾格视作空位；纯查询不改页面。"""
    from src.core.plot_arrange_model import backfill_seats, visible_seats

    page = PageState(
        "页", rows=2, cols=3, vis_rows=2, vis_cols=2,
        cells=["a", None, "h", "b", None],
    )
    before = list(page.cells)
    assert order_of(page) == [0, 1, 3, 4, 2, 5]
    assert visible_seats(page) == [0, 1, 3, 4]
    assert backfill_seats(page, allow_hidden=False) == [1, 4]
    assert backfill_seats(page, allow_hidden=True) == [1, 4, 5]
    assert page.cells == before

    # 短 cells 完全不越界：缺失的可见/隐藏格都算空，已占的 seat0/3 不算。
    short = PageState("短页", rows=2, cols=3, vis_rows=2, vis_cols=2,
                      cells=["a"])
    assert visible_seats(short) == [0, 1, 3, 4]
    assert backfill_seats(short, allow_hidden=False) == [1, 3, 4]
    assert backfill_seats(short, allow_hidden=True) == [1, 3, 4, 2, 5]
    assert short.cells == ["a"]

    # 已建=可见的页也可以有非末尾空位；零列不可见。
    plain = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                      cells=["a", None, "b", None])
    assert visible_seats(plain) == [0, 1, 2, 3]
    assert backfill_seats(plain, allow_hidden=True) == [1, 3]
    zero_cols = PageState("空列", rows=2, cols=0, vis_rows=2, vis_cols=0,
                          cells=[])
    assert visible_seats(zero_cols) == []
    assert backfill_seats(zero_cols, allow_hidden=True) == []


def test_backfill_fills_visible_hole_when_hidden_zone_already_holds_plots():
    """P2-14 红测：隐藏有图、可见有洞时旧码按总数判满而不填且重排。"""
    page = PageState(
        "页", rows=2, cols=3, vis_rows=2, vis_cols=2,
        cells=["a", None, "h", "b", "c", "d"],
    )
    state = ArrangeState([page], ["x", "y", "z"])
    assert backfill(state, 0) == 1
    assert page.cells == ["a", "x", "h", "b", "c", "d"]
    assert state.tray == ["y", "z"]
    assert can_commit(state) is False

    # 第二次没有可见空位：返回 0，不改图位也不动托盘。
    before = list(page.cells)
    assert backfill(state, 0) == 0
    assert page.cells == before
    assert state.tray == ["y", "z"]


def test_backfill_hidden_zone_only_when_revealed_and_only_true_holes():
    """展开后先可见后隐藏；隐藏已占的 seat2 保留，只补 seat5。"""
    page = PageState(
        "页", rows=2, cols=3, vis_rows=2, vis_cols=2,
        cells=["a", None, "h", "b", "c", None],
    )
    state = ArrangeState([page], ["x", "y", "z"])
    assert backfill(state, 0) == 1
    assert page.cells == ["a", "x", "h", "b", "c", None]
    assert state.tray == ["y", "z"]
    assert backfill(state, 0) == 0
    assert page.cells == ["a", "x", "h", "b", "c", None]
    assert state.tray == ["y", "z"]

    assert backfill(state, 0, allow_hidden=True) == 1
    assert page.cells == ["a", "x", "h", "b", "c", "y"]
    assert state.tray == ["z"]
    assert can_commit(state) is False


def test_backfill_hidden_reading_order_and_multiple_visible_holes():
    """3×3 可见 2×2：可见洞按 order 填完，再填隐藏 L 形；已有图原样。"""
    page = PageState(
        "页", rows=3, cols=3, vis_rows=2, vis_cols=2,
        cells=["a", None, None, "b", None, None, None, None, None],
    )
    state = ArrangeState([page], [f"v{i}" for i in range(1, 7)])
    assert backfill(state, 0) == 2
    assert page.cells == ["a", "v1", None, "b", "v2", None, None, None, None]
    assert state.tray == ["v3", "v4", "v5", "v6"]

    assert backfill(state, 0, allow_hidden=True) == 4
    assert page.cells == [
        "a", "v1", "v3", "b", "v2", "v4", "v5", "v6", None,
    ]
    assert state.tray == []
    assert can_commit(state) is True


def test_backfill_does_not_pull_occupied_plots_forward_when_tray_is_scarce():
    """不压缩回归：1 个托盘图只补阅读序第一个空位，已有图与其余空位不动。"""
    page = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", None, "b", None])
    state = ArrangeState([page], ["x"])
    assert backfill(state, 0) == 1
    assert page.cells == ["a", "x", "b", None]
    assert state.tray == []
    assert can_commit(state) is True

    # 默认不填隐藏空格，即使托盘还有图也不压缩已有图。
    page2 = PageState(
        "页", rows=2, cols=3, vis_rows=1, vis_cols=2,
        cells=["a", None, "h", "b", None, None],
    )
    state2 = ArrangeState([page2], ["x", "y"])
    assert backfill(state2, 0) == 1
    assert page2.cells == ["a", "x", "h", "b", None, None]
    assert state2.tray == ["y"]
    assert backfill(state2, 0, allow_hidden=True) == 1
    # 隐藏区阅读序是 seat2/3/4/5；seat3 已有图不动，首个隐藏空位是 seat4。
    assert page2.cells == ["a", "x", "h", "b", "y", None]
    assert state2.tray == []


def test_backfill_no_tray_or_no_holes_is_noop():
    """托盘空时 0 且不压缩；托盘有图但无候选也不改任何格位。"""
    sparse = PageState("页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                       cells=["a", None, "b", None])
    state = ArrangeState([sparse], [])
    before = list(sparse.cells)
    assert backfill(state, 0) == 0
    assert sparse.cells == before == ["a", None, "b", None]
    assert state.tray == []
    assert can_commit(state) is True

    full = PageState("满页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                     cells=["a", None, "b", None])
    state_full = ArrangeState([full], ["x", "y"])
    assert backfill(state_full, 0, allow_hidden=True) == 2
    assert full.cells == ["a", "x", "b", "y"]
    assert state_full.tray == []
    before_full = list(full.cells)
    assert backfill(state_full, 0, allow_hidden=True) == 0
    assert full.cells == before_full
    assert state_full.tray == []
    assert can_commit(state_full) is True


def test_backfill_normalizes_short_and_overlong_cells_before_filling():
    """入口正规化：短补 None 后按真实空位写；超长截到 total，非空不动。"""
    short = PageState("短页", rows=2, cols=3, vis_rows=2, vis_cols=2,
                      cells=["a"])
    state = ArrangeState([short], ["x", "y", "z", "w", "v"])
    assert backfill(state, 0) == 3
    assert short.cells == ["a", "x", None, "y", "z", None]
    assert state.tray == ["w", "v"]
    assert backfill(state, 0, allow_hidden=True) == 2
    assert short.cells == ["a", "x", "w", "y", "z", "v"]
    assert state.tray == []

    overlong = PageState("长页", rows=2, cols=2, vis_rows=2, vis_cols=2,
                         cells=["a", None, "b", None, "stale1", "stale2"])
    state2 = ArrangeState([overlong], ["x"])
    assert backfill(state2, 0) == 1
    assert overlong.cells == ["a", "x", "b", None]
    assert state2.tray == []
