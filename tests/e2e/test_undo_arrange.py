"""重排子图的撤销 / 重做（e2e：真实 MainWindow + 真实页）。

覆盖需求 v0.7 §5.1.1 的 11 步契约：置换表自包含、跨页重绑、被销毁的空容器
由 ``empty_cells`` 新建补回、``row_height_factors`` 还原。
"""

from __future__ import annotations

import pytest


def _prepare_2x2(mw, qtbot, page):
    """把当前页铺成 2×2，并给 (0,0) 与 (1,1) 各画一条曲线。"""
    page.rows_max = max(int(page.rows_max or 1), 5)
    page.cols_max = max(int(page.cols_max or 1), 3)
    mw.layout_manager.set_plots_visible(2, 2)
    qtbot.waitUntil(lambda: len(page.plot_widgets) >= 4, timeout=5000)
    assert page.plot_widgets[0].plot_widget.plot_variable("speed")
    assert page.plot_widgets[3].plot_widget.plot_variable("rpm")
    qtbot.wait(0)


def _curve_owner(page, var_name):
    """某条曲线当前在第几个格位（按 page.plot_widgets 的行优先序）。"""
    for index, container in enumerate(page.plot_widgets):
        pw = container.plot_widget
        if var_name in (getattr(pw, "curves", {}) or {}):
            return index
    return None


def test_arrange_then_undo_restores_cell_positions(loaded_window, qtbot):
    """交换两格后撤销：曲线回到原来的格位。"""
    from src.ui.undo_commands import PageArrangeCommand
    from src.ui.widgets.plot_arrange_commit import (
        apply_arrangement,
        build_state,
        capture_arrangement_permutation,
        snapshot_pages,
    )

    mw = loaded_window
    page = mw.current_page
    _prepare_2x2(mw, qtbot, page)
    assert _curve_owner(page, "speed") == 0
    assert _curve_owner(page, "rpm") == 3

    snapshot = snapshot_pages([page])
    state = build_state(snapshot)
    cells = state.pages[0].cells
    cells[0], cells[3] = cells[3], cells[0]

    before = capture_arrangement_permutation([page])
    apply_arrangement(snapshot, state)
    after = capture_arrangement_permutation([page])
    assert _curve_owner(page, "speed") == 3
    assert _curve_owner(page, "rpm") == 0

    command = PageArrangeCommand("重排子图", before, after, pages=[page])
    assert command.undo() is True
    assert _curve_owner(page, "speed") == 0
    assert _curve_owner(page, "rpm") == 3

    assert command.redo() is True
    assert _curve_owner(page, "speed") == 3
    assert _curve_owner(page, "rpm") == 0


def test_arrange_undo_recreates_destroyed_empty_containers(loaded_window, qtbot):
    """跨页搬入让目标页多出空容器需求：多余空容器被销毁，撤销后补回。

    重排的「空容器池」按目标格位数取；跨页搬入会让目标页的空位需求少于
    原有空容器数，多出来的空容器被销毁 —— 撤销时须按 empty_cells 新建补回。
    """
    from src.ui.undo_commands import PageArrangeCommand
    from src.ui.widgets.plot_arrange_commit import (
        apply_arrangement,
        build_state,
        capture_arrangement_permutation,
        snapshot_pages,
    )

    mw = loaded_window
    page_a = mw.current_page
    _prepare_2x2(mw, qtbot, page_a)

    page_b = mw.new_page()
    assert page_b is not None
    page_b.rows_max = max(int(page_b.rows_max or 1), 5)
    page_b.cols_max = max(int(page_b.cols_max or 1), 3)
    mw.layout_manager.set_plots_visible(2, 2)
    qtbot.waitUntil(lambda: len(page_b.plot_widgets) >= 4, timeout=5000)
    assert page_b.plot_widgets[0].plot_widget.plot_variable("speed")
    qtbot.wait(0)

    pages = [page_a, page_b]
    snapshot = snapshot_pages(pages)
    state = build_state(snapshot)
    token_b = state.pages[1].cells[0]
    assert token_b is not None
    # 把 B 页那条曲线搬到 A 页的空位 (0,1)：A 页空位需求变少，
    # 多余的空容器被销毁
    assert state.pages[0].cells[1] is None
    state.pages[0].cells[1] = token_b
    state.pages[1].cells[0] = None

    before = capture_arrangement_permutation(pages)
    apply_arrangement(snapshot, state)
    after = capture_arrangement_permutation(pages)
    assert len(page_a.plot_widgets) == 4
    assert len(page_b.plot_widgets) == 4

    command = PageArrangeCommand("重排子图", before, after, pages=pages)
    assert command.undo() is True
    assert len(page_a.plot_widgets) == 4, "撤销后 A 页四个格位都应有容器"
    assert len(page_b.plot_widgets) == 4, "撤销后 B 页四个格位都应有容器"
    assert _curve_owner(page_a, "speed") == 0
    assert _curve_owner(page_a, "rpm") == 3
    assert _curve_owner(page_b, "speed") == 0

    # 重做侧也要有断言：跨页重排的 redo 走的是另一条落地路径
    assert command.redo() is True
    assert len(page_a.plot_widgets) == 4, "重做后 A 页四个格位都应有容器"
    assert len(page_b.plot_widgets) == 4, "重做后 B 页四个格位都应有容器"


def test_arrange_undo_restores_row_height_factors(loaded_window, qtbot):
    """重排撤销要还原逐行行高（行高跟行走、不随图迁移）。"""
    from src.ui.undo_commands import PageArrangeCommand
    from src.ui.widgets.plot_arrange_commit import (
        apply_arrangement,
        build_state,
        capture_arrangement_permutation,
        snapshot_pages,
    )

    mw = loaded_window
    page = mw.current_page
    _prepare_2x2(mw, qtbot, page)
    mw.layout_manager.set_all_row_height(50)
    before_factors = dict(page.row_height_factors)

    snapshot = snapshot_pages([page])
    state = build_state(snapshot)
    cells = state.pages[0].cells
    cells[0], cells[3] = cells[3], cells[0]

    before = capture_arrangement_permutation([page])
    apply_arrangement(snapshot, state)
    after = capture_arrangement_permutation([page])

    command = PageArrangeCommand("重排子图", before, after, pages=[page])
    assert command.undo() is True
    assert page.row_height_factors == before_factors


def test_arrange_pushes_one_command_to_the_stack(loaded_window, qtbot):
    """重排提交推一条命令到撤销栈。"""
    from src.ui.widgets.plot_arrange_commit import (
        apply_arrangement,
        build_state,
        capture_arrangement_permutation,
        snapshot_pages,
    )
    from src.ui.undo_commands import PageArrangeCommand, push_undo_command

    mw = loaded_window
    page = mw.current_page
    _prepare_2x2(mw, qtbot, page)

    snapshot = snapshot_pages([page])
    state = build_state(snapshot)
    cells = state.pages[0].cells
    cells[0], cells[3] = cells[3], cells[0]

    before = capture_arrangement_permutation([page])
    apply_arrangement(snapshot, state)
    after = capture_arrangement_permutation([page])
    push_undo_command(
        mw, PageArrangeCommand("重排子图", before, after, pages=[page])
    )

    assert mw.undo_stack.undo_depth() == 1
    assert mw.undo_stack.peek_undo_label() == "重排子图"
    assert mw.undo_stack.undo() is not None
    assert _curve_owner(page, "speed") == 0
