from __future__ import annotations

import pytest

from src.core.report_annotation import (
    MAX_ANNOTATIONS_PER_PLOT,
    MAX_UNDO_STEPS,
    ReportAnnotation,
    ReportAnnotationHistory,
)


def _item(index: int = 0, *, plot_id: str = "plot-1") -> ReportAnnotation:
    return ReportAnnotation.create(
        "rect",
        [(float(index), 0.0), (float(index + 1), 1.0)],
        plot_id=plot_id,
        id=f"annotation-{plot_id}-{index}",
    )


def test_fifty_changes_can_all_be_undone_and_redone() -> None:
    history = ReportAnnotationHistory()
    items = tuple(_item(index) for index in range(MAX_UNDO_STEPS))
    for item in items:
        history = history.add(item)
    assert history.undo_steps == MAX_UNDO_STEPS
    for remaining in range(MAX_UNDO_STEPS - 1, -1, -1):
        history = history.undo()
        assert len(history.items) == remaining
    assert history.items == () and history.redo_steps == MAX_UNDO_STEPS
    for restored in range(1, MAX_UNDO_STEPS + 1):
        history = history.redo()
        assert len(history.items) == restored
    assert history.items == items and history.undo_steps == MAX_UNDO_STEPS


def test_history_depth_counts_undoable_changes_not_current_snapshot() -> None:
    history = ReportAnnotationHistory()
    for index in range(MAX_UNDO_STEPS + 3):
        history = history.add(_item(index))
    assert history.undo_steps == MAX_UNDO_STEPS
    for _ in range(MAX_UNDO_STEPS):
        history = history.undo()
    assert len(history.items) == 3
    assert history.undo() is history


def test_add_update_delete_and_style_change_are_undoable() -> None:
    item = _item()
    added = ReportAnnotationHistory().add(item)
    styled = added.update(item.id, stroke_color="#FF0000", font_size_pt=20.0)
    moved = styled.update(item.id, points=((2.0, 3.0), (4.0, 5.0)))
    deleted = moved.remove(item.id)
    assert deleted.items == ()
    assert deleted.undo().items[0].points == ((2.0, 3.0), (4.0, 5.0))
    assert deleted.undo().undo().items[0].font_size_pt == 20.0
    assert deleted.undo().undo().undo().items == (item,)


def test_new_change_clears_redo_branch() -> None:
    first = ReportAnnotationHistory().add(_item(0)).add(_item(1))
    undone = first.undo().undo()
    assert undone.redo_steps == 2
    changed = undone.add(_item(9))
    assert changed.redo_steps == 0
    assert changed.redo() is changed


def test_noop_commands_and_out_of_range_undo_do_not_create_steps() -> None:
    item = _item()
    history = ReportAnnotationHistory((item,))
    assert history.add(item) is history
    assert history.update("missing", stroke_width_pt=2.0) is history
    assert history.update(item.id, stroke_width_pt=1.0) is history
    assert history.remove("missing") is history
    assert history.undo() is history and history.redo() is history


def test_one_gesture_with_many_mutations_is_exactly_one_undo_step() -> None:
    first, second = _item(0), _item(1)
    baseline = ReportAnnotationHistory()
    history = baseline.begin_batch()
    history = history.add(first).add(second)
    history = history.update(first.id, stroke_width_pt=4.0)
    history = history.update(second.id, font_size_pt=18.0)
    history = history.remove_many((first.id,))
    assert history.undo_steps == 0
    history = history.end_batch()
    assert history.undo_steps == 1
    assert len(history.items) == 1
    assert history.undo().items == baseline.items
    assert history.undo().undo_steps == 0
    assert history.undo().redo_steps == 1
    assert history.redo().items == history.items


def test_cancelled_gesture_restores_baseline_without_history_garbage() -> None:
    baseline = ReportAnnotationHistory((_item(0),))
    cancelled = baseline.begin_batch().add(_item(1)).remove("annotation-plot-1-0")
    cancelled = cancelled.cancel_batch()
    assert cancelled == baseline
    assert cancelled.undo_steps == 0 and cancelled.redo_steps == 0


def test_exception_path_can_cancel_in_finally_without_losing_baseline() -> None:
    baseline = ReportAnnotationHistory((_item(0),))
    history = baseline.begin_batch()
    try:
        history = history.add(_item(1))
        raise RuntimeError("synthetic gesture failure")
    except RuntimeError:
        history = history.cancel_batch()
    assert history == baseline


def test_gesture_that_returns_to_baseline_records_nothing() -> None:
    item = _item()
    baseline = ReportAnnotationHistory((item,))
    history = baseline.begin_batch().remove(item.id).add(item).end_batch()
    assert history == baseline


def test_batch_load_replace_is_one_step_and_invalid_rows_are_skipped() -> None:
    baseline = ReportAnnotationHistory((_item(0),))
    raw = [_item(1).to_dict(), None, _item(2).to_dict()]
    loaded = baseline.begin_batch()
    loaded = loaded.load(raw)
    assert loaded.undo_steps == 0
    loaded = loaded.end_batch()
    assert loaded.undo_steps == 1
    assert [item.id for item in loaded.items] == [
        "annotation-plot-1-1",
        "annotation-plot-1-2",
    ]
    assert loaded.undo().items == baseline.items
    assert loaded.undo().undo_steps == 0
    assert loaded.undo().redo_steps == 1


def test_load_append_respects_per_plot_limit_and_duplicate_ids() -> None:
    baseline = ReportAnnotationHistory(
        tuple(_item(index) for index in range(MAX_ANNOTATIONS_PER_PLOT - 1))
    )
    duplicate = _item(0).to_dict() | {"text": "first duplicate wins"}
    loaded = baseline.load(
        [duplicate, _item(99).to_dict(), _item(100).to_dict()], append=True
    )
    assert len(loaded.items) == MAX_ANNOTATIONS_PER_PLOT
    assert len({item.id for item in loaded.items}) == MAX_ANNOTATIONS_PER_PLOT
    assert loaded.items[-1].text == "first duplicate wins"
    assert loaded.items[-1].id not in {item.id for item in baseline.items}
    assert loaded.items[:-1] == baseline.items
    assert sum(item.id == "annotation-plot-1-99" for item in loaded.items) == 1
    assert sum(item.id == "annotation-plot-1-100" for item in loaded.items) == 1


def test_unrecorded_replace_establishes_new_undo_baseline() -> None:
    old = ReportAnnotationHistory().add(_item(0))
    reset = old.replace((_item(9),), record=False)
    assert reset.items == (_item(9),)
    assert reset.undo_steps == 0 and reset.redo_steps == 0
    assert reset.undo() is reset


def test_history_rejects_duplicate_ids_and_per_plot_overflow() -> None:
    item = _item()
    with pytest.raises(ValueError, match="不能重复"):
        ReportAnnotationHistory((item, item))
    with pytest.raises(ValueError, match="最多"):
        ReportAnnotationHistory(
            tuple(_item(index) for index in range(MAX_ANNOTATIONS_PER_PLOT + 1))
        )


def test_prior_history_snapshots_are_not_mutated_by_later_commands() -> None:
    first = _item(0)
    baseline = ReportAnnotationHistory((first,))
    changed = baseline.update(first.id, points=((10.0, 10.0), (20.0, 20.0)))
    restored = changed.undo()
    assert baseline.items[0].points == first.points
    assert changed.items[0].points != restored.items[0].points


def test_anchor_switch_is_one_undoable_style_command() -> None:
    item = ReportAnnotation.create("text", [(0.2, 0.3)], plot_id="plot-1")
    baseline = ReportAnnotationHistory((item,))
    switched = baseline.update(
        item.id, coordinate_space="data", anchor="data", points=((2.0, 3.0),)
    )
    assert switched.items[0].coordinate_space == "data"
    assert switched.undo_steps == 1
    assert switched.undo().items == baseline.items


def test_invalid_update_field_is_rejected_without_changing_history() -> None:
    history = ReportAnnotationHistory((_item(0),))
    with pytest.raises(ValueError, match="不可修改"):
        history.update("annotation-plot-1-0", id="replacement")
    with pytest.raises(ValueError, match="必须一致"):
        history.update("annotation-plot-1-0", anchor="canvas")
    assert history.items == (_item(0),)
