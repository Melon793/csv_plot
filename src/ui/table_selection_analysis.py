"""选中单元格的纯分析逻辑（零 Qt / numpy / pandas 依赖）。

从 ``DataTableDialog`` 抽出的纯函数：输入一串 ``(row, col)`` 与可选的
视觉索引回调，输出复制/散点图可行性与确定性的列、行顺序。放在独立模块是为了
让这段判定可以脱离 QApplication 做纯单测，同时不给 ``table_dialog`` 增加
反向依赖。
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass

# 区分「没传 df/model」与「显式传了 None」：tab 模式下 state.model 可能是
# None，但消费方仍需要 ``model`` 键存在（``analysis.get("model")``）。
_UNSET = object()


@dataclass(frozen=True, slots=True)
class SelectionAnalysis:
    """一次选中分析的不可变结果。"""

    total_cols: frozenset[int]
    can_copy: bool
    ordered_cols: tuple[int, ...]
    rows_order: tuple[int, ...]
    plot_enabled: bool
    x_col: int | None
    y_col: int | None
    plot_rows: tuple[int, ...]

    def to_dict(self, *, df: object = _UNSET, model: object = _UNSET) -> dict:
        """转成消费方（``_build_plot_menu`` / ``_build_copy_menu``）用的可变字典。

        单表模式 8 键（不含 df/model），tab 模式 10 键（含 df/model）。
        """
        result: dict = {
            "total_cols": set(self.total_cols),
            "can_copy": self.can_copy,
            "ordered_cols": list(self.ordered_cols),
            "rows_order": list(self.rows_order),
            "plot_enabled": self.plot_enabled,
            "x_col": self.x_col,
            "y_col": self.y_col,
            "plot_rows": list(self.plot_rows),
        }
        if df is not _UNSET:
            result["df"] = df
        if model is not _UNSET:
            result["model"] = model
        return result


def analyze_selection(
    cells: Iterable[tuple[int, int]],
    *,
    frozen_cols: Collection[int] = (),
    frozen_visual_index: Callable[[int], int] | None = None,
    main_visual_index: Callable[[int], int] | None = None,
) -> SelectionAnalysis | None:
    """分析选中的 ``(row, col)`` 序列；无任何选中单元格时返回 ``None``。

    参数
    ----
    cells:
        选中单元格序列，允许是生成器（必须单次遍历消费，禁止 ``if not cells``）。
    frozen_cols:
        冻结区列的逻辑列号集合；未被选中的冻结列不得污染 ``total_cols``。
    frozen_visual_index / main_visual_index:
        各自表头的 ``visualIndex``；缺省时回退逻辑列号。并列或异常返回值
        （如 `-1`）一律以逻辑列号 tie-break，保证结果确定。
    """
    rows_per_col: dict[int, set[int]] = {}
    for row, col in cells:
        rows_per_col.setdefault(int(col), set()).add(int(row))

    if not rows_per_col:
        return None

    frozen_set = frozenset(frozen_cols)
    total_cols = frozenset(rows_per_col.keys())

    frozen_key = (
        (lambda c: (frozen_visual_index(c), c))
        if frozen_visual_index is not None
        else (lambda c: (c, c))
    )
    main_key = (
        (lambda c: (main_visual_index(c), c))
        if main_visual_index is not None
        else (lambda c: (c, c))
    )

    can_copy = False
    ordered_cols: tuple[int, ...] = ()
    rows_order: tuple[int, ...] = ()

    if len(total_cols) == 1:
        only_col = next(iter(total_cols))
        ordered_cols = (only_col,)
        rows_order = tuple(sorted(rows_per_col[only_col]))
        can_copy = len(rows_order) > 0
    elif len(total_cols) >= 2:
        cols_list = sorted(total_cols)
        base_rows = rows_per_col[cols_list[0]]
        if base_rows and all(rows_per_col[c] == base_rows for c in cols_list[1:]):
            frozen_selected = sorted(
                (c for c in total_cols if c in frozen_set), key=frozen_key
            )
            main_selected = sorted(
                (c for c in total_cols if c not in frozen_set), key=main_key
            )
            ordered_cols = tuple(frozen_selected + main_selected)
            rows_order = tuple(sorted(base_rows))
            can_copy = True

    plot_enabled = False
    x_col: int | None = None
    y_col: int | None = None
    plot_rows: tuple[int, ...] = ()

    all_rows: set[int] = set()
    for rows in rows_per_col.values():
        all_rows.update(rows)

    if len(total_cols) == 2 and len(all_rows) >= 2:
        ordered2 = sorted(
            (c for c in total_cols if c in frozen_set), key=frozen_key
        ) + sorted((c for c in total_cols if c not in frozen_set), key=main_key)
        x_col, y_col = ordered2[0], ordered2[1]
        plot_rows = tuple(sorted(all_rows))
        plot_enabled = True

    return SelectionAnalysis(
        total_cols=total_cols,
        can_copy=can_copy,
        ordered_cols=ordered_cols,
        rows_order=rows_order,
        plot_enabled=plot_enabled,
        x_col=x_col,
        y_col=y_col,
        plot_rows=plot_rows,
    )
