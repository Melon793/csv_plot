"""MainWindow 状态契约：LoadState / VarPaneState / MarkStatsState。

本模块为纯 Python（零重依赖）：禁止导入 PySide6 / shiboken6 / numpy / pandas
或任何 src.ui.* 模块，确保启动惰性导入守卫不受影响、纯单测免 QApplication。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["LoadState", "VarPaneState", "MarkStatsState", "MainWindowStateMixin"]


@dataclass(slots=True)
class LoadState:
    """数据加载链路的 9 个状态字段。"""

    is_loading_new_data: bool = False
    data_version: int = 0
    is_being_destroyed: bool = False
    thread: Any = None
    progress: Any = None
    last_open_dir: str | None = None
    saved_cursor_mode: Any = None
    saved_pinned_x_values: Any = None
    enum_text_maps: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VarPaneState:
    """变量面板折叠/宽度链路的 5 个状态字段。"""

    collapsed: bool = False
    saved_width: int | None = None
    collapse_announced: bool = False
    width_save_timer: Any = None
    stack: Any = None


@dataclass(slots=True)
class MarkStatsState:
    """标记统计刷新链路的 4 个状态字段。"""

    is_syncing_mark_region: bool = False
    dirty: bool = False
    last_flush: float = 0.0
    timer: Any = None


class MainWindowStateMixin:
    """把 18 个散落状态字段收敛到 3 个显式状态对象。

    刻意不定义 __slots__ 与 __init__（避免与 QWidget 等宿主的多继承 MRO /
    实例字典冲突）；状态对象经 self.__dict__ 懒初始化。
    """

    def _init_window_state(self) -> None:
        self._load_state = LoadState()
        self._var_pane_state = VarPaneState()
        self._mark_stats_state = MarkStatsState()

    @property
    def load_state(self) -> LoadState:
        state = self.__dict__.get("_load_state")
        if state is None:
            state = LoadState()
            self._load_state = state
        return state

    @property
    def var_pane_state(self) -> VarPaneState:
        state = self.__dict__.get("_var_pane_state")
        if state is None:
            state = VarPaneState()
            self._var_pane_state = state
        return state

    @property
    def mark_stats_state(self) -> MarkStatsState:
        state = self.__dict__.get("_mark_stats_state")
        if state is None:
            state = MarkStatsState()
            self._mark_stats_state = state
        return state

    # ---- LoadState 兼容属性 ----
    @property
    def _is_loading_new_data(self) -> bool:
        return self.load_state.is_loading_new_data

    @_is_loading_new_data.setter
    def _is_loading_new_data(self, value: bool) -> None:
        self.load_state.is_loading_new_data = value

    @property
    def _data_version(self) -> int:
        return self.load_state.data_version

    @_data_version.setter
    def _data_version(self, value: int) -> None:
        self.load_state.data_version = value

    @property
    def _is_being_destroyed(self) -> bool:
        return self.load_state.is_being_destroyed

    @_is_being_destroyed.setter
    def _is_being_destroyed(self, value: bool) -> None:
        self.load_state.is_being_destroyed = value

    @property
    def _thread(self) -> Any:
        return self.load_state.thread

    @_thread.setter
    def _thread(self, value: Any) -> None:
        self.load_state.thread = value

    @_thread.deleter
    def _thread(self) -> None:
        self.load_state.thread = None

    @property
    def _progress(self) -> Any:
        return self.load_state.progress

    @_progress.setter
    def _progress(self, value: Any) -> None:
        self.load_state.progress = value

    @_progress.deleter
    def _progress(self) -> None:
        self.load_state.progress = None

    @property
    def _last_open_dir(self) -> str | None:
        return self.load_state.last_open_dir

    @_last_open_dir.setter
    def _last_open_dir(self, value: str | None) -> None:
        self.load_state.last_open_dir = value

    @property
    def _saved_cursor_mode(self) -> Any:
        return self.load_state.saved_cursor_mode

    @_saved_cursor_mode.setter
    def _saved_cursor_mode(self, value: Any) -> None:
        self.load_state.saved_cursor_mode = value

    @property
    def _saved_pinned_x_values(self) -> Any:
        return self.load_state.saved_pinned_x_values

    @_saved_pinned_x_values.setter
    def _saved_pinned_x_values(self, value: Any) -> None:
        self.load_state.saved_pinned_x_values = value

    @property
    def _enum_text_maps(self) -> dict[str, Any]:
        # 必须返回原 dict 引用（不得拷贝），维持 PlotContext 原地写入语义。
        return self.load_state.enum_text_maps

    @_enum_text_maps.setter
    def _enum_text_maps(self, value: dict[str, Any]) -> None:
        self.load_state.enum_text_maps = value

    # ---- VarPaneState 兼容属性 ----
    @property
    def _var_pane_collapsed(self) -> bool:
        return self.var_pane_state.collapsed

    @_var_pane_collapsed.setter
    def _var_pane_collapsed(self, value: bool) -> None:
        self.var_pane_state.collapsed = value

    @property
    def _var_pane_saved_width(self) -> int | None:
        return self.var_pane_state.saved_width

    @_var_pane_saved_width.setter
    def _var_pane_saved_width(self, value: int | None) -> None:
        self.var_pane_state.saved_width = value

    @property
    def _var_pane_collapse_announced(self) -> bool:
        return self.var_pane_state.collapse_announced

    @_var_pane_collapse_announced.setter
    def _var_pane_collapse_announced(self, value: bool) -> None:
        self.var_pane_state.collapse_announced = value

    @property
    def _var_pane_width_save_timer(self) -> Any:
        return self.var_pane_state.width_save_timer

    @_var_pane_width_save_timer.setter
    def _var_pane_width_save_timer(self, value: Any) -> None:
        self.var_pane_state.width_save_timer = value

    @property
    def _var_pane_stack(self) -> Any:
        return self.var_pane_state.stack

    @_var_pane_stack.setter
    def _var_pane_stack(self, value: Any) -> None:
        self.var_pane_state.stack = value

    # ---- MarkStatsState 兼容属性 ----
    @property
    def _is_syncing_mark_region(self) -> bool:
        return self.mark_stats_state.is_syncing_mark_region

    @_is_syncing_mark_region.setter
    def _is_syncing_mark_region(self, value: bool) -> None:
        self.mark_stats_state.is_syncing_mark_region = value

    @property
    def _mark_stats_dirty(self) -> bool:
        return self.mark_stats_state.dirty

    @_mark_stats_dirty.setter
    def _mark_stats_dirty(self, value: bool) -> None:
        self.mark_stats_state.dirty = value

    @property
    def _mark_stats_last_flush(self) -> float:
        return self.mark_stats_state.last_flush

    @_mark_stats_last_flush.setter
    def _mark_stats_last_flush(self, value: float) -> None:
        self.mark_stats_state.last_flush = value

    @property
    def _mark_stats_timer(self) -> Any:
        return self.mark_stats_state.timer

    @_mark_stats_timer.setter
    def _mark_stats_timer(self, value: Any) -> None:
        self.mark_stats_state.timer = value
