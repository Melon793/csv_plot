"""R-16② `PageController` 的单元守卫。"""

from __future__ import annotations

import gc
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

from src.ui import page_controller as pc_module
from src.ui.main_window_base_manager import MainWindowBaseManager
from src.ui.page_controller import PageController, iter_all_plot_widgets_for


class _PlotWidget:
    def __init__(self, curves=0, invalid=0):
        self.curves = list(range(curves))
        self.invalid_curves = list(range(invalid))


class _Container:
    def __init__(self, curves=0, invalid=0):
        self.plot_widget = _PlotWidget(curves, invalid)


class _Page:
    def __init__(self, title, rows_current=1, cols_current=1, containers=()):
        self.title = title
        self.rows_current = rows_current
        self.cols_current = cols_current
        self.plot_widgets = list(containers)
        self.widget = object()


class _Tabs:
    def __init__(self, pages):
        self._pages = list(pages)

    def count(self):
        return len(self._pages)

    def widget(self, index):
        return self._pages[index].widget

    def indexOf(self, widget):
        for i, page in enumerate(self._pages):
            if page.widget is widget:
                return i
        return -1


class _Host:
    def __init__(self, pages=()):
        self.pages = list(pages)
        self.plot_tabs = _Tabs(self.pages)
        self._current_page = self.pages[0] if self.pages else None
        self.broadcasts = []
        self.closed = []
        self.post_activations = []
        self.loader = object()
        self.MAX_PLOT_PAGES = 8
        self._startup_constructing = False
        self._pending_activation = None

    def _broadcast(self, message, level="info"):
        self.broadcasts.append((message, level))

    def close_page(self, page, **kwargs):
        self.closed.append(page)
        return True

    def _post_activation(self, *args):
        self.post_activations.append(args)

    def page_at_tab(self, index):
        if index < 0 or index >= self.plot_tabs.count():
            return None
        widget = self.plot_tabs.widget(index)
        for page in self.pages:
            if page.widget is widget:
                return page
        return None


def _ctrl(host):
    return PageController(host)


# ---------- 纯逻辑与状态契约 ----------

def test_next_page_title_skips_used_numbers():
    host = _Host([_Page("page 1"), _Page("page 3")])
    assert _ctrl(host).next_page_title() == "page 2"


def test_duplicate_page_title_appends_counter():
    host = _Host([_Page("A"), _Page("A 副本")])
    ctrl = _ctrl(host)
    assert ctrl.duplicate_page_title("A") == "A 副本 (2)"
    assert ctrl.duplicate_page_title("B") == "B 副本"


def test_page_curve_count_includes_invalid_curves():
    page = _Page("p", containers=[_Container(2, 1), _Container(0, 3)])
    assert _ctrl(_Host([page])).page_curve_count(page) == 6


def test_page_directory_entries_marks_current():
    first, second = _Page("a", 2, 3), _Page("b", 1, 1)
    host = _Host([first, second])
    assert _ctrl(host).page_directory_entries() == [
        ("a", "2×3", True),
        ("b", "1×1", False),
    ]


def test_page_index():
    first, second = _Page("a"), _Page("b")
    host = _Host([first, second])
    ctrl = _ctrl(host)
    assert ctrl.page_index(second) == 1
    assert ctrl.page_index(None) == -1
    assert ctrl.page_index(_Page("c")) == -1


def test_iter_all_plot_widgets_for_bare_host_filters_dead(monkeypatch):
    alive, dead = object(), object()
    page = _Page("p", containers=[alive, dead])
    host = type("Bare", (), {"pages": [page]})()

    monkeypatch.setattr(
        pc_module, "widget_alive", lambda w: w is alive, raising=True
    )

    assert list(iter_all_plot_widgets_for(host)) == [alive]


# ---------- 跨方法转发 spy 守卫 ----------

def test_run_pending_page_activation_hits_host_post_activation():
    page = _Page("a")
    host = _Host([page])
    host._pending_activation = (page, 7)

    _ctrl(host).run_pending_page_activation()

    assert host.post_activations == [(page, 7)]
    assert host._pending_activation is None


def test_on_tab_close_requested_hits_host_close_and_broadcast():
    first, second = _Page("a"), _Page("b")
    host = _Host([first, second])

    _ctrl(host).on_tab_close_requested(1)

    assert host.closed == [second]
    assert host.broadcasts and host.broadcasts[0][1] == "info"


def test_on_tab_close_requested_blocks_last_page():
    page = _Page("only")
    host = _Host([page])

    _ctrl(host).on_tab_close_requested(0)

    assert host.closed == []
    assert host.broadcasts and host.broadcasts[0][1] == "warn"


def test_new_page_reads_host_max_plot_pages():
    host = _Host([_Page("a")])
    host.MAX_PLOT_PAGES = 1

    assert _ctrl(host).new_page() is None
    assert host.broadcasts == [("最多支持 1 个绘图页", "warn")]


# ---------- 生命周期 ----------

def test_controller_is_weakref_based():
    host = _Host([_Page("a")])
    ctrl = _ctrl(host)
    assert isinstance(ctrl, MainWindowBaseManager)
    del host
    gc.collect()
    with pytest.raises(RuntimeError):
        ctrl.next_page_title()


# ---------- LayoutManager 公开入口 ----------

def test_layout_manager_public_entry_and_thin_alias():
    from src.ui.layout_manager import LayoutManager

    assert callable(LayoutManager.mark_all_plots_being_destroyed)
    alias = inspect.getsource(LayoutManager._mark_all_plots_being_destroyed)
    assert "mark_all_plots_being_destroyed" in alias
    assert alias.count("def ") == 1


# ---------- 惰性导入红线 ----------

def test_page_controller_import_stays_lazy():
    root = Path(__file__).resolve().parents[3]
    code = (
        "import sys; import src.ui.page_controller; "
        "assert 'pandas' not in sys.modules; "
        "assert 'src.data.loader' not in sys.modules; "
        "assert 'src.ui.table_dialog' not in sys.modules; "
        "assert 'src.ui.plot_variable_editor' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
