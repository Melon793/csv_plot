"""加载失败出口的 UI 状态收口与「不得连带清掉旧数据」（全仓审查 P1-3 / P1-4）。

两条缺陷都是「失败一次就回不来」这一族：

* P1-3 —— ``_load_file`` 一进门就 ``begin_load_feedback()`` + ``set_button_status(False)``，
  而同步失败分支只恢复 ``load_btn`` / ``reload_btn``：忙等光标一直覆盖、状态栏
  永远停在「正在加载 … Ns」、6 个分析按钮永久灰掉，只有下一次**成功**加载才清得掉。
* P1-4 —— ``load_csv_file`` 的外层 ``except`` 无条件调 ``_release_old_data()``，
  而后者 docstring 写着「仅在新 loader 成功后调用」。用户正看着一屏曲线，去打开
  另一个文件失败（检测阶段文件不可读、BLF 起线程失败等），原有数据和曲线被一起
  清掉、loader 被 close()，且没有任何撤销入口。

失败出口的正确形态与后台线程的 ``_on_load_error``、BLF 的 ``_on_blf_error`` 同口径：
反馈收口 + 分析按钮按「当前是否还有有效数据」恢复 + 旧数据原样保留。
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QMessageBox, QPushButton, QWidget
from shiboken6 import isValid

from src.ui.file_loader_manager import FileLoaderManager
from src.ui.main_window_state import MainWindowStateMixin
from tests.fixtures.data_factory import make_simple_rows, write_csv
from tests.fixtures.waits import flush_deferred_deletes

#: ``set_button_status()`` 会逐个 setEnabled 的分析类按钮
_STATUS_BUTTONS = (
    "clear_all_plots_btn",
    "auto_range_btn",
    "auto_y_btn",
    "cursor_btn",
    "mark_region_btn",
    "grid_layout_btn",
)


class _FakeLoader:
    """旧数据替身：``_release_old_data`` 会 close() 它 —— 正是断言点。"""

    LOADER_TYPE = "csv"

    def __init__(self, path="old.csv", datalength=20):
        self.path = path
        self.datalength = datalength
        self.var_names = ["time", "speed"]
        self.units = {"time": "s", "speed": "km/h"}
        self.time_channels_info = {}
        self.df_validity = {}
        self.closed = False
        self.released = False

    def close(self):
        self.closed = True

    def release_memory(self):
        self.released = True


class _RecordingCursorSync:
    def __init__(self):
        self.reset_calls = 0

    def reset_all_pin_states(self):
        self.reset_calls += 1


class _FakeHost(QWidget, MainWindowStateMixin):
    def __init__(self):
        super().__init__()
        self.load_btn = QPushButton(self)
        self.reload_btn = QPushButton(self)
        self.curve_shelf_btn = QPushButton(self)
        for name in _STATUS_BUTTONS:
            setattr(self, name, QPushButton(name, self))
        self.loader = None
        self.data = None
        self.var_names: list[str] = []
        self.units: dict = {}
        self.data_validity = {}
        self.var_stats_cache = {}
        self.value_cache = {}
        self._enum_text_maps = {}
        self.plot_widgets: list = []
        self.cursor_sync_manager = _RecordingCursorSync()
        self._is_loading_new_data = False
        self._is_being_destroyed = False
        self._data_version = 0
        self.loaded_path = ""
        #: ``begin/end_load_feedback`` 的调用流水
        self.feedback_calls: list = []

    def begin_load_feedback(self, file_path: str):
        self.feedback_calls.append(("begin", file_path))

    def end_load_feedback(self, hint: str = "", level: str = "info"):
        self.feedback_calls.append(("end", hint, level))


@pytest.fixture()
def host(qtbot):
    mw = _FakeHost()
    qtbot.addWidget(mw)
    mgr = FileLoaderManager(mw)
    return mw, mgr


@pytest.fixture()
def dialogs(monkeypatch):
    """模态框替身：offscreen 下真弹会挂死用例。"""
    records = {"critical": [], "warning": []}

    def make(kind, ret):
        def fake(parent, title, text, *args, **kwargs):
            records[kind].append((title, text))
            return ret

        return fake

    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(make("critical", QMessageBox.StandardButton.Ok)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(make("warning", QMessageBox.StandardButton.Ok)),
    )
    return records


@pytest.fixture()
def csv_file(tmp_path):
    return write_csv(
        tmp_path / "sample.csv",
        header=["time", "speed", "rpm", "flag"],
        units=["s", "km/h", "rpm", "-"],
        rows=make_simple_rows(20),
    )


def test_background_start_failure_releases_progress_and_relay(
    host, csv_file, monkeypatch, qtbot, dialogs
):
    """普通后台 start 抛错也必须销毁进度框/relay，并恢复加载锁与按钮。"""
    import src.ui.file_loader_manager as flm

    mw, mgr = host
    progress = []

    def _boom(self):
        progress.append(mw._progress)
        raise RuntimeError("simulated start failure")

    monkeypatch.setattr(flm, "FILE_SIZE_LIMIT_BACKGROUND_LOADING", 0)
    monkeypatch.setattr(flm.DataLoadThread, "start", _boom)

    mgr.load_csv_file(str(csv_file))
    qtbot.waitUntil(
        lambda: not isValid(progress[0]) and not mw._is_loading_new_data,
        timeout=1000,
    )
    flush_deferred_deletes()

    assert len(progress) == 1
    assert mw._progress is None
    assert not isValid(progress[0])
    assert not any(isinstance(child, flm._LoaderSignalRelay) for child in mw.children())
    assert mw._is_loading_new_data is False
    assert mw.load_btn.isEnabled() is True
    assert dialogs["critical"], "失败原因应报告给用户"


def _fake_fmt():
    return SimpleNamespace(sep=",", header_row=0, has_unit=True, encoding="utf-8")


def _disable_buttons(mw):
    """把界面摆成「加载中」的样子，便于断言失败出口有没有放平。"""
    mw.load_btn.setEnabled(False)
    for name in _STATUS_BUTTONS:
        getattr(mw, name).setEnabled(False)


def _status_buttons_enabled(mw):
    return [getattr(mw, name).isEnabled() for name in _STATUS_BUTTONS]


class TestSyncFailureRestoresUiState:
    def test_load_sync_false_ends_feedback_and_restores_buttons(
        self, host, dialogs, csv_file, monkeypatch
    ):
        """同步加载失败：忙等光标/秒表收口，分析按钮按「有没有数据」恢复。"""
        mw, mgr = host
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )
        monkeypatch.setattr(mgr, "_load_sync", lambda *a, **k: False)
        _disable_buttons(mw)

        mgr.load_csv_file(str(csv_file))

        assert ("end", "加载失败", "error") in mw.feedback_calls, (
            f"失败出口必须收掉加载反馈，实际流水: {mw.feedback_calls}"
        )
        assert mw.load_btn.isEnabled() is True
        # 没有有效数据 → 分析按钮保持灰（点亮等于让用户去点必然再报错的入口）
        assert _status_buttons_enabled(mw) == [False] * len(_STATUS_BUTTONS)
        # _end_data_reload 已执行（兜底定时器就位）；双锁本身由它调度的
        # _post_reload_ui_refresh 在下一轮事件循环里放平，这里不重复断言
        assert mgr._safety_unlock_version == mw._data_version

    def test_failure_with_existing_data_reenables_analysis_buttons(
        self, host, dialogs, csv_file, monkeypatch
    ):
        """失败前已有有效数据：分析按钮必须恢复可用，用户还能继续看旧数据。"""
        mw, mgr = host
        old = _FakeLoader()
        mw.loader = old
        mw.data = object()
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )
        monkeypatch.setattr(mgr, "_load_sync", lambda *a, **k: False)
        _disable_buttons(mw)

        mgr.load_csv_file(str(csv_file))

        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)
        assert ("end", "加载失败", "error") in mw.feedback_calls


class TestFailureKeepsLoadedData:
    def test_generic_failure_does_not_release_old_data(
        self, host, dialogs, csv_file, monkeypatch
    ):
        """P1-4 主诉：打开另一个文件失败，不得连带清掉当前数据。"""
        mw, mgr = host
        old = _FakeLoader()
        old_data = object()
        mw.loader = old
        mw.data = old_data
        mw.var_names = ["time", "speed"]

        def boom(path, *a, **k):
            raise RuntimeError("模拟 _load_file 内部失败")

        monkeypatch.setattr(mgr, "_load_file", boom)

        mgr.load_csv_file(str(csv_file))

        assert mw.loader is old, "失败不得释放旧 loader"
        assert old.closed is False, "失败不得 close() 旧 loader"
        assert old.released is False
        assert mw.data is old_data
        assert mw.var_names == ["time", "speed"]
        # 弹窗照旧要有，且失败出口把状态放平
        assert [t for t, _ in dialogs["critical"]] == ["加载错误"]
        assert ("end", "加载失败", "error") in mw.feedback_calls
        assert mw._is_loading_new_data is False
        assert mw.load_btn.isEnabled() is True

    def test_auto_detect_oserror_reports_unreadable_and_keeps_data(
        self, host, dialogs, csv_file, monkeypatch
    ):
        """检测阶段文件变得不可读：报「文件不可读」，旧数据与锁都不动。"""
        mw, mgr = host
        old = _FakeLoader()
        mw.loader = old
        mw.data = object()

        def unreadable(path):
            raise OSError(2, "No such file or directory")

        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(unreadable),
        )
        _disable_buttons(mw)

        mgr.load_csv_file(str(csv_file))

        assert [t for t, _ in dialogs["critical"]] == ["文件不可读"]
        assert mw.loader is old
        assert old.closed is False
        assert mw._is_loading_new_data is False, "不得留下未释放的加载锁"
        # 这条路径压根没进 begin_load_feedback，不该冒出「加载失败」横幅
        assert mw.feedback_calls == []
        assert mw.load_btn.isEnabled() is True

    def test_memory_error_still_releases_old_data(
        self, host, dialogs, csv_file, monkeypatch
    ):
        """内存不足是唯一例外：不腾出内存连重试都做不了。"""
        mw, mgr = host
        old = _FakeLoader()
        mw.loader = old
        mw.data = object()

        def oom(path, *a, **k):
            raise MemoryError("无法分配内存")

        monkeypatch.setattr(mgr, "_load_file", oom)

        mgr.load_csv_file(str(csv_file))

        assert [t for t, _ in dialogs["critical"]] == ["内存不足"]
        assert old.closed is True
        assert mw.loader is None


class TestZeroRowSuccessRestoresAssetActions:
    def test_sync_zero_row_success_keeps_cleanup_and_shelf_enabled(
        self, host, csv_file, monkeypatch
    ):
        mw, mgr = host
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )

        def load_empty(*args, **kwargs):
            mw.loader = _FakeLoader(datalength=0)
            return True

        monkeypatch.setattr(mgr, "_load_sync", load_empty)
        monkeypatch.setattr(mgr, "_post_load_actions", lambda *a, **k: None)

        mgr._load_file(str(csv_file))

        assert mw.clear_all_plots_btn.isEnabled() is True
        assert mw.curve_shelf_btn.isEnabled() is True
        for name in _STATUS_BUTTONS[1:]:
            assert getattr(mw, name).isEnabled() is False, name

    def test_async_zero_row_success_keeps_cleanup_and_shelf_enabled(
        self, host, monkeypatch
    ):
        mw, mgr = host
        new_loader = _FakeLoader(datalength=0)
        mw._progress = SimpleNamespace(close=lambda: None)
        mgr._begin_data_reload()
        mgr.set_button_status(False)
        monkeypatch.setattr(
            mgr, "_swap_loader", lambda loader, is_reload=False: setattr(mw, "loader", loader)
        )
        monkeypatch.setattr(mgr, "_post_load_actions", lambda *a, **k: None)

        mgr._on_load_done(new_loader, "demo.csv")

        assert mw.clear_all_plots_btn.isEnabled() is True
        assert mw.curve_shelf_btn.isEnabled() is True
        for name in _STATUS_BUTTONS[1:]:
            assert getattr(mw, name).isEnabled() is False, name


class TestAsyncFailureRestoresUiState:
    def test_on_load_done_apply_failure_ends_feedback(
        self, host, dialogs, monkeypatch
    ):
        """后台加载完成但应用失败：与同步口径一致地收口。"""
        mw, mgr = host
        mw._progress = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr(
            mgr,
            "_swap_loader",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("应用数据失败")),
        )
        post_actions = []
        monkeypatch.setattr(
            mgr, "_post_load_actions", lambda *a, **k: post_actions.append(1)
        )
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)

        mgr._on_load_done(object(), "/tmp/whatever.csv")

        assert ("end", "加载失败", "error") in mw.feedback_calls
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert mgr._reload_in_progress is False
        assert _status_buttons_enabled(mw) == [False] * len(_STATUS_BUTTONS)
        assert post_actions == [], "失败路径不得继续走加载后动作"


class TestGetsizeFailureRestoresLoadButton:
    """P1-B（第 4 轮全仓审查）：getsize OSError 早退分支必须自己点亮 load_btn。"""

    def test_getsize_oserror_reenables_load_btn(
        self, host, dialogs, csv_file, monkeypatch
    ):
        """isfile 校验后文件被占用/删除：弹「文件不可读」且导入按钮恢复。

        _check_file_size（第一处 getsize）放行，_load_file 上锁前的第二处
        getsize 抛 OSError —— 修复前该分支裸 return，load_btn 永久灰。
        """
        mw, mgr = host
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )
        real_getsize = os.path.getsize
        calls = {"n": 0}

        def flaky_getsize(path):
            calls["n"] += 1
            if calls["n"] >= 2:
                raise OSError(13, "Permission denied")
            return real_getsize(path)

        monkeypatch.setattr(os.path, "getsize", flaky_getsize)
        _disable_buttons(mw)

        mgr.load_csv_file(str(csv_file))

        assert calls["n"] >= 2, "必须真的走到第二处 getsize（否则测的不是目标分支）"
        assert [t for t, _ in dialogs["critical"]] == ["文件不可读"]
        assert mw.load_btn.isEnabled() is True, "早退分支必须恢复导入按钮"
        assert mw._is_loading_new_data is False, "该分支在上锁之前，不得留下锁"
        # 没进 begin_load_feedback，不该冒出「加载失败」横幅
        assert mw.feedback_calls == []


class TestBlfHandlersUnlockOnFailure:
    """P1-C（第 4 轮全仓审查）：BLF 完成/失败回调与 _on_load_done 的 P0-3 同口径。"""

    @staticmethod
    def _fake_blf_loader():
        return SimpleNamespace(
            var_names=["speed"],
            load_errors=[],
            truncated=False,
            db_paths=[],
            datalength=10,
            units={},
        )

    def test_on_blf_done_apply_failure_unlocks(self, host, dialogs, monkeypatch):
        """_swap_loader 抛异常：解锁序列一步都不能少，且不进加载后动作。"""
        mw, mgr = host
        monkeypatch.setattr(
            mgr,
            "_swap_loader",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("应用数据失败")),
        )
        post_actions = []
        monkeypatch.setattr(
            mgr, "_post_load_actions", lambda *a, **k: post_actions.append(1)
        )
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)

        mgr._on_blf_done(self._fake_blf_loader(), "demo.blf")

        assert mgr._reload_in_progress is False, "互斥锁必须释放，否则后续加载全被静默拒绝"
        # _end_data_reload 已执行（兜底定时器就位）；_is_loading_new_data 由它
        # 调度的 _post_reload_ui_refresh 在下一轮事件循环里放平（与既有异步用例同口径）
        assert mgr._safety_unlock_version == mw._data_version
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert [t for t, _ in dialogs["critical"]] == ["读取失败"]
        assert ("end", "加载失败", "error") in mw.feedback_calls
        assert post_actions == [], "失败路径不得继续走加载后动作"

    def test_on_blf_done_success_path_unchanged(self, host, dialogs, monkeypatch):
        """正向对照：成功路径的 swap/解锁/按钮恢复行为不变。"""
        mw, mgr = host
        swapped = []
        monkeypatch.setattr(mgr, "_swap_loader", lambda *a, **k: swapped.append(a))
        monkeypatch.setattr(mgr, "_post_load_actions", lambda *a, **k: None)
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)

        mgr._on_blf_done(self._fake_blf_loader(), "demo.blf")

        assert len(swapped) == 1
        assert mgr._reload_in_progress is False
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)

    def test_on_blf_error_unlocks_even_when_teardown_raises(
        self, host, dialogs, monkeypatch
    ):
        """收口段自身抛异常（如进度框已销毁）：finally 仍须放锁。"""
        mw, mgr = host

        def boom():
            raise RuntimeError("进度框已销毁")

        monkeypatch.setattr(mgr, "_close_blf_progress", boom)
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)

        with pytest.raises(RuntimeError):
            mgr._on_blf_error("扫描失败")

        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version, (
            "finally 里的 _end_data_reload 必须已执行"
        )
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True


class TestLoadErrorUnlocksOnTeardownFailure:
    """B-1（R-10 步骤①）：普通后台加载 _on_load_error 与 _on_blf_error 同口径。"""

    def test_on_load_error_unlocks_even_when_close_progress_raises(
        self, host, dialogs, monkeypatch
    ):
        """进度框关闭抛异常（如控件已销毁）：finally 仍须放锁并恢复按钮。"""
        mw, mgr = host
        mw.loader = _FakeLoader()

        def boom():
            raise RuntimeError("进度框已销毁")

        monkeypatch.setattr(mgr, "_close_load_progress", boom)
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)
        mgr._reload_identity_snapshot = object()

        with pytest.raises(RuntimeError):
            mgr._on_load_error("后台读取失败")

        assert mgr._reload_identity_snapshot is None
        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version, (
            "finally 里的 _end_data_reload 必须已执行"
        )
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)

    def test_on_load_error_unlocks_even_when_critical_dialog_raises(
        self, host, monkeypatch
    ):
        """错误弹窗本身抛异常：finally 仍须放锁并恢复按钮。"""
        mw, mgr = host
        mw.loader = _FakeLoader()

        def boom(*args, **kwargs):
            raise RuntimeError("弹窗失败")

        monkeypatch.setattr(QMessageBox, "critical", staticmethod(boom))
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)

        with pytest.raises(RuntimeError):
            mgr._on_load_error("后台读取失败")

        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version, (
            "finally 里的 _end_data_reload 必须已执行"
        )
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)

    def test_on_load_error_normal_path_unchanged(self, host, dialogs):
        """正向对照：正常错误路径的弹窗、反馈、解锁与按钮恢复行为不变。"""
        mw, mgr = host
        mw.loader = _FakeLoader()
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        _disable_buttons(mw)

        mgr._on_load_error("磁盘读取失败")

        assert dialogs["critical"] == [("读取失败", "磁盘读取失败")]
        assert ("end", "加载失败：磁盘读取失败", "error") in mw.feedback_calls
        assert [c for c in mw.feedback_calls if c[0] == "end"] == [
            ("end", "加载失败：磁盘读取失败", "error")
        ]
        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)

    def test_on_load_error_unlocks_when_set_button_status_raises(
        self, host, dialogs, monkeypatch
    ):
        """R-10 步骤②：finally 内 set_button_status 抛错不得跳过放锁与恢复按钮。"""
        mw, mgr = host
        mw.loader = _FakeLoader()

        def boom(*args, **kwargs):
            raise RuntimeError("按钮状态刷新失败")

        monkeypatch.setattr(mgr, "set_button_status", boom)
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        mw.load_btn.setEnabled(False)

        mgr._on_load_error("磁盘读取失败")

        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True

    def test_on_blf_error_unlocks_when_set_button_status_raises(
        self, host, dialogs, monkeypatch
    ):
        """R-10 步骤②：BLF 错误收尾 set_button_status 抛错不得跳过放锁与恢复按钮。"""
        mw, mgr = host
        mw.loader = _FakeLoader()

        def boom(*args, **kwargs):
            raise RuntimeError("按钮状态刷新失败")

        monkeypatch.setattr(mgr, "set_button_status", boom)
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        mw.load_btn.setEnabled(False)

        mgr._on_blf_error("扫描失败")

        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True

    def test_on_blf_cancel_unlocks_even_when_restore_raises(
        self, host, monkeypatch
    ):
        """R-10 步骤②：BLF 取消恢复曲线抛错时仍须执行 _end_data_reload 并放锁。"""
        mw, mgr = host
        mw.loader = _FakeLoader()

        def boom():
            raise RuntimeError("恢复曲线失败")

        monkeypatch.setattr(mgr, "_restore_curves_after_abort", boom)
        mgr._begin_data_reload()
        mgr._reload_in_progress = True
        mw.reload_btn.setEnabled(False)
        mw.load_btn.setEnabled(False)
        _disable_buttons(mw)

        with pytest.raises(RuntimeError):
            mgr._on_blf_cancel("demo.blf", load_version=mgr._blf_load_version)

        assert mgr._reload_in_progress is False
        assert mgr._safety_unlock_version == mw._data_version
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)


class TestReloadAsyncFlagAndBeginRollback:
    """P1-3 & N-P1-09：陈旧线程不得锁死同步重载；准备阶段异常须即时回滚。"""

    def test_sync_reload_ignores_stale_running_thread(
        self, host, dialogs, csv_file, monkeypatch
    ):
        mw, mgr = host
        mw.loader = _FakeLoader(path=str(csv_file))
        mw.data = object()
        # 模拟刚取消的 BLF 后台线程仍未退出
        mw._thread = SimpleNamespace(isRunning=lambda: True)
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )
        load_calls = []

        def fake_sync(path, *a, **k):
            load_calls.append(path)
            return True

        monkeypatch.setattr(mgr, "_load_sync", fake_sync)
        monkeypatch.setattr(mgr, "_end_data_reload", lambda: setattr(mw, "_is_loading_new_data", False))
        monkeypatch.setattr(mgr, "_post_load_actions", lambda *a, **k: None)

        mgr.reload_data()
        assert len(load_calls) == 1
        assert mgr._reload_in_progress is False

        # 第二次重载不得被陈旧线程引发的 _reload_in_progress 锁死
        mgr.reload_data()
        assert len(load_calls) == 2
        assert mgr._reload_in_progress is False

    def test_capture_group_swallows_unexpected_exception(self, host):
        mw, mgr = host

        class _BoomGroupMdf:
            LOADER_TYPE = "mdf"
            var_names = ["Press"]

            def get_channel_info(self, name):
                return {"meta": SimpleNamespace(original_name=name, unit="bar"), "source": {}}

            def get_var_group_index(self, name):
                return 0

            def get_group_fingerprint(self, gi):
                raise RuntimeError("corrupt group metadata")

        mw.loader = _BoomGroupMdf()
        widget = SimpleNamespace(
            curves={"Press": SimpleNamespace(color="#111111", visible=True, symbol_policy="auto", draw_mode="auto", draw_mode_source="auto", line_preset="auto", display_name="", factor=1.0, offset=0.0)},
            invalid_curves={},
        )
        mw.plot_widgets.append(SimpleNamespace(plot_widget=widget))

        # 不应向外抛异常，且快照正常建立
        mgr._capture_identity_snapshot()
        assert mgr._reload_identity_snapshot is not None
        assert mgr._reload_identity_snapshot.plots[0].names == ["Press"]

    def test_begin_data_reload_exception_rolls_back_lock_and_buttons(
        self, host, dialogs, csv_file, monkeypatch
    ):
        mw, mgr = host
        mw.loader = _FakeLoader(path=str(csv_file))
        mw.data = object()
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )
        monkeypatch.setattr(
            mgr,
            "_capture_identity_snapshot",
            lambda: (_ for _ in ()).throw(RuntimeError("snapshot boom")),
        )

        mgr.reload_data()

        assert mw._is_loading_new_data is False
        assert mgr._reload_in_progress is False
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)

    def test_begin_load_feedback_exception_rolls_back_lock_and_buttons(
        self, host, dialogs, csv_file, monkeypatch
    ):
        mw, mgr = host
        mw.loader = _FakeLoader(path=str(csv_file))
        mw.data = object()
        monkeypatch.setattr(
            "src.ui.file_loader_manager.FastDataLoader.auto_detect",
            staticmethod(lambda path: _fake_fmt()),
        )
        monkeypatch.setattr(
            mw,
            "begin_load_feedback",
            lambda _path: (_ for _ in ()).throw(RuntimeError("feedback boom")),
        )

        mgr.reload_data()

        assert mw._is_loading_new_data is False
        assert mgr._reload_in_progress is False
        assert mw.load_btn.isEnabled() is True
        assert mw.reload_btn.isEnabled() is True
        assert _status_buttons_enabled(mw) == [True] * len(_STATUS_BUTTONS)
