"""Phase 2 端到端：真实 MainWindow + 合成 MDF 的异步添加、加载态与 reload/关闭。

覆盖 AC-2/AC-6 的真实窗口面：
- 状态栏持久 pending 文案可见（数量 + 当前变量摘要），提交后立即显示，
  成功后隐藏；曲线经异步管线加入当前空白图；
- 慢读期间 reload_data 立即返回（不等待旧 loader 的 io 锁/旧读盘），
  pending 与状态文案立即清理，新 loader 可用，旧 loader 在 worker 中后台关闭；
- 关闭窗口等待在途慢读结束期间事件循环仍可跑定时器，不出现 QThread
  运行中销毁，pending 归零/文案清空。
"""

from __future__ import annotations

import threading
import time

import pytest
from PySide6.QtCore import Qt, QTimer

from src.core import config as config_module
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui import variable_actions
from tests.e2e.test_template_identity_announce import (  # noqa: F401
    mdf_files,
    mdf_window,
)
from tests.fixtures.waits import wait_until


def _slow_wrap_loader(loader, gate):
    original = loader.get_xy_arrays
    started = threading.Event()

    def slow(name):
        started.set()
        gate.wait(5.0)
        return original(name)

    loader.get_xy_arrays = slow
    return started


def test_real_window_async_add_pending_status_and_commit(
    mdf_window, mdf_files, qapp, dialog_stubs
):
    mw, load = mdf_window
    load(mdf_files[0])
    pw = mw.current_page.plot_widgets[0].plot_widget
    assert not pw.curves
    name = mw.loader.var_names[0]
    gate = threading.Event()
    started = _slow_wrap_loader(mw.loader, gate)
    try:
        t0 = time.perf_counter()
        assert variable_actions.add_variables_to_blank_plot([name], mw) is True
        assert wait_until(lambda: started.is_set(), 3.0), "延迟回调后未异步提交"
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5, f"入口到后台开始读盘耗时 {elapsed * 1000:.1f} ms"
        label = mw._plot_add_pending_label
        assert label.isHidden() is False, "pending 期间状态栏文案必须可见"
        assert "正在读取 1 个变量…" in label.text()
        assert name in label.text()
        assert mw.plot_add_coordinator.pending_count() == 1
        assert name not in pw.curves, "不得阻塞到同步完成"
        gate.set()
        assert wait_until(lambda: name in pw.curves, 8.0), "结果未提交到曲线"
        assert wait_until(lambda: label.isHidden(), 3.0), "成功后必须清理 pending 文案"
        assert label.text() == ""
        assert mw.plot_add_coordinator.pending_count() == 0
        assert dialog_stubs["warning"] == []
        assert dialog_stubs["critical"] == []
    finally:
        gate.set()
        mw.loader.get_xy_arrays = MDFLazyLoader.get_xy_arrays.__get__(mw.loader)
        qapp.processEvents()


def test_real_window_reload_during_slow_read_returns_quickly(
    mdf_window, mdf_files, qapp, dialog_stubs
):
    mw, load = mdf_window
    load(mdf_files[0])
    old_loader = mw.loader
    pw = mw.current_page.plot_widgets[0].plot_widget
    name = old_loader.var_names[0]
    gate = threading.Event()
    started = _slow_wrap_loader(old_loader, gate)
    old_weak = None
    try:
        assert variable_actions.add_variables_to_blank_plot([name], mw) is True
        assert wait_until(lambda: started.is_set(), 3.0)
        assert mw.plot_add_coordinator.pending_count() == 1
        assert mw._plot_add_pending_label.isHidden() is False

        t0 = time.perf_counter()
        mw.file_loader_manager.reload_data()
        reload_return = time.perf_counter() - t0
        # reload_data 入口/启动路径不得等旧 loader 的慢读（<100ms 目标；留环境余量）
        assert reload_return < 0.5, (
            f"慢读期间 reload_data 返回耗时 {reload_return * 1000:.1f} ms"
        )
        assert mw.plot_add_coordinator.pending_count() == 0, (
            "reload 开始即应失效旧请求并清 pending"
        )
        assert mw._plot_add_pending_label.isHidden(), "reload 后状态栏文案清理"

        assert wait_until(
            lambda: (
                isinstance(mw.loader, MDFLazyLoader)
                and mw.loader is not old_loader
                and len(mw.loader.var_names) > 0
                and not mw._is_loading_new_data
            ),
            10.0,
        ), "新 loader 未就绪（旧 loader 慢读不得阻塞 reload）"
        new_loader = mw.loader
        assert new_loader is not old_loader
        assert len(mw.loader.var_names) > 0
        # 旧请求迟到结果不得触碰新数据/页面
        gate.set()
        assert wait_until(
            lambda: not mw.plot_add_coordinator.has_retired()
            and mw.plot_add_coordinator.wait_idle(1000),
            8.0,
        ), "旧 loader 未在后台关闭/释放"
        assert name not in pw.curves, "reload 后旧 pending 结果不得写入曲线"
        assert dialog_stubs["warning"] == []
        assert dialog_stubs["critical"] == []
    finally:
        gate.set()
        try:
            old_loader.get_xy_arrays = MDFLazyLoader.get_xy_arrays.__get__(
                old_loader
            )
        except Exception:
            pass


def test_real_window_close_during_slow_read_pumps_and_cleans(
    dialog_stubs, app_settings, monkeypatch, qapp, tmp_path
):
    import sys

    from tests.fixtures.data_factory import write_mdf

    monkeypatch.setattr("sys.argv", ["csv_plot_e2e_close"])
    from src.ui.main_window import MainWindow

    mw = MainWindow()
    mw.show()
    qapp.processEvents()
    path = write_mdf(
        tmp_path / "close_syn.dat", version="4.10", n=10,
        with_enum=False, with_string=False, with_dup_group=True, press_si=True,
    )
    old = mw.loader
    dialog_stubs["open_file"] = (str(path), "MDF Files (*.mf4 *.mdf *.dat)")
    from PySide6.QtCore import Qt

    from PySide6.QtWidgets import QApplication

    mw.file_loader_manager.load_csv_file(str(path))
    assert wait_until(
        lambda: mw.loader is not None and mw.loader is not old
        and not mw._is_loading_new_data and len(mw.plot_widgets) > 0,
        10.0,
    )
    QApplication.processEvents()
    loader = mw.loader
    name = loader.var_names[0]
    gate = threading.Event()
    started = _slow_wrap_loader(loader, gate)
    assert variable_actions.add_variables_to_blank_plot([name], mw) is True
    assert wait_until(lambda: started.is_set(), 3.0)
    assert mw.plot_add_coordinator.pending_count() == 1
    fired = []
    timer = QTimer()
    timer.setSingleShot(True)
    timer.setTimerType(Qt.TimerType.PreciseTimer)
    timer.timeout.connect(lambda: (fired.append(1), gate.set()))
    timer.start(200)
    t0 = time.perf_counter()
    try:
        mw.close()
        elapsed = time.perf_counter() - t0
        assert fired == [1], "关闭等待期间事件循环必须保持响应"
        assert elapsed >= 0.15
        assert mw.plot_add_coordinator.pending_count() == 0
        assert mw._plot_add_pending_label.isHidden() or mw._plot_add_pending_label.text() == ""
        assert mw.plot_add_coordinator._worker is None or not mw.plot_add_coordinator._worker.isRunning()
    finally:
        timer.stop()
        gate.set()
        qapp.processEvents()
