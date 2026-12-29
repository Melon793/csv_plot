"""真实 MainWindow 共享夹具助手（供 e2e 与 component 共用）。

集中管理：
1. sys.argv 重置（防止 pytest 参数进入 _handle_cli_args）；
2. QFileDialog / QMessageBox 模态对话框统一替身；
3. 默认子图矩阵缩至 1×1（降低每例构造耗时）；
4. 收尾期已知定时器竞态异常过滤与窗口关闭。
"""

from __future__ import annotations

import sys
import traceback

from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

# 已知的清理期竞态异常（非功能缺陷）：加载链路会调度
# QTimer.singleShot 延迟回调（如 _post_reload_ui_refresh），窗口关闭/
# 销毁后这些定时器仍可能触发，src 内部已自行容错，但 PySide6 会把
# 槽函数异常交给 sys.excepthook → pytest-qt 记入异常池并错误归因给
# 其他用例（随机失败）。在 teardown 内对 pytest-qt 的钩子包一层过滤。
_KNOWN_TEARDOWN_RACE_MARKERS = (
    "_post_reload_ui_refresh",
    "_deferred_cursor_refresh_all",
    "_safety_force_unlock",
    "_restore_cursor_state_after_reload",
)


def _install_race_filter():
    """包装当前 sys.excepthook（pytest-qt 捕获钩子）：
    已知清理竞态异常直接吞掉，其余照常交给原钩子。"""
    wrapped = sys.excepthook

    def filtered(exc_type, exc_value, exc_tb):
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        if any(m in tb_text for m in _KNOWN_TEARDOWN_RACE_MARKERS):
            return
        wrapped(exc_type, exc_value, exc_tb)

    sys.excepthook = filtered
    return wrapped


def install_dialog_stubs(monkeypatch) -> dict:
    """模态对话框统一替身：记录调用 + 返回安全默认值。"""
    records = {
        "open_file": ("", ""),  # 默认取消选择
        "warning": [],
        "critical": [],
        "information": [],
        "question": [],
    }

    def fake_get_open_file_name(
        parent=None, caption="", directory="", filter="", *args, **kwargs
    ):
        return records["open_file"]

    def make_recorder(kind, ret):
        def fake(parent, title, text, *args, **kwargs):
            records[kind].append((title, text))
            return ret

        return fake

    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", staticmethod(fake_get_open_file_name)
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(make_recorder("warning", QMessageBox.StandardButton.Ok)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(make_recorder("critical", QMessageBox.StandardButton.Ok)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(make_recorder("information", QMessageBox.StandardButton.Ok)),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(make_recorder("question", QMessageBox.StandardButton.No)),
    )
    return records


def patch_small_plot_matrix(monkeypatch) -> None:
    """把 MainWindow 默认子图矩阵缩到 1×1（避免每例建 14 个不可见 plot）。"""
    import src.ui.main_window as main_window_mod

    for name in (
        "PLOT_ROW_MAX_DEFAULT",
        "PLOT_COL_MAX_DEFAULT",
        "PLOT_ROW_CURRENT_DEFAULT",
        "PLOT_COL_CURRENT_DEFAULT",
    ):
        monkeypatch.setattr(main_window_mod, name, 1)


def build_main_window(
    monkeypatch,
    qtbot,
    argv,
    *,
    size: tuple[int, int] | None = None,
):
    """重置 sys.argv 并构造显示一个真实 MainWindow（offscreen）。"""
    monkeypatch.setattr("sys.argv", argv)

    from src.ui.main_window import MainWindow

    mw = MainWindow()
    qtbot.addWidget(mw)
    if size is not None:
        mw.resize(*size)
    mw.show()
    QApplication.processEvents()
    return mw


def teardown_main_window(mw, qapp, qtbot, monkeypatch) -> None:
    """收尾真实 MainWindow：仅在清理窗口安装竞态过滤并安全 close。"""
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    _install_race_filter()
    try:
        _loaded = mw.loader is not None
    except RuntimeError:
        _loaded = False  # WA_DeleteOnClose：用例体内已自行关闭
    if _loaded:
        qtbot.wait(80)
    qapp.processEvents()
    try:
        mw.close()
    except RuntimeError:
        pass  # WA_DeleteOnClose：可能已被销毁
    qapp.processEvents()
