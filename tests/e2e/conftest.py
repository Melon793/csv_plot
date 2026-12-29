"""e2e 共享夹具：真实 MainWindow（offscreen）+ 模态对话框替身。

e2e 层职责：验证「加载 → 浏览 → 绘图 → 交互」纵向链路在真实
MainWindow 上跑通，断言保持冒烟级（深断言下沉 component 层）。

关键隔离点（见 tests/README.md 陷阱清单）：
1. sys.argv 必须在构造 MainWindow 前重置——_handle_cli_args 会把
   pytest 的命令行参数当作数据文件路径去加载，触发 QMessageBox
   在 offscreen 永久阻塞；
2. QFileDialog/QMessageBox 静态方法统一替身化，防止任何模态弹窗阻塞；
3. 配置/日志路径由顶层 conftest 的环境变量注入隔离。
"""

import pytest

from PySide6.QtCore import Qt

from tests.fixtures.main_window_fixture import (
    build_main_window,
    install_dialog_stubs,
    patch_small_plot_matrix,
    teardown_main_window,
)
from tests.fixtures.waits import settle


@pytest.fixture()
def two_plots(loaded_window, qtbot, qapp):
    """同页 1×2：左 plot 画 speed，右 plot 画 rpm（需 ``full_matrix``）。"""
    mw = loaded_window
    page = mw.current_page
    for container in page.plot_widgets:
        container.plot_widget.clear_plot_item()
    mw.layout_manager.set_plots_visible(1, 2)
    qtbot.waitUntil(lambda: len(page.plot_widgets) >= 2, timeout=5000)
    left = page.plot_widgets[0].plot_widget
    right = page.plot_widgets[1].plot_widget
    assert left.plot_variable("speed")
    assert right.plot_variable("rpm")
    for pw in (left, right):
        qapp.processEvents()
        qtbot.waitUntil(
            lambda pw=pw: pw.view_box.sceneBoundingRect().height() > 100,
            timeout=5000,
        )
    settle()
    return mw, page, left, right

@pytest.fixture()
def dialog_stubs(monkeypatch):
    """模态对话框统一替身：记录调用 + 返回安全默认值。

    返回 dict：{"file": (path, filter), "warning": [...], ...}，
    用例可断言特定路径未触发错误弹窗。
    """
    return install_dialog_stubs(monkeypatch)


@pytest.fixture(autouse=True)
def _small_plot_matrix(request, monkeypatch):
    """e2e 统一缩小默认子图矩阵（5×3=15 → 1×1），每例省约 124ms。

    根因：`_apply_loader` 打开文件时按 ``PLOT_ROW_MAX_DEFAULT × PLOT_COL_MAX_DEFAULT``
    建满矩阵、再 `set_plots_visible` 隐藏多余格子；15 个 plot widget 每个约
    8.8ms，其中 14 个随即不可见。除下面两个 ``full_matrix`` 用例外，e2e 层
    无任何用例依赖 >1 个子图（全部只用 ``plot_widgets[0]``），故这里只需替身
    常量，不改断言。

    跳过本替身的两处（容量数字变化时它们各多建 3 图、约 +26ms）：
    - ``test_load_and_plot.py::test_default_matrix_builds_full_grid``：锁定
      "默认 5×3 应建满 15 图、可见仍 3×1"；
    - ``test_plot_tabs_reload_template.py::test_export_apply_keeps_curve_in_its_cell_when_first_cell_empty``：
      需要 1×2 布局，替身的 1×1 撑不开。
    """
    if request.node.get_closest_marker("full_matrix"):
        return  # 该用例要验真实默认矩阵，不打替身

    patch_small_plot_matrix(monkeypatch)


@pytest.fixture()
def main_window(qapp, app_settings, dialog_stubs, monkeypatch, qtbot):
    """真实 MainWindow 夹具（offscreen）。

    构造前重置 sys.argv（防止 pytest 参数进入 _handle_cli_args），
    收尾 close() 触发正常退出路径（closeEvent → 自动保存/清理）。
    """
    mw = _build_main_window(monkeypatch, qtbot, ["csv_plot_e2e"])
    yield mw
    _teardown_main_window(mw, qapp, qtbot, monkeypatch)


@pytest.fixture()
def cli_window(qapp, app_settings, dialog_stubs, monkeypatch, qtbot, tmp_path):
    """以「argv 带数据文件路径」构造的 MainWindow（模拟双击文件/命令行打开）。

    钉构造次序（§6.4）：_handle_cli_args 在 ``__init__`` 内就会走 load_csv_file
    → _apply_loader → _update_can_db_ui，这条链上要摸 CAN 段与抽屉 —— 晚建一步
    这轮刷新就打在缺的属性上（静默不更新或直接崩），所以这里用真窗口走一遍。
    """
    from tests.fixtures.data_factory import make_simple_rows, write_csv

    csv = write_csv(
        tmp_path / "cli_demo.csv",
        header=["time", "speed", "rpm", "flag"],
        units=["s", "km/h", "rpm", "-"],
        rows=make_simple_rows(20),
    )
    mw = _build_main_window(monkeypatch, qtbot, ["csv_plot_cli", str(csv)])
    yield mw
    _teardown_main_window(mw, qapp, qtbot, monkeypatch)


_build_main_window = build_main_window
_teardown_main_window = teardown_main_window


@pytest.fixture()
def loaded_window(main_window, qapp, qtbot, dialog_stubs, tmp_path):
    """已加载合成 CSV 的 MainWindow（模拟 help.md 1️⃣ 加载数据）。

    通过点击「导入数据文件」按钮 + QFileDialog 替身注入路径，
    走完整用户路径（load_btn_click → load_csv_file → 建图）。
    """
    from tests.fixtures.data_factory import make_simple_rows, write_csv

    csv = write_csv(
        tmp_path / "e2e_demo.csv",
        header=["time", "speed", "rpm", "flag"],
        units=["s", "km/h", "rpm", "-"],
        rows=make_simple_rows(50),
    )
    dialog_stubs["open_file"] = (str(csv), "CSV/TXT Files (*.csv)")

    qtbot.mouseClick(main_window.load_btn, Qt.MouseButton.LeftButton)

    # 等待加载完成：小文件同步路径，但仍以防抖/延迟刷新为准确认点
    qtbot.waitUntil(lambda: main_window.loader is not None, timeout=5000)
    qtbot.waitUntil(lambda: len(main_window.plot_widgets) > 0, timeout=5000)
    qapp.processEvents()

    assert not dialog_stubs["critical"], f"加载出现错误弹窗: {dialog_stubs['critical']}"
    return main_window
