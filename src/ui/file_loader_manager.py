"""FileLoaderManager - 文件加载管理

负责 MainWindow 的文件加载功能：
- 文件对话框与路径验证
- 同步/异步加载路由
- 数据加载进度与状态管理
- 加载后 UI 同步
"""

from __future__ import annotations
import copy
import gc
import os
import sys
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, Qt, QStandardPaths, QTimer, QSignalBlocker, Slot
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QMessageBox,
    QProgressDialog,
)

from src.core.config import (
    BLF_MAX_MESSAGES,
    IDENTITY_GROUP_FP_ENABLED,
    IDENTITY_RELOAD_REMAP_ENABLED,
    BLF_MAX_PAYLOAD_BYTES,
    BLF_TEXT_CANCELLED,
    BLF_TEXT_DB_MISSING,
    BLF_TEXT_FILE_UPDATED,
    BLF_TEXT_NO_DB_SELECTED,
    BLF_TEXT_NO_SIGNAL,
    BLF_TEXT_BINDING_EXCLUDED,
    BLF_TEXT_POOL_EMPTY,
    BLF_TEXT_SIDECAR_FOUND,
    BLF_TEXT_SIDECAR_ISSUES,
    BLF_TEXT_TRUNCATED,
    BLF_TEXT_TRUNCATED_PAYLOAD,
    FILE_SIZE_LIMIT_BACKGROUND_LOADING,
    RATIO_RESET_PLOTS,
    safe_qt_op,
    widget_alive as _qt_alive,
)
from src.core.curve_transform import unproject_x
from src.core.data_types import (
    CurveStyle,
    AutoDetectError,
)
from src.data.can_bindings import (
    CanBindings,
    is_dir_writable,
    load_yaml,
    save_yaml,
    sidecar_config_path,
)
from src.utils.paths import (
    SUPPORTED_DATA_EXTENSIONS,
    extract_supported_extension,
    normalize_input_path,
)

from src.ui.main_window_base_manager import MainWindowBaseManager
from src.core.logger import get_logger

logger = get_logger("ui.file_loader")

def _delete_dialog_next_turn(dialog) -> None:
    """当前回调栈退出后再销毁对话框；定时器归 dialog 所有，随其一起回收。"""
    timer = QTimer(dialog)
    timer.setSingleShot(True)
    timer.timeout.connect(dialog.deleteLater)
    timer.start(0)


class _LoaderSignalRelay(QObject):
    """把加载线程信号接到生命周期不超过 MainWindow 的 QObject receiver。

    ``FileLoaderManager`` 不是 QObject，直接连接它的绑定方法无法获得 Qt 的
    receiver 销毁即断开语义。relay 由 MainWindow 拥有；线程迟到信号最迟在
    主窗口关闭时随 relay 一起断开。terminal 信号处理后还会提前 deleteLater，
    避免连续加载在父窗口下累积隐藏 relay。
    """

    def __init__(self, parent, manager, file_path: str, load_version: int,
                 is_reload: bool, *, blf: bool):
        super().__init__(parent)
        self._manager = manager
        self._file_path = file_path
        self._load_version = load_version
        self._is_reload = is_reload
        self._blf = blf

    def _release(self) -> None:
        self.deleteLater()

    def _is_shutting_down(self) -> bool:
        parent = self.parent()
        return False if parent is None else bool(parent.load_state.is_being_destroyed)

    @Slot(object)
    def finished(self, loader) -> None:
        try:
            # 关窗等待会处理事件；此时只能释放结果，不得再往将销毁的窗口应用。
            if self._is_shutting_down():
                self._manager._discard_loader(loader)
                return
            if self._blf:
                self._manager._on_blf_done(
                    loader, self._file_path, self._load_version, self._is_reload
                )
            else:
                self._manager._on_load_done(
                    loader, self._file_path, self._load_version, self._is_reload
                )
        finally:
            self._release()

    @Slot(str)
    def error(self, msg: str) -> None:
        try:
            if self._is_shutting_down():
                return
            if self._blf:
                self._manager._on_blf_error(msg, self._is_reload, self._load_version)
            else:
                self._manager._on_load_error(msg)
        finally:
            self._release()

    @Slot(int)
    def progress(self, value: int) -> None:
        if not self._is_shutting_down() and self._blf:
            self._manager._on_blf_progress(value, self._load_version)

    @Slot()
    def canceled(self) -> None:
        if not self._is_shutting_down() and self._blf:
            self._manager._on_blf_cancel(self._file_path, self._load_version)

    @Slot(str)
    def cancelled(self, path: str) -> None:
        try:
            if self._is_shutting_down():
                return
            if self._blf:
                self._manager._on_blf_cancelled(
                    path, self._is_reload, self._load_version
                )
        finally:
            self._release()


_LAZY_LOADER_NAMES = {
    "FastDataLoader": ("src.data.loader", "FastDataLoader"),
    "DataLoadThread": ("src.data.loader", "DataLoadThread"),
    "MDFLazyLoader": ("src.data.mdf_lazy_loader", "MDFLazyLoader"),
}


def __getattr__(name):
    """Keep legacy module symbols patchable without importing them at startup."""
    target = _LAZY_LOADER_NAMES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    value = getattr(import_module(target[0]), target[1])
    globals()[name] = value
    return value


def _loader_class(name: str):
    return globals().get(name) or __getattr__(name)


# 可加载的后缀白名单：单一真源在 src.utils.paths.SUPPORTED_DATA_EXTENSIONS
SUPPORTED_EXTENSIONS = SUPPORTED_DATA_EXTENSIONS


@dataclass(frozen=True, slots=True)
class _ResolvedFileFormat:
    """一次加载要用的格式参数（`_resolve_file_format` 的返回值）。"""

    sep: str | None
    desc_rows: int | None
    has_unit: bool | None
    encoding: str | None
    sheet_name: str | None
    is_blf: bool
    is_excel: bool


@dataclass
class _ReloadPlotAsset:
    """单个子图在 reload 前的曲线资产与身份快照（R4）。

    快照必须在 ``_begin_data_reload``（旧 loader 尚未替换）内采集：
    ``curves`` / ``invalid_curves`` 的键与样式、旧 loader 的身份条目都在
    此刻可读；``_swap_loader`` 之后旧 loader 已被释放。
    """

    page_index: int
    cell_index: int | None
    widget: object
    names: list[str] = field(default_factory=list)
    invalid_names: list[str] = field(default_factory=list)
    identities: dict[str, dict | None] = field(default_factory=dict)
    #: R4 组指纹：旧名 → 稳定组引用（g0、g1…，模板内键，不与文件组序号对位）。
    group_refs: dict[str, str] = field(default_factory=dict)
    #: R4 组指纹：组引用 → 旧 loader 的组指纹；同一组只存一份。
    group_fingerprints: dict[str, dict] = field(default_factory=dict)
    curve_state: dict[str, dict] = field(default_factory=dict)
    invalid_refs: dict[str, object] = field(default_factory=dict)
    #: 第一次重建实际落下的旧名 → 显示名；R8 二次重建据此计算旁路 delta
    targets: dict[str, str] = field(default_factory=dict)
    #: 明确降占位、禁止复活循环重画的名字（§7 / §11.2）
    no_revive: set[str] = field(default_factory=set)


@dataclass
class _ReloadIdentitySnapshot:
    """R4 换数据 / 重载身份快照，绑定采集时的 ``_data_version``。"""

    version: int
    loader_type: str
    plots: list[_ReloadPlotAsset] = field(default_factory=list)
    proposals: list = field(default_factory=list)
    #: 提案行号 → (plot 下标, 名字, 是否来自 invalid_curves)
    rows: list[tuple[int, str, bool]] = field(default_factory=list)
    pending: bool = False
    #: 第一次重建的全局旧名 → 新名，供数据表 / 暂存区旁路同步
    first_pass_global: dict[str, str] = field(default_factory=dict)


class FileLoaderManager(MainWindowBaseManager):
    """负责文件加载相关功能"""

    _last_replot_result = "empty"

    def _clear_undo_stack(self, reason: str) -> None:
        """清空主窗口的撤销栈（导入 / 重载之后，幂等）。

        组件测试用的宿主替身没有撤销栈，故按 hasattr 兜底。
        """
        clear = getattr(self.mw, "_clear_undo_stack", None)
        if callable(clear):
            clear(reason)

    @property
    def _has_valid_loader(self) -> bool:
        return hasattr(self.mw, "loader") and self.mw.loader is not None

    @property
    def _has_valid_data(self) -> bool:
        return (
            self._has_valid_loader
            and hasattr(self.mw.loader, "datalength")
            and self.mw.loader.datalength > 0
        )

    @property
    def _current_data_length(self) -> int:
        return self.mw.loader.datalength if self._has_valid_loader else 0

    # BLF / CAN 数据库状态（§5）。在 __init__ 之外声明类级默认值，避免
    # 未走过 BLF 路径时 getattr 一路传默认值、也让单能直接断言初始态。
    _blf_progress = None
    # BLF 配置 = 有序库池 + 通道绑定 + 别名。绑定必须与池同生命周期地穿透
    # reload / 重选 / F 回环，否则会静默丢绑定（评审 F8）。
    _blf_can_cfg: CanBindings | None = None
    # 取消标记按**代次**记录而不是一个全局布尔：进度框的 canceled 是同步落地，
    # 而旧线程的 cancelled/finished 会在后来的事件循环里迟到（见 _start_blf_load
    # 的保活注释），单布尔会被旧线程把新一轮导入误杀。
    _blf_load_version = -1
    # ``None`` = 本轮没取消过。不能用 -1 当哨兵：-1 也是「直接调用不传代次」
    # 的默认形参，两者混淆会让取消恢复一次也不跑。
    _blf_cancelled_version = None
    _blf_thread_refs: list | None = None
    _blf_force_dialog = False
    _blf_preset_cfg: CanBindings | None = None
    # F 路径（库与报文完全不通）暂存**已经扫完**的 loader：报文桶与数据库是解耦
    # 的，重开对话框换库只需要重绑（毫秒级），不必把整文件再扫一遍。
    _blf_pending_loader = None

    @staticmethod
    def load_dict(path: str, *, default=None) -> dict:
        import ujson as json

        if not os.path.exists(path):
            return {} if default is None else default
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            raise

    @staticmethod
    def _resolve_config_path(filename: str) -> str | None:
        if getattr(sys, "frozen", False):
            exe_dir = os.path.dirname(sys.executable)
            candidate = os.path.join(exe_dir, filename)
            if os.path.isfile(candidate):
                return candidate
        cwd_candidate = os.path.join(os.getcwd(), filename)
        if os.path.isfile(cwd_candidate):
            return cwd_candidate
        return None

    def load_btn_click(self):
        if self.mw.load_state.is_loading_new_data:
            return

        self.mw.load_btn.setEnabled(False)

        try:
            initial_dir = self._get_dialog_initial_directory()
            file_filter = (
                "All Files (*.*);;"
                "CSV/TXT Files (*.csv *.txt *.mfile *.t00 *.t01 *.t10 *.t11);;"
                "MDF Files (*.mf4 *.mdf *.dat);;"
                "BLF Files (*.blf);;"
                "Excel Files (*.xlsx *.xlsm)"
            )

            file_path, _ = QFileDialog.getOpenFileName(
                self.mw, "选择数据文件", initial_dir, file_filter
            )

            if file_path:
                self.load_csv_file(file_path)
            else:
                logger.debug("用户取消文件选择")
                self.mw.load_btn.setEnabled(True)
        except Exception:
            self.mw.load_btn.setEnabled(True)
            raise

    def _validate_file_path(self, file_path: str) -> bool:
        if not file_path or not isinstance(file_path, str):
            QMessageBox.warning(self.mw, "文件错误", "请选择一个有效的文件")
            return False

        if not os.path.isfile(file_path):
            QMessageBox.warning(self.mw, "文件错误", "文件不存在")
            return False

        return True

    def _check_file_size(self, file_path: str) -> bool:
        try:
            file_size = os.path.getsize(file_path)
            if file_size == 0:
                QMessageBox.warning(self.mw, "文件错误", "文件为空")
                return False

            if file_size > 1024 * 1024 * 1024:
                reply = QMessageBox.question(
                    self.mw,
                    "文件过大",
                    f"文件大小 {file_size/(1024*1024*1024):.1f}GB 较大，加载可能需要较长时间，是否继续？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                return reply == QMessageBox.StandardButton.Yes

            return True

        except OSError as e:
            QMessageBox.critical(self.mw, "文件访问错误", f"无法访问文件: {e}")
            return False

    @staticmethod
    def _detach_vlines_from_scene(widget):
        """将 vline/vline2 从 scene 中物理移除（v5.11）。

        reload 期间 macOS 异步 paint (sendSpontaneousEvent) 可能遍历 BSP 树，
        访问 InfiniteLine 内部已失效的 C++ 坐标缓存导致 NULL+0x90 SIGSEGV。
        将 vline 从 scene 移除后，C++ 层不可能遍历到它。
        
        注意：必须使用 PlotItem.removeItem() 而非 scene.removeItem()，
        因为 PlotItem 内部维护 items 列表，scene.removeItem() 不会清理它，
        导致后续 PlotItem.addItem() 因重复而跳过。
        """
        if not hasattr(widget, "plot_item") or widget.plot_item is None:
            return
        for attr_name in ("vline", "vline2"):
            vline = getattr(widget, attr_name, None)
            if vline is None:
                continue
            try:
                # 使用 PlotItem.removeItem() 同时清理 scene 和 PlotItem.items
                widget.plot_item.removeItem(vline)
            except RuntimeError:
                # C++ 对象已销毁（预期场景），记录 debug 便于排查
                logger.debug("移除 %s 时 C++ 对象已销毁，跳过", attr_name, exc_info=True)
            except Exception:
                logger.debug("移除 %s 时异常", attr_name, exc_info=True)

    @staticmethod
    def _reattach_vlines_to_scene(widget):
        """将 vline/vline2 重新添加到 scene 中（v5.11）。

        在 _restore_cursor_state_after_reload 中调用，与 _detach_vlines_from_scene 配对。
        注意：_detach 使用 PlotItem.removeItem() 已同时清理 scene 和 PlotItem.items，
        因此这里可以安全使用 PlotItem.addItem() 重新添加。
        """
        if not hasattr(widget, "plot_item") or widget.plot_item is None:
            return
        for attr_name in ("vline", "vline2"):
            vline = getattr(widget, attr_name, None)
            if vline is None:
                continue
            try:
                # 仅当 vline 不在 scene 中时才重新添加
                if vline.scene() is None:
                    widget.plot_item.addItem(vline, ignoreBounds=True)
                # else: vline 已在 scene 中，跳过
            except RuntimeError:
                # C++ 对象已销毁（预期场景），记录 debug 便于排查
                logger.debug("添加 %s 时 C++ 对象已销毁，跳过", attr_name, exc_info=True)
            except Exception:
                logger.debug("添加 %s 时异常", attr_name, exc_info=True)

    @staticmethod
    def _reconnect_vline_signals(widget):
        """幂等重连 vline/vline2 的 sigPositionChanged 信号。

        v5.x 修复：_begin_data_reload 断开了 vline 信号，但 _restore_cursor_state_after_reload
        在 free cursor 路径下提前 return 跳过重连，导致后续开启 anchored cursor 时
        on_vline_position_changed 永不触发、跨 plot cursor link 失效。
        本方法在所有路径下统一重连，先 disconnect 再 connect 保证幂等。
        """
        for line_attr in ("vline", "vline2"):
            line = getattr(widget, line_attr, None)
            if line is None:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=RuntimeWarning)
                    line.sigPositionChanged.disconnect(widget.on_vline_position_changed)
            except (TypeError, RuntimeError):
                pass  # 原本就未连接，忽略
            try:
                line.sigPositionChanged.connect(widget.on_vline_position_changed)
            except (TypeError, RuntimeError) as e:
                logger.debug("重连 %s 信号失败: %s", line_attr, e)

    def _clamp_pinned_to_global_range(self, pinned_values):
        """将 pinned 值钳制到全局数据 X 范围内。

        v5.x 修复问题 A：reload 后新数据范围可能变小，旧 pinned 值可能超出范围。
        这里显式钳制的目的不是「补 setPos 的漏」（InfiniteLine.setPos 本来就会按
        maxRange 钳制，见 pyqtgraph InfiniteLine.setPos），而是让 MainWindow 与
        各 widget 的 pinned_x_values 在恢复前就一致，避免把越界值写进状态后再被
        各图 bounds 各自钳成不同数值。
        """
        if not pinned_values:
            return list(pinned_values)
        try:
            x_min, x_max = self.mw.cursor_sync_manager.collect_global_x_range()
            if x_min is None or x_max is None:
                return list(pinned_values)
            return [max(float(x_min), min(float(x_max), v)) for v in pinned_values]
        except Exception:
            logger.debug("钳制 pinned 值失败，返回原值", exc_info=True)
            return list(pinned_values)

    def _rollback_begin_data_reload(self) -> None:
        """_begin_data_reload 或加载启动前配置抛错时的即时回滚。"""
        version = self.mw.load_state.data_version
        try:
            self._clear_identity_snapshot(version)
        except Exception:
            logger.debug("回滚清理身份快照失败", exc_info=True)
        try:
            self._stop_safety_timer()
        except Exception:
            logger.debug("回滚停止 safety timer 失败", exc_info=True)
        self._safety_unlock_version = -1
        for container in self._iter_all_containers():
            widget = getattr(container, "plot_widget", None)
            if not widget or not _qt_alive(widget):
                continue
            try:
                widget._is_updating_data = False
            except Exception:
                logger.debug("回滚复位 _is_updating_data 失败", exc_info=True)
            safe_qt_op(widget.setUpdatesEnabled, True)
            try:
                self._reattach_vlines_to_scene(widget)
            except Exception:
                logger.debug("回滚重挂 vline 失败", exc_info=True)
        self.mw.load_state.is_loading_new_data = False

    def _begin_data_reload(self):
        if self.mw.load_state.is_loading_new_data:
            return
        self.mw.load_state.is_loading_new_data = True
        try:
            self.mw.load_state.data_version += 1
            # Phase 2 2B-3：数据版本递增后立刻让异步添加请求失效（清普通队列
            # + 撤 pending 状态/搜索栏标记 + 标记在途 job 取消；不等待 worker）。
            # 必须在身份快照采集之前，保证新版本 token 先失效。
            coordinator = getattr(self.mw, "plot_add_coordinator", None)
            if coordinator is not None:
                try:
                    coordinator.invalidate_for_version(self.mw.load_state.data_version)
                except Exception:
                    logger.debug("重载使异步添加请求失效失败", exc_info=True)
            # R4（§7）：旧 loader 尚未替换，此刻采集曲线身份 / 样式快照。
            # 必须早于本函数后续的拆卸动作（会清 curves 的场景写入口）。
            self._capture_identity_snapshot()

            # v5.8 修复：取消之前的 safety timer，防止跨 reload 的过期 timer 触发 _force_unlock_all。
            # 之前的实现仅靠版本号防污染，但 _safety_unlock_version 会被最新 _end_data_reload 覆盖，
            # 导致旧 timer 触发时版本检查通过，误执行 _force_unlock_all 清除新曲线。
            self._stop_safety_timer()
            self._safety_unlock_version = -1

            if hasattr(self.mw, "_crosshair_update_timer"):
                self.mw._crosshair_update_timer.stop()
            self.mw._pending_crosshair_x = None

            # 保存 pinned cursor 状态以便重载后恢复
            pinned_x_values = list(getattr(self.mw, "pinned_x_values", []))
            cursor_mode = getattr(self.mw, "cursor_mode", "1 free cursor")
            self.mw.load_state.saved_pinned_x_values = pinned_x_values
            self.mw.load_state.saved_cursor_mode = cursor_mode

            try:
                self.mw.cursor_sync_manager.reset_all_pin_states()
            except Exception:
                logger.debug("重置 pin 状态失败（可能数据已变更）")
            # 拆卸场景是所有页都要做的例外（§5.5 末注）：reload 期间每个子图都
            # 必须断信号、摘 vline、清 item，否则隐藏页会以“冻结/幽灵 region/
            # 旧数据引用”的形式静默坏掉。非活动页拆完后不要立即重建 cursor item，
            # 留给激活时的 restore_scene。
            for container in self._iter_all_containers():
                widget = getattr(container, "plot_widget", None)
                if not widget:
                    continue
                # 触摸板刷选属于旧数据会话；reload 开始立即取消，不能等 250ms 静默定时器。
                reset_scroll = getattr(widget, "_reset_trackpad_scroll", None)
                if callable(reset_scroll):
                    reset_scroll()
                # v5.x: 断开 vline/vline2 信号，防止中间态触发回调导致 SIGSEGV
                # 重复 reload 时信号可能已断开，使用 catch_warnings 抑制 libpyside 的 RuntimeWarning
                if hasattr(widget, "vline"):
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", category=RuntimeWarning)
                            widget.vline.sigPositionChanged.disconnect(
                                widget.on_vline_position_changed
                            )
                    except (TypeError, RuntimeError) as e:
                        logger.debug("断开 vline 信号失败(可能已断开): %s", e)
                if hasattr(widget, "vline2"):
                    try:
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore", category=RuntimeWarning)
                            widget.vline2.sigPositionChanged.disconnect(
                                widget.on_vline_position_changed
                            )
                    except (TypeError, RuntimeError) as e:
                        logger.debug("断开 vline2 信号失败(可能已断开): %s", e)
                # v5.11: 将 vline/vline2 从 scene 中物理移除，防止 reload 期间
                # macOS 异步 paint (sendSpontaneousEvent) 遍历 BSP 树时访问 InfiniteLine
                # 内部已失效的 C++ 坐标缓存 → NULL+0x90 SIGSEGV。
                # reload 完成后在 _restore_cursor_state_after_reload 中重新添加。
                self._detach_vlines_from_scene(widget)
                if hasattr(widget, "_safe_clear_plot_items"):
                    try:
                        widget._safe_clear_plot_items()
                    except Exception:
                        logger.debug("_safe_clear_plot_items 失败（数据重载期间）")
                # 清除旧 X limits，防止跨文件切换时旧 limits 残留导致 X-link 钳制
                if hasattr(widget, "plot_item") and widget.plot_item is not None:
                    try:
                        widget.plot_item.setLimits(xMin=None, xMax=None)
                    except Exception:
                        logger.debug("清除 X limits 失败（数据重载期间）")
                if hasattr(widget, "_cursor_trash_bin"):
                    widget._cursor_trash_bin.clear()
                if hasattr(widget, "_pending_delete_items"):
                    # 【崩溃修复】pending item 必须先从 scene 物理移除再释放 Python 引用。
                    # PySide6 中 QGraphicsItem 的 Python 引用归零即销毁 C++ 对象，
                    # 若 item 仍注册在 scene 中，BSP 树残留悬空指针 → 后续 paint
                    # 遍历到它时 EXC_BAD_ACCESS/SIGSEGV（topLevelItem 崩溃签名）。
                    # 移除后移入 trash bin 保持引用，延迟到下一轮清理时释放。
                    # 注：trash bin 中是上一轮已 removeItem 的 item，此处清空安全。
                    pending = widget._pending_delete_items
                    scene = None
                    plot_item = getattr(widget, "plot_item", None)
                    if plot_item is not None:
                        try:
                            scene = plot_item.scene()
                        except RuntimeError:
                            scene = None
                    trash = getattr(widget, "_cursor_trash_bin", None)
                    for item in pending:
                        if item is None:
                            continue
                        try:
                            in_scene = item.scene() is not None
                        except RuntimeError:
                            in_scene = False
                        if in_scene:
                            # PlotItem.removeItem 同时清理 scene 与 PlotItem.items
                            # （scene.removeItem 会残留 PlotItem.items 引用）
                            removed = False
                            if plot_item is not None:
                                try:
                                    plot_item.removeItem(item)
                                    removed = True
                                except Exception:
                                    logger.debug(
                                        "plot_item.removeItem 失败", exc_info=True
                                    )
                            if not removed and scene is not None:
                                safe_qt_op(scene.removeItem, item)
                        safe_qt_op(item.setVisible, False)
                        if trash is not None:
                            trash.append(item)
                    widget._pending_delete_items.clear()
                widget._is_updating_data = True
                widget._cached_data_version = 0  # 设为0跳过版本比对，由 _is_updating_data 和 _is_loading_new_data 提供锁定
                # 暂停视图更新，防止 scene 中间状态触发 paint event 导致 SIGSEGV
                widget.setUpdatesEnabled(False)
                if hasattr(widget, "_cancel_ui_refresh"):
                    widget._cancel_ui_refresh()
                if hasattr(widget, "_cursor_refresh_timer"):
                    widget._cursor_refresh_timer.stop()
                if hasattr(widget, "_interaction_timer"):
                    widget._interaction_timer.stop()
        except Exception:
            self._rollback_begin_data_reload()
            raise

    def _end_data_reload(self):
        if not self.mw.load_state.is_loading_new_data:
            return

        # 不在此时清除任何锁（_is_updating_data / _is_loading_new_data）
        # v5.0：锁的清除最终在 _post_reload_ui_refresh() 中执行（经 _restore_cursor_state_after_reload 调度），
        # 确保 setUpdatesEnabled(True) 和场景刷新完成后才放行 paintEvent

        # 安全性兜底：如果 _restore_cursor_state_after_reload 因极端情况未执行，
        # 3 秒后强制解锁。使用版本号防止跨 reload 污染。
        self._safety_unlock_version = self.mw.load_state.data_version
        self._safety_timer = QTimer(self.mw)
        self._safety_timer.setSingleShot(True)
        self._safety_timer.timeout.connect(self._safety_force_unlock)
        self._safety_timer.start(3000)

        # 必须走 _schedule_delayed（QTimer 实例，parent 归 mw）：三参
        # QTimer.singleShot 在 Nuitka 打包形态下会抛 TypeError，这一句失败
        # 就等于整条收尾链路不再执行 → 3 秒后兜底解锁接管
        self._schedule_delayed(0, self._restore_cursor_state_after_reload)

    def _schedule_delayed(self, msec: int, slot):
        """在 ``msec`` 毫秒后把 ``slot`` 投递到 GUI 线程；窗口销毁即取消。

        不用 ``QTimer.singleShot``：三参重载在 Nuitka 打包形态下重载解析
        不稳定（PySide6 post-load 补丁只保活两参形态的槽）会抛 TypeError；
        两参重载又没有 context，窗口销毁后回调还会打到已删控件。QTimer 实例
        的 parent 归 ``mw``，窗口销毁时定时器随之销毁、回调不再投递，与三参
        重载语义等价；``timeout.connect(slot)`` 会保活槽对象。
        """
        timer = QTimer(self.mw)
        timer.setSingleShot(True)
        timer.timeout.connect(slot)
        # 与静态 singleShot 语义对齐：触发后自毁，否则每次调用都会在 mw 上
        # 留下一个闲置定时器
        timer.timeout.connect(timer.deleteLater)
        timer.start(max(0, int(msec)))
        return timer

    # ------------------------------------------------------------------
    # R4：换数据 / 重载身份快照与重映射（需求 §7 / §11.2）
    # ------------------------------------------------------------------

    def _clear_identity_snapshot(self, version: int | None = None) -> None:
        """清理 R4 快照；``version`` 给定时只在版本匹配时清理。

        成功、失败、取消、早退、窗口销毁都必须调用（§7「清理」）。
        """
        snapshot = getattr(self, "_reload_identity_snapshot", None)
        if snapshot is None:
            return
        if version is not None and snapshot.version != version:
            return
        self._reload_identity_snapshot = None

    def _container_page_index(self, container) -> int:
        page = getattr(container, "page", None)
        page_index = getattr(self.mw, "page_index", None)
        if page is not None and callable(page_index):
            try:
                index = page_index(page)
            except Exception:
                index = -1
            if index >= 0:
                return index
        return 0

    @staticmethod
    def _container_cell_index(container) -> int | None:
        page = getattr(container, "page", None)
        widgets = list(getattr(page, "plot_widgets", None) or [])
        try:
            return widgets.index(container)
        except ValueError:
            return None

    @staticmethod
    def _safe_identity(get_info, name: str) -> dict | None:
        """``get_channel_info`` → 身份条目；旧 loader 缺变量时静默为 None。"""
        from src.core.template_identity import identity_from_channel_info

        try:
            info = get_info(name)
        except Exception:
            return None
        if not isinstance(info, dict):
            return None
        try:
            return identity_from_channel_info(info)
        except Exception:
            return None

    def _capture_identity_snapshot(self) -> None:
        """在旧 loader 被替换前采集曲线身份与样式（§7「采集时机」）。

        只对 MDF 生效：CSV / Excel 无 ``get_channel_info``，BLF 不在本期
        R4 范围内；跨 kind 不做重映射。
        """
        self._clear_identity_snapshot()
        if not IDENTITY_RELOAD_REMAP_ENABLED:
            return
        old_loader = getattr(self.mw, "loader", None)
        if old_loader is None or getattr(old_loader, "LOADER_TYPE", "") != "mdf":
            return
        get_info = getattr(old_loader, "get_channel_info", None)
        if not callable(get_info):
            return
        # R2 采集能力：与模板侧（PlotConfigManager._collect_curve_identities）
        # 同口径。loader 不提供组接口（CSV / Excel / BLF / 旧替身）时只采集
        # 曲线级身份；开关关闭时整条组指纹链不参与，等价旧行为。
        gvgi = getattr(old_loader, "get_var_group_index", None)
        ggfp = getattr(old_loader, "get_group_fingerprint", None)
        collect_groups = (
            IDENTITY_GROUP_FP_ENABLED and callable(gvgi) and callable(ggfp)
        )

        def _capture_group(asset: _ReloadPlotAsset, name: str) -> None:
            if not collect_groups:
                return
            try:
                gi = gvgi(name)
                ref = f"g{gi}"
                if ref not in asset.group_fingerprints:
                    asset.group_fingerprints[ref] = ggfp(gi)
                asset.group_refs[name] = ref
            except Exception:
                logger.debug("reload 组指纹采集失败: %s", name, exc_info=True)

        plots: list[_ReloadPlotAsset] = []
        for container in self._iter_all_containers():
            widget = getattr(container, "plot_widget", None)
            if widget is None or not _qt_alive(widget):
                continue
            curves = getattr(widget, "curves", None) or {}
            invalid = getattr(widget, "invalid_curves", None) or {}
            if not curves and not invalid:
                continue
            asset = _ReloadPlotAsset(
                page_index=self._container_page_index(container),
                cell_index=self._container_cell_index(container),
                widget=widget,
            )
            for name in list(curves):
                ci = curves[name]
                asset.names.append(name)
                asset.identities[name] = self._safe_identity(get_info, name)
                _capture_group(asset, name)
                asset.curve_state[name] = CurveStyle.from_curve_info(ci).to_reload_dict()
            for name in list(invalid):
                asset.invalid_names.append(name)
                asset.identities[name] = self._safe_identity(get_info, name)
                _capture_group(asset, name)
                # 必须拷贝一份：首次重建会改写 ref.var_name，快照要保留原名
                asset.invalid_refs[name] = copy.copy(invalid[name])
            plots.append(asset)
        if not plots:
            return
        self._reload_identity_snapshot = _ReloadIdentitySnapshot(
            version=self.mw.load_state.data_version,
            loader_type="mdf",
            plots=plots,
        )
        logger.info(
            "[R4] 身份快照已采集: version=%d, plot=%d, 曲线=%d, "
            "group_ref=%d, group_fp=%d",
            self._reload_identity_snapshot.version,
            len(plots),
            sum(len(asset.names) for asset in plots),
            sum(len(asset.group_refs) for asset in plots),
            sum(len(asset.group_fingerprints) for asset in plots),
        )

    @staticmethod
    def _invalid_ref_from_state(name: str, state: dict):
        return CurveStyle.from_reload_dict(state).to_invalid_ref(name)

    def _prepare_reload_identity_remap(self) -> None:
        """R4 首次重建：按级联推荐改写 widget 键，再交给 replots 重建。

        必须在 ``mw.loader`` 已是新 loader、``replots_after_loading`` 之前
        调用。只改 ``curves`` / ``invalid_curves`` 的键与样式快照，真正建
        曲线仍由 replots 完成，避免出现第二套重建逻辑。
        """
        snapshot = getattr(self, "_reload_identity_snapshot", None)
        if snapshot is None:
            return
        if (
            not IDENTITY_RELOAD_REMAP_ENABLED
            or snapshot.version != self.mw.load_state.data_version
        ):
            self._clear_identity_snapshot(snapshot.version)
            return
        new_loader = getattr(self.mw, "loader", None)
        # 0 行数据没有可重建对象：不进入首次改写，保持与改造前一致的早退路径，
        # 避免 curves / 数据表 / 暂存区被改到一半（评审 P2）。
        if getattr(new_loader, "datalength", 0) == 0:
            self._clear_identity_snapshot(snapshot.version)
            return
        new_type = getattr(new_loader, "LOADER_TYPE", "")
        if new_type != snapshot.loader_type or new_loader is None:
            # 跨 kind（MDF→CSV / Excel / BLF）不做 remap（需求 §7）。
            self._clear_identity_snapshot(snapshot.version)
            return
        get_info = getattr(new_loader, "get_channel_info", None)
        if not callable(get_info) or getattr(new_loader, "var_names", None) is None:
            self._clear_identity_snapshot(snapshot.version)
            return

        from src.core.curve_proposal import (
            STATUS_CONFLICT,
            STATUS_DEMOTED,
            STATUS_REMAPPED,
            ProposalContext,
            propose_reload_identities,
        )

        entries = []
        rows: list[tuple[int, str, bool]] = []

        def _group_context(asset: _ReloadPlotAsset, name: str):
            """旧名 → (group_ref, group_fp)。

            ``group_fp`` 统一 ``or None``：空 dict 会绕过 memo 并禁用 R3。
            identity 为 None 时 L0 直接 return，group_fp 无消费者且会禁用
            R3，因此不传。
            """
            ref = asset.group_refs.get(name, "")
            group_fp = asset.group_fingerprints.get(ref) or None
            if asset.identities.get(name) is None:
                ref, group_fp = "", None
            return ref, group_fp

        for index, asset in enumerate(snapshot.plots):
            if not _qt_alive(asset.widget):
                continue
            siblings = list(asset.names) + list(asset.invalid_names)
            blocked = frozenset(asset.invalid_names)
            for name in asset.names:
                group_ref, group_fp = _group_context(asset, name)
                entries.append(
                    (
                        name,
                        asset.identities.get(name),
                        blocked,
                        ProposalContext(
                            page_index=asset.page_index,
                            cell_index=asset.cell_index,
                            plot_ref=asset.widget,
                            group_ref=group_ref,
                            group_fp=group_fp,
                            siblings=siblings,
                        ),
                    )
                )
                rows.append((index, name, False))
            for name in asset.invalid_names:
                group_ref, group_fp = _group_context(asset, name)
                # 占位自身不能作为 blocked，否则 exact 会被误判为冲突；
                # 名字占用由 resolver.reserve 统一处理。
                entries.append(
                    (
                        name,
                        asset.identities.get(name),
                        frozenset(),
                        ProposalContext(
                            page_index=asset.page_index,
                            cell_index=asset.cell_index,
                            plot_ref=asset.widget,
                            group_ref=group_ref,
                            group_fp=group_fp,
                            siblings=siblings,
                        ),
                    )
                )
                rows.append((index, name, True))
        if not entries:
            self._clear_identity_snapshot(snapshot.version)
            return
        proposals = propose_reload_identities(entries, new_loader)
        if not proposals:
            self._clear_identity_snapshot(snapshot.version)
            return

        snapshot.proposals = proposals
        snapshot.rows = rows
        per_plot: dict[int, list[tuple[str, bool, object]]] = {}
        for (plot_index, name, is_invalid), proposal in zip(rows, proposals):
            per_plot.setdefault(plot_index, []).append(
                (name, is_invalid, proposal)
            )

        global_delta: dict[str, str] = {}
        for plot_index, items in per_plot.items():
            asset = snapshot.plots[plot_index]
            targets: dict[str, str] = {}
            for name, is_invalid, proposal in items:
                if proposal.status == STATUS_REMAPPED and proposal.target:
                    target = proposal.target
                elif not is_invalid and proposal.status in (
                    STATUS_DEMOTED,
                    STATUS_CONFLICT,
                ):
                    # 降占位 / 撞名：fail-closed，保持占位等待 R8 确认
                    target = ""
                else:
                    target = name
                targets[name] = target
                if target and target != name:
                    global_delta.setdefault(name, target)
            self._apply_first_pass_mapping(asset, targets)
            asset.targets = targets
        snapshot.first_pass_global = global_delta
        snapshot.pending = any(
            proposal.status != "exact" for proposal in proposals
        )
        logger.info(
            "[R4] 首次重映射: version=%d, 提案=%d, 待确认=%s, 改名=%d",
            snapshot.version, len(proposals), snapshot.pending,
            len(global_delta),
        )

    def _apply_first_pass_mapping(
        self, asset: _ReloadPlotAsset, targets: dict[str, str]
    ) -> None:
        """按推荐映射改写单个子图的 curves / invalid_curves 键。"""
        widget = asset.widget
        curves = getattr(widget, "curves", None) or {}
        new_curves: dict = {}
        new_invalid: dict = {}
        no_revive: set[str] = set()
        for name in asset.names:
            ci = curves.get(name)
            if ci is None:
                continue
            target = targets.get(name, name)
            if target and target not in new_curves:
                if target != name:
                    try:
                        ci.var_name = target
                    except Exception:
                        logger.debug(
                            "改写 CurveInfo.var_name 失败: %s", name, exc_info=True
                        )
                new_curves[target] = ci
                continue
            if target and target in new_curves:
                logger.warning(
                    "[R4] 两条旧名撞同一新名，后到者降占位: %s -> %s",
                    name, target,
                )
            new_invalid.setdefault(
                name,
                self._invalid_ref_from_state(
                    name, asset.curve_state.get(name) or {}
                ),
            )
            no_revive.add(name)
        for name in asset.invalid_names:
            ref = asset.invalid_refs.get(name)
            if ref is None:
                continue
            target = targets.get(name, name) or name
            if target in new_curves:
                # 曲线优先；占位不得与曲线同名（InvalidCurveRef 不变量）
                continue
            if target not in new_invalid:
                copy_ref = copy.copy(ref)
                copy_ref.var_name = target
                new_invalid[target] = copy_ref
        widget.curves = new_curves
        widget.invalid_curves = new_invalid
        asset.no_revive = no_revive

    def _reload_no_revive_map(self) -> dict[int, set[str]] | None:
        snapshot = getattr(self, "_reload_identity_snapshot", None)
        if snapshot is None:
            return None
        mapping = {
            id(asset.widget): asset.no_revive
            for asset in snapshot.plots
            if asset.no_revive
        }
        return mapping or None

    def _apply_reload_bypass_remap(self) -> None:
        """把首次重映射同步到数据表快照与曲线暂存区（§7 旁路同步）。"""
        snapshot = getattr(self, "_reload_identity_snapshot", None)
        if snapshot is None or not snapshot.first_pass_global:
            return
        self._remap_bypass(snapshot.first_pass_global, live_columns=False)

    def _remap_bypass(self, mapping: dict[str, str], *, live_columns: bool) -> None:
        if not mapping:
            return
        from src.ui.table_dialog import DataTableDialog

        dialog = DataTableDialog._instance
        if dialog is not None:
            method = getattr(
                dialog,
                "remap_columns" if live_columns else "remap_variables",
                None,
            )
            if callable(method):
                try:
                    method(mapping)
                except Exception:
                    logger.debug("数据表身份 remap 失败", exc_info=True)
        shelf_getter = getattr(self.mw, "curve_shelf_if_open", None)
        shelf = shelf_getter() if callable(shelf_getter) else None
        if shelf is not None:
            method = getattr(shelf, "remap_variables", None)
            if callable(method):
                try:
                    method(mapping)
                except Exception:
                    logger.debug("曲线暂存区身份 remap 失败", exc_info=True)
            if live_columns:
                try:
                    shelf.revalidate_against_loader(self.mw.loader)
                except Exception:
                    logger.debug("曲线暂存区 revalidate 失败", exc_info=True)

    def _run_identity_dialog(
        self,
        proposals,
        loader,
        *,
        subtitle: str,
        template_name: str = "",
        low_match_ratio: float | None = None,
    ) -> tuple[bool, dict[int, str] | None]:
        """统一 R8 弹窗入口：确认返回用户映射，取消返回 None。"""
        from src.ui.dialogs.identity_confirm_dialog import (
            IdentityConfirmDialog,
        )

        dialog = IdentityConfirmDialog(
            proposals,
            template_name=template_name,
            loader=loader,
            subtitle=subtitle,
            low_match_ratio=low_match_ratio,
            parent=self.mw,
        )
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            assignments = dialog.assignments() if accepted else None
        finally:
            dialog.deleteLater()
        return accepted, assignments

    def _maybe_confirm_reload_identities(self) -> None:
        """R8 换数据入口：存在不一致才弹窗；取消按 §11.2 降占位。"""
        snapshot = getattr(self, "_reload_identity_snapshot", None)
        if snapshot is None:
            return
        mw = self._live_mw()
        if (
            mw is None
            or mw.load_state.is_being_destroyed
            or snapshot.version != mw.load_state.data_version
        ):
            self._clear_identity_snapshot(snapshot.version)
            return
        proposals = list(snapshot.proposals)
        if not snapshot.pending or not any(
            proposal.status != "exact" for proposal in proposals
        ):
            self._clear_identity_snapshot(snapshot.version)
            return
        loader = getattr(mw, "loader", None)
        if loader is None:
            self._clear_identity_snapshot(snapshot.version)
            return

        subtitle = (
            f"当前数据：{len(getattr(loader, 'var_names', []) or [])} 个变量 · "
            f"待确认 {len(proposals)} 条曲线"
        )
        accepted, assignments = self._run_identity_dialog(
            proposals, loader, subtitle=subtitle
        )
        if self._window_going_away():
            self._clear_identity_snapshot(snapshot.version)
            return
        if accepted and assignments is not None:
            final = assignments
        else:
            # 取消 = 撤销本次重映射：不一致项降占位，恒等项保留（§11.2）
            final = {
                index: (
                    ""
                    if proposal.status != "exact"
                    else (proposal.target or proposal.template_name)
                )
                for index, proposal in enumerate(proposals)
            }
            demoted = sum(
                1 for proposal in proposals if proposal.status != "exact"
            )
            if demoted:
                message = getattr(mw, "_show_status_message", None)
                if callable(message):
                    message(f"已取消重映射，{demoted} 条不一致曲线降为占位")
        try:
            self._apply_reload_identity_choice(snapshot, final)
        except Exception:
            logger.exception("[R4] 按 R8 结果重建曲线失败")
        finally:
            self._clear_identity_snapshot(snapshot.version)

    def _apply_reload_identity_choice(
        self, snapshot: _ReloadIdentitySnapshot, assignments: dict[int, str]
    ) -> None:
        """按用户映射 / 取消策略执行 R8 二次重建（复用 replots）。"""
        mw = self._live_mw()
        if mw is None:
            return
        row_by_key = {
            (plot_index, name, is_invalid): row
            for row, (plot_index, name, is_invalid) in enumerate(snapshot.rows)
        }
        override: dict[int, tuple[dict, dict]] = {}
        no_revive: dict[int, set[str]] = {}
        delta: dict[str, str] = {}
        demoted = 0
        for plot_index, asset in enumerate(snapshot.plots):
            widget = asset.widget
            if not _qt_alive(widget):
                continue
            saved_state: dict = {}
            invalid_state: dict = {}
            blocked: set[str] = set()
            for name in asset.names:
                row = row_by_key.get((plot_index, name, False))
                raw = assignments.get(row, "") if row is not None else ""
                target = str(raw or "")
                style = dict(asset.curve_state.get(name) or {})
                if target and target in saved_state:
                    logger.warning(
                        "[R4] 用户映射撞名，后到者降占位: %s -> %s",
                        name, target,
                    )
                    target = ""
                if target:
                    saved_state[target] = style
                else:
                    invalid_state.setdefault(
                        name, self._invalid_ref_from_state(name, style)
                    )
                    blocked.add(name)
                    demoted += 1
                first = asset.targets.get(name) or name
                final = target or name
                if first and first != final:
                    delta.setdefault(first, final)
            for name in asset.invalid_names:
                row = row_by_key.get((plot_index, name, True))
                raw = assignments.get(row, name) if row is not None else name
                target = str(raw or "") or name
                ref = asset.invalid_refs.get(name)
                if ref is None:
                    continue
                if target not in saved_state and target not in invalid_state:
                    copy_ref = copy.copy(ref)
                    copy_ref.var_name = target
                    invalid_state[target] = copy_ref
                if not str(raw or ""):
                    # 占位选择（含取消语义）：即使新数据里同名有效也不复活
                    blocked.add(target)
                    demoted += 1
                first = asset.targets.get(name) or name
                if first and first != target:
                    delta.setdefault(first, target)
            widget.curves = {}
            widget.invalid_curves = invalid_state
            override[id(widget)] = (saved_state, invalid_state)
            no_revive[id(widget)] = blocked

        if override:
            mw.cursor_sync_manager.replots_after_loading(
                skip_pin_reset=True,
                asset_override=override,
                no_revive=no_revive,
            )
        self._remap_bypass(delta, live_columns=True)
        if demoted:
            message = getattr(mw, "_show_status_message", None)
            if callable(message):
                message(f"已按确认结果重建曲线，{demoted} 条保留为占位")

    def _restore_cursor_state_after_reload(self):
        """延迟恢复 cursor 状态（在 UI 稳定后调用）"""
        if self.mw.load_state.is_being_destroyed:
            self._clear_identity_snapshot()
            self._force_unlock_all()
            return

        saved_cursor_mode = self.mw.load_state.saved_cursor_mode
        saved_pinned_x_values = self.mw.load_state.saved_pinned_x_values

        is_free_cursor = (
            not saved_cursor_mode
            or saved_cursor_mode == "1 free cursor"
            or not saved_pinned_x_values
        )

        try:
            # v5.11: 先将 vline/vline2 重新添加到 scene，再做状态恢复。
            # _begin_data_reload 中将它们从 scene 移除了，此处必须配对恢复。
            # 对 free cursor 也必须恢复——free cursor 也有 vline（只是不可见）。
            # 重新挂回 scene 属于拆卸链的配对动作，所有页都要做（§5.5 末注）。
            for container in self._iter_all_containers():
                widget = getattr(container, "plot_widget", None)
                if widget:
                    self._reattach_vlines_to_scene(widget)

            # v5.x 修复：无条件重连 vline 信号（必须在 free cursor 判断之前）。
            # _begin_data_reload 断开了信号，但原实现把重连放在 is_free_cursor return 之后，
            # 导致 reload 前 free cursor 时信号永远不会被重连，后续开启 anchored cursor
            # 拖动 vline 不会触发 on_vline_position_changed，跨 plot link 失效。
            for container in self._iter_all_containers():
                widget = getattr(container, "plot_widget", None)
                if widget:
                    self._reconnect_vline_signals(widget)

            if is_free_cursor:
                # 防抖：阻止 reload 过渡期内的中间 cursor label 更新，
                # 只在 _post_reload_ui_refresh 中渲染一次
                for container in self._iter_all_containers():
                    widget = getattr(container, "plot_widget", None)
                    if widget and hasattr(widget, "_last_cursor_update_time"):
                        widget._last_cursor_update_time = time.time()
                    if not self._container_scene_allowed(container):
                        # 隐藏页 vline 已重新挂回 scene，但可见性/标签状态不在此刻写
                        self._mark_container_page_dirty(container)
                return

            # v5.x 修复问题 A：钳制 pinned 值到新数据范围。
            # reload 后新数据范围可能变小，旧 pinned 值可能超出范围；setPos 虽会按
            # maxRange 钳制，但各图钳完就是各图的值，先在这里统一钳一次才能让
            # MainWindow 与各 widget 的 pinned_x_values 保持同一个基准。
            # 此处统一钳制，后续代码自动使用钳制后的值。
            saved_pinned_x_values = self._clamp_pinned_to_global_range(saved_pinned_x_values)

            self.mw.cursor_mode = saved_cursor_mode
            self.mw.pinned_x_values = list(saved_pinned_x_values)

            widgets_list = []
            for container in self._iter_all_containers():
                widget = getattr(container, "plot_widget", None)
                if widget:
                    widgets_list.append((container, widget))

            for container, widget in widgets_list:
                scene = self._container_scene_allowed(container)
                widget.is_cursor_pinned = True
                widget.pinned_x_values = list(saved_pinned_x_values)
                if saved_pinned_x_values:
                    widget.pinned_x_value = saved_pinned_x_values[0]
                    widget.pinned_index_value = unproject_x(
                        saved_pinned_x_values[0], widget.factor, widget.offset
                    )
                # 与 pinned_x_values 保持等长（factor == 0 或非法值补 None）
                widget.pinned_index_values = [
                    unproject_x(x_val, widget.factor, widget.offset)
                    for x_val in saved_pinned_x_values
                ]

                if not scene:
                    # 隐藏页：Python 状态已就绪，vline 位置/可见性/tag 留给激活补建
                    if hasattr(widget.view_box, "is_cursor_pinned"):
                        widget.view_box.is_cursor_pinned = True
                    if hasattr(widget, "_last_cursor_update_time"):
                        widget._last_cursor_update_time = time.time()
                    self._mark_container_page_dirty(container)
                    continue

                # v5.11: vline 已重新添加到 scene，现在可以安全操作
                if hasattr(widget, "vline"):
                    try:
                        vline = widget.vline
                        if vline is not None:
                            if saved_pinned_x_values:
                                with QSignalBlocker(vline):
                                    vline.setPos(saved_pinned_x_values[0])
                            vline.setMovable(True)
                    except RuntimeError:
                        logger.debug("vline C++ 对象已销毁，跳过恢复")

                if hasattr(widget, "vline2"):
                    try:
                        vline2 = widget.vline2
                        if vline2 is not None:
                            if len(saved_pinned_x_values) > 1:
                                with QSignalBlocker(vline2):
                                    vline2.setPos(saved_pinned_x_values[1])
                            vline2.setMovable(True)
                    except RuntimeError:
                        logger.debug("vline2 C++ 对象已销毁，跳过恢复")

                if saved_cursor_mode == "2 anchored cursor":
                    if hasattr(widget, "vline"):
                        try:
                            if widget.vline is not None:
                                widget.vline.setVisible(True)
                        except RuntimeError:
                            logger.debug("vline C++ 对象已销毁，跳过显示")
                    if hasattr(widget, "vline2"):
                        try:
                            if widget.vline2 is not None:
                                widget.vline2.setVisible(True)
                        except RuntimeError:
                            logger.debug("vline2 C++ 对象已销毁，跳过显示")
                elif saved_cursor_mode == "1 anchored cursor":
                    if hasattr(widget, "vline"):
                        try:
                            if widget.vline is not None:
                                widget.vline.setVisible(True)
                        except RuntimeError:
                            logger.debug("vline C++ 对象已销毁，跳过显示")
                    if hasattr(widget, "vline2"):
                        try:
                            if widget.vline2 is not None:
                                widget.vline2.setVisible(False)
                        except RuntimeError:
                            logger.debug("vline2 C++ 对象已销毁，跳过隐藏")

                if hasattr(widget.view_box, "is_cursor_pinned"):
                    widget.view_box.is_cursor_pinned = True

                # 防抖：设置 throttle 时间戳，阻止 reload 过渡期内的中间 cursor label 更新。
                # pin 状态已恢复、vline 可见性已设置，label 渲染留给 _post_reload_ui_refresh 统一处理。
                if hasattr(widget, "_last_cursor_update_time"):
                    widget._last_cursor_update_time = time.time()

            # v5.x: vline 信号重连已上移到 free cursor 判断之前（_reconnect_vline_signals），
            # 此处不再重复连接，避免槽被多次调用。

        except Exception:
            logger.debug("恢复 pin 状态失败", exc_info=True)
        finally:
            # v5.0 修复：不在此处清除锁！
            # 锁的清除延迟到 _post_reload_ui_refresh() 中执行，
            # 在 setUpdatesEnabled(True) 和场景刷新完成后再清除，
            # 消除锁清除与 setUpdatesEnabled 之间约 50ms 的危险窗口。
            # 在此期间 paintEvent 由 _is_loading_new_data 和 _is_updating_data 双锁拦截。
            self._post_reload_pending_version = self.mw.load_state.data_version
            # 窗口销毁即取消（定时器 parent 归 mw），语义等价于三参重载的 context
            # 保活；同时避开三参重载在打包形态下抛 TypeError 的老问题
            self._schedule_delayed(50, self._post_reload_ui_refresh)

    def _stop_safety_timer(self):
        """停掉兜底解锁定时器（可重复调用）。

        清理期窗口的 C++ 对象可能已随窗口销毁、只剩 Python 包装器，此时
        ``stop()`` 会抛 RuntimeError；它若发生在异常处理器内部就会逃逸出槽
        函数，被 PySide6 交给 sys.excepthook（pytest-qt 记为 teardown error）。
        """
        timer = getattr(self, "_safety_timer", None)
        if timer is None:
            return
        self._safety_timer = None
        try:
            timer.stop()
        except RuntimeError:
            logger.debug("_stop_safety_timer: QTimer 的 C++ 对象已销毁", exc_info=True)

    def _window_going_away(self) -> bool:
        """窗口是否已进入销毁流程（closeEvent 置位）或已断链。

        不能直接碰 ``self.mw``：它是弱引用 property，断链时自己就会抛
        ``RuntimeError("MainWindow has been garbage collected")``。
        """
        mw = self._live_mw()
        return mw is None or bool(mw.load_state.is_being_destroyed)

    def _safety_force_unlock(self):
        """版本感知的安全解锁：仅当版本匹配时才执行解锁，防止跨 reload 污染"""
        current_version = self.mw.load_state.data_version
        safety_version = getattr(self, "_safety_unlock_version", -1)
        if safety_version != current_version:
            return
        self._force_unlock_all()

    def _force_unlock_all(self):
        """紧急解锁：确保所有退出路径都不会留下死锁。

        兜底解锁**不得销毁曲线**：本函数是 3 秒定时器投递的最后手段，触发时
        往往只是收尾调度没跑成（历史上正是打包形态下三参 singleShot 抛
        TypeError 那条链），曲线本身是好的。旧实现调 ``_safe_clear_plot_items``
        把全部曲线清掉，用户看到的是「重载完 3 秒后曲线全消失」，而
        ``curves`` 字典与 cursor 读数还在 —— 状态与画面彻底对不上。
        这里改为只重建真正失效的曲线（``_refresh_curve_paint_path``）。
        """
        if self._live_mw() is None:
            # 窗口正在销毁 → 原地收口，不去清曲线也不去解双锁：本函数由 3 s 兜底
            # 定时器投递，落地时控件往往已经没了，摸下去只会在半途抛 RuntimeError，
            # 把「解锁」这一语义切成做了一半（历史上正是「过一会儿曲线全消失」那类
            # 事故的放大器）。窗口都没了，也就不需要这把锁了。
            logger.info("紧急解锁已跳过：主窗口正在销毁")
            return
        logger.warning(
            "紧急解锁触发：强制解锁 + 修复失效曲线 "
            "(data_version=%d, safety_unlock_version=%d)",
            self.mw.load_state.data_version,
            getattr(self, "_safety_unlock_version", -1),
        )
        # v5.12: 紧急解锁时也要释放 reload 互斥锁
        self._reload_in_progress = False
        self.mw.reload_btn.setEnabled(True)
        self.mw.load_state.is_loading_new_data = False
        self._safety_unlock_version = -1
        self._stop_safety_timer()
        for container in self._iter_all_containers():
            widget = getattr(container, "plot_widget", None)
            if widget:
                if not _qt_alive(widget):
                    continue
                # v5.11: 紧急解锁时也要把 vline 加回 scene，否则后续 paint 不会绘制光标
                self._reattach_vlines_to_scene(widget)
                widget._is_updating_data = False
                widget._cached_data_version = self.mw.load_state.data_version
                widget.setUpdatesEnabled(True)
                # 只重建失效曲线，正常曲线原样保留
                try:
                    self._refresh_curve_paint_path(widget)
                    self._refresh_selection_after_rebuild(widget)
                except Exception:
                    logger.debug(
                        "_refresh_curve_paint_path 失败（紧急解锁期间）", exc_info=True
                    )
                # 紧急解锁后触发一次完整刷新，防止 paintEvent 跳过导致白屏；
                # 隐藏页不做 cursor 场景写入，留给切页 restore_scene
                if hasattr(widget, "_queue_ui_refresh"):
                    widget._queue_ui_refresh(
                        immediate=True,
                        cursor=self._widget_scene_allowed(widget),
                    )

    def _post_reload_ui_refresh(self):
        """重载完成后的 UI 刷新：分步清除锁，确保场景一致后再放行 paintEvent。

        清除顺序：
        1. _is_updating_data → False（允许回调执行）
        2. setUpdatesEnabled(True)（恢复 Qt 更新）
        3. _is_loading_new_data → False（放行 paintEvent）
        4. _refresh_curve_paint_path（v5.8 safety net：检测失效曲线并重建）
        5. widget.viewport().update()（显式触发 viewport 重绘）
        6. 单一延迟回调（把 cursor 更新推到下一个事件循环迭代，
           合并 13 个 per-widget 回调为 1 个，避免 BSP 树交叉修改）
        """
        if self._window_going_away():
            # widget 的 C++ 对象可能已删（Python 包装器还在，照属性名取值不报错、
            # 真摸控件才炸）：只停掉兜底定时器——留着它 3 秒后还会去摸已删的
            # reload_btn
            self._stop_safety_timer()
            return

        pending_version = getattr(self, "_post_reload_pending_version", -1)
        if pending_version != self.mw.load_state.data_version:
            logger.debug(
                "_post_reload_ui_refresh 跳过：版本不匹配 pending=%d current=%d",
                pending_version, self.mw.load_state.data_version,
            )
            return
        try:
            widgets_to_refresh = []
            for container in self._iter_all_containers():
                widget = getattr(container, "plot_widget", None)
                if not widget:
                    continue
                if not _qt_alive(widget):
                    # 窗口正在销毁时子控件先没。必须在这里就跳过：后面任何一次
                    # RuntimeError 都会把 _is_loading_new_data 的复位挤进 except，
                    # 而 except 里若再抛，锁就永久残留 —— 下一次点「导入」会被
                    # 入口守卫直接吃掉（表现是按钮点不动）。
                    continue
                widget._is_updating_data = False
                widget._cached_data_version = self.mw.load_state.data_version
                widget.setUpdatesEnabled(True)
                if hasattr(widget, "_queue_ui_refresh"):
                    widgets_to_refresh.append(widget)

            self.mw.load_state.is_loading_new_data = False
            self._safety_unlock_version = -1
            self._stop_safety_timer()

            # v5.12: reload 流程完全结束，恢复 reload 按钮
            self.mw.reload_btn.setEnabled(True)

            # v5.8 safety net：检测并重建失效曲线
            for widget in widgets_to_refresh:
                try:
                    self._refresh_curve_paint_path(widget)
                    self._refresh_selection_after_rebuild(widget)
                except Exception:
                    logger.debug("_refresh_curve_paint_path 失败", exc_info=True)

            # v5.3 修复问题 1：用 viewport().update() 可靠触发 QGraphicsView 重绘
            for widget in widgets_to_refresh:
                widget.viewport().update()

            # v5.3 修复问题 2：合并 13 个 per-widget 延迟回调为 1 个统一回调
            # 场景分级：隐藏页只解锁/重建数据层，cursor 标签留到切页 restore_scene
            scene_widgets = [
                widget for widget in widgets_to_refresh
                if self._widget_scene_allowed(widget)
            ]
            current_version = self.mw.load_state.data_version
            self._schedule_delayed(
                0,
                lambda: self._deferred_cursor_refresh_all(scene_widgets, current_version)
            )
        except Exception:
            logger.debug("_post_reload_ui_refresh 执行失败", exc_info=True)
            # 兜底收尾本身也不得再抛：这里每步都用 safe_qt_op / 存活判断包一层，
            # 否则第二次异常会把后面的复位一起带走（锁残留 = 界面永久卡住）。
            timer = getattr(self, "_safety_timer", None)
            if timer is not None:
                safe_qt_op(timer.stop)
            self._safety_timer = None
            self._safety_unlock_version = -1
            mw = self._live_mw()
            if mw is None:
                return
            mw.load_state.is_loading_new_data = False
            # v5.12: 异常路径也要恢复 reload 按钮
            safe_qt_op(mw.reload_btn.setEnabled, True)

        # D4（review m3/第二轮）：reload 成功收尾才解锁+播报。失败链也经
        # _end_data_reload 到达此处（同步 finally/异步 _on_load_error/applied=False），
        # 故不能用"到达即解锁"：只消费 _post_load_actions 在成功分支记下的
        # 归属版本；版本单调递增，失败/初载/残留标记永远匹配不上
        if getattr(self, "_x_lock_reload_success_version", -1) == pending_version:
            self._x_lock_reload_success_version = -1
            unlock = getattr(self.mw, "set_x_axis_locked", None)
            if unlock is not None:
                unlock(False, reason="数据已重载")

    def _refresh_curve_paint_path(self, widget):
        """v5.8 safety net：检测失效曲线并重建。

        失效通常由 _force_unlock_all 误触发 _safe_clear_plot_items 导致，
        表现为 PlotDataItem 从 scene 移除（scene=None）或 _dataset 被清空。
        v5.8 已通过取消过期 safety timer 根治此问题，本方法作为兜底防御。
        """
        if not hasattr(widget, "plot_item") or widget.plot_item is None:
            return

        curves_to_check = []
        try:
            if hasattr(widget, "curves") and widget.curves:
                for var_name, ci in widget.curves.items():
                    if ci.curve is not None:
                        curves_to_check.append((var_name, ci.curve))
        except (RuntimeError, AttributeError):
            return

        for var_name, curve in curves_to_check:
            safe_qt_op(lambda: self._safe_check_and_rebuild_curve(widget, var_name, curve))

    @staticmethod
    def _refresh_selection_after_rebuild(widget):
        """曲线重建后补刷「选中加粗」投影（静默，不播报）。

        为什么必须单独补一次：reload 期间 ``_is_updating_data`` /
        ``_is_loading_new_data`` 双锁会让图例重放里的加粗投影早退；锁清了
        之后，收尾唯一的样式刷新走 ``update_plot_style``，而它受
        ``_is_interacting`` 门控 —— 用户刚点过曲线就 reload 时该标志尚未
        落定，这一次刷新被整个跳过，重建出的曲线停在基础 pen
        （``_cached_pen_key is None``）。此后若视图范围不再变化，就没有
        任何路径会重刷样式，选中曲线**永久不加粗**（实测：负载下 6 次
        reload 有 2 次命中，持续 pump 1.2 s 不收敛）。

        ``refresh_selection_emphasis`` 不查 ``_is_interacting``（选择是
        离散动作，见其 docstring），正好补上这个缺口；它自带存活/中间态
        守卫，且只写 pen/symbol/Z，不 emit curves_changed、不播报。
        两条兄弟路径（正常收尾 _post_reload_ui_refresh / 紧急解锁
        _force_unlock_all）都在锁清之后调本函数，口径一致。
        """
        manager = getattr(widget, "_multi_curve_manager", None)
        emphasis = getattr(manager, "refresh_selection_emphasis", None)
        if callable(emphasis):
            emphasis()

    @staticmethod
    def _safe_check_and_rebuild_curve(widget, var_name, curve):
        """检查曲线状态并在失效时尝试重建"""
        curve_scene = curve.scene()
        dataset_none = getattr(curve, "_dataset", None) is None
        if curve_scene is None or dataset_none:
            logger.warning(
                "[v5.8] curve[%s] 检测到失效状态 (scene=%s, dataset=%s)，尝试重建",
                var_name,
                "ok" if curve_scene is not None else "None",
                "None" if dataset_none else "ok",
            )
            try:
                if (
                    hasattr(widget, "_multi_curve_manager")
                    and hasattr(widget, "curves")
                    and var_name in widget.curves
                ):
                    widget._multi_curve_manager._recreate_curve(var_name)
                else:
                    logger.warning(
                        "[v5.8] curve[%s] 重建失败：无法确定重建方式", var_name
                    )
            except Exception:
                logger.warning(
                    "[v5.8] curve[%s] 重建失败", var_name, exc_info=True
                )

    def _deferred_cursor_refresh_all(self, widgets, ver):
        """统一的延迟 cursor 刷新回调（v5.3：替代 per-widget QTimer.singleShot）

        串行遍历所有 widget 执行 cursor 更新，避免 13 个并发回调交叉修改 BSP 树。
        每个 widget 更新前后设置/清除 _is_cursor_modifying_scene 护栏，
        阻止异步 paint 事件访问 BSP 中间态。
        """
        if self._window_going_away():
            return
        if self.mw.load_state.data_version != ver:
            return
        if self.mw.load_state.is_loading_new_data:
            return
        if getattr(self, "_post_reload_cursor_refreshing", False):
            return

        self._post_reload_cursor_refreshing = True
        try:
            for w in widgets:
                if self.mw.load_state.data_version != ver:
                    return
                if hasattr(w, "_last_cursor_update_time"):
                    w._last_cursor_update_time = 0
                # paint 护栏：阻止 paint event 在场景修改期间访问 BSP 中间态
                w._is_cursor_modifying_scene = True
                try:
                    w._queue_ui_refresh(immediate=True)
                finally:
                    w._is_cursor_modifying_scene = False
        except Exception:
            logger.debug("_deferred_cursor_refresh_all 执行失败", exc_info=True)
        finally:
            self._post_reload_cursor_refreshing = False

    def _live_mw(self):
        """返回 Python 引用与 C++ 对象**两侧**都还存活的 MainWindow，否则 ``None``。

        收尾 / 延迟回调专用的存活判据：``self.mw`` 这个弱引用只探得到 Python 侧被
        回收，而 ``close() → deleteLater()`` 之后包装器往往还活着、Python 属性照读
        不误 —— 拿它当守卫会继续往下走并在第一个控件调用上抛 ``RuntimeError``
        （子控件比窗口先没）。
        """
        try:
            mw = self.mw
        except RuntimeError:  # 弱引用已失效
            return None
        return mw if _qt_alive(mw) else None

    def _iter_all_containers(self):
        """遍历所有页的绘图容器；旧式替身/构造期退化为当前页 ``plot_widgets``。

        解锁、释放旧数据这类「数据层 / 全局」路径必须跨页（设计文档 §7.2
        #10/#11），不能只用垫片返回的当前页列表。
        """
        iter_all = getattr(self.mw, "iter_all_plot_widgets", None)
        if callable(iter_all):
            try:
                return list(iter_all())
            except Exception:
                logger.debug("遍历全部页绘图容器失败，回退当前页", exc_info=True)
        return list(getattr(self.mw, "plot_widgets", []))

    def _container_scene_allowed(self, container) -> bool:
        """reload 场景分级：只有当前页允许重建 cursor/region 场景 item。"""
        widget = getattr(container, "plot_widget", None)
        return self._widget_scene_allowed(widget)

    def _widget_scene_allowed(self, widget) -> bool:
        current = getattr(self.mw, "current_page", None)
        if current is None:
            return True
        page = getattr(widget, "page", None)
        return page is None or page is current

    @staticmethod
    def _mark_container_page_dirty(container) -> None:
        widget = getattr(container, "plot_widget", None)
        page = getattr(widget, "page", None)
        if page is not None:
            page.mark_dirty_for_activation()

    def load_csv_file(self, file_path: str):
        # 入口唯一规范化点：文件对话框、拖拽（Qt 会把 UNC 产出成 "//host/share"）、
        # 命令行位置参数、重新加载全部经这里，之后下游看到的都是当前平台的
        # 绝对写法（幂等，不抛异常）。
        file_path = normalize_input_path(file_path)
        logger.info("开始加载文件: %s", file_path)

        if self.mw.load_state.is_loading_new_data:
            self.mw.load_btn.setEnabled(True)
            # P1-10（第 5 轮）：F 回环重开走本入口，任何早退都必须收口残留
            # 标志/暂存 loader（_restart_blf_import docstring 自述的契约）
            self._give_up_blf_restart()
            return

        if not self._validate_file_path(file_path):
            self.mw.load_btn.setEnabled(True)
            self._give_up_blf_restart()
            return

        if not self._check_file_size(file_path):
            self.mw.load_btn.setEnabled(True)
            self._give_up_blf_restart()
            return

        try:
            self._load_file(file_path)
        except MemoryError as e:
            self._report_load_failure("内存不足", "文件太大，内存不足。请尝试加载较小的文件。")
            # 内存不足是唯一允许连带释放旧数据的失败：不腾出内存连重试都做不了
            self._abort_load_after_failure(e, "内存不足退出", release_old=True)
            self._give_up_blf_restart()
        except Exception as e:
            self._report_load_failure("加载错误", f"加载文件时发生错误: {str(e)}")
            self._abort_load_after_failure(e, "加载失败退出")
            # P1-10（第 5 轮）：异常出口同属 F 回环出口，标志/暂存桶同口径收口
            self._give_up_blf_restart()
        finally:
            mw = self._live_mw()
            if mw is not None:
                mw.raise_()
                mw.activateWindow()

    def _report_load_failure(self, title: str, text: str) -> None:
        """失败弹窗：窗口正在销毁时静默跳过（此时弹窗只会阻塞退出流程）。"""
        mw = self._live_mw()
        if mw is None:
            logger.info("加载失败弹窗已跳过（主窗口正在销毁）: %s", text)
            return
        QMessageBox.critical(mw, title, text)

    def _abort_load_after_failure(
        self, exc: BaseException, stage: str, *, release_old: bool = False
    ) -> None:
        """加载失败出口的收口：记日志 + 放平 UI 状态，**默认保留**旧数据。

        旧实现在这里无条件调 ``_release_old_data()``，而后者的 docstring 明确写着
        「仅在新 loader 成功后调用」。后果是：用户正看着一屏曲线，去打开另一个
        文件失败（检测阶段文件变得不可读、BLF 起线程失败等），原有数据和曲线被
        一起清掉，而且没有任何撤销入口。

        ``release_old=True`` 只留给内存不足这种「不腾出内存就没法重试」的场景。
        """
        logger.warning("%s: %s", stage, exc)
        if release_old:
            try:
                self._release_old_data()
            except Exception:
                logger.debug("%s 清理旧数据失败", stage, exc_info=True)
        # 失败可能发生在 _begin_data_reload() 之后（锁已置位），这里补一次解锁；
        # 没上过锁时 _end_data_reload 自己会早退
        try:
            self._end_data_reload()
        except Exception:
            logger.debug("%s 解锁失败", stage, exc_info=True)
        self._finish_load_failure()

    def _finish_load_failure(
        self, hint: str = "加载失败", is_reload: bool = False
    ) -> None:
        """把加载期抬起的 UI 状态一次放平：忙等光标 / 秒表 / 分析按钮 / reload 锁。

        与后台线程的 ``_on_load_error``、BLF 的 ``_on_blf_error`` 同口径。分析类
        按钮按「当前是否还有有效数据」恢复，而不是无条件置真 —— 失败前若本来
        就没有数据，把它们点亮等于让用户去点必然再报错的入口。
        """
        # R4（§7）：失败路径不得把快照跨加载残留
        self._clear_identity_snapshot()
        mw = self._live_mw()
        if mw is None:
            return
        # 本函数是在异常处理器里跑的：自己再抛一次就会把原始错误顶掉，并把
        # 「恢复」切成做了一半（本仓反复修过这一类，见 _stop_safety_timer 的
        # 注释）。所以每一步各自兜住，谁失败都不影响后面的步骤。
        end_feedback = getattr(mw, "end_load_feedback", None)
        if callable(end_feedback):
            safe_qt_op(end_feedback, hint, level="error")
        try:
            has_data = self._has_valid_data
        except Exception:
            has_data = False
        try:
            self.set_button_status(has_data)
        except Exception:
            logger.debug("恢复分析按钮失败", exc_info=True)
        safe_qt_op(mw.load_btn.setEnabled, True)
        if is_reload or getattr(self, "_reload_in_progress", False):
            self._reload_in_progress = False
            safe_qt_op(mw.reload_btn.setEnabled, True)

    def set_button_status(
        self, status: bool, *, asset_actions: bool | None = None
    ):
        if status is not None:
            # 真实 MainWindow 由统一闸门驱动按钮；轻量测试替身保留原路径。
            set_availability = getattr(self.mw, "set_action_availability", None)
            if callable(set_availability):
                set_availability(status, asset_actions=asset_actions)
                return
            # 零行成功加载时分析动作禁用，但清图/暂存仍须可用。
            asset_actions_enabled = (
                status if asset_actions is None else asset_actions
            )
            self.mw.clear_all_plots_btn.setEnabled(asset_actions_enabled)
            self.mw.auto_range_btn.setEnabled(status)
            self.mw.auto_y_btn.setEnabled(status)
            self.mw.cursor_btn.setEnabled(status)
            self.mw.mark_region_btn.setEnabled(status)
            self.mw.grid_layout_btn.setEnabled(status)
            # 「重排」与「行列」同闸门（替身宿主可能没有这枚按钮）
            arrange_btn = getattr(self.mw, "arrange_btn", None)
            if arrange_btn is not None:
                arrange_btn.setEnabled(status)
            # 暂存区浮窗按钮同走加载闸门（FakeMainWindow 等替身无此按钮）
            shelf_btn = getattr(self.mw, "curve_shelf_btn", None)
            if shelf_btn is not None:
                shelf_btn.setEnabled(asset_actions_enabled)
            # 页签角位胶囊同闸门（D-A7）：这里是**唯一**闸门来源，替身宿主
            # 可能没有 plot_tabs / 胶囊关闭时 set_shelf_enabled 不存在
            set_shelf_enabled = getattr(
                getattr(self.mw, "plot_tabs", None), "set_shelf_enabled", None
            )
            if callable(set_shelf_enabled):
                set_shelf_enabled(asset_actions_enabled)

    def reload_data(self):
        # v5.12: 互斥锁 —— 防止快速连续 reload 导致并发冲突
        if getattr(self, "_reload_in_progress", False):
            logger.debug("Reload 正在进行中，忽略本次请求")
            return

        if self.mw.load_state.is_loading_new_data:
            return

        if not self._has_valid_loader:
            QMessageBox.critical(self.mw, "错误", "没有可重新加载的数据")
            return

        if not hasattr(self.mw.loader, "path") or not self.mw.loader.path:
            QMessageBox.critical(self.mw, "错误", "数据路径无效")
            return

        if not os.path.isfile(self.mw.loader.path):
            QMessageBox.critical(self.mw, "错误", "文件不存在，无法重新加载")
            return

        # 注：撤销栈的清空不在这里做 —— 重载同样可能失败或在选库/选表
        # 弹窗被取消，此时数据并未替换。统一放在 _swap_loader。

        self._reload_in_progress = True
        self.mw.reload_btn.setEnabled(False)

        # 获取缓存的 sheet_name（如果当前 loader 是 ExcelDataLoader）
        cached_sheet_name = None
        if hasattr(self.mw.loader, '_sheet_name'):
            cached_sheet_name = self.mw.loader._sheet_name

        is_async = False
        try:
            logger.info("重新加载数据: %s", self.mw.loader.path)
            # 由 _load_file 显式返回本次是否启动了异步线程，避免误把
            # 此前已取消但仍在退出的陈旧 mw.load_state.thread 当作本次异步重载。
            is_async = bool(
                self._load_file(
                    self.mw.loader.path,
                    is_reload=True,
                    cached_sheet_name=cached_sheet_name,
                )
            )
        except Exception as e:
            # 同步路径异常或 _load_file 内部未启动线程就抛异常
            logger.error("数据重新加载失败: %s", e, exc_info=True)
            QMessageBox.warning(
                self.mw, "加载失败",
                f"重新加载数据时出错：\n{e}"
            )
        finally:
            if not is_async:
                # 同步路径（无论成功或失败）：释放互斥锁，防止重复点击。
                # 按钮恢复延迟到 _post_reload_ui_refresh，与 _is_loading_new_data 同步；
                # 但如果加载失败（_post_reload_ui_refresh 不会被调用），必须在此处恢复按钮。
                self._reload_in_progress = False
                if not self.mw.load_state.is_loading_new_data:
                    # 加载失败路径：_end_data_reload 已清除 _is_loading_new_data，
                    # _post_reload_ui_refresh 不会运行，必须在此恢复按钮
                    self.mw.reload_btn.setEnabled(True)

    def _resolve_file_format(self, file_path: str, file_ext: str, *, is_reload: bool,
                             cached_sheet_name: str | None,
                             fast_loader_cls) -> _ResolvedFileFormat | None:
        """解析本次加载的格式参数：MDF / BLF / Excel / CSV 四路严格互斥。

        返回 None 表示用户取消或解析失败 —— 弹框与 ``load_btn`` 点亮已在本
        方法内完成，调用方直接返回 False。
        """
        if file_ext in (".mf4", ".mdf", ".dat"):
            return _ResolvedFileFormat(
                sep=",", desc_rows=0, has_unit=False, encoding=None,
                sheet_name=None, is_blf=False, is_excel=False,
            )

        if file_ext == ".blf":
            # §5.1：BLF 必须先拿到 CAN 数据库才能导入。拿不到（用户取消）
            # 就回到导入前状态，**不进入空数据态**。
            cfg = self._resolve_can_databases(file_path, is_reload=is_reload)
            if cfg is None:
                self._cancel_pending_reload(is_reload)
                return None
            # 类属性更新时机与下游读取口径保持不变
            self._blf_can_cfg = cfg
            return _ResolvedFileFormat(
                sep=",", desc_rows=0, has_unit=False, encoding=None,
                sheet_name=None, is_blf=True, is_excel=False,
            )

        if file_ext in (".xlsx", ".xlsm"):
            # reload 时复用缓存的 sheet_name，避免重复弹出
            if is_reload and cached_sheet_name:
                sheet_name = cached_sheet_name
            else:
                from src.ui.dialogs.sheet_selector import SheetSelectorDialog
                sheet_name = SheetSelectorDialog.pick_sheet(file_path, self.mw)
                if not sheet_name:
                    self.mw.load_btn.setEnabled(True)
                    return None

            # Excel 不需要分隔符/编码检测，desc_rows=None 触发自动检测
            return _ResolvedFileFormat(
                sep=",", desc_rows=None, has_unit=None, encoding=None,
                sheet_name=sheet_name, is_blf=False, is_excel=True,
            )

        # ---- CSV / 其他：config_dict.json → auto_detect → 最终三值校验 ----
        delimiter_typ = None
        desc_rows = None
        has_unit = None
        encoding = None
        config_used = False
        config_path = self._resolve_config_path("config_dict.json")
        if config_path is not None and os.path.isfile(config_path):
            try:
                config_dict = self.load_dict(config_path)
                ext_dict = config_dict.get(file_ext[1:], {})
                cfg_sep = ext_dict.get("sep")
                cfg_skip = ext_dict.get("skiprows")
                cfg_has_unit = ext_dict.get("has_unit")
                if (
                    cfg_sep is not None
                    and cfg_skip is not None
                    and cfg_has_unit is not None
                ):
                    delimiter_typ = cfg_sep
                    desc_rows = int(cfg_skip)
                    has_unit = bool(cfg_has_unit)
                    config_used = True
            except Exception as e:
                QMessageBox.warning(
                    self.mw,
                    "配置文件错误",
                    f"config_dict.json 读取失败，将使用自动检测方式加载文件。\n\n错误详情: {e}",
                )
                logger.warning("config_dict.json 读取失败: %s", e)

        if not config_used:
            try:
                fmt = fast_loader_cls.auto_detect(file_path)
                delimiter_typ = fmt.sep
                desc_rows = fmt.header_row
                has_unit = fmt.has_unit
                encoding = fmt.encoding
                logger.debug(
                    "自动检测: sep=%s, header=%d, has_unit=%s, enc=%s",
                    delimiter_typ, desc_rows, has_unit, encoding,
                )
            except AutoDetectError:
                QMessageBox.critical(
                    self.mw,
                    "数据解析失败",
                    "无法自动识别文件的标题行和分隔符。\n"
                    "请确认文件格式是否正确。\n"
                    "支持的分隔符：逗号(,)、分号(;)、制表符(Tab)",
                )
                # 调用方（导入按钮 / 拖拽）在进来前已经把 load_btn 灰掉，
                # 这些「还没上锁就返回」的分支必须自己把它点亮，否则用户
                # 连下一次导入都点不动
                self.mw.load_btn.setEnabled(True)
                return None
            except OSError as e:
                # auto_detect 内部要 open(file_path, "rb")：文件在 isfile 校验之后
                # 被移动/删除/占用（网盘同步、Excel 独占）时抛 OSError。旧实现只
                # 捕获 AutoDetectError，这个 OSError 会一路逃到 load_csv_file 的
                # 外层 except，连带把当前已加载的数据清掉。
                logger.error("自动检测阶段无法读取文件: %s", e, exc_info=True)
                QMessageBox.critical(
                    self.mw,
                    "文件不可读",
                    f"无法读取文件内容，文件可能已被移动、删除或占用：\n"
                    f"{file_path}\n\n错误详情: {e}",
                )
                self.mw.load_btn.setEnabled(True)
                return None

        if delimiter_typ is None or desc_rows is None or has_unit is None:
            QMessageBox.critical(
                self.mw,
                "数据解析失败",
                "无法确定文件的分隔符和标题行位置。\n" "请确认文件格式是否正确。",
            )
            self.mw.load_btn.setEnabled(True)
            return None

        return _ResolvedFileFormat(
            sep=delimiter_typ,
            desc_rows=desc_rows,
            has_unit=has_unit,
            encoding=encoding,
            sheet_name=None,
            is_blf=False,
            is_excel=False,
        )


    def _run_sync_load(self, file_path: str, fmt: _ResolvedFileFormat, *,
                       file_size: int, is_reload: bool) -> bool:
        """同步加载路径（小文件）：try/finally 与成功/失败收尾完整保留。"""
        delimiter_typ = fmt.sep
        desc_rows = fmt.desc_rows
        has_unit = fmt.has_unit
        encoding = fmt.encoding
        sheet_name = fmt.sheet_name
        is_excel_file = fmt.is_excel
        logger.info("同步加载文件 (%.1f MB)", file_size / 1024 / 1024)
        try:
            status = self._load_sync(
                file_path,
                desc_rows=desc_rows,
                sep=delimiter_typ,
                has_unit=has_unit,
                encoding=encoding,
                sheet_name=sheet_name,
                is_excel=is_excel_file,
                is_reload=is_reload,
            )
        finally:
            self._end_data_reload()
        if status:
            self.set_button_status(
                self._has_valid_data, asset_actions=True
            )
            self.mw.load_btn.setEnabled(True)
            # 延迟到下一个事件循环，确保 paint 事件先处理，避免 UI 半成品白屏
            self._schedule_delayed(
                0,
                lambda: self._post_load_actions(file_path, is_reload=is_reload),
            )
        else:
            # _load_sync 已经弹过具体错误框；这里只负责把加载期抬起的
            # 忙等光标 / 秒表 / 6 个分析按钮放平。旧实现只恢复 load/reload，
            # 结果是失败一次后状态栏永远停在「正在加载 … Ns」、分析按钮
            # 永久灰掉，只有下一次成功加载才清得掉。
            self._finish_load_failure(is_reload=is_reload)
        return False


    def _start_async_data_load(self, file_path: str, fmt: _ResolvedFileFormat, *,
                               file_size: int, is_reload: bool, thread_cls) -> None:
        """后台加载路径：构造线程/进度框/relay 并启动，start 失败原样抛出。"""
        delimiter_typ = fmt.sep
        desc_rows = fmt.desc_rows
        has_unit = fmt.has_unit
        encoding = fmt.encoding
        sheet_name = fmt.sheet_name
        logger.info("后台加载文件 (%.1f MB)", file_size / 1024 / 1024)

        thread = thread_cls(
            file_path,
            desc_rows=desc_rows,
            sep=delimiter_typ,
            has_unit=has_unit,
            encoding=encoding,
            sheet_name=sheet_name,
        )
        # P0-1（第 5 轮）：取消 BLF 后立刻导入大 CSV/MDF/Excel 时，
        # 被取消的 BLF 线程可能还在跑，mw.load_state.thread 是它唯一强引用，
        # 覆盖前必须收编（与 BLF→BLF 分支同口径）。
        self._keep_alive_old_thread(thread)
        self.mw.load_state.thread = thread

        # ≥2MB 才弹：小文件同步读，弹一次模态反而比加载本身慢
        self.mw.load_state.progress = QProgressDialog(
            f"正在加载数据... [{os.path.basename(file_path)}]",
            None,
            0, 0,  # min == max → 自动切换为 indeterminate（来回摆动）
            self.mw
        )
        self.mw.load_state.progress.setCancelButton(None)
        self.mw.load_state.progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.mw.load_state.progress.setAutoClose(True)
        self.mw.load_state.progress.show()

        _load_version = self.mw.load_state.data_version
        relay = _LoaderSignalRelay(
            self.mw, self, file_path, _load_version, is_reload, blf=False
        )
        self.mw.load_state.thread.finished.connect(relay.finished)
        self.mw.load_state.thread.error.connect(relay.error)
        # 跨线程 GC 死锁防护：worker 内一旦发生全量 GC（显式调用或自动分代
        # 收集），会把主线程的 QObject 包装器拿到 worker 析构，与主线程
        # 锁序倒置。起跑前先在本线程排空引用环垃圾，使 worker 侧无对象可错。
        gc.collect()
        try:
            self.mw.load_state.thread.start()
        except Exception:
            # start 失败不会发 terminal 信号，relay 与进度框必须在这里收口，
            # 不能等一个永远不会到的 finished/error。
            relay.deleteLater()
            self._close_load_progress()
            raise

    def _load_file(self, file_path: str, is_reload: bool = False,
                   cached_sheet_name: str | None = None) -> bool:
        # 关窗等待会放行定时器/posted event；所有加载入口最终都经过这里。
        # 必须在弹框或起线程前拦住销毁态，否则新线程不在 closeEvent 的等待快照内。
        if self._window_going_away():
            self._give_up_blf_restart()
            logger.info("主窗口正在销毁，跳过数据加载")
            return False
        FastDataLoader = _loader_class("FastDataLoader")
        DataLoadThread = _loader_class("DataLoadThread")
        file_ext = self._extract_file_extension(file_path)
        if file_ext is None:
            # 白名单外此前会一路走到 config_dict 分支，抛 'NoneType' object is not
            # subscriptable，并被 load_csv_file 的兜底 except 判定为加载失败而清掉
            # 当前已加载的数据。
            QMessageBox.warning(
                self.mw,
                "不支持的文件类型",
                f"无法识别文件类型：{os.path.basename(file_path)}\n\n"
                f"支持的扩展名：{'、'.join(SUPPORTED_EXTENSIONS)}\n"
                "（分卷文件按末尾 .0/.1 之前的那段扩展名识别）",
            )
            self.mw.load_btn.setEnabled(True)
            return False
        # 注：撤销栈的清空不在这里做 —— 本函数后续有 CAN 选库弹窗、Excel
        # 选表弹窗等**可取消**交互，用户点取消时数据并未替换。
        # 清栈统一放在 _swap_loader（数据真正被替换的唯一收敛点）。
        fmt = self._resolve_file_format(
            file_path,
            file_ext,
            is_reload=is_reload,
            cached_sheet_name=cached_sheet_name,
            fast_loader_cls=FastDataLoader,
        )
        if fmt is None:
            return False

        # P0-4: 取尺寸必须在 _begin_data_reload() 上锁之前 —— 文件在 isfile 校验之后、
        # getsize 之前被删除/占用（网盘同步、Excel 独占、误操作）时 OSError 若逃出
        # _load_file，锁已置位而 _end_data_reload 永不执行，后续所有加载被静默拒绝。
        try:
            file_size = os.path.getsize(file_path)
        except OSError as e:
            logger.error("读取文件大小失败: %s", e, exc_info=True)
            QMessageBox.critical(
                self.mw,
                "文件不可读",
                f"无法读取文件大小，文件可能已被移动或删除：\n{file_path}\n\n错误详情: {e}",
            )
            # 与上方三个「未上锁就返回」的早退分支同口径：调用方进来前已把
            # load_btn 灰掉，这里必须自己点亮，否则导入按钮永久灰（P1-B）。
            self.mw.load_btn.setEnabled(True)
            return False

        # 选库/选表等模态框会开嵌套事件循环，关窗可能已在这期间完成。
        # 初始入口守卫不足以覆盖这段返回路程；必须在改场景、起线程前再核一次。
        if self._window_going_away():
            self._give_up_blf_restart()
            if self._live_mw() is not None:
                self._cancel_pending_reload(is_reload)
            logger.info("主窗口正在销毁，跳过模态返回后的数据加载")
            return False

        started_async = False
        setup_done = False
        _Threshold_Size_Mb = FILE_SIZE_LIMIT_BACKGROUND_LOADING
        try:
            self._begin_data_reload()
            self._load_started_at = time.perf_counter()
            self.mw.begin_load_feedback(file_path)
            # 加载期禁能分析类按钮：模态框只挡鼠标点击，挡不住链路内部
            # processEvents 触发的重入（本仓历史上多次修过这类丢列/崩溃）
            self.set_button_status(False)
            setup_done = True

            if fmt.is_blf:
                # BLF 一律走后台线程：扫描是逐条构造 Message 的分钟级循环，
                # 文件再小也不该让 UI 等（且只有在线程里才能做可取消）。
                self._start_blf_load(
                    file_path,
                    getattr(self, "_blf_can_cfg", None) or CanBindings.empty(),
                    is_reload=is_reload,
                )
                started_async = True
                return True

            if file_size < _Threshold_Size_Mb * 1024 * 1024:
                return self._run_sync_load(
                    file_path, fmt, file_size=file_size, is_reload=is_reload
                )

            self._start_async_data_load(
                file_path,
                fmt,
                file_size=file_size,
                is_reload=is_reload,
                thread_cls=DataLoadThread,
            )
            started_async = True
            return True
        except Exception:
            if not started_async:
                if not setup_done:
                    if self.mw.load_state.is_loading_new_data:
                        self._rollback_begin_data_reload()
                else:
                    self._end_data_reload()
                self._finish_load_failure(is_reload=is_reload)
            raise

    # ------------------------------------------------------------------
    # BLF / CAN 数据库集成（§5）
    # ------------------------------------------------------------------

    def _is_blf_source(self) -> bool:
        """当前数据源是否 BLF（决定 banner 与「CAN 数据库…」按钮显隐）。"""
        return getattr(getattr(self.mw, "loader", None), "LOADER_TYPE", "") == "blf"

    def _cancel_pending_reload(self, is_reload: bool) -> None:
        """§5.1「取消选择」：不进入空数据态，只把按钮恢复原状。"""
        self.mw.load_btn.setEnabled(True)
        if is_reload:
            self._reload_in_progress = False
            self.mw.reload_btn.setEnabled(True)

    @staticmethod
    def _usable_db_paths(paths):
        """把数据库路径预检后切成 ``(可用, 不可用)``。

        新导入一律弹窗（不允许静默导入），但预检仍有意义：记忆里已被移走 /
        改坏的老库要在弹窗里标红并给出黄条说明，而不是等用户「导入了才发现
        少了很多信号」。
        """
        from src.data.can_database import CanDatabaseSet

        normalized = [normalize_input_path(str(p)) for p in (paths or []) if str(p)]
        if not normalized:
            return [], []
        try:
            reports = CanDatabaseSet().load(normalized).reports
        except Exception as e:  # 预检本身绝不该打断导入
            logger.warning("CAN 数据库预检失败: %s", e)
            return [], normalized
        usable, bad = [], []
        # load() 对每个输入路径恰好产出一条 report，顺序一致
        for path, report in zip(normalized, reports):
            if report.ok and report.frame_count > 0:
                usable.append(path)
            else:
                bad.append(path)
        return usable, bad

    def _resolve_can_databases(self, file_path: str, is_reload: bool = False):
        """§5.1 的 B / C / F 前置路径。返回 ``CanBindings``；``None`` = 中止导入。

        新导入**永远弹窗**（B）：不允许静默解析，上次记忆的库列表只作为弹窗里
        的预选项，命中与否由用户确认。唯一的豁免是「重载」——那是对当前数据
        源的再扫描，库与绑定本来就是用户之前显式选过的（评审 F8 #6）。
        """
        from html import escape

        from src.core.settings import AppSettings

        remembered = CanBindings.from_paths(
            normalize_input_path(p) for p in AppSettings().get_blf_last_db_paths()
        )

        if is_reload and self._is_blf_source():
            # 「重载」始终复用上次配置（池 + 绑定 + 别名），绝不主动弹窗；
            # 只有真读不到才走 C。
            current = CanBindings.from_paths(
                (
                    normalize_input_path(p)
                    for p in (getattr(self.mw.loader, "db_paths", None) or [])
                ),
                by_channel=getattr(self.mw.loader, "bindings", None),
                alias=getattr(self.mw.loader, "channel_aliases", None),
            )
            usable, bad = self._usable_db_paths(current.pool)
            if usable and not bad:
                return current.restrict_to_pool(usable)
            return self._ask_can_databases(
                file_path, initial_cfg=current, missing=bad,
                known_channels=getattr(self.mw.loader, "channel_stats", None),
                known_scan=self._known_scan(
                    getattr(self.mw, "loader", None), file_path
                ),
                notice=BLF_TEXT_DB_MISSING.format(
                    paths=escape("\n".join(bad) or "（无）")
                ),
            )

        if getattr(self, "_blf_force_dialog", False):
            # F 路径：扫完 0 个信号，warning 后直接重开对话框（回到 B）
            self._blf_force_dialog = False
            preset = getattr(self, "_blf_preset_cfg", None) or remembered
            self._blf_preset_cfg = None
            cfg = self._ask_can_databases(
                file_path, initial_cfg=preset,
                known_scan=self._known_scan(
                    getattr(self, "_blf_pending_loader", None), file_path
                ),
            )
            if cfg is None:
                # 用户在重开的框里按了取消/没留下任何可用库：本轮导入到此为止，
                # 上一轮暂存的报文桶（可能几百 MB）没有下一轮可复用，立刻释放
                # （评审 A7）。
                self._release_pending_blf_loader()
                return None
            if cfg == preset:
                # 整份配置（池顺序 + 绑定 + 别名）与上一轮完全相同 → 报文没变、
                # 解释方式也没变，结果必然还是 0 信号。只比库列表会把「只改了
                # 通道绑定」误判成未变化并静默取消导入（评审 F9）。
                logger.info("CAN 数据库配置未变化，仍与 %s 的报文不匹配，已取消本轮导入",
                            file_path)
                return None
            return cfg

        # 先尝试按文件记忆 / 旁车配置（它们可能带着绑定与别名）；没有命中时
        # base 就是全局记忆，C 路径的缺文件检查对两者同样适用。
        base_cfg, extra_notice = self._initial_cfg_for_new_import(
            file_path, remembered
        )

        # B：每次新导入都弹窗。预选优先级：旁车 YAML > 按文件记忆 > 全局记忆。
        if base_cfg.pool:
            usable, bad = self._usable_db_paths(base_cfg.pool)
            if bad and usable:
                notice = BLF_TEXT_DB_MISSING.format(
                    paths=escape("\n".join(bad))
                )
                if extra_notice:
                    notice = f"{extra_notice}\n{notice}"
                return self._ask_can_databases(
                    file_path, initial_cfg=base_cfg, missing=bad, notice=notice
                )
        return self._ask_can_databases(
            file_path, initial_cfg=base_cfg, notice=extra_notice
        )

    @staticmethod
    def _no_signal_text(reason: str | None) -> str:
        """0 信号三文案（评审 F18）：别让绑定问题伪装成「库里没有信号」。"""
        if reason == "pool_empty":
            return BLF_TEXT_POOL_EMPTY
        if reason == "binding_excluded_all":
            return BLF_TEXT_BINDING_EXCLUDED
        return BLF_TEXT_NO_SIGNAL

    def _initial_cfg_for_new_import(self, file_path: str, remembered: CanBindings):
        """B/C 的预选来源：旁车 YAML > 按文件记忆 > 全局记忆。

        按文件记忆命中但 size/mtime 不符时**询问**沿用还是重选（评审 F10：
        现场从共享盘拷到本地，mtime 必变，直接失配等于记忆永远不命中）。
        """
        from src.core.settings import AppSettings

        base = remembered
        notice = ""
        entry = AppSettings().get_blf_file_bindings().get(
            AppSettings.blf_memory_key(file_path)
        )
        if entry:
            try:
                cfg = CanBindings.from_yaml_dict(entry.get("config") or {})
            except ValueError:
                cfg = None
            if cfg is not None and cfg.pool:
                if self._memory_entry_is_stale(entry, file_path):
                    answer = QMessageBox.question(
                        self.mw, "文件已更新", BLF_TEXT_FILE_UPDATED,
                        QMessageBox.StandardButton.Yes
                        | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No,
                    )
                    if answer == QMessageBox.StandardButton.Yes:
                        base = cfg
                else:
                    base = cfg

        sidecar = sidecar_config_path(file_path)
        if os.path.isfile(sidecar):
            cfg, issues = load_yaml(sidecar, file_path)
            if cfg.pool:
                base = cfg
                notice = BLF_TEXT_SIDECAR_FOUND.format(
                    name=os.path.basename(sidecar)
                )
            if issues:
                line = BLF_TEXT_SIDECAR_ISSUES.format(issues="；".join(issues))
                notice = f"{notice}\n{line}" if notice else line
        return base, notice

    @staticmethod
    def _memory_entry_is_stale(entry: dict, file_path: str) -> bool:
        try:
            stat = os.stat(file_path)
        except OSError:
            return False
        return (
            int(entry.get("size", -1)) != int(stat.st_size)
            or abs(float(entry.get("mtime", 0.0)) - float(stat.st_mtime)) > 1e-6
        )

    @staticmethod
    def _scan_snapshot_is_stale(loader, file_path: str) -> bool:
        """loader 扫过的内容与磁盘上的文件是否已经不一致。

        文件在扫描之后被改过（追加录制 / 被替换）时，loader 的分桶就是过期
        的 —— 把它当「全文精确值」交给选库框，比给个估计值更糟。
        """
        if loader is None or not file_path:
            return False
        loader_path = getattr(loader, "path", "") or ""
        if loader_path and os.path.realpath(loader_path) != os.path.realpath(
            file_path
        ):
            return True
        recorded_size = getattr(loader, "file_size", None)
        recorded_mtime = getattr(loader, "file_mtime", None)
        if recorded_size is None:
            return False
        try:
            stat = os.stat(file_path)
        except OSError:
            return True
        if int(stat.st_size) != int(recorded_size):
            return True
        if recorded_mtime and abs(stat.st_mtime - float(recorded_mtime)) > 1e-6:
            return True
        return False

    @staticmethod
    def _known_scan(loader, file_path: str = "") -> tuple:
        """把 loader 已扫出的分桶结果交给选库框（精确模式）。

        文件已经扫过的时候，命中列应当显示**全文**的精确分布，而不是让
        选库框再预扫一段前缀、把估计值当精确值用。返回
        ``(id_counts, error_frames, truncated_reason)``；没有可用分桶时
        三项全空，选库框退回采样模式。
        """
        if loader is None:
            return {}, {}, None
        counts = getattr(loader, "id_frame_counts", None) or {}
        if not counts:
            return {}, {}, None
        if FileLoaderManager._scan_snapshot_is_stale(loader, file_path):
            logger.info("BLF 文件在扫描后已变化，命中列退回采样口径")
            return {}, {}, None
        errors = dict(getattr(loader, "error_frames", None) or {})
        reason = None
        if getattr(loader, "truncated", False):
            reason = getattr(loader, "truncated_reason", None) or "messages"
        return dict(counts), errors, reason

    def _ask_can_databases(self, file_path: str, initial_cfg: CanBindings | None = None,
                           missing=None, notice: str = "",
                           known_channels=None, known_scan: tuple | None = None):
        """弹 §5.2 的选择对话框。取消/未选中任何可用库 → ``None``。

        绑定与别名由对话框直接编辑并随 ``get_result_config()`` 返回；
        ``known_channels`` 供「预扫不可用 / 重选」场景列出通道（loader 已扫桶）。
        ``known_scan`` 是 ``(id_counts, error_frames, truncated_reason)``，
        非空时选库框进入精确模式（命中列不带「≈」）。
        """
        from src.core.settings import AppSettings
        from src.ui.dialogs.can_db_selector import CanDatabaseSelectorDialog

        base = initial_cfg or CanBindings.empty()
        id_counts, error_frames, truncated_reason = known_scan or ({}, {}, None)
        dialog = CanDatabaseSelectorDialog(
            self.mw,
            data_file=file_path,
            initial_paths=base.pool_list,
            missing_paths=list(missing or []),
            initial_cfg=base,
            known_channels=list(known_channels or []),
            known_id_counts=id_counts,
            known_error_frames=error_frames,
            known_truncated_reason=truncated_reason,
        )
        try:
            if notice:
                dialog.set_notice(notice)
            if dialog.exec() != QDialog.DialogCode.Accepted or self._window_going_away():
                logger.info(BLF_TEXT_NO_DB_SELECTED)
                return None
            paths = dialog.get_selected_paths()
            if not paths:
                logger.info(BLF_TEXT_NO_DB_SELECTED)
                return None
            cfg = dialog.get_result_config()
            # 记忆写入时机：「导入」成功后才写；取消不写（§5.2）。此处先记住列表，
            # 扫描失败（异常路径）时不会回滚 —— 下次导入仍能在对话框里看到它们。
            # 复选框现在是「记住此列表，下次自动预选」：不勾 = 这一次的选择不入
            # 记忆，同时清掉旧记忆，否则旧列表会在下次弹窗里违背用户意图地出现。
            settings = AppSettings()
            remembered = dialog.remember_choice()
            settings.set_blf_last_db_paths(cfg.pool_list if remembered else [])
            if not remembered:
                # 「不记住」也要清掉按文件记忆，否则过期配置会在下次弹窗里
                # 违背用户意图地重新出现。
                settings.forget_blf_file_binding(file_path)
            return cfg
        finally:
            # 模态框返回后结果已读完；parent 仍是主窗口，不 deleteLater 会
            # 每次重选都留一个隐藏子对话框。预扫是协作取消，这里只负责 UI 收口。
            dialog._shutdown_prescan()
            dialog.deleteLater()

    @staticmethod
    def save_can_config(file_path: str, cfg: CanBindings,
                        *, alongside: bool = False):
        """保存显式配置。返回 ``(实际路径, issues)``。

        ``alongside``：优先写日志同目录；只读 / UNC 盘写不进时**静默回退**
        用户配置目录（评审 F11：现场日志常在只读共享盘）。
        """
        target = ""
        if alongside:
            folder = os.path.dirname(os.path.abspath(file_path))
            if is_dir_writable(folder):
                target = sidecar_config_path(file_path)
        if not target:
            from src.core.settings import AppSettings

            target = AppSettings.blf_binding_store_path(file_path)
        return target, save_yaml(cfg, target)

    @staticmethod
    def load_can_config(path: str, file_path: str = ""):
        """读取显式配置（坏文件不抛断导入）。"""
        return load_yaml(path, file_path or None)

    @staticmethod
    def _remember_blf_config(loader) -> None:
        """导入成功后写按文件记忆（best-effort，绝不打断导入）。"""
        try:
            from src.core.settings import AppSettings

            settings = AppSettings()
            if not settings.get_blf_last_db_paths():
                return  # 用户没勾「记住」：本轮不写
            cfg = CanBindings.from_paths(
                getattr(loader, "db_paths", None) or [],
                by_channel=getattr(loader, "bindings", None),
                alias=getattr(loader, "channel_aliases", None),
            )
            if not cfg.pool:
                return
            stat = os.stat(loader.path)
            settings.remember_blf_file_binding(
                loader.path, size=stat.st_size, mtime=stat.st_mtime,
                config=cfg.to_yaml_dict(),
            )
        except Exception:
            logger.debug("写入 BLF 文件配置记忆失败", exc_info=True)

    def _settle_load(
        self,
        *,
        is_reload: bool = False,
        applied: bool | None = None,
        has_data: bool | None = None,
        clear_snapshot: bool = False,
        end_failure_feedback: bool = False,
    ) -> None:
        """统一收口后台加载的 5 个终态出口（R-10 步骤②）。

        每一步各自兜底，确保任一 UI 操作/回调抛错或窗口已销毁时，仍能
        完成 ``_end_data_reload()`` 与 ``_reload_in_progress`` 复位，避免
        界面永久锁死。已自行调用过 ``end_load_feedback`` 的路径须传
        ``end_failure_feedback=False``，防止二次结束反馈。
        """
        if clear_snapshot:
            try:
                self._clear_identity_snapshot()
            except Exception:
                logger.debug("加载收尾清理身份快照失败", exc_info=True)
        try:
            self._end_data_reload()
        except Exception:
            logger.debug("加载收尾调用 _end_data_reload 失败", exc_info=True)
        mw = self._live_mw()
        # 无论宿主是否存活，都必须无条件复位 reload 互斥锁。
        self._reload_in_progress = False
        if mw is None:
            return
        if applied is True:
            try:
                effective_has_data = (
                    self._has_valid_data if has_data is None else bool(has_data)
                )
            except Exception:
                effective_has_data = False
            try:
                self.set_button_status(effective_has_data, asset_actions=True)
            except Exception:
                logger.debug("加载成功收尾恢复分析按钮失败", exc_info=True)
        elif applied is False and end_failure_feedback:
            try:
                self._finish_load_failure(is_reload=is_reload)
            except Exception:
                logger.debug("加载失败收尾 _finish_load_failure 失败", exc_info=True)
        else:
            try:
                effective_has_data = (
                    self._has_valid_data if has_data is None else bool(has_data)
                )
            except Exception:
                effective_has_data = False
            try:
                self.set_button_status(effective_has_data)
            except Exception:
                logger.debug("加载收尾恢复分析按钮失败", exc_info=True)
        safe_qt_op(mw.load_btn.setEnabled, True)
        self._reload_in_progress = False
        safe_qt_op(mw.reload_btn.setEnabled, True)

    def _close_progress_attr(
        self,
        owner,
        attr_name: str,
        *,
        disconnect_canceled: bool = False,
    ) -> None:
        """进度框统一收口（R-10 步骤③）：可选断开 canceled、关闭、下一轮销毁。"""
        dialog = getattr(owner, attr_name, None)
        setattr(owner, attr_name, None)
        if dialog is None:
            return
        if disconnect_canceled:
            try:
                # 实测 Qt 的 ``QProgressDialog.close()`` **也会** emit ``canceled()``
                # （不只用户点取消才发）。先收线再关闭，否则正常扫完的 BLF 会在这
                # 一步被 ``_on_blf_cancel`` 打上取消标记，紧接着 ``_on_blf_done``
                # 把刚扫好的 loader 当过期结果丢弃 —— 表现是「导入完但变量列表空」。
                dialog.canceled.disconnect()
            except (AttributeError, RuntimeError, TypeError):
                pass
        try:
            dialog.close()
            # 不能用 DeferredDelete 直接收尾：进度回调仍可能站在 setValue 内部，
            # 嵌套事件循环会提前兑现删除。改为下一轮零延时定时器，并绑定 dialog
            # 为 receiver，确保当前调用栈退出后才销毁，且不捕获 Python lambda。
            _delete_dialog_next_turn(dialog)
        except (AttributeError, RuntimeError, TypeError):
            pass

    def _close_load_progress(self) -> None:
        """普通后台加载进度框的统一收口：隐藏、延迟销毁、清引用。"""
        self._close_progress_attr(self.mw.load_state, "progress")

    def _close_blf_progress(self) -> None:
        """BLF 后台扫描进度框的统一收口：先断 canceled 再关闭销毁。"""
        self._close_progress_attr(self, "_blf_progress", disconnect_canceled=True)

    def _start_blf_load(self, file_path: str, cfg: CanBindings,
                        is_reload: bool = False):
        DataLoadThread = _loader_class("DataLoadThread")

        """§5.4：后台扫描 + 可量化进度 + **必须有取消按钮**。

        ``cfg`` 是**整份配置**（池 + 绑定 + 别名）：只传池会让 F 回环与线程
        静默丢绑定（评审 F8 #2/#3）。
        """
        pending = self._blf_pending_loader
        if pending is not None:
            # F 路径回环（上一轮扫完但 0 信号）：文件没变就复用已扫到的报文桶，只
            # 重绑数据库。建线程反而会把同一个文件再扫一遍（分钟级 vs 毫秒级）。
            self._blf_pending_loader = None
            if pending.path == file_path:
                try:
                    pending.bind_databases(
                        list(cfg.pool),
                        bindings=cfg.normalized_loader_bindings(),
                        aliases=cfg.alias_map(),
                    )
                except Exception as e:
                    logger.warning("复用已扫 BLF 重绑数据库失败，回落重新扫描: %s",
                                   e, exc_info=True)
                    self._discard_loader(pending)
                else:
                    # 代次沿用当前值：本轮虽然没起线程，但 _begin_data_reload 已经
                    # 递增过版本，下面的取消/过期两道守卫照旧有效。传 -1 反而危险 ——
                    # 它正是 _blf_cancelled_version 在「不带版本号的直接调用」下会
                    # 取到的值，撞上就是结果被静默丢弃 + _is_loading_new_data 永久残留。
                    self._on_blf_done(pending, file_path, self.mw.load_state.data_version,
                                      is_reload)
                    return
            self._discard_loader(pending)

        name = os.path.basename(file_path)
        thread = DataLoadThread(
            file_path,
            db_paths=list(cfg.pool),
            bindings=cfg.normalized_loader_bindings(),
            aliases=cfg.alias_map(),
        )
        # 覆盖 mw.load_state.thread 前先保住还在跑的旧线程（见 _keep_alive_old_thread）
        self._keep_alive_old_thread(thread)
        self.mw.load_state.thread = thread

        dialog = QProgressDialog(f"正在扫描 BLF 报文… [{name}]", "取消", 0, 100, self.mw)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        # 不用 autoClose/autoReset：进度会停在 90%（生成信号列表）再跳到 100%，
        # 自动复位会在扫描结束前先把框收掉。关闭一律走 _close_blf_progress。
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setMinimumDuration(0)
        dialog.setValue(0)
        dialog.show()

        self._blf_progress = dialog
        load_version = self.mw.load_state.data_version
        self._blf_load_version = load_version
        self._blf_cancelled_version = None

        relay = _LoaderSignalRelay(
            self.mw, self, file_path, load_version, is_reload, blf=True
        )
        thread.progress.connect(relay.progress)
        dialog.canceled.connect(thread.request_cancel)
        dialog.canceled.connect(relay.canceled)
        thread.finished.connect(relay.finished)
        thread.error.connect(relay.error)
        thread.cancelled.connect(relay.cancelled)
        try:
            thread.start()
        except Exception:
            # 与普通加载同口径：启动失败没有 terminal 信号，必须主动释放 relay
            # 并收掉进度框，否则两者会一直挂在主窗口下。
            relay.deleteLater()
            self._close_blf_progress()
            raise

    def _keep_alive_old_thread(self, new_thread) -> None:
        """覆盖 ``mw.load_state.thread`` 前把还在跑的旧线程收编进保活列表。

        QThread 的 Python 包装器一丢最后一条强引用就当场析构 C++ 对象，Qt 直接
        std::terminate（实测：丢掉运行中线程的唯一引用后继续跑事件循环 →
        ``QThread: Destroyed while thread is still running`` + SIGABRT）。
        取消路径刻意不 wait()（不能让 UI 等一个可能还在写大块内存的线程），
        而 ``mw.load_state.thread`` 是旧线程的唯一强引用 —— 用户在取消后点「重载」（无
        对话框、按钮已被恢复）就会在赋值行覆盖它。BLF 与非 BLF 后台分支覆盖前
        都必须走本收编（第 5 轮审查 P0-1：此前只护 BLF→BLF，取消 BLF 后立刻
        导入 CSV/MDF/Excel 同样会崩）。与 MainWindow._shutdown_var_info_worker
        对变量信息统计线程做的兜底是同一条纪律。
        """
        refs = self._blf_thread_refs
        if refs is None:
            refs = self._blf_thread_refs = []
        refs[:] = [t for t in refs if t.isRunning()]
        old = self.mw.load_state.thread
        if old is not None and old is not new_thread and old.isRunning():
            refs.append(old)

    def _on_blf_progress(self, value: int, load_version: int = -1) -> None:
        if load_version >= 0 and load_version != self._blf_load_version:
            # 旧线程迟到的进度：新一轮已经在扫，不能拿旧百分比与新线程无关的
            # 统计去刷新一轮的进度框（评审 A5）。与 done/error/cancel 同口径。
            return
        dialog = getattr(self, "_blf_progress", None)
        if dialog is None:
            return
        value = max(0, min(100, int(value)))
        try:
            if value < 90:
                stats = getattr(self.mw.load_state.thread, "scan_stats", None) or {}
                read = int(stats.get("messages", 0))
                dialog.setLabelText(f"正在扫描 BLF 报文… {value}%（已读 {read:,} 帧）")
            else:
                dialog.setLabelText("正在生成信号列表…")
            # setLabelText 的布局/事件处理可能让 terminal 回调同步关闭并删除
            # 进度框；局部 dialog 仍持有包装器，必须再次核验身份与 C++ 存活，
            # 否则下一步 setValue 会访问已释放的 QProgressDialog（实测 SIGSEGV）。
            if self._blf_progress is not dialog or not _qt_alive(dialog):
                return
            dialog.setValue(value)
        except RuntimeError:
            self._blf_progress = None

    def _on_blf_cancel(self, file_path: str, load_version: int = -1) -> None:
        """G 路径：立刻静默恢复，后台线程在下个分块边界抛 InterruptedError。"""
        if load_version >= 0 and load_version != self._blf_load_version:
            # 旧线程迟到的取消：新一轮导入已经开始，不能拿它来收新导入的线
            return
        if self._blf_cancelled_version == load_version:
            return
        self._blf_cancelled_version = load_version
        # R4（§7）：取消路径清理快照（加载未成立，不做身份重映射）
        self._clear_identity_snapshot()
        logger.info(BLF_TEXT_CANCELLED.format(path=file_path))
        thread = self.mw.load_state.thread
        if thread is not None and hasattr(thread, "request_cancel"):
            thread.request_cancel()
        try:
            self._close_blf_progress()
            # 「恢复原数据」必须含曲线：_begin_data_reload 已经把 item 从 scene 摘了，
            # 而取消路径不调 _release_old_data —— 旧 loader 还在、widget.curves 里的
            # 名字/颜色/可见性也还在，所以能原地重建。不重建的话，用户点一下取消
            # 就白白丢掉整张画布，只能重新拖变量。
            self._restore_curves_after_abort()
            self.mw.end_load_feedback("已取消导入")
        finally:
            self._settle_load(
                is_reload=False,
                applied=False,
                clear_snapshot=True,
                end_failure_feedback=False,
            )

    def _on_blf_cancelled(self, file_path: str, is_reload: bool = False,
                          load_version: int = -1) -> None:
        # 取消在进度框已关闭之后才落地（极小概率竞态）：同样走静默恢复
        if self._blf_cancelled_version != load_version:
            self._on_blf_cancel(file_path, load_version)

    def _restore_curves_after_abort(self) -> None:
        """取消 / 0 信号回环后把已绘曲线画回来（§5.1 G「恢复原数据」）。"""
        loader = getattr(self.mw, "loader", None)
        if loader is None or not getattr(loader, "var_names", None):
            return  # 还没有任何数据源，画布本就是空的
        try:
            self.mw.cursor_sync_manager.replots_after_loading(skip_pin_reset=True)
        except Exception:
            logger.debug("取消 BLF 导入后恢复原曲线失败", exc_info=True)

    @staticmethod
    def _discard_loader(loader) -> None:
        if loader is None:
            return
        try:
            if hasattr(loader, "close"):
                loader.close()
        except Exception:
            logger.debug("丢弃 loader 时释放资源失败", exc_info=True)

    def _on_blf_done(self, new_loader, file_path: str, load_version: int = -1,
                     is_reload: bool = False):
        if self._blf_cancelled_version == load_version:
            # 取消与完成撞在一起：以取消为准，丢掉扫好的 loader。
            # 此时进度框已由 _on_blf_cancel 收掉，这里不能再碰它 —— 它可能已经
            # 属于新一轮导入了（迟到 done 关掉新框会让用户失去取消入口）。
            self._discard_loader(new_loader)
            return
        if load_version >= 0 and load_version != self.mw.load_state.data_version:
            logger.warning(
                "数据版本不匹配，丢弃过期 BLF 加载结果 (expected=%d, got=%d)",
                self.mw.load_state.data_version, load_version,
            )
            self._discard_loader(new_loader)
            return
        # 代次/取消检查之后再收线：迟到的 done 不允许关掉新一轮的进度框。
        try:
            self._close_blf_progress()
        except Exception:
            self._settle_load(
                is_reload=is_reload,
                applied=False,
                clear_snapshot=True,
                end_failure_feedback=False,
            )
            raise

        if not new_loader.var_names:
            # F 路径：库与报文完全不通 → warning 后重开对话框，不进空数据态。
            # 绑定与别名随池一起暂存，重开关里继续可见（评审 F8 #7）。
            preset_cfg = CanBindings.from_paths(
                getattr(new_loader, "db_paths", None) or [],
                by_channel=getattr(new_loader, "bindings", None),
                alias=getattr(new_loader, "channel_aliases", None),
            )
            # 扫好的报文桶**不丢**：桶只按 (通道, CAN ID) 分，与数据库无关，下一轮
            # 换库靠 bind_databases() 毫秒级重绑即可（与 §5.6「CAN 数据库…」按钮
            # 同一条承诺）。此前在这里 close() 掉了整轮扫描成果，于是每一轮重试
            # 都把整个文件重扫一遍（实测 655 万帧 9.16 s/轮 vs 重绑 3.7 ms）。
            self._blf_pending_loader = new_loader
            # 与 G 路径同理：这轮导入根本没成立，没理由把用户原有的画布留空
            try:
                self._restore_curves_after_abort()
                self.mw.end_load_feedback()
            finally:
                self._settle_load(
                    is_reload=is_reload,
                    applied=False,
                    clear_snapshot=True,
                    end_failure_feedback=False,
                )
            QMessageBox.warning(
                self.mw, "未生成任何信号",
                self._no_signal_text(getattr(new_loader, "zero_reason", None)),
            )
            self._blf_force_dialog = True
            self._blf_preset_cfg = preset_cfg
            self._schedule_delayed(0, lambda: self._restart_blf_import(file_path))
            return

        for err in getattr(new_loader, "load_errors", None) or []:
            logger.warning("CAN 数据库: %s", err)
        if getattr(new_loader, "truncated", False):
            if getattr(new_loader, "truncated_reason", None) == "payload":
                QMessageBox.warning(
                    self.mw, "报文数据超上限", BLF_TEXT_TRUNCATED_PAYLOAD
                )
            else:
                QMessageBox.warning(self.mw, "报文数超上限", BLF_TEXT_TRUNCATED)

        # 与 _on_load_done 的 P0-3 同口径（P1-C）：_swap_loader → _apply_loader
        # 链上任一异常都不得跳过解锁，否则 _is_loading_new_data /
        # _reload_in_progress 永久卡死（_end_data_reload 未执行 → safety timer
        # 也不会启动，只能重启应用）。BLF 侧此前没有这层保护。
        applied = True
        try:
            self._swap_loader(new_loader, is_reload=is_reload)
        except Exception as e:
            applied = False
            logger.error("应用 BLF 加载结果失败: %s", e, exc_info=True)
            QMessageBox.critical(self.mw, "读取失败", f"应用数据时发生错误: {str(e)}")
        finally:
            self._settle_load(
                is_reload=is_reload,
                applied=applied,
                has_data=(
                    getattr(new_loader, "datalength", 0) > 0 if applied else None
                ),
                end_failure_feedback=(not applied),
            )
        if not applied:
            return
        self._remember_blf_config(new_loader)
        # 延迟到下一个事件循环，确保 paint 事件先处理，避免 UI 半成品白屏
        self._schedule_delayed(
            0, lambda: self._post_load_actions(file_path, is_reload=is_reload)
        )

    def _on_blf_error(self, msg: str, is_reload: bool = False,
                      load_version: int = -1) -> None:
        if load_version >= 0 and load_version != self._blf_load_version:
            # 旧一轮线程迟到的错误：新一轮已经开始了，不能收它的进度框、
            # 也不能替它弹「读取失败」或提前解锁 UI（否则用户可再发一轮导入，
            # 与新线程并发扫描）。与 _on_blf_cancel 的代次闸同口径。
            logger.debug(
                "忽略过期 BLF 错误信号 (got=%d, current=%d)",
                load_version, self._blf_load_version,
            )
            return
        if self._blf_cancelled_version == load_version:
            # 已走静默恢复的取消路径，不能再弹一个错误框打扰用户
            self._close_blf_progress()
            return
        logger.error("BLF 后台加载失败: %s", msg)
        # R4（§7）：失败路径清理身份快照（BLF 不在本期 remap 范围）
        self._clear_identity_snapshot()
        # P1-C：收口段自身抛异常（控件已销毁、恢复链失败等）也不得跳过解锁，
        # 与 _on_load_done / _on_blf_done 成功尾段的 try/finally 同口径。
        try:
            self._close_blf_progress()
            self.mw.end_load_feedback(f"加载失败：{msg}", level="error")
            QMessageBox.critical(self.mw, "读取失败", msg)
            # 与本轮取消同口径：_begin_data_reload 已把曲线摘掉，而失败路径不释放
            # 旧 loader（host.loader 仍是导入前那份），必须显式重绘回来（评审 A6）。
            self._restore_curves_after_abort()
        finally:
            self._settle_load(
                is_reload=is_reload,
                applied=False,
                clear_snapshot=True,
                end_failure_feedback=False,
            )

    def _restart_blf_import(self, file_path: str, attempt: int = 0) -> None:
        """F 路径重开导入：等上一轮 reload 生命周期完全收尾后再走。

        这是一条纯 ``QTimer`` 延迟回调链（``_schedule_delayed``，窗口销毁即自动
        取消），而 ``mw`` 是弱引用 —— 重试期间窗口可能被销毁，所以任何一个退出口
        都必须把两个临时标志擦干净：否则下一次任意 BLF 导入会被
        ``_blf_force_dialog`` 残留值强制弹窗（表现是「明明记住了数据库却还弹」）。

        存活判据必须是 ``_live_mw()`` 而不是 ``getattr(self.mw, ...)``：后者读的是
        Python 包装器上的属性，C++ 侧已经析构时照样返回旧值，守卫会放行到
        ``load_csv_file`` 里再去碰按钮，抛一条无人认领的 RuntimeError。
        """
        mw = self._live_mw()
        if mw is None or self._window_going_away():
            # closeEvent 已置位但 C++ 仍存活时，_live_mw() 不足以防重入。
            self._give_up_blf_restart()
            logger.info("BLF 重开导入已中止：主窗口正在销毁")
            return
        if not bool(mw.load_state.is_loading_new_data):
            self.load_csv_file(file_path)
            return
        if attempt < 50:
            self._schedule_delayed(
                20, lambda: self._restart_blf_import(file_path, attempt + 1)
            )
            return
        self._give_up_blf_restart()
        logger.info("BLF 重开导入被放弃：上一轮加载 1s 后仍未收尾")

    def _give_up_blf_restart(self) -> None:
        """放弃 F 路径重开时必须把两个标志复位（它们只对这一轮导入有意义）。"""
        self._blf_force_dialog = False
        self._blf_preset_cfg = None
        self._release_pending_blf_loader()

    def _release_pending_blf_loader(self) -> None:
        """丢弃 F 路径暂存的「已扫完但 0 信号」loader（它可能占几百 MB）。"""
        pending = self._blf_pending_loader
        self._blf_pending_loader = None
        mw = self._mw_ref()
        if pending is not None and pending is not getattr(mw, "loader", None):
            self._discard_loader(pending)

    def _update_can_db_ui(self) -> None:
        """按当前数据源刷新状态栏 CAN 段与抽屉 banner 三态（§6.3）。

        段是常驻信息（不点也看得见三态），抽屉是细节与操作；两者由这一处
        同源驱动 —— 段文案与 banner 两行文案必须出自同一组数字，否则会出现
        「段上写 3 库、抽屉里列 4 行」。段放不放得下交给宽度阈值（收纳在
        ``MainWindow._apply_can_segment_fit``），这里只管写文案。
        """
        banner = getattr(self.mw, "can_db_banner", None)
        loader = getattr(self.mw, "loader", None)
        if banner is None:
            return
        if not self._is_blf_source():
            banner.hide_banner()
            self.mw._update_can_segment("")
            return

        database = loader.database
        db_names = [os.path.basename(p) for p in database.source_files]
        if getattr(loader, "truncated", False):
            reason = getattr(loader, "truncated_reason", None) or "messages"
            if reason == "payload":
                limit = BLF_MAX_PAYLOAD_BYTES
                seg_text = (
                    f"CAN：仅前 {loader.total_messages:,}"
                    f"（上限 {BLF_MAX_PAYLOAD_BYTES // (1024 * 1024)} MB）"
                )
            else:
                limit = BLF_MAX_MESSAGES
                seg_text = (
                    f"CAN：仅前 {loader.total_messages:,}（上限 {BLF_MAX_MESSAGES:,}）"
                )
            banner.show_truncated(
                limit=limit, scanned=loader.total_messages,
                db_count=len(db_names), db_names=db_names, reason=reason,
            )
        else:
            unmatched = len(getattr(loader, "unmatched_ids", None) or [])
            if unmatched:
                banner.show_unmatched(
                    unmatched_count=unmatched, db_count=len(db_names),
                    frame_count=database.frame_count,
                    signal_count=database.signal_count, db_names=db_names,
                )
                seg_text = f"CAN：{len(db_names)} 库 · {unmatched} 个 ID 未匹配"
            else:
                banner.show_normal(
                    db_count=len(db_names), frame_count=database.frame_count,
                    signal_count=database.signal_count, db_names=db_names,
                )
                seg_text = f"CAN：{len(db_names)} 库 · {database.signal_count} 信号"
        # tooltip 是「段摘要 + 全量库名」的稳定出口：段被宽度收纳时、或横幅
        # 只列前几个库名时，完整清单只能从这里出。
        # 不用 banner.info_label.text() —— 那是 RichText：'<br>' 会被解析成
        # 换行、'<a href="unmatched">' 会被解析成一个用不上的锚点。纯文本
        # 才读得懂，tooltip 里也不必渲染一个点不动的链接。
        errors = sum((getattr(loader, "error_frames", None) or {}).values())
        if errors:
            # 错误帧不产生采样点，但必须让人知道「日志里有错误帧」——
            # 总线质量问题的第一现场证据，别让它只落在 debug 日志里。
            seg_text = f"{seg_text} · 错误帧 {errors:,}"
        names_tip = ", ".join(db_names)
        tip = f"{seg_text}\n{names_tip}" if names_tip else seg_text
        self.mw._update_can_segment(seg_text, tip=tip)

    def reselect_can_database(self) -> None:
        """§5.6：重选 DBC / ARXML。原始 payload 与数据库解耦，**不重扫报文**，
        但 ``bind_databases`` 仍会在本线程同步解析数据库（大 ARXML 可达数秒），
        因此解析期间挂等待光标；真正的线程化留作后续（评审 M3）。"""
        loader = getattr(self.mw, "loader", None)
        if not self._is_blf_source():
            return
        current = CanBindings.from_paths(
            getattr(loader, "db_paths", None) or [],
            by_channel=getattr(loader, "bindings", None),
            alias=getattr(loader, "channel_aliases", None),
        )
        cfg = self._ask_can_databases(
            loader.path,
            initial_cfg=current,
            known_channels=getattr(loader, "channel_stats", None),
            known_scan=self._known_scan(loader, loader.path),
        )
        if cfg is None:
            return
        # 解析大库时主线程确实会卡住（Qt 也来不及重绘）；至少让光标先变成
        # 等待态，用户能区分「在处理」与「卡死」。finally 保证异常/提前返回
        # 都不会把整个应用留在忙碌光标上；错误框放到光标复原之后再弹。
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            stats = loader.bind_databases(
                list(cfg.pool),
                bindings=cfg.normalized_loader_bindings(),
                aliases=cfg.alias_map(),
                rollback_if_empty=True,
            )
            bind_error = None
        except Exception as e:  # noqa: BLE001 - 对话框要把任意解析异常都报出来
            bind_error = e
        finally:
            QApplication.restoreOverrideCursor()
        if bind_error is not None:
            logger.error("重选 CAN 数据库失败: %s", bind_error, exc_info=bind_error)
            QMessageBox.critical(
                self.mw, "重选失败",
                f"重新绑定 CAN 数据库时出错：\n{bind_error}",
            )
            return
        if stats.get("rolled_back"):
            # 新库与当前报文完全对不上：loader 已自动恢复旧库/旧元数据。
            # 此时绝不能继续清缓存、清曲线、_apply_loader —— 否则一次误选就把
            # 用户已经画好的整张画布换成空变量集，且无法一键撤销。
            logger.info("重选 CAN 数据库 0 命中，已回滚到原数据库")
            QMessageBox.warning(
                self.mw, "未生成任何信号",
                self._no_signal_text(stats.get("zero_reason"))
                + "\n已保留原数据库与已绘制曲线。",
            )
            return
        if not stats.get("var_count"):
            QMessageBox.warning(
                self.mw, "未生成任何信号",
                self._no_signal_text(stats.get("zero_reason")),
            )
        for err in loader.load_errors:
            logger.warning("CAN 数据库: %s", err)
        # 换库后同名变量可能指向完全不同的信号，统计缓存必须整体作废。
        self.mw.var_stats_cache = {}
        # 已画出的曲线引用的也是作废名字，一律清除（沿用 _release_old_data 纪律）。
        try:
            self.mw.cursor_sync_manager.clear_all_plots()
        except Exception:
            logger.debug("重选数据库后清除曲线失败", exc_info=True)
        # 剩下的「变量集变了」下游收敛全部交回 _apply_loader：它是这条链路上
        # 的唯一入口，含 per-widget units、X 轴量程、数值表重建、绘图变量编辑器
        # 搜索候选、变量信息窗刷新、过滤器重放、banner 三态。手写一份精简版
        # 会漏掉后半：开着的数值表继续按旧变量集建模、变量信息窗拿旧名字去新
        # 库要样本，统计任务直接返回错误文本。不调 _swap_loader 是因为它
        # 会 _release_old_data —— 正在用的 loader 不能释放。
        self._apply_loader(is_reload=True)
        self._remember_blf_config(loader)
        logger.info(
            "CAN 数据库已重绑: %d 库 / %d 变量 / %d 未匹配 ID（未重扫报文）",
            len(cfg.pool), stats.get("var_count", 0), stats.get("unmatched", 0),
        )

    def show_can_unmatched(self) -> None:
        """§5.5：banner 状态③「查看」入口。"""
        loader = getattr(self.mw, "loader", None)
        if not self._is_blf_source():
            return
        unmatched = list(getattr(loader, "unmatched_ids", None) or [])
        if not unmatched:
            return
        from src.ui.dialogs.can_unmatched_dialog import CanUnmatchedDialog

        dialog = CanUnmatchedDialog(
            unmatched, total_messages=loader.total_messages, parent=self.mw
        )
        try:
            dialog.exec()
            reselect = bool(dialog.reselect_requested)
        finally:
            dialog.deleteLater()
        if self._window_going_away():
            return
        if reselect:
            self.reselect_can_database()

    def _release_old_data(self):
        """显式释放所有对旧 DataFrame 的引用（仅在新 loader 成功后调用）。"""

        try:
            # 0) 统计缓存必须最先、无条件清空（缺-2/缺-3 加固）。
            # 变量信息窗口的统计缓存键为变量名，同名变量在新数据中的数值
            # 可能完全不同，必须整体作废。原实现放在步骤 1/2 之间，若上方
            # 遍历 plot widgets 抛异常会被 except 吞掉而跳过清空；而
            # _begin_data_reload 在 _is_loading_new_data 残留时不递增
            # _data_version（generation 令牌随之失效），两道保险将同时
            # 失效。作为 try 内首条语句执行：后续任何异常都不影响清空，
            # 且自身抛 AttributeError 时仍受下方 except 保护。
            self.mw.var_stats_cache = {}

            # 1) 清理 plot widgets 的 data 引用（所有页：旧 DataFrame 必须真正释放）
            for container in self._iter_all_containers():
                widget = getattr(container, "plot_widget", None)
                if widget is not None:
                    widget.data = None

            # 2) 清理 main window 的重复引用
            self.mw.data = None
            self.mw.var_names = []
            self.mw.units = {}
            self.mw.data_validity = {}

            # 3) 清理 table dialog 的独立 _df
            from src.ui.table_dialog import DataTableDialog
            if DataTableDialog._instance is not None:
                try:
                    DataTableDialog._instance.clear_all_columns()
                except Exception:
                    logger.debug("清理 DataTableDialog 数据失败", exc_info=True)

            # 3.5) 取消变量信息窗口的后台统计任务
            # 必须在步骤 4 释放 loader **之前**：worker 正在运行的那条任务已把
            # loader 取到局部变量，若不取消会继续读一个即将 close() 的文件句柄。
            # 队列条目持 weakref，不会阻止旧 loader 被 GC。
            from src.ui.dialogs.variable_info_dialog import VariableInfoDialog
            try:
                VariableInfoDialog.on_loader_released()
            except Exception:
                logger.debug("取消变量信息统计任务失败", exc_info=True)

            # 4) 释放旧 loader（Phase 2 2B-3：有 coordinator 时交 retire_loader
            # 后台关闭，UI 不阻塞；coordinator 强持旧 loader 直到 worker close 完成）
            if self._has_valid_loader:
                old_loader = self.mw.loader
                coordinator = getattr(self.mw, "plot_add_coordinator", None)
                retired = False
                if coordinator is not None:
                    try:
                        coordinator.retire_loader(old_loader)
                        retired = True
                    except Exception:
                        logger.debug(
                            "异步关闭旧 loader 失败，回退同步关闭", exc_info=True
                        )
                if not retired:
                    if hasattr(old_loader, "close"):
                        try:
                            old_loader.close()
                        except Exception:
                            logger.debug("关闭旧 loader 时发生异常", exc_info=True)
                    if hasattr(old_loader, "release_memory"):
                        try:
                            old_loader.release_memory()
                        except Exception:
                            logger.debug("释放旧 loader 内存时发生异常", exc_info=True)
                self.mw.loader = None

            # 4.5) F 路径暂存的「扫完但 0 信号」loader 同样属于旧数据
            pending = self._blf_pending_loader
            if pending is not None:
                self._blf_pending_loader = None
                if hasattr(pending, "close"):
                    try:
                        pending.close()
                    except Exception:
                        logger.debug("关闭暂存 BLF loader 失败", exc_info=True)

            # 5) 触发 GC — 把 numpy 数组真正归还给操作系统
            gc.collect()

        except (AttributeError, TypeError):
            logger.debug("清理旧数据时属性/类型错误（对象可能已销毁）")
        except Exception:
            logger.warning("清理旧数据时发生异常", exc_info=True)
        finally:
            # 无条件清空 value_cache 和 _enum_text_maps：即使上方清理步骤异常，
            # 这两处缓存也不能残留旧数据引用，否则 reload 后 cursor 会显示
            # 陈旧的枚举文本标签或数值。
            try:
                self.mw.value_cache = OrderedDict()
                self.mw.load_state.enum_text_maps = {}
            except Exception:
                logger.debug("清空 value_cache/_enum_text_maps 失败", exc_info=True)

    @staticmethod
    def _refresh_table_dialog(loader):
        """变量数值表窗口开着时就地重建内容，并按重建结果决定 show / 关闭。

        单独成方法有两个理由：
        1. update_data 在表空时会自行 close()，而 closeEvent 经类名把
           DataTableDialog._instance 置 None —— 必须取本地引用并先比对
           身份，继续解引用类属性会抛 AttributeError 并中断加载后续步骤；
        2. tab 模式下 _df 恒空，必须用 has_table_content 统一判据，
           否则重建好的 tab 窗口会被误判为空而直接关闭。
        """
        from src.ui.table_dialog import DataTableDialog

        dlg = DataTableDialog._instance
        if dlg is None:
            return
        dlg.update_data(loader)
        if DataTableDialog._instance is not dlg:
            logger.debug("变量数值表重建后无内容，已自行关闭")
        elif dlg.has_table_content():
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
        else:
            dlg.set_skip_close_confirmation(True)
            dlg.close()

    def _post_load_actions(self, file_path: str, is_reload: bool = False):
        if self._window_going_away():
            # R4（§7）：窗口销毁 / 断链早退，快照不得跨加载残留
            self._clear_identity_snapshot()
            return
        # D4（review 第二轮 m3）：reload **成功**才记解锁归属版本——本函数只在
        # 同步 status=True / 异步 applied=True 分支被排程，失败链不到这里。
        # 收尾钩子按版本消费：失败/初载/早退残留都不会误解锁
        if is_reload:
            self._x_lock_reload_success_version = self.mw.load_state.data_version
        self.mw.loaded_path = file_path
        self._remember_last_open_dir(file_path)

        elapsed_s = max(
            0.0, time.perf_counter() - getattr(self, "_load_started_at", time.perf_counter())
        )
        self.mw.end_load_feedback()
        recovery_failure = None
        empty_feedback = None
        # 评审 NB1：前段 UI 收尾与自动恢复同包异常隔离，保「D1 披露必达」
        try:
            self.mw.update_file_status(
                file_path,
                row_count=self._current_data_length,
                channel_count=len(self.mw.var_names or []),
                elapsed_s=elapsed_s,
            )
            has_valid_data = self._has_valid_data
            self.set_button_status(has_valid_data, asset_actions=True)
            if not has_valid_data:
                empty_feedback = (
                    "数据文件为 0 行，没有有效数据；分析操作暂不可用，"
                    "已有曲线与占位保持不变。",
                    "warn",
                )

            # 自动恢复只消费 replots_after_loading 的显式结果；隐藏资产同样计入 restored。
            if has_valid_data and hasattr(self.mw, "plot_config_manager"):
                replot_result = self._last_replot_result
                if replot_result == "restored":
                    logger.info("replots_after_loading 已恢复资产，跳过自动恢复")
                elif replot_result == "failed":
                    recovery_failure = (
                        "曲线恢复失败，已停止自动套用布局", "error"
                    )
                elif replot_result == "empty":
                    current_vars = []
                    if hasattr(self.mw, "data") and self.mw.data is not None:
                        current_vars = list(self.mw.data.columns)
                    elif hasattr(self.mw, "loader") and hasattr(self.mw.loader, "var_names"):
                        current_vars = list(self.mw.loader.var_names)

                    manager = self.mw.plot_config_manager
                    decision = manager.auto_save_manager.prepare_auto_save(
                        current_vars, getattr(self.mw, "loader", None)
                    )
                    if decision.failed:
                        recovery_failure = (
                            "自动恢复失败：无法读取可用配置", "warn"
                        )
                    elif decision.should:
                        # 需求 §11.1：先 proposal，再 R8；确认才套用，取消
                        # 零副作用。ratio 只作为弹窗顶部警示，不再静默跳过。
                        config_to_apply = decision.config
                        snapshot_to_apply = decision.identity_snapshot
                        proposals = list(
                            getattr(decision, "proposals", ()) or ()
                        )
                        needs_confirm = any(
                            proposal.status != "exact"
                            for proposal in proposals
                        )
                        confirmed = True
                        if needs_confirm:
                            low_ratio = None
                            try:
                                from src.core.template_identity import (
                                    merge_demoted,
                                )

                                ratio, matched, unmatched = (
                                    manager.check_template_match(
                                        decision.config, current_vars
                                    )
                                )
                                ratio, _matched, _unmatched = merge_demoted(
                                    matched,
                                    unmatched,
                                    getattr(
                                        decision.identity_snapshot,
                                        "demoted",
                                        (),
                                    ),
                                )
                                if ratio < RATIO_RESET_PLOTS:
                                    low_ratio = ratio
                            except Exception:
                                logger.debug(
                                    "自动恢复匹配度计算失败", exc_info=True
                                )
                            confirmed, assignments = self._run_identity_dialog(
                                proposals,
                                getattr(self.mw, "loader", None),
                                subtitle=(
                                    f"自动恢复：当前数据 {len(current_vars)} 个变量"
                                    f" · 待确认 {len(proposals)} 条曲线"
                                ),
                                template_name="自动恢复",
                                low_match_ratio=low_ratio,
                            )
                            if self._window_going_away():
                                self._clear_identity_snapshot()
                                return
                            if confirmed:
                                from src.core.curve_proposal import (
                                    build_resolved_snapshot,
                                )

                                resolved = build_resolved_snapshot(
                                    getattr(decision, "raw_config", None)
                                    or decision.config,
                                    proposals,
                                    assignments or {},
                                    getattr(self.mw, "loader", None),
                                    base_snapshot=getattr(
                                        decision, "identity_snapshot", None
                                    ),
                                )
                                config_to_apply = resolved.config
                                snapshot_to_apply = resolved
                            else:
                                logger.info(
                                    "用户取消自动恢复身份确认，未做任何改动"
                                )
                        if confirmed:
                            success = manager.apply_config(
                                self.mw,
                                config_to_apply,
                                identity_snapshot=snapshot_to_apply,
                            )
                            if success:
                                logger.info(
                                    "自动恢复配置成功: %s", decision.reason
                                )
                                self._announce_auto_restore(
                                    config_to_apply,
                                    current_vars,
                                    identity_snapshot=snapshot_to_apply,
                                )
                            else:
                                recovery_failure = (
                                    "自动恢复失败：布局套用未完成", "warn"
                                )
                    else:
                        logger.info("不应用自动保存: %s", decision.reason)
        except Exception:
            logger.warning("加载收尾/自动恢复阶段异常（不影响 D1 披露）", exc_info=True)
            recovery_failure = ("自动恢复失败：加载收尾未完成", "warn")

        # D1 披露：源头乱码修复必须让用户知情（所有加载路径都汇到这里）。
        # 同一回调的播报会互相顶掉，失败与披露合并为一条，级别取失败。
        fffd_fixes = getattr(self.mw.loader, "fffd_unit_fixes", 0) or 0
        disclosure = (
            f"已推断修复 {fffd_fixes} 处单位乱码（°C，源文件导出时已丢失°字符）"
            if fffd_fixes else ""
        )
        messages = [
            message for message in (
                recovery_failure[0] if recovery_failure else "",
                empty_feedback[0] if empty_feedback else "",
                disclosure,
            ) if message
        ]
        if messages:
            level = "error" if recovery_failure and recovery_failure[1] == "error" else "warn"
            self.mw._broadcast("；".join(messages), level=level)
        for page in getattr(self.mw, "pages", ()):
            for container in getattr(page, "plot_widgets", ()):
                pw = getattr(container, "plot_widget", None)
                if _qt_alive(pw):
                    safe_qt_op(pw.notify_source_candidate, "数据重载")
        # R8 换数据入口（§11.1）：加载收尾全部完成后才弹，且只在存在不一致
        # 时出现；无快照时不建定时器（首载 / 非 MDF 路径零开销）。
        if getattr(self, "_reload_identity_snapshot", None) is not None:
            self._schedule_delayed(0, self._maybe_confirm_reload_identities)

    def _announce_auto_restore(
        self, config, current_vars, *, identity_snapshot=None
    ) -> None:
        """自动恢复也是套用了一套通道映射，文案交给 ``mw._announce_applied``。

        比率在这里现算而不是取放行判据的英文 reason；配置上面已经读过，
        这里不再读盘。身份匹配统计与套用复用同一快照。
        """
        from src.core.template_identity import (
            merge_demoted,
            resolve_identity_snapshot,
        )

        snapshot = identity_snapshot or resolve_identity_snapshot(
            config, getattr(self.mw, "loader", None)
        )
        config = snapshot.config
        ratio, matched, unmatched = (
            self.mw.plot_config_manager.check_template_match(config, current_vars)
        )
        ratio, _matched, unmatched = merge_demoted(
            matched, unmatched, snapshot.demoted
        )
        self.mw._announce_applied(
            "已自动恢复上次布局", ratio, unmatched,
            remapped=len(snapshot.remap), demoted=len(snapshot.demoted),
        )

    def _remember_last_open_dir(self, file_path: str):
        directory = os.path.dirname(file_path)
        if directory and os.path.isdir(directory):
            self.mw.load_state.last_open_dir = directory

    def _get_dialog_initial_directory(self) -> str:
        if self.mw.load_state.last_open_dir and os.path.isdir(
            self.mw.load_state.last_open_dir
        ):
            return self.mw.load_state.last_open_dir
        return self._default_system_directory()

    @staticmethod
    def _default_system_directory() -> str:
        """返回文件对话框的默认目录。

        注意：Windows 上不能使用 CLSID（如 "::{20D04FE0-...}"）作为
        QFileDialog 的 initial_dir，Qt 内部 QUrl::fromLocalFile() 会将其
        解析为畸形 URL "file::/"，导致 SHCreateItemFromParsingName 失败。
        统一使用 QStandardPaths 获取有效路径。
        """
        def _safe_location(location):
            try:
                return QStandardPaths.writableLocation(location)
            except AttributeError:
                return ""

        candidates: list[str | None] = [
            _safe_location(QStandardPaths.StandardLocation.HomeLocation),
            _safe_location(QStandardPaths.StandardLocation.DesktopLocation),
        ]
        # Windows 回退到系统盘根目录，Unix 回退到 /
        if sys.platform.startswith("win"):
            candidates.append(os.environ.get("SystemDrive", "C:") + os.sep)
        else:
            candidates.append(os.path.sep)

        for path in candidates:
            if path:
                return path
        return ""

    @staticmethod
    def _extract_file_extension(file_path: str) -> str | None:
        return extract_supported_extension(file_path)

    @staticmethod
    def _validate_load_parameters(
        file_path: str, desc_rows, sep, has_unit
    ) -> tuple[bool, str]:
        if not isinstance(file_path, str) or not file_path.strip():
            return False, "文件路径无效"
        if desc_rows is not None and (not isinstance(desc_rows, int) or desc_rows < 0):
            return False, "描述行数必须是非负整数"
        if sep is not None and (not isinstance(sep, str) or not sep):
            return False, "分隔符无效"
        if has_unit is not None and not isinstance(has_unit, bool):
            return False, "has_unit参数必须是布尔值"
        return True, ""

    def _load_sync(
        self,
        file_path: str,
        desc_rows: int | None = 0,
        sep: str = ",",
        has_unit: bool | None = True,
        encoding: str | None = None,
        sheet_name: str | None = None,
        is_excel: bool = False,
        is_reload: bool = False,
        db_paths: list[str] | None = None,
    ):
        FastDataLoader = _loader_class("FastDataLoader")
        MDFLazyLoader = _loader_class("MDFLazyLoader")

        if not is_excel:
            is_valid, error_msg = self._validate_load_parameters(
                file_path, desc_rows, sep, has_unit
            )
            if not is_valid:
                QMessageBox.critical(self.mw, "参数错误", error_msg)
                return False

        new_loader = None
        status = False

        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in (".mf4", ".mdf", ".dat"):
                new_loader = MDFLazyLoader(file_path)
            elif ext == ".blf":
                # 正常导入路径下 BLF 一律走后台线程（§5.4），这里保留同步
                # 入口只为给单测 / 脚本一个能直接拿到 loader 的等价通道。
                # 通道绑定 / 别名刻意不接线：生产路径在 :1273 已提前返回，
                # 走不到这里；接线只会制造第二份需要维护的传递链（评审 F8 #10）。
                from src.data.blf_loader import BLFLazyLoader

                if not db_paths:
                    QMessageBox.warning(
                        self.mw, "未选择数据库", BLF_TEXT_NO_DB_SELECTED
                    )
                    return False
                new_loader = BLFLazyLoader(file_path, db_paths=db_paths)
            elif ext in (".xlsx", ".xlsm") or is_excel:
                from src.data.excel_loader import ExcelDataLoader
                new_loader = ExcelDataLoader(
                    file_path,
                    sheet_name=sheet_name or 0,
                    desc_rows=desc_rows,
                    has_unit=has_unit,
                )
            else:
                new_loader = FastDataLoader(
                    file_path,
                    desc_rows=desc_rows,
                    sep=sep,
                    has_unit=has_unit,
                    encoding=encoding,
                )
            # 新 loader 成功 → 释放旧数据 → 应用新数据
            self._swap_loader(new_loader, is_reload=is_reload)
            status = True
            logger.info("文件加载完成: %s (%d 行)", file_path, new_loader.datalength)
        except MemoryError as e:
            QMessageBox.critical(self.mw, "内存不足", f"加载文件时内存不足: {str(e)}")
            logger.error("内存不足: %s", e)
            status = False
        except FileNotFoundError as e:
            QMessageBox.critical(self.mw, "文件未找到", f"无法找到文件: {str(e)}")
            logger.error("文件未找到: %s", e)
            status = False
        except PermissionError as e:
            QMessageBox.critical(self.mw, "权限错误", f"没有文件访问权限: {str(e)}")
            logger.error("权限错误: %s", e)
            status = False
        except Exception as e:
            QMessageBox.critical(self.mw, "读取失败", f"加载文件时发生错误: {str(e)}")
            logger.error("加载文件失败: %s", e, exc_info=True)
            status = False
        return status

    def _on_load_done(self, new_loader, file_path: str, load_version: int = -1, is_reload: bool = False):
        if load_version >= 0 and load_version != self.mw.load_state.data_version:
            logger.warning(
                "数据版本不匹配，丢弃过期加载结果 (expected=%d, got=%d)",
                self.mw.load_state.data_version, load_version,
            )
            if hasattr(new_loader, "release_memory"):
                new_loader.release_memory()
            return
        logger.info("后台加载完成: %s", file_path)

        # P0-3: _swap_loader → _apply_loader → replots_after_loading 链上任一异常
        # 都不得跳过解锁，否则 _is_loading_new_data / _reload_in_progress 永久卡死
        # （_end_data_reload 未执行 → safety timer 也不会启动，只能重启应用）。
        # 与同步路径（_load_file 的 finally: _end_data_reload()）保持一致。
        applied = True
        try:
            self._close_load_progress()
            # —— 释放旧数据 → 应用新 loader
            self._swap_loader(new_loader, is_reload=is_reload)
        except Exception as e:
            applied = False
            logger.error("应用后台加载结果失败: %s", e, exc_info=True)
            QMessageBox.critical(self.mw, "读取失败", f"应用数据时发生错误: {str(e)}")
        finally:
            self._settle_load(
                is_reload=is_reload,
                applied=applied,
                end_failure_feedback=(not applied),
            )
        if not applied:
            return
        # 延迟到下一个事件循环，确保 paint 事件先处理，避免 UI 半成品白屏
        self._schedule_delayed(
            0, lambda: self._post_load_actions(file_path, is_reload=is_reload)
        )

    def _on_load_error(self, msg):
        logger.error("后台加载失败: %s", msg)
        # R4（§7）：失败路径清理身份快照
        self._clear_identity_snapshot()
        # P1-C（对齐 _on_blf_error / _on_load_done）：收口段自身抛异常
        # （控件已销毁、弹窗失败等）也不得跳过解锁，否则 _is_loading_new_data /
        # _reload_in_progress 永久卡死，只能重启应用。
        try:
            self._close_load_progress()
            self.mw.end_load_feedback(f"加载失败：{msg}", level="error")
            QMessageBox.critical(self.mw, "读取失败", msg)
        finally:
            self._settle_load(
                is_reload=False,
                applied=False,
                clear_snapshot=True,
                end_failure_feedback=False,
            )

    def _swap_loader(self, new_loader, is_reload: bool = False):
        """释放旧数据并应用新 loader（同步/异步路径共用）

        撤销栈在此清空（而非在 ``_load_file`` 开头）：
        导入流程在真正替换数据前有多个**可取消**交互 —— CAN 选库弹窗、
        Excel 选表弹窗。早前把清栈放在 ``_load_file`` 开头，会让用户在
        弹窗点「取消」后，撤销历史已被清空而数据并未替换：既无法撤销回
        导入前状态，也没有任何提示。

        这里与 ``_release_old_data`` 同处 —— 后者的契约是「仅在新 loader
        成功后调用」，此处正是「数据真正被替换」的唯一收敛点（同步与
        异步加载路径都经由 ``_swap_loader``）。
        """
        self._release_old_data()
        self._clear_undo_stack("重新加载数据" if is_reload else "导入数据")
        self.mw.loader = new_loader
        self._apply_loader(is_reload=is_reload)

    def _apply_loader(self, is_reload: bool = False):
        self.mw.var_names = self.mw.loader.var_names
        self.mw.units = self.mw.loader.units
        self.mw.time_channels_infos = self.mw.loader.time_channels_info
        self.mw.data_validity = self.mw.loader.df_validity
        self.mw.data = self.mw.loader.df

        source_index: dict = {}
        get_source_index = getattr(self.mw.loader, "get_source_index", None)
        if callable(get_source_index):
            try:
                source_index = get_source_index() or {}
            except Exception:
                logger.debug("获取来源索引失败", exc_info=True)
        self.mw.list_widget.populate(
            self.mw.var_names,
            self.mw.units,
            self.mw.data_validity,
            loader=self.mw.loader,
            source_index=source_index,
        )
        reconcile_filter = getattr(self.mw, "reconcile_source_filter", None)
        if callable(reconcile_filter):
            reconcile_filter(source_index)

        if self.mw.placeholder_label.parent():
            self.mw.placeholder_label.setParent(None)

        # 有有效数据后才允许新建绘图页（决策 D-D）
        plot_tabs = getattr(self.mw, "plot_tabs", None)
        if plot_tabs is not None:
            plot_tabs.set_new_page_enabled(self._has_valid_data)

        if not self.mw.plot_widgets:
            self.mw.layout_manager.create_subplots_matrix(
                self.mw._plot_row_max_default, self.mw._plot_col_max_default
            )
            self.mw.layout_manager.set_plots_visible(
                self.mw._plot_row_current, self.mw._plot_col_current
            )

        for container in self._iter_all_containers():
            widget = container.plot_widget
            widget.data = self.mw.loader.df
            widget.units = self.mw.loader.units
            widget.time_channels_info = self.mw.loader.time_channels_info
            widget.time_column_name = self.mw.loader.time_column_name
            widget.time_axis_label = self.mw.loader.time_axis_label
            widget.update_x_axis_label()

        self.mw.cursor_sync_manager._compute_baseline_density()
        self.mw.cursor_sync_manager._sync_min_xrange()
        # BLF：banner 与「CAN 数据库…」按钮跟数据源走（非 BLF 时自动隐去）
        self._update_can_db_ui()

        # R4（§7）：新 loader 已挂上，先把旧曲线键按身份推荐改写，再交给
        # replots 统一重建（不另写第二套重建逻辑）。
        self._prepare_reload_identity_remap()
        identity_no_revive = self._reload_no_revive_map()

        # v5.11: reload 场景下跳过 pin 状态重置，保留 _restore_cursor_state_after_reload 恢复的 cursor 状态
        try:
            self._last_replot_result = (
                self.mw.cursor_sync_manager.replots_after_loading(
                    skip_pin_reset=is_reload,
                    no_revive=identity_no_revive,
                )
            )
        except Exception:
            self._last_replot_result = "failed"
            raise
        finally:
            # 失败 / 0 行数据没有可重映射的对象：快照就地清理，避免跨加载残留
            if (
                self._last_replot_result == "failed"
                or getattr(self.mw.loader, "datalength", 0) == 0
            ):
                self._clear_identity_snapshot()

        # 数据表 / 暂存区旁路同步必须在 update_data / revalidate 之前改写旧名
        self._apply_reload_bypass_remap()

        # 曲线暂存区 revalidate 必须挂调用方：replots_after_loading 自身
        # 在 datalength==0 时早退（cursor_sync_manager），挂在方法内会漏掉
        # 「空数据 → 全部置灰」。BLF 取消恢复路径（_restore_curves_after_abort）
        # 数据未变，刻意不挂。
        shelf_if_open = getattr(self.mw, "curve_shelf_if_open", None)
        if callable(shelf_if_open):
            shelf = shelf_if_open()
            if shelf is not None:
                try:
                    newly_stale = shelf.revalidate_against_loader(self.mw.loader)
                except Exception:
                    logger.debug("刷新曲线暂存区失效状态失败", exc_info=True)
                else:
                    if newly_stale:
                        show = getattr(self.mw, "_show_status_message", None)
                        if callable(show):
                            from src.ui.transfer_broadcast import stale_message

                            show(stale_message(newly_stale))

        self._refresh_table_dialog(self.mw.loader)

        # 就地更新打开的绘图变量编辑器（搜索栏数据源）：
        # 编辑器为非模态多实例（不能用单例模式），逐个通知；
        # 单个失效实例（plot_widget 已销毁）在 refresh_data_source 内静默跳过，
        # 不阻断其他实例的更新。
        from src.ui.plot_variable_editor import PlotVariableEditorDialog

        for editor in self.mw.findChildren(PlotVariableEditorDialog):
            try:
                editor.refresh_data_source()
            except Exception:
                logger.debug("更新绘图变量编辑器数据源失败", exc_info=True)

        # 就地刷新变量信息窗口（单例）：用新 loader 重建所有页面的元数据快照
        # 并重新提交统计。新数据中不存在的变量保留标签页但标注失效。
        # 窗口未打开过时 _instance 为 None，函数内部直接返回，无额外开销。
        from src.ui.dialogs.variable_info_dialog import VariableInfoDialog

        try:
            VariableInfoDialog.refresh_after_reload(self.mw.loader)
        except Exception:
            logger.debug("刷新变量信息窗口失败", exc_info=True)

        source_active = getattr(self.mw, "_source_filter_active", None)
        if (
            self.mw.filter_input.text()
            or self.mw.unit_filter_input.text()
            or (callable(source_active) and source_active())
        ):
            self.mw.cursor_sync_manager.filter_variables()
        if self.mw.mark_region_btn.isChecked():
            # 曲线原位重建（同名换文件/reload）时 region 钉在旧数据坐标：
            # 先校验域再刷统计，否则域错位时 count=0 的错误统计直接进表
            self.mw.layout_manager.revalidate_mark_region_domain()
            self.mw.layout_manager.request_mark_stats_refresh(immediate=True)
