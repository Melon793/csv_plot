"""非模态、单实例导出工作台外壳；画布与导出能力按阶段接入。"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QDateTime, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QKeySequence,
    QShortcut,
)

from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
)

from src.core.export_models import (
    LINE_WIDTH_SCALE_DEFAULT,
    TEXT_SCALE_DEFAULT,
    CanvasSpec,
    ExportSnapshot,
    ExportScope,
    OutputFormat,
    Size2D,
)
from src.core.export_settings import (
    ExportPreferences,
    export_preferences_to_json,
    parse_export_preferences,
)
from src.core.settings import AppSettings, ConfigKey
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.text_scale_card import line_width_tier_label
from src.ui.export.canvas_view import CanvasView
from src.ui.export.output_panel import OutputPanel
from src.ui.export.popover import Popover, PopoverGroup
from src.ui import window_placement
from src.ui.export.ribbon import COPY_TOOLTIP, ExportRibbon
from src.ui.theme import TEXT_SECONDARY


def _value(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAccessibleName(text)
    return label


class ExportWorkbench(QWidget):
    """无 parent 的 Qt.Tool；关闭只结束会话并隐藏，不删除外壳。"""

    close_requested = Signal()
    refresh_requested = Signal()
    export_requested = Signal()
    copy_requested = Signal()
    export_cancel_requested = Signal()
    open_export_requested = Signal(str)
    export_location_requested = Signal(str)

    stale_keep_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("导出工作台")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowMinMaxButtonsHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setWindowModality(Qt.WindowModality.NonModal)
        # 首次定位状态：service 在 show 前用真实主窗口宿主调用
        # ensure_initial_placement；直接构造 show() 时由 showEvent 主屏兜底。
        self._initial_placement_done = False
        available = self._available_geometry()
        self.setMinimumSize(
            min(640, max(1, int(available.width()))),
            min(480, max(1, int(available.height()))),
        )
        self.resize(*self._default_size(available))

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.ribbon = ExportRibbon(self)
        self.ribbon.refresh_requested.connect(self.refresh_requested.emit)
        self.ribbon.fit_button.clicked.connect(self._fit_preview)
        self.ribbon.zoom_out_button.clicked.connect(self._zoom_out_preview)
        self.ribbon.zoom_in_button.clicked.connect(self._zoom_in_preview)
        self.ribbon.zoom_percent_button.clicked.connect(self._show_zoom_menu)
        self.ribbon.checker_button.clicked.connect(self._toggle_checker)
        self.ribbon.export_button.clicked.connect(self.export_requested.emit)
        self.ribbon.copy_button.clicked.connect(self._on_copy_button_clicked)
        self.ribbon.canvas_menu_button.clicked.connect(self._toggle_canvas_popover)
        self.ribbon.text_scale_button.clicked.connect(
            self._toggle_text_scale_popover
        )
        self.ribbon.export_menu_button.clicked.connect(self._toggle_export_popover)
        root.addWidget(self.ribbon.top_bar)

        self.snapshot_value = QLabel("尚未捕获快照", self)
        self.snapshot_value.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.snapshot_value.setAccessibleName("快照状态")
        self.ribbon.top_bar.left_layout.addWidget(self.snapshot_value)

        self.stale_bar = QFrame(self)
        self.stale_bar.setFrameShape(QFrame.Shape.NoFrame)
        stale_layout = QVBoxLayout(self.stale_bar)
        stale_layout.setContentsMargins(12, 6, 12, 6)
        self.stale_label = _value("源视图已变化")
        stale_layout.addWidget(self.stale_label)
        stale_actions = QHBoxLayout()
        self.stale_refresh_button = QPushButton("刷新快照", self.stale_bar)
        self.stale_refresh_button.clicked.connect(self.refresh_requested.emit)
        self.stale_keep_button = QPushButton("保留旧快照继续导出", self.stale_bar)
        self.stale_keep_button.clicked.connect(self.stale_keep_requested.emit)
        stale_actions.addWidget(self.stale_refresh_button)
        stale_actions.addWidget(self.stale_keep_button)
        stale_actions.addStretch(1)
        stale_layout.addLayout(stale_actions)
        self.stale_bar.hide()
        root.addWidget(self.stale_bar)

        self.canvas_host = QFrame(self)
        self.canvas_host.setFrameShape(QFrame.Shape.NoFrame)
        self.canvas_host.setAutoFillBackground(True)
        palette = self.canvas_host.palette()
        palette.setColor(self.canvas_host.backgroundRole(), QColor("#F7F8FA"))
        self.canvas_host.setPalette(palette)
        self.canvas_layout = QVBoxLayout(self.canvas_host)
        self.canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas_empty = QWidget(self.canvas_host)
        empty_layout = QVBoxLayout(self.canvas_empty)
        empty_layout.setContentsMargins(0, 0, 0, 0)
        empty_layout.setSpacing(10)
        self.canvas_message = _value("尚未捕获可导出的快照")
        self.canvas_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_refresh_button = QPushButton("刷新快照", self.canvas_empty)
        self.canvas_refresh_button.clicked.connect(self.refresh_requested.emit)
        empty_layout.addStretch(1)
        empty_layout.addWidget(
            self.canvas_message, 0, Qt.AlignmentFlag.AlignHCenter
        )
        empty_layout.addWidget(
            self.canvas_refresh_button, 0, Qt.AlignmentFlag.AlignHCenter
        )
        empty_layout.addStretch(1)
        self.canvas_layout.addWidget(self.canvas_empty, 1)
        self.canvas_view: CanvasView | None = None
        root.addWidget(self.canvas_host, 1)

        self.canvas_panel = CanvasPanel(self)
        self.canvas_panel.spec_changed.connect(self._on_canvas_spec_changed)
        self.canvas_panel.preview_checker_changed.connect(self._on_checker_changed)
        self.canvas_panel.preview_dark_changed.connect(self._on_dark_preview_changed)
        self.canvas_panel.text_scale_step_requested.connect(self._step_text_scale)
        self.canvas_panel.text_scale_reset_requested.connect(self._reset_text_scale)
        self.canvas_panel.line_width_scale_requested.connect(
            self._set_line_width_scale
        )
        canvas_body = QWidget(self)
        canvas_body_layout = QVBoxLayout(canvas_body)
        canvas_body_layout.setContentsMargins(0, 0, 0, 0)
        canvas_body_layout.setSpacing(8)
        canvas_body_layout.addWidget(self.canvas_panel)
        # 380：方案 B 三卡结构下的内容宽度；范围只读文案挂在标题行副标题。
        self.canvas_popover = Popover(
            self,
            width=380,
            title="画布",
            subtitle=self.canvas_panel.scope_label,
        )
        self.canvas_popover.set_content(canvas_body)

        # 字号/线宽浮层：内容是画布面板创建的卡片；高度按内容自适应。
        self.text_scale_popover = Popover(self, width=380, title="字号/线宽")
        self.text_scale_popover.set_content(self.canvas_panel.text_scale_card)

        self.output_panel = OutputPanel(self)
        self.output_panel.open_requested.connect(self.open_export_requested.emit)
        self.output_panel.location_requested.connect(
            self.export_location_requested.emit
        )
        self.output_panel.dpi_changed.connect(self._on_output_dpi_changed)
        self.output_panel.format_changed.connect(self._on_output_format_changed)
        self.output_panel.elements_changed.connect(self._on_output_elements_changed)
        self.export_popover = Popover(self, width=360, title="导出")
        self.export_popover.set_content(self.output_panel)
        dialog = self.output_panel.elements_dialog
        dialog.setParent(self, dialog.windowFlags())
        self.export_popover.add_owned_window(dialog)

        self.popovers = PopoverGroup(self)
        for popover in (
            self.canvas_popover,
            self.text_scale_popover,
            self.export_popover,
        ):
            self.popovers.add(popover)

        self._export_busy = False
        self._cancel_action: str | None = None
        self._stale = False
        self._refresh_enabled = True
        self._canvas_panel_enabled_before_busy = self.canvas_panel.isEnabled()
        self._badge_base = "尚未捕获快照"
        self._restore_canvas_preferences = True
        self._initial_preferences = ExportPreferences()
        self._loading_export_preferences = True
        self._load_export_preferences()
        self._loading_export_preferences = False
        self._refresh_export_availability()
        self._update_export_label()
        self._set_checker(self.canvas_panel.preview_checker.isChecked())

        self.status_bar = QStatusBar(self)
        self.status_bar.setSizeGripEnabled(False)
        # 提示与后续状态消息共用同一条临时消息通道：QStatusBar 只在普通控件
        # 当前可见时才隐藏它，若用 addWidget 的 QLabel 承载提示，窗口隐藏期间
        # 设置 showMessage 会被跳过隐藏，显示后两层文字叠画。
        self.status_bar.showMessage("样式与当前视图一致，版式按导出画布重新排版")
        # 画布物理尺寸读数常驻状态栏右下：顶栏「画布」按钮只留比例名。
        # 用 permanent widget——showMessage 的临时消息不会盖掉它。
        self.size_readout = QLabel("", self)
        self.size_readout.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.size_readout.setAccessibleName("画布尺寸")
        self.status_bar.addPermanentWidget(self.size_readout)
        root.addWidget(self.status_bar)
        self._set_preview_enabled(False)
        self._sync_canvas_button()
        self._setup_shortcuts()
        self._apply_narrow_layout()
        self._sync_text_scale_controls()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_narrow_layout()

    def _apply_narrow_layout(self) -> None:
        narrow = self.width() < 720
        self.snapshot_value.setVisible(not narrow)
        # 字号/线宽的说明在固定宽度的浮层里，窄窗不再需要收起。

    @staticmethod
    def _available_geometry() -> QRect:
        return window_placement.available_rect_for_widget(None)

    @staticmethod
    def _default_size(available: QRect | None = None) -> tuple[int, int]:
        if available is None:
            available = ExportWorkbench._available_geometry()
        width = min(
            int(available.width()),
            max(min(640, int(available.width())), int(available.width() * 0.85)),
        )
        height = min(
            int(available.height()),
            max(min(480, int(available.height())), int(available.height() * 0.85)),
        )
        return max(1, width), max(1, height)

    def ensure_initial_placement(self, host: QWidget | None = None) -> None:
        """首次打开时按宿主（主窗口）所在屏幕定位并计算默认尺寸。

        只在首次调用生效：后续同一工作台对象隐藏/重开保留用户移动后的
        位置；重置通过重建对象（_reset_for_tests）完成。
        """
        if self._initial_placement_done:
            # 保留仍在有效屏内的用户位置；若隐藏期间拔掉原屏幕则拉回现存屏。
            window_placement.ensure_window_on_screen(self, host)
            return
        available = window_placement.available_rect_for_widget(host)
        # 有宿主按宿主屏幕、无宿主按主屏兜底，统一重算最小/默认尺寸并居中
        self.setMinimumSize(
            min(640, max(1, int(available.width()))),
            min(480, max(1, int(available.height()))),
        )
        self.resize(*self._default_size(available))
        window_placement.center_window_on_parent(self, host)
        self._initial_placement_done = True

    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if not self._initial_placement_done:
            # 直接构造并 show() 的兜底（无宿主按主屏居中）
            self.ensure_initial_placement(None)
        else:
            window_placement.ensure_window_on_screen(self, None)
        super().showEvent(event)

    def _setup_shortcuts(self) -> None:
        self._shortcuts: list[QShortcut] = []

        def add(sequence, handler) -> None:
            shortcut = QShortcut(sequence, self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(handler)
            self._shortcuts.append(shortcut)

        add(QKeySequence.StandardKey.ZoomIn, self._shortcut_zoom_in)
        add(QKeySequence.StandardKey.ZoomOut, self._shortcut_zoom_out)
        add(QKeySequence("Ctrl+0"), self._shortcut_fit)
        add(QKeySequence("Ctrl+I"), self._shortcut_canvas_popover)

    @staticmethod
    def _is_editing_text() -> bool:
        focus = QApplication.focusWidget()
        return isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit))

    def _shortcuts_allowed(self) -> bool:
        return not self._is_editing_text() and not self._export_busy

    def _shortcut_zoom_in(self) -> None:
        if self._shortcuts_allowed():
            self._zoom_in_preview()

    def _shortcut_zoom_out(self) -> None:
        if self._shortcuts_allowed():
            self._zoom_out_preview()

    def _shortcut_fit(self) -> None:
        if self._shortcuts_allowed():
            self._fit_preview()

    def _shortcut_canvas_popover(self) -> None:
        if self._shortcuts_allowed():
            self._toggle_canvas_popover()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.key() == Qt.Key.Key_Escape:
            if not self._is_editing_text():
                self.popovers.close_all()
            event.accept()
            return
        super().keyPressEvent(event)

    def _toggle_canvas_popover(self) -> None:
        self.popovers.toggle(
            self.canvas_popover, self.ribbon.canvas_menu_button
        )

    def _toggle_text_scale_popover(self) -> None:
        self.popovers.toggle(
            self.text_scale_popover, self.ribbon.text_scale_button
        )

    def _toggle_export_popover(self) -> None:
        self.popovers.toggle(
            self.export_popover, self.ribbon.export_menu_button, align="right"
        )

    def _sync_canvas_button(self) -> None:
        spec = self.canvas_panel.canvas_spec
        if self.canvas_view is None or spec is None:
            self.ribbon.canvas_menu_button.set_label("画布")
        else:
            # 顶栏只留比例名；精确尺寸属于详情，常驻状态栏右下。
            self.ribbon.canvas_menu_button.set_label(
                self.canvas_panel.preset_combo.currentText()
            )
        self._sync_size_readout()

    def _sync_size_readout(self) -> None:
        """状态栏右下的画布尺寸读数；与浮层摘要同源，避免两处口径漂移。"""

        spec = self.canvas_panel.canvas_spec
        if self.canvas_view is None or spec is None:
            self.size_readout.setText("")
            return
        preset = self.canvas_panel.preset_combo.currentText()
        unit = self.canvas_panel.unit_combo.currentText()
        width = self.canvas_panel.width_spin.value()
        height = self.canvas_panel.height_spin.value()
        self.size_readout.setText(
            f"{preset} · {width:.2f} × {height:.2f} {unit}"
        )

    def _load_export_preferences(self) -> None:
        raw = AppSettings().get_value(ConfigKey.EXPORT_WORKBENCH_PREFERENCES, "")
        preferences = parse_export_preferences(raw)
        self._initial_preferences = preferences
        self._initial_preset = preferences.preset
        self._initial_background = preferences.background
        self.output_panel.load_format(preferences.format.value)
        self.output_panel.load_dpi(preferences.dpi)
        self.output_panel.load_include_elements(preferences.include_elements)
        self.output_panel.set_budget(preferences.budget)

    def _save_export_preferences(self, *_args) -> None:
        if self._loading_export_preferences:
            return
        spec = self.canvas_spec
        if spec is not None:
            self._initial_preferences = ExportPreferences(
                format=self.output_panel.format,
                dpi=self.output_panel.dpi,
                preset=spec.preset,
                background=spec.background,
                layout_mode=spec.layout_mode,
                unit=spec.unit,
                canvas_width_mm=spec.size.width_mm,
                canvas_height_mm=spec.size.height_mm,
                margin_mm=spec.margin_mm,
                ratio_locked=spec.ratio_locked,
                scale_styles=spec.scale_styles,
                text_scale=spec.text_scale,
                line_width_scale=spec.line_width_scale,
                include_elements=self.output_panel.include_elements,
                budget=self.output_panel.budget,
            )
        preferences = replace(
            self._initial_preferences,
            format=self.output_panel.format,
            dpi=self.output_panel.dpi,
            include_elements=self.output_panel.include_elements,
            budget=self.output_panel.budget,
        )
        settings = AppSettings()
        settings.set_value(
            ConfigKey.EXPORT_WORKBENCH_PREFERENCES,
            export_preferences_to_json(preferences),
        )
        if settings.sync() is False:
            self.status_bar.showMessage("设置未能写入；本次修改仅在当前会话生效")

    def _on_output_dpi_changed(self, _dpi: float) -> None:
        self._update_export_label()
        self._save_export_preferences()
        self._refresh_export_availability()

    def _on_output_format_changed(self, _format) -> None:
        self._update_export_label()
        self._save_export_preferences()
        self._refresh_export_availability()

    def _update_export_label(self) -> None:
        if self.output_panel.format == OutputFormat.SVG:
            text = "导出 SVG"
        else:
            text = f"导出 PNG · {self.output_panel.dpi:g} DPI"
        self.ribbon.export_button.set_label(text)

    def _on_output_elements_changed(
        self,
        include_elements: frozenset[str],
        hidden_cursors: frozenset[tuple[str, str]],
        hidden_regions: frozenset[tuple[str, int]],
    ) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_element_visibility(
                include_elements,
                hidden_cursors,
                hidden_regions,
            )
        self._save_export_preferences()

    def _refresh_export_availability(self) -> None:
        self._sync_copy_button()
        self.ribbon.export_button.setEnabled(
            self.canvas_view is not None
            and not self._export_busy
            and not self._stale
            and self.output_panel.can_export
        )
        self.ribbon.export_menu_button.setEnabled(not self._export_busy)

    def _sync_copy_button(self) -> None:
        """主按钮启用态：取消态恒可点，其余按「可复制」条件判定。"""

        if self._cancel_action is not None:
            # 取消态必须可点，否则用户无从中止正在进行的任务。
            self.ribbon.copy_button.setEnabled(True)
            return
        self.ribbon.copy_button.setEnabled(
            self.canvas_view is not None
            and not self._export_busy
            and not self._stale
            and self.output_panel.can_copy
        )

    def _on_copy_button_clicked(self) -> None:
        """主按钮双角色：空闲时发起复制，取消态下中止当前任务。"""

        if self._cancel_action is not None:
            self.export_cancel_requested.emit()
            return
        self.copy_requested.emit()

    def set_cancel_action(self, action: str | None) -> None:
        """把主按钮原位切成「取消X」；action 为 None 时复原成「复制」。

        取消入口刻意不放状态栏：状态栏里插控件会被顶高，中心画布随之缩小
        又变大。顶栏行高固定 44pt，换字不换尺寸，画布不受影响。
        """

        if self._cancel_action == action:
            return
        self._cancel_action = action
        if action is None:
            self.ribbon.copy_button.set_label("复制")
            self.ribbon.copy_button.setToolTip(COPY_TOOLTIP)
            self.ribbon.copy_button.setAccessibleName(f"复制。{COPY_TOOLTIP}")
        else:
            tooltip = f"取消正在进行的{action}"
            self.ribbon.copy_button.set_label(f"取消{action}")
            self.ribbon.copy_button.setToolTip(tooltip)
            self.ribbon.copy_button.setAccessibleName(f"取消{action}。{tooltip}")
        self._sync_copy_button()

    @property
    def export_busy(self) -> bool:
        return self._export_busy

    def set_export_busy(self, busy: bool) -> None:
        was_busy = self._export_busy
        self._export_busy = busy
        if busy and not was_busy:
            # 记住进入忙碌前的启用态：无快照时面板本就禁用，导出结束不能
            # 无条件恢复成可用。
            self._canvas_panel_enabled_before_busy = self.canvas_panel.isEnabled()
            self.canvas_panel.setEnabled(False)
        elif not busy and was_busy:
            self.canvas_panel.setEnabled(self._canvas_panel_enabled_before_busy)
        if self.canvas_view is not None:
            self.canvas_view.setEnabled(not busy)
        if busy and not was_busy:
            # 只在进入忙碌态时快照刷新可用性：start_export 期间会重复置忙，
            # 若每次都读按钮状态，第二次读到的是已禁用值，导出结束后刷新
            # 按钮会永久保持禁用。
            self.popovers.close_all()
            self._refresh_enabled = self.ribbon.refresh_button.isEnabled()
        self.ribbon.refresh_button.setEnabled(
            self._refresh_enabled and not busy
        )
        self._sync_text_scale_controls()
        self.ribbon.canvas_menu_button.setEnabled(not busy)
        self.ribbon.export_menu_button.setEnabled(not busy)
        self.output_panel.set_busy(busy)
        self._refresh_export_availability()

    def set_last_export(self, path: str, *, succeeded: bool) -> None:
        self.output_panel.set_last_result(path, visible=succeeded)

    def default_export_name(self, ranges: dict[str, tuple[float, ...]]) -> str:
        stamp = QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
        if not ranges:
            return f"CSVPlot_{stamp}.png"
        plot_id, values = next(iter(ranges.items()))
        suffix = (
            f"{plot_id}_X{values[0]:g}-{values[1]:g}_Y{values[2]:g}-{values[3]:g}"
        )
        if len(ranges) > 1:
            suffix += f"_+{len(ranges) - 1}"
        return f"CSVPlot_{stamp}_{suffix}.png"

    @property
    def canvas_spec(self) -> CanvasSpec | None:
        return self.canvas_panel.canvas_spec

    def _step_text_scale(self, delta: float) -> None:
        if self._export_busy:
            return
        spec = self.canvas_panel.canvas_spec
        if spec is None or not spec.scale_styles:
            return
        self.canvas_panel.set_text_scale(spec.text_scale + delta)

    def _set_line_width_scale(self, value: float) -> None:
        if self._export_busy:
            return
        self.canvas_panel.set_line_width_scale(value)

    def _reset_text_scale(self) -> None:
        if self._export_busy:
            return
        spec = self.canvas_panel.canvas_spec
        if spec is None or not spec.scale_styles:
            return
        self.canvas_panel.set_text_scale(TEXT_SCALE_DEFAULT)

    def _sync_text_scale_controls(self) -> None:
        spec = self.canvas_panel.canvas_spec
        has_canvas = self.canvas_view is not None and spec is not None
        card = self.canvas_panel.text_scale_card
        # 无快照时卡片内容不可用（没有画布就没有倍率概念），入口按钮同步禁用。
        card.setVisible(has_canvas)
        card.sync_state(
            has_canvas=has_canvas,
            scale_styles=bool(spec.scale_styles) if spec is not None else True,
            scale=spec.text_scale if spec is not None else TEXT_SCALE_DEFAULT,
            line_width_scale=(
                spec.line_width_scale
                if spec is not None
                else LINE_WIDTH_SCALE_DEFAULT
            ),
            busy=self._export_busy,
        )
        self.ribbon.text_scale_button.setEnabled(
            has_canvas and not self._export_busy
        )
        self.ribbon.text_scale_button.set_label(
            self._text_scale_button_text(spec, has_canvas=has_canvas)
        )

    @staticmethod
    def _text_scale_button_text(
        spec: CanvasSpec | None, *, has_canvas: bool
    ) -> str:
        """顶栏「字号/线宽」按钮文案。

        带当前字号倍率；线宽偏离标准档时补上档位名（默认档不占顶栏宽度）；
        固定 96DPI 态标「固定」。
        """

        if not has_canvas or spec is None:
            return "字号/线宽"
        if not spec.scale_styles:
            return "字号/线宽 · 固定"
        text = f"字号/线宽 · {round(spec.text_scale * 100)}%"
        # 线宽档位只在偏离标准时出现：默认档不占顶栏宽度。
        tier = line_width_tier_label(spec.line_width_scale)
        if tier != "标准":
            text = f"{text} · {tier}"
        return text

    def set_scope(self, scope: ExportScope) -> None:
        self.canvas_panel.set_scope(scope)

    def set_snapshot_state(
        self,
        message: str,
        *,
        revision: int | None = None,
        refresh_enabled: bool = True,
        snapshot: ExportSnapshot | None = None,
    ) -> None:
        self._stale = False
        self.stale_bar.hide()
        self._refresh_enabled = refresh_enabled
        self.ribbon.refresh_button.setEnabled(
            refresh_enabled and not self._export_busy
        )
        if revision is None or snapshot is None:
            self._clear_canvas()
            self._badge_base = "尚未捕获快照"
            self._set_badge(self._badge_base)
            self.canvas_message.setText(f"{message}\n\n刷新可重新尝试捕获。")
        else:
            self._show_snapshot(snapshot)
            if snapshot.scope == ExportScope.VISIBLE_PAGE:
                self._badge_base = f"可见页 · 第 {revision} 版"
            else:
                self._badge_base = f"当前子图 · 第 {revision} 版"
            self._set_badge(self._badge_base)
        self.status_bar.showMessage(message)

    def _set_badge(self, text: str, *, stale: bool = False) -> None:
        self.snapshot_value.setText(text)
        color = "#B7791F" if stale else TEXT_SECONDARY
        self.snapshot_value.setStyleSheet(f"color: {color};")

    def annotate_badge(self, note: str, *, stale: bool = False) -> None:
        """在既有「范围 · 第 N 版」前缀后追加状态说明。"""

        self._set_badge(f"{self._badge_base} · {note}", stale=stale)

    def set_refresh_available(self, available: bool) -> None:
        """按忙碌态缓存刷新可用性，避免导出中被子系统直接启用。"""

        self._refresh_enabled = bool(available)
        self.ribbon.refresh_button.setEnabled(
            self._refresh_enabled and not self._export_busy
        )

    def set_stale(self, reasons: tuple[str, ...]) -> None:
        self._stale = True
        self.stale_refresh_button.show()
        self.stale_keep_button.show()
        self.stale_label.setText(
            f"源视图已变化（{'、'.join(reasons) or '源状态'}）。"
            "请刷新快照，或保留旧快照继续导出。"
        )
        self.stale_bar.show()
        if self.canvas_view is not None:
            self._set_badge(self._badge_base + " · 已过期", stale=True)
        self._refresh_export_availability()

    def keep_stale_snapshot(self) -> None:
        self._stale = False
        self.stale_label.setText(
            "正在使用旧快照：源视图已变化，当前预览与导出内容不会自动更新。"
        )
        self.stale_refresh_button.hide()
        self.stale_keep_button.hide()
        self.stale_bar.show()
        if self.canvas_view is not None:
            self._set_badge(self._badge_base + " · 旧快照", stale=True)
        self._refresh_export_availability()

    def _show_snapshot(self, snapshot: ExportSnapshot) -> None:
        spec = self.canvas_panel.sync_snapshot(snapshot)
        if self._restore_canvas_preferences:
            preferences = self._initial_preferences
            self.canvas_panel.apply_export_preferences(
                preset=preferences.preset,
                background=preferences.background,
                canvas_size=Size2D(
                    preferences.canvas_width_mm,
                    preferences.canvas_height_mm,
                ),
                unit=preferences.unit,
                ratio_locked=preferences.ratio_locked,
                margin_mm=preferences.margin_mm,
                layout_mode=preferences.layout_mode,
                scale_styles=preferences.scale_styles,
                text_scale=preferences.text_scale,
                line_width_scale=preferences.line_width_scale,
            )
            self._restore_canvas_preferences = False
            spec = self.canvas_panel.canvas_spec
        self.output_panel.set_canvas(spec)
        self.output_panel.set_snapshot(snapshot)
        if self.canvas_view is None:
            view = CanvasView(snapshot, spec, self.canvas_host)
            view.frame_edited.connect(self.canvas_panel.set_frame)
            view.zoom_changed.connect(self._on_zoom_changed)
            self.canvas_layout.insertWidget(0, view, 1)
            self.canvas_view = view
            self._on_zoom_changed(view.zoom_label())
        elif self.canvas_view.snapshot is snapshot:
            self.canvas_view.set_canvas(spec)
        else:
            self.canvas_view.replace_snapshot(snapshot, spec)
        self.canvas_view.set_element_visibility(
            self.output_panel.include_elements,
            self.output_panel.hidden_cursors,
            self.output_panel.hidden_regions,
        )
        self.canvas_empty.hide()
        self._set_preview_enabled(True)
        self._sync_canvas_button()
        self._on_checker_changed(self.canvas_panel.preview_checker.isChecked())
        self._on_dark_preview_changed(self.canvas_panel.preview_dark.isChecked())
        self._refresh_export_availability()

    def reset_canvas_frame(self) -> None:
        """换源时丢掉旧会话的手工版框（工作台对外入口）。"""
        self.canvas_panel.reset_frame()

    def dispose_preview(self) -> None:
        """对外清理入口：同步销毁预览场景并复位工作台预览态。"""
        self._clear_canvas()

    def _clear_canvas(self) -> None:
        view = self.canvas_view
        self.canvas_view = None
        if view is not None:
            view.dispose()
            self.canvas_layout.removeWidget(view)
            view.deleteLater()
        self.popovers.close_all()
        self.canvas_empty.show()
        self.canvas_panel.clear_snapshot()
        self.output_panel.set_canvas(None)
        self.output_panel.set_snapshot(None)
        self.output_panel.reset_session_state()
        self._set_preview_enabled(False)
        self._sync_canvas_button()
        self._refresh_export_availability()

    def _set_preview_enabled(self, enabled: bool) -> None:
        for button in (
            self.ribbon.zoom_out_button,
            self.ribbon.zoom_percent_button,
            self.ribbon.zoom_in_button,
            self.ribbon.fit_button,
            self.ribbon.checker_button,
        ):
            button.setEnabled(enabled)
        self._sync_text_scale_controls()

    def _on_canvas_spec_changed(self, spec: CanvasSpec) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_canvas(spec)
        self.output_panel.set_canvas(spec)
        self._save_export_preferences(spec)
        self._sync_canvas_button()
        self._refresh_export_availability()
        self._sync_text_scale_controls()

    def _fit_preview(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.fit_canvas()

    def _zoom_out_preview(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.zoom_by(1.0 / CanvasView.ZOOM_STEP)

    def _zoom_in_preview(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.zoom_by(CanvasView.ZOOM_STEP)

    def _set_zoom_percent(self, percent: float) -> None:
        if self.canvas_view is not None:
            if percent == 100:
                # 100% 保留历史语义：以画布中心定视口，而不是当前视口中心。
                self.canvas_view.actual_size()
            else:
                self.canvas_view.set_zoom_percent(percent)

    def _on_zoom_changed(self, text: str) -> None:
        self.ribbon.zoom_percent_button.set_label(text)

    def _show_zoom_menu(self) -> None:
        if self.canvas_view is None:
            return
        menu = QMenu(self)
        fit_action = menu.addAction("适应")
        fit_action.triggered.connect(self._fit_preview)
        menu.addSeparator()
        for percent in (50, 100, 200, 400):
            action = menu.addAction(f"{percent}%")
            action.triggered.connect(
                lambda _checked=False, value=percent: self._set_zoom_percent(value)
            )
        button = self.ribbon.zoom_percent_button
        try:
            menu.exec(button.mapToGlobal(button.rect().bottomLeft()))
        finally:
            menu.deleteLater()

    def _on_checker_changed(self, enabled: bool) -> None:
        self._set_checker(enabled)

    def _set_checker(self, enabled: bool) -> None:
        """棋盘格唯一状态源：面板复选框与顶栏按钮互相跟随。"""

        for widget in (
            self.canvas_panel.preview_checker,
            self.ribbon.checker_button,
        ):
            blocked = widget.blockSignals(True)
            try:
                widget.setChecked(enabled)
            finally:
                widget.blockSignals(blocked)
        if self.canvas_view is not None:
            self.canvas_view.set_checker(enabled)

    def _on_dark_preview_changed(self, enabled: bool) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_dark_preview(enabled)

    def _toggle_checker(self) -> None:
        self._set_checker(not self.canvas_panel.preview_checker.isChecked())

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self.output_panel.reset_session_state()
        self.popovers.close_all()
        self.close_requested.emit()
        event.accept()
        self.hide()
