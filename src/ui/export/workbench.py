"""非模态、单实例导出工作台外壳；画布与导出能力按阶段接入。"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QDateTime, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFontMetrics,
    QGuiApplication,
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
    TEXT_SCALE_DEFAULT,
    TEXT_SCALE_MAX,
    TEXT_SCALE_MIN,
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
from src.ui.export.canvas_view import CanvasView
from src.ui.export.output_panel import OutputPanel
from src.ui.export.popover import Popover, PopoverGroup
from src.ui.export.ribbon import ExportRibbon
from src.ui.theme import TEXT_MUTED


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
        available = self._available_geometry()
        self.setMinimumSize(
            min(640, max(1, int(available.width()))),
            min(480, max(1, int(available.height()))),
        )
        self.resize(*self._default_size())

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.ribbon = ExportRibbon(self)
        self.ribbon.refresh_requested.connect(self.refresh_requested.emit)
        self.ribbon.text_scale_step_requested.connect(self._step_text_scale)
        self.ribbon.text_scale_reset_requested.connect(self._reset_text_scale)
        self.ribbon.fit_button.clicked.connect(self._fit_preview)
        self.ribbon.zoom_out_button.clicked.connect(self._zoom_out_preview)
        self.ribbon.zoom_in_button.clicked.connect(self._zoom_in_preview)
        self.ribbon.zoom_percent_button.clicked.connect(self._show_zoom_menu)
        self.ribbon.checker_button.clicked.connect(self._toggle_checker)
        self.ribbon.export_button.clicked.connect(self.export_requested.emit)
        self.ribbon.copy_button.clicked.connect(self.copy_requested.emit)
        self.ribbon.canvas_menu_button.clicked.connect(self._toggle_canvas_popover)
        self.ribbon.export_menu_button.clicked.connect(self._toggle_export_popover)
        root.addWidget(self.ribbon.top_bar)

        self.snapshot_value = QLabel("尚未捕获快照", self)
        self.snapshot_value.setStyleSheet(f"color: {TEXT_MUTED};")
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

        self.output_panel = OutputPanel(self)
        self.output_panel.open_requested.connect(self.open_export_requested.emit)
        self.output_panel.location_requested.connect(
            self.export_location_requested.emit
        )
        self.output_panel.dpi_changed.connect(self._on_output_dpi_changed)
        self.output_panel.format_changed.connect(self._on_output_format_changed)
        self.output_panel.elements_changed.connect(self._on_output_elements_changed)
        self.output_panel.office_notice.dismissed_changed.connect(
            self._save_export_preferences
        )
        self.export_popover = Popover(self, width=360, title="导出")
        self.export_popover.set_content(self.output_panel)
        dialog = self.output_panel.elements_dialog
        dialog.setParent(self, dialog.windowFlags())
        self.export_popover.add_owned_window(dialog)

        self.popovers = PopoverGroup(self)
        for popover in (
            self.canvas_popover,
            self.export_popover,
        ):
            self.popovers.add(popover)

        self.output_panel.office_notice.setParent(self)
        root.addWidget(self.output_panel.office_notice)

        self._export_busy = False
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
        self.text_scale_label = QLabel("文字 —", self)
        self.text_scale_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px;"
        )
        self.text_scale_label.setAccessibleName("导出文字大小")
        self.text_scale_label.setMinimumWidth(
            QFontMetrics(self.text_scale_label.font()).horizontalAdvance("文字 130%")
            + 8
        )
        self.status_bar.addPermanentWidget(self.text_scale_label)
        for button in (
            self.ribbon.text_smaller_button,
            self.ribbon.text_larger_button,
            self.ribbon.text_reset_button,
        ):
            self.status_bar.addPermanentWidget(button)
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
        self.text_scale_label.setVisible(not narrow)

    @staticmethod
    def _available_geometry() -> QRectF:
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
        return QRectF(0, 0, 1200, 800)

    @staticmethod
    def _default_size() -> tuple[int, int]:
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

    def _toggle_export_popover(self) -> None:
        self.popovers.toggle(
            self.export_popover, self.ribbon.export_menu_button, align="right"
        )

    def _sync_canvas_button(self) -> None:
        spec = self.canvas_panel.canvas_spec
        if self.canvas_view is None or spec is None:
            text = "画布"
        else:
            preset = self.canvas_panel.preset_combo.currentText()
            unit = self.canvas_panel.unit_combo.currentText()
            width = self.canvas_panel.width_spin.value()
            height = self.canvas_panel.height_spin.value()
            text = f"{preset} · {width:g}×{height:g} {unit}"
        self.ribbon.canvas_menu_button.set_label(text)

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
        self.output_panel.office_notice.set_dismissed(
            preferences.office_notice_dismissed
        )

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
                include_elements=self.output_panel.include_elements,
                budget=self.output_panel.budget,
                office_notice_dismissed=self.output_panel.office_notice.is_dismissed,
            )
        preferences = replace(
            self._initial_preferences,
            format=self.output_panel.format,
            dpi=self.output_panel.dpi,
            include_elements=self.output_panel.include_elements,
            budget=self.output_panel.budget,
            office_notice_dismissed=self.output_panel.office_notice.is_dismissed,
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
        self.ribbon.copy_button.setEnabled(
            self.canvas_view is not None
            and not self._export_busy
            and not self._stale
            and self.output_panel.can_copy
        )
        self.ribbon.export_button.setEnabled(
            self.canvas_view is not None
            and not self._export_busy
            and not self._stale
            and self.output_panel.can_export
        )
        self.ribbon.export_menu_button.setEnabled(not self._export_busy)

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

    def show_office_notice(self) -> None:
        self.output_panel.office_notice.show_notice()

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
        if not has_canvas:
            label = "文字 —"
            reason = "先捕获快照"
        elif not spec.scale_styles:
            label = "文字 固定"
            reason = "固定 96DPI 物理尺寸，文字大小不可调"
        else:
            label = f"文字 {round(spec.text_scale * 100)}%"
            reason = ""
        self.text_scale_label.setText(label)
        self.text_scale_label.setAccessibleName(f"导出文字大小：{label[3:]}")
        scale = spec.text_scale if spec is not None else TEXT_SCALE_DEFAULT
        base_enabled = (
            has_canvas
            and spec is not None
            and spec.scale_styles
            and not self._export_busy
        )
        smaller = base_enabled and scale > TEXT_SCALE_MIN + 1e-9
        larger = base_enabled and scale < TEXT_SCALE_MAX - 1e-9
        reset = base_enabled and abs(scale - TEXT_SCALE_DEFAULT) > 1e-9
        current = f"当前 {label[3:]}"
        hints = (
            (self.ribbon.text_smaller_button, smaller, "已到最小 80%"),
            (self.ribbon.text_larger_button, larger, "已到最大 130%"),
            (self.ribbon.text_reset_button, reset, "当前已是标准 100%"),
        )
        for button, enabled, boundary in hints:
            button.setEnabled(enabled)
            if not base_enabled:
                suffix = reason
            else:
                suffix = boundary if not enabled else ""
            parts = [button.base_tooltip]
            if base_enabled:
                parts.append(current)
            if suffix:
                parts.append(suffix)
            button.setToolTip("；".join(parts))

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
        color = "#B7791F" if stale else TEXT_MUTED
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

    def _clear_canvas(self) -> None:
        view = self.canvas_view
        self.canvas_view = None
        if view is not None:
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
