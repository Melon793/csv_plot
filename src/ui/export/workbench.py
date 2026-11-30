"""非模态、单实例导出工作台外壳；画布与标注能力按阶段接入。"""

from __future__ import annotations

from dataclasses import replace
import math

from PySide6.QtCore import QDateTime, QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen

from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
)

from src.core.export_models import CanvasSpec, ExportSnapshot, ExportScope, Size2D
from src.core.export_settings import (
    ExportPreferences,
    export_preferences_to_json,
    parse_export_preferences,
)
from src.core.settings import AppSettings, ConfigKey
from src.ui.export.annotation_panel import AnnotationPanel
from src.ui.export.canvas_panel import CanvasPanel
from src.ui.export.canvas_view import CanvasView
from src.ui.export.output_panel import OutputPanel
from src.ui.export.ribbon import ExportRibbon
from src.ui.theme import ACCENT, BG, SEP, TEXT_MUTED, TEXT_PRIMARY


RIGHT_PANEL_MIN_WIDTH = 1080


class StepBar(QWidget):
    """三步流程条；只表示当前阶段，不限制用户返回修改。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.current_step = 0
        self.setFixedHeight(38)
        self.setAccessibleName("导出步骤：选择范围、调整画布、导出成品；当前第 1 步")

    def set_step(self, index: int) -> None:
        self.current_step = max(0, min(2, index))
        labels = ("选择范围", "调整画布", "导出成品")
        self.setAccessibleName(
            f"导出步骤：{'、'.join(labels)}；当前第 {self.current_step + 1} 步"
        )
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            centers = [self.width() * (index + 1) / 4.0 for index in range(3)]
            y = 11.0
            painter.setPen(QPen(QColor(SEP), 1.0))
            painter.drawLine(QPointF(centers[0] + 10, y), QPointF(centers[1] - 10, y))
            painter.drawLine(QPointF(centers[1] + 10, y), QPointF(centers[2] - 10, y))
            labels = ("选择范围", "调整画布", "导出成品")
            for index, (center, label) in enumerate(zip(centers, labels)):
                active = index == self.current_step
                painter.setBrush(QColor(ACCENT if active else BG))
                painter.setPen(QPen(QColor(ACCENT if active else SEP), 1.2))
                painter.drawEllipse(QRectF(center - 7, y - 7, 14, 14))
                painter.setPen(QColor("#FFFFFF" if active else TEXT_MUTED))
                font = painter.font()
                font.setPointSizeF(9.0)
                painter.setFont(font)
                painter.drawText(
                    QRectF(center - 7, y - 7, 14, 14),
                    Qt.AlignmentFlag.AlignCenter,
                    str(index + 1),
                )
                painter.setPen(QColor(TEXT_PRIMARY if active else TEXT_MUTED))
                font.setPointSizeF(10.5)
                painter.setFont(font)
                painter.drawText(
                    QRectF(center - 60, 22, 120, 16),
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )
        finally:
            painter.end()


def _panel(title: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.NoFrame)
    frame.setAutoFillBackground(True)
    palette = frame.palette()
    palette.setColor(frame.backgroundRole(), QColor(BG))
    palette.setColor(frame.foregroundRole(), QColor(TEXT_PRIMARY))
    frame.setPalette(palette)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(10)
    heading = QLabel(title, frame)
    font = heading.font()
    font.setBold(True)
    heading.setFont(font)
    layout.addWidget(heading)
    return frame, layout


def _value(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAccessibleName(text)
    return label


class ExportWorkbench(QWidget):
    """无 parent 的 Qt.Tool；关闭只结束会话并隐藏，不删除外壳。"""

    close_requested = Signal()
    refresh_requested = Signal()
    source_resize_requested = Signal(float)
    source_restore_requested = Signal()
    export_requested = Signal()
    copy_requested = Signal()
    export_cancel_requested = Signal()
    open_export_requested = Signal(str)
    export_location_requested = Signal(str)
    scope_changed = Signal(object)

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
        self.step_bar = StepBar(self)
        root.addWidget(self.step_bar)

        self.ribbon = ExportRibbon(self)
        self.ribbon.refresh_requested.connect(self.refresh_requested.emit)
        self.ribbon.source_resize_requested.connect(self.source_resize_requested.emit)
        self.ribbon.source_restore_requested.connect(self.source_restore_requested.emit)
        self.ribbon.tool_requested.connect(self._on_tool_requested)
        self.ribbon.fit_button.clicked.connect(self._fit_preview)
        self.ribbon.actual_button.clicked.connect(self._actual_preview)
        self.ribbon.checker_button.clicked.connect(self._toggle_checker)
        self.ribbon.export_button.clicked.connect(self.export_requested.emit)
        self.ribbon.copy_button.clicked.connect(self.copy_requested.emit)
        root.addWidget(self.ribbon)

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

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.canvas_placeholder = QFrame(self.splitter)
        self.canvas_placeholder.setAutoFillBackground(True)
        palette = self.canvas_placeholder.palette()
        palette.setColor(self.canvas_placeholder.backgroundRole(), QColor("#F7F8FA"))
        self.canvas_placeholder.setPalette(palette)
        self.canvas_layout = QVBoxLayout(self.canvas_placeholder)
        self.canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas_message = _value("尚未捕获可导出的快照")
        self.canvas_message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas_layout.addWidget(self.canvas_message, 1)
        self.canvas_view: CanvasView | None = None
        self.splitter.addWidget(self.canvas_placeholder)

        self.right_panel = QScrollArea(self.splitter)
        self.right_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.right_panel.setWidgetResizable(True)
        self.right_panel.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.right_panel.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.right_content = QFrame(self.right_panel)
        self.right_content.setFrameShape(QFrame.Shape.NoFrame)
        panel_layout = QVBoxLayout(self.right_content)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(8)
        panel_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        canvas_panel, canvas_layout = _panel("画布")
        self.scope_combo = QComboBox()
        self.scope_combo.addItem("当前子图", ExportScope.CURRENT_PLOT)
        self.scope_combo.addItem("当前页可见子图", ExportScope.VISIBLE_PAGE)
        self.scope_combo.currentIndexChanged.connect(
            lambda _index: self.scope_changed.emit(self.scope_combo.currentData())
        )
        self.canvas_panel = CanvasPanel(canvas_panel)
        self.canvas_panel.spec_changed.connect(self._on_canvas_spec_changed)
        self.canvas_panel.fixed_x_changed.connect(self._on_fixed_x_changed)
        self.canvas_panel.restore_view_requested.connect(self._restore_opened_view)
        self.canvas_panel.preview_checker_changed.connect(self._on_checker_changed)
        self.canvas_panel.preview_dark_changed.connect(self._on_dark_preview_changed)
        canvas_layout.addWidget(self.scope_combo)
        canvas_layout.addWidget(self.canvas_panel)
        canvas_layout.addStretch(1)
        panel_layout.addWidget(canvas_panel)

        annotation_panel, annotation_layout = _panel("标注")
        self.annotation_panel = AnnotationPanel(annotation_panel)
        self.annotation_panel.changed.connect(self._on_annotation_changed)
        self.annotation_panel.preset_requested.connect(self._on_annotation_preset)
        self.annotation_panel.continuous_requested.connect(
            self._on_continuous_requested
        )
        self.annotation_panel.anchor_requested.connect(self._on_anchor_requested)
        self.annotation_panel.delete_requested.connect(self._delete_annotation)
        self.annotation_panel.undo_requested.connect(self._undo_annotation)
        self.annotation_panel.redo_requested.connect(self._redo_annotation)
        annotation_layout.addWidget(self.annotation_panel)
        annotation_layout.addStretch(1)
        panel_layout.addWidget(annotation_panel)

        output_panel, output_layout = _panel("输出")
        self.snapshot_value = _value("尚未捕获快照")
        self.output_panel = OutputPanel(output_panel)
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
        output_layout.addWidget(self.snapshot_value)
        output_layout.addWidget(self.output_panel)
        output_layout.addStretch(1)
        panel_layout.addWidget(output_panel)
        self.right_panel.setWidget(self.right_content)
        self._right_panel_min_width = 0
        self._right_panel_visibility_threshold = RIGHT_PANEL_MIN_WIDTH
        self._last_window_width = -1
        self._last_right_panel_visible = False
        self._updating_right_panel = False
        self._right_panel_metrics_timer = QTimer(self)
        self._right_panel_metrics_timer.setSingleShot(True)
        self._right_panel_metrics_timer.setInterval(0)
        self._right_panel_metrics_timer.timeout.connect(self._update_panel_visibility)
        QApplication.instance().fontChanged.connect(
            self._right_panel_metrics_timer.start
        )
        self.right_panel.verticalScrollBar().installEventFilter(self)
        self._refresh_right_panel_metrics()
        minimum_width = self._right_panel_min_width
        self.splitter.addWidget(self.right_panel)
        right_width = max(minimum_width, round(self.width() * 0.27))
        self.splitter.setSizes((max(1, self.width() - right_width), right_width))
        self.splitter.setStretchFactor(0, 73)
        self.splitter.setStretchFactor(1, 27)
        root.addWidget(self.splitter, 1)
        self.output_panel.office_notice.setParent(self)
        root.addWidget(self.output_panel.office_notice)

        self._export_busy = False
        self._stale = False
        self._restore_canvas_preferences = True
        self._initial_preferences = ExportPreferences()
        self._loading_export_preferences = True
        self._load_export_preferences()
        self._loading_export_preferences = False
        self._refresh_export_availability()

        self.status_bar = QStatusBar(self)
        self.status_bar.setSizeGripEnabled(False)
        self.style_notice = QLabel("样式与当前视图一致，版式按导出画布重新排版")
        self.style_notice.setStyleSheet(f"color: {TEXT_MUTED};")
        self.style_notice.setAccessibleName(self.style_notice.text())
        self.status_bar.addWidget(self.style_notice)
        for button in (
            self.ribbon.source_minus_button,
            self.ribbon.source_plus_button,
            self.ribbon.source_restore_button,
        ):
            self.status_bar.addPermanentWidget(button)
        root.addWidget(self.status_bar)
        self._update_panel_visibility()
        self._set_preview_enabled(False)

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

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._update_panel_visibility()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().showEvent(event)
        self._update_panel_visibility()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().changeEvent(event)
        if event.type() in {
            QEvent.Type.ApplicationFontChange,
            QEvent.Type.FontChange,
            QEvent.Type.StyleChange,
            QEvent.Type.LayoutRequest,
        }:
            self._update_panel_visibility()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt 命名
        if watched is self.right_panel.verticalScrollBar() and event.type() in {
            QEvent.Type.StyleChange,
            QEvent.Type.FontChange,
            QEvent.Type.LayoutRequest,
        }:
            self._right_panel_metrics_timer.start()
        return super().eventFilter(watched, event)

    def _refresh_right_panel_metrics(self) -> bool:
        minimum_width = (
            self.right_content.minimumSizeHint().width()
            + self.right_panel.verticalScrollBar().sizeHint().width()
            + 2 * self.right_panel.frameWidth()
        )
        if minimum_width == self._right_panel_min_width:
            return False
        self._updating_right_panel = True
        try:
            self.right_panel.setMinimumWidth(max(250, minimum_width))
        finally:
            self._updating_right_panel = False
        self._right_panel_min_width = minimum_width
        self._right_panel_visibility_threshold = max(
            RIGHT_PANEL_MIN_WIDTH,
            math.ceil(minimum_width / 0.27),
        )
        return True

    def _update_panel_visibility(self) -> None:
        if getattr(self, "_updating_right_panel", True):
            return
        metrics_changed = self._refresh_right_panel_metrics()
        width_changed = self.width() != self._last_window_width
        visible = self.width() >= self._right_panel_visibility_threshold
        visibility_changed = visible != self._last_right_panel_visible
        self.right_panel.setVisible(visible)
        if visible and (width_changed or visibility_changed or metrics_changed):
            width = max(1, self.splitter.width())
            right_width = max(self._right_panel_min_width, round(width * 0.27))
            self.splitter.setSizes((max(1, width - right_width), right_width))
        self._last_window_width = self.width()
        self._last_right_panel_visible = visible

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
                unit=spec.unit,
                canvas_width_mm=spec.size.width_mm,
                canvas_height_mm=spec.size.height_mm,
                margin_mm=spec.margin_mm,
                ratio_locked=spec.ratio_locked,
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
        self._save_export_preferences()
        self._refresh_export_availability()

    def _on_output_format_changed(self, _format) -> None:
        self._save_export_preferences()
        self._refresh_export_availability()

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

    def set_export_busy(self, busy: bool) -> None:
        self._export_busy = busy
        self.output_panel.set_busy(busy)
        self.annotation_panel.setEnabled(not busy)
        for button in (
            self.ribbon.select_button,
            self.ribbon.text_button,
            self.ribbon.arrow_button,
            self.ribbon.rectangle_button,
            self.ribbon.ellipse_button,
            self.ribbon.line_button,
            self.ribbon.polyline_button,
            self.ribbon.target_button,
        ):
            button.setEnabled(self.canvas_view is not None and not busy)
        self._refresh_export_availability()

    def set_last_export(self, path: str, *, succeeded: bool) -> None:
        self.output_panel.set_last_result(path, visible=succeeded)

    def show_office_notice(self) -> None:
        self.output_panel.office_notice.show_notice()

    def default_export_name(self, ranges: dict[str, tuple[float, ...]]) -> str:
        stamp = QDateTime.currentDateTime().toString("yyyyMMdd_HHmmss")
        suffix = "_".join(
            f"{plot_id}_X{values[0]:g}-{values[1]:g}_Y{values[2]:g}-{values[3]:g}"
            for plot_id, values in ranges.items()
        )
        return f"CSVPlot_{stamp}_{suffix}.png" if suffix else f"CSVPlot_{stamp}.png"

    @property
    def canvas_spec(self) -> CanvasSpec | None:
        return self.canvas_panel.canvas_spec

    @property
    def has_report_annotations(self) -> bool:
        view = self.canvas_view
        return view is not None and bool(view.annotation_controller.history.items)

    def _bind_annotations(self, view: CanvasView) -> None:
        controller = view.annotation_controller
        controller.changed.connect(self._on_annotations_changed)
        controller.selection_changed.connect(self.annotation_panel.set_selection)
        controller.message.connect(self.status_bar.showMessage)
        self.annotation_panel.continuous_check.blockSignals(True)
        self.annotation_panel.continuous_check.setChecked(controller.continuous)
        self.annotation_panel.continuous_check.blockSignals(False)
        self._on_annotations_changed()

    def _on_annotations_changed(self) -> None:
        view = self.canvas_view
        if view is None:
            return
        controller = view.annotation_controller
        self.annotation_panel.set_history_available(
            undo=controller.history.undo_steps > 0,
            redo=controller.history.redo_steps > 0,
        )
        self.annotation_panel.set_selection(controller.selected)
        self._sync_tool_buttons(controller.tool)
        self._refresh_export_availability()

    def _sync_tool_buttons(self, tool: str) -> None:
        for button, value in (
            (self.ribbon.select_button, "select"),
            (self.ribbon.text_button, "text"),
            (self.ribbon.arrow_button, "arrow"),
            (self.ribbon.rectangle_button, "rect"),
            (self.ribbon.ellipse_button, "ellipse"),
            (self.ribbon.line_button, "line"),
            (self.ribbon.polyline_button, "polyline"),
            (self.ribbon.target_button, "target"),
        ):
            button.setChecked(value == tool)

    def _on_tool_requested(self, tool: str) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.set_tool(tool)
            self._sync_tool_buttons(tool)
            self.canvas_view.setFocus()

    def _on_continuous_requested(self, enabled: bool) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.set_continuous(enabled)

    def _on_anchor_requested(self, anchor: str) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.switch_anchor(anchor)

    def _on_annotation_changed(self, values: dict) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.update_selected(**values)

    def _on_annotation_preset(self, preset_id: str) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.apply_preset(preset_id)

    def _delete_annotation(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.delete_selected()

    def _undo_annotation(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.undo()

    def _redo_annotation(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.annotation_controller.redo()

    def set_source_controls(
        self,
        *,
        enabled: bool,
        minus_enabled: bool,
        plus_enabled: bool,
        restore_enabled: bool,
        reason: str,
    ) -> None:
        for button in (
            self.ribbon.source_minus_button,
            self.ribbon.source_plus_button,
            self.ribbon.source_restore_button,
        ):
            button.setEnabled(enabled)
        self.ribbon.source_minus_button.setEnabled(enabled and minus_enabled)
        self.ribbon.source_plus_button.setEnabled(enabled and plus_enabled)
        self.ribbon.source_restore_button.setEnabled(enabled and restore_enabled)
        boundary_reasons = (
            (self.ribbon.source_minus_button, minus_enabled, "已达应用最小尺寸"),
            (self.ribbon.source_plus_button, plus_enabled, "已达屏幕边界"),
            (
                self.ribbon.source_restore_button,
                restore_enabled,
                "当前已是本次会话基线",
            ),
        )
        if reason:
            for button in (
                self.ribbon.source_minus_button,
                self.ribbon.source_plus_button,
                self.ribbon.source_restore_button,
            ):
                button.setToolTip(
                    f"{button.base_tooltip}；{reason}"
                    if reason
                    else button.base_tooltip
                )
        else:
            for button, at_boundary, boundary_reason in boundary_reasons:
                suffix = boundary_reason if not at_boundary else ""
                button.setToolTip(
                    f"{button.base_tooltip}；{suffix}"
                    if suffix
                    else button.base_tooltip
                )

    def set_scope(self, scope: ExportScope) -> None:
        index = self.scope_combo.findData(scope)
        if index < 0:
            return
        blocked = self.scope_combo.blockSignals(True)
        try:
            self.scope_combo.setCurrentIndex(index)
        finally:
            self.scope_combo.blockSignals(blocked)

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
        self.ribbon.refresh_button.setEnabled(refresh_enabled)
        if revision is None or snapshot is None:
            self.set_scope(ExportScope.CURRENT_PLOT)
            self._clear_canvas()
            self.snapshot_value.setText("尚未捕获可导出的快照")
            self.canvas_message.setText(f"{message}\n\n刷新可重新尝试捕获。")
            self.step_bar.set_step(0)
        else:
            self.set_scope(snapshot.scope)
            self._show_snapshot(snapshot)
            self.snapshot_value.setText(f"已捕获第 {revision} 版快照")
            self.step_bar.set_step(1)
        self.status_bar.showMessage(message)

    def set_stale(self, reasons: tuple[str, ...]) -> None:
        self._stale = True
        self.stale_refresh_button.show()
        self.stale_keep_button.show()
        self.stale_label.setText(
            f"源视图已变化（{'、'.join(reasons) or '源状态'}）。"
            "请刷新快照，或保留旧快照继续导出。"
        )
        self.stale_bar.show()
        self._refresh_export_availability()

    def keep_stale_snapshot(self) -> None:
        self._stale = False
        self.stale_label.setText(
            "正在使用旧快照：源视图已变化，当前预览与导出内容不会自动更新。"
        )
        self.stale_refresh_button.hide()
        self.stale_keep_button.hide()
        self.stale_bar.show()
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
            )
            self._restore_canvas_preferences = False
            spec = self.canvas_panel.canvas_spec
        self.output_panel.set_canvas(spec)
        self.output_panel.set_snapshot(snapshot)
        if self.canvas_view is None:
            view = CanvasView(snapshot, spec, self.canvas_placeholder)
            view.frame_edited.connect(self.canvas_panel.set_frame)
            self._bind_annotations(view)
            self.canvas_layout.insertWidget(0, view, 1)
            self.canvas_view = view
        elif self.canvas_view.snapshot is snapshot:
            self.canvas_view.set_canvas(spec)
        else:
            self.canvas_view.replace_snapshot(snapshot, spec)
        self.canvas_view.set_element_visibility(
            self.output_panel.include_elements,
            self.output_panel.hidden_cursors,
            self.output_panel.hidden_regions,
        )
        self.canvas_message.hide()
        self._set_preview_enabled(True)
        self._on_fixed_x_changed(self.canvas_panel.fixed_x_check.isChecked())
        self._on_checker_changed(self.canvas_panel.preview_checker.isChecked())
        self._on_dark_preview_changed(self.canvas_panel.preview_dark.isChecked())
        self._refresh_export_availability()

    def _clear_canvas(self) -> None:
        view = self.canvas_view
        self.canvas_view = None
        if view is not None:
            self.canvas_layout.removeWidget(view)
            view.deleteLater()
        self.canvas_message.show()
        self.canvas_panel.clear_snapshot()
        self.output_panel.set_canvas(None)
        self.output_panel.set_snapshot(None)
        self._set_preview_enabled(False)
        self._refresh_export_availability()

    def _set_preview_enabled(self, enabled: bool) -> None:
        for button in (
            self.ribbon.fit_button,
            self.ribbon.actual_button,
            self.ribbon.checker_button,
        ):
            button.setEnabled(enabled)
        for button in (
            self.ribbon.select_button,
            self.ribbon.text_button,
            self.ribbon.arrow_button,
            self.ribbon.rectangle_button,
            self.ribbon.ellipse_button,
            self.ribbon.line_button,
            self.ribbon.polyline_button,
            self.ribbon.target_button,
        ):
            button.setEnabled(enabled and not self._export_busy)

    def _on_canvas_spec_changed(self, spec: CanvasSpec) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_canvas(spec)
        self.output_panel.set_canvas(spec)
        self._save_export_preferences(spec)
        self._refresh_export_availability()

    def _on_fixed_x_changed(self, enabled: bool) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_fixed_x(enabled)

    def _restore_opened_view(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.restore_opened_view()

    def _fit_preview(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.fit_canvas()

    def _actual_preview(self) -> None:
        if self.canvas_view is not None:
            self.canvas_view.actual_size()

    def _on_checker_changed(self, enabled: bool) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_checker(enabled)

    def _on_dark_preview_changed(self, enabled: bool) -> None:
        if self.canvas_view is not None:
            self.canvas_view.set_dark_preview(enabled)

    def _toggle_checker(self) -> None:
        self.canvas_panel.preview_checker.toggle()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self.close_requested.emit()
        event.accept()
        self.hide()
