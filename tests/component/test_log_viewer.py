"""LogViewer 与 LogSyntaxHighlighter（ui/widgets/log_viewer.py）组件测试。

覆盖：
- 批量合并（定时器延迟刷新）与 FLUSH_THRESHOLD 阈值即时刷新；
- 环形缓冲淘汰（MAX_BUFFER_LINES）；
- 级别过滤切换、过滤计数显示与过滤态增量追加；
- 搜索前后回绕定位与清空停表；
- add_log_entry 缺省字段降级、保存文件 / 取消保存 / OSError 错误弹窗；
- LogSyntaxHighlighter 各级别着色与空行安全返回。
"""

from __future__ import annotations

import logging

import pytest
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.ui.widgets.log_viewer import (
    LEVEL_COLORS,
    LogEntry,
    LogSyntaxHighlighter,
    LogViewer,
)


def _entry(levelno: int, message: str, levelname: str | None = None) -> LogEntry:
    return LogEntry(
        levelno=levelno,
        levelname=levelname or logging.getLevelName(levelno),
        message=message,
        name="test",
        asctime="00:00:00",
    )


def _set_level_filter(viewer: LogViewer, data: str) -> None:
    index = viewer._level_combo.findData(data)
    assert index >= 0, f"未找到过滤档位: {data}"
    viewer._level_combo.setCurrentIndex(index)


def test_batch_merge_timer_and_threshold_flush(qtbot):
    viewer = LogViewer()
    qtbot.addWidget(viewer)

    # 低于阈值：先入 _buffer 并启动批量定时器
    for i in range(3):
        viewer.append_log(_entry(logging.INFO, f"INFO line {i}"))
    assert len(viewer._buffer) == 3
    assert viewer._batch_timer.isActive() is True

    qtbot.waitUntil(lambda: len(viewer._buffer) == 0, timeout=1000)
    text = viewer._text_edit.toPlainText()
    for i in range(3):
        assert f"INFO line {i}" in text
    assert viewer._count_label.text() == "共 3 条"

    # 达到阈值：同步立即刷新，无需等待定时器
    viewer.clear_logs()
    for i in range(LogViewer.FLUSH_THRESHOLD):
        viewer.append_log(_entry(logging.INFO, f"INFO batch {i}"))
    assert viewer._buffer == []
    assert viewer._batch_timer.isActive() is False
    assert viewer._count_label.text() == f"共 {LogViewer.FLUSH_THRESHOLD} 条"
    assert f"INFO batch {LogViewer.FLUSH_THRESHOLD - 1}" in viewer._text_edit.toPlainText()


def test_ring_buffer_evicts_oldest_entries(qtbot, monkeypatch):
    monkeypatch.setattr(LogViewer, "MAX_BUFFER_LINES", 5)
    viewer = LogViewer()
    qtbot.addWidget(viewer)

    for i in range(8):
        viewer.append_log(_entry(logging.INFO, f"INFO msg-{i}"))
    viewer._flush_buffer()

    assert [e.message for e in viewer._all_entries] == [f"INFO msg-{i}" for i in range(3, 8)]
    assert viewer._count_label.text() == "共 5 条"

    # 触发重建后，旧条目不会重新出现
    _set_level_filter(viewer, "all")
    lines = [ln for ln in viewer._text_edit.toPlainText().splitlines() if ln]
    assert lines == [f"INFO msg-{i}" for i in range(3, 8)]


def test_level_filter_rebuild_and_incremental_append(qtbot):
    viewer = LogViewer()
    qtbot.addWidget(viewer)

    samples = [
        _entry(logging.DEBUG, "DEBUG-1"),
        _entry(logging.INFO, "INFO-1"),
        _entry(logging.WARNING, "WARNING-1"),
        _entry(logging.ERROR, "ERROR-1"),
        _entry(logging.CRITICAL, "CRITICAL-1"),
    ]
    for item in samples:
        viewer.append_log(item)
    viewer._flush_buffer()

    # 从其他档位切回 INFO+ 时过滤掉 DEBUG
    _set_level_filter(viewer, "warning")
    _set_level_filter(viewer, "info")
    assert "DEBUG-1" not in viewer._text_edit.toPlainText()
    assert "INFO-1" in viewer._text_edit.toPlainText()

    _set_level_filter(viewer, "warning")
    text = viewer._text_edit.toPlainText()
    assert "DEBUG-1" not in text and "INFO-1" not in text
    assert "WARNING-1" in text and "ERROR-1" in text and "CRITICAL-1" in text
    assert viewer._count_label.text() == "共 5 条"
    assert viewer._filtered_label.text() == "(显示 3 条)"

    # 过滤态增量追加：只显示命中级别
    viewer.append_log(_entry(logging.DEBUG, "DEBUG-ignored"))
    viewer.append_log(_entry(logging.ERROR, "ERROR-shown"))
    viewer._flush_buffer()
    text_after = viewer._text_edit.toPlainText()
    assert "DEBUG-ignored" not in text_after
    assert "ERROR-shown" in text_after

    _set_level_filter(viewer, "critical")
    assert viewer._text_edit.toPlainText().strip() == "CRITICAL-1"
    assert viewer._filtered_label.text() == "(显示 1 条)"

    _set_level_filter(viewer, "all")
    assert viewer._filtered_label.text() == ""
    assert "DEBUG-1" in viewer._text_edit.toPlainText()


@pytest.mark.xfail(
    strict=True,
    reason="已知缺陷：log_viewer.py 在 connect(self._on_level_filter_changed) 之前调用 setCurrentText('INFO+')，初始 _level_filter 为空集未过滤 DEBUG",
)
def test_initial_info_plus_filter_actually_filters_debug(qtbot):
    viewer = LogViewer()
    qtbot.addWidget(viewer)
    assert viewer._level_combo.currentText() == "INFO+"
    viewer.append_log(_entry(logging.DEBUG, "DEBUG-init"))
    viewer.append_log(_entry(logging.INFO, "INFO-init"))
    viewer._flush_buffer()
    text = viewer._text_edit.toPlainText()
    assert "DEBUG-init" not in text
    assert "INFO-init" in text


def test_search_wrap_around_and_clear_logs(qtbot):
    viewer = LogViewer()
    qtbot.addWidget(viewer)

    for text in ("INFO alpha", "INFO beta", "INFO alpha again"):
        viewer.append_log(_entry(logging.INFO, text))
    viewer._flush_buffer()

    viewer._search_input.setText("alpha")
    first_pos = viewer._text_edit.textCursor().selectionStart()
    viewer._search_next()
    second_pos = viewer._text_edit.textCursor().selectionStart()
    assert second_pos > first_pos

    # 再往后应回绕到第一处匹配
    viewer._search_next()
    assert viewer._text_edit.textCursor().selectionStart() == first_pos

    # 往前应回绕到第二处匹配
    viewer._search_prev()
    assert viewer._text_edit.textCursor().selectionStart() == second_pos

    # 清空停止定时器并清除所有缓冲与文本
    viewer.append_log(_entry(logging.INFO, "INFO pending"))
    assert viewer._batch_timer.isActive() is True
    viewer.clear_logs()
    assert viewer._batch_timer.isActive() is False
    assert viewer._buffer == []
    assert len(viewer._all_entries) == 0
    assert viewer._text_edit.toPlainText() == ""
    assert viewer._count_label.text() == "共 0 条"


def test_add_log_entry_defaults_and_save_paths(qtbot, tmp_path, monkeypatch):
    viewer = LogViewer()
    qtbot.addWidget(viewer)

    # 缺省字段安全降级
    viewer.add_log_entry({})
    viewer.add_log_entry({"levelno": logging.WARNING, "message": "WARNING disk"})
    viewer._flush_buffer()
    assert len(viewer._all_entries) == 2
    assert viewer._all_entries[0].levelno == logging.INFO
    assert viewer._all_entries[0].levelname == "INFO"
    assert viewer._all_entries[0].message == ""

    # 取消保存不写文件
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", ""))
    )
    viewer._save_logs()

    # 正常保存写出全部 _all_entries
    target = tmp_path / "exported.log"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(target), ""))
    )
    viewer._save_logs()
    assert target.read_text(encoding="utf-8") == "\nWARNING disk\n"

    # 写入失败（OSError）弹出 critical 提示而不崩溃
    critical_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (str(tmp_path / "no_dir" / "out.log"), "")),
    )
    monkeypatch.setattr(
        QMessageBox,
        "critical",
        staticmethod(lambda parent, title, text: critical_calls.append((title, text))),
    )
    viewer._save_logs()
    assert len(critical_calls) == 1
    assert critical_calls[0][0] == "保存失败"


def test_syntax_highlighter_applies_level_colors():
    doc = QTextDocument()
    highlighter = LogSyntaxHighlighter(doc)
    lines = [
        "",
        "DEBUG detail",
        "INFO ok",
        "WARNING care",
        "ERROR fail",
        "CRITICAL panic",
    ]
    doc.setPlainText("\n".join(lines))
    highlighter.rehighlight()

    expected_levels = [
        None,
        logging.DEBUG,
        logging.INFO,
        logging.WARNING,
        logging.ERROR,
        logging.CRITICAL,
    ]
    block = doc.begin()
    for expected in expected_levels:
        formats = block.layout().formats()
        if expected is None:
            assert formats == []
        else:
            assert len(formats) == 1
            assert formats[0].format.foreground().color() == LEVEL_COLORS[expected]
        block = block.next()
