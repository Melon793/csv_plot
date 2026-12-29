"""动作闸门返回码与中文原因表一致性单测（B-11 / R-13 前半）。"""

from __future__ import annotations

import ast
import inspect
import textwrap

from src.ui.main_window import MainWindow


def _returned_reason_codes() -> set[str]:
    source = textwrap.dedent(inspect.getsource(MainWindow._action_block_reason))
    tree = ast.parse(source)
    codes: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Return)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            codes.add(node.value.value)
    return codes


def test_all_action_block_reason_codes_have_user_text():
    codes = _returned_reason_codes()
    assert codes, "未提取到任何返回码"
    table = MainWindow._ACTION_BLOCK_REASON_TEXT
    assert codes <= set(table), f"缺少文案映射的返回码: {codes - set(table)}"
    for code, text in table.items():
        assert isinstance(text, str) and text.strip(), f"返回码 {code!r} 的文案为空"


def test_unknown_action_returns_mapped_reason():
    from types import SimpleNamespace

    dummy = SimpleNamespace(_ACTION_BUTTONS=MainWindow._ACTION_BUTTONS)
    reason = MainWindow._action_block_reason(dummy, "__nonexistent__")
    assert reason == "unknown_action"
    assert MainWindow._ACTION_BLOCK_REASON_TEXT[reason]
