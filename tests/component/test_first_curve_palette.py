"""首绘曲线必须走**当前色板**首色，不能用硬编码常量。

背景：DEFAULT_CURVE_COLOR 恒等于**出厂**色板首色（#1658DB 钴蓝），平时与
「色板首色」完全一样，肉眼看不出差别；用户在设置窗口改了色板首色后，首绘
曲线仍是旧蓝 —— 现象是「改完色板，拖入 plot 的第一条曲线还是蓝色，只有在
变量管理器里重置颜色才恢复」。

本文件刻意**不 import 设置窗口 / prefs 模块**，让同一份用例能原样落在
dev/settings-window 与 main 两条分支上。
"""

from __future__ import annotations


class TestFirstCurvePalette:
    """首绘曲线（plot 为空时的第一条）取色。"""

    def test_first_curve_uses_palette_first_color(self, plot_factory):
        """首绘曲线用色板首色，不是硬编码常量。"""
        pw = plot_factory()
        pw.curve_colors = ["#FF0000", "#00FF00"]
        assert pw.plot_variable("a")
        assert pw.curves["a"].color == "#FF0000"

    def test_second_curve_keeps_rotating_palette(self, plot_factory):
        """第二条及以后照旧轮转色板（本次改动不该动它）。"""
        pw = plot_factory()
        pw.curve_colors = ["#FF0000", "#00FF00"]
        assert pw.plot_variable("a")
        assert pw.plot_variable("b")
        assert pw.curves["b"].color == "#00FF00"

    def test_missing_palette_falls_back_to_factory_color(self, plot_factory):
        """没有色板的替身 pw 仍能画（回落出厂色），不崩。"""
        from src.core.config import DEFAULT_CURVE_COLOR

        pw = plot_factory()
        pw.curve_colors = []
        assert pw.plot_variable("a")
        assert pw.curves["a"].color == DEFAULT_CURVE_COLOR
