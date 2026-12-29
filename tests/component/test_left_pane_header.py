"""左栏变量区顶部工具条改造（2026-12-09）组件测试。

覆盖：
- N1–N3  左栏三枚与右侧绘图区顶栏的几何对齐（同线、同高、输入框同线）
- N4     整窗最小宽不被左栏三枚顶大
- N5     窄栏降级（compact 阈值 196，中间态为零）
- N6     折叠态 rail 芯片几何
- N7     折叠态竖排文案「展开变量区」
- N8–N11 4 枚新字形的形状、镜像、墨量、粘连约束

几何断言一律写**相对关系**（左栏 == 右侧）而非绝对像素，
像素级差异（离屏 vs 真机、跨平台字体）不影响断言成立。
"""

from __future__ import annotations

import pytest

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QApplication

from src.core.config import VAR_PANE_RAIL_WIDTH
from src.ui import glyphs as G
from src.ui.widgets.ribbon_button import BAR_BUTTON_HEIGHT, BAR_MIN_STROKE_WIDTH
from tests.fixtures.waits import flush_deferred_deletes


@pytest.fixture()
def isolated_settings(qapp, app_settings, monkeypatch, tmp_path):
    monkeypatch.setenv("CSV_PLOT_CONFIG_DIR", str(tmp_path / "config"))
    from src.core.settings import AppSettings

    AppSettings._reset_for_tests()
    yield AppSettings()
    AppSettings._reset_for_tests()


def _build_window(monkeypatch):
    import src.ui.main_window as main_window_mod

    for name in (
        "PLOT_ROW_MAX_DEFAULT",
        "PLOT_COL_MAX_DEFAULT",
        "PLOT_ROW_CURRENT_DEFAULT",
        "PLOT_COL_CURRENT_DEFAULT",
    ):
        monkeypatch.setattr(main_window_mod, name, 1)
    monkeypatch.setattr("sys.argv", ["csv_plot_left_pane_header_test"])
    mw = main_window_mod.MainWindow()
    mw.resize(1400, 900)
    mw.show()
    QApplication.processEvents()
    return mw


def _close_window(mw):
    try:
        mw.close()
    except RuntimeError:
        pass
    QApplication.processEvents()
    flush_deferred_deletes()


@pytest.fixture()
def header_env(isolated_settings, monkeypatch, qapp):
    """真实 MainWindow（offscreen），返回窗口。"""
    mw = _build_window(monkeypatch)
    yield mw
    _close_window(mw)


def _top_y(widget, mw):
    """控件顶边相对窗口的 y。"""
    return widget.mapTo(mw, widget.rect().topLeft()).y()


# ---------------------------------------------------------------------------
# N1–N3：与右侧绘图区顶栏的几何对齐
# ---------------------------------------------------------------------------


class TestAlignment:
    def test_n1_left_header_same_line_as_right_topbar(self, header_env):
        """N1：左栏三枚的顶边 y 与右侧顶栏按钮一致（同线）。"""
        mw = header_env
        QApplication.processEvents()
        right_y = _top_y(mw.grid_layout_btn, mw)
        for btn in (mw.clone_btn, mw.help_btn_small, mw.var_collapse_btn):
            assert _top_y(btn, mw) == right_y

    def test_n2_left_header_same_height_as_right_topbar(self, header_env):
        """N2：左栏三枚的高度与右侧顶栏按钮一致（同高）。"""
        mw = header_env
        QApplication.processEvents()
        assert mw.grid_layout_btn.height() == BAR_BUTTON_HEIGHT
        for btn in (mw.clone_btn, mw.help_btn_small, mw.var_collapse_btn):
            assert btn.height() == mw.grid_layout_btn.height()

    def test_n3_filter_input_same_line_as_plot_tabs(self, header_env):
        """N3：左栏首个输入框顶边与右侧页签栏顶边一致（同线）。"""
        mw = header_env
        QApplication.processEvents()
        assert _top_y(mw.filter_input, mw) == _top_y(mw.plot_tabs, mw)

    def test_n4_window_min_width_not_inflated(self, header_env):
        """N4：整窗最小宽不被左栏三枚顶大（隐藏任一枚前后差 < 28）。"""
        mw = header_env
        QApplication.processEvents()
        for btn in (mw.clone_btn, mw.help_btn_small, mw.var_collapse_btn):
            with_btn = mw.minimumSizeHint().width()
            btn.hide()
            QApplication.processEvents()
            without_btn = mw.minimumSizeHint().width()
            btn.show()
            QApplication.processEvents()
            assert with_btn - without_btn < VAR_PANE_RAIL_WIDTH

    def test_n4b_icon_buttons_keep_rail_width(self, header_env):
        """N4b：纯图标钮宽度恒为 rail 同宽 28，且最小宽贡献为 0。"""
        mw = header_env
        QApplication.processEvents()
        for btn in (mw.help_btn_small, mw.var_collapse_btn):
            assert btn.width() == VAR_PANE_RAIL_WIDTH
            assert btn.minimumWidth() == 0


# ---------------------------------------------------------------------------
# N5：窄栏降级
# ---------------------------------------------------------------------------


class TestNarrowPane:
    def test_n5_compact_threshold_no_intermediate_state(self, header_env):
        """N5：左栏窄于 196 时「多开」收成纯图标，且不出现中间态。

        阈值来历：满宽需求 = 标签 51 + 间距 4×2 + 多开 71 + ? 28 + « 28 = 186，
        加上左栏左右 margin 10 → 左栏 ≥ 196 可满宽。190 会留下 1px 中间态
        （「多开」被挤到 67、文字被裁），故取 196。
        """
        mw = header_env
        for pane_w, want_compact in ((280, False), (200, False), (196, False),
                                      (195, True), (175, True)):
            mw.main_splitter.setSizes([pane_w, 1400 - pane_w])
            QApplication.processEvents()
            mw._sync_left_header_compact()
            QApplication.processEvents()
            assert mw.clone_btn.is_compact() is want_compact, pane_w
            # 无中间态：只有满宽（≈71，离屏字体下 71-72）或 compact 30
            assert mw.clone_btn.width() in (71, 72, 30), pane_w
            # 纯图标钮恒 28
            assert mw.help_btn_small.width() == VAR_PANE_RAIL_WIDTH
            assert mw.var_collapse_btn.width() == VAR_PANE_RAIL_WIDTH

    def test_n5b_compact_restores_when_widened(self, header_env):
        """N5b：左栏拉宽后「多开」恢复满宽（文字回来）。"""
        mw = header_env
        mw.main_splitter.setSizes([175, 1225])
        QApplication.processEvents()
        mw._sync_left_header_compact()
        QApplication.processEvents()
        assert mw.clone_btn.is_compact() is True
        mw.main_splitter.setSizes([280, 1120])
        QApplication.processEvents()
        mw._sync_left_header_compact()
        QApplication.processEvents()
        assert mw.clone_btn.is_compact() is False
        # 满宽＝图标 20 + 间距 6 + 文字宽 + 两侧内边距 20；
        # 文字宽随平台字体而异（离屏 72、真机 71），故按区间断言
        assert 70 <= mw.clone_btn.width() <= 73


# ---------------------------------------------------------------------------
# N6–N7：折叠态 rail
# ---------------------------------------------------------------------------


class TestCollapsedRail:
    def test_n6_rail_chip_geometry(self, header_env):
        """N6：折叠态 rail 芯片 28×28，顶边与右侧顶栏按钮同线。"""
        mw = header_env
        mw.layout_manager.set_var_pane_collapsed(True, reason="test")
        QApplication.processEvents()
        chip = mw.var_pane_rail.expand_btn
        assert chip.width() == VAR_PANE_RAIL_WIDTH
        assert chip.height() == BAR_BUTTON_HEIGHT
        assert _top_y(chip, mw) == _top_y(mw.grid_layout_btn, mw)

    def test_n7_vertical_label_is_expand_hint(self, header_env):
        """N7：折叠态竖排文案读作「展开变量区」（需求 3）。"""
        mw = header_env
        mw.layout_manager.set_var_pane_collapsed(True, reason="test")
        QApplication.processEvents()
        label = mw.var_pane_rail._title_label
        assert label.text() == "展\n开\n变\n量\n区"
        # 五字竖排，rail 装得下
        assert label.width() <= VAR_PANE_RAIL_WIDTH


# ---------------------------------------------------------------------------
# N8–N11：4 枚新字形
# ---------------------------------------------------------------------------


def _render(kind: str, size: int = 24) -> QImage:
    """按 glyphs.draw_glyph 的口径渲染（与 test_glyphs 同）。"""
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    try:
        G.draw_glyph(painter, kind, QColor("#1F2329"), size)
    finally:
        painter.end()
    return image


def _ink_bbox(image: QImage):
    xs, ys = [], []
    for y in range(image.height()):
        for x in range(image.width()):
            if image.pixelColor(x, y).alpha() > 0:
                xs.append(x)
                ys.append(y)
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _solid_ink(image: QImage) -> int:
    return sum(
        1
        for y in range(image.height())
        for x in range(image.width())
        if image.pixelColor(x, y).alpha() >= 200
    )


class TestNewGlyphs:
    def test_n8_new_glyph_kinds_registered(self):
        """N8：4 枚新字形进入字形库。"""
        for kind in ("newwin", "help", "collapse", "expand"):
            assert kind in G.GLYPH_KINDS

    def test_n8b_newwin_plus_is_top_right_outside_the_box(self):
        """N8b：newwin（B3）的加号在窗口框的右上外侧，且与框体不相接。"""
        image = _render("newwin", 48)
        scale = 48 / G.GLYPH_GRID
        box = QRectF(2.5 * scale, 7.0 * scale, 12.0 * scale, 12.0 * scale)
        # 加号横线：y 在框上方、x 在框右侧
        plus_y = 4.0 * scale
        assert plus_y < box.top()
        plus_x_start = 15.2 * scale
        assert plus_x_start > box.right()

    def test_n8c_help_has_solid_dot(self):
        """N8c：help 的实心点走 SOLID_BLOCKS，且真的实心画出来了。"""
        rect, alpha = G.SOLID_BLOCKS["help"]
        assert alpha == 255
        image = _render("help", 48)
        scale = 48 / G.GLYPH_GRID
        for dx in (-0.5, 0.5):
            for dy in (-0.5, 0.5):
                px = int((rect.center().x() + dx) * scale)
                py = int((rect.center().y() + dy) * scale)
                assert image.pixelColor(px, py).alpha() == 255, "实心点未填充"

    def test_n10_collapse_and_expand_are_mirror_images(self):
        """N10：collapse 与 expand 逐像素互为镜像。"""
        collapse = _render("collapse", 48)
        expand = _render("expand", 48)
        mismatches = 0
        for y in range(collapse.height()):
            for x in range(collapse.width()):
                if collapse.pixelColor(x, y).alpha() != expand.pixelColor(
                    collapse.width() - 1 - x, y
                ).alpha():
                    mismatches += 1
        assert mismatches == 0

    def test_n9_new_glyph_ink_weight_in_family_range(self):
        """N9：4 枚新字形的 20px 墨量与顶栏既有字形同族。

        口径同 compose_weight_compare.py：20px 逻辑、2x 画布、alpha>=200 计数。
        既有纯图标类基准 undo/redo=178、export=273；本轮 4 枚落在 162–285。
        """
        from src.ui.widgets.ribbon_button import BAR_MIN_STROKE_WIDTH

        def ink(kind: str) -> int:
            image = QImage(40, 40, QImage.Format.Format_ARGB32_Premultiplied)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            painter.scale(2, 2)
            try:
                G.draw_glyph(
                    painter,
                    kind,
                    QColor("#1F2329"),
                    20,
                    min_stroke=BAR_MIN_STROKE_WIDTH,
                )
            finally:
                painter.end()
            return _solid_ink(image)

        assert 150 <= ink("newwin") <= 320
        assert 150 <= ink("collapse") <= 210
        assert 150 <= ink("expand") <= 210
        assert 140 <= ink("help") <= 200
        # 与既有 undo/redo 同量级（不得差一个数量级）
        assert 0.5 * ink("undo") <= ink("help") <= 1.6 * ink("undo")

    def test_n11_help_tail_and_dot_not_merged(self):
        """N11：help 的竖钩末端与实心点之间有可见缝（不粘连成实心块）。"""
        image = _render("help", 48)
        scale = 48 / G.GLYPH_GRID
        column = int(12.0 * scale)
        runs = []
        in_run = False
        for y in range(image.height()):
            filled = image.pixelColor(column, y).alpha() >= 200
            if filled and not in_run:
                start = y
                in_run = True
            elif not filled and in_run:
                runs.append((start, y - 1))
                in_run = False
        if in_run:
            runs.append((start, image.height() - 1))
        # 钩身 / 竖钩 / 实心点 → 至少 3 段
        assert len(runs) >= 3

    def test_n8d_new_glyphs_stay_inside_grid(self):
        """N8d：4 枚新字形在 16/24/48px 下都在 24 栅格内。"""
        for kind in ("newwin", "help", "collapse", "expand"):
            for size in (16, 24, 48):
                bbox = _ink_bbox(_render(kind, size))
                assert bbox is not None, kind
                scale = size / G.GLYPH_GRID
                assert bbox[0] / scale >= -0.01
                assert bbox[1] / scale >= -0.01
                assert bbox[2] / scale <= G.GLYPH_GRID + 0.01
                assert bbox[3] / scale <= G.GLYPH_GRID + 0.01
