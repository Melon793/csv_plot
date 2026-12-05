"""拖拽缩略图与热点的几何约定（四个拖拽入口共用的视觉层）。

这里只锁「结构不变量」：空输入、逻辑尺寸与 DPR、热点落在可见表面左上角、
头部提示与条数同一行、超行折叠。像素级观感交给真机与截图验收。
"""

from types import SimpleNamespace

from src.ui.drag_visuals import (
    DETAIL_H,
    HEADER_H,
    HEADER_SEP_H,
    MAX_VISIBLE_ROWS,
    PAD_Y,
    PIXMAP_PAD,
    ROW_H,
    DragItem,
    build_drag_pixmap,
    drag_hotspot,
)


def _logical_size(pixmap):
    dpr = pixmap.devicePixelRatio() or 1.0
    return round(pixmap.width() / dpr), round(pixmap.height() / dpr)


def test_plot_widget_drag_items_use_bare_name_and_source(qapp):
    """评审 P1-2：图例浮卡/拖影不得显示内部名。"""
    from src.ui.widgets.plot_widget import DraggableGraphicsLayoutWidget

    loader = SimpleNamespace(
        get_metadata=lambda name: SimpleNamespace(original_name="Press"),
        get_source_index=lambda: {
            "Press_G0": {"device": "Dev1", "ecu": "ECU_A", "group": "10ms"}
        },
    )
    fake = SimpleNamespace(
        plot_context=SimpleNamespace(loader=loader),
        curves={"Press_G0": SimpleNamespace(color="#123456")},
    )

    items = DraggableGraphicsLayoutWidget._drag_items(fake, ["Press_G0"])

    assert items[0].name == "Press"
    assert items[0].detail == "ECU_A · Dev1"
    assert "_G" not in items[0].name


def test_curve_shelf_identity_loader_uses_injected_host(qapp):
    """暂存区是独立对话框，loader 必须从注入的主窗口取。"""
    from PySide6.QtWidgets import QMainWindow

    from src.ui.widgets.curve_shelf import CurveShelfWidget

    host = QMainWindow()
    loader = SimpleNamespace()
    host.loader = loader
    shelf = CurveShelfWidget(host)
    try:
        assert shelf._identity_loader() is loader
    finally:
        shelf.deleteLater()
        host.deleteLater()


def test_empty_items_returns_none(qapp):
    assert build_drag_pixmap([], None) is None


def test_size_grows_with_rows_and_hint_stays_in_header(qapp):
    one = build_drag_pixmap([DragItem("a", "#1f77b4")], None)
    two = build_drag_pixmap([DragItem("a"), DragItem("b")], None)
    hint = build_drag_pixmap([DragItem("a")], None, hint="Shift = 替换")

    assert _logical_size(one)[1] + ROW_H == _logical_size(two)[1]
    # 提示与条数同行：不新增一整行，高度与无提示时一致
    assert _logical_size(hint)[1] == _logical_size(one)[1]


def test_hotspot_sits_on_visible_surface_corner(qapp):
    pixmap = build_drag_pixmap([DragItem("a")], None)

    hotspot = drag_hotspot()

    # 热点是 pixmap 内的逻辑坐标：扣掉四周阴影留白后正好是可见表面左上角
    assert hotspot.x() == PIXMAP_PAD
    assert hotspot.y() == PIXMAP_PAD
    assert hotspot.x() < _logical_size(pixmap)[0]
    assert hotspot.y() < _logical_size(pixmap)[1]


def test_overflow_folds_into_one_extra_row(qapp):
    rows = [DragItem(f"v{i}") for i in range(MAX_VISIBLE_ROWS + 2)]
    full = build_drag_pixmap(rows[:MAX_VISIBLE_ROWS], None)
    folded = build_drag_pixmap(rows, None)

    assert _logical_size(folded)[1] == _logical_size(full)[1] + ROW_H


def test_header_height_is_shared_by_hint_and_count(qapp):
    """头部只占 HEADER_H：条数/提示/分隔线都在这一节内。"""
    pixmap = build_drag_pixmap(
        [DragItem("demo_signal", "#1f77b4")], None, hint="拖到其他子图释放"
    )
    expected = (
        PIXMAP_PAD * 2
        + PAD_Y * 2
        + HEADER_H
        + HEADER_SEP_H
        + ROW_H
    )
    assert _logical_size(pixmap)[1] == expected


def test_detail_adds_one_small_line(qapp):
    """R5：来源小字只在有 detail 的条目上增加一行，旧入口高度不变。"""
    plain = build_drag_pixmap([DragItem("Press")], None)
    detail = build_drag_pixmap(
        [DragItem("Press", detail="ECU_A · Dev1")], None
    )

    assert (
        _logical_size(detail)[1]
        == _logical_size(plain)[1] + DETAIL_H
    )
