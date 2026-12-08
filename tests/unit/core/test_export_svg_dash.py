"""SVG 的线宽与虚线必须落在画布空间（用户单位 = mm）。

QSvgGenerator 把每个绘制分组写成带 transform 的 g 元素，笔属性（线宽、
虚线）写在分组上 → 它们落在**变换之前**的局部空间：线宽与虚线会被变换
再放大一次（横纵量纲差异大时可达百倍）。Qt 用
vector-effect="non-scaling-stroke" 兜住线宽，但那让渲染器按设备像素解释
虚线，缩放后与 PNG 对不上。

本文件钉住两条契约：
- 带笔属性的分组，其变换被烘焙进子图元几何 → 笔属性落在画布空间
- stroke-dasharray 是绝对毫米；整份文档不含 vector-effect
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from src.core.export_math import PPT_16_9_SIZE_MM, contain_frame
from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CanvasSpec,
    LengthUnit,
)
from src.core.export_svg import normalize_svg_root

SVG_NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture()
def canvas() -> CanvasSpec:
    return CanvasSpec(
        size=PPT_16_9_SIZE_MM,
        preset=CanvasPreset.PPT_16_9,
        unit=LengthUnit.MM,
        ratio_locked=True,
        plot_frame=contain_frame(PPT_16_9_SIZE_MM, 4.0 / 3.0, margin_mm=5.0),
        background=BackgroundMode.TRANSPARENT,
    )


def _svg(canvas: CanvasSpec, body: str) -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas.size.width_mm}mm" '
        f'height="{canvas.size.height_mm}mm" '
        f'viewBox="0 0 {canvas.size.width_mm} {canvas.size.height_mm}">{body}</svg>'
    ).encode()


def _group_svg(
    canvas: CanvasSpec, *, width: str, dasharray: str, transform: str
) -> bytes:
    body = (
        f'<g fill="none" stroke="#c62828" stroke-width="{width}" '
        f'stroke-dasharray="{dasharray}" transform="{transform}">'
        '<path fill="none" vector-effect="non-scaling-stroke" d="M0,0 L10,0"/>'
        "</g>"
    )
    return _svg(canvas, body)


def test_group_transform_is_baked_into_the_geometry(canvas):
    """分组变换必须烘焙进几何：笔属性随后落在画布空间。"""
    data = _group_svg(
        canvas,
        width="0.525",
        dasharray="2.1,1.05",
        transform="matrix(2,0,0,3,10,20)",
    )

    root = ET.fromstring(normalize_svg_root(data, canvas).decode("utf-8"))
    group = root.find(f"{SVG_NS}g")
    assert group is not None
    assert group.get("transform") is None, "分组变换必须烘焙进子图元几何"

    path = group.find(f"{SVG_NS}path")
    assert path is not None
    assert path.get("d") == "M 10 20 L 30 20", "路径坐标必须已乘上变换矩阵"


def test_dasharray_is_absolute_millimetres(canvas):
    """线宽 < 0.5 时 Qt 写的是笔宽倍数：必须换算成绝对毫米。"""
    data = _group_svg(
        canvas,
        width="0.47625",
        dasharray="4,2",
        transform="matrix(1,0,0,1,0,0)",
    )

    root = ET.fromstring(normalize_svg_root(data, canvas).decode("utf-8"))
    group = root.find(f"{SVG_NS}g")

    assert group.get("stroke-dasharray") == "1.905,0.9525"
    assert group.get("stroke-width") == "0.47625"


@pytest.mark.parametrize(
    ("width", "dasharray", "expected"),
    (
        ("0.47625", "4,2", "1.905,0.9525"),
        ("0.525", "2.1,1.05", "2.1,1.05"),
        ("0.5", "4,2", "2,1"),
    ),
)
def test_dasharray_branch_is_normalized(canvas, width, dasharray, expected):
    """两种写入口径（笔宽倍数 / 绝对值）都要归一到绝对毫米。"""
    data = _group_svg(
        canvas, width=width, dasharray=dasharray, transform="matrix(1,0,0,1,0,0)"
    )

    root = ET.fromstring(normalize_svg_root(data, canvas).decode("utf-8"))
    group = root.find(f"{SVG_NS}g")

    assert group.get("stroke-dasharray") == expected


def test_vector_effect_is_removed(canvas):
    """non-scaling-stroke 会让渲染器按设备像素解释虚线，必须去掉。"""
    data = _group_svg(
        canvas,
        width="0.525",
        dasharray="2.1,1.05",
        transform="matrix(1,0,0,1,0,0)",
    )

    text = normalize_svg_root(data, canvas).decode("utf-8")

    assert "vector-effect" not in text


def _pen_group_svg(canvas: CanvasSpec, inner: str) -> bytes:
    body = (
        '<g fill="none" stroke="#c62828" stroke-width="0.525" '
        'stroke-dasharray="2.1,1.05" transform="matrix(1,0,0,1,10,20)">'
        f"{inner}</g>"
    )
    return _svg(canvas, body)


@pytest.mark.parametrize(
    "inner",
    (
        '<polyline points="1,2,3"/>',
        '<polyline points="a,b,c"/>',
        '<polygon points="1,2,3"/>',
        '<line x1="a" y1="2" x2="3" y2="4"/>',
    ),
)
def test_malformed_geometry_is_skipped_instead_of_crashing(canvas, inner):
    """畸形几何必须被安全放弃：既不崩溃，也不破坏原有变换语义。"""
    root = ET.fromstring(
        normalize_svg_root(_pen_group_svg(canvas, inner), canvas).decode("utf-8")
    )
    group = root.find(f"{SVG_NS}g")
    assert group is not None
    assert group.get("transform") is not None, "无法烘焙时必须保留原变换"


def test_polyline_and_line_are_baked(canvas):
    """polyline / line 的几何同样要烘焙进变换矩阵。"""
    root = ET.fromstring(
        normalize_svg_root(
            _pen_group_svg(canvas, '<polyline points="1,2,3,4"/>'), canvas
        ).decode("utf-8")
    )
    group = root.find(f"{SVG_NS}g")
    assert group.get("transform") is None
    polyline = group.find(f"{SVG_NS}polyline")
    assert polyline.get("points") == "11,22 13,24"

    root = ET.fromstring(
        normalize_svg_root(
            _pen_group_svg(canvas, '<line x1="1" y1="2" x2="3" y2="4"/>'), canvas
        ).decode("utf-8")
    )
    group = root.find(f"{SVG_NS}g")
    assert group.get("transform") is None
    line = group.find(f"{SVG_NS}line")
    assert (line.get("x1"), line.get("y1")) == ("11", "22")
    assert (line.get("x2"), line.get("y2")) == ("13", "24")

def test_child_with_own_transform_composes_matrices(canvas):
    """子图元自带变换时：分组矩阵要与之复合，几何本身不动。

    QSvgGenerator 一律输出 ``matrix(...)`` 形式（scale / translate 都会被转成
    矩阵），所以矩阵复合是真实导出路径。
    """
    inner = '<path transform="matrix(1,0,0,1,5,5)" d="M0,0 L10,0"/>'

    root = ET.fromstring(
        normalize_svg_root(_pen_group_svg(canvas, inner), canvas).decode("utf-8")
    )
    group = root.find(f"{SVG_NS}g")
    assert group.get("transform") is None

    path = group.find(f"{SVG_NS}path")
    assert path.get("transform") == "matrix(1,0,0,1,15,25)", "分组矩阵必须与子图元自身矩阵复合"
    assert path.get("d") == "M0,0 L10,0", "子图元自带变换时不改几何"


def test_child_with_non_matrix_transform_is_safely_skipped(canvas):
    """外来 SVG 的非矩阵变换（translate 等）：整组放弃烘焙，语义不变。"""
    inner = '<path transform="translate(5,5)" d="M0,0 L10,0"/>'

    root = ET.fromstring(
        normalize_svg_root(_pen_group_svg(canvas, inner), canvas).decode("utf-8")
    )
    group = root.find(f"{SVG_NS}g")
    assert group.get("transform") is not None, "无法解析的变换必须让整组放弃烘焙"
    path = group.find(f"{SVG_NS}path")
    assert path.get("d") == "M0,0 L10,0", "放弃烘焙时几何必须保持原样"


def test_line_with_missing_coordinates_is_skipped(canvas):
    """line 缺端点属性：无法烘焙，必须整组放弃而不是崩溃。"""
    inner = '<line x1="1" y1="2"/>'

    root = ET.fromstring(
        normalize_svg_root(_pen_group_svg(canvas, inner), canvas).decode("utf-8")
    )
    group = root.find(f"{SVG_NS}g")
    assert group.get("transform") is not None