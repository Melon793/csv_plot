"""SVG 根尺寸规范化与独立安全校验。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from src.core.export_models import CanvasSpec


SVG_NAMESPACE = "http://www.w3.org/2000/svg"
XLINK_NAMESPACE = "http://www.w3.org/1999/xlink"
MAX_SVG_BYTES = 128 * 1024 * 1024
SVG_SIZE_TOLERANCE_MM = 0.01
_LENGTH_MM = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?mm$")
_FORBIDDEN_TAGS = {
    "image",
    "script",
    "style",
    "foreignObject",
    "animate",
    "animateMotion",
    "animateTransform",
    "set",
}
_ALLOWED_TAGS = {
    "svg",
    "g",
    "defs",
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "text",
    "tspan",
    "linearGradient",
    "radialGradient",
    "stop",
    "clipPath",
    "mask",
    "pattern",
    "marker",
    "use",
    "symbol",
    "title",
    "desc",
    "metadata",
}
_ALLOWED_ATTRIBUTES = {
    "id",
    "version",
    "baseProfile",
    "class",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
    "d",
    "points",
    "viewBox",
    "preserveAspectRatio",
    "transform",
    "href",
    "opacity",
    "display",
    "visibility",
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-miterlimit",
    "stroke-dasharray",
    "stroke-dashoffset",
    "color",
    "color-interpolation",
    "clip-path",
    "clip-rule",
    "mask",
    "filter",
    "marker-start",
    "marker-mid",
    "marker-end",
    "stop-color",
    "stop-opacity",
    "offset",
    "gradientTransform",
    "gradientUnits",
    "spreadMethod",
    "patternContentUnits",
    "patternTransform",
    "patternUnits",
    "font-family",
    "font-size",
    "font-style",
    "font-weight",
    "font-variant",
    "text-anchor",
    "text-decoration",
    "letter-spacing",
    "word-spacing",
    "dominant-baseline",
    "alignment-baseline",
    "baseline-shift",
    "writing-mode",
    "vector-effect",
    "shape-rendering",
    "text-rendering",
    "xml:space",
    "xlink:href",
}
_RESOURCE_ATTRIBUTES = {
    "fill",
    "stroke",
    "clip-path",
    "mask",
    "filter",
    "marker-start",
    "marker-mid",
    "marker-end",
}
ET.register_namespace("", SVG_NAMESPACE)
ET.register_namespace("xlink", XLINK_NAMESPACE)


class SvgFormatError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SvgInfo:
    width_mm: float
    height_mm: float
    view_box: tuple[float, float, float, float]
    has_text: bool
    has_path: bool


def _parse_length_mm(value: str | None, name: str, *, allow_zero: bool) -> float:
    if value is None or not _LENGTH_MM.fullmatch(value.strip()):
        raise SvgFormatError(f"SVG 根 {name} 必须显式使用 mm")
    number = float(value.strip()[:-2])
    if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
        raise SvgFormatError(f"SVG 根 {name} 必须是有限正数")
    return number


def _parse_view_box(value: str | None) -> tuple[float, float, float, float]:
    if value is None:
        raise SvgFormatError("SVG 根缺少 viewBox")
    try:
        numbers = tuple(float(part) for part in value.replace(",", " ").split())
    except ValueError as exc:
        raise SvgFormatError("SVG viewBox 含非法数值") from exc
    if len(numbers) != 4 or not all(math.isfinite(number) for number in numbers):
        raise SvgFormatError("SVG viewBox 必须是四个有限数")
    if numbers[2] <= 0 or numbers[3] <= 0:
        raise SvgFormatError("SVG viewBox 宽高必须为正")
    return numbers


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class _SvgTreeBuilder(ET.TreeBuilder):
    def pi(self, target: str, text: str | None) -> None:
        raise SvgFormatError("SVG 不允许处理指令")

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise SvgFormatError("SVG 不允许 DTD 或实体声明")


def _parse_xml(text: str) -> ET.Element:
    parser = ET.XMLParser(target=_SvgTreeBuilder())
    try:
        return ET.fromstring(text, parser=parser)
    except SvgFormatError:
        raise
    except (ET.ParseError, UnicodeError, ValueError) as exc:
        raise SvgFormatError(f"SVG XML 无效：{exc}") from exc


def _validate_attributes(element: ET.Element) -> None:
    for name, value in element.attrib.items():
        if name.startswith("{"):
            namespace, separator, local_name = name[1:].partition("}")
            if not separator or namespace not in {
                "http://www.w3.org/XML/1998/namespace",
                XLINK_NAMESPACE,
            }:
                raise SvgFormatError("SVG 属性命名空间超出闭合矢量域")
            qualified_name = (
                ("xml:" if namespace.endswith("1998/namespace") else "xlink:")
                + local_name
            )
        else:
            qualified_name = name
        if qualified_name not in _ALLOWED_ATTRIBUTES:
            raise SvgFormatError(f"SVG 属性超出闭合矢量域：{qualified_name}")
        if qualified_name in {"href", "xlink:href"} and not value.startswith("#"):
            raise SvgFormatError("SVG 不允许外链或非片段引用")
        if qualified_name in _RESOURCE_ATTRIBUTES:
            if "\\" in value:
                raise SvgFormatError("SVG 资源引用不允许 CSS 转义")
            references = re.findall(
                r"url\((.*?)\)", value, flags=re.IGNORECASE | re.DOTALL
            )
            tokens = ("url", "image-set")
            if any(token in value.lower() for token in tokens) and (
                re.sub(
                    r"url\(.*?\)",
                    "",
                    value,
                    flags=re.IGNORECASE | re.DOTALL,
                ).strip()
                or any(
                    not reference.strip().strip("\"'").startswith("#")
                    for reference in references
                )
            ):
                raise SvgFormatError("SVG 资源引用只允许内部片段")


def parse_svg(
    data: bytes, canvas: CanvasSpec, *, strict_root_size: bool = True
) -> SvgInfo:
    if not isinstance(data, bytes) or not data:
        raise SvgFormatError("SVG 内容不能为空")
    if b"\x00" in data:
        raise SvgFormatError("SVG 必须使用 UTF-8 编码且不含 NUL")
    if len(data) > MAX_SVG_BYTES:
        raise SvgFormatError("SVG 文件超过大小上限")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeError as exc:
        raise SvgFormatError("SVG 必须使用 UTF-8 编码") from exc
    root = _parse_xml(text)
    if root.tag not in {f"{{{SVG_NAMESPACE}}}svg", "svg"}:
        raise SvgFormatError("SVG 根节点必须是 <svg>")

    width = _parse_length_mm(
        root.get("width"), "width", allow_zero=not strict_root_size
    )
    height = _parse_length_mm(
        root.get("height"), "height", allow_zero=not strict_root_size
    )
    view_box = _parse_view_box(root.get("viewBox"))
    expected_view_box = (0.0, 0.0, canvas.size.width_mm, canvas.size.height_mm)
    if any(
        abs(actual - target) > SVG_SIZE_TOLERANCE_MM
        for actual, target in zip(view_box, expected_view_box, strict=True)
    ):
        raise SvgFormatError(
            f"SVG viewBox 与画布不一致：{view_box}，预期 {expected_view_box}"
        )
    if strict_root_size and any(
        abs(actual - target) > SVG_SIZE_TOLERANCE_MM
        for actual, target in zip(
            (width, height),
            (canvas.size.width_mm, canvas.size.height_mm),
            strict=True,
        )
    ):
        raise SvgFormatError(f"SVG 物理尺寸与画布不一致：{width}×{height} mm")

    has_text = has_path = False
    for element in root.iter():
        if element.tag.startswith("{") and (
            element.tag.partition("}")[0][1:] != SVG_NAMESPACE
        ):
            raise SvgFormatError("SVG 图元命名空间超出闭合矢量域")
        name = _local_name(element.tag)
        if name in _FORBIDDEN_TAGS:
            raise SvgFormatError(f"SVG 不允许 <{name}>")
        if name not in _ALLOWED_TAGS:
            raise SvgFormatError(f"SVG 图元超出闭合矢量域：<{name}>")
        _validate_attributes(element)
        has_text = has_text or name == "text"
        has_path = has_path or name == "path"
    return SvgInfo(width, height, view_box, has_text, has_path)


def _format_mm(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") + "mm"


#: Qt 内置虚线样式的「笔宽倍数」表（与 style_parity._DEFAULT_DASH_PATTERNS 同源）
_KNOWN_DASH_MULTIPLES = (
    (4.0, 2.0),
    (1.0, 2.0),
    (4.0, 2.0, 1.0, 2.0),
    (4.0, 2.0, 1.0, 2.0, 1.0, 2.0),
)

#: 单位矩阵：用于「能否烘焙」的无损探测（探测结论与实际矩阵无关）
_IDENTITY_MATRIX = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _format_number(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text if text else "0"


def _same_pattern(candidate, known) -> bool:
    if len(candidate) != len(known):
        return False
    return all(
        abs(a - b) <= 1e-6 * max(1.0, abs(b))
        for a, b in zip(candidate, known)
    )


def _dash_multiples(values: list[float], width: float) -> list[float]:
    """判定 Qt 写出的 dasharray 是「笔宽倍数」还是「绝对毫米」，返回笔宽倍数。

    QSvgGenerator 按线宽分支：线宽 ≥ 0.5 写「倍数×线宽」（已是绝对值），
    线宽 < 0.5 直接写「倍数」（相对线宽）——同一根曲线在不同预设下会得到
    长度差近一倍的虚线。这里用「候选值命中内置虚线预设」反推 Qt 走了哪个
    分支；两者都不命中（用户自定义虚线）时退回线宽阈值。
    """
    raw = tuple(values)
    scaled = tuple(value / width for value in values)
    matched = [
        candidate
        for candidate in (raw, scaled)
        if any(_same_pattern(candidate, known) for known in _KNOWN_DASH_MULTIPLES)
    ]
    if matched:
        # 取数值更小的那个：倍数本身比它的倍数更小
        return list(min(matched, key=lambda candidate: max(candidate)))
    # 未知（用户自定义）虚线：退回 Qt 的分支阈值
    if width >= 0.5:
        return list(scaled)
    return list(raw)


#: 路径命令 → 该命令消耗的坐标个数（M/L 2 个、C 6 个、Q 4 个；Z 不带坐标）
_PATH_COMMAND_COORDS = {"M": 2, "L": 2, "C": 6, "Q": 4}

#: 变换矩阵与路径数据的词法
_MATRIX_RE = re.compile(r"matrix\(([^)]*)\)")
_TOKEN_RE = re.compile(r"[A-Za-z]|-?\d*\.?\d+(?:[eE][+-]?\d+)?")


def _parse_matrix(value: str | None):
    """解析 matrix(a b c d e f)；不是 matrix 或解析失败时返回 None。"""
    if not value:
        return None
    match = _MATRIX_RE.search(value)
    if match is None:
        return None
    try:
        numbers = [float(part) for part in match.group(1).replace(",", " ").split()]
    except ValueError:
        return None
    if len(numbers) != 6:
        return None
    return numbers


def _is_identity(matrix) -> bool:
    a, b, c, d, e, f = matrix
    return (
        abs(a - 1.0) < 1e-9
        and abs(b) < 1e-9
        and abs(c) < 1e-9
        and abs(d - 1.0) < 1e-9
        and abs(e) < 1e-9
        and abs(f) < 1e-9
    )


def _apply_matrix(matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = matrix
    return (a * x + c * y + e, b * x + d * y + f)


def _multiply_matrices(outer, inner):
    """矩阵复合：先施加 inner 再施加 outer。"""
    a1, b1, c1, d1, e1, f1 = outer
    a2, b2, c2, d2, e2, f2 = inner
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _format_matrix(matrix) -> str:
    return "matrix(" + ",".join(_format_number(value) for value in matrix) + ")"


def _transform_path_data(data: str, matrix) -> str | None:
    """把路径的绝对坐标按矩阵变换；遇到不支持的命令返回 None。

    只支持绝对坐标的 M / L / C / Q / Z：相对命令与弧线（A）在非均匀变换下
    语义会变，交给调用方放弃烘焙。
    """
    tokens = _TOKEN_RE.findall(data)
    if not tokens:
        return None
    out: list[str] = []
    index = 0
    command = None
    while index < len(tokens):
        token = tokens[index]
        if token.isalpha():
            command = token
            index += 1
            if command == "Z":
                out.append("Z")
                continue
            if command not in _PATH_COMMAND_COORDS:
                return None
            continue
        if command is None:
            return None
        count = _PATH_COMMAND_COORDS.get(command)
        if count is None or index + count > len(tokens):
            return None
        try:
            numbers = [float(tokens[index + offset]) for offset in range(count)]
        except ValueError:
            return None
        moved = [
            _apply_matrix(matrix, numbers[i], numbers[i + 1])
            for i in range(0, count, 2)
        ]
        out.append(command + " " + " ".join(_format_number(value) for pair in moved for value in pair))
        index += count
        if command == "M":
            command = "L"
    if not out:
        return None
    return " ".join(out)


def _transform_points(points: str, matrix) -> str | None:
    """把 polyline / polygon 的点列按矩阵变换。"""
    tokens = _TOKEN_RE.findall(points)
    if not tokens or len(tokens) % 2:
        return None
    try:
        numbers = [float(token) for token in tokens]
    except ValueError:
        return None
    moved = [
        _apply_matrix(matrix, numbers[i], numbers[i + 1])
        for i in range(0, len(numbers), 2)
    ]
    return " ".join(
        f"{_format_number(x)},{_format_number(y)}" for x, y in moved
    )


def _can_bake_child(child: ET.Element) -> bool:
    """子图元能否被烘焙（文本 / 矩形等变换后语义会变，一律放弃）。"""
    tag = _local_name(child.tag)
    if child.get("transform"):
        return _parse_matrix(child.get("transform")) is not None
    if tag == "path":
        data = child.get("d")
        return bool(data) and _transform_path_data(data, _IDENTITY_MATRIX) is not None
    if tag in ("polyline", "polygon"):
        points = child.get("points")
        return bool(points) and _transform_points(points, _IDENTITY_MATRIX) is not None
    if tag == "line":
        values = [child.get(name) for name in ("x1", "y1", "x2", "y2")]
        if not all(values):
            return False
        try:
            [float(value) for value in values]
        except ValueError:
            return False
        return True
    return False


def _bake_child(child: ET.Element, matrix) -> None:
    """把矩阵施加到子图元（自带变换的子图元合成矩阵，不动几何）。"""
    tag = _local_name(child.tag)
    own = child.get("transform")
    if own:
        own_matrix = _parse_matrix(own)
        if own_matrix is not None:
            child.set("transform", _format_matrix(_multiply_matrices(matrix, own_matrix)))
        return
    if tag == "path":
        data = _transform_path_data(child.get("d"), matrix)
        if data is not None:
            child.set("d", data)
    elif tag in ("polyline", "polygon"):
        points = _transform_points(child.get("points"), matrix)
        if points is not None:
            child.set("points", points)
    elif tag == "line":
        try:
            x1, y1 = _apply_matrix(matrix, float(child.get("x1")), float(child.get("y1")))
            x2, y2 = _apply_matrix(matrix, float(child.get("x2")), float(child.get("y2")))
        except (TypeError, ValueError):
            return
        child.set("x1", _format_number(x1))
        child.set("y1", _format_number(y1))
        child.set("x2", _format_number(x2))
        child.set("y2", _format_number(y2))


def _bake_group_transform(group: ET.Element, matrix) -> bool:
    """把分组变换烘焙进子图元几何；成功返回 True，失败时不做任何改动。"""
    for child in group:
        if not _can_bake_child(child):
            return False
    for child in group:
        _bake_child(child, matrix)
    group.attrib.pop("transform", None)
    return True


def _bake_pen_groups(root: ET.Element) -> None:
    """把「带笔属性的分组」的变换烘焙进子图元几何。

    Qt 把每个绘制分组写成 <g transform=\"matrix(...)\">，笔属性（线宽、虚线）
    写在分组上 → 它们落在**变换之前**的局部空间：线宽与虚线会被变换再放大
    一次（横纵量纲差异大时可达百倍），同一根曲线在不同预设下得到长度差近一
    倍的虚线。Qt 用 vector-effect=\"non-scaling-stroke\" 兜住线宽，但那让
    浏览器按设备像素解释虚线，缩放后与 PNG 对不上。

    把变换烘焙进几何后，分组不再带变换 → 笔属性落在画布空间（用户单位 = mm），
    线宽与虚线都随图缩放，与 PNG 的物理尺寸一致。
    """
    for group in root.iter():
        if _local_name(group.tag) != "g":
            continue
        if not (group.get("stroke-width") or group.get("stroke-dasharray")):
            continue
        matrix = _parse_matrix(group.get("transform"))
        if matrix is None or _is_identity(matrix):
            continue
        _bake_group_transform(group, matrix)


def _normalize_dashes_in(
    element: ET.Element,
    inherited_width: str | None,
    *,
    canvas_space: bool,
) -> None:
    """把元素及其子树的虚线归一为绝对毫米（仅画布空间的元素）。"""
    if canvas_space:
        element.attrib.pop("vector-effect", None)
    width_text = element.get("stroke-width") or inherited_width
    raw = element.get("stroke-dasharray")
    if canvas_space and raw and width_text:
        text = raw.strip().lower()
        if text and text != "none":
            try:
                values = [float(part) for part in text.replace(",", " ").split()]
                line_width = float(width_text)
            except ValueError:
                values = []
                line_width = 0.0
            if values and line_width > 0:
                multiples = _dash_multiples(values, line_width)
                absolute = [value * line_width for value in multiples]
                element.set(
                    "stroke-dasharray",
                    ",".join(_format_number(value) for value in absolute),
                )
    child_space = canvas_space
    own = element.get("transform")
    if own:
        matrix = _parse_matrix(own)
        if matrix is not None and not _is_identity(matrix):
            child_space = False
    for child in element:
        _normalize_dashes_in(child, width_text, canvas_space=child_space)


def _normalize_stroke_dashes(root: ET.Element) -> None:
    """归一 SVG 的线宽与虚线：让它们落在画布空间（用户单位 = mm）。

    配合 _bake_pen_groups：烘焙后带笔属性的分组不再带变换，其笔属性即画布
    空间语义；此时去掉 vector-effect（否则渲染器按设备像素解释虚线，缩放后
    与 PNG 对不上），并把 dasharray 从 Qt 的「笔宽倍数」写法换算成绝对毫米
    （QSvgGenerator 在线宽 < 0.5 时直接写倍数，跨预设不自洽）。
    """
    _bake_pen_groups(root)
    _normalize_dashes_in(root, None, canvas_space=True)


def normalize_svg_root(data: bytes, canvas: CanvasSpec) -> bytes:
    """规范化根物理尺寸，并把虚线归一为绝对毫米。

    不重写 viewBox，也不改动任何图元的几何：只做两件与渲染口径有关的事——
    根 width/height 写成画布物理尺寸；虚线去掉 non-scaling-stroke 并把
    dasharray 换算成绝对毫米（Qt 写出的笔宽倍数语义在跨预设时不自洽）。
    """

    parse_svg(data, canvas, strict_root_size=False)
    root = _parse_xml(data.decode("utf-8"))
    root.set("width", _format_mm(canvas.size.width_mm))
    root.set("height", _format_mm(canvas.size.height_mm))
    _normalize_stroke_dashes(root)
    normalized = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    parse_svg(normalized, canvas)
    return normalized


def validate_svg_file(path: Path, canvas: CanvasSpec) -> SvgInfo:
    return parse_svg(Path(path).read_bytes(), canvas)
