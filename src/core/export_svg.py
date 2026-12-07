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


def normalize_svg_root(data: bytes, canvas: CanvasSpec) -> bytes:
    """仅规范化根物理尺寸，不重写 viewBox 或任何矢量图元。"""

    parse_svg(data, canvas, strict_root_size=False)
    root = _parse_xml(data.decode("utf-8"))
    root.set("width", _format_mm(canvas.size.width_mm))
    root.set("height", _format_mm(canvas.size.height_mm))
    normalized = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    parse_svg(normalized, canvas)
    return normalized


def validate_svg_file(path: Path, canvas: CanvasSpec) -> SvgInfo:
    return parse_svg(Path(path).read_bytes(), canvas)
