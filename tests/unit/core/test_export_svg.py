from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import replace

import pytest

from src.core.export_math import PPT_16_9_SIZE_MM, contain_frame
from src.core.export_models import (
    BackgroundMode,
    CanvasPreset,
    CanvasSpec,
    LengthUnit,
)
from src.core.export_svg import (
    SvgFormatError,
    normalize_svg_root,
    parse_svg,
    validate_svg_file,
)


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


def _svg(width: float, height: float, view_box: str, body: str = "") -> bytes:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" '
        f'height="{height}mm" viewBox="{view_box}">{body}</svg>'
    ).encode()


def test_parse_svg_accepts_exact_physical_size_and_vector_roles(canvas):
    data = _svg(
        canvas.size.width_mm,
        canvas.size.height_mm,
        f"0 0 {canvas.size.width_mm} {canvas.size.height_mm}",
        '<path d="M0 0L1 1"/><text x="1" y="2">中文</text>',
    )

    info = parse_svg(data, canvas)

    assert info.width_mm == pytest.approx(canvas.size.width_mm)
    assert info.height_mm == pytest.approx(canvas.size.height_mm)
    assert info.has_text and info.has_path


@pytest.mark.parametrize(
    ("width", "height", "view_box"),
    (
        (338.667, 190.5, "0 0 338.667 190.5"),
        (33.3587, 16.6793, "0 0 33.3333 16.6667"),
        (999.998, 500.041, "0 0 1000 500"),
        (0.0, 0.0, "0 0 0.01 0.02"),
    ),
)
def test_normalize_svg_root_corrects_only_physical_size(
    canvas, width, height, view_box
):
    size = tuple(float(part) for part in view_box.split()[2:])
    canvas = replace(canvas, size=type(canvas.size)(*size))
    body = '<path id="curve" d="M0 0L10 10"/><text>保留图元</text>'
    data = _svg(width, height, view_box, body)

    normalized = normalize_svg_root(data, canvas)
    root = ET.fromstring(normalized)

    assert float(root.get("width")[:-2]) == pytest.approx(size[0], abs=1e-6)
    assert float(root.get("height")[:-2]) == pytest.approx(size[1], abs=1e-6)
    assert root.get("viewBox") == view_box
    assert len(list(root)) == 2
    assert root[0].attrib == {"id": "curve", "d": "M0 0L10 10"}
    assert root[1].text == "保留图元"
    assert parse_svg(normalized, canvas).has_path


@pytest.mark.parametrize(
    "body",
    (
        "<image href='#fragment'/>",
        "<script>alert(1)</script>",
        "<foreignObject><div/></foreignObject>",
        '<path href="https://example.invalid/remote.svg"/>',
        '<path href="file:demo.svg"/>',
        '<path style="fill:url(https://example.invalid/remote.svg#paint)"/>',
        '<path style="fill:url(file:demo.svg#paint)"/>',
        '<path onload="alert(1)"/>',
        "<style>@import url(https://example.invalid/remote.css);</style>",
        '<path marker-start="url(https://example.invalid/remote.svg#marker)"/>',
        '<animate attributeName="href" values="https://example.invalid/remote.svg"/>',
        '<a href="https://example.invalid/remote.svg"><path/></a>',
        '<path style="behavior:url(remote.htc)"/>',
        '<path style="fill:u\\72l(https://example.invalid/remote.svg#paint)"/>',
        '<path fill="image-set(https://example.invalid/remote.svg)"/>',
        '<path xmlns:e="urn:demo" e:href="#local"/>',
        '<path xml:base="https://example.invalid/base/"/>',
    ),
)
def test_parse_svg_rejects_non_vector_or_external_resources(canvas, body):
    data = _svg(338.667, 190.5, "0 0 338.667 190.5", body)

    with pytest.raises(SvgFormatError):
        parse_svg(data, canvas)


def test_parse_svg_rejects_processing_instructions(canvas):
    data = _svg(338.667, 190.5, "0 0 338.667 190.5").replace(
        b"<svg", b'<?xml-stylesheet href="remote.css"?><svg', 1
    )

    with pytest.raises(SvgFormatError, match="处理指令"):
        parse_svg(data, canvas)


def test_parse_svg_rejects_processing_instructions_and_dtd_in_non_utf8(canvas):
    prefix = '<?xml version="1.0" encoding="UTF-16"?>'
    body = '<svg xmlns="http://www.w3.org/2000/svg" width="1mm" height="1mm"/>'
    samples = (
        prefix + '<?xml-stylesheet href="remote.css"?>' + body,
        prefix + '<!DOCTYPE svg [<!ENTITY x "boom">]>' + body,
    )

    for sample in samples:
        with pytest.raises(SvgFormatError, match="UTF-8"):
            parse_svg(sample.encode("utf-16-le"), canvas)


def test_parse_svg_accepts_bom_and_escaped_markup_in_comments(canvas):
    data = _svg(
        338.667,
        190.5,
        "0 0 338.667 190.5",
        "<!-- &lt;?xml-stylesheet?&gt; &lt;!DOCTYPE svg&gt; -->"
        "<![CDATA[<?not-an-instruction?> <!DOCTYPE svg>]]><path/>",
    )

    assert parse_svg(b"\xef\xbb\xbf" + data, canvas).has_path


def test_parse_svg_accepts_static_internal_vector_features(canvas):
    body = (
        '<defs><linearGradient id="paint"><stop offset="0" stop-color="#fff"/>'
        '</linearGradient><clipPath id="clip"><rect width="5" height="5"/>'
        '</clipPath></defs><g clip-path="url(#clip)">'
        '<path fill="url(#paint)" d="M0 0L1 1"/></g>'
    )

    assert parse_svg(_svg(338.667, 190.5, "0 0 338.667 190.5", body), canvas).has_path


def test_parse_svg_accepts_internal_reference_with_xml_whitespace(canvas):
    body = (
        '<defs><linearGradient id="paint"/></defs>'
        '<path fill="url(&#10;#p&#10;)" d="M0 0L1 1"/>'
    )

    assert parse_svg(_svg(338.667, 190.5, "0 0 338.667 190.5", body), canvas).has_path


@pytest.mark.parametrize(
    "data",
    (
        b'<!DOCTYPE svg [<!ENTITY x "boom">]><svg/>',
        b"<svg>",
        b"",
        b"<html/>",
        b'<svg xmlns="http://www.w3.org/2000/svg" width="1px" height="1px" viewBox="0 0 1 1"/>',
    ),
)
def test_parse_svg_rejects_invalid_or_ambiguous_documents(canvas, data):
    with pytest.raises(SvgFormatError):
        parse_svg(data, canvas)


def test_parse_svg_rejects_view_box_drift_even_when_root_size_is_repairable(canvas):
    data = _svg(338.667, 190.5, "0 0 338.7 190.5")

    with pytest.raises(SvgFormatError, match="viewBox"):
        normalize_svg_root(data, canvas)


def test_parse_svg_rejects_strict_size_drift(canvas):
    data = _svg(338.7, 190.5, "0 0 338.667 190.5")

    with pytest.raises(SvgFormatError, match="物理尺寸"):
        parse_svg(data, canvas)


def test_validate_svg_file_reads_independent_bytes(canvas, tmp_path):
    path = tmp_path / "demo.svg"
    path.write_bytes(_svg(338.667, 190.5, "0 0 338.667 190.5", "<path/>"))

    assert validate_svg_file(path, canvas).has_path


def test_parse_svg_rejects_oversize_document(canvas, monkeypatch):
    monkeypatch.setattr("src.core.export_svg.MAX_SVG_BYTES", 8)

    with pytest.raises(SvgFormatError, match="大小上限"):
        parse_svg(_svg(338.667, 190.5, "0 0 338.667 190.5"), canvas)
