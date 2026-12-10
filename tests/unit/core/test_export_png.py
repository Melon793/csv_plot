from __future__ import annotations

import struct
import zlib

import pytest

from src.core.export_math import dpi_to_pixels_per_meter
from src.core.export_png import (
    PNG_SIGNATURE,
    PngFormatError,
    canonicalize_png,
    parse_png,
)


def _chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def _png(
    *,
    width: int = 2,
    height: int = 1,
    color_type: int = 6,
    extra_chunks: tuple[tuple[bytes, bytes], ...] = (),
) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    channels = 4 if color_type == 6 else 3
    raw = b"".join(b"\x00" + b"\x10\x20\x30\xff"[:channels] * width for _ in range(height))
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + b"".join(_chunk(kind, payload) for kind, payload in extra_chunks)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def test_parse_png_reads_dimensions_and_metadata():
    ppm = dpi_to_pixels_per_meter(300)
    data = _png(
        extra_chunks=(
            (b"pHYs", struct.pack(">IIB", ppm, ppm, 1)),
            (b"sRGB", b"\x00"),
        )
    )
    info = parse_png(data)
    assert (info.width, info.height) == (2, 1)
    assert (info.bit_depth, info.color_type) == (8, 6)
    assert (info.pixels_per_meter_x, info.pixels_per_meter_y, info.phys_unit) == (
        ppm,
        ppm,
        1,
    )
    assert info.has_srgb


def test_canonicalize_adds_srgb_and_phys_and_drops_text_metadata():
    data = _png(extra_chunks=((b"tEXt", b"path\x00Demo"),))
    fixed = canonicalize_png(data, expected_width=2, expected_height=1, dpi=300)
    info = parse_png(fixed)
    assert [chunk.kind for chunk in info.chunks] == [
        b"IHDR",
        b"sRGB",
        b"pHYs",
        b"IDAT",
        b"IEND",
    ]
    assert info.has_srgb
    assert info.pixels_per_meter_x == dpi_to_pixels_per_meter(300)
    assert info.phys_unit == 1
    assert b"tEXt" not in fixed
    assert b"Demo" not in fixed


def test_canonicalize_replaces_wrong_phys_without_touching_idat():
    data = _png(extra_chunks=((b"pHYs", struct.pack(">IIB", 72, 72, 1)),))
    original_idat = next(chunk.payload for chunk in parse_png(data).chunks if chunk.kind == b"IDAT")
    fixed = canonicalize_png(data, expected_width=2, expected_height=1, dpi=600)
    info = parse_png(fixed)
    fixed_idat = next(chunk.payload for chunk in info.chunks if chunk.kind == b"IDAT")
    assert fixed_idat == original_idat
    assert info.pixels_per_meter_x == dpi_to_pixels_per_meter(600)


def test_canonicalize_rejects_wrong_dimensions_and_color_type():
    with pytest.raises(PngFormatError):
        canonicalize_png(_png(), expected_width=3, expected_height=1, dpi=300)
    with pytest.raises(PngFormatError):
        canonicalize_png(_png(color_type=2), expected_width=2, expected_height=1, dpi=300)


def test_parse_png_rejects_crc_corruption_and_trailing_data():
    data = bytearray(_png())
    data[30] ^= 0xFF
    with pytest.raises(PngFormatError):
        parse_png(bytes(data))
    with pytest.raises(PngFormatError):
        parse_png(_png() + b"trailing")


def test_canonicalize_merges_idat_without_reencoding_pixels():
    ihdr = struct.pack(">IIBBBBB", 2, 1, 8, 6, 0, 0, 0)
    raw = b"\x00\x10\x20\x30\xff\x40\x50\x60\x80"
    compressed = zlib.compress(raw)
    data = (
        PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed[:3])
        + _chunk(b"IDAT", compressed[3:])
        + _chunk(b"IEND", b"")
    )

    fixed = canonicalize_png(data, expected_width=2, expected_height=1, dpi=300)
    chunks = parse_png(fixed).chunks
    idat = [chunk for chunk in chunks if chunk.kind == b"IDAT"]

    assert len(idat) == 1
    assert idat[0].payload == compressed
    assert zlib.decompress(idat[0].payload) == raw
