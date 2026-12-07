"""PNG 元数据解析与规范化。

Qt PNG 插件能写入 pHYs，但当前版本不主动写 sRGB。导出工作台在编码阶段
重建必要的 PNG chunk，确保 8 bit RGBA、sRGB 声明和 DPI 一致，同时丢弃
可能携带路径或设备信息的文本/时间/EXIF chunk。
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

from src.core.export_math import dpi_to_pixels_per_meter

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PngFormatError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PngChunk:
    kind: bytes
    payload: bytes


@dataclass(frozen=True, slots=True)
class PngInfo:
    width: int
    height: int
    bit_depth: int
    color_type: int
    pixels_per_meter_x: int | None
    pixels_per_meter_y: int | None
    phys_unit: int | None
    has_srgb: bool
    chunks: tuple[PngChunk, ...]


def _pack_chunk(kind: bytes, payload: bytes) -> bytes:
    if len(kind) != 4:
        raise PngFormatError("PNG chunk 类型必须是 4 字节")
    crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def parse_png(data: bytes) -> PngInfo:
    if not data.startswith(PNG_SIGNATURE):
        raise PngFormatError("不是有效 PNG 文件")
    chunks: list[PngChunk] = []
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        if offset + 12 > len(data):
            raise PngFormatError("PNG chunk 长度不完整")
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        end = offset + 12 + length
        if end > len(data):
            raise PngFormatError("PNG chunk 数据不完整")
        kind = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        expected_crc = struct.unpack(">I", data[offset + 8 + length : end])[0]
        actual_crc = zlib.crc32(kind + payload) & 0xFFFFFFFF
        if expected_crc != actual_crc:
            raise PngFormatError(f"PNG {kind!r} chunk CRC 错误")
        chunks.append(PngChunk(kind, payload))
        offset = end
        if kind == b"IEND":
            break
    if offset != len(data):
        raise PngFormatError("PNG IEND 后存在多余数据")
    if not chunks or chunks[0].kind != b"IHDR" or chunks[-1].kind != b"IEND":
        raise PngFormatError("PNG 必须以 IHDR 开始、以 IEND 结束")
    if sum(chunk.kind == b"IHDR" for chunk in chunks) != 1:
        raise PngFormatError("PNG IHDR 数量必须为 1")
    if sum(chunk.kind == b"IEND" for chunk in chunks) != 1:
        raise PngFormatError("PNG IEND 数量必须为 1")

    ihdr = chunks[0].payload
    if len(ihdr) != 13:
        raise PngFormatError("PNG IHDR 长度必须为 13")
    width, height, bit_depth, color_type, compression, filtering, interlace = (
        struct.unpack(">IIBBBBB", ihdr)
    )
    if compression != 0 or filtering != 0 or interlace != 0:
        raise PngFormatError("只支持非交错的标准 PNG 编码")

    ppm_x = ppm_y = unit = None
    for chunk in chunks:
        if chunk.kind != b"pHYs":
            continue
        if len(chunk.payload) != 9:
            raise PngFormatError("PNG pHYs 长度必须为 9")
        ppm_x, ppm_y, unit = struct.unpack(">IIB", chunk.payload)
        break
    return PngInfo(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        pixels_per_meter_x=ppm_x,
        pixels_per_meter_y=ppm_y,
        phys_unit=unit,
        has_srgb=any(chunk.kind == b"sRGB" for chunk in chunks),
        chunks=tuple(chunks),
    )


def _srgb_chunk() -> bytes:
    # rendering intent 0 = perceptual，符合普通报告图片用途。
    return _pack_chunk(b"sRGB", b"\x00")


def _phys_chunk(dpi: float) -> bytes:
    ppm = dpi_to_pixels_per_meter(dpi)
    return _pack_chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1))


def canonicalize_png(
    data: bytes, *, expected_width: int, expected_height: int, dpi: float
) -> bytes:
    """校验并重建导出 PNG 的必要 metadata。

    返回顺序固定为 IHDR、sRGB、pHYs、IDAT、IEND。曲线像素数据不做重编码，
    因此不会引入第二次有损/无压缩路径。
    """

    info = parse_png(data)
    if (info.width, info.height) != (expected_width, expected_height):
        raise PngFormatError(
            f"PNG 尺寸 {(info.width, info.height)} 与预期 "
            f"{(expected_width, expected_height)} 不一致"
        )
    if info.bit_depth != 8 or info.color_type != 6:
        raise PngFormatError("导出 PNG 必须是 8 bit RGBA（color type 6）")
    idat = [chunk for chunk in info.chunks if chunk.kind == b"IDAT"]
    if not idat:
        raise PngFormatError("PNG 缺少 IDAT 数据")
    first_idat = next(index for index, chunk in enumerate(info.chunks) if chunk.kind == b"IDAT")
    last_idat = max(index for index, chunk in enumerate(info.chunks) if chunk.kind == b"IDAT")
    if any(chunk.kind != b"IDAT" for chunk in info.chunks[first_idat : last_idat + 1]):
        raise PngFormatError("PNG IDAT chunk 必须连续")

    output = bytearray()
    output.extend(PNG_SIGNATURE)
    output.extend(_pack_chunk(b"IHDR", info.chunks[0].payload))
    output.extend(_srgb_chunk())
    output.extend(_phys_chunk(dpi))
    # Qt 可能把同一个 zlib 流拆成多个 IDAT；合并 chunk 而不改动压缩数据。
    output.extend(_pack_chunk(b"IDAT", b"".join(chunk.payload for chunk in idat)))
    output.extend(_pack_chunk(b"IEND", b""))
    return bytes(output)
