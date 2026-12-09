"""身份展示工具（R5 / R6 / R8 共用，纯文本层）。

三条纪律：

1. 界面永远不显示内部名（含 ``_G{gi}``）；内部名只作逻辑键与剪贴板内容；
2. 裸名优先取 loader 的 ``VarMetadata.original_name``，无 meta 才回退
   ``_G\\d+$`` 正则剥离；
3. 来源索引缺失（CSV / Excel）时降级为空，绝不抛异常。

批量场景（变量列表 / 编辑器）应先把 ``get_source_index()`` 的结果取一次，
通过 ``index=`` 传入，避免每行重复复制整份索引；``index=None`` 时才自行
向 loader 取。
"""

from __future__ import annotations

import re

from src.data.mdf_attribution import (
    LABEL_DEVICE,
    LABEL_ECU,
    LABEL_GROUP,
    build_attribution_rows,
)

_SUFFIX_RE = re.compile(r"_G\d+$")
_EMPTY_UNITS = ("", "-")


def _meta(loader, name: str):
    try:
        get_meta = getattr(loader, "get_metadata", None)
        if not callable(get_meta):
            return None
        return get_meta(name)
    except (KeyError, AttributeError, RuntimeError):
        # KeyError：变量不存在 / 数据源已关闭（MDF loader 的统一降级契约）；
        # AttributeError：loader 是缺方法的替身；
        # RuntimeError：底层 C++ 对象已析构（PySide6 的
        # "Internal C++ object already deleted"）。
        # 显示层（含**绘制期**的徽标计算）必须吞掉这些异常，
        # 否则异常会在 Qt 绘制回调里冒泡，把整张表的绘制打断。
        return None


def bare_name(name: str, loader=None, identity=None) -> str:
    """显示用裸名：优先 loader 的 original_name，其次身份条目 original_name，
    最后按旧正则回退剥离组号后缀。

    ``identity`` 是模板侧身份条目（含 ``original_name``）：模板名天然可能不在
    当前 loader 里，此时 meta 路径拿不到裸名，会把内部名原样漏给用户
    （C4）。有身份条目时用它兜底，与名称形状无关。
    """
    meta = _meta(loader, name)
    original = getattr(meta, "original_name", "") if meta is not None else ""
    if isinstance(original, str) and original:
        return original
    if isinstance(identity, dict):
        # 模板侧身份兜底：模板名可能不在当前 loader 里（meta 取不到），
        # 此时按名称形状回退会把内部名原样漏给用户。
        on = identity.get("original_name")
        if isinstance(on, str) and on:
            return on
    return _SUFFIX_RE.sub("", str(name or ""))


def load_source_index(loader) -> dict:
    """安全取来源索引副本；loader 不支持或读取异常时返回空 dict。

    供拖拽浮层等一次性批量场景调用：先取一次，再逐项传 ``index=``，
    避免每项重复复制整份索引。
    """
    try:
        get_index = getattr(loader, "get_source_index", None)
        if not callable(get_index):
            return {}
        return get_index() or {}
    except (KeyError, AttributeError, RuntimeError, OSError):
        # 同 _meta：getattr 本身也可能抛（包装对象已析构）。
        return {}


def source_info(loader, name: str, index: dict | None = None) -> dict:
    """返回 ``{device, ecu, group}``；无来源索引或变量无来源时为空 dict。"""
    if index is None:
        try:
            get_index = getattr(loader, "get_source_index", None)
            if not callable(get_index):
                return {}
            index = get_index()
        except (KeyError, AttributeError, RuntimeError):
            # 同 _meta：loader 的 C++ 对象已析构时不能冒泡到绘制回调。
            return {}
    return dict(index.get(name) or {})


def source_short_label(
    loader, name: str, index: dict | None = None
) -> str:
    """来源短标签：ECU / 设备优先，二者皆无时回退组名。

    R6 徽标会再加 ``·`` 前缀；R8 候选列直接显示本函数结果。
    """
    info = source_info(loader, name, index)
    parts = [
        str(info.get("ecu") or "").strip(),
        str(info.get("device") or "").strip(),
    ]
    parts = [part for part in parts if part]
    if not parts:
        group = str(info.get("group") or "").strip()
        if group:
            parts = [group]
    return " · ".join(parts)


def identity_line(loader, name: str, index: dict | None = None) -> str:
    """单行来源描述：``<ecu> · <device> · <group>``（只给值，不带标签）。

    顺序固定 ECU→设备→组，仅列非空字段；来源不一定都是 ECU，故不加
    字段前缀。无来源索引（CSV / Excel）或变量无归属时返回空串。
    tooltip 与底部信息条共用，保证口径一致。
    """
    info = source_info(loader, name, index)
    parts = []
    for key in ("ecu", "device", "group"):
        value = str(info.get(key) or "").strip()
        if value:
            parts.append(value)
    return " · ".join(parts)


def display_label(
    loader,
    name: str,
    *,
    with_unit: bool = False,
    with_badge: bool = False,
    index: dict | None = None,
) -> str:
    """界面标签：裸名（可选单位 / 来源徽标），永不含 ``_G``。"""
    label = bare_name(name, loader)
    if with_unit:
        meta = _meta(loader, name)
        unit = getattr(meta, "unit", "") if meta is not None else ""
        unit = str(unit or "").strip()
        if unit and unit not in _EMPTY_UNITS:
            label += f" ({unit})"
    if with_badge:
        badge = source_short_label(loader, name, index)
        if badge:
            label += f" ·{badge}"
    return label


def _format_points(count) -> str:
    try:
        count = int(count or 0)
    except (TypeError, ValueError):
        return ""
    if count <= 0:
        return ""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f}M"
    if count >= 1_000:
        return f"{count / 1_000:.0f}k"
    return str(count)


def _format_rate(meta) -> str:
    rate = getattr(meta, "effective_rate_hz", None) if meta is not None else None
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        return ""
    if rate <= 0:
        return ""
    if rate >= 10:
        return f"{rate:.0f} Hz"
    return f"{rate:.1f} Hz"


def tooltip_text(
    loader, name: str, index: dict | None = None, unit: str = ""
) -> str:
    """单行来源提示：裸名 / ECU / 设备 / 组 / 采样率 / 点数，不含内部名。"""
    meta = _meta(loader, name)
    info = source_info(loader, name, index)
    parts = [bare_name(name, loader)]
    for key in ("ecu", "device", "group"):
        value = str(info.get(key) or "").strip()
        if value:
            parts.append(value)
    rate = _format_rate(meta)
    if rate:
        parts.append(rate)
    points = _format_points(getattr(meta, "sample_count", 0) if meta else 0)
    if points:
        parts.append(f"{points} 点")
    unit_text = str(unit or "").strip()
    if unit_text and unit_text not in ("", "-"):
        parts.append(unit_text)
    return " · ".join(parts)


def attribution_tooltip(loader, name: str) -> str:
    """归属块提示：复用 ``build_attribution_rows``，只取设备 / ECU / 组行。"""
    gci = getattr(loader, "get_channel_info", None)
    if not callable(gci):
        return ""
    try:
        rows = build_attribution_rows(gci(name))
    except (KeyError, AttributeError):
        return ""
    allowed = (LABEL_DEVICE, LABEL_ECU, LABEL_GROUP)
    return "\n".join(
        f"{label}：{value}" for label, value in rows if label in allowed and value
    )
