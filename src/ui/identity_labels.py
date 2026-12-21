"""身份展示工具（R5 / R6 / R8 共用，纯文本层）。

三条纪律：

1. 界面永远不显示内部名（含 ``_G{gi}`` 与设备段后缀）；内部名只作逻辑键，
   不进界面，也不进剪贴板；
2. 裸名优先取 loader 的 ``VarMetadata.original_name``，其次模板侧身份条目，
   再次 loader 的「原始名索引」查表；只有三者都没有时才回退 ``_G\\d+$``
   正则（只剥末尾旧形态，且会误剥合法通道名里的 ``_G数字``，故仅作最后兜底）；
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
#: 当前形态的末尾段：通道号段（_~{ci}）及其后的兜底序号（_C{n}）。
#: **只剥这一段**：单独的 "_C{n}"（Torque_C1）是常见的合法通道名写法，
#: 剥了会把用户的变量名改掉；来源段（_ECU_Dev）段数不定，正则也剥不
#: 干净，只能靠原始名索引还原。
_TAIL_SEG_RE = re.compile(r"_~\d+(?:_C\d+)?$")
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


def bare_name(name: str, loader=None, identity=None, index=None) -> str:
    """显示用裸名：优先 loader 的 original_name，其次身份条目 original_name，
    再次原始名索引查表，最后按旧正则回退剥离组号后缀。

    ``identity`` 是模板侧身份条目（含 ``original_name``）：模板名天然可能不在
    当前 loader 里，此时 meta 路径拿不到裸名，会把内部名原样漏给用户
    （C4）。有身份条目时用它兜底，与名称形状无关。

    ``index`` 是 ``load_original_name_index(loader)`` 取回的「显示名 → 裸名」
    快照：loader 关闭后 ``get_metadata`` 必然失败，此时查表仍能给出裸名，
    而正则既剥不动新形态、又会误剥合法通道名里的 ``_G数字``。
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
    if index:
        hit = index.get(str(name))
        if isinstance(hit, str) and hit:
            return hit
    # 表格类 loader（CSV / Excel）没有通道元数据 / 原始名索引：列名是用户
    # 自己写的字面名，不得按 MDF/BLF 的内部名形状猜剥 —— ``Torque_G1``
    # 可能就是一个合法列名。旧实现把这类名字一并剥成 ``Torque``，本轮把
    # 搜索 / 剪贴板 / 候选展示接到裸名后，会变成可见回归。
    if loader is not None:
        try:
            has_meta = callable(getattr(loader, "get_metadata", None))
            has_index = callable(
                getattr(loader, "get_original_name_index", None)
            )
        except (AttributeError, RuntimeError):
            # 已析构 loader：连属性访问都会炸。保留旧正则兜底，不改变
            # “内部名不原样漏出”的既有降级语义。
            has_meta = has_index = True
        if not has_meta and not has_index:
            return str(name or "")
    # 最后兜底：按名称形状剥末尾段（旧形态 _G{gi} / 通道号段 _~{ci} 及其
    # 后的兜底序号）。来源段（_ECU_Dev）段数不定，正则剥不干净 —— 剥不
    # 出来时宁可原样返回，也不臆造一个错的裸名。
    return _TAIL_SEG_RE.sub("", _SUFFIX_RE.sub("", str(name or "")))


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


def load_original_name_index(loader) -> dict:
    """取「显示名 → 原始名」索引副本（显示层降级兜底用）。

    与 ``load_source_index`` 同形：一次性取整表，之后由调用方缓存并通过
    ``bare_name(..., index=)`` 传入，避免逐行回查 loader。

    价值：loader 关闭后 ``get_metadata`` 必然抛错，裸名只剩正则兜底，而正则
    剥不动新形态、还会误剥合法通道名里的 ``_G数字``。UI 在 loader 还活着时
    取一份快照，之后即便 loader 被关掉也能给出正确裸名。

    loader 不提供该接口、接口异常或已关闭时返回空 dict（调用方按无索引处理）。
    """
    try:
        getter = getattr(loader, "get_original_name_index", None)
        if not callable(getter):
            return {}
        # loader 侧返回的已是副本，这里不再重复拷贝一遍整表
        return getter() or {}
    except (KeyError, AttributeError, RuntimeError, OSError):
        # 同 load_source_index：getattr 本身也可能抛（包装对象已析构）。
        return {}


def copy_bare_names(loader, names, sep: str = " ", index: dict | None = None) -> str:
    """剪贴板文本：变量名列表 → 裸名列表拼接（R2）。

    内部名只作逻辑键，不进剪贴板。同名兄弟的裸名会重复，属预期 ——
    PO 已确认同名兄弟无法逐一定位，区分信息由界面提示承担。

    ``index`` 是调用方缓存的「显示名 → 裸名」快照：调用方已有快照就直接
    复用，省掉一次整表拷贝（loader 侧已按实例缓存建表，这里省的是拷贝）；
    ``index=None`` 时才自行向 loader 取。

    loader 不可用时退化为「按名称形状剥末尾段」，绝不把整串内部名
    原样交给用户。
    """
    if not names:
        return ""
    if index is None:
        index = load_original_name_index(loader)
    return sep.join(bare_name(name, loader, index=index) for name in names)


def is_renamed(loader, name: str) -> bool:
    """该显示名是否因重名被改写过（= 存在同名兄弟）。

    判据用 loader 的 ``rename_reason``（聚合期的改写原因），不是名称形状：
    形状判定会误伤合法通道名。loader 不可用时返回 False（按无兄弟处理）。
    """
    meta = _meta(loader, name)
    return bool(getattr(meta, "rename_reason", "") or "")


def source_info(loader, name: str, index: dict | None = None) -> dict:
    """返回 ``{device, ecu, group}``；无来源索引或变量无来源时为空 dict。"""
    if index is None:
        try:
            get_index = getattr(loader, "get_source_index", None)
            if not callable(get_index):
                return {}
            index = get_index()
        except (KeyError, AttributeError, RuntimeError, OSError):
            # 同 _meta：loader 的 C++ 对象已析构或读取失败时不能冒泡到绘制回调。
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
    name_index: dict | None = None,
) -> str:
    """界面标签：裸名（可选单位 / 来源徽标），永不含 ``_G``。"""
    label = bare_name(name, loader, index=name_index)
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
    loader, name: str, index: dict | None = None, unit: str = "",
    name_index: dict | None = None,
) -> str:
    """单行来源提示：裸名 / ECU / 设备 / 组 / 采样率 / 点数，不含内部名。

    两个索引语义不同，**不可互换**：

    - ``index`` 是**来源索引**（显示名 → {ecu, device, group}），只喂
      ``source_info``；
    - ``name_index`` 是**原始名索引**（显示名 → 裸名），喂 ``bare_name``。

    原先这里只有 ``index`` 一个形参，裸名走 ``bare_name(name, loader)``：
    既拿不到「loader 关闭后仍能还原裸名」的兜底，又让读者以为来源索引
    会传给 ``bare_name``（值是 dict 而非 str，查表恒空 → 静默退正则）。
    与 :func:`display_label` / ``src.ui.tooltip_text.identity_tooltip``
    的 ``index`` + ``name_index`` 双形参口径对齐。
    """
    meta = _meta(loader, name)
    info = source_info(loader, name, index)
    parts = [bare_name(name, loader, index=name_index)]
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
    except (KeyError, AttributeError, RuntimeError, OSError):
        return ""
    allowed = (LABEL_DEVICE, LABEL_ECU, LABEL_GROUP)
    return "\n".join(
        f"{label}：{value}" for label, value in rows if label in allowed and value
    )
