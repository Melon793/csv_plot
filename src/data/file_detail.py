"""文件级明细信息 —— 「文件详情」弹窗的唯一数据源。

与 :mod:`src.data.file_info` 是**两个不同口径**的东西，刻意不合并：

- ``file_info`` 服务**抽屉**：要的是**矮**。同族小字段并成一行，缺字段
  **不给这一行**（不用 "-" 占位），行数固定。
- 本模块服务**弹窗**：要的是**全**。它要替代变量信息窗口的
  「文件信息 (HDBLOCK)」分区，那里的口径是**每行恒出、缺值用 "-" 占位**
  （作者/部门/项目/主题 在真实 MDF 上值全是 "-"，但行仍然在）。

两者混用会出两类错：把抽屉的"矮"纪律带进弹窗 → 真实 MDF 上不再是
18 行；把弹窗的"全"纪律带进抽屉 → 抽屉会长到盖住绘图区。

依赖方向（**单向，不构成循环**）::

    file_detail.py → import var_info
    var_info.py    → 不 import file_detail
    file_info.py   → 保持 import var_info

行名口径**沿用变量信息窗口**（「通道组数」/「报文桶数」），因为弹窗要
替代的就是那个窗口的内容。但**分派只看** ``loader.LOADER_TYPE`` —— 它是
loader's 权威属性（blf/mdf/csv/excel 四种都有定义）；变量信息窗口那一侧
用的是 ``source_kind``，两边判定依据不同，照抄任一侧都会漏另一侧。
"""

from __future__ import annotations

import os

from src.data import mdf_attribution as attr
from src.data.var_info import (
    ROW_KEY_FILE_PATH,
    _fmt,
    _hd_attribution_rows,
    _one_line,
    format_size,
)
from src.utils.paths import display_path


def build_file_detail_rows(loader) -> list:
    """产出文件级明细行（弹窗内容）。

    按 ``loader.LOADER_TYPE`` 分派；未知类型回落到表格类口径。

    口径：**行恒出、缺值用 "-"**（继承变量信息窗口）。
    """
    if loader is None:
        return []

    kind = getattr(loader, "LOADER_TYPE", "") or ""
    if kind == "mdf":
        return _mdf_rows(loader)
    if kind == "blf":
        return _blf_rows(loader)
    return _tabular_rows(loader)


# ---------------------------------------------------------------------------
# MDF：HD 块
# ---------------------------------------------------------------------------


def _mdf_rows(loader) -> list:
    """MDF 的文件级明细：块属性 11 行 + HD 溯源 7 行 = 18 行。

    18 行这个数字是**实测恒定**的（真实 mf4 6/6 份一致）：11 行基础行
    恒出（作者/部门/项目/主题 在真实文件里值全是 "-"，但行仍在），
    加 7 行 HD 溯源。
    """
    header = _header_of(loader)
    version = _version_of(loader)
    file_info = _file_facts(loader)

    rows = [
        ("MDF 版本", _fmt(version)),
        (ROW_KEY_FILE_PATH, _fmt(display_path(file_info.get("path")))),
        ("文件大小", format_size(file_info.get("size"))),
        ("通道组数", _fmt(file_info.get("group_count"))),
        ("变量总数", _fmt(file_info.get("var_count"))),
        ("作者", _fmt(header.get("author"))),
        ("部门", _fmt(header.get("department"))),
        ("项目", _fmt(header.get("project"))),
        ("主题", _fmt(header.get("subject"))),
        ("起始时间", _fmt(header.get("start_time_string"))),
        (
            "文件注释",
            _fmt(
                _one_line(
                    attr.repair_text(attr.extract_tx(header.get("comment")))
                )
            ),
        ),
    ]
    rows += _hd_attribution_rows(header.get("comment"))
    return rows


def _header_of(loader) -> dict:
    """取 HD 块属性。

    优先用 loader 的**公开** ``get_header_info()``（MDFLazyLoader 有）；
    没有这个方法时回落到 ``get_channel_info()["header"]``。
    """
    getter = getattr(loader, "get_header_info", None)
    if callable(getter):
        return getter() or {}
    info = getattr(loader, "get_channel_info", None)
    if callable(info):
        return (info() or {}).get("header") or {}
    return {}


# ---------------------------------------------------------------------------
# BLF
# ---------------------------------------------------------------------------


def _blf_rows(loader) -> list:
    """BLF 的文件级明细。

    「报文桶数」**不是** MDF 的「通道组数」：前者是逐报文 ID 聚出来的桶，
    两者口径不同，混用会误导。
    """
    file_info = _file_facts(loader)
    return [
        (
            "数据格式",
            _fmt(
                getattr(loader, "version", "")
                or str(getattr(loader, "LOADER_TYPE", "") or "").upper()
            ),
        ),
        (ROW_KEY_FILE_PATH, _fmt(display_path(file_info.get("path")))),
        ("文件大小", format_size(file_info.get("size"))),
        ("报文桶数", _fmt(file_info.get("group_count"))),
        ("变量总数", _fmt(file_info.get("var_count"))),
        ("起始时间", _fmt(getattr(loader, "start_time_string", None))),
    ]


# ---------------------------------------------------------------------------
# 表格类（CSV / Excel）
# ---------------------------------------------------------------------------


def _tabular_rows(loader) -> list:
    """CSV / Excel 的文件级明细。

    行数口径与其他格式**不同**：CSV 的"行数"是**实际读到的行数**，
    MDF 是"最大通道组的声明记录数"，BLF 是"最大报文桶的样本数" ——
    三者不能混用同一个标签。
    """
    return [
        (ROW_KEY_FILE_PATH, _fmt(display_path(getattr(loader, "path", None)))),
        ("文件大小", format_size(_size_of(loader))),
        ("行数", _fmt(getattr(loader, "row_count", None))),
        ("列数", _fmt(getattr(loader, "column_count", None))),
        ("时间轴标签", _fmt(getattr(loader, "time_axis_label", None))),
    ]


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _file_facts(loader) -> dict:
    """路径 / 大小 / 组数 / 变量数 —— 各 loader 的公开属性。

    ``get_channel_info()`` 里的 ``file`` 子字典是权威来源（MDF 有），
    但它需要变量名；其余 loader 没有这个接口，故逐个 getattr 兜底。
    """
    # 变量总数：loader 的公开属性是 ``var_names``（列表），其长度即
    # 变量数。**不可用** ``get_channel_info()`` 取 —— 它必须带变量名，
    # 不带参数会抛 KeyError（变量不存在）并被静默吞掉，取到空值。
    names = getattr(loader, "var_names", None)
    var_count = len(names) if isinstance(names, list) else None
    return {
        "path": getattr(loader, "path", None),
        "size": _size_of(loader),
        "group_count": getattr(loader, "group_count", None),
        "var_count": var_count,
    }


def _version_of(loader) -> str:
    """MDF 版本号。

    loader **没有**公开的 ``version`` 属性（它只在 ``get_channel_info()``
    的返回里，且是从 ``self._mdf.version`` 现取的），故这里走同源口径：
    有 ``get_channel_info`` 就用它，没有才回落到 ``loader.version``。
    """
    # 版本号：loader 无公开 ``version`` 属性，它只在
    # ``get_channel_info()`` 的返回里（从 ``self._mdf.version`` 现取），
    # 而该方法必须带变量名 —— 故这里改用公开的 ``get_header_info()``
    # 之外的路径：loader 若暴露 ``mdf_version``/``version`` 就用它。
    for attr_name in ("mdf_version", "version"):
        value = getattr(loader, attr_name, None)
        if value:
            return str(value)
    return ""


def _size_of(loader):
    """文件大小：loader 有就用，没有才 stat 一次。"""
    size = getattr(loader, "file_size", None)
    if size is None:
        path = getattr(loader, "path", None)
        if path and os.path.exists(path):
            try:
                size = os.path.getsize(path)
            except OSError:
                size = None
    return size


__all__ = ["build_file_detail_rows"]
