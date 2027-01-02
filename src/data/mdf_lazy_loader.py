"""
MDFLazyLoader - memory='low' + LRU cache based MDF file loader

Replaces the old MDFDataLoader (full in-memory loading) with a lazy-loading
approach that only loads metadata at initialization and reads signal data
on demand with an LRU cache.

Supported formats: .mf4 (MDF 4.x), .mdf (MDF 3.x), .dat (INCA export)
"""

import os
import re
import threading
import traceback
from collections import OrderedDict
from typing import Optional, Callable

import numpy as np
import pandas as pd

from src.data.metadata import (
    VarMetadata,
    UNKNOWN,
    is_enum_conversion,
    is_mdf3_version,
    extract_enum_map,
)
from src.core.data_types import name_with_unit
from src.core.group_fingerprint import build_group_fingerprint
from src.data.mdf_attribution import parse_hd_devices, source_fields
from src.core.logger import get_logger

logger = get_logger("data.mdf")

# MDF4 的标称采样间隔藏在 CN comment 的 XML 内（实测 <raster>0.001</raster>）。
# 仅在 comment 含 "<raster>" 子串时才走正则，避免数千通道的无谓开销。
_RASTER_RE = re.compile(r"<raster>([^<]+)</raster>")

#: asammdf 写入合成/脚本通道时注入的伪影 source.name（评审 MJ-9 探针实证），
#: 采集侧视为空，不得当成 ECU 参与命名。
_ASAMMDF_ARTIFACT_SOURCE = "Channel inserted by Python Script"

# 字符串/字节流类 data_type，这类通道不可数值统计与绘图。
# 为何不能只看 dtype_fmt：MDF4 的可变长字符串在记录里存的是指向
# SDblock 的索引，asammdf 因此把 dtype_fmt 报为 uint64（实测合成文件：
# data_type=7(STRING_UTF_8) 而 dtype_fmt=uint64，get() 之后才是 |S1），
# 单看 dtype_fmt 会把 MDF4 字符串通道误报为数值。MDF3 则相反，其
# dtype_fmt 就是真实的 |S1，两者并查才能跨版本正确。
# 取值来自 asammdf 8.8.9 的 DATA_TYPE_* 常量表。
_STRING_DT_MDF3 = frozenset({7, 8})  # STRING / BYTEARRAY
_STRING_DT_MDF4 = frozenset({6, 7, 8, 9, 10, 11, 12, 17})
# 上述集合对应 STRING_LATIN_1 / STRING_UTF_8 / STRING_UTF_16_LE /
# STRING_UTF_16_BE / BYTEARRAY / MIME_SAMPLE / MIME_STREAM / STRING_WITH_BOM


class MDFLazyLoader:

    LOADER_TYPE = "mdf"
    IS_LAZY = True

    MAX_CACHE_SIZE = 256
    # 信号缓存字节预算。单条就是整通道数组：776 MB 级 .mf4 的单通道可达数十至上百
    # MB，只限 256 条时理论峰值是 GB 级，故再按 nbytes 压一道上限。
    MAX_CACHE_BYTES = 256 * 1024 * 1024
    # 时间戳缓存上限。每个通道组一条时间轴，超限时淘汰最久未用的条目。
    # Trade-off: >64 组的 MDF 文件在频繁切换绘图时会产生时间戳重读（asammdf 元数据级 I/O），
    # 但避免了无界内存增长（每条时间轴可达数 MB）。实测 64 组覆盖绝大多数 MDF 文件。
    MAX_TIME_CACHE_SIZE = 64
    MAX_TIME_CACHE_BYTES = 64 * 1024 * 1024

    _ASAMMDF_IMPORT_ERROR = "asammdf 库未安装。请运行: pip install asammdf>=7.4.0"

    def __init__(self, path: str, *, _progress: Callable[[int], None] = None):
        self._path = path
        self._progress = _progress

        # 并发保护与关闭标志必须在任何可能抛异常的步骤之前初始化：
        # __del__ 会调用 close()，而 _validate_file() 与 asammdf.MDF() 均可能抛异常，
        # 此时若锁尚未创建，close() 自身会再抛 AttributeError。
        #
        # 锁拆分（Phase 2 2A-1）：共享 handle（重开成本高、元数据翻倍）保留，
        # 但不再用一把大锁罩住所有路径：
        #   _io_lock（RLock）  —— 仅包裹 self._mdf.get / close / 句柄初始化；
        #   _meta_lock（Lock） —— 惰性元数据缓存（组标签/指纹/header/来源索引等）
        #                         与 _mdf.groups 的内存读取（微秒级，不做磁盘 I/O）；
        #   _state_lock（Lock）—— _signal_cache / _time_cache / 字节账 / 枚举缓存。
        # 固定锁序：_io_lock → _meta_lock → _state_lock；任何方法不得持有
        # _meta_lock/_state_lock 时再取 _io_lock（否则慢读会重新冻结 UI 元数据路径）。
        self._io_lock = threading.RLock()
        self._meta_lock = threading.Lock()
        self._state_lock = threading.Lock()
        # close() 先置位再关句柄；所有数据访问首行检查此标志（以及锁内复核），
        # 使并发方在 loader 关闭后拿到可预期的 KeyError 而非 AttributeError。
        self._closed = False
        self._mdf = None

        # close() 会清空下列所有容器，因此它们也必须先于任何可能抛异常的
        # 步骤创建。实测：_validate_file() 对不存在/零字节文件抛异常后，
        # __del__ → close() 会因 _signal_cache 缺失再抛
        # AttributeError（在 GC 路径上表现为 "Exception ignored in __del__"）。
        self._signal_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._time_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._channel_time_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        # 三份缓存各自的 nbytes 总量，与容器同步维护（插入累加、逐出递减、清空归零）
        self._signal_cache_bytes = 0
        self._time_cache_bytes = 0
        self._channel_time_cache_bytes = 0
        self._enum_cache: dict[str, dict[int, str]] = {}
        self._metadata: list[VarMetadata] = []
        self._var_to_meta: dict[str, VarMetadata] = {}
        self._group_master_ci: dict[int, int] = {}
        self._current_group_index: int = 0
        # 身份一致性（R2/R5）：组指纹与来源索引跟随 loader 实例缓存；
        # 换 loader 即自然重建，无需额外失效逻辑。
        self._group_fp_cache: dict[int, dict] = {}
        self._group_label_cache: dict[int, str] = {}
        self._channel_info_cache: dict[str, dict] = {}
        self._header_attrs_cache: dict | None = None
        self._source_index: dict[str, dict] | None = None
        # 「显示名 → 原始名」索引按 loader 实例缓存：整表 1.2 万条，
        # 每次现取会把「打开多变量表」拖到秒级。
        self._original_name_index: dict[str, str] | None = None
        # HD 注释里的设备白名单（通道名后缀推断设备的护栏），按实例缓存。
        self._hd_devices_cache: frozenset[str] | None = None

        self._validate_file()
        logger.info("开始加载 MDF 文件: %s (%.1f MB)", path, self._file_size / 1024 / 1024)

        self._notify_progress(0)

        try:
            import asammdf
        except ImportError as e:
            raise ImportError(f"{self._ASAMMDF_IMPORT_ERROR}\n原始错误: {e}") from e

        try:
            self._mdf = asammdf.MDF(path)
        except Exception as e:
            raise RuntimeError(
                f"MDF 文件无法以惰性模式打开（文件可能已损坏或版本不兼容）: {e}"
            ) from e

        self._notify_progress(5)

        self._load_metadata()
        self._build_aggregated_properties()

        self._notify_progress(100)
        # 旧写法打印 self._current_group_index + 1（当前查看的组序号+1），未加载
        # 任何组之前恒为 1，日志里那句“1 组”与真实组数无关，排查 tab 问题时
        # 严重误导（实测 776MB 文件 317 组被记成 1 组）。
        logger.info(
            "MDF 加载完成: %d 个信号, %d 个 channel group",
            len(self._metadata),
            self.group_count,
        )

    def __del__(self):
        self.close()

    def _notify_progress(self, value: int):
        if self._progress:
            try:
                self._progress(value)
            except Exception:
                logger.debug("进度通知回调失败", exc_info=True)

    def _validate_file(self):
        if not os.path.exists(self._path):
            raise FileNotFoundError(f"MDF 文件不存在: {self._path}")

        file_size = os.path.getsize(self._path)
        if file_size == 0:
            raise ValueError("MDF 文件为空")
        self._file_size = file_size

    # ------------------------------------------------------------------
    # Metadata loading
    # ------------------------------------------------------------------

    def _load_metadata(self):
        groups = self._mdf.groups
        total_groups = len(groups)

        if total_groups == 0:
            raise ValueError("MDF 文件未包含任何 Channel Group")

        raw_metadata: dict[int, list[VarMetadata]] = {}
        # 版本仅取一次：conversion_type 语义与 raster 提取方式均依赖它，
        # 避免在数千通道的循环里重复访问。
        mdf_version = self._mdf.version

        mdf3_time_channels = {
            "time",
            "t",
            "timestamps",
            "timestamp",
            "zeit",
            "tmod",
            "Time",
        }

        for gi in range(total_groups):
            group_metas: list[VarMetadata] = []
            group_obj = groups[gi]

            cg = getattr(group_obj, "channel_group", None)
            cg_comment = getattr(cg, "comment", "") or ""
            if "SingleShotGroup" in cg_comment:
                raw_metadata[gi] = group_metas
                continue

            if not hasattr(group_obj, "channels") or not group_obj.channels:
                raw_metadata[gi] = group_metas
                continue

            master_ci = self._mdf.masters_db.get(gi)

            for ci, ch in enumerate(group_obj.channels):
                ch_name = ch.name

                # 主通道以 masters_db 为准。名字启发式只在 asammdf 没有登记主通道
                # 时兜底（MDF3 老文件、以及部分 v4 转换器不写 master 的退化场景）。
                # 以前两个条件是 OR：数据通道恰好叫 time / t / timestamp 时会顶掉
                # 真正的主通道 —— 它被标记成时间轴、从变量列表里剔除，同时时间基
                # 换成它的索引。用户看到的是「通道凭空消失」，且 X 轴口径也可能变。
                is_authority_master = master_ci is not None and ci == master_ci
                is_name_guess = (
                    master_ci is None and ch_name.lower() in mdf3_time_channels
                )
                is_master = is_authority_master or is_name_guess

                if is_authority_master:
                    self._group_master_ci[gi] = ci
                elif is_name_guess and gi not in self._group_master_ci:
                    # 兜底路径里多个通道同时命中名字时，取第一个，避免后来者覆盖
                    self._group_master_ci[gi] = ci

                unit = self._extract_channel_unit(ch)
                conversion = getattr(ch, "conversion", None)
                enum_flag = is_enum_conversion(conversion, mdf_version)
                enum_map = extract_enum_map(conversion) if enum_flag else None

                nominal_raster_s = self._extract_nominal_raster(ch, mdf_version)

                is_time = is_master

                is_date = False
                is_time_of_day = False
                if conversion is not None:
                    if hasattr(conversion, "unit"):
                        cu = (conversion.unit or "").lower()
                        if cu == "date":
                            is_date = True
                        elif cu == "timeofday":
                            is_time_of_day = True

                meta = VarMetadata(
                    name=ch_name,
                    unit=unit,
                    group_index=gi,
                    channel_index=ci,
                    time_min=0.0,
                    time_max=0.0,
                    sample_count=0,
                    nominal_raster_s=nominal_raster_s,
                    original_name=ch_name,
                    is_enum=enum_flag,
                    is_time_channel=is_time,
                    is_date=is_date,
                    is_time_of_day=is_time_of_day,
                    validity=UNKNOWN,
                    enum_map=enum_map,
                )
                group_metas.append(meta)

                if enum_map and ch_name not in self._enum_cache:
                    self._enum_cache[ch_name] = enum_map

            raw_metadata[gi] = group_metas

        self._raw_metadata = raw_metadata

    @staticmethod
    def _extract_channel_unit(ch) -> str:
        if ch.unit and ch.unit.strip():
            return ch.unit.strip()
        conversion = getattr(ch, "conversion", None)
        if conversion is not None:
            conv_unit = getattr(conversion, "unit", None)
            if conv_unit and conv_unit.strip():
                return conv_unit.strip()
        return "-"

    @staticmethod
    def _extract_nominal_raster(ch, mdf_version: Optional[str]) -> Optional[float]:
        """提取标称采样间隔（秒）。

        MDF3：ch.sampling_rate 本身就是以秒为单位的间隔（asammdf 文档明确
              "sampling rate in 's'"），不能当作 Hz。
        MDF4：v4 Channel 无 sampling_rate 属性，raster 藏在 CN comment 的 XML
              <raster> 标签内。

        注意标称值不等于有效采样率：实测某 .mf4 标称 0.001 s（1 kHz），
        而 master 时间戳实测间隔约 0.01 s（100 Hz），两者必须分开展示。
        """
        if is_mdf3_version(mdf_version):
            sr = getattr(ch, "sampling_rate", None)
            if sr is not None and sr > 0:
                return float(sr)
            return None

        comment = getattr(ch, "comment", "") or ""
        if "<raster>" not in comment:
            return None
        match = _RASTER_RE.search(comment)
        if not match:
            return None
        try:
            val = float(match.group(1))
        except (TypeError, ValueError):
            return None
        return val if val > 0 else None

    # ------------------------------------------------------------------
    # Aggregation & conflict resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_token(text: str) -> str:
        """把来源标识净化成可安全嵌入变量名的片段。

        仅保留字母数字与 `. _ -`，其余字符（空格、冒号、井号等）转 `_`，
        首尾 `_` 去掉。`~` 也映射成 `_`：`~` 是「通道号段」的专用
        字符（见 :meth:`_conflict_tokens`），设备名里不可能残留它，
        于是「设备段」与「通道号段」的形态互斥。
        """
        if not text:
            return ""
        out = []
        for ch in str(text):
            out.append(ch if (ch.isalnum() or ch in "._-") else "_")
        return "".join(out).strip("_")

    def _name_members(self) -> dict:
        """一次遍历预计算 `(组号, 原名) -> 组内同名通道列表`。

        避免在每个通道的循环里做 O(组内通道数) 线性扫描：真实文件
        12151 通道下 per-channel 扫描要 1.5s（把加载总耗时拉到 2.5 倍），
        预计算只要 2ms。
        """
        members: dict = {}
        for gi, metas in self._raw_metadata.items():
            for meta in metas:
                if meta.is_time_channel:
                    continue
                members.setdefault((gi, meta.name), []).append(meta)
        return members

    def _conflict_tokens(self, conflict_names: set[str], members: dict) -> dict:
        """重名通道的「设备段」标识：{ecu}_{device} / {device} / ~{ci}。

        **不含组号**：组号随文件漂移，进了变量名模板就不可移植（R3）。

        设备段取来源身份（SI.name 的 ECU + SI.path 的设备）；设备缺失或
        互异时整组退到通道号段（两种形态互斥：_sanitize_token 把 ~ 映射
        成 _，设备段不可能含 ~）。
        """
        tokens: dict = {}
        buckets: dict[str, list[tuple[int, int]]] = {}
        for (gi, pure_name), metas in members.items():
            if pure_name not in conflict_names:
                continue
            for meta in metas:
                buckets.setdefault(pure_name, []).append(
                    (gi, meta.channel_index)
                )
        for items in buckets.values():
            ids = []
            for gi, ci in items:
                chans = getattr(self._mdf.groups[gi], "channels", None) or []
                if ci < 0 or ci >= len(chans):
                    ids.append(("", ""))
                    continue
                src = getattr(chans[ci], "source", None)
                ecu = str(getattr(src, "name", "") or "").strip()
                if ecu == _ASAMMDF_ARTIFACT_SOURCE:
                    # asammdf 写入合成通道时注入的伪影源名，不是 ECU
                    ecu = ""
                path = str(getattr(src, "path", "") or "").strip()
                ids.append(
                    (self._sanitize_token(ecu), self._sanitize_token(path))
                )
            full = [
                # 设备与 ECU 都有 → "{ecu}_{dev}"；只有其一 → 用那一个。
                # 此前设备缺失就整段丢弃（连 ECU 一起丢），模板键退化成
                # 「裸名 + 通道号」，而通道号随组内布局漂移，跨录制不可用。
                f"{ecu}_{dev}" if (ecu and dev) else (ecu or dev)
                for (ecu, dev) in ids
            ]
            # 设备缺失或互异 → 整组退到通道号段
            use_device = (
                bool(full) and all(full) and len(set(full)) == len(full)
            )
            for (gi, ci), token in zip(items, full):
                tokens[(gi, ci)] = token if use_device else f"~{ci}"
        return tokens

    def _build_aggregated_properties(self):
        """构建聚合后的显示名与元数据。

        命名规则（三级）：

        1. 全局唯一的通道 -> 裸名（原名）；
        2. 重名 -> `原名_{来源标识}`（设备 / ECU；两者皆无或互异时用
           `~{channel_index}`）；
        3. 派生名再撞车 -> `原名_{来源标识}_C{n}` 确定性兜底。

        **名字里不含组号**：组号随文件漂移，进了名字模板就不可移植（R3）。

        唯一性守卫按**通道**判定（`is_literal` = 本通道的裸名全局唯一），
        而不是按名字字符串：派生名可能恰好与某个字面名同名，这时要改的
        是派生名，字面名必须保住。

        裁决分两趟：先按**内容键**排序后统一分配 `_C{n}` 后缀，使「谁保留
        干净名」与文件里的通道顺序无关；再按文件原顺序写元数据 ——
        变量列表顺序是用户可见的，不能重排。
        """
        name_counts: dict[str, int] = {}
        for gi, group_metas in self._raw_metadata.items():
            for meta in group_metas:
                if meta.is_time_channel:
                    continue
                name_counts[meta.name] = name_counts.get(meta.name, 0) + 1

        conflict_names = {k for k, v in name_counts.items() if v > 1}

        members = self._name_members()
        conflict_tokens = self._conflict_tokens(conflict_names, members)

        # 字面名优先保号：全局唯一通道的裸名先占位，派生名撞上时改派生名。
        reserved = {n for n, c in name_counts.items() if c == 1}
        taken: set[str] = set(reserved)

        # ---- 第 1 趟：算出每个通道的基础显示名 ------------------------
        entries: list[tuple] = []
        for gi, group_metas in self._raw_metadata.items():
            for meta in group_metas:
                if meta.is_time_channel:
                    continue
                pure_name = meta.name
                token = ""
                if pure_name in conflict_names:
                    # 重名：改用「裸名 + 设备段」区分，**不带组号** ——
                    # 组号随文件漂移，进了名字模板就不可移植（R3）。
                    token = conflict_tokens.get(
                        (gi, meta.channel_index),
                        f"~{meta.channel_index}",
                    )
                    base = f"{pure_name}_{token}"
                else:
                    base = pure_name
                # is_literal 表示「本通道自己拥有这个裸名」（全局唯一）
                is_literal = name_counts[pure_name] == 1
                # 内容键：基础名 -> 裸名 -> 设备 token -> 组号 -> 通道号。
                # 前三项是内容（与文件里的摆放顺序无关），后两项是确定性兜底。
                sort_key = (base, pure_name, token, gi, meta.channel_index)
                entries.append(
                    (sort_key, gi, meta, base, is_literal, pure_name)
                )

        entries.sort(key=lambda item: item[0])

        # ---- 第 2 趟：确定性裁决（只决定「谁叫什么」）----------------
        assigned: dict[tuple[int, int], str] = {}
        for _key, gi, meta, base, is_literal, pure_name in entries:
            display_name = base
            if not is_literal and display_name in taken:
                counter = 1
                while True:
                    candidate = f"{base}_C{counter}"
                    if candidate not in taken and candidate not in reserved:
                        break
                    counter += 1
                display_name = candidate
            taken.add(display_name)
            assigned[(gi, meta.channel_index)] = display_name

        # ---- 第 3 趟：按文件原顺序写元数据 ---------------------------
        self._metadata = []
        self._var_to_meta = {}

        for gi, group_metas in self._raw_metadata.items():
            for meta in group_metas:
                if meta.is_time_channel:
                    continue
                pure_name = meta.name
                display_name = assigned.get((gi, meta.channel_index), pure_name)
                rename_reason = ""
                if display_name != pure_name:
                    # 改名原因（机器可读）：来源标识段 / 通道号段 / 唯一性兜底。
                    # 语义随「名字不再带组号」同步改写。
                    token = conflict_tokens.get((gi, meta.channel_index)) or ""
                    if token and display_name == f"{pure_name}_{token}":
                        rename_reason = (
                            "channel_suffix"
                            if token.startswith("~")
                            else "source_suffix"
                        )
                    else:
                        rename_reason = "collision_suffix"
                aggregated_meta = VarMetadata(
                    name=display_name,
                    unit=meta.unit,
                    group_index=meta.group_index,
                    channel_index=meta.channel_index,
                    time_min=meta.time_min,
                    time_max=meta.time_max,
                    sample_count=meta.sample_count,
                    nominal_raster_s=meta.nominal_raster_s,
                    original_name=pure_name,
                    is_enum=meta.is_enum,
                    is_time_channel=meta.is_time_channel,
                    is_date=meta.is_date,
                    is_time_of_day=meta.is_time_of_day,
                    validity=UNKNOWN,
                    enum_map=meta.enum_map,
                    rename_reason=rename_reason,
                )
                self._metadata.append(aggregated_meta)
                self._var_to_meta[display_name] = aggregated_meta

        self._compute_global_time_range()

    def _compute_global_time_range(self):
        all_mins = []
        all_maxs = []
        total_samples = 0
        total_groups = len(self._raw_metadata)

        # 按 group_index 预建索引，使下方回填从 O(组数 × 变量数) 降为 O(变量数)：
        # 4704 变量 × 317 组的场景由 149 万次比较降为 4704 次。
        # 注意索引的是 self._metadata（聚合后对象），_var_to_meta 指向同一批对象，
        # 且本方法在 _build_aggregated_properties 末尾调用，此时聚合已完成。
        metas_by_group: dict[int, list[VarMetadata]] = {}
        for meta in self._metadata:
            metas_by_group.setdefault(meta.group_index, []).append(meta)

        for idx, gi in enumerate(sorted(self._raw_metadata.keys())):
            if gi not in self._group_master_ci:
                continue

            master_ci = self._group_master_ci[gi]
            cg = self._mdf.groups[gi].channel_group
            cycles = cg.cycles_nr

            if cycles <= 0:
                continue

            try:
                sig_first = self._mdf.get(
                    name=None, group=gi, index=master_ci, record_count=1
                )
                if len(sig_first.timestamps) == 0:
                    continue

                t_min = float(sig_first.timestamps[0])

                if cycles > 1:
                    sig_last = self._mdf.get(
                        name=None,
                        group=gi,
                        index=master_ci,
                        record_offset=cycles - 1,
                        record_count=1,
                    )
                    t_max = (
                        float(sig_last.timestamps[0])
                        if len(sig_last.timestamps) > 0
                        else t_min
                    )
                else:
                    t_max = t_min

                all_mins.append(t_min)
                all_maxs.append(t_max)
                total_samples = max(total_samples, cycles)

                # 回填本组全部变量的时间基准与点数：这些数据此处已经取得，
                # 不产生任何额外磁盘读取。effective_rate_hz 是平均值，
                # 对变速/事件型采样会失真，展示时需加注说明。
                rate = (
                    (cycles - 1) / (t_max - t_min)
                    if (cycles > 1 and t_max > t_min)
                    else None
                )
                for meta in metas_by_group.get(gi, ()):
                    meta.time_min = t_min
                    meta.time_max = t_max
                    meta.sample_count = cycles
                    meta.effective_rate_hz = rate

            except Exception:
                # 时间范围汇总属于"有则更好"的附加信息（改进 B），失败不得
                # 影响加载主流程；记完整 traceback 比只记异常文本更易定位。
                logger.debug("汇总信号 gi=%d 时间范围时异常，跳过\n%s", gi, traceback.format_exc())

            if self._progress and total_groups > 0:
                progress = 50 + int((idx + 1) / total_groups * 50)
                self._notify_progress(min(progress, 99))

        if all_mins:
            self._cached_global_time_range = (min(all_mins), max(all_maxs))
        else:
            self._cached_global_time_range = (0.0, 1.0)

        self._cached_max_samples = total_samples

    # ------------------------------------------------------------------
    # LRU cache layer
    # ------------------------------------------------------------------

    def _cache_get(self, name: str) -> Optional[np.ndarray]:
        """读取信号缓存并维护 LRU 顺序（调用方必须已持有 _state_lock）。"""
        if name in self._signal_cache:
            self._signal_cache.move_to_end(name)
            return self._signal_cache[name]
        return None

    def _enforce_cache_budget(
        self,
        cache: OrderedDict,
        byte_total: int,
        *,
        max_entries: int,
        max_bytes: int,
    ) -> int:
        """LRU 逐出到「条数 + 字节」双双达标，返回逐出后的字节总量。

        调用方必须已持有 self._state_lock。至少保留一条：单通道数组本身就可能
        超过预算，把它也逐出等于刚读出来就丢，下次同一通道再读一遍。
        """
        while len(cache) > 1 and (
            len(cache) > max_entries or byte_total > max_bytes
        ):
            _, dropped = cache.popitem(last=False)
            byte_total -= dropped.nbytes
        return byte_total

    def _cache_put(self, name: str, data: np.ndarray):
        """写入信号缓存（调用方必须已持有 _state_lock）。"""
        if name in self._signal_cache:
            self._signal_cache.move_to_end(name)
        else:
            self._signal_cache[name] = data
            self._signal_cache_bytes += data.nbytes
            self._signal_cache_bytes = self._enforce_cache_budget(
                self._signal_cache,
                self._signal_cache_bytes,
                max_entries=self.MAX_CACHE_SIZE,
                max_bytes=self.MAX_CACHE_BYTES,
            )

    def _cache_put_time(self, group_index: int, timestamps: np.ndarray) -> np.ndarray:
        """写入时间轴 LRU 缓存（调用方必须已持有 _state_lock），返回入缓存的那份数组"""
        if group_index in self._time_cache:
            self._time_cache.move_to_end(group_index)
            return self._time_cache[group_index]
        self._time_cache[group_index] = timestamps
        self._time_cache_bytes += timestamps.nbytes
        self._time_cache_bytes = self._enforce_cache_budget(
            self._time_cache,
            self._time_cache_bytes,
            max_entries=self.MAX_TIME_CACHE_SIZE,
            max_bytes=self.MAX_TIME_CACHE_BYTES,
        )
        return timestamps

    def _cache_put_channel_time(
        self, display_name: str, timestamps: np.ndarray
    ) -> np.ndarray:
        """写入通道级时间轴 LRU 缓存（调用方必须已持有 _state_lock）。

        仅用于因 invalidation bits 过滤导致时间轴短于组 cycles_nr 的通道，
        避免污染同组其他全长通道共享的 _time_cache[group_index]。
        """
        if display_name in self._channel_time_cache:
            self._channel_time_cache.move_to_end(display_name)
            return self._channel_time_cache[display_name]
        self._channel_time_cache[display_name] = timestamps
        self._channel_time_cache_bytes += timestamps.nbytes
        self._channel_time_cache_bytes = self._enforce_cache_budget(
            self._channel_time_cache,
            self._channel_time_cache_bytes,
            max_entries=self.MAX_TIME_CACHE_SIZE,
            max_bytes=self.MAX_TIME_CACHE_BYTES,
        )
        return timestamps

    def _ensure_open(self):
        """校验数据源仍打开（不要求持锁：只读 _closed/_mdf 两个属性）。

        close() 先置位 _closed（无需等待慢读），再在 _io_lock 内关闭句柄；
        读取方法在取得 _io_lock 后再次调用本方法复核，因此不会在已关闭的
        asammdf 句柄上继续读取（消除 C 扩展层崩溃风险）。元数据/缓存命中
        路径只检查 _closed 快照或各自短锁，不等待在途 MDF.get。
        """
        if self._closed or getattr(self, "_mdf", None) is None:
            raise KeyError("MDF 数据源已关闭")

    def _clear_lru_caches(self):
        """清空全部 LRU 缓存并归零字节账（调用方必须已持有 _state_lock）"""
        self._signal_cache.clear()
        self._time_cache.clear()
        self._channel_time_cache.clear()
        self._signal_cache_bytes = 0
        self._time_cache_bytes = 0
        self._channel_time_cache_bytes = 0

    def clear_cache(self):
        with self._state_lock:
            self._clear_lru_caches()

    def release_memory(self):
        """清空 LRU 缓存（信号数据可以按需重新加载）。"""
        with self._state_lock:
            self._clear_lru_caches()

    def close(self):
        # getattr 兜底：__init__ 极端早期失败时 __del__ 仍可能调用到这里。
        # 先无条件置位 _closed（无需等 io 锁）：新调用立刻得到可预期的
        # KeyError，不让等待慢读的关闭过程继续接受新读取。
        self._closed = True
        io_lock = getattr(self, "_io_lock", None)
        if io_lock is None:
            return
        meta_lock = getattr(self, "_meta_lock", None)
        state_lock = getattr(self, "_state_lock", None)
        with io_lock:
            # 固定锁序 _io_lock → _meta_lock → _state_lock：close 等待在途
            # MDF.get 返回后，同时持有 meta/state 两把短锁再关闭句柄并替换
            # 容器引用（替换而非就地 clear，保证已拿到旧快照的无锁读者不会
            # 在迭代时看到容器被清空；元数据/缓存方法取得各自锁后复核
            # _closed，不会在关句柄窗口里继续读 _mdf.groups）。
            if meta_lock is not None:
                meta_lock.acquire()
            if state_lock is not None:
                state_lock.acquire()
            try:
                mdf = getattr(self, "_mdf", None)
                if mdf is not None:
                    try:
                        mdf.close()
                    except Exception:
                        logger.debug("关闭 MDF 文件时异常\n%s", traceback.format_exc())
                    # 不再 del：del 后紧接赋值语义混乱，且会让并发方拿到
                    # AttributeError('NoneType' object has no attribute 'get')
                    # 而非 _ensure_open 抛出的可预期 KeyError。
                    self._mdf = None
                # 逐项赋值：__del__ 可能在任意构造阶段被触发（包括锁已建但
                # 容器未建的中间态），赋值新容器不会触发 AttributeError。
                self._signal_cache = OrderedDict()
                self._time_cache = OrderedDict()
                self._channel_time_cache = OrderedDict()
                self._signal_cache_bytes = 0
                self._time_cache_bytes = 0
                self._channel_time_cache_bytes = 0
                self._enum_cache = {}
                self._metadata = []
                self._var_to_meta = {}
                self._group_fp_cache = {}
                self._group_label_cache = {}
                self._channel_info_cache = {}
                self._header_attrs_cache = None
                self._source_index = None
                self._original_name_index = None
                self._hd_devices_cache = None
                self._cached_max_samples = 0
                self._cached_global_time_range = (0.0, 1.0)
            finally:
                if state_lock is not None:
                    state_lock.release()
                if meta_lock is not None:
                    meta_lock.release()

    # ------------------------------------------------------------------
    # Core data access
    # ------------------------------------------------------------------

    def _read_samples_only_locked(self, meta: VarMetadata) -> np.ndarray:
        """在锁内按 samples_only=True 读取单个通道 samples（调用方持锁）。

        asammdf 8.8.33 的 MDF3/MDF4 都返回 ``(samples, invalidation_bits)``
        二元组；仍保留 Signal 兼容分支，供历史上忽略 samples_only 语义的
        实现/替身解包，避免静默改变行为。
        """
        result = self._mdf.get(
            name=None,
            group=meta.group_index,
            index=meta.channel_index,
            raw=meta.is_enum,
            samples_only=True,
        )
        if isinstance(result, tuple):
            return result[0]
        samples = getattr(result, "samples", None)
        if samples is None:
            raise TypeError("MDF.get(samples_only=True) 返回了无法识别的结果")
        return samples

    def _group_cycles_nr(self, group_index: int) -> Optional[int]:
        """安全读取指定通道组的 cycles_nr（缺失或越界返回 None）。"""
        groups = getattr(self._mdf, "groups", None)
        if not groups or group_index < 0 or group_index >= len(groups):
            return None
        channel_group = getattr(groups[group_index], "channel_group", None)
        return getattr(channel_group, "cycles_nr", None)

    def _read_paired_xy_locked(
        self, display_name: str, meta: VarMetadata
    ) -> tuple[np.ndarray, np.ndarray]:
        """在 _io_lock 内按默认语义合并读取配对的 (timestamps, samples)。"""
        signal = self._mdf.get(
            name=None,
            group=meta.group_index,
            index=meta.channel_index,
            raw=meta.is_enum,
        )
        new_y = signal.samples
        new_x = signal.timestamps.astype(np.float64)
        if len(new_x) != len(new_y):
            raise ValueError(
                f"变量 '{display_name}' 时间轴长度({len(new_x)})"
                f"与样本长度({len(new_y)})不匹配"
            )
        return new_x, new_y

    def _lookup_xy_cache_locked(
        self, display_name: str, group_index: int
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """在 _state_lock 内查询 x/y 缓存，不把全长组时间轴错配给短样本通道。"""
        ch_x = self._channel_time_cache.get(display_name)
        if ch_x is not None:
            self._channel_time_cache.move_to_end(display_name)
        else:
            group_x = self._time_cache.get(group_index)
            if group_x is not None:
                self._time_cache.move_to_end(group_index)
        y = self._signal_cache.get(display_name)
        if y is not None:
            self._signal_cache.move_to_end(display_name)

        if ch_x is not None:
            x = ch_x
        else:
            group_x = self._time_cache.get(group_index)
            if group_x is not None and (y is None or len(group_x) == len(y)):
                x = group_x
            else:
                x = None
        return x, y

    def get_series(self, display_name: str) -> pd.Series:
        """读取单通道 samples（缓存命中只取 _state_lock；未命中才进 _io_lock）。"""
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        meta = self._var_to_meta.get(display_name)
        if meta is None:
            raise KeyError(f"变量 '{display_name}' 不存在")

        with self._state_lock:
            if self._closed:
                raise KeyError("MDF 数据源已关闭")
            y = self._cache_get(display_name)

        if y is None:
            with self._io_lock:
                self._ensure_open()
                # double-check：等 io 锁期间另一线程可能已把同名字段读入缓存
                with self._state_lock:
                    y = self._cache_get(display_name)
                if y is None:
                    y = self._read_samples_only_locked(meta)
                    with self._state_lock:
                        self._cache_put(display_name, y)

        # 锁外构造：纯内存操作，无需占用共享 handle
        return pd.Series(y, name=display_name)

    def get_xy_arrays(self, display_name: str):
        """一次返回 ``(x, y, unit, enum_map)``，复用与 get_value_from_name 相同的缓存。

        锁拆分后缓存命中路径只取 ``_state_lock``（不等待在途 ``_io_lock``）；
        未命中才进入 ``_io_lock`` 并在锁内 double-check 状态缓存，随后：
        x/y 分别复用 ``_time_cache``（按 group_index）与 ``_signal_cache``
        （按 display_name）的 LRU + 字节预算，命中/写入维护 move_to_end，返回
        缓存数组本身不额外复制。读取组合：

        - 两者均未命中：调用一次 ``MDF.get(samples_only=False)``，同时
          取 ``signal.samples`` 与 ``signal.timestamps.astype(float64)``；
          若合并读取的 timestamps 因 MDF4 invalidation bits 被过滤（长度与
          组 cycles_nr 不符），保留合并读取的配对过滤时间轴并写入通道级
          ``_channel_time_cache``（不污染组级 ``_time_cache``），不再回退
          全长 master 造成 x/y 错位；
        - 仅 y 未命中：``samples_only=True`` 只取通道 samples，若长度与缓存
          x 不一致则重新合并读取配对 x/y 并写入通道级时间缓存；
        - 仅 x 未命中：常规通道读取 master 时间轴，过滤短通道改走合并读取
          并写入通道级时间缓存；
        - 两者均命中：不调用 asammdf。

        Raises:
            KeyError: 数据源已关闭或变量不存在（口径与 get_value_from_name 一致）。
        """
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        meta = self._var_to_meta.get(display_name)
        if meta is None:
            raise KeyError(f"变量 '{display_name}' 不存在")
        return self._get_xy_arrays_impl(display_name, meta)

    def _get_xy_arrays_impl(self, display_name: str, meta: VarMetadata):
        """get_xy_arrays / get_value_from_name 共用实现（锁拆分版）。"""
        gi = meta.group_index
        with self._state_lock:
            if self._closed:
                raise KeyError("MDF 数据源已关闭")
            x, y = self._lookup_xy_cache_locked(display_name, gi)

        if x is None or y is None:
            with self._io_lock:
                self._ensure_open()
                with self._state_lock:
                    x, y = self._lookup_xy_cache_locked(display_name, gi)

                if x is None and y is None:
                    # 一次默认读取同时拿到配对的 samples 与 timestamps，避免
                    # get_series + get_value_from_name 对同一组读两遍。
                    new_x, new_y = self._read_paired_xy_locked(display_name, meta)
                    cycles_nr = self._group_cycles_nr(gi)
                    is_filtered = cycles_nr is not None and len(new_x) != cycles_nr
                    with self._state_lock:
                        self._cache_put(display_name, new_y)
                        y = new_y
                        if is_filtered:
                            # invalidation bits 过滤通道：时间轴存通道级缓存，
                            # 保持组级 _time_cache 不被污染。
                            x = self._cache_put_channel_time(display_name, new_x)
                        else:
                            x = self._cache_put_time(gi, new_x)
                elif y is None:
                    new_y = self._read_samples_only_locked(meta)
                    if len(new_y) != len(x):
                        # x 来自组级全长缓存而本通道被 invalidation bits 过滤，
                        # 必须重新合并读取配对的 (timestamps, samples)。
                        new_x, new_y = self._read_paired_xy_locked(display_name, meta)
                        with self._state_lock:
                            self._cache_put(display_name, new_y)
                            x = self._cache_put_channel_time(display_name, new_x)
                            y = new_y
                    else:
                        with self._state_lock:
                            self._cache_put(display_name, new_y)
                            y = new_y
                elif x is None:
                    cycles_nr = self._group_cycles_nr(gi)
                    if cycles_nr is not None and len(y) != cycles_nr:
                        new_x, _ = self._read_paired_xy_locked(display_name, meta)
                        if len(new_x) != len(y):
                            raise ValueError(
                                f"变量 '{display_name}' 时间轴长度({len(new_x)})"
                                f"与样本长度({len(y)})不匹配"
                            )
                        with self._state_lock:
                            x = self._cache_put_channel_time(display_name, new_x)
                    else:
                        master_ci = self._group_master_ci.get(gi, 0)
                        master_signal = self._mdf.get(
                            name=None,
                            group=gi,
                            index=master_ci,
                        )
                        new_x = master_signal.timestamps.astype(np.float64)
                        if len(new_x) != len(y):
                            new_x, _ = self._read_paired_xy_locked(display_name, meta)
                            if len(new_x) != len(y):
                                raise ValueError(
                                    f"变量 '{display_name}' 时间轴长度({len(new_x)})"
                                    f"与样本长度({len(y)})不匹配"
                                )
                            with self._state_lock:
                                x = self._cache_put_channel_time(display_name, new_x)
                        else:
                            with self._state_lock:
                                x = self._cache_put_time(gi, new_x)

        enum_map = None
        if meta.is_enum:
            with self._state_lock:
                if display_name not in self._enum_cache and meta.enum_map:
                    self._enum_cache[display_name] = meta.enum_map
                enum_map = self._enum_cache.get(display_name)
        unit = meta.unit

        return x, y, unit, enum_map or {}

    def get_value_from_name(self, display_name: str):
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        meta = self._var_to_meta.get(display_name)
        if meta is None:
            raise KeyError(f"变量 '{display_name}' 不存在")
        return self._get_xy_arrays_impl(display_name, meta)

    # ------------------------------------------------------------------
    # Group-level access (供变量数值表 tab 模式使用)
    #
    # 这组接口为 UI 层提供 channel group 维度的数据访问能力，
    # 使 DataTableDialog 可按 group 分 tab 展示不同时间轴的变量。
    # ------------------------------------------------------------------

    def get_var_group_index(self, display_name: str) -> int:
        """返回变量所属的 channel group 索引。

        无锁快路径（计划要求）：_var_to_meta 在加载完成后只读，close() 用
        新字典替换引用而不是就地清空，读取不会迭代被清空的容器。

        Args:
            display_name: 变量的显示名称（重名时带来源段 / 通道号段后缀，
                如 ``Press_ECU_A_Dev1`` / ``Press_~1``；**不含组号**）

        Returns:
            int: channel group 索引

        Raises:
            KeyError: 变量不存在或数据源已关闭
        """
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        meta = self._var_to_meta.get(display_name)
        if meta is None:
            raise KeyError(f"变量 '{display_name}' 不存在")
        return meta.group_index

    def get_var_time_array(
        self, display_name: str, expected_len: Optional[int] = None
    ) -> np.ndarray:
        """返回与指定变量严格配对的时间戳数组。

        优先命中通道级 ``_channel_time_cache``（invalidation bits 过滤通道）；
        其次复用组级 ``_time_cache``（仅在未指定 ``expected_len`` 或长度匹配时）。
        未命中或长度不符时按配对合并读取补齐，避免将组级全长 master 错配给短样本。
        """
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        meta = self._var_to_meta.get(display_name)
        if meta is None:
            raise KeyError(f"变量 '{display_name}' 不存在")
        gi = meta.group_index
        with self._state_lock:
            if self._closed:
                raise KeyError("MDF 数据源已关闭")
            ch_x = self._channel_time_cache.get(display_name)
            if ch_x is not None:
                self._channel_time_cache.move_to_end(display_name)
                return ch_x
            group_x = self._time_cache.get(gi)
            if group_x is not None and (
                expected_len is None or len(group_x) == expected_len
            ):
                self._time_cache.move_to_end(gi)
                return group_x

        with self._io_lock:
            self._ensure_open()
            with self._state_lock:
                ch_x = self._channel_time_cache.get(display_name)
                if ch_x is not None:
                    self._channel_time_cache.move_to_end(display_name)
                    return ch_x
                group_x = self._time_cache.get(gi)
                if group_x is not None and (
                    expected_len is None or len(group_x) == expected_len
                ):
                    self._time_cache.move_to_end(gi)
                    return group_x

            cycles_nr = self._group_cycles_nr(gi)
            if (
                expected_len is not None
                and cycles_nr is not None
                and expected_len != cycles_nr
            ):
                new_x, _ = self._read_paired_xy_locked(display_name, meta)
                with self._state_lock:
                    return self._cache_put_channel_time(display_name, new_x)

            master_ci = self._group_master_ci.get(gi, 0)
            master_signal = self._mdf.get(
                name=None,
                group=gi,
                index=master_ci,
            )
            new_x = master_signal.timestamps.astype(np.float64)
            if expected_len is not None and len(new_x) != expected_len:
                new_x, _ = self._read_paired_xy_locked(display_name, meta)
                with self._state_lock:
                    return self._cache_put_channel_time(display_name, new_x)
            with self._state_lock:
                return self._cache_put_time(gi, new_x)

    def get_group_time_array(self, group_index: int) -> np.ndarray:
        """返回指定 group 的 master 时间戳数组。

        复用已有 _time_cache（LRU 淘汰），与 get_value_from_name 共享缓存。
        缓存命中只取 _state_lock（慢 get 期间仍为微秒级）；未命中才进
        _io_lock 读取 master 时间轴并 double-check。

        Args:
            group_index: channel group 索引

        Returns:
            np.ndarray: float64 时间戳数组
        """
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        with self._state_lock:
            if self._closed:
                raise KeyError("MDF 数据源已关闭")
            timestamps = self._time_cache.get(group_index)
            if timestamps is not None:
                self._time_cache.move_to_end(group_index)
                return timestamps
        with self._io_lock:
            self._ensure_open()
            with self._state_lock:
                timestamps = self._time_cache.get(group_index)
                if timestamps is not None:
                    self._time_cache.move_to_end(group_index)
                    return timestamps
            master_ci = self._group_master_ci.get(group_index, 0)
            master_signal = self._mdf.get(
                name=None,
                group=group_index,
                index=master_ci,
            )
            new_ts = master_signal.timestamps.astype(np.float64)
            with self._state_lock:
                return self._cache_put_time(group_index, new_ts)

    def get_group_label(self, group_index: int) -> str:
        """返回 group 的可读标签。

        优先使用 acq_name，其次 comment 前 20 字符，兜底 "G{index}"。
        用于 tooltip 和搜索栏候选列表。结果按 loader 实例缓存为纯字符串快照，
        后续调用不再读 asammdf 对象（只需 _meta_lock 微秒级）。

        Args:
            group_index: channel group 索引

        Returns:
            str: 可读标签（如 "ECU1 (G0)" 或 "G5"）
        """
        with self._meta_lock:
            self._ensure_open()
            return self._group_label_locked(group_index)

    def _group_label_locked(self, group_index: int) -> str:
        """组标签计算/缓存（调用方必须已持有 _meta_lock）。"""
        cached = self._group_label_cache.get(group_index)
        if cached is not None:
            return cached
        if group_index not in self._raw_metadata:
            label = f"G{group_index}"
        else:
            group_obj = self._mdf.groups[group_index]
            cg = getattr(group_obj, "channel_group", None)
            acq_name = getattr(cg, "acq_name", "") or ""
            if acq_name.strip():
                label = f"{acq_name.strip()} (G{group_index})"
            else:
                comment = getattr(cg, "comment", "") or ""
                if comment.strip():
                    short = comment.strip()[:20]
                    label = f"{short} (G{group_index})"
                else:
                    label = f"G{group_index}"
        self._group_label_cache[group_index] = label
        return label

    def get_group_fingerprint(self, group_index: int) -> dict:
        """返回指定 channel group 的组指纹（R2）。

        由组内数据通道 ``original_name``（裸名，排除时间通道）的 64 位
        哈希集合 + ``acq_name`` + ``comment`` 构成。必须用裸名：显示名含
        ``_G{gi}``，组序漂移会让指纹自毁。

        Args:
            group_index: channel group 索引

        Returns:
            ``{acq_name, comment, names_hash, truncated}``（副本）

        Raises:
            KeyError: 数据源已关闭或组不存在
        """
        with self._meta_lock:
            self._ensure_open()
            cached = self._group_fp_cache.get(group_index)
            if cached is None:
                metas = self._raw_metadata.get(group_index)
                if metas is None:
                    raise KeyError(f"channel group {group_index} 不存在")
                group_obj = self._mdf.groups[group_index]
                cg = getattr(group_obj, "channel_group", None)
                cached = build_group_fingerprint(
                    [
                        m.original_name
                        for m in metas
                        if not m.is_time_channel
                    ],
                    getattr(cg, "acq_name", "") or "",
                    getattr(cg, "comment", "") or "",
                )
                self._group_fp_cache[group_index] = cached
            # 返回副本：调用方会写进模板并再次序列化，禁止污染缓存
            return {
                "acq_name": cached["acq_name"],
                "comment": cached["comment"],
                "names_hash": list(cached["names_hash"]),
                "truncated": bool(cached["truncated"]),
            }

    def get_header_info(self) -> dict:
        """返回 HD 块（文件头）的属性，不依赖任何具体通道。

        文件级信息（版本 / 作者 / 部门 / 项目 / 主题 / 起始时间 / 文件注释）
        在 MDF 里挂在 header 块上，与具体通道无关 —— 但 ``_mdf`` 是私有
        属性，UI 层不应直接碰它，故在此开一个公开出口。

        与 ``get_channel_info()["header"]`` 取值完全同源（同一份
        ``_HEADER_ATTRS``），零磁盘 I/O（实测单次约 0.045 ms）。
        """
        with self._meta_lock:
            self._ensure_open()
            return dict(self._header_attrs_locked())

    def _header_attrs_locked(self) -> dict:
        """HD 块属性快照（调用方必须已持有 _meta_lock）。"""
        if self._header_attrs_cache is None:
            self._header_attrs_cache = self._block_attrs(
                getattr(self._mdf, "header", None), self._HEADER_ATTRS
            )
        return self._header_attrs_cache

    def get_original_name_index(self) -> dict[str, str]:
        """返回 显示名 → 原始通道名 的索引（显示层降级兜底）。

        与 ``get_source_index`` 同形：一次性取整表，调用方缓存后在 loader
        关闭时仍能还原裸名（``get_metadata`` 在关闭后必然抛错）。

        首次调用时建表并缓存（按 loader 实例）：整表 1.2 万条，每次现取
        会把「打开多变量表 / 反复右键复制」拖到秒级。

        Returns:
            dict[str, str]: 显示名 → 原始通道名（副本）。
        """
        with self._meta_lock:
            self._ensure_open()
            if self._original_name_index is None:
                self._original_name_index = {
                    meta.name: (meta.original_name or meta.name)
                    for meta in self._metadata
                }
            return dict(self._original_name_index)

    def _hd_device_list_locked(self) -> frozenset[str]:
        """HD 注释里的设备白名单（调用方必须已持有 _meta_lock）。

        通道名后缀推断设备时要它当护栏：只有 ``Devices:`` 清单里列出的
        名字才算设备（实测真实文件里 ``CalcDev`` 这类计算设备不带冒号）。
        """
        if self._hd_devices_cache is None:
            header = self._header_attrs_locked()
            self._hd_devices_cache = parse_hd_devices(header.get("comment"))
        return self._hd_devices_cache

    def _resolved_device(self, ch, cg_info) -> str:
        """该通道的设备标识：SI.path 优先，缺失时按通道名后缀推断。

        口径必须与 ``get_source_index`` 完全一致：R5 映射写回取的是来源
        索引，匹配侧（``identity_from_channel_info``）读的是这里。两侧
        口径不同就会「别名写进模板却永远不命中」——SI.path 缺失、只能从
        通道名后缀推设备时尤其明显。
        """
        src = getattr(ch, "source", None)
        source = (
            {
                "name": getattr(src, "name", "") or "",
                "path": getattr(src, "path", "") or "",
            }
            if src is not None
            else {}
        )
        fields = source_fields(
            {"name": getattr(ch, "name", "") or "", "source": source},
            cg_info,
            self._hd_device_list_locked(),
        )
        return str(fields.get("device") or "")

    def get_source_index(self) -> dict[str, dict]:
        """返回 显示名 → ``{device, ecu, group}`` 的来源索引（R5）。

        遍历聚合后的 ``_metadata``（含显示名与组内通道号），再按
        ``(group_index, channel_index)`` 定位原始 channel 取 SI 块；
        display_names 等块属性只有原始通道对象上才有，因此仍要回到原始
        对象读取。首次调用时一次遍历并缓存；结果随 loader 实例自然失效
        （换 loader 即重建）。

        **返回基数的变化**：C1 之前按 ``(组号, 原名)`` 建索引，组内同名会
        互相覆盖，返回条数是「塌缩后条数」；现在按通道建索引，返回条数
        等于**通道数**（真实文件 12150 条）。

        解析口径与 ``mdf_attribution.source_fields`` 共用：
        - 设备：SI.path 优先，缺失时回退通道名后缀；
        - ECU：SI.name（过滤 asammdf 伪影源名）；
        - 组：acq_name 优先，comment 兜底。

        Returns:
            dict[str, dict]: 仅包含有来源信息的变量（副本）。
        """
        with self._meta_lock:
            self._ensure_open()
            if self._source_index is not None:
                return {k: dict(v) for k, v in self._source_index.items()}
            header = self._header_attrs_locked()
            devices = parse_hd_devices(header.get("comment"))
            index: dict[str, dict] = {}
            cg_cache: dict[int, dict] = {}
            for meta in self._metadata:
                gi = meta.group_index
                group_obj = self._mdf.groups[gi]
                cg_info = cg_cache.get(gi)
                if cg_info is None:
                    cg = getattr(group_obj, "channel_group", None)
                    cg_info = {
                        "acq_name": getattr(cg, "acq_name", "") or "",
                        "comment": getattr(cg, "comment", "") or "",
                    }
                    cg_cache[gi] = cg_info
                channels = getattr(group_obj, "channels", None) or []
                ci = meta.channel_index
                if ci < 0 or ci >= len(channels):
                    continue
                ch = channels[ci]
                src = getattr(ch, "source", None)
                channel_info = {
                    "name": getattr(ch, "name", "") or "",
                    "source": (
                        {
                            "name": getattr(src, "name", "") or "",
                            "path": getattr(src, "path", "") or "",
                        }
                        if src is not None
                        else {}
                    ),
                }
                fields = source_fields(channel_info, cg_info, devices)
                if fields:
                    index[meta.name] = fields
            self._source_index = index
            return {k: dict(v) for k, v in index.items()}

    def get_group_variables(self, group_index: int) -> list[str]:
        """列出指定 channel group 内的全部变量名（聚合后显示名，按通道顺序）。

        必须读 self._metadata（聚合后）而不是 _raw_metadata：后者存的是文件里的
        原始通道名，跨组重名时表格列名是 Press_~1/Press_~1_C1（见
        _build_aggregated_properties 的 conflict_names 分支），组内重名时是
        Press_ECU_A_Dev1（追加来源段），用原始名去 get_series 会
        KeyError。时间通道在聚合时已被排除，无需再过滤。

        未知 group 返回空列表（与 get_group_time_array 对越界 group 的宽容处理
        一致）。但注意：数据源已 close 时 _ensure_open 仍抛 KeyError，"不必
        try/except"仅指越界组这一种情况；UI 侧调用方（_pending_group_var_count
        / 批量添加入口）按"会抛"口径做降级，口径以测试
        test_closed_loader_raises_keyerror 为准。

        Args:
            group_index: channel group 索引

        Returns:
            list[str]: 该组的变量显示名，顺序与文件内通道顺序一致
        """
        with self._meta_lock:
            self._ensure_open()
            return [m.name for m in self._metadata if m.group_index == group_index]

    def search_variables(
        self, keyword: str, limit: int = 50
    ) -> list[tuple[str, int, str]]:
        """跨所有 group 搜索变量名（大小写不敏感子串匹配）。

        当前无 UI 调用方：变量数值表定位框只列“已加入表格”的变量（见
        DataTableDialog._refresh_var_locator_items），本方法作为 loader 的
        通用元数据接口保留，供后续全文件搜索类需求直接使用。

        Args:
            keyword: 搜索关键词
            limit: 最大返回数量

        Returns:
            list[tuple[str, int, str]]: [(display_name, group_index, group_label), ...]
        """
        keyword_lower = keyword.lower()
        results: list[tuple[str, int, str]] = []
        # 元数据查询只取 _meta_lock（不碰 _io_lock）；组标签走缓存后是纯内存
        # 字符串，整次搜索在微秒~毫秒级完成，慢 get 期间不阻塞 UI。
        with self._meta_lock:
            self._ensure_open()
            label_cache: dict[int, str] = {}
            for meta in self._metadata:
                if keyword_lower in meta.name.lower():
                    gi = meta.group_index
                    if gi not in label_cache:
                        label_cache[gi] = self._group_label_locked(gi)
                    results.append((meta.name, gi, label_cache[gi]))
                    if len(results) >= limit:
                        break
        return results

    # ------------------------------------------------------------------
    # Read-only metadata access (供变量信息窗口使用)
    #
    # 这组接口的存在意义：不让 UI 层直接触碰 _mdf 与块对象，使信息提取
    # 逻辑与具体 Loader 解耦。返回值均为已提取好的基础类型（str/int/float/
    # dict），UI 层只需组织展示，不需感知 MDF3/MDF4 的块结构差异。
    # ------------------------------------------------------------------

    _CHANNEL_ATTRS = (
        "name", "unit", "channel_type", "sync_type", "data_type",
        "bit_count", "byte_offset", "bit_offset", "precision",
        "lower_limit", "upper_limit", "address", "comment",
        # description: v3 的 CN 长文本落点（合成文件只写 description、comment 为空）；
        # display_names: v4 的层级显示名映射。两者供归属信息提取使用，v3/v4 互缺
        # 一侧时由 getattr 置 None，调用方按缺省处理。
        "description", "display_names",
    )
    _CG_ATTRS = (
        "cycles_nr", "samples_byte_nr", "record_id",
        "acq_name", "acq_source", "comment",
    )
    _SOURCE_ATTRS = ("name", "path", "bus_type", "source_type", "comment", "address")
    _CONV_ATTRS = (
        "conversion_type", "unit", "name", "a", "b", "formula",
        "ref_param_nr", "comment",
        "P1", "P2", "P3", "P4", "P5", "P6", "P7",
    )
    _HEADER_ATTRS = (
        "author", "department", "project", "subject",
        "start_time_string", "comment",
    )

    @staticmethod
    def _block_attrs(obj, names: tuple) -> dict:
        """按名从 asammdf 块对象提取属性；对象为 None 时返回空 dict。

        bytes 统一解码为 str，缺失属性置 None，保证 UI 层拿到的都是可直接
        渲染的类型。不同 MDF 版本的块属性集不同（如 v3 的 RAT 转换用 P1..P4、
        v4 用 a/b），用 getattr 兼容两者而不做版本分支。

        可调用属性（如 v3/v4 HeaderBlock.start_time_string 均为**方法**而非数据）
        一律无参调用取返回值，调用失败置 None —— 宁可少一行，也不能把 bound
        method 的 repr 原样显示给用户。
        """
        if obj is None:
            return {}
        out = {}
        for n in names:
            v = getattr(obj, n, None)
            if callable(v):
                try:
                    v = v()
                except Exception:
                    logger.debug("块属性 %s 调用失败", n, exc_info=True)
                    v = None
            if isinstance(v, bytes):
                v = v.decode("utf-8", errors="replace").rstrip("\x00")
            out[n] = v
        return out

    def get_metadata(self, display_name: str) -> Optional[VarMetadata]:
        """返回聚合后的变量元数据对象（不存在时返回 None）。

        与 get_channel_info / get_samples_chunked 保持一致：数据源已关闭时
        抛 KeyError。若此处静默返回 None，调用方就无法区分"变量不存在"与
        "数据源已关闭"，改进 I 的统一降级契约也就失效了。
        """
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        with self._meta_lock:
            self._ensure_open()
            return self._var_to_meta.get(display_name)

    def get_channel_info(self, display_name: str) -> dict:
        """返回单通道的完整块结构信息。

        全部来自加载期已解析的内存对象，**零磁盘 I/O**（实测六组全属性
        访问约 99 μs），因此可在 UI 线程同步调用。

        dtype 取自 ch.dtype_fmt：实测 v3/v4 通用且与实际读取 dtype 一致
        （v3 字符串通道 -> dtype('S256')、v4 数值通道 -> dtype('uint16')），
        因此字符串通道识别无需 get(record_count=1) 探测。

        channel 组额外携带 description / display_names 两个文本字段，
        供 src.data.mdf_attribution 提取变量归属信息（设备 / ECU / 函数）。
        """
        with self._meta_lock:
            self._ensure_open()
            cached_info = self._channel_info_cache.get(display_name)
            if cached_info is not None:
                return self._copy_channel_info(cached_info)
            meta = self._var_to_meta.get(display_name)
            if meta is None:
                raise KeyError(f"变量 '{display_name}' 不存在")

            gi, ci = meta.group_index, meta.channel_index
            group = self._mdf.groups[gi]
            channels = group.channels
            ch = channels[ci]
            cg = group.channel_group

            dtype_fmt = getattr(ch, "dtype_fmt", None)
            try:
                np_dtype = np.dtype(dtype_fmt) if dtype_fmt is not None else None
            except TypeError:
                np_dtype = None

            version = str(getattr(self._mdf, "version", "") or "")
            data_type = getattr(ch, "data_type", None)
            string_dts = _STRING_DT_MDF3 if is_mdf3_version(version) else _STRING_DT_MDF4
            is_string_by_dt = data_type in string_dts

            # S=字节串 / U=Unicode 串 / O=对象，均不可绘图与统计；
            # 再并查 data_type 以覆盖 MDF4 字符串通道的 dtype_fmt 失真
            is_numeric = not is_string_by_dt and (
                np_dtype.kind not in "SUO" if np_dtype is not None else True
            )
            dtype_str = str(np_dtype) if np_dtype is not None else ""
            if (
                is_string_by_dt
                and np_dtype is not None
                and np_dtype.kind not in "SUO"
            ):
                # 如实标注，避免用户看到 uint64 却读到文本而困惑
                dtype_str = f"{dtype_str}（记录内为字符串索引，读取后解引用为文本）"

            master_ci = self._group_master_ci.get(gi)
            master_name = (
                channels[master_ci].name
                if master_ci is not None and master_ci < len(channels)
                else ""
            )

            cg_info = self._block_attrs(cg, self._CG_ATTRS)
            cg_info["channel_count"] = len(channels)

            source = self._block_attrs(
                getattr(ch, "source", None), self._SOURCE_ATTRS
            )
            resolved_device = self._resolved_device(ch, cg_info)
            if resolved_device:
                # 解析后的设备标识（SI.path 优先、缺失时按通道名后缀推断），
                # 与 get_source_index 同口径：身份匹配与 R5 映射写回必须用
                # 同一套 device，否则别名写进模板也命中不了。
                source["device"] = resolved_device

            info = {
                "meta": meta,
                "version": version,
                "dtype": dtype_str,
                "is_numeric": bool(is_numeric),
                "channel": self._block_attrs(ch, self._CHANNEL_ATTRS),
                "channel_group": cg_info,
                "source": source,
                "conversion": self._block_attrs(
                    getattr(ch, "conversion", None), self._CONV_ATTRS
                ),
                "header": self._header_attrs_locked(),
                "time_base": {
                    "master_name": master_name,
                    "nominal_raster_s": meta.nominal_raster_s,
                    "effective_rate_hz": meta.effective_rate_hz,
                    "time_min": meta.time_min,
                    "time_max": meta.time_max,
                    "sample_count": meta.sample_count,
                },
                "file": {
                    "path": self._path,
                    "size": self._file_size,
                    "group_count": len(self._raw_metadata),
                    "var_count": len(self._metadata),
                },
                "enum_map": meta.enum_map,
            }
            self._channel_info_cache[display_name] = info
            return self._copy_channel_info(info)

    @staticmethod
    def _copy_channel_info(info: dict) -> dict:
        """返回 channel info 的浅层副本：嵌套 dict 逐键拷贝，避免调用方污染缓存。"""
        out = dict(info)
        for key in (
            "channel", "channel_group", "source", "conversion",
            "header", "time_base", "file",
        ):
            value = out.get(key)
            if isinstance(value, dict):
                out[key] = dict(value)
        return out

    def get_samples_chunked(
        self, display_name: str, offset: int, count: int
    ) -> np.ndarray:
        """分块读取**物理值**样本，供后台统计流式累加。

        与 get_series() 的两个关键差异：
        1. 恒定 raw=False。绘图路径用 raw=meta.is_enum（枚举取码值配合文本
           标签），而统计必须基于物理值，否则 min/max/mean 得到的是无意义
           的枚举码。
        2. 不写入 _signal_cache。统计是块级流式累加，缓存整块会挤占绘图的
           LRU 空间（单条 428k float32 约 1.7 MB，上限 256 条）。

        调用方按 count 分块循环，可使单次锁持有时间控制在 ≤20 ms，
        UI 线程并发绘图无可感知停顿。

        ``count <= 0`` 表示"读到末尾"（供 sample_count 未回填的通道降级使用）。
        """
        if self._closed:
            raise KeyError("MDF 数据源已关闭")
        with self._meta_lock:
            self._ensure_open()
            meta = self._var_to_meta.get(display_name)
        if meta is None:
            raise KeyError(f"变量 '{display_name}' 不存在")
        with self._io_lock:
            self._ensure_open()
            # 必须把"读到末尾"规范化为 None 再交给 asammdf：实测 MDF4 会把
            # -1 当真实点数用于计算缓冲区大小，抛
            # ValueError: negative count（mdf_v4.py 的 bytearray(split_size)）；
            # 而 MDF3 恰好容忍 -1。两版行为不一致，故在此统一。
            record_count = count if count and count > 0 else None
            signal = self._mdf.get(
                name=None,
                group=meta.group_index,
                index=meta.channel_index,
                raw=False,
                record_offset=offset,
                record_count=record_count,
            )
            return signal.samples

    # ------------------------------------------------------------------
    # Properties (aligned with FastDataLoader interface)
    # ------------------------------------------------------------------

    @property
    def var_names(self) -> list[str]:
        return [m.name for m in self._metadata]

    @property
    def units(self) -> dict[str, str]:
        return {m.name: m.unit for m in self._metadata}

    @property
    def df(self):
        return None

    @property
    def df_validity(self) -> dict[str, int]:
        return {m.name: UNKNOWN for m in self._metadata}

    @property
    def datalength(self) -> int:
        return getattr(self, "_cached_max_samples", 0)

    @property
    def max_row_count(self) -> int:
        return self.datalength

    @property
    def global_time_range(self) -> tuple[float, float]:
        return getattr(self, "_cached_global_time_range", (0.0, 1.0))

    @property
    def baseline_density(self) -> float:
        t_min, t_max = self.global_time_range
        span = t_max - t_min
        if span > 0:
            return float(self.datalength) / span
        return 0.0

    @property
    def time_column_name(self) -> Optional[str]:
        for meta in self._metadata:
            if meta.is_time_channel and meta.group_index == self._current_group_index:
                return meta.name
        return "time"

    @property
    def time_axis_label(self) -> str:
        name = self.time_column_name or "time"
        unit = self.units.get(name, "-")
        return name_with_unit(name, unit)

    @property
    def path(self) -> str:
        return self._path

    @property
    def file_size(self) -> int:
        return self._file_size

    @property
    def time_values(self):
        gi = self._current_group_index
        with self._state_lock:
            cached_timestamps = self._time_cache.get(gi)
        if cached_timestamps is not None:
            return pd.Series(
                cached_timestamps, name=self.time_column_name or "time"
            )
        if not self._metadata:
            return pd.Series(np.arange(1), name="index")
        return pd.Series(np.arange(self.datalength), name="index")

    @property
    def time_channels_info(self) -> dict[str, str]:
        # 与基类契约一致返回 dict[str, str]（消费方按 key 检查/取值）；
        # MDF 时间通道为数值型，无日期格式串，值统一为空字符串
        return {m.name: "" for m in self._metadata if m.is_time_channel}

    @property
    def groups(self) -> list:
        result = []
        for gi in sorted(self._raw_metadata.keys()):
            group_metas = self._raw_metadata.get(gi, [])
            if not group_metas:
                continue
            result.append(
                {
                    "index": gi,
                    "var_names": [m.name for m in group_metas],
                }
            )
        return result

    @property
    def mdf_version(self) -> str:
        """MDF 版本号（如 "4.10"）。

        公开出口：``self._mdf`` 是私有的，UI 层不该直接碰它。
        与 ``get_channel_info()["version"]`` 同源（同一个 ``self._mdf.version``）。
        """
        mdf = getattr(self, "_mdf", None)
        if mdf is None:
            return ""
        return str(getattr(mdf, "version", "") or "")

    @property
    def group_count(self) -> int:
        return len(self._raw_metadata)

    @property
    def current_group_index(self) -> int:
        return self._current_group_index

    @property
    def row_count(self) -> int:
        return self.datalength

    @property
    def column_count(self) -> int:
        return len(self._metadata)
