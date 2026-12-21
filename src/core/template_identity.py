"""模板跨文件身份匹配引擎（方案 A，D3/D4/D9/D10/D12）。

dat/mdf/blf 同名通道加载时自动加 ``_G{gi}`` 后缀，后缀被原样写进模板；
换一笔测量数据组/桶序变化 → 后缀漂移 → 模板匹配失败或同名误配。本模块
提供纯函数 :func:`resolve_identities`：套用前把模板里的旧显示名重映射到
当前数据的显示名，loader 命名策略零改动（D3）。

级联（D4：回退只到"唯一候选"为止，多候选不猜）：

- **L0** 显示名恒等命中。模板有身份条目时做 D9 一致性校验：
  original_name 必须相等；双方单位均非空时必须相等；双方指纹均非空时
  按 D12 矛盾否决口径比对。任一不一致 → 降 L1 重解析。
  旧档无身份条目 → L0 维持现状（残余风险：无指纹文件同名换内容不可检测）。
- **L1** 身份指纹唯一命中（D12）：MDF = 双方均非空的 device/ecu 字段必须
  全等 + 至少一对非空相等（矛盾否决）；BLF = (frame, can_id, extended,
  bus_channel) 四元组全等。
- **L2** 旧档名字启发式（D10）：查找键 = 名字本身 + 剥 ``_G\\d+$`` 后缀名；
  loader 侧双索引 = original_name（裸名）+ BLF 专属 ``frame.original_name``
  （限定基名，loader 构造，不做点号拆分）。任一键在索引中恰好 1 个候选
  即命中；多候选一律 L3。
- **L3** 保持原名（套用时因变量缺失降级为占位）。
- **组级闸门（纯组级口径）**：模板组与候选组是不是同一个采集组，只看整组
  通道裸名集合（互有超出 → 不是同一组；同 acq 名严格子集丢失过半 → 单独
  标记 ``SAME_ACQ_SUBSET``，只在 L0（显示名恒等 + D9 一致）放行），不掺
  通道级加分 —— 兄弟组必然共享 ECU / 设备 / 单位，加分对它们没有区分度。
  任何自动绑定候选（L0 / L1 / L2 / R2）若不属于模板所属采集组，一律不得
  自动绑定；闸门在占用（claim）之前生效，被拒候选从不被占用。
- **身份矛盾 / 组级不一致 fail-closed（M-1 方案乙，用户拍板）**：有身份
  条目、L0 名字命中但一致性校验检出 D9 矛盾，或候选组与模板组组级不一致，
  且 L1/L2/R2 无法唯一重映射时，该曲线在 resolved config 中从 curves 移入
  invalid_curves（灰色占位，不绘制），名字进 demoted 名单。内部把两种
  原因拆成 ``d9_conflict`` / ``group_vetoed`` 并分别记日志；info 缺失
  （loader 异常态）只免 D9 判定，不免组级判定。旧档无身份 L0、纯缺失 L3、
  冲突被占用 L3 一律不改。demoted 由调用方并入失配口径（merge_demoted），
  ratio 不得虚高，三播报路径同规格披露。

契约：

- ``check_template_match`` 签名与返回形状零改动（D12）；调用方通过
  ``resolve_identity_snapshot`` 取得 resolved 配置与统计投影，匹配、套用和
  播报复用同一快照，不再在套用入口二次解析。
- 模板文件不因套用改写（D6）：产出深拷贝，原 config 不动。
- loader 为 None / 无 get_channel_info（CSV/Excel）→ 原样返回、remap/
  demoted 空（D8：CSV 路径不启用回退，行为与现状一致）。
- 冲突守卫：先跨权威配置预留字面曲线名，再整批解析真实 curves，最后解析
  invalid；不同模板名争抢同一当前名时第二个退 L3 + log warning。同一模板名
  在多个子图重复出现是正常资产，共享同一解析结果。
- v2 只解析权威 ``pages``；顶层 ``plots`` 是兼容回退视图，套用结束后从
  第 1 页同步，不参与身份分配和统计。

残余风险（披露）：
旧档无身份条目时 L0 同名换内容不可检测（D9 无法校验，维持现状）；
D9 矛盾后 L2 唯一候选（含兄弟候选被 claim 过滤后）回选自身仍照画——
拍板排除项（解释 #1，唯一候选不猜的反面：唯一即信）；**组级矛盾例外**：
L1/L2 的「唯一命中」若落在组级不一致的候选上，不绑定、不占用，继续
回退 —— 组级矛盾只能被组级正向证据（组闸门内的 R2 候选）推翻；
L3 保持原名不 claim；单格重复 resolved name 直接拒绝，避免同名资产两侧
共存或元数据互相覆盖；同名异身份分歧
remap 按不同模板名计数（终审 m-3，符合 D5 规格，已有 warning）。
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from src.core.config import (
    GROUP_FP_MIN_MARGIN,
    GROUP_FP_MIN_SCORE,
    IDENTITY_GROUP_FP_ENABLED,
    IDENTITY_R3_ENABLED,
    IDENTITY_R3_MIN_CONTAINMENT,
)
from src.core.group_fingerprint import (
    GROUP_RELATION_DIFFERENT,
    GROUP_RELATION_SAME_ACQ_SUBSET,
    GROUP_RELATION_UNKNOWN,
    group_relation,
    hash_name,
    score_candidate,
)
from src.core.logger import get_logger
from src.core.plot_config import PlotSessionConfig

logger = get_logger(__name__)

_SUFFIX_RE = re.compile(r"_G\d+$")
#: 新形态后缀：组内重名时是 ``_G{gi}_{来源标识}``，来源标识可能是设备名
#: （净化后只含字母数字与 ``. _ -``）或通道号段 ``~{ci}``。
_NEW_SUFFIX_RE = re.compile(r"_G\d+(?:_[A-Za-z0-9_.~\-]+)?$")
_R3_GROUP_RE = re.compile(r"_G(\d+)$")
#: 末尾「兜底序号 / 通道号段」形态：_C{n} / _~{ci}。段数固定，可直接剥。
_TAIL_SEG_RE = re.compile(r"(?:_C\d+|_~\d+)$")

#: asammdf 写入合成/脚本通道时注入的伪影 source.name（评审 MJ-9 探针实证），
#: 采集侧视为空，不得当成 ECU 指纹。
_ASAMMDF_ARTIFACT_SOURCE = "Channel inserted by Python Script"

#: 单位空值口径：MDF/BLF  loader 对无单位通道落 "-" 或 ""。
_EMPTY_UNITS = ("", "-")


@dataclass(frozen=True)
class ResolvedIdentity:
    """一次身份解析的配置与统计投影。"""

    config: PlotSessionConfig
    remap: dict[str, str]
    demoted: list[str]
    #: 每个子图的改名表：``(页序, 子图序)`` → {原始模板名: 本子图解析名}。
    #:
    #: ``remap`` 是**跨子图的全局表**且按「首次写入优先」记录：同一个旧
    #: 模板名在两个子图解析到不同目标时，全局表只留其中一个映射。占位
    #: 元数据迁移必须按子图取表，否则 plot0 的占位元数据会迁到 plot1 的
    #: 曲线名上（身份与曲线设置静默挂错对象）。
    plot_remaps: dict[tuple[int, int], dict[str, str]] = field(
        default_factory=dict
    )


def _l2_lookup_keys(name: str, identity: dict | None) -> tuple[str, ...]:
    """L2 / L0.5 查找键：只有确认剥掉的是派生 ``_G{gi}`` 后缀时才生成剥壳键。

    无身份条目（旧模板）维持 ``(name, stripped)`` 兼容；有 ``original_name``
    时仅当剥壳结果等于 ``original_name`` 或 ``frame.original_name`` 才放行，
    防止合法以 ``_G数字`` 结尾的信号名被误剥后错绑到另一条物理通道（P1-6）。
    """
    stripped = _SUFFIX_RE.sub("", name)
    if stripped == name:
        return (name,)
    if not isinstance(identity, dict):
        return (name, stripped)
    original = identity.get("original_name")
    if not isinstance(original, str) or not original.strip():
        return (name, stripped)
    allowed = {original}
    frame = identity.get("frame")
    if isinstance(frame, str) and frame.strip():
        allowed.add(f"{frame}.{original}")
    if stripped in allowed:
        return (name, stripped)
    return (name,)


def _norm_unit(unit) -> str:
    """单位归一：非 str / 空白 / '-' 一律视为空。"""
    if not isinstance(unit, str):
        return ""
    u = unit.strip()
    return "" if u in _EMPTY_UNITS else u


def identity_from_channel_info(info: dict) -> dict | None:
    """从 loader.get_channel_info 的返回 dict 提取身份条目。

    采集侧（导出后处理）与引擎侧（当前数据指纹）共用，保证两侧口径一致。
    无法构成有效身份（缺 original_name / BLF 四元组不全）→ None。
    kind 判定：带 ``can`` 子 dict → blf；带 ``source`` 子 dict → mdf；
    其余（未来 loader）→ None，不采集。
    """
    if not isinstance(info, dict):
        return None
    meta = info.get("meta")
    original_name = getattr(meta, "original_name", "")
    if not isinstance(original_name, str) or not original_name.strip():
        return None
    can = info.get("can")
    if isinstance(can, dict):
        frame = can.get("message_name")
        can_id = can.get("can_id")
        extended = can.get("is_extended")
        bus = can.get("bus_channel_index")
        if (
            not isinstance(frame, str) or not frame.strip()
            or not isinstance(can_id, int) or isinstance(can_id, bool)
            or not isinstance(extended, bool)
            or not isinstance(bus, int) or isinstance(bus, bool)
        ):
            return None
        entry = {
            "original_name": original_name,
            "kind": "blf",
            "frame": frame,
            "can_id": can_id,
            "extended": extended,
            "bus_channel": bus,
        }
    elif isinstance(info.get("source"), dict):
        entry = {"original_name": original_name, "kind": "mdf"}
        source = info["source"]
        # device：解析后的设备标识。loader 已把「SI.path 优先、缺失时按
        # 通道名后缀推断」的口径统一好（见 MDFLazyLoader._resolved_device），
        # 与 R5 映射写回所用的来源索引同源 —— 两侧口径不同就会「别名写进
        # 模板却永远不命中」。旧档 / 替身只有 path 时退回 path。
        device = source.get("device") or source.get("path")
        ecu = source.get("name")
        # device=SI.path、ecu=SI.name（刻意不复用 mdf_attribution 名字尾缀
        # 设备逻辑，MN-7）；asammdf 伪影 source.name 视为空（MJ-9）。
        if isinstance(device, str) and device.strip():
            entry["device"] = device
        if (
            isinstance(ecu, str) and ecu.strip()
            and ecu != _ASAMMDF_ARTIFACT_SOURCE
        ):
            entry["ecu"] = ecu
    else:
        return None
    unit = _norm_unit(getattr(meta, "unit", ""))
    if unit:
        entry["unit"] = unit
    return entry


def _mdf_fingerprint_match(template: dict, current: dict) -> bool:
    """D12 MDF L1：双方均非空字段必须全等 + 至少一对非空相等（矛盾否决）。"""
    positive = False
    for fld in ("device", "ecu"):
        t, c = template.get(fld), current.get(fld)
        if t and c:
            if t != c:
                return False
            positive = True
    return positive


def _blf_fingerprint_match(template: dict, current: dict) -> bool:
    """D12 BLF L1：四元组全等。模板侧四元组由 parse 保证齐全。"""
    return all(
        template.get(fld) == current.get(fld)
        for fld in ("frame", "can_id", "extended", "bus_channel")
    )


def _d9_consistent(template: dict, current_info: dict) -> bool:
    """D9：L0 恒等命中时的一致性校验（模板有身份条目才调用）。

    original_name 必须相等；双方单位均非空时必须相等；双方指纹均非空时
    按 D12 矛盾否决口径比对（MDF 逐字段矛盾否决；BLF 四元组全等）。
    """
    meta = current_info.get("meta") if isinstance(current_info, dict) else None
    if getattr(meta, "original_name", None) != template.get("original_name"):
        return False
    t_unit = _norm_unit(template.get("unit"))
    c_unit = _norm_unit(getattr(meta, "unit", ""))
    if t_unit and c_unit and t_unit != c_unit:
        return False
    current = identity_from_channel_info(current_info)
    if current is None:
        # 当前侧指纹不完整（理论上 MDF/BLF 不会）：只做 name/unit 校验
        return True
    if template.get("kind") != current.get("kind"):
        return False
    if template["kind"] == "mdf":
        for fld in ("device", "ecu"):
            t, c = template.get(fld), current.get(fld)
            if t and c and t != c:
                return False
        return True
    return _blf_fingerprint_match(template, current)


class _Resolver:
    """单次 resolve 的解析器：惰性建索引 + memo + 先到先得占用表。"""

    def __init__(
        self,
        get_channel_info,
        var_names: list[str],
        get_group_fingerprint=None,
        get_var_group_index=None,
    ):
        self._gci = get_channel_info
        self._var_names = var_names
        self._ggfp = get_group_fingerprint
        self._gvgi = get_var_group_index
        self._current_set = set(var_names)
        self._info_cache: dict = {}
        self._by_original: dict[str, list[str]] | None = None
        #: 反向映射：当前显示名 -> 原始通道名（裸名）。与 _by_original 同源，
        #: 用于「求裸名键」时精确取名，避免按名字形状猜。
        self._rev: dict[str, str] = {}
        self._by_qualified: dict[str, list[str]] = {}
        self._claimed: dict[str, str] = {}  # 当前名 → 模板名
        self._memo: dict = {}
        # 组级关系记忆：(模板组指纹 id, 候选组序号) → 组级关系。
        # 组判据是**组级**的：同一模板组对同一候选组的结论与曲线无关，
        # 不记忆就会把「每条曲线一次」变成 O(曲线数 x 候选数) 次集合运算
        # （实测 1120 曲线 +174 ms）。缓存值里带上模板组指纹引用，
        # id() 在对象存活期间不会被复用。
        self._group_rel_cache: dict[tuple[int, int], tuple[dict, str]] = {}

    def _info(self, name: str):
        if name not in self._info_cache:
            try:
                self._info_cache[name] = self._gci(name)
            except (KeyError, AttributeError):
                self._info_cache[name] = None
        return self._info_cache[name]

    def _build_index(self) -> None:
        """D10 双索引：original_name（裸名）+ BLF 限定基名。只在首次需要
        L1/L2 时建一次（全命中 L0 的套用零额外开销）。"""
        if self._by_original is not None:
            return
        by_original: dict[str, list[str]] = {}
        rev: dict[str, str] = {}
        for name in self._var_names:
            info = self._info(name)
            if info is None:
                continue
            meta = info.get("meta")
            on = getattr(meta, "original_name", "")
            if not isinstance(on, str) or not on:
                continue
            by_original.setdefault(on, []).append(name)
            rev[name] = on
            can = info.get("can")
            if isinstance(can, dict):
                frame = can.get("message_name")
                if isinstance(frame, str) and frame:
                    self._by_qualified.setdefault(f"{frame}.{on}", []).append(name)
        self._by_original = by_original
        self._rev = rev

    def _claim(self, target: str, template_name: str) -> bool:
        owner = self._claimed.get(target)
        if owner is None or owner == template_name:
            self._claimed[target] = template_name
            return True
        return False

    def reserve(self, name: str) -> None:
        self._claimed.setdefault(name, name)

    def release(self, name: str) -> None:
        if self._claimed.get(name) == name:
            self._claimed.pop(name, None)

    def _l1_candidates(self, name: str, identity: dict, *, respect_claim: bool = True) -> list[str]:
        self._build_index()
        kind = identity["kind"]
        t_unit = _norm_unit(identity.get("unit"))
        out = []
        for cand in self._by_original.get(identity["original_name"], []):
            info = self._info(cand)
            current = identity_from_channel_info(info) if info else None
            if current is None or current.get("kind") != kind:
                continue
            c_unit = _norm_unit(current.get("unit"))
            if t_unit and c_unit and t_unit != c_unit:
                # 与 L0 (_d9_consistent) 及 R2 (unit_conflict) 同口径：
                # 双方单位均非空且不同 → 禁止 L1 跨单位自动命中。
                continue
            if kind == "mdf":
                ok = _mdf_fingerprint_match(identity, current)
            else:
                ok = _blf_fingerprint_match(identity, current)
            if ok and (not respect_claim or self._claimed.get(cand) in (None, name)):
                out.append(cand)
        return out

    def _l05_alias_candidates(
        self,
        name: str,
        alias: dict,
        identity: dict | None = None,
        *,
        respect_claim: bool = True,
    ) -> list[str]:
        """L0.5：设备别名唯一命中（R5 设备映射）。

        别名 = {ecu, device}：用户在映射弹窗里为这条曲线选定的设备。
        命中条件：当前变量的来源 (ecu, device) 与别名一致，且**裸名**与
        模板曲线的裸名一致。必须恰好 1 个候选才算命中 —— 别名是「唯一
        命中证据」，多候选一律不猜（与 L1/L2 同口径）。
        """
        self._build_index()
        ecu = str(alias.get("ecu") or "").strip()
        device = str(alias.get("device") or "").strip()
        if not ecu and not device:
            return []
        keys: list[str] = []
        if identity:
            original = identity.get("original_name")
            if isinstance(original, str) and original:
                keys.append(original)
        for key in _l2_lookup_keys(name, identity):
            if key not in keys:
                keys.append(key)
        seen: dict[str, None] = {}
        for key in keys:
            for cand in self._by_original.get(key, []):
                info = self._info(cand)
                current = identity_from_channel_info(info) if info else None
                if current is None or current.get("kind") != "mdf":
                    continue
                if ecu and str(current.get("ecu") or "").strip() != ecu:
                    continue
                if device and str(current.get("device") or "").strip() != device:
                    continue
                if not respect_claim or self._claimed.get(cand) in (None, name):
                    seen.setdefault(cand, None)
        return list(seen)

    def _l2_candidates(self, key: str, name: str, *, respect_claim: bool = True) -> list[str]:
        self._build_index()
        seen: dict[str, None] = {}
        for index in (self._by_original, self._by_qualified):
            for cand in index.get(key, []):
                if not respect_claim or self._claimed.get(cand) in (None, name):
                    seen.setdefault(cand, None)
        return list(seen)

    def same_name_candidates(self, identity: dict) -> list[str]:
        """同 ``original_name`` 的全部当前变量（不按指纹过滤）。

        供 R8 候选列表使用：SI / 频率变化时 L1 会剔除的候选，仍应展示给
        用户人工选择。返回顺序沿用 loader 变量顺序。
        """
        self._build_index()
        on = identity.get("original_name") if isinstance(identity, dict) else None
        if not isinstance(on, str) or not on:
            return []
        return list(self._by_original.get(on, []))

    def _bare_keys(self, name: str) -> tuple[str, ...]:
        """求裸名键（候选列举专用；见计划 §B.9 / §C.2）。

        1. **当前文件的显示名** -> 反向映射取其 `original_name`（精确，无歧义）；
        2. **模板侧名字** -> 用新形态正则剥离，且剥出的键必须是当前文件
           `original_name` 索引（`_by_original`）中的合法键；
        3. **模板侧名字** -> 旧正则 `_G\\d+$`（旧模板兼容，保持既有行为）。

        `仅用于候选列举（R8 提案的候选列表）：L2 的查找键不用它 ——`
        `L2 会把「同名通道自身」重新绑给自己，绕过 D9 的 fail-closed 契约。`

        不采用「按名字形状猜」：字面名 `Press_G1` 与派生名 `Press_G1`
        形状完全相同，只有 loader 在构造时知道真相。
        """
        self._build_index()
        keys: list[str] = [name]
        rev = self._rev.get(name)
        if rev:
            keys.append(rev)
        else:
            stripped = _NEW_SUFFIX_RE.sub("", name)
            if stripped != name and stripped in self._by_original:
                keys.append(stripped)
            else:
                legacy = _SUFFIX_RE.sub("", name)
                if legacy != name:
                    keys.append(legacy)
            # 新形态后缀（来源段 / 通道号段 / 兜底序号）段数不定，正则剥不
            # 干净：改用「前缀必须命中当前文件的 original_name」反推。
            for guess in self._prefix_bare_keys(name):
                if guess not in keys:
                    keys.append(guess)
        return tuple(dict.fromkeys(keys))

    def _prefix_bare_keys(self, name: str) -> tuple[str, ...]:
        """按「前缀命中当前文件的原始名」反推裸名（当前形态专用）。

        新形态后缀形如 ``_ECU_Dev`` / ``_~1`` / ``_C1``：段数随来源
        信息变化，正则穷举不出来。护栏是「剥出来的键必须是当前文件里真实
        存在的 original_name（或限定基名）」——剥错也不会产生假键。

        BLF 的限定名（报文名.信号名）另走点号切分，裸名是后半段。
        """
        guesses: list[str] = []
        for text in self._tail_stripped_variants(name):
            if text and text in self._by_original:
                guesses.append(text)
                # 该变体本身就是当前文件里的**裸名** → 它就是答案，不再切
                # 更短的前缀：裸名本身含下划线时（Press_XCP 与 Press 同现），
                # 更短的前缀属于**另一个**通道，会把无关通道混进 R8 候选
                # 列表（用户可能据此错绑）。
                continue
            if "." in text:
                head, _, tail = text.rpartition(".")
                if tail and tail in self._by_original:
                    guesses.append(tail)
                if head and head in self._by_qualified:
                    guesses.append(head)
            parts = text.split("_")
            for i in range(len(parts) - 1, 0, -1):
                cand = "_".join(parts[:i])
                if cand in self._by_original:
                    guesses.append(cand)
                    break
        return tuple(dict.fromkeys(guesses))

    @staticmethod
    def _tail_stripped_variants(name: str) -> tuple[str, ...]:
        """去掉末尾「兜底序号 / 通道号段」后的名字变体。

        兜底序号（``_C{n}``）与通道号段（``_~{ci}``）的段数固定，
        可以直接剥；来源段的段数不定，只能靠前缀反推。
        """
        text = str(name)
        stripped = _TAIL_SEG_RE.sub("", text)
        if stripped == text:
            return (text,)
        return (stripped, text)

    def name_candidates(self, name: str) -> list[str]:
        """按名字 / 剥 ``_G\\d+$`` 后缀名查当前候选（不按指纹过滤）。

        两张索引都查：

        - ``_by_original``：键是裸信号名（``EngineSpeed``）；
        - ``_by_qualified``：键是 BLF 限定基名（``EngineData.EngineSpeed``）。

        只查前者会漏掉「旧模板名 = 报文名.信号名_G{gi}」这一形态：
        ``_bare_keys`` 剥掉 ``_G{gi}`` 后得到 ``EngineData.EngineSpeed``，那是
        ``_by_qualified`` 的键而非 ``_by_original`` 的键 → 候选列表为空，
        R8 弹窗无候选可选，旧模板无法套用（fail-closed，不误绑）。

        base 时代 loader 对重名信号产出 ``_G{gi}`` 形态的名字，其显示名直接
        落在 ``_by_original`` 的**值**列表里，故当时能查到；R3 去组号后
        显示名不再带 ``_G``，这个旧模板兼容路径就断了。
        """
        self._build_index()
        seen: dict[str, None] = {}
        for key in self._bare_keys(name):
            for index in (self._by_original, self._by_qualified):
                for cand in index.get(key, []):
                    seen.setdefault(cand, None)
        return list(seen)

    def r2_candidates(
        self,
        name: str,
        identity: dict,
        group_fp: dict,
        blocked: frozenset[str] = frozenset(),
    ) -> list[dict]:
        """同裸名候选的 R2 打分明细（按未截断原始分降序）。

        每项为 ``score_candidate`` 的返回 + ``{name, identity, group_index}``。
        仅 MDF 且 loader 提供 ``get_var_group_index`` /
        ``get_group_fingerprint`` 时可用；失败候选静默跳过。
        """
        if self._ggfp is None or self._gvgi is None:
            return []
        original = identity.get("original_name") if isinstance(identity, dict) else None
        if not isinstance(original, str) or not original:
            return []
        self._build_index()
        kind = identity.get("kind")
        out: list[dict] = []
        for cand in self._by_original.get(original, []):
            if cand in blocked:
                continue
            info = self._info(cand)
            if info is None:
                continue
            cand_identity = identity_from_channel_info(info)
            if cand_identity is None or cand_identity.get("kind") != kind:
                continue
            try:
                gi = self._gvgi(cand)
                cand_fp = self._ggfp(gi)
            except (KeyError, AttributeError, TypeError):
                continue
            detail = score_candidate(
                group_fp,
                cand_fp,
                template_identity=identity,
                candidate_identity=cand_identity,
            )
            detail["name"] = cand
            detail["identity"] = cand_identity
            detail["group_index"] = gi
            # 组级关系（纯组级判据）：供自动命中路径的组级闸门使用。
            # 不用于过滤 R8 候选列表 —— 那里要把被自动路径剔除的候选
            # 展示给用户人工选择。
            detail["group_relation"] = group_relation(group_fp, cand_fp)
            out.append(detail)
        out.sort(key=lambda item: item["raw"], reverse=True)
        return out

    def _pick_r2(
        self, name: str, candidates: list[dict]
    ) -> tuple[str, bool] | None:
        """按 fail-closed 规则从打分明细中选唯一自动命中目标。

        被其他模板名占用的候选先剔除；随后在**全量 free 候选**上取
        top/second 与 margin —— 不再先按组级关系筛减候选集。组级闸门改为
        对 **top** 否决：top 为 ``DIFFERENT`` / ``SAME_ACQ_SUBSET`` 时一律
        不自动命中（交回 L2 / R3 / L3），且否决发生在 claim 之前，被拒
        候选不会被占用。

        单位冲突 / 未达阈值 / margin 不足 / 无唯一最高同样不自动命中。
        """
        free = [
            cand for cand in candidates
            if self._claimed.get(cand["name"]) in (None, name)
        ]
        if not free:
            return None
        top = free[0]
        second = free[1] if len(free) > 1 else None
        if top.get("group_relation") in (
            GROUP_RELATION_DIFFERENT,
            GROUP_RELATION_SAME_ACQ_SUBSET,
        ):
            # 组级闸门（top 否决）：不是同一组的候选不得自动绑定。R2 的
            # 打分含通道级加分，兄弟组之间是常量偏移 —— 靠加分就能越过
            # 阈值。子集放宽只给 L0，R2 不放行 SAME_ACQ_SUBSET。
            return None
        if top["unit_conflict"]:
            return None
        if top["score"] < GROUP_FP_MIN_SCORE:
            return None
        if second is not None and top["raw"] - second["raw"] < GROUP_FP_MIN_MARGIN:
            return None
        self._claim(top["name"], name)
        return top["name"], False

    def _resolve_r3(
        self,
        name: str,
        identity: dict | None,
        blocked: frozenset[str],
        siblings: list[str] | None,
    ) -> tuple[str, bool] | None:
        """R3：旧名末尾 ``_G{gi}`` 自推组，按组名包含率唯一最高命中。

        模板路径与重载路径共用。数字只作模板 / 旧名内部分组键，绝不与
        当前文件组序号对位。无后缀、同组仅 1 条曲线、无唯一最高、包含率
        不足均返回 None（继续 L2 / L3）。
        """
        if not IDENTITY_R3_ENABLED or not siblings:
            return None
        if self._ggfp is None or self._gvgi is None:
            return None
        match = _R3_GROUP_RE.search(name)
        if match is None:
            return None
        suffix = match.group(1)
        bucket = [
            other for other in siblings
            if (m := _R3_GROUP_RE.search(other)) is not None
            and m.group(1) == suffix
        ]
        if len(bucket) < 2:
            return None
        template_hashes = {
            hash_name(_SUFFIX_RE.sub("", other)) for other in bucket
        }
        if not template_hashes:
            return None
        bare = _SUFFIX_RE.sub("", name)
        self._build_index()
        groups: dict[int, str] = {}
        for cand in self._by_original.get(bare, []):
            if cand in blocked:
                continue
            if self._claimed.get(cand) not in (None, name):
                continue
            try:
                gi = self._gvgi(cand)
            except (KeyError, AttributeError, TypeError):
                continue
            groups.setdefault(gi, cand)
        if len(groups) < 2:
            # 只有一个候选组时 L2 会唯一命中，R3 无需抢跑
            return None
        scored: list[tuple[float, str]] = []
        for gi, cand in groups.items():
            try:
                names = set(self._ggfp(gi).get("names_hash") or ())
            except (KeyError, AttributeError, TypeError):
                continue
            containment = len(template_hashes & names) / len(template_hashes)
            scored.append((containment, cand))
        if len(scored) < 2:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        best, second = scored[0], scored[1]
        if best[0] < IDENTITY_R3_MIN_CONTAINMENT:
            return None
        if best[0] == second[0]:
            return None
        self._claim(best[1], name)
        return best[1], False

    def resolve_curve(
        self,
        name: str,
        identity: dict | None,
        blocked_names: set[str] | None = None,
        group_fp: dict | None = None,
        siblings: list[str] | None = None,
        alias: dict | None = None,
    ) -> tuple[str, bool]:
        """curves 侧解析：返回 (当前显示名, 是否降占位)。

        降占位仅限「有身份条目 + L0 命中但 D9 矛盾 / 组级不一致 +
        L1/L2/R2 无法唯一重映射」路径（M-1 方案乙 + A2-4a）；L2 唯一候选
        回选自身不算降占位。

        ``group_fp`` 是**本 plot** 的模板侧组指纹（由调用方按
        ``plot.group_fingerprints[group_ref]`` 显式传入），禁止 resolver
        自行全局查 group_ref —— 不同 plot 的同名 ``g0`` 会串味。带组指纹
        时不走 memo：R2 的结果依赖指纹内容与 claim 状态，无法用轻量 key
        安全表达。
        """
        blocked = frozenset(blocked_names or ())
        if group_fp is not None or siblings is not None:
            # R2 / R3 的结果依赖指纹内容、同 plot 名字集合与 claim 状态，
            # 无法用轻量 memo key 安全表达，直接绕过 memo。
            return self._resolve_uncached(
                name, identity, blocked, group_fp, siblings, alias
            )
        memo_key = (
            name, tuple(sorted(identity.items())) if identity else None, blocked,
            tuple(sorted(alias.items())) if alias else None,
        )
        if memo_key not in self._memo:
            self._memo[memo_key] = self._resolve_uncached(
                name, identity, blocked, alias=alias
            )
        return self._memo[memo_key]

    def resolve_name(
        self,
        name: str,
        identity: dict | None,
        siblings: list[str] | None = None,
        group_fp: dict | None = None,
        alias: dict | None = None,
    ) -> str:
        """invalid_curves 侧解析：只换名，不降占位（已是占位）。"""
        return self.resolve_curve(
            name, identity, group_fp=group_fp, siblings=siblings, alias=alias
        )[0]

    def _group_relation(self, name: str, group_fp: dict | None) -> str:
        """候选通道所属组 与 模板侧组 的组级关系。

        返回 GROUP_RELATION_SAME / GROUP_RELATION_DIFFERENT /
        GROUP_RELATION_UNKNOWN。无组证据（模板侧无组指纹 / loader 不提供
        组指纹 / 通道不属于任何组）一律返回 UNKNOWN —— 证据缺失不等于
        矛盾，不得据此否决一个本来正确的命中。
        """
        if not IDENTITY_GROUP_FP_ENABLED:
            # 回滚开关关闭 = 整条组指纹链（含组级闸门）不参与，等价旧行为
            return GROUP_RELATION_UNKNOWN
        if not group_fp or self._ggfp is None or self._gvgi is None:
            return GROUP_RELATION_UNKNOWN
        try:
            cand_group = self._gvgi(name)
        except (KeyError, AttributeError, TypeError, IndexError):
            return GROUP_RELATION_UNKNOWN
        key = (id(group_fp), cand_group)
        try:
            cached = self._group_rel_cache.get(key)
        except TypeError:
            # 组序号不可哈希（loader 契约外）：跳过记忆化，直接算。
            key = None
            cached = None
        if cached is not None:
            return cached[1]
        try:
            cand_fp = self._ggfp(cand_group)
        except (KeyError, AttributeError, TypeError, IndexError):
            return GROUP_RELATION_UNKNOWN
        if not cand_fp:
            return GROUP_RELATION_UNKNOWN
        relation = group_relation(group_fp, cand_fp)
        if key is not None:
            self._group_rel_cache[key] = (group_fp, relation)
        return relation

    def _group_ok(
        self,
        name: str,
        group_fp: dict | None,
        *,
        allow_same_acq_subset: bool = False,
    ) -> bool:
        """候选通道可否自动绑定：组级关系不得为 DIFFERENT。

        组级闸门（统一口径）：L0 / L1 / L2 / R2 任何自动绑定候选，若它
        所属的采集组与模板侧不是同一组，一律不得自动绑定。闸门在占用
        （claim）之前生效 —— 被拒候选从不被占用，不存在「占了又拒」的
        泄漏，后一条曲线仍能绑定该候选。

        ``SAME_ACQ_SUBSET``（同 acq 名严格子集）默认按「不够同组」拒绝，
        只有 L0 显式传 ``allow_same_acq_subset=True`` 放行 —— 子集放宽只
        服务于「同组少采通道」的 L0 恒等命中；L1/L2/R2 是通道级「唯一
        命中」，若也放行会覆盖 D9 的 device 矛盾（F5→F1/F2）。
        """
        relation = self._group_relation(name, group_fp)
        if relation == GROUP_RELATION_DIFFERENT:
            return False
        if relation == GROUP_RELATION_SAME_ACQ_SUBSET:
            return allow_same_acq_subset
        return True

    def _l0_group_fp_consistent(
        self,
        name: str,
        group_fp: dict | None,
    ) -> bool:
        """L0 恒等命中时，用组指纹区分「同裸名同单位」的兄弟通道。

        D9 只比对 ``original_name`` / 单位 / 设备 / ECU。两条通道来自同一台
        设备（同一 ECU+设备；同一台设备被采两次是真实工程常态）或**来源
        信息缺失**时，D9 无法区分它们 —— 兄弟全部通过校验。

        此时若只看显示名恒等就认下（L0 短路），模板键会在换录制后指向
        **另一条物理通道**，且不降占位、不弹 R8 —— 用户看到的是错数据。
        根因在 ``mdf_lazy_loader`` 的 ``_C{n}`` 分配：排序键末位是组号，
        名字跟**组序**绑定而非跟物理内容绑定，组序一变即张冠李戴。

        组指纹（组内通道裸名集合的哈希 + 采集名/注释）能区分这类兄弟组：
        模板侧指纹与候选通道所属组的指纹不一致时，不能认下这个 L0 命中，
        让它继续走 L1/L2（R2 同样用组指纹打分）。

        拿不到指纹（无 group_fp / loader 不提供组指纹 / 组不存在）时返回
        True —— 保持既有行为，不因证据缺失而拒绝一个本来正确的命中。

        同 acq 严格子集（``SAME_ACQ_SUBSET``）在 L0 放行：显示名恒等 +
        D9 字段一致时，更像「同组少采了通道」而非兄弟组。这是 L0-only
        的放宽 —— L1/L2/R2 仍拒绝该关系（见 ``_group_ok``）。

        判据是**纯组级**的（group_relation）：只看整组通道裸名集合的互有
        超出 / 子集丢失比例，不掺通道级加分 —— 兄弟组必然共享 ECU /
        设备 / 单位，用加分撑起来的分数对兄弟组没有区分度。旧实现拿
        score_candidate 的分数当否决线，等于「组级相似度 >= 0.30 就必然
        放行」，否决机制在最需要它的场景下必然失效。
        """
        return self._group_ok(
            name, group_fp, allow_same_acq_subset=True
        )

    def _resolve_uncached(
        self,
        name: str,
        identity: dict | None,
        blocked: frozenset[str],
        group_fp: dict | None = None,
        siblings: list[str] | None = None,
        alias: dict | None = None,
    ) -> tuple[str, bool]:
        # 注意：group_fp 必须是调用方按本 plot 的 group_ref 显式传入的
        # 指纹，resolver 不做全局查找（不同 plot 的同名 g0 会串味）。
        conflict = False
        d9_conflict = False
        # 组级否决：L0 命中的通道不在模板所属采集组内。该信号一路带到
        # 最终 return —— 组级矛盾不能被 L1/L2 的「唯一命中」吞掉：那两层
        # 只到通道级，救回来的可能就是同一条错通道（旧实现因此出现
        # 「要降级」的日志与实际 demoted=[] / status=exact 并存）。
        group_vetoed = False
        # L0：显示名恒等（+D9 校验）。同名被别的模板名占用时也走回退。
        if name in self._current_set:
            if name not in blocked and self._claimed.get(name) in (None, name):
                if identity is None:
                    self._claim(name, name)
                    return name, False
                info = self._info(name)
                d9_ok = info is not None and _d9_consistent(identity, info)
                if d9_ok and self._l0_group_fp_consistent(name, group_fp):
                    self._claim(name, name)
                    return name, False
                if info is not None and not d9_ok:
                    # A2-4a：只在 D9 真矛盾时置位；组级不一致单独走
                    # group_vetoed，避免日志与内部语义互相冒充。
                    d9_conflict = True
                    logger.info("D9 身份矛盾，降级重解析: %s", name)
                # 组证据与 channel info 无关：info 缺失（loader 异常态）
                # 只免 D9 判定，不免组级判定。
                relation = self._group_relation(name, group_fp)
                if relation == GROUP_RELATION_SAME_ACQ_SUBSET:
                    # A2-1：同 acq 子集只在 D9 一致时放行（L0-only）。
                    # D9 矛盾 / info 缺失仍否决，且必须显式标记
                    # group_vetoed —— 否则会被 L1/L2 的「唯一同名」救回
                    # 到子集兄弟组（F5→F1/F2 的 device 矛盾）。
                    group_vetoed = True
                    logger.warning(
                        "同 acq 子集但 D9 不一致，不自动绑定: %s", name
                    )
                elif relation == GROUP_RELATION_DIFFERENT:
                    # 组级矛盾：命中通道属于另一个采集组。它不能被 L1/L2
                    # 的「唯一命中」救回来（那两层只到通道级），只有组级
                    # 正向证据（组闸门内的 R2 候选）才能重映射。
                    group_vetoed = True
                    logger.warning(
                        "组级指纹否决：命中通道不在模板所属组内: %s", name
                    )
                logger.info("L0 一致性校验未通过，降级重解析: %s", name)
            else:
                conflict = True
        # L0.5：设备别名唯一命中（R5）。用户在映射弹窗里选定的设备是
        # 「唯一命中证据」，优先于 L1 指纹与 L2 名字启发式。
        if alias:
            cands = [
                cand for cand in self._l05_alias_candidates(
                    name, alias, identity
                )
                if cand not in blocked
            ]
            if len(cands) == 1:
                # 组级闸门：别名命中也必须服从组级一致性，避免兄弟组同设备
                # 通道绕过 L0 置位的 group_vetoed。
                if not self._group_ok(cands[0], group_fp):
                    logger.info(
                        "L0.5 设备别名唯一候选组级不一致，不自动绑定: %s -> %s",
                        name, cands[0],
                    )
                else:
                    # 用户显式映射是「唯一命中证据」，优先于 D9 fail-closed：
                    # 用户既然点名了设备，就以他的判断为准（记日志便于回溯）。
                    self._claim(cands[0], name)
                    logger.info("L0.5 设备别名命中: %s → %s", name, cands[0])
                    return cands[0], False
            logger.info(
                "L0.5 设备别名未唯一命中（候选 %d 个）: %s", len(cands), name
            )
        # L1：身份指纹唯一命中（D12）
        if identity is not None:
            cands = [
                cand for cand in self._l1_candidates(name, identity)
                if cand not in blocked
            ]
            if len(cands) == 1:
                # 组级闸门：唯一候选不在模板所属组内 → 不绑定。组级矛盾
                # 不能被通道级的「唯一命中」吞掉（旧实现正是如此：日志说
                # 要降级，实际 demoted=[]、status=exact）。否决发生在占用
                # 之前，被拒候选从不被 claim，后一条曲线仍能绑定它。
                if not self._group_ok(cands[0], group_fp):
                    logger.info(
                        "L1 唯一候选组级不一致，不自动绑定: %s -> %s",
                        name, cands[0],
                    )
                else:
                    self._claim(cands[0], name)
                    return cands[0], False
            if not cands and any(
                cand not in blocked
                for cand in self._l1_candidates(name, identity, respect_claim=False)
            ):
                conflict = True
        # R2：组指纹评分（L1 与 L2 之间）。前置：模板侧有组指纹且同裸名
        # 候选 ≥ 2；否则跳过（唯一候选交给 L2，保持现有行为）。
        r2_rejected: set[str] = set()
        if (
            IDENTITY_GROUP_FP_ENABLED
            and group_fp is not None
            and isinstance(identity, dict)
            and identity.get("kind") == "mdf"
        ):
            r2_candidates = self.r2_candidates(name, identity, group_fp, blocked)
            if len(r2_candidates) >= 2:
                picked = self._pick_r2(name, r2_candidates)
                if picked is not None:
                    return picked
                # R2 已评审过但拒收的未占用候选（组否决 / 单位冲突 / 低分 /
                # margin 不足），不得被后续 L2「唯一未占用候选」救回绑定。
                r2_rejected = {
                    cand["name"]
                    for cand in r2_candidates
                    if self._claimed.get(cand["name"]) in (None, name)
                }
        # L2：查找键唯一候选（D10）
        for key in _l2_lookup_keys(name, identity):
            cands = [
                cand for cand in self._l2_candidates(key, name)
                if cand not in blocked and cand not in r2_rejected
            ]
            if len(cands) == 1:
                # 组级闸门（同 L1）：唯一候选不在模板所属组内 → 不绑定，
                # 继续回退；否决先于占用，被拒候选不会被占住。
                if not self._group_ok(cands[0], group_fp):
                    logger.info(
                        "L2 唯一候选组级不一致，不自动绑定: %s -> %s",
                        name, cands[0],
                    )
                else:
                    self._claim(cands[0], name)
                    return cands[0], False
            if not cands and not r2_rejected and any(
                cand not in blocked
                for cand in self._l2_candidates(key, name, respect_claim=False)
            ):
                conflict = True
        # R3：从旧名末尾 _G{gi} 自推组（无模板侧组指纹时兜底）。按计划
        # §3.3 级联顺序位于 L2 之后、L3 之前；不得抢在 L2 唯一候选之前。
        if group_fp is None:
            picked = self._resolve_r3(name, identity, blocked, siblings)
            if picked is not None:
                return picked
        # L3：保持原名（套用时因缺失降级为占位）
        if conflict:
            # 终审 m-1：§3.2 明文要求冲突退 L3 必须可观测
            logger.warning(
                "身份重映射冲突，退 L3（目标已被其他模板名占用）: %s", name
            )
        if d9_conflict:
            # M-1 方案乙：D9 矛盾且无法唯一重映射 → 降占位不绘制。
            # 冲突路径与纯缺失路径不在此列。
            logger.warning(
                "身份矛盾且无法唯一重映射，降占位（fail-closed）: %s", name
            )
        if group_vetoed:
            # 组级否决同样落到降占位：没有组级一致的唯一重映射 → fail-closed
            logger.warning(
                "组级不一致且无法唯一重映射，降占位（fail-closed）: %s", name
            )
        return name, d9_conflict or group_vetoed


def _iter_unique_plots(config: PlotSessionConfig):
    """只遍历权威视图：v2 pages，v1 回退 plots，并按对象身份去重。"""
    seen: set[int] = set()
    pages = config.pages if config.pages else [None]
    for page in pages:
        for plot in page.plots if page is not None else config.plots:
            if id(plot) not in seen:
                seen.add(id(plot))
                yield plot


def _plot_index_keys(config: PlotSessionConfig) -> dict[int, tuple[int, int]]:
    """子图对象 → ``(页序, 子图序)``；与 :func:`_iter_unique_plots` 同口径
    （同一子图对象重复出现时以首次出现的位置为准）。

    供调用方按子图定位解析结果：全局 remap 跨子图不唯一，逐子图的改名
    表必须能按稳定坐标取回。
    """
    keys: dict[int, tuple[int, int]] = {}
    pages = config.pages if config.pages else [None]
    for page_index, page in enumerate(pages):
        plots = page.plots if page is not None else config.plots
        for plot_index, plot in enumerate(plots):
            keys.setdefault(id(plot), (page_index, plot_index))
    return keys


def _rename_metadata(values, local: dict[str, str]):
    if not local:
        return values
    values = values or {}
    targets = set(local.values())
    renamed = {
        key: value
        for key, value in values.items()
        if key not in local and key not in targets
    }
    for key, target in local.items():
        if key in values:
            renamed[target] = values[key]
    return renamed


def resolve_identity_snapshot(config: PlotSessionConfig, loader) -> ResolvedIdentity:
    """一次解析身份并返回配置、重映射统计与降占位名单。"""
    if loader is None:
        return ResolvedIdentity(config, {}, [])
    gci = getattr(loader, "get_channel_info", None)
    var_names = getattr(loader, "var_names", None)
    if not callable(gci) or var_names is None:
        return ResolvedIdentity(config, {}, [])

    resolver = _Resolver(
        gci,
        list(var_names),
        get_group_fingerprint=getattr(loader, "get_group_fingerprint", None),
        get_var_group_index=getattr(loader, "get_var_group_index", None),
    )
    resolved = copy.deepcopy(config)
    plots = list(_iter_unique_plots(resolved))
    index_keys = _plot_index_keys(resolved)
    remap: dict[str, str] = {}
    demoted: list[str] = []
    #: 逐子图的改名表（原始模板名 → 本子图解析名）。
    plot_remaps: dict[tuple[int, int], dict[str, str]] = {}

    for plot in plots:
        identities = plot.curve_identities or {}
        for name in plot.curves:
            resolver.reserve(name)

    def _record_remap(name: str, new: str) -> None:
        if new != name:
            prev = remap.get(name)
            if prev is not None and prev != new:
                logger.warning("身份解析分歧: %s → %s / %s", name, prev, new)
            else:
                remap[name] = new
                logger.info("身份重映射: %s → %s", name, new)

    curve_results: dict[int, tuple[list[str], list[str], dict[str, str]]] = {}
    for plot in plots:
        identities = plot.curve_identities or {}
        fingerprints = plot.group_fingerprints or {}
        # L0.5 设备别名（R5）：{曲线键: {ecu, device}}
        aliases = plot.device_aliases or {}
        # R3 的作用域是单个 plot：不同 plot 的同名 _G 数字属于不同组，
        # 不能跨 plot 合并。
        siblings = list(plot.curves) + list(plot.invalid_curves)
        local: dict[str, str] = {}
        new_curves: list[str] = []
        demoted_here: list[str] = []
        for name in plot.curves:
            identity = identities.get(name)
            group_ref = (identity or {}).get("group_ref")
            group_fp = (
                fingerprints.get(group_ref)
                if isinstance(group_ref, str) and group_ref
                else None
            )
            new, dem = resolver.resolve_curve(
                name,
                identity,
                set(plot.invalid_curves),
                group_fp=group_fp,
                # R3 只在没有可用组指纹时参与；有指纹时保持 memo 可用
                siblings=None if group_fp is not None else siblings,
                # L0.5 设备别名（R5）：用户映射过的设备优先命中
                alias=aliases.get(name),
            )
            _record_remap(name, new)
            if new != name:
                local[name] = new
            if dem:
                resolver.release(name)
            if new in new_curves:
                logger.warning("单格重复 resolved name，跳过曲线: %s", new)
                continue
            if dem:
                if new not in demoted_here:
                    demoted_here.append(new)
            else:
                new_curves.append(new)
        curve_results[id(plot)] = (new_curves, demoted_here, local)

    for plot in plots:
        _new_curves, demoted_here, local = curve_results[id(plot)]
        for name, new in local.items():
            if name != new and name not in demoted_here:
                resolver.release(name)

    for plot in plots:
        identities = plot.curve_identities or {}
        # R2（评审 P1-4）：占位曲线也必须用当前 plot 的指纹，禁止沿用上个
        # plot 的循环变量——否则多子图时统一取最后一个 plot 的组指纹。
        fingerprints = plot.group_fingerprints or {}
        # L0.5 设备别名（R5）
        aliases = plot.device_aliases or {}
        new_curves, demoted_here, local = curve_results[id(plot)]
        siblings = list(plot.curves) + list(plot.invalid_curves)
        new_invalid: list[str] = []
        for name in plot.invalid_curves:
            identity = identities.get(name)
            group_ref = (identity or {}).get("group_ref")
            group_fp = (
                fingerprints.get(group_ref)
                if isinstance(group_ref, str) and group_ref
                else None
            )
            new = resolver.resolve_name(
                name,
                identity,
                siblings=None if group_fp is not None else siblings,
                group_fp=group_fp,
                alias=aliases.get(name),
            )
            _record_remap(name, new)
            if new != name:
                local[name] = new
            if new not in new_curves and new not in new_invalid:
                new_invalid.append(new)
        for name in demoted_here:
            if name not in new_curves and name not in new_invalid:
                new_invalid.append(name)
            if name not in demoted:
                demoted.append(name)
        plot.curves = new_curves
        plot.invalid_curves = new_invalid
        plot.curve_settings = _rename_metadata(plot.curve_settings, local)
        plot.curve_identities = _rename_metadata(identities, local)
        # 逐子图留存改名表：全局 remap 跨子图不唯一，占位元数据迁移必须
        # 按子图取表（否则会迁到别的子图的曲线名上）。
        index_key = index_keys.get(id(plot))
        if index_key is not None:
            plot_remaps[index_key] = dict(local)

    if resolved.pages:
        fallback = resolved.pages[0].plots
        if len(resolved.plots) != len(fallback) or any(
            left is not right for left, right in zip(resolved.plots, fallback)
        ):
            resolved.plots = copy.deepcopy(fallback)
    drawn = {name for plot in plots for name in plot.curves}
    demoted = [name for name in demoted if name not in drawn]
    return ResolvedIdentity(resolved, remap, demoted, plot_remaps)


def resolve_identities(
    config: PlotSessionConfig, loader
) -> tuple[PlotSessionConfig, dict[str, str], list[str]]:
    """兼容旧三元组接口：返回 (resolved_config, remap, demoted)。"""
    snapshot = resolve_identity_snapshot(config, loader)
    return snapshot.config, snapshot.remap, snapshot.demoted


def resolve_curve_names(
    identities: dict[str, dict],
    loader,
    names: list[str] | None = None,
    name_groups: list[list[str]] | None = None,
) -> tuple[dict[str, str], set[str], list[dict]]:
    """换数据 / 重载路径的薄解析：只换名，不改配置（R4 使用）。

    R2 不参与：旧 loader 快照没有模板侧 ``group_ref`` /
    ``group_fingerprints``。R3 必须参与——旧名末尾 ``_G{gi}`` 可自推组
    信息，因此不能把触发条件限定为 ``identity is None``。

    Args:
        identities: 旧名 → 身份条目（旧 loader 采集）。
        loader: 新数据 loader。
        names: 要解析的名字；缺省为 ``identities`` 的键。
        name_groups: R3 的作用域分组（每个子列表来自同一子图 / 快照块）；
            缺省把 ``names`` 视为同一组。不同子图的同名 ``_G`` 数字属于
            不同组，不能跨子图合并。

    Returns:
        ``(remap, demoted, details)``。``details`` 每项为
        ``{name, resolved, status, demoted}``，status 取值
        ``exact | remapped | unmatched | demoted``，供 R8 组织提案。
    """
    identities = identities or {}
    if names is None:
        names = list(identities.keys())
    gci = getattr(loader, "get_channel_info", None)
    var_names = getattr(loader, "var_names", None)
    if loader is None or not callable(gci) or var_names is None:
        return (
            {name: name for name in names},
            set(),
            [
                {
                    "name": name,
                    "resolved": name,
                    "status": "unmatched",
                    "demoted": False,
                }
                for name in names
            ],
        )

    resolver = _Resolver(
        gci,
        list(var_names),
        get_group_fingerprint=getattr(loader, "get_group_fingerprint", None),
        get_var_group_index=getattr(loader, "get_var_group_index", None),
    )
    current_set = set(var_names)
    siblings_by_name: dict[str, list[str]] = {}
    for group in (name_groups if name_groups is not None else [names]):
        group = list(group)
        for item in group:
            siblings_by_name[item] = group
    # 与完整级联同口径：先预占全部旧名，防止两条旧名反向抢同一新名
    for name in names:
        resolver.reserve(name)
    remap: dict[str, str] = {}
    demoted: set[str] = set()
    details: list[dict] = []
    for name in names:
        new, dem = resolver.resolve_curve(
            name, identities.get(name), siblings=siblings_by_name.get(name)
        )
        remap[name] = new
        if dem:
            status = "demoted"
            demoted.add(new)
        elif new != name:
            status = "remapped"
        elif name in current_set:
            status = "exact"
        else:
            status = "unmatched"
        details.append(
            {
                "name": name,
                "resolved": new,
                "status": status,
                "demoted": bool(dem),
            }
        )
    return remap, demoted, details


def merge_demoted(
    matched: set[str], unmatched: set[str], demoted: list[str]
) -> tuple[float, set[str], set[str]]:
    """demoted 并入失配口径（M-1 方案乙简报 §2，ratio 不得虚高）。

    check_template_match 只数 curves，降占位后分母会缩；调用方用本助手
    把 demoted 并入分母与缺失集合：返回 (ratio, matched, unmatched∪demoted)。
    demoted 为空时与 check_template_match 原值逐字一致（零回归）。
    """
    d = set(demoted)
    total = matched | unmatched | d
    ratio = len(matched) / len(total) if total else 1.0
    return ratio, matched, unmatched | d