"""组指纹构建与相似度（纯函数，零 Qt / 零 asammdf 依赖）。

身份匹配的组指纹由三部分组成：

- ``acq_name`` / ``comment``：组级文本，用于频率 / 采集组变化时的辅助证据；
- ``names_hash``：组内全部数据通道 ``original_name``（裸名）的 64 位
  blake2b 哈希集合。必须用裸名——显示名含 ``_G{gi}``，组序漂移会让指纹
  自毁；
- ``truncated``：通道数超过上限时置 True，表示主证据（Jaccard）需降级。

本模块只做数据变换，不感知 loader / 配置文件，便于级联（R2）与
proposal（R8）共用同一套打分核。
"""

from __future__ import annotations

import hashlib

from src.core.config import (
    GROUP_FP_BONUS_ACQ,
    GROUP_FP_BONUS_SI_NAME,
    GROUP_FP_BONUS_SI_PATH,
    GROUP_FP_BONUS_UNIT,
    GROUP_FP_COMMENT_MAX_LEN,
    GROUP_FP_MAX_NAMES,
    GROUP_FP_MIN_SCORE,
    GROUP_FP_PENALTY_UNIT_MISMATCH,
    GROUP_FP_VETO_MAX_LOSS,
    GROUP_FP_VETO_MIN_SCORE,
)

# 变化类型标签（需求 §5.3；界面与测试共用，禁止各处拼字符串）
CHANGE_DEVICE = "测量设备 / 通道变更"
CHANGE_ECU = "ECU / DBC / 软件版本变更"
CHANGE_GROUP = "采集组 / 测量频率变更"
CHANGE_UNIT = "单位变更（需确认）"
CHANGE_SOURCE = "来源信息变更"

_EMPTY_UNITS = ("", "-")


def hash_name(name: str) -> str:
    """通道裸名 → 64 位 blake2b 十六进制串（16 字符）。

    固定 UTF-8 编码，保证同一名字跨平台、跨会话哈希一致。
    """
    return hashlib.blake2b(name.encode("utf-8"), digest_size=8).hexdigest()


def build_group_fingerprint(
    channel_names, acq_name: str = "", comment: str = ""
) -> dict:
    """构建组指纹字典。

    Args:
        channel_names: 组内数据通道裸名（``original_name``）集合；时间通道
            由调用方排除。
        acq_name: channel group 的采集名。
        comment: channel group 的注释。

    Returns:
        ``{acq_name, comment, names_hash, truncated}``。``names_hash``
        去重后**排序**再截断，保证同一集合在不同文件 / 组序下指纹稳定。
    """
    names = sorted({str(n) for n in channel_names if n})
    truncated = len(names) > GROUP_FP_MAX_NAMES
    hashes = [hash_name(n) for n in names[:GROUP_FP_MAX_NAMES]]
    return {
        "acq_name": str(acq_name or ""),
        "comment": str(comment or ""),
        "names_hash": hashes,
        "truncated": truncated,
    }


def jaccard(a, b) -> float:
    """两组哈希集合的 Jaccard 相似度；任一集合为空时返回 0.0。"""
    sa, sb = set(a or ()), set(b or ())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


#: 组级一致性判定的四种结论（纯组级口径，不掺通道级加分）。
#:
#: - :data:`same`：模板组与候选组是同一个采集组；
#: - :data:`different`：不是同一个采集组；
#: - :data:`unknown`：没有足够的组级证据 —— **证据缺失 != 矛盾**，不得据此否决；
#: - :data:`same_acq_subset`：同采集名 + 严格子集（候选组丢失模板组超过
#:   :data:`GROUP_FP_VETO_MAX_LOSS` 的通道）。只在 L0（显示名恒等 + D9
#:   一致）放行；L1/L2/R2 仍按「不够同组」处理 —— 同 acq 子集兄弟组的
#:   device 矛盾必须继续被 D9 拦住。
GROUP_RELATION_SAME = "same"
GROUP_RELATION_DIFFERENT = "different"
GROUP_RELATION_UNKNOWN = "unknown"
GROUP_RELATION_SAME_ACQ_SUBSET = "same_acq_subset"


def group_relation(template_fp: dict | None, candidate_fp: dict | None) -> str:
    """模板组与候选组是不是同一个采集组（纯组级判定，零通道级加分）。

    为什么不能用 :func:`score_candidate` 的分数做这件事：那个分数在组级
    Jaccard 之上**无条件叠加**通道级加分（ECU / 设备 / 采集名 / 单位），
    而兄弟组（同设备采两遍）必然共享这些属性 —— 加分在兄弟组之间是常量
    偏移、没有区分度。于是组级相似度只要 >= 0.30，加分后必然越过 0.60
    的否决线：否决机制在最需要它的场景下必然失效（第 7 轮审查报告 P0-1）。

    本函数只看**整组通道裸名集合**：

    - 任一侧没有通道名 -> :data:`unknown`（证据缺失不等于矛盾）；
    - 任一侧被截断（组内通道数超过 :data:`GROUP_FP_MAX_NAMES`）-> 差集是
      截断噪声不是矛盾，退回纯 Jaccard 与 :data:`GROUP_FP_VETO_MIN_SCORE` 比；
    - 互有超出（各有对方没有的通道）-> :data:`different`；
    - 候选组是模板组的真子集 -> 丢失超过 :data:`GROUP_FP_VETO_MAX_LOSS`
      时：双方组名（采集名，空则回退注释）都非空且相同 ->
      :data:`same_acq_subset`（同组少采通道，仅 L0 放行）；组名不同或
      任一侧缺失 -> :data:`different`（fail-closed）；
    - 其余（候选组含模板组 / 完全相同 / 子集但丢失未过半）-> :data:`same`。

    Args:
        template_fp: 模板侧组指纹（:func:`build_group_fingerprint` 产物）。
        candidate_fp: 当前文件候选组的指纹。

    Returns:
        :data:`GROUP_RELATION_SAME` / :data:`GROUP_RELATION_DIFFERENT` /
        :data:`GROUP_RELATION_UNKNOWN` / :data:`GROUP_RELATION_SAME_ACQ_SUBSET`。
    """
    template_fp = template_fp or {}
    candidate_fp = candidate_fp or {}
    t_names = set(template_fp.get("names_hash") or ())
    c_names = set(candidate_fp.get("names_hash") or ())
    if not t_names or not c_names:
        return GROUP_RELATION_UNKNOWN
    truncated = bool(template_fp.get("truncated")) or bool(
        candidate_fp.get("truncated")
    )
    if truncated:
        # 组内通道数超上限时哈希集合只覆盖排序后的前 N 个名字，差集是
        # 截断噪声而非矛盾，只能退回纯 Jaccard。
        if jaccard(t_names, c_names) < GROUP_FP_VETO_MIN_SCORE:
            return GROUP_RELATION_DIFFERENT
        # 名字证据被削弱后，组名（采集任务名）是唯一的组级辅助证据：
        # 双方组名都非空且不同 -> 不是同一个采集任务 -> 不是同一组。
        # 只作否决、不作佐证：组名相同不能证明同组（同名采集任务极常见）。
        # 这条与 score_candidate 的截断降级同源（旧口径「采集名/单位各占
        # 0.5」），但方向相反：组名**不同**是否决，同名不加分。
        t_acq = _norm_text(template_fp.get("acq_name") or template_fp.get("comment"))
        c_acq = _norm_text(candidate_fp.get("acq_name") or candidate_fp.get("comment"))
        if t_acq and c_acq and t_acq != c_acq:
            return GROUP_RELATION_DIFFERENT
        return GROUP_RELATION_SAME
    t_only = t_names - c_names
    c_only = c_names - t_names
    if t_only and c_only:
        # 互有超出：两个组各有对方没有的通道 —— 不是同一组。
        return GROUP_RELATION_DIFFERENT
    if t_only and len(t_only) / len(t_names) > GROUP_FP_VETO_MAX_LOSS:
        # 候选组是模板组的真子集且丢失过半。同采集名 + 严格子集更像「同组
        # 少采了通道」，不再一律判 different，而是单独标记：消费方只在 L0
        # （显示名恒等 + D9 一致）放行，L1/L2/R2 仍拒绝 —— 否则同 acq 子集
        # 兄弟组的 device 矛盾会被「唯一同名」覆盖（F5→F1/F2 的 14 条）。
        t_name = _group_name(template_fp)
        c_name = _group_name(candidate_fp)
        if t_name and c_name and t_name == c_name:
            return GROUP_RELATION_SAME_ACQ_SUBSET
        # 组名不同，或任一侧缺失（证据不足）：保持旧口径 fail-closed。
        return GROUP_RELATION_DIFFERENT
    return GROUP_RELATION_SAME


def _group_name(fp: dict) -> str:
    """组名：先归一 ``acq_name``，为空再回退 ``comment``。

    必须先归一再看空：纯空白 ``acq_name`` 不是有效组名，否则
    ``"  " != "BusA"`` 会被误判成「组名不同」而错杀同 acq 子集。
    """
    return _norm_text(fp.get("acq_name")) or _norm_text(fp.get("comment"))


def _norm_text(value) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:GROUP_FP_COMMENT_MAX_LEN]


def _norm_unit(value) -> str:
    if not isinstance(value, str):
        return ""
    unit = value.strip()
    return "" if unit in _EMPTY_UNITS else unit


def _eq_nonempty(a: str, b: str) -> bool:
    """只有双方非空且相等才成立：空值相等不得加分。"""
    return bool(a) and bool(b) and a == b


def score_candidate(
    template_fp: dict,
    candidate_fp: dict,
    template_identity: dict | None = None,
    candidate_identity: dict | None = None,
) -> dict:
    """R2 证据打分（纯函数，级联与 proposal 共用）。

    Args:
        template_fp: 模板侧组指纹（``build_group_fingerprint`` 产物）。
        candidate_fp: 当前文件候选组的指纹。
        template_identity: 模板侧曲线身份（原始分中的 SI / 单位证据）。
        candidate_identity: 候选曲线的身份（由 ``get_channel_info`` 提取）。

    Returns:
        ``{raw, score, changes, unit_conflict, truncated, basis}``：

        - ``raw``：未截断原始分（排序与 margin 用）；
        - ``score``：展示 / 阈值用封顶分（0–1）；
        - ``changes``：需求 §5.3 变化标签；
        - ``unit_conflict``：单位双侧非空且不同（一律禁止自动命中）；
        - ``truncated``：任一侧指纹截断（Jaccard 已降级）。
    """
    template_fp = template_fp or {}
    candidate_fp = candidate_fp or {}
    template_identity = template_identity or {}
    candidate_identity = candidate_identity or {}

    t_names = template_fp.get("names_hash") or []
    c_names = candidate_fp.get("names_hash") or []
    truncated = bool(template_fp.get("truncated")) or bool(
        candidate_fp.get("truncated")
    )
    t_acq = _norm_text(
        template_fp.get("acq_name") or template_fp.get("comment")
    )
    c_acq = _norm_text(
        candidate_fp.get("acq_name") or candidate_fp.get("comment")
    )
    t_dev = _norm_text(template_identity.get("device"))
    c_dev = _norm_text(candidate_identity.get("device"))
    t_ecu = _norm_text(template_identity.get("ecu"))
    c_ecu = _norm_text(candidate_identity.get("ecu"))
    t_unit = _norm_unit(template_identity.get("unit"))
    c_unit = _norm_unit(candidate_identity.get("unit"))

    jac = jaccard(t_names, c_names)
    if truncated:
        # 主证据被截断：降级为组文本 / 单位相似度，各占一半；缺证据即 0
        raw = 0.0
        if _eq_nonempty(t_acq, c_acq):
            raw += 0.5
        if _eq_nonempty(t_unit, c_unit):
            raw += 0.5
    else:
        raw = jac

    if _eq_nonempty(t_ecu, c_ecu):
        raw += GROUP_FP_BONUS_SI_NAME
    if _eq_nonempty(t_dev, c_dev):
        raw += GROUP_FP_BONUS_SI_PATH
    if _eq_nonempty(t_acq, c_acq):
        raw += GROUP_FP_BONUS_ACQ
    if _eq_nonempty(t_unit, c_unit):
        raw += GROUP_FP_BONUS_UNIT

    unit_conflict = bool(t_unit) and bool(c_unit) and t_unit != c_unit
    if unit_conflict:
        raw -= GROUP_FP_PENALTY_UNIT_MISMATCH

    changes: list[str] = []
    if bool(t_dev) and bool(c_dev) and t_dev != c_dev:
        changes.append(CHANGE_DEVICE)
    if bool(t_ecu) and bool(c_ecu) and t_ecu != c_ecu:
        changes.append(CHANGE_ECU)
    if bool(t_acq) and bool(c_acq) and t_acq != c_acq:
        changes.append(CHANGE_GROUP)
    if unit_conflict:
        changes.append(CHANGE_UNIT)
    all_differ = all(
        bool(left) and bool(right) and left != right
        for left, right in (
            (t_dev, c_dev), (t_ecu, c_ecu), (t_acq, c_acq), (t_unit, c_unit)
        )
    )
    if all_differ and jac >= GROUP_FP_MIN_SCORE:
        changes.append(CHANGE_SOURCE)

    parts = ["truncated：Jaccard 降级" if truncated else f"Jaccard {jac:.2f}"]
    if _eq_nonempty(t_ecu, c_ecu):
        parts.append("ECU")
    if _eq_nonempty(t_dev, c_dev):
        parts.append("设备")
    if _eq_nonempty(t_acq, c_acq):
        parts.append("采集组")
    if _eq_nonempty(t_unit, c_unit):
        parts.append("单位")
    return {
        "raw": raw,
        "score": min(1.0, max(0.0, raw)),
        "changes": changes,
        "unit_conflict": unit_conflict,
        "truncated": truncated,
        "basis": " · ".join(parts),
    }
