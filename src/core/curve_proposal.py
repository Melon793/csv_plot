"""R8 匹配提案（纯计算，不写配置、不弹窗）。

模板套用（``propose_identities``）与换数据 / 重载
（``propose_reload_identities``）共用 ``propose_resolutions``，保证两条
路径的级联推荐、冲突判定与候选结构一致。提案只描述“推荐什么”，是否
套用由 R8 用户确认后由调用方执行；取消必须零副作用。

状态语义：

- ``exact``：旧名在当前数据中且显示名恒等（无身份或 D9 校验通过）；
- ``remapped``：级联命中另一个当前显示名；
- ``unmatched``：旧名在当前数据中不存在，也没有唯一候选；
- ``demoted``：有身份但 D9 矛盾，或组级不一致且无法唯一重映射 → 应降占位；
- ``conflict``：目标被其他模板名占用 / 该名字本身处于占位集合。

``candidates`` 给 R8 的逐条下拉使用：名称、来源短标签、分数、是否已被
其他模板名占用。分数在 C3 接入组指纹评分后填充，C2 仅保证结构。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

from src.core.config import IDENTITY_GROUP_FP_ENABLED
from src.core.logger import get_logger
from src.core.template_identity import _Resolver

logger = get_logger(__name__)

STATUS_EXACT = "exact"
STATUS_REMAPPED = "remapped"
STATUS_UNMATCHED = "unmatched"
STATUS_DEMOTED = "demoted"
STATUS_CONFLICT = "conflict"


@dataclass
class ProposalContext:
    """一条提案的上下文（定位到具体页 / 格子 / plot）。

    ``group_fp`` / ``siblings`` 只参与计算，不进入界面展示：前者是本 plot
    的模板侧组指纹（禁止 resolver 全局查）；后者是 R3 的自推作用域
    （同一子图内的旧名集合）。
    """

    page_index: int = 0
    cell_index: int | None = None
    plot_ref: object | None = None
    group_ref: str = ""
    group_fp: dict | None = None
    siblings: list[str] | None = None
    #: L0.5 设备别名（R5）：{ecu, device}，用户在映射弹窗里选定的设备。
    alias: dict | None = None


@dataclass
class ProposalCandidate:
    """R8 下拉候选。"""

    name: str
    source: dict = field(default_factory=dict)
    score: float = 0.0
    occupied: bool = False
    # C5：该候选通道的**实际数据点数**；-1 表示未探测。
    # meta.sample_count 是所在通道组的 cycles（同一组内取值相同），
    # 分不出「有数据」与「预留空组」，因此只能实测 get_series()。
    points: int = -1


@dataclass
class CurveProposal:
    """单条曲线的匹配提案。

    ``template_name`` 是**模板侧**的曲线名（模板 / 旧数据里的显示名形态），
    与当前数据里的候选名 ``target`` 是两个命名空间，不可混用：

    - 它是 R3/R8 的作用域单位 —— 同一 plot 内的同名 `_G{数字}` 属于不同组，
      不能跨 plot 合并；
    - 它可能带来源段 / 通道号段等后缀（换录制后形态会变），**不是**裸名；
      界面展示必须走 ``identity_labels`` 转成裸名 + 来源标签，
      不得出现 ``_G``。

    供提案内部做键使用（见 :func:`_conflicting_targets`），不直接上屏。
    """

    template_name: str
    status: str
    target: str = ""
    confidence: float = 0.0
    changes: list[str] = field(default_factory=list)
    candidates: list[ProposalCandidate] = field(default_factory=list)
    basis: str = ""
    mode: str = "template"  # template | reload
    cancel_policy: str = "none"  # none | placeholder
    page_index: int = 0
    cell_index: int | None = None
    plot_ref: object | None = None
    group_ref: str = ""
    # C4：模板侧身份条目（含 original_name）。模板名往往不在当前 loader
    # 里，界面显示裸名时需要它兜底，否则内部名会被原样漏给用户。
    identity: dict | None = None


def _resolver_for(loader):
    gci = getattr(loader, "get_channel_info", None)
    var_names = getattr(loader, "var_names", None)
    if not callable(gci) or var_names is None:
        return None, None
    return (
        _Resolver(
            gci,
            list(var_names),
            get_group_fingerprint=getattr(loader, "get_group_fingerprint", None),
            get_var_group_index=getattr(loader, "get_var_group_index", None),
        ),
        set(var_names),
    )


def _source_index(loader) -> dict:
    get_si = getattr(loader, "get_source_index", None)
    if not callable(get_si):
        return {}
    try:
        return get_si()
    except (KeyError, AttributeError):
        return {}


def _build_candidates(
    resolver: _Resolver,
    source_index: dict,
    name: str,
    identity: dict | None,
    target: str,
    group_fp: dict | None,
    blocked: frozenset[str],
) -> tuple[list[ProposalCandidate], dict | None]:
    """构造 R8 候选：优先用 R2 打分明细，缺失时退名字候选。

    Returns:
        ``(candidates, matched_detail)``；``matched_detail`` 是推荐目标
        的 R2 明细（无评分路径时为 None）。
    """
    details: list[dict] = []
    if (
        IDENTITY_GROUP_FP_ENABLED
        and group_fp is not None
        and identity
        and identity.get("kind") == "mdf"
    ):
        details = resolver.r2_candidates(name, identity, group_fp, blocked)
    if details:
        matched = next((item for item in details if item["name"] == target), None)
        ordered = (
            ([matched] if matched is not None else [])
            + [item for item in details if item is not matched]
        )
        if target and matched is None:
            ordered.insert(0, None)
        candidates = []
        for item in ordered:
            if item is None:
                candidates.append(
                    ProposalCandidate(
                        name=target,
                        source=dict(source_index.get(target) or {}),
                    )
                )
            else:
                candidates.append(
                    ProposalCandidate(
                        name=item["name"],
                        source=dict(source_index.get(item["name"]) or {}),
                        score=item["score"],
                    )
                )
        return candidates, matched
    original = identity.get("original_name") if identity else None
    if isinstance(original, str) and original:
        names = resolver.same_name_candidates(identity)
    else:
        names = resolver.name_candidates(name)
    ordered_names = ([target] if target in names else []) + [
        cand for cand in names if cand != target
    ]
    return (
        [
            ProposalCandidate(
                name=cand,
                source=dict(source_index.get(cand) or {}),
            )
            for cand in ordered_names
        ],
        None,
    )


def _mark_occupied(proposals: list[CurveProposal]) -> None:
    """按模板名统计目标占用：同名模板在多 plot 复用不算冲突。"""
    owners: dict[str, set[str]] = {}
    for proposal in proposals:
        if proposal.target:
            owners.setdefault(proposal.target, set()).add(proposal.template_name)
    for proposal in proposals:
        for cand in proposal.candidates:
            others = owners.get(cand.name, set()) - {proposal.template_name}
            cand.occupied = bool(others)


def propose_resolutions(
    entries,
    loader,
    *,
    mode: str = "template",
    cancel_policy: str = "none",
) -> list[CurveProposal]:
    """通用提案核心。

    Args:
        entries: 可迭代的 ``(旧名, 身份条目 | None, blocked 集合,
            ProposalContext)``。
        loader: 当前数据 loader；无 ``get_channel_info`` / ``var_names``
            （CSV / Excel）时返回空提案，由调用方保持现状。
        mode: ``template`` 或 ``reload``，原样写进提案供 R8 区分取消策略。
        cancel_policy: R8 取消时不一致项的处理，``placeholder`` 表示降占位。

    Returns:
        与 entries 等长的提案列表（保持输入顺序）。
    """
    resolver, var_set = _resolver_for(loader)
    if resolver is None:
        return []
    entries = list(entries)
    # 与 resolve_identity_snapshot 同口径：先预占全部模板名。否则
    # 「Old_G9（身份命中 Press）+ Press」会给出 Old_G9→Press 的推荐，
    # 与级联（Press 预占）不一致，导致全恒等模板也弹 R8。
    for entry in entries:
        resolver.reserve(entry[0])
    source_index = _source_index(loader)
    proposals: list[CurveProposal] = []
    for entry in entries:
        name, identity, blocked, context = entry
        blocked_set = frozenset(blocked or ())
        new, dem = resolver.resolve_curve(
            name,
            identity,
            set(blocked_set),
            group_fp=context.group_fp,
            siblings=context.siblings,
            alias=context.alias,
        )
        if dem:
            # 与级联同口径（template_identity._resolve_identity_snapshot）：
            # 降占位即释放字面名，后置曲线可经 L1 合法占用该名并绘制。
            resolver.release(name)
            status, target, basis = STATUS_DEMOTED, "", "身份矛盾，无法唯一重映射"
        elif new != name:
            status, target, basis = STATUS_REMAPPED, new, "级联唯一命中"
        elif name in blocked_set:
            status, target, basis = STATUS_CONFLICT, "", "同名同时出现在占位集合"
        elif name in var_set:
            status, target, basis = STATUS_EXACT, name, "显示名一致"
        else:
            status, target, basis = STATUS_UNMATCHED, "", "当前数据缺失"
        candidates, matched = _build_candidates(
            resolver,
            source_index,
            name,
            identity,
            target,
            context.group_fp,
            blocked_set,
        )
        confidence = 1.0 if status == STATUS_EXACT else 0.0
        changes: list[str] = []
        if status in (STATUS_REMAPPED, STATUS_DEMOTED) and matched is not None:
            changes = list(matched["changes"])
            if status == STATUS_REMAPPED:
                confidence = matched["score"]
                basis = matched["basis"]
        proposals.append(
            CurveProposal(
                template_name=name,
                status=status,
                target=target,
                confidence=confidence,
                changes=changes,
                candidates=candidates,
                basis=basis,
                mode=mode,
                cancel_policy=cancel_policy,
                page_index=context.page_index,
                cell_index=context.cell_index,
                plot_ref=context.plot_ref,
                group_ref=context.group_ref,
                identity=identity,
            )
        )
    _mark_occupied(proposals)
    return proposals


def propose_identities(config, loader) -> list[CurveProposal]:
    """模板套用入口：遍历权威 pages（v1 回退 plots），只计算不写配置。"""
    entries = []
    seen: set[int] = set()
    pages = config.pages if config.pages else [None]
    for page_index, page in enumerate(pages):
        plots = page.plots if page is not None else config.plots
        for plot in plots:
            if id(plot) in seen:
                continue
            seen.add(id(plot))
            identities = plot.curve_identities or {}
            fingerprints = plot.group_fingerprints or {}
            aliases = plot.device_aliases or {}
            blocked = frozenset(plot.invalid_curves or ())
            # R3 作用域：同一 plot 内的旧名；不同 plot 的同名 _G 数字
            # 属于不同组，不能跨 plot 合并。
            siblings = list(plot.curves) + list(plot.invalid_curves)
            for name in plot.curves:
                identity = identities.get(name)
                group_ref = (identity or {}).get("group_ref", "")
                if not isinstance(group_ref, str):
                    group_ref = ""
                entries.append(
                    (
                        name,
                        identity,
                        blocked,
                        ProposalContext(
                            page_index=page_index,
                            cell_index=plot.cell_index,
                            plot_ref=plot,
                            group_ref=group_ref,
                            group_fp=(
                                fingerprints.get(group_ref) if group_ref else None
                            ),
                            siblings=siblings,
                            alias=aliases.get(name),
                        ),
                    )
                )
    return propose_resolutions(entries, loader, mode="template")


def propose_reload_identities(entries, loader) -> list[CurveProposal]:
    """R4 换数据 / 重载入口：entries 结构同 :func:`propose_resolutions`。

    重载取消后不一致项应降占位（需求 §11.2），故 cancel_policy 固定为
    ``placeholder``。
    """
    return propose_resolutions(
        entries, loader, mode="reload", cancel_policy="placeholder"
    )


def build_resolved_snapshot(
    config, proposals, assignments, loader, base_snapshot=None
):
    """把 R8 用户映射落成 ``ResolvedIdentity``（供 apply_config 直接消费）。

    先跑一次 ``resolve_identity_snapshot`` 解析 invalid_curves（placeholders
    也跟随 R3 / L2）；curves 侧**完全按用户映射重写**，不再二次解析覆盖
    用户选择（需求 §11.2 / §11.4）。

    Args:
        config: 原始模板配置（未解析）。
        proposals: ``propose_identities`` 的输出，顺序与 config 的
            pages/plots/curves 一致。
        assignments: ``{行号: 目标名}``；空串表示降占位。
        loader: 当前数据 loader。
        base_snapshot: 可复用的已解析快照（调用方已有则传入，避免重复
            resolve；invalid_curves 用它的结果）。

    Returns:
        ``ResolvedIdentity(config, remap, demoted)``。
    """
    from src.core.template_identity import (
        ResolvedIdentity,
        resolve_identity_snapshot,
    )

    base = base_snapshot or resolve_identity_snapshot(config, loader)
    resolved = base.config
    orig_pages = config.pages if config.pages else [None]
    new_pages = resolved.pages if resolved.pages else [None]
    remap: dict[str, str] = {}
    demoted: list[str] = []
    row = 0
    for page_index, (orig_page, page) in enumerate(zip(orig_pages, new_pages)):
        orig_plots = orig_page.plots if orig_page is not None else config.plots
        plots = page.plots if page is not None else resolved.plots
        for plot_index, (orig_plot, plot) in enumerate(zip(orig_plots, plots)):
            final_curves: list[str] = []
            placeholders: list[str] = []
            #: 本次被用户映射走的旧名（含其 base 解析名）：它们已被画出来，
            #: 不能同时留成幽灵占位。
            mapped_away: set[str] = set()
            # 元数据键以**原始模板**为准（base 快照已按算法改过名，
            # 不能用来匹配用户对旧名的映射）
            old_settings = dict(orig_plot.curve_settings or {})
            old_identities = dict(orig_plot.curve_identities or {})
            # 占位侧元数据键须跟随 base 快照的级联改名（与 resolve 的
            # _rename_metadata 同口径），否则身份/设置挂在旧键上与占位名
            # 脱钩，下次解析丢元数据。
            # 取表必须是**逐子图**的：base.remap 是跨子图的全局表且按
            # 「首次写入优先」记录，同名旧模板在两个子图解析到不同目标时
            # 全局表只有一个映射，用它会把 plot0 的占位元数据迁到 plot1
            # 的曲线名上（身份与曲线设置静默挂错对象）。
            plot_remap = base.plot_remaps.get((page_index, plot_index), {})
            invalid_rename = {
                name: plot_remap[name]
                for name in (orig_plot.invalid_curves or ())
                if name in plot_remap
            }
            moved_settings: dict = {}
            moved_identities: dict = {}
            for old_name in orig_plot.curves:
                proposal = proposals[row] if row < len(proposals) else None
                row += 1
                target = assignments.get(
                    row - 1, proposal.target if proposal is not None else ""
                )
                target = str(target or "")
                if target:
                    if target not in final_curves:
                        final_curves.append(target)
                    if target != old_name:
                        remap[old_name] = target
                    # 该曲线被映射走了：它的旧名与 base 解析名都不能再留成
                    # 占位（否则同一条曲线既被绘制又留幽灵占位）。
                    mapped_away.add(old_name)
                    mapped_away.add(plot_remap.get(old_name, old_name))
                    if old_name in old_settings:
                        moved_settings.setdefault(
                            target, old_settings.pop(old_name)
                        )
                    if old_name in old_identities:
                        moved_identities.setdefault(
                            target, old_identities.pop(old_name)
                        )
                else:
                    if old_name not in demoted:
                        demoted.append(old_name)
                    placeholders.append(old_name)
            # 未绑定到本次曲线名的元数据（孤儿条目）原样保留；
            # 占位改名过的键迁到 base 解析后的名字
            for key, value in old_settings.items():
                moved_settings.setdefault(invalid_rename.get(key, key), value)
            for key, value in old_identities.items():
                moved_identities.setdefault(invalid_rename.get(key, key), value)

            plot.curves = final_curves
            invalid = [
                name
                for name in (plot.invalid_curves or [])
                if name not in final_curves and name not in mapped_away
            ]
            for name in placeholders:
                if name not in final_curves and name not in invalid:
                    invalid.append(name)
            plot.invalid_curves = invalid
            plot.curve_settings = moved_settings
            plot.curve_identities = moved_identities
    # 与 resolve_identity_snapshot 一致：v2 配置的顶层 plots 是 pages[0]
    # 的镜像，重写 curves 后必须同步，否则下游读 config.plots 会看到旧值。
    if resolved.pages:
        resolved.plots = copy.deepcopy(resolved.pages[0].plots)
    return ResolvedIdentity(config=resolved, remap=remap, demoted=demoted)


def recheck_conflicts(
    proposals: list[CurveProposal],
    assignments: dict[int, str] | None = None,
) -> set[int]:
    """按当前分配复检目标冲突，返回冲突行索引集合。

    Args:
        proposals: 提案列表。
        assignments: ``{行索引: 目标名}``（用户手改后的值）；缺省用每条
            提案自己的 ``target``。

    Note:
        “同一模板名在多个子图重复出现”是正常资产，共享同一目标不算
        冲突；只有**不同模板名**争用同一目标才算。
    """
    def _target(index: int) -> str:
        proposal = proposals[index]
        if assignments and index in assignments:
            return assignments[index]
        return proposal.target

    owners: dict[str, set[str]] = {}
    for index, proposal in enumerate(proposals):
        target = _target(index)
        if target:
            owners.setdefault(target, set()).add(proposal.template_name)
    return {
        index
        for index in range(len(proposals))
        if _target(index) and len(owners.get(_target(index), set())) > 1
    }
