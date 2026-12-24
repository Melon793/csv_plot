"""库组合推荐：贪心集合覆盖（全局 + 按通道）。

选库框要回答两个**口径不同**的问题，混在一起说就会说错：

1. 「只用哪几个库就够？」—— 全局贪心集合覆盖，权重 = 帧数。它是**未绑定**
   语义（池顺序 first-match），算的是「只用这几个库时」的覆盖率，也就是完整
   池覆盖率的**下界**；
2. 「每个通道该用哪些库？」—— 逐通道算，某通道的推荐集就是它的唯一来源，
   **不做全局回落**（与 :meth:`CanDatabaseSet.find_frame` 的通道敏感语义
   一致），所以它的百分比天然等于按该绑定解码后的真实覆盖率。

因此「全局说够 100%」与「按通道绑定后只有 88%」可以同时成立 —— 这不是算法
出错，是两个口径的必然差异。UI 推荐区只展示按通道口径（逐条 CAN 列出）；
全局口径仅在没有任何通道拿到推荐时兜底显示，两个数字不可互相替代。

推荐范围严格限定在**用户已添加**的库里：不扫描目录、不访问用户没指定的
路径（本模块只吃调用方给的 ID 集合，天然满足）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

#: 一个库能解出的报文键：(CAN ID, 扩展位)。**不含通道** —— 库的报文定义与
#: 通道无关，通道只通过绑定（允许用哪些库）参与匹配。
FrameKey = tuple[int, bool]


@dataclass(frozen=True)
class BindingProjection:
    """通道绑定变更的纯投影：每个有正帧权的 ``(CAN ID, 扩展位)`` 前后对比。

    类别按有效绑定允许的定义链首个库（池序 first-match）判断：

    * ``lost``：变更有定义 → 变更后无定义（已解 ID 会变成未解）；
    * ``gained``：变更前无定义 → 变更后有定义；
    * ``winner_changed``：前后都有定义且生效库不同。

    前后都未解不分类；非正帧权的项不计入任何集合或帧数合计。``*_frames``
    是对应类别集合内的帧数之和；``before/after_covered_frames`` 是两边各自
    可解的总帧数。此对象只描述绑定语义，不预测 UI 是否允许写入。
    """

    channel: int
    lost: frozenset[FrameKey] = frozenset()
    gained: frozenset[FrameKey] = frozenset()
    winner_changed: frozenset[FrameKey] = frozenset()
    lost_frames: int = 0
    gained_frames: int = 0
    winner_changed_frames: int = 0
    before_covered_frames: int = 0
    after_covered_frames: int = 0
    winner_changes: Mapping[FrameKey, tuple[str, str]] = field(
        default_factory=dict,
    )


def project_channel_binding(
    channel: int,
    counts: Mapping[tuple[int, int, bool], int],
    id_index: Mapping[FrameKey, Iterable[str]],
    before_allowed: Iterable[str],
    after_allowed: Iterable[str],
) -> BindingProjection:
    """按池序定义链投影一次绑定变更（不修改输入，不访问 UI/IO）。

    Args:
        channel: 0 基通道。
        counts: 预扫计数 ``(channel, CAN ID, 扩展位) → 帧数``。
        id_index: 有序 ``(CAN ID, 扩展位) → (库路径, ...)``，tuple 顺序即池序。
        before_allowed: 变更前该通道有效允许的库集合。
        after_allowed: 变更后该通道有效允许的库集合。
    """
    weights: dict[FrameKey, int] = {}
    for (ch, can_id, ext), n in (counts or {}).items():
        if ch != channel or n <= 0:
            continue
        key: FrameKey = (can_id, bool(ext))
        weights[key] = weights.get(key, 0) + n

    before = set(before_allowed)
    after = set(after_allowed)
    lost: set[FrameKey] = set()
    gained: set[FrameKey] = set()
    winner_changed: set[FrameKey] = set()
    winner_changes: dict[FrameKey, tuple[str, str]] = {}
    lost_frames = gained_frames = winner_changed_frames = 0
    before_covered = after_covered = 0
    for key, weight in weights.items():
        defined = tuple(id_index.get(key, ()))
        before_winner = next((p for p in defined if p in before), None)
        after_winner = next((p for p in defined if p in after), None)
        if before_winner is not None:
            before_covered += weight
        if after_winner is not None:
            after_covered += weight
        if before_winner is not None and after_winner is None:
            lost.add(key)
            lost_frames += weight
        elif before_winner is None and after_winner is not None:
            gained.add(key)
            gained_frames += weight
        elif (
            before_winner is not None
            and after_winner is not None
            and before_winner != after_winner
        ):
            winner_changed.add(key)
            winner_changed_frames += weight
            winner_changes[key] = (before_winner, after_winner)
    return BindingProjection(
        channel=channel,
        lost=frozenset(lost),
        gained=frozenset(gained),
        winner_changed=frozenset(winner_changed),
        lost_frames=lost_frames,
        gained_frames=gained_frames,
        winner_changed_frames=winner_changed_frames,
        before_covered_frames=before_covered,
        after_covered_frames=after_covered,
        winner_changes=winner_changes,
    )


@dataclass(frozen=True)
class ChannelHint:
    """小通道的补充建议（贪心因阈值给不出推荐时用）。

    阈值用的是**全局**总帧数，所以帧数占比低于 ``min_gain`` 的通道拿不到按
    通道推荐。但占比小不等于不重要：这类通道同样可能是跨通道串库的高风险
    通道（两个库定义了同一个 ID，按池顺序决定用哪个 → 可能解错其中一路）。
    所以对被阈值挡下的通道单独看一眼，给一句「这个通道该绑哪个库」。
    """

    channel: int
    #: 建议绑定到哪个库（主推荐库，保留向后兼容）
    library: str
    #: 该通道的总帧数
    total_frames: int
    #: 当前绑定解不出的帧数（未绑定时为 0）
    gap_frames: int
    #: 绑定该库后可多解的帧数
    gain_frames: int
    #: 当前绑定不覆盖该通道的报文（未绑定且存在同 ID 多库冲突 → 按池顺序可能解错）
    risky: bool
    #: 建议绑定/补充的完整库组合（按贪心优先级）
    libraries: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.libraries and self.library:
            object.__setattr__(self, "libraries", (self.library,))


@dataclass(frozen=True)
class ChannelRecommendation:
    """单个通道的推荐绑定。

    覆盖口径与 :meth:`CanDatabaseSet.find_frame` 一致：只用 ``libraries``
    里的库在该通道上找定义，找不到就是解不出来（不回落全局池）。
    """

    channel: int
    #: 该通道推荐的库（按贪心选中的优先级）
    libraries: tuple[str, ...]
    #: 按该绑定能解出的帧数
    covered_frames: int
    #: 该通道的总帧数
    total_frames: int

    @property
    def coverage(self) -> float:
        return self.covered_frames / self.total_frames if self.total_frames else 0.0


@dataclass(frozen=True)
class PoolRecommendation:
    """全局推荐组合。

    覆盖口径是**未绑定**语义：只用 ``libraries`` 里的库，池顺序 first-match。
    """

    #: 推荐库的顺序（贪心选中的优先级）
    libraries: tuple[str, ...]
    #: 只用这几个库时可解出的帧数
    covered_frames: int
    #: 日志总帧数
    total_frames: int
    #: 单库独占占比（只用该库时可解出的比例，与池顺序无关）
    per_library: dict[str, float]
    #: 逐通道推荐（只含拿到推荐的通道；没有建议的通道不出现在这里）
    per_channel: dict[int, ChannelRecommendation]
    #: 小通道补充建议（贪心因阈值给不出推荐、但仍有可执行动作的通道）
    hints: dict[int, ChannelHint] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return self.covered_frames / self.total_frames if self.total_frames else 0.0


def _greedy(weights: dict[FrameKey, int],
            lib_ids: dict[str, set[FrameKey]],
            threshold: float, top_k: int) -> tuple[tuple[str, ...], int]:
    """贪心集合覆盖：每轮选「新增可解帧数最多」的库。

    Args:
        weights: ``(CAN ID, 扩展位) → 帧数``，本作用域内的帧权重。
        lib_ids: 库路径 → 它定义的 ID 集合。
        threshold: 边际增益下限（帧）。低于它就停止 —— 再加库也不值当。
        top_k: 最多选几个库。

    Returns:
        ``(选中的库, 覆盖帧数)``。
    """
    remaining = set(weights)
    chosen: list[str] = []
    covered = 0
    while len(chosen) < top_k:
        best_path = None
        best_gain = 0
        for path, ids in lib_ids.items():
            if not ids or path in chosen:
                continue
            gain = sum(weights[key] for key in ids & remaining)
            if gain > best_gain:
                best_path, best_gain = path, gain
        if best_path is None or best_gain < threshold:
            break
        chosen.append(best_path)
        covered += best_gain
        remaining -= lib_ids[best_path]
    return tuple(chosen), covered


def _channel_hint(channel: int,
                  weights: dict[FrameKey, int],
                  libs: dict[str, set[FrameKey]],
                  bindings: Optional[Mapping[int, Iterable[str]]],
                  *,
                  top_k: int = 4,
                  ) -> Optional[ChannelHint]:
    """贪心给不出推荐时的补充建议：指出这个通道该绑哪个库（或互补库组合）。

    只在**有可执行动作**时给出：绑定的库解不全（补库能多解几帧），
    或压根没绑定而多个库定义了该通道的**同一**报文 ID（按池顺序可能解错）。
    """
    keys = set(weights)
    if not any(ids & keys for ids in libs.values()):
        return None

    total = sum(weights.values())
    bound = (
        {p for p in (bindings.get(channel) or ()) if p in libs}
        if bindings else set()
    )

    if bound:
        cur: set[FrameKey] = set()
        for path in bound:
            cur |= libs[path]
        uncovered = {k: n for k, n in weights.items() if k not in cur}
        gap = sum(uncovered.values())
        if gap <= 0:
            return None  # 当前绑定已解全
        extra_libs = {p: ids for p, ids in libs.items() if p not in bound}
        chosen, gain = _greedy(uncovered, extra_libs, threshold=1, top_k=top_k)
        if not chosen or gain <= 0:
            return None  # 没有其余库能补上缺口
        return ChannelHint(
            channel=channel,
            library=chosen[0],
            total_frames=total,
            gap_frames=gap,
            gain_frames=gain,
            risky=False,
            libraries=chosen,
        )

    # 未绑定：只有至少一个报文 ID 被多个库同时定义时，池顺序才会影响解码。
    # 两个库定义互不相交的 ID 集合时不会串库，不误报 risky。
    ambiguous_keys = {
        k for k in keys
        if sum(1 for ids in libs.values() if k in ids) >= 2
    }
    if not ambiguous_keys:
        return None
    chosen, covered = _greedy(weights, libs, threshold=1, top_k=top_k)
    if not chosen:
        return None
    return ChannelHint(
        channel=channel,
        library=chosen[0],
        total_frames=total,
        gap_frames=0,
        gain_frames=covered,
        risky=True,
        libraries=chosen,
    )


def recommend_pool(counts: dict[tuple[int, int, bool], int],
                   db_ids: dict[str, set[FrameKey]],
                   *,
                   bindings: Optional[Mapping[int, Iterable[str]]] = None,
                   top_k: int = 4, min_gain: float = 0.005,
                   ) -> PoolRecommendation:
    """贪心集合覆盖：全局推荐组合 + 逐通道推荐。

    Args:
        counts: ``(通道, CAN ID, 扩展位) → 帧数``。预扫采样与 loader 全量
            分桶都能直接喂进来 —— 采样时结果是估计值，UI 自行标注。
        db_ids: 库路径 → 该库定义的 ``(CAN ID, 扩展位)`` 集合。字典顺序即
            池优先级（同 ID 多库时靠前的库生效）。
        bindings: 0 基通道 → 该通道当前绑定的库路径。用于给**小通道**判断
            当前绑定有没有缺口；``None`` = 全部通道按全局池处理。
        top_k: 最多推荐几个库。
        min_gain: 边际增益下限，占**全局总帧数**的比例。全局与按通道两套
            算法统一用它，否则两边的结果不可比。

    Returns:
        :class:`PoolRecommendation`。``counts`` 为空时返回空推荐。
    """
    if not counts:
        return PoolRecommendation((), 0, 0, {}, {})

    total = sum(counts.values())
    # 全局口径：ID 跨通道归并（与命中列同口径），通道只在按通道那套里起作用
    id_weights: dict[FrameKey, int] = {}
    channel_weights: dict[int, dict[FrameKey, int]] = {}
    for (ch, aid, ext), n in counts.items():
        key = (aid, bool(ext))
        id_weights[key] = id_weights.get(key, 0) + n
        weights = channel_weights.setdefault(ch, {})
        weights[key] = weights.get(key, 0) + n

    # ID 集为空的库解不出任何东西，直接跳过（否则会占掉 top_k 名额）
    libs = {path: set(ids) for path, ids in db_ids.items() if ids}
    threshold = total * min_gain

    libraries, covered = _greedy(id_weights, libs, threshold, top_k)

    per_library = {
        path: (sum(id_weights[key] for key in ids if key in id_weights) / total)
        for path, ids in db_ids.items()
    }

    per_channel: dict[int, ChannelRecommendation] = {}
    hints: dict[int, ChannelHint] = {}
    for channel, weights in channel_weights.items():
        chosen, ch_covered = _greedy(weights, libs, threshold, top_k)
        if not chosen:
            # 没有任何一个库值得为这个通道单独绑：保持全局池，不给建议。
            # 这里不报「0%」—— 那会把「无需调整」说成「一个都解不出」。
            #
            # 已知取舍：阈值用的是**全局**总帧数，所以帧数占比低于 min_gain 的
            # 通道拿不到按通道推荐（哪怕只有它需要某个库）。统一分母是为了让
            # 全局与按通道两套结果可比（计划 §4.2 已拍板，评审 N-3）。
            # 占比低的通道仍可能有串库风险，故补一句可执行的提示。
            hint = _channel_hint(channel, weights, libs, bindings, top_k=top_k)
            if hint is not None:
                hints[channel] = hint
            continue
        # P1-7：已有绑定若在当前推荐下被收窄、导致覆盖帧数低于现状，
        # 按未解缺口把既有绑定里真正有增益的库补回，避免推荐本身降低覆盖率。
        if bindings and channel in bindings:
            bound_set = set(bindings.get(channel) or ())
            bound = [p for p in libs if p in bound_set]
            if bound:
                bound_keys: set[FrameKey] = set()
                for path in bound:
                    bound_keys |= libs[path]
                cur_covered = sum(weights[k] for k in bound_keys if k in weights)
                if ch_covered < cur_covered:
                    covered_keys: set[FrameKey] = set()
                    for path in chosen:
                        covered_keys |= libs[path]
                    missing_weights = {
                        k: n for k, n in weights.items()
                        if k in bound_keys and k not in covered_keys
                    }
                    chosen_set = set(chosen)
                    extra_pool = {
                        p: libs[p] for p in bound if p not in chosen_set
                    }
                    extra_chosen, extra_gain = _greedy(
                        missing_weights,
                        extra_pool,
                        threshold=1,
                        top_k=len(extra_pool),
                    )
                    if extra_chosen:
                        chosen = chosen + extra_chosen
                        ch_covered += extra_gain
        per_channel[channel] = ChannelRecommendation(
            channel=channel,
            libraries=chosen,
            covered_frames=ch_covered,
            total_frames=sum(weights.values()),
        )

    return PoolRecommendation(
        libraries=libraries,
        covered_frames=covered,
        total_frames=total,
        per_library=per_library,
        per_channel=per_channel,
        hints=hints,
    )
