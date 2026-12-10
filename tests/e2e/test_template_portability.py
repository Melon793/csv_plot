"""跨录制可移植性回归：模板套到另一个录制文件上，曲线要绑到同一条物理通道。

判定口径（用户看得到的结果，走 R8 提案真实路径）：
- **ok**：绑定到同名同通道，且单位 / 设备 / ECU / 总线均无矛盾。
- **drift**：绑定到同名同通道，但属性变了（单位 / 设备 / ECU / 总线矛盾）。
  这是产品**已拍板**的「唯一即信」契约（D9 矛盾后 L2 唯一候选仍照画，见
  ``src/core/template_identity.py`` 模块 docstring 的「残余风险」段），
  因此不算张冠李戴，但必须被统计出来。
- **wrong**：绑定到了**另一个变量**（裸名 / 帧名不一致）—— 张冠李戴，
  硬门槛必须为 0。
- **missing**：目标录制里连同名裸名的通道都没有（该录制没采这个变量），
  不算绑定错，也不计入比率分母。
- **lost**：目标录制里有同名通道，但没能安全绑定（身份矛盾 / 多候选 /
  降占位）。用户看得见（R8 弹窗逐条列出），且候选列表必须给出同名通道
  供人工改绑（R5）。

门槛：张冠李戴 = 0；正确绑定率（不含 missing）≥ 90%；正常漂移矩阵里
不允许出现 drift（组序变化、通道数变化不应改写单位 / 设备）。
「身份彻底变化」场景（同名单位漂移、BLF 换总线号 = 换了物理接线）不进
比率分母：它们要求的是「照画但可见」或 fail-closed，而不是可移植。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.core.curve_proposal import build_resolved_snapshot, propose_identities
from src.core.plot_config import PlotConfig, PlotPageConfig, PlotSessionConfig
from src.core.template_identity import identity_from_channel_info
from src.data.mdf_lazy_loader import MDFLazyLoader
from src.ui.plot_config_manager import PlotConfigManager
from tests.fixtures.data_factory import (
    make_blf_messages,
    write_blf,
    write_blf_pair,
    write_mdf,
    write_mdf_channels,
)

T0 = 1_700_000_000.0

#: 正确绑定率的门槛（施工目标：> 90%）
PORTABILITY_MIN = 0.90

#: 同一变量上可能被改写的属性（矛盾即 drift）
DRIFT_FIELDS = ("unit", "device", "ecu", "bus_channel")


def _template_of(loader):
    """把 loader 的全部变量做成模板（模拟用户「全选后保存模板」）。"""
    names = list(loader.var_names)
    cfg = PlotSessionConfig(
        pages=[PlotPageConfig(plots=[PlotConfig(curves=names)])]
    )
    PlotConfigManager._collect_curve_identities(
        cfg, SimpleNamespace(loader=loader)
    )
    return cfg


def _identity(loader, name):
    """通道的物理身份；通道不存在时返回 None。"""
    try:
        info = loader.get_channel_info(name)
    except (KeyError, AttributeError):
        return None
    return identity_from_channel_info(info)


def _bare_of(identity, fallback):
    """裸名（原始通道名）；身份缺失时退回显示名。"""
    return (identity or {}).get("original_name") or fallback


def _same_variable(src, dst):
    """两个身份是否指向**同一个变量**（裸名 + 帧名一致即算同一个）。

    属性的差异不算「不同变量」，由 :func:`_drift_fields` 单独判定。
    """
    if not src or not dst:
        return False
    if src.get("kind") != dst.get("kind"):
        return False
    if src.get("original_name") != dst.get("original_name"):
        return False
    if src.get("kind") == "blf" and src.get("frame") != dst.get("frame"):
        return False
    return True


def _drift_fields(src, dst):
    """同一变量上被改写的属性列表（双方非空且不等才算矛盾）。"""
    if not src or not dst:
        return []
    out = []
    for fld in DRIFT_FIELDS:
        a, b = src.get(fld), dst.get(fld)
        if a and b and a != b:
            out.append(fld)
    return out


def _verdicts(src_loader, dst_loader, cfg):
    """走 R8 提案真实路径，逐条模板曲线给出判定结果。

    模拟「用户打开新录制 → 套用模板 → 在 R8 弹窗里直接确认」，因此用的是
    提案的默认目标（不手工改绑）。

    Returns:
        list[dict]: 每项 {"name", "verdict", "target", "fixable"}，
        verdict ∈ ok | drift | wrong | lost | missing。
    """
    proposals = propose_identities(cfg, dst_loader)
    snapshot = build_resolved_snapshot(cfg, proposals, {}, dst_loader)
    drawn = set(snapshot.config.pages[0].plots[0].curves)
    out = []
    for proposal in proposals:
        name = proposal.template_name
        src_id = _identity(src_loader, name)
        bare = _bare_of(src_id, name)
        target = (
            proposal.target
            if proposal.status in ("exact", "remapped")
            else ""
        )
        if target and target in drawn:
            dst_id = _identity(dst_loader, target)
            if not _same_variable(src_id, dst_id):
                verdict = "wrong"
            elif _drift_fields(src_id, dst_id):
                verdict = "drift"
            else:
                verdict = "ok"
            out.append({
                "name": name,
                "verdict": verdict,
                "target": target,
                "fixable": True,
            })
            continue
        # 未绑定：目标录制里有没有同名通道？没有 = 该录制没采这个变量
        has_bare = any(
            _bare_of(_identity(dst_loader, v), v) == bare
            for v in dst_loader.var_names
        )
        fixable = any(
            _bare_of(_identity(dst_loader, c.name), c.name) == bare
            for c in proposal.candidates
        )
        out.append({
            "name": name,
            "verdict": "lost" if has_bare else "missing",
            "target": "",
            "fixable": fixable,
        })
    return out


def _summary(verdicts):
    """统计各判定计数与正确绑定率（分母不含 missing）。"""
    counts = {"ok": 0, "drift": 0, "wrong": 0, "lost": 0, "missing": 0}
    for item in verdicts:
        counts[item["verdict"]] += 1
    denom = len(verdicts) - counts["missing"]
    ratio = (counts["ok"] + counts["drift"]) / denom if denom else 1.0
    return counts, ratio


def _mdf_case(tmp_path, tag, kw_a, kw_b):
    a = write_mdf(tmp_path / f"{tag}_a.dat", **kw_a)
    b = write_mdf(tmp_path / f"{tag}_b.dat", **kw_b)
    la = MDFLazyLoader(str(a))
    lb = MDFLazyLoader(str(b))
    try:
        cfg = _template_of(la)
        return _verdicts(la, lb, cfg)
    finally:
        la.close()
        lb.close()


def _custom_case(tmp_path, tag, groups_a, groups_b):
    """用自定义合成 MDF（逐组指定 ECU / 设备 / 单位）跑一遍可移植性。"""
    a = write_mdf_channels(tmp_path / f"{tag}_a.dat", groups_a)
    b = write_mdf_channels(tmp_path / f"{tag}_b.dat", groups_b)
    la = MDFLazyLoader(str(a))
    lb = MDFLazyLoader(str(b))
    try:
        cfg = _template_of(la)
        return _verdicts(la, lb, cfg)
    finally:
        la.close()
        lb.close()


def _ecu_only_case(tmp_path, tag):
    """仅 ECU（无设备）的两次录制：组序对调。"""
    return _custom_case(
        tmp_path, tag,
        [
            ("G0", [("Press", "ECU_A", "", "bar")]),
            ("G1", [("Press", "ECU_B", "", "degC")]),
        ],
        [
            ("G0", [("Press", "ECU_B", "", "degC")]),
            ("G1", [("Press", "ECU_A", "", "bar")]),
        ],
    )


def test_mdf_portability_across_recordings(tmp_path):
    """MDF 侧：换录制文件套用模板，曲线要绑到同一条物理通道。"""
    cases = [
        ("same", dict(version="4.10", n=10, press_si=True),
                  dict(version="4.10", n=20, press_si=True)),
        ("group_order", dict(version="4.10", n=10, press_si=True),
                        dict(version="4.10", n=10, press_si=True,
                             dup_group_first=True)),
        ("v3_no_si", dict(version="3.30", n=10),
                     dict(version="3.30", n=10, dup_group_first=True)),
        ("v4_no_si", dict(version="4.10", n=10),
                     dict(version="4.10", n=10, dup_group_first=True)),
        ("fewer_channels", dict(version="4.10", n=10, press_si=True,
                                with_time_named_data=True),
                             dict(version="4.10", n=10, press_si=True)),
    ]
    verdicts = []
    for tag, kw_a, kw_b in cases:
        verdicts.extend(_mdf_case(tmp_path, tag, kw_a, kw_b))
    verdicts.extend(_ecu_only_case(tmp_path, "ecu_only"))

    counts, ratio = _summary(verdicts)
    wrong = [v for v in verdicts if v["verdict"] == "wrong"]
    assert not wrong, f"曲线绑到了另一个变量：{wrong}"
    # 「缺失」是目标录制确实没这条通道（不是绑定错），不计入分母
    assert ratio >= PORTABILITY_MIN, (
        f"正确绑定率 {ratio:.1%} < {PORTABILITY_MIN:.0%}："
        f"{counts}，明细 {verdicts}"
    )
    # 正常漂移（组序变化、通道数变化）不该改写单位 / 设备 / ECU
    assert counts["drift"] == 0, f"正常漂移出现了属性矛盾：{verdicts}"
    # 每条没绑上的曲线都必须能人工改绑：R8 候选里要给出同名通道（R5）
    for item in verdicts:
        if item["verdict"] == "lost":
            assert item["fixable"], (
                f"{item['name']} 没能绑定，且 R8 候选里没有可改绑的同名通道"
            )


def test_no_device_info_sibling_swap_degrades_instead_of_wrong_binding(tmp_path):
    """既无设备也无 ECU 时，同名兄弟换位置 → 降占位，绝不画错数据。

    通道号段随组内布局漂移，没有稳定键可依：唯一安全的行为是降占位，
    由 R8 映射弹窗让用户手工指定（R5）。
    """
    verdicts = _mdf_case(
        tmp_path, "no_si",
        dict(version="4.10", n=10),
        dict(version="4.10", n=10, dup_group_first=True),
    )
    wrong = [v for v in verdicts if v["verdict"] == "wrong"]
    assert not wrong, f"曲线绑到了另一个变量：{wrong}"
    lost = [v for v in verdicts if v["verdict"] == "lost"]
    assert lost, "同名兄弟换位置且无来源信息时必须降占位（fail-closed）"
    # 降占位必须可修复：R8 候选里给出同名通道供人工改绑
    assert all(v["fixable"] for v in lost), lost


def test_same_name_siblings_in_swapped_groups_never_cross_bind(tmp_path):
    """同名兄弟所在的两组内容不同且组序对调 -> 绝不能交叉绑定（评审 P1-1）。

    根因：``mdf_lazy_loader`` 的 ``_C{n}`` 分配排序键末位是**组号**，名字
    跟组序绑定而非跟物理内容绑定。两个内容不同��组交换位置后，
    ``Press_~1`` 在两次录制里指向**不同的物理通道**。

    D9 只比对裸名 / 单位 / 设备 / ECU：无来源信息时兄弟全部通过校验，
    L0 恒等命中直接短路 -> 不降占位、不弹 R8 -> 静默画错数据。

    修复：L0 命中时也用组指纹交叉校验（组指纹 = 组内裸名集合，与组序
    无关），指纹对不上就不认下这个 L0 命中，让它走 L1/L2。
    """
    verdicts = _custom_case(
        tmp_path, "sibling_swap",
        [
            ("G0", [("Press", "", "", "bar"), ("AuxA", "", "", "")]),
            ("G1", [("Press", "", "", "bar"), ("AuxB", "", "", "")]),
        ],
        [
            ("G0", [("Press", "", "", "bar"), ("AuxB", "", "", "")]),
            ("G1", [("Press", "", "", "bar"), ("AuxA", "", "", "")]),
        ],
    )
    wrong = [v for v in verdicts if v["verdict"] == "wrong"]
    assert not wrong, f"曲线绑到了另一个变量：{wrong}"
    lost = [v for v in verdicts if v["verdict"] == "lost"]
    assert lost, "同名兄弟换位置且组内容不同时必须降占位（fail-closed）"
    assert all(v["fixable"] for v in lost), lost


def test_conflict_group_added_at_front_does_not_cross_bind(tmp_path):
    """冲突组**在前面**新增 -> _C{n} 序号重排 -> 也不能交叉绑定。

    ``mdf_lazy_loader`` 的 ``_C{n}`` 分配排序键末位是组号，名字跟**组序**
    绑定。新增一组排在前面时，原 ``Press_~1``（AuxA 组）会变成
    ``Press_~1_C1``（AuxA 组），而新的 ``Press_~1`` 归属 AuxC 组 ——
    模板键漂移。

    组指纹（组内裸名集合）与组序无关，能识别这种漂移；L0 恒等命中时
    用组指纹交叉校验后，漂移的键降占位走 R8，而不是静默绑到别的通道。

    对照：新增在**末尾**时序号不重排、已有键不变，两种情况都不得张冠李戴。
    """
    verdicts = _custom_case(
        tmp_path, "prepend_group",
        [
            ("G0", [("Press", "", "", "bar"), ("AuxA", "", "", "")]),
            ("G1", [("Press", "", "", "bar"), ("AuxB", "", "", "")]),
        ],
        [
            ("G0", [("Press", "", "", "bar"), ("AuxC", "", "", "")]),
            ("G1", [("Press", "", "", "bar"), ("AuxA", "", "", "")]),
            ("G2", [("Press", "", "", "bar"), ("AuxB", "", "", "")]),
        ],
    )
    wrong = [v for v in verdicts if v["verdict"] == "wrong"]
    assert not wrong, f"曲线绑到了另一个变量：{wrong}"
    lost = [v for v in verdicts if v["verdict"] == "lost"]
    assert lost, "序号重排导致键漂移时必须降占位（fail-closed）"
    assert all(v["fixable"] for v in lost), lost


def test_same_name_unit_drift_is_bound_but_visible(tmp_path):
    """同名同 ECU 但单位变了：按「唯一即信」照画，但属性漂移必须可查。

    这是产品已拍板的排除项（唯一即信）：D9 检出单位矛盾后，L2 的唯一
    候选仍照画。本用例把这个行为钉死，避免以后被悄悄改掉。
    """
    verdicts = _custom_case(
        tmp_path, "unit_drift",
        [("G0", [("Press", "ECU_A", "Dev1", "bar")])],
        [("G0", [("Press", "ECU_A", "Dev1", "degC")])],
    )
    wrong = [v for v in verdicts if v["verdict"] == "wrong"]
    assert not wrong, f"曲线绑到了另一个变量：{wrong}"
    drift = [v for v in verdicts if v["verdict"] == "drift"]
    assert drift, "同名但单位变了，必须被统计成 drift（属性漂移）"
    assert not [v for v in verdicts if v["verdict"] == "lost"], verdicts


def test_blf_portability_survives_bucket_order_drift(tmp_path):
    """BLF 侧：桶序漂移（注入低 ID 未匹配帧）后，曲线仍绑到同一条通道。"""
    from src.data.blf_loader import BLFLazyLoader

    blf_a, dbc = write_blf_pair(tmp_path, n=20, buses=(0, 1), basename="syn_a")
    msgs = make_blf_messages(T0, n=20, buses=(0, 1))
    for bus in (0, 1):
        msgs.append({
            "timestamp": T0 - 1.0, "channel": bus,
            "can_id": 0x010, "data": bytes(8),
        })
    msgs.sort(key=lambda r: r["timestamp"])
    blf_b = write_blf(tmp_path / "syn_b.blf", msgs)
    la = BLFLazyLoader(str(blf_a), db_paths=[str(dbc)])
    lb = BLFLazyLoader(str(blf_b), db_paths=[str(dbc)])
    try:
        cfg = _template_of(la)
        verdicts = _verdicts(la, lb, cfg)
        counts, ratio = _summary(verdicts)
        wrong = [v for v in verdicts if v["verdict"] == "wrong"]
        assert not wrong, f"曲线绑到了另一个变量：{wrong}"
        assert ratio >= PORTABILITY_MIN, f"{counts}，明细 {verdicts}"
        assert counts["drift"] == 0, f"桶序漂移不该改写属性：{verdicts}"
    finally:
        la.close()
        lb.close()


def test_blf_bus_renumber_fails_closed_instead_of_wrong_binding(tmp_path):
    """BLF 换总线号：唯一同名信号照画（唯一即信），多候选的一律降占位。

    换总线 = 换了物理接线，严格说属性漂移；但产品已拍板「唯一即信」，
    所以同名唯一命中照画，判为 drift 而非张冠李戴；没有唯一候选的
    （旧名带 _C{n} 后缀那批）必须降占位，绝不画到别的总线上去。
    """
    from src.data.blf_loader import BLFLazyLoader

    blf_a, dbc = write_blf_pair(tmp_path, n=20, buses=(0, 1), basename="syn_a")
    msgs = make_blf_messages(T0, n=20, buses=(1, 2))
    blf_b = write_blf(tmp_path / "syn_b.blf", msgs)
    la = BLFLazyLoader(str(blf_a), db_paths=[str(dbc)])
    lb = BLFLazyLoader(str(blf_b), db_paths=[str(dbc)])
    try:
        cfg = _template_of(la)
        verdicts = _verdicts(la, lb, cfg)
        wrong = [v for v in verdicts if v["verdict"] == "wrong"]
        assert not wrong, f"曲线绑到了另一个变量：{wrong}"
        lost = [v for v in verdicts if v["verdict"] == "lost"]
        assert lost, "总线号全改后，多候选的那批必须降占位（fail-closed）"
        assert all(v["fixable"] for v in lost), lost
    finally:
        la.close()
        lb.close()
