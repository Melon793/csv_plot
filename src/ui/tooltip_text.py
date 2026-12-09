"""变量名悬停提示文案（多处共用，避免格式漂移）"""

from __future__ import annotations

import html

from src.ui import theme
from src.ui.identity_labels import bare_name, identity_line

# loader 在缺单位时写 "-"，历史/异常数据可能留下空串，两者都按"无单位"处理
NO_UNIT = ("", "-")

UNIT_PX = 11  # 单位是副信息：比名称小一档，视觉上退到第二层


def identity_tooltip(
    loader,
    name: str,
    unit: str = "",
    index: dict | None = None,
    name_index: dict | None = None,
) -> str:
    """紧凑悬停提示：裸名（单位）+ 来源短行，不含采样率 / 点数 / 内部名。

    单位紧贴名称，保证第一眼看到「变量名 + 单位」；来源行只给
    ``ecu · device · group`` 的值（不带字段标签）。采样率与点数对判断
    变量来源帮助有限，且会显著加宽提示，故不再展示。

    ``name_index`` 是 ``load_original_name_index(loader)`` 的快照：loader
    关闭后 ``bare_name`` 只能靠正则兜底，而正则剥不动新形态。
    """
    text = f"<b>{html.escape(bare_name(name, loader, index=name_index))}</b>"
    u = str(unit or "").strip()
    if u and u not in NO_UNIT:
        text += (
            f" <span style='{theme.muted_text(UNIT_PX)}'>"
            f"({html.escape(u)})</span>"
        )
    line = identity_line(loader, name, index)
    if line:
        text += (
            f"<br><span style='{theme.muted_text(UNIT_PX)}'>"
            f"{html.escape(line)}</span>"
        )
    return f"<qt>{text}</qt>"


def var_tooltip(name, unit=None) -> str:
    """构造变量名悬停提示（名称加粗为第一层，单位为次级灰字）。

    显式 `<qt>` 富文本 + 转义：变量名里的成对尖括号会被 QToolTip 当标签吃掉，
    `&` 也可能被实体化，转义后必须包 `<qt>` 才能保证按富文本还原原文。
    """
    text = f"<b>{html.escape(str(name))}</b>"
    u = (unit or "").strip()
    if u and u not in NO_UNIT:
        text += (
            f"<br><span style='{theme.muted_text(UNIT_PX)}'>"
            f"单位: {html.escape(u)}</span>"
        )
    return f"<qt>{text}</qt>"