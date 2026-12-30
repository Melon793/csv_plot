"""CurveStyle 值对象与字段分组契约单元测试（R-3）。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.core.data_types import (
    CurveInfo,
    CurveStyle,
    DRAW_MODE_AUTO,
    DRAW_MODE_SOURCE_AUTO,
    DRAW_MODE_SOURCE_USER,
    DRAW_MODE_STEP_POST,
    InvalidCurveRef,
    LINE_PRESET_AUTO,
    LINE_PRESET_BOLD,
    LINE_PRESET_DASH,
    SYMBOL_POLICY_AUTO,
    SYMBOL_POLICY_ON,
)


def _sample_ci(**overrides) -> CurveInfo:
    defaults = dict(
        var_name="sig",
        curve=None,
        x_data=np.array([0.0, 1.0]),
        y_data=np.array([1.0, 2.0]),
        color="#112233",
        visible=False,
        draw_mode=DRAW_MODE_STEP_POST,
        symbol_policy=SYMBOL_POLICY_ON,
        draw_mode_source=DRAW_MODE_SOURCE_USER,
        line_preset=LINE_PRESET_DASH,
        display_name="别名",
        factor=2.0,
        offset=-3.0,
    )
    defaults.update(overrides)
    return CurveInfo(**defaults)


def test_field_groups_are_disjoint_for_undo_commands():
    """撤销样式命令、显隐与显示命令的字段集合必须互不重叠。"""
    style_set = set(CurveStyle.STYLE_FIELDS)
    display_set = set(CurveStyle.DISPLAY_FIELDS)
    assert style_set.isdisjoint(display_set)
    assert "visible" not in style_set
    assert "visible" not in display_set
    assert "draw_mode" not in CurveStyle.INVALID_REF_FIELDS
    assert "draw_mode_source" not in CurveStyle.INVALID_REF_FIELDS
    assert set(CurveStyle.ALL_FIELDS) == style_set | display_set | {"visible"}


def test_from_curve_info_and_apply_to_subset():
    ci = _sample_ci()
    style = CurveStyle.from_curve_info(ci)
    assert style.color == "#112233"
    assert style.visible is False
    assert style.draw_mode == DRAW_MODE_STEP_POST
    assert style.draw_mode_source == DRAW_MODE_SOURCE_USER
    assert style.symbol_policy == SYMBOL_POLICY_ON
    assert style.line_preset == LINE_PRESET_DASH
    assert style.display_name == "别名"
    assert style.factor == 2.0 and style.offset == -3.0

    target = SimpleNamespace(
        color="blue",
        visible=True,
        draw_mode=DRAW_MODE_AUTO,
        symbol_policy=SYMBOL_POLICY_AUTO,
        draw_mode_source=DRAW_MODE_SOURCE_AUTO,
        line_preset=LINE_PRESET_AUTO,
        display_name="保留我",
        factor=9.0,
        offset=9.0,
    )
    style.apply_to(target, fields=CurveStyle.STYLE_FIELDS)
    assert target.color == "#112233"
    assert target.draw_mode == DRAW_MODE_STEP_POST
    assert target.line_preset == LINE_PRESET_DASH
    # 未指定字段不得被覆盖
    assert target.visible is True
    assert target.display_name == "保留我"
    assert target.factor == 9.0 and target.offset == 9.0


def test_reload_dict_roundtrip_auto_and_user():
    auto_ci = _sample_ci(
        draw_mode=DRAW_MODE_STEP_POST,
        draw_mode_source=DRAW_MODE_SOURCE_AUTO,
        line_preset=LINE_PRESET_AUTO,
    )
    auto_dict = CurveStyle.from_curve_info(auto_ci).to_reload_dict()
    assert auto_dict["draw_mode"] is None
    assert auto_dict["line_preset"] is None
    restored_auto = CurveStyle.from_reload_dict(auto_dict)
    assert restored_auto.draw_mode == DRAW_MODE_AUTO
    assert restored_auto.draw_mode_source == DRAW_MODE_SOURCE_AUTO
    assert restored_auto.line_preset == LINE_PRESET_AUTO

    user_ci = _sample_ci(
        draw_mode=DRAW_MODE_STEP_POST,
        draw_mode_source=DRAW_MODE_SOURCE_USER,
        line_preset=LINE_PRESET_BOLD,
    )
    user_dict = CurveStyle.from_curve_info(user_ci).to_reload_dict()
    assert user_dict["draw_mode"] == DRAW_MODE_STEP_POST
    assert user_dict["line_preset"] == LINE_PRESET_BOLD
    restored_user = CurveStyle.from_reload_dict(user_dict)
    assert restored_user.draw_mode == DRAW_MODE_STEP_POST
    assert restored_user.draw_mode_source == DRAW_MODE_SOURCE_USER
    assert restored_user.line_preset == LINE_PRESET_BOLD


def test_invalid_ref_conversion_excludes_draw_mode():
    style = CurveStyle.from_curve_info(_sample_ci(color=""))
    ref = style.to_invalid_ref("sig")
    assert isinstance(ref, InvalidCurveRef)
    assert ref.color == "gray"
    assert ref.visible_preference is False
    assert ref.display_name == "别名"
    assert ref.factor == 2.0 and ref.offset == -3.0
    assert ref.symbol_policy == SYMBOL_POLICY_ON
    assert ref.line_preset == LINE_PRESET_DASH

    revived = CurveStyle.from_invalid_ref(ref)
    assert revived.draw_mode == DRAW_MODE_AUTO
    assert revived.draw_mode_source == DRAW_MODE_SOURCE_AUTO
    assert revived.visible is False
    assert revived.display_name == "别名"
    assert revived.line_preset == LINE_PRESET_DASH
