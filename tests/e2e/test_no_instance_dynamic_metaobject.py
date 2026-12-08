"""护栏：应用自己的 widget 不得持有「实例级动态 metaobject」。

背景（2026-12-08 排查，完整报告见 ``tmp/2026-12-08/analysis_segfault.md``）：
PySide6 在「信号连到绑定方法」时，会把这个槽**动态注册到接收者实例**上，
并在实例 ``__dict__`` 里留一个 ``__METAOBJECT__`` 胶囊。该胶囊的析构函数
是 ``PySide::destroyMetaObject`` —— 实测在 macOS 上会**无限递归爆栈**
（原生栈：``destroyMetaObject`` ← ``capsule_dealloc`` ← ``gc_collect_main``
← ``gc_collect_main``，崩在一条要压栈的 ``bl`` 上）。

为什么不能靠「测试全绿」验收：
    给接收方法加 ``@Slot(...)`` 之后，PySide6 就能在**类**元对象里找到这个槽，
    不再往实例上动态注册 ⇒ 实例上不再有胶囊，这条崩溃路径才真的消失。
    但 **``@Slot`` 的签名写错时 PySide6 不会报错**，它只是静默退回「动态注册」，
    胶囊照旧 —— 于是「用例全绿」完全不能证明修好了（实测：``@Slot(object)``
    连 ``Signal(str)``、``@Slot()`` 连带参信号，两种都静默失效）。
    这条护栏直接断言「实例上没有那个胶囊」，把静默失效变成可见失败。

用例结构：
    1. ``test_detector_recognizes_a_known_dynamic_metaobject_holder``
       —— 探测器自身的金丝雀：合成一个**必然**带胶囊的对象，探测器必须认出来。
          PySide6 万一改了内部标记，本用例会红（而不是让护栏静默假绿）。
    2. ``test_app_widgets_carry_no_instance_dynamic_metaobject``
       —— 真正的验收闸门：应用自己的 QObject 子类实例一律不许带胶囊。
          当前**预期失败**（``xfail(strict=True)``）：修复落地后它会 XPASS，
          strict 模式把 XPASS 记成失败，逼着把标记摘掉、让闸门转为常绿。

扫描范围说明：按**类**过滤（只看 ``src.*`` 里的 QObject 子类），
所以测试自己造的探针对象、以及用例里临时造的替身都不会误报。
"""

from __future__ import annotations

import gc
import sys

import pytest

from PySide6.QtCore import QFileSystemWatcher, QObject

#: PySide6 内部标记：实例级动态 metaobject 的胶囊就放在实例 ``__dict__`` 里。
#: 出处：pyside-setup ``sources/pyside6/libpyside/signalmanager.cpp``
#: 的 ``metaObjectAttr()``（``Shiboken::String::createStaticString("__METAOBJECT__")``）。
CAPSULE_KEY = "__METAOBJECT__"


def carries_instance_metaobject(obj) -> bool:
    """该对象是否持有实例级动态 metaobject 胶囊。

    只看实例自己的 ``__dict__``：类型级的动态 metaobject 是另一回事
    （走 ``TypeUserData``），不会进实例字典。
    """
    try:
        instance_dict = getattr(obj, "__dict__", None)
    except Exception:  # noqa: BLE001 —— 代理对象可能抛
        return False
    return type(instance_dict) is dict and CAPSULE_KEY in instance_dict


def app_qobject_classes() -> tuple[type, ...]:
    """应用自己定义的全部 QObject 子类（按模块名 ``src.*`` 归集）。

    动态收集而不是写死名单：新增 widget 若又开始挂实例级动态 metaobject，
    这条护栏要能当场发现，而不是等名单更新。

    只收 ``__module__`` 以 ``src.`` 开头的类：``src.*`` 里到处是
    ``from PySide6.QtCore import QObject`` 这种再导出，不按定义处过滤的话
    裸 ``QObject`` 会被收进来，于是**任何** QObject 实例都算命中
    （连用例自己造的探针都会误报）。
    """
    classes: set[type] = set()
    for module in list(sys.modules.values()):
        if module is None:
            continue
        if not getattr(module, "__name__", "").startswith("src."):
            continue
        for obj in list(vars(module).values()):
            if (
                isinstance(obj, type)
                and issubclass(obj, QObject)
                and obj.__module__.startswith("src.")
            ):
                classes.add(obj)
    return tuple(sorted(classes, key=lambda c: f"{c.__module__}.{c.__qualname__}"))


def live_offenders(classes: tuple[type, ...]) -> dict[str, int]:
    """当前存活、且持有实例级动态 metaobject 胶囊的应用类实例（按类名计）。"""
    offenders: dict[str, int] = {}
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, classes):
                continue
            if carries_instance_metaobject(obj):
                key = f"{type(obj).__module__}.{type(obj).__qualname__}"
                offenders[key] = offenders.get(key, 0) + 1
        except Exception:  # noqa: BLE001
            continue
    return offenders


# ---------------------------------------------------------------------------
# 1. 探测器金丝雀
# ---------------------------------------------------------------------------


def test_detector_recognizes_a_known_dynamic_metaobject_holder(qapp):
    """探测器必须认得出「已知会带胶囊」的对象。

    这是护栏自身的自检：若 PySide6 改了内部标记（本用例会红），
    护栏必须同步更新，绝不能退化成「永远 0 个 offender」的假绿。
    """
    from PySide6.QtCore import QTimer

    class _Probe(QObject):
        def on_timeout(self, *_args):
            pass

    probe = _Probe()
    timer = QTimer()
    timer.timeout.connect(probe.on_timeout)  # 绑定方法 → 动态注册 → 实例级胶囊
    try:
        assert carries_instance_metaobject(probe), (
            "探测器失效：PySide6 不再往实例 __dict__ 写 __METAOBJECT__ 胶囊。"
            "本护栏会静默假绿 —— 请同步更新 CAPSULE_KEY 与判定逻辑。"
        )
    finally:
        timer.stop()
        timer.deleteLater()
        probe.deleteLater()


# ---------------------------------------------------------------------------
# 2. 验收闸门
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "已知缺陷（2026-12-08）：PySide6 对「信号 → 绑定方法」会给接收者实例挂"
        "实例级动态 metaobject，回收时 destroyMetaObject 爆栈。"
        "修法是给 68 处被连接的绑定方法补 @Slot(...)，"
        "补完后本用例会 XPASS（strict 模式记为失败，需摘掉 xfail 标记）。"
    ),
)
def test_app_widgets_carry_no_instance_dynamic_metaobject(main_window):
    """应用自己的 widget 实例一律不许持有实例级动态 metaobject 胶囊。

    ``main_window`` 是真实 MainWindow：它会把页签、变量表、模板管理、
    CAN 抽屉等一整套子 widget 都拉起来，胶囊持有者全在其列。
    """
    classes = app_qobject_classes()
    assert classes, "前提不成立：没收集到任何应用 QObject 子类，用例是空过"

    offenders = live_offenders(classes)
    assert not offenders, (
        f"应用 widget 仍持有实例级动态 metaobject 胶囊（{sum(offenders.values())} 个实例）：\n"
        + "\n".join(f"    {name} × {count}" for name, count in sorted(offenders.items()))
        + "\n修法：给对应类里「被当作绑定槽连接」的方法补 @Slot(...)；"
        "注意 @Slot 签名写错是静默失效，补完请回跑本用例确认 offender 清零。"
    )
