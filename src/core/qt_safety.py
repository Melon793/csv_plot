"""Qt C++ 对象存活判定与安全回调装饰器（R-15 自 src/core/config.py 拆出）

- widget_alive: 延迟回调摸控件前的 Qt C++ 对象存活判定
- safe_callback: C++ 对象已销毁时的异常保护装饰器
- safe_qt_op: 安全执行 Qt 对象操作，忽略 C++ 对象已销毁的异常

注意：本模块的 logger 名为 ``src.core.qt_safety``（拆分前是 ``src.core.config``）。
本模块不得 import src.core.config，也不导入任何兄弟子模块。
"""

from __future__ import annotations

from functools import wraps

from shiboken6 import isValid as _shiboken_is_valid

from src.core.logger import get_logger

logger = get_logger(__name__)

def widget_alive(widget) -> bool:
    """Qt C++ 对象是否还在——延迟回调摸控件前的必要前置判断。

    ``QTimer.singleShot`` 持有的是普通 Python 方法/lambda，窗口或 tab 销毁不会
    取消它；届时残留的控件只剩 Python 包装器，按属性名取值照常（命中的是
    ``__dict__``），直到真调到 ``isVisible()`` / ``geometry()`` 才抛
    ``RuntimeError: Internal C++ object already deleted``。所以 ``not widget``
    和 ``hasattr(...)`` 这类弱守卫挡不住，必须先问一句。

    ``isValid`` 对非 Qt 对象（component 测试里的普通 Python 替身）返回 True，
    替身因此不会被误杀；但它对 ``None`` 同样返回 True，判空必须由前置的
    ``widget is not None`` 兜住。
    """
    return widget is not None and _shiboken_is_valid(widget)


def safe_callback(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except RuntimeError as e:
            err_msg = str(e).lower()
            if "deleted" in err_msg or "wrapped" in err_msg or "c++ object" in err_msg:
                logger.debug(
                    "safe_callback: C++ 对象已销毁 in %s", func.__name__
                )
                return None
            raise
        except Exception:
            logger.exception("safe_callback suppressed exception in %s", func.__name__)
            return None

    return wrapper


def safe_qt_op(func, *args, **kwargs):
    """安全执行 Qt 对象操作，忽略 C++ 对象已销毁的异常

    用于保护对 PySide6/pyqtgraph 对象的属性访问和方法调用，
    这些对象可能因 C++ 侧提前销毁而抛出 RuntimeError 或 AttributeError。

    Args:
        func: 要执行的可调用对象（方法引用、lambda 等）
        *args, **kwargs: 传给 func 的参数

    Returns:
        func 的返回值；异常时返回 None

    Example::

        safe_qt_op(item.setVisible, False)
        safe_qt_op(scene.removeItem, item)
        safe_qt_op(lambda: item.setText(""))
    """
    try:
        return func(*args, **kwargs)
    except RuntimeError as e:
        err_msg = str(e).lower()
        if "deleted" in err_msg or "c++ object" in err_msg:
            logger.debug(
                "safe_qt_op: C++ 对象已销毁 → %s",
                getattr(func, "__name__", repr(func)),
            )
            return None
        # 非 deletion 的 RuntimeError 仍向上传播
        raise
    except AttributeError as e:
        # 保留 AttributeError 捕获，但记录调用名以便排查拼写错误
        logger.debug(
            "safe_qt_op 捕获 AttributeError: %s → %s",
            getattr(func, "__name__", repr(func)), e,
            exc_info=True,
        )
        return None
