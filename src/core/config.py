"""全局配置常量和工具函数

包含项目共用的配置常量、安全回调装饰器和数值安全检测函数：
- widget_alive: 延迟回调摸控件前的 Qt C++ 对象存活判定
- safe_callback: C++ 对象已销毁时的异常保护装饰器
- safe_qt_op: 安全执行 Qt 对象操作，忽略 C++ 对象已销毁的异常
- _evaluate_float32_safety: float32 安全表示范围检测
- 绘图/布局/加载相关的全局常量
"""

from __future__ import annotations
import sys
import os
from typing import Any
import logging
from functools import wraps

from shiboken6 import isValid as _shiboken_is_valid

from src.core.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SHOW_X_AXIS_LABEL = False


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

DEFAULT_PADDING_VAL_X = 0.05  # 默认x轴padding，单位为plot宽度
DEFAULT_PADDING_VAL_Y = 0.1  # 默认y轴padding，单位为plot高度
FILE_SIZE_LIMIT_BACKGROUND_LOADING = (
    2  # 2MB：区分平均值文件(<100点)和连续测量文件(~10000点)
)
RATIO_RESET_PLOTS = 0.3  # 重置plot比例，超过此比例时，重置plot
INVALID_CURVE_COLOR = "gray"  # 失效占位默认色（模板来源占位固定灰色，§8.3/§12.2：不取 _assign_curve_color，避免同一模板多次应用占位色随索引漂移）
# 默认曲线色板（按分配顺序）。首色 #1658DB（钴蓝，色相 ~220°；2026-11-21
# 实测：白底对比 6.08:1，绿色盲下与深紫距离 34.8、正常与天蓝距离 63.6，
# 紫感低于候选 #425CE0 且保住全部色盲收益；评估脚本见
# tmp/2026-11-21/blue_candidates_scan.py）。其余色以
# Okabe–Ito 色盲安全集为基础，替换了白底对比不足的颜色，第 9–12 色为扩展位；
# gray 保留给失效占位，不进入循环。超过 12 条曲线时颜色会重复，需要额外编码
# 时再引入线型/标记。2026-11-22 顺序调整：天蓝提前到第 4、橙第 5、粉紫退到
# 第 6——粉紫白底对比仅 3.06:1，细线+抗锯齿下被冲淡成浅红，与第 2 色红混淆
# （现场截图反馈）；天蓝与红正常 ΔE=112.9（粉紫仅 62.7），前 4 色红绿色盲
# 最小距离 17.9→40.8。评估脚本见 tmp/2026-11-22/palette_order_eval.py。
DEFAULT_CURVE_COLORS = (
    "#1658DB",  # 钴蓝
    "#D62728",  # 红
    "#009E73",  # 青绿
    "#56B4E9",  # 天蓝
    "#E69F00",  # 橙
    "#CC79A7",  # 粉紫
    "#6A3D9A",  # 深紫
    "#8C564B",  # 棕
    "#999933",  # 橄榄
    "#882255",  # 酒红
    "#006D77",  # 深青
    "#8B1A1A",  # 深红
)
DEFAULT_CURVE_COLOR = DEFAULT_CURVE_COLORS[0]
FROZEN_VIEW_WIDTH_DEFAULT = 180  # 冻结视图宽度，默认值为180px
XRANGE_THRESHOLD_FOR_SYMBOLS = 100.0  # 可见点数阈值：估算可见点数（x轴宽度×采样密度）小于此值显示symbols（细线+symbol），否则粗线无symbol
BLINK_PULSE = 200
FACTOR_SCROLL_ZOOM = 0.3
TRACKPAD_ZOOM_UNITS_PER_2X = 200.0
TRACKPAD_ZOOM_MAX_RATE = 3.5
# Shift+横滑刷选独立标定，避免影响普通双指横滑平移。
TRACKPAD_SCAN_UNITS_PER_SCREEN = 2000.0
TRACKPAD_PAN_UNITS_PER_SCREEN = 400.0
TRACKPAD_PAN_MAX_RATE = 3.0
# 触摸板横滑按“内容跟随手指”取反；正 dx 会让曲线向右移动。
TRACKPAD_PAN_DIRECTION = -1.0
SCROLL_APPLY_INTERVAL_MS = 16
SCROLL_APPLY_DT_MAX_MS = 50
TRACKPAD_MODE_IDLE_MS = 250
WHEEL_NOTCH_UNIT = 120
CTRL_NOTCH_ZOOM_FACTOR = 1.12
MIN_INDEX_LENGTH = 3  # 每个plot，至少显示MIN_INDEX_LENGTH个点
DEFAULT_LINE_WIDTH = 2  # 默认线宽
THICK_LINE_WIDTH = 2  # 粗线宽
THIN_LINE_WIDTH = 1  # 细线宽
# 曲线选中联动（选择集 → 加粗投影）：选中且可见的曲线临时加粗并提 Z，
# 取消选中恢复原值。加粗走 _apply_curve_style 的 pen 缓存 key（_hl 维度），
# 缩放/滚动热路径重刷不会丢高亮。
HIGHLIGHT_LINE_WIDTH = 4        # 选中粗线态 2→4
HIGHLIGHT_THIN_LINE_WIDTH = 3   # 选中 symbol 态 1→3
# 样式预设钉住态基础宽度（不随 symbol 态 1↔2 切换；选中高亮统一 +2）
BOLD_PRESET_LINE_WIDTH = 4      # 粗实线预设（3 与默认粗 2 差仅 1px，真机验证不足）
DASH_DOT_PRESET_LINE_WIDTH = 2  # 虚线/点线预设（2 也是 dot 低 DPI 可见性护栏）
PRESET_CURVE_Z = 5              # 钉住预设曲线提 Z：确定压过默认曲线(0)，选中(10)仍最高
HIGHLIGHT_CURVE_Z = 10          # 选中曲线临时 z（曲线0 < 10 < vline100）
CURVE_HIT_TOLERANCE_PX = 8      # plot 点击命中容差（逻辑像素，Qt 已归一 DPI）
# 曲线长按搬运：按住左键不动达到该时长后抬起副框（命中曲线才算），
# 与 ViewBox 左键平移并行——press 不拦截、不跑命中检测，只在计时器到期
# 且位移未过 startDragDistance 时才做一次 hit_test_curve。
CURVE_LIFT_LONG_PRESS_MS = 300
UI_DEBOUNCE_DELAY_MS = 50  # UI事件防抖延迟时间

# ---------------------------------------------------------------------------
# MF4 超大数据异步添加管线（Phase 2 / P0-2）预算与文案常量
# 决策记录见 tmp/2026-12-22/phase2-plan-revised.md（v2.1）：常量集中于此便于
# 测试断言与统一调整；入口按模块运行时读取（monkeypatch 可验证回退/预算）。
# ---------------------------------------------------------------------------
PLOT_ADD_ASYNC_ENABLED = True          # 紧急回退开关：False 时两入口完整走同步路径
MAX_PENDING_ADD_JOBS = 16              # coordinator 全局 pending 请求上限（本窗口内）
MAX_PENDING_ADD_ITEMS = 64             # 解析去重后的 pending 变量项上限（全局）
MAX_BATCH_PREPARED_BYTES = 256 * 1024 * 1024  # 批量 payload 估算上限（超限顺序分块）
RESULT_QUEUE_DEPTH = 1                 # pull/ack：最多 1 个已发结果待 UI 处理
SHUTDOWN_WARN_AFTER_S = 3.0            # 关闭等待首次告警阈值（秒）
SHUTDOWN_SECOND_WARN_AFTER_S = 10.0    # 关闭等待二次告警阈值（秒）
# 以下为界面文案（已拍板：状态栏持久 pending 数量 + 可选摘要；搜索候选「读取中…」后缀）
PLOT_ADD_PENDING_STATUS_TEXT = "正在读取 {count} 个变量…"
PLOT_ADD_PENDING_STATUS_LABEL_TEXT = "正在读取 {count} 个变量…（{label}）"
PLOT_ADD_SEARCH_PENDING_SUFFIX = " (读取中…)"
PLOT_ADD_BUSY_MESSAGE = "正在读取的变量较多，请稍后再试"
PLOT_ADD_WORKER_UNAVAILABLE_MESSAGE = "读取线程未能启动，本次添加未执行，请稍后重试"
# VALUE_CACHE_MAX_BYTES 本期未启用（保持 value_cache 128 条结构不变，Phase 2 后候选）
# ---- Y 轴左边缘宽度自适应（列级实测 + 量化/死区，见 tmp/2026-12-02 方案 v2）----
Y_AXIS_WIDTH_MIN_PX = 48        # 基础宽度：吸收实测 4~9% 视图的 48 档（"0.0001" 类）
Y_AXIS_WIDTH_MAX_PX = 160       # 绝对上限：极端数值下优先保绘图区
Y_AXIS_WIDTH_MAX_RATIO = 0.35   # 占列宽比例上限（4 列布局仍留 65% 绘图区）
Y_AXIS_WIDTH_QUANTUM = 8        # 宽度吸附网格（≈一个数字位，实测 8px）
Y_AXIS_WIDTH_SHRINK_DEADBAND = 16  # 收缩死区（≈两个数字位），抑制缩放往返振荡
Y_AXIS_WIDTH_PAD_PX = 2         # 防贴边余量（boundingRect 近似误差）
Y_AXIS_WIDTH_SETTLE_MS = 400    # 静默落地：位移不与手势同帧
# 枚举通道自动阶梯显示总开关：True 时 MDF/BLF 的枚举通道（is_enum）在
# 绘图时自动用 step-post 连线（枚举码值离散、无中间态，线性插值会画出
# 物理上不存在的过渡值）；False 完全回到直线默认。只影响通道类数据源
# （loader 有 get_metadata），CSV/Excel 永不判定
DRAW_MODE_ENUM_AS_STEP = True
# 变量信息窗口（变量列表右键"变量信息"）
VAR_INFO_MAX_TABS = 50  # 单次提交的最大标签页数，超出截断并提示
VAR_INFO_ENUM_DISPLAY_LIMIT = 200  # 枚举文本表在信息页最多展示条目数
VAR_INFO_STATS_CACHE_MAX = 512  # 统计缓存上限（单条约150字节，共约77KB）
# 变量区细边栏（D1）：折叠态左栏收成的竖条宽度，» 按钮＋竖排「变量」常驻，
# 整条都是展开热区。折叠态 left_widget.setMinimumWidth 也用它 —— 内容页
# minimumSizeHint（实测 222）会钳制 splitter.setSizes，显式最小宽才能落到 28
VAR_PANE_RAIL_WIDTH = 28
# 信息页「属性」列的最小宽度：该列可手动拖动（Interactive），下限用于
# 防止用户拖到几乎为零后标签全部被省略号截断、又找不到拖回来的把手。
# 注意它实际传给 QHeaderView.setMinimumSectionSize()，约束的是**所有列**
# 而非只有第 0 列。默认自动定宽实测为 130 px（按最长属性名算出），
# 所以这个值只在用户主动往窄拖时生效；调到 60 是为了给长文件路径多腾
# 出「值」列空间
VAR_INFO_COL0_MIN_WIDTH = 60
# 信息页数据行行高。PySide6 6.11 的 QTreeView 没有 setRowHeight（Qt5 的
# 公开槽，Qt6 已移除），只能由委托 sizeHint 给高度；又因视图开着
# uniformRowHeights，全表必然同值，逐行给不同高度会被拉平成最大值。
# 下限受复制按钮约束：按钮垂直居中，且绘制不裁剪到单元格 —— 行高小于
# 按钮边长时图标会溢出骑到相邻行上（实测 40 px 按钮配 18 px 行高，上下
# 共溢出 22 px、横跨约 3 行），比被裁掉更糟：会遮挡别的内容。注意这个
# 约束是“行高→按钮”方向的，改大按钮不会把行高顶高；上限受一屏行数约束：
# 行高越大越早出现垂直滚动条，而滚动条会从「值」列吃掉 18 px（实测
# 540 → 522）。macOS 系统默认实测 18 px（offscreen 为 17）；设 0 沿用默认
VAR_INFO_ROW_HEIGHT = 28
# 信息页「值」列右端的悬停复制按钮：图标边长与内边距。边长 16 px 是
# 点击热区可用的下限（再小就用不顺手），margin 同时用于把文本区与图标
# 隔开，避免长文件路径的末尾字符贴着图标
VAR_INFO_COPY_BTN_SIZE = 16
VAR_INFO_COPY_BTN_MARGIN = 4
# 状态栏上翻抽屉（P0-2）：宽度上限。实测（cocoa 真机，默认字体）600 px 下值列
# 净宽 441 px，约等于 63 个拉丁字符 —— 够放常见工程路径，更长的绝对路径按尾部
# 省略（开头目录保留），完整值走行尾「复制」与 tooltip。再窄则路径中段都读不到。
# 上限只吃宽度不吃高度（值列单行、路径行靠视口滚动），所以放宽不动"矮窗口不弹"
# 那一档；代价是这扇抽屉是盖在绘图区上方的 Popup，宽度就是遮挡宽度
STATUS_DRAWER_WIDTH = 600
# x 轴抽屉的专用宽度上限（文件抽屉沿用上面的 600）：这扇抽屉的内容比文件抽屉
# 窄得多，共用 600 会在右侧白留一大块空。440 是扫出来的 —— 最紧的一行是页脚
# （提示文字 + 恢复默认 + 应用），实测 440 下 Fusion 余 21 px、cocoa 余 50 px；
# 再往下收到 420，Fusion 的页脚只剩 1 px（222/221），等于没留。
# 换原生 QPushButton 后档位行必须单独占一行也是这条链的一环：Fusion 给 push
# button ~80 px 最小宽，四枚 375 px 挤在频率框右侧会把自然宽顶到 600。
STATUS_DRAWER_WIDTH_AXIS = 440
# 抽屉与状态栏、窗口上沿之间的距离：与状态栏两端留白同一口径，让抽屉边缘
# 不与窗口圆角重叠
STATUS_DRAWER_EDGE_MARGIN = 8
# 抽屉可用高度的下限：状态栏以上放不到这个高度就不弹（弹出来只能看到一两行、
# 剩下的全靠滚动，不如不弹），改由调用方给一句可执行的提示。实测内容高：文件
# 信息抽屉 7 行 = offscreen/Fusion 170 px、cocoa 真机 160 px；x 轴基准抽屉 5 行
# （档位单独成行后）= Fusion 212 px、cocoa 206 px；xlock-only 加锁状态行
# +41px（行 28+hairline 1+spacing 12）→ Fusion ~253 / cocoa ~247（真机实测 256）。
# 140 是"再矮就没法看"的位置，
# 比两扇抽屉的自然高度都低一档
STATUS_DRAWER_MIN_HEIGHT = 140
# x 轴时间基准的系数范围（状态栏中段抽屉与顶部「时间修正」对话框**共用**）：
# 1e-6 s/样本 = 最高 1 MHz 采样率，1e6 s/样本 = 最低 1 µHz。
# 必须同源：两处各写一份下限时，抽屉能设到 1e-6，而对话框的 spinbox 会把
# 这个值夹回自己的下限（实测 0.0001），用户只是点开看一眼，点「确定」就把
# 基准改坏了 —— 范围不一致的代价不是"少个档位"，而是静默串改。
X_AXIS_FACTOR_MIN = 1e-6
X_AXIS_FACTOR_MAX = 1e6
# 采样率预设档位（Hz 与按钮文字）：现场试基准最常按这几个量级跳，
# 10 的幂次手打也容易错一位，所以给按钮而不是只留输入框。
# 档位由作者定（补 5 Hz、撤 1k/10k）；5 个按钮时预设行右边缘已到 449/484，
# 再加档只会继续挤压同一列里的预览行（见 status_drawer 的裁字问题）
# 按钮文字自带单位（作者定）：光秃秃的 "1 / 5 / 10 / 100" 在频率行里读不出
# 是 Hz 还是系数，而这一行没有别的单位线索。
X_AXIS_FREQUENCY_PRESETS = (
    (1.0, "1Hz"),
    (5.0, "5Hz"),
    (10.0, "10Hz"),
    (100.0, "100Hz"),
)
# 「文件路径」行送进剪贴板时的写法风格：native（当前平台，默认）| windows | posix。
# 背景（实测）：Windows 上从 Explorer 把文件拖进主窗口时，Qt 的
# QUrl.toLocalFile() 会把 UNC 网盘路径产出成 "//host/share/x.csv"（正斜杠）。
# 这种串粘回 Windows 会被 Shell 当 URL 交给浏览器（实测跳到 Edge），只有
# "\\host\\share" 才能跳转网盘；文件对话框给的是原生反斜杠，所以症状是
# “有时能用有时不能用”。入口已统一 normalize（见 paths.normalize_input_path），
# 本开关只决定展示/复制的写法；跨平台协作（Mac 上复制给 Windows 用）时手动选
PATH_COPY_STYLE = "native"
# 复制路径时是否包双引号（CMD / PowerShell 里含空格的路径必需）：
# auto（含空白或 &()#!^"'%<>,;=$`*? 才包）| always（对齐 Explorer「复制为路径」）
# | never（粘进 Excel 单元格 / 程序输入框时更干净）
PATH_COPY_QUOTE = "auto"
# MDF 后台统计的分块点数。v1.1 实测（tmp/bench_chunk_size_tuning.py，
# 慢转换通道 174k 点）：1<<19 时单块持锁最高 65 ms，UI 线程 get_series
# 等锁 max 达 131.7 ms；调小至 1<<15 后单块 ≤6 ms，且整条统计总耗时
# 持平略优（45.6 → 31.2 ms），4.1M 点长通道总耗时不变（42 → 40 ms）。
# 该常量仅被 var_info._stats_mdf 使用，绘图路径 get_series 不经过它。
MDF_STATS_CHUNK_SIZE = 1 << 15  # 32768
# 变量信息的「归属信息」块（设备 / ECU / 测量组 / 所属函数…）。
# MDF 标准里没有函数层级块，这些行全部由通道名 / 注释 / SI 块**推断**而
# 得，因此默认开启但保留一行关停开关：置 False 后归属块整体不输出，
# 而「通道注释 / 文件注释」的解析与乱码修复不受影响（那是纯缺陷修复）。
MDF_ATTRIBUTION_ENABLED = True
# latin-1 误读 GBK 文本的回转修复（CANape 以 GBK 写入中文注释，asammdf
# 按 cp1252/latin-1 解码 → “82ºÅµ¥ÌåµçÑ¹”）。见 mdf_attribution.repair_text
# 的四条保守条件，正常中文与纯 ASCII 不受影响；如出现误回转可置 False 回退。
MDF_GBK_TEXT_REPAIR = True
# ---------------------------------------------------------------------------
# MDF 通道身份一致性（需求 v2.1）
#
# 组指纹 = 同一 channel group 内全部数据通道 original_name（裸名）的 64 位
# blake2b 哈希集合，跨文件按集合相似度匹配；用裸名而不是显示名，保证
# gi 漂移（_G{gi} 后缀变化）不影响指纹。阈值先按 0.60 / 0.10 实施，后续
# 可用真实配对样本校准——只调参、不改实现，不得放宽为“取第一个”。
# ---------------------------------------------------------------------------
GROUP_FP_MIN_SCORE = 0.60       # R2 自动命中最低分（封顶分口径）
GROUP_FP_MIN_MARGIN = 0.10      # 最高分与次高分最小差（未截断原始分口径）
GROUP_FP_MAX_NAMES = 128        # 单组指纹最多保存的通道名哈希数
GROUP_FP_BONUS_SI_NAME = 0.15   # SI.name 双方非空且相同
GROUP_FP_BONUS_SI_PATH = 0.10   # SI.path 双方非空且相同
GROUP_FP_BONUS_ACQ = 0.10       # acq_name / 组注释双方非空且相同
GROUP_FP_BONUS_UNIT = 0.05      # 单位双方非空且相同
GROUP_FP_PENALTY_UNIT_MISMATCH = 0.10  # 单位双方非空且不同（并禁止自动命中）
GROUP_FP_COMMENT_MAX_LEN = 200  # acq_name / comment 比较前的截断长度
# —— 组级一致性判定（纯组级口径，与 R2 打分核分开配置）——
# 「模板组」与「候选组」是不是同一个采集组：只看整组通道裸名集合，**不掺
# 通道级加分**。兄弟组（同设备采两遍）必然共享 ECU / 设备 / 采集名 / 单位，
# 这些加分项在兄弟组之间是常量偏移、没有区分度；拿含加分的分数当否决线，
# 等于「组级相似度 >= 0.30 就必然放行」—— 否决机制在最需要它的场景下失效
# （第 7 轮审查报告 P0-1，实测 0/1/3/18 条共有信号全部放行、错绑恒为 2）。
# 故否决线独立于 GROUP_FP_MIN_SCORE（那是含加分的 R2 打分阈值）。
GROUP_FP_VETO_MIN_SCORE = 0.60   # 截断场景下的纯 Jaccard 下限（组指纹被截断时差集是噪声）
GROUP_FP_VETO_MAX_LOSS = 0.50    # 候选组是模板组真子集时允许丢失的最大比例；超过且同 acq 名 → same_acq_subset（只在 L0 放行）
# 三个独立回滚开关：只有同时关闭才等价改动前行为
# （IDENTITY_GROUP_FP_ENABLED 关 = 跳过 R2 与组指纹采集；
#   IDENTITY_R3_ENABLED 关 = R3 不参与；
#   IDENTITY_RELOAD_REMAP_ENABLED 关 = 换数据/重载完全按现状）。
IDENTITY_GROUP_FP_ENABLED = True
IDENTITY_R3_ENABLED = True
IDENTITY_RELOAD_REMAP_ENABLED = True
IDENTITY_R3_MIN_CONTAINMENT = 0.5  # R3 组名包含率下限（唯一最高才命中）
# ---------------------------------------------------------------------------
# BLF（Vector 总线报文日志）
#
# python-can 的 BLFReader 是逐条构造 Message 对象的 Python 生成器，实测吞吐
# 3-8 万条/秒，百万帧量级需要十几秒到几分钟，因此扫描必须分块 + 让出 GIL。
# ---------------------------------------------------------------------------
# 每读多少条报文做一次「让出 GIL + 检查取消」。太小会让进度回调与
# time.sleep(0) 的固定开销占比上升，太大则取消响应与进度刷新变迟钝。
BLF_SCAN_CHUNK_MESSAGES = 20_000
# 报文总量硬上限。超限即停止扫描并置 truncated=True（payload 常驻内存，
# 不设上限时一个 8 GB 的 BLF 会直接把进程打爆）。
BLF_MAX_MESSAGES = 30_000_000
# payload 常驻的字节上限，与条数上限叠加、先到者截断。只看条数兜不住
# CAN FD：30M × 64 B 光 payload 就 1.92 GB（评审 H2 的估算）。
BLF_MAX_PAYLOAD_BYTES = 512 * 1024 * 1024
# 所有桶 pending（尚未压成 numpy 块）的行数合计上限。单桶 8192 在 ID 基数
# 大的日志里等于没有上限：4000 个 ID × 7500 帧会全部以 Python 对象驻留。
BLF_PENDING_ROWS_BUDGET = 1_000_000
# 未匹配 ID 详情表最多展示的行数，其余只进日志（完整列表可达数万条）。
BLF_UNMATCHED_REPORT_LIMIT = 30
# 选库对话框的命中率预扫：只读 BLF 开头的一段（有上限的头部采样）。
# 预扫不再读完整份文件 —— 有上限的采样对大文件同样快（秒级以内），
# 于是「命中」列对大文件不再是空白。
# 采样结论只是全文的一个前缀，UI 必须带「≈」并注明样本量，不得当精确值用。
BLF_PRESCAN_SAMPLE_FRAMES = 100_000
# CAN 数据库抽屉顶部 banner 的高度与其中文件名的省略阈值（超过则 elide）。
BLF_BANNER_HEIGHT = 44
# 单个库名最长多少字符：超了省略中段、保留扩展名（用户靠后缀判断类型）。
BLF_BANNER_NAME_ELLIDE_AT = 46
# 横幅最多列几个库名，其余用省略号带过；完整清单在抽屉表格与 tooltip 里。
BLF_BANNER_DB_NAME_LIMIT = 3
# 库名行（一行）的字符总预算，含名字间的 ", " 与行尾 " …"。
# 横幅文字格只有 ~450 px（抽屉 600 px 减去边距与按钮；未匹配态还要让给
# 46 px 的「查看」按钮），9pt 下实测约 6.9 px/字符 → 56 字符 ≈ 384 px，
# 两种状态都放得下（未匹配态实测余量 42 px）。
# 单个库名的长度与展示个数必须一起算：只调一个，这一行照样撑破文字格
# （评审 P1）。按整行预算分配，短名保全长 —— 一个库时名字必须完整可见。
BLF_BANNER_NAME_BUDGET = 56
# 横幅文字的最小可压缩宽度：QLabel 默认最小宽等于整段文字宽度，几个长库名
# 会把抽屉 body 顶到上千 px（抽屉上限 600 px 且内容区不横向滚动），右侧
# 「重选…」按钮与表格后几列全被裁出视口。
BLF_BANNER_TEXT_MIN_WIDTH = 120
# 选择对话框的行配色（与 docs/help 里的状态列文案一一对应）
BLF_DB_COLOR_OK = "#1b5e20"
BLF_DB_COLOR_WARN = "#b8860b"
BLF_DB_COLOR_ERROR = "#c0392b"
# 左侧常驻 banner 的三态底色/文字色（§5.3）。刻意用（背景, 文字）二元组，
# 避免样式串在 UI 里就地拼 —— 三态文案与颜色必须一处可改。
BLF_BANNER_STYLE_NORMAL = ("#e8f5e9", "#1b5e20")
BLF_BANNER_STYLE_TRUNCATED = ("#fff8e1", "#8d6e00")
BLF_BANNER_STYLE_UNMATCHED = ("#fff3e0", "#b26a00")
# CAN 数据库选择对话框尺寸（遵循「UI 容器需显式设置尺寸」规范）
BLF_DB_DIALOG_MIN_SIZE = (720, 480)
BLF_DB_DIALOG_SIZE = (760, 520)
# 表格列宽：优先级 / 文件名(Stretch) / 类型 / 报文·信号 / 命中 / 备注 / 状态
#
# 状态列按**最宽平台**定：macOS 下「⚠ 无 CAN 报文」约 86px，Windows 下
# 同一串约 120px（实测 Windows 10 验证机 + 应用 13pt 字体）。列宽取 136 才能在两边
# 都完整显示。命中列只放「100.0%」这类短值（Windows 约 60px），回到 76；
# 之前留到 108 是为 P7 的进度条预留的，P7 未实现，不占宽度。
BLF_DB_COL_WIDTHS = {
    "priority": 32,
    "type": 60,
    "counts": 92,
    "hit": 76,
    "note": 110,
    "status": 136,
}
# ---------------------------------------------------------------------------
# BLF 统一文案（§5.8）
#
# 集中定义的原因：这些串同时被 UI 断言与 docs/help.md 引用，散在控件里
# 改一处就会让测试与帮手日誌失同步。
# ---------------------------------------------------------------------------
BLF_TEXT_FILTER = "BLF Files (*.blf)"
BLF_TEXT_NO_DB_SELECTED = "未选择 CAN 数据库，已取消导入。"
BLF_TEXT_NO_SIGNAL = (
    "所选数据库与该 BLF 的报文 ID 完全不匹配，未生成任何信号。\n"
    "请确认是否选错数据库，或补充 DBC / ARXML 文件。"
)
BLF_TEXT_TRUNCATED = (
    f"BLF 报文数超过上限 {BLF_MAX_MESSAGES:,}，已停止扫描（其余报文不生成信号）。"
)
BLF_TEXT_TRUNCATED_PAYLOAD = (
    f"BLF 报文数据超过上限 {BLF_MAX_PAYLOAD_BYTES // (1024 * 1024)} MB，"
    "已停止扫描（其余报文不生成信号）。"
)
BLF_TEXT_CANCELLED = "已取消 BLF 扫描: {path}"
BLF_TEXT_FILE_UPDATED = (
    "此文件的大小 / 修改时间与上次保存的配置不一致（可能已被替换或追加录制）。\n\n"
    "「是」= 沿用上次的数据库与通道绑定；「否」= 重新选择数据库。"
)
BLF_TEXT_SIDECAR_FOUND = "发现日志旁配置 {name}，已作为本次预选（导入前可修改）。"
BLF_TEXT_SIDECAR_ISSUES = "旁车配置存在问题：{issues}"
BLF_TEXT_POOL_EMPTY = (
    "没有可用的 CAN 数据库（库池为空），未生成任何信号。\n"
    "请添加 DBC / ARXML 后重试。"
)
BLF_TEXT_BINDING_EXCLUDED = (
    "通道绑定排除了全部报文：池里有这些 ID 的定义，但当前通道绑定的库都不包含它们。\n"
    "这不是「库里没有信号」——可在选库框点「全部使用全局库」，或修正各通道的绑定。"
)
BLF_TEXT_DB_MISSING = (
    "上次使用的数据库文件不存在或无法读取：\n{paths}\n请重新选择。"
)
# 命中列的「精确 / 估计」口径。命中列本身只放短值（带不带「≈」），
# 口径说明一律放 tooltip —— 该列只有 76px，塞不下说明文字。
BLF_TEXT_PROBE_SAMPLING = "采样中…"
BLF_TEXT_PROBE_ESTIMATE = (
    "≈{pct}（采样 {sampled:,} 帧，日志开头，可解出 {hit:,} 帧）"
)
BLF_TEXT_PROBE_EXACT = "{pct}（可解出 {hit:,} / {total:,} 帧）"
BLF_TEXT_PROBE_LIMIT = (
    "≈{pct}（已达{what}上限，仅统计已扫描的 {sampled:,} 帧，"
    "可解出 {hit:,} 帧）"
)
# 推荐区文案。只讲「这条日志有几条 CAN、每条推荐用什么库」，不复述用户当前
# 绑了什么 —— 现状由下方通道绑定表与小结点明，推荐区只给建议。百分比一律是
# 「按该通道绑定」口径（已绑定、不回落）。
BLF_TEXT_RECOMMEND_CHANNEL = "预扫推荐：{items}"
# 兜底：没有任何通道拿到推荐（帧数占比全部低于阈值）时才用全局口径说话
BLF_TEXT_RECOMMEND_POOL = "预扫推荐：{libs}（可解 {pct}）"
# 小通道提示：贪心的边际增益阈值按**全局**总帧数算，所以帧数占比低的通道
# 拿不到按通道推荐。但占比小不等于不重要 —— 这类通道同样可能是跨通道串库
# 的高风险通道，故单独补一句「该绑哪个库」。
BLF_TEXT_RECOMMEND_HINT = "小通道提示（帧数占比低，未纳入按通道推荐）：{items}"
BLF_TEXT_HINT_RISKY = "多个库定义了该通道的同一报文，按全局池顺序可能解错"
BLF_TEXT_HINT_GAP = (
    "当前绑定解不出 {frames:,} 帧，加入推荐库可多解 {gain:,} 帧"
)
BLF_TEXT_HINT_GAP_APPROX = (
    "当前绑定解不出 ≈{frames:,} 帧，加入推荐库可多解 ≈{gain:,} 帧"
)
BLF_TEXT_APPLY_RECOMMEND = (
    "已把推荐库置顶 —— 池顺序即同 ID 多库时的优先级，解码结果可能随之改变"
)
BLF_TEXT_APPLY_RECOMMEND_ORDER = "你手动调整过的顺序会被这次置顶改写"
BLF_TEXT_BIND_RECOMMEND = "已按推荐更新 {channels} 的通道绑定"
BLF_TEXT_BIND_RECOMMEND_WINNER = (
    "同 ID 多库下 {channels} 的生效定义已变更，解码结果可能随之改变"
)
#: 绑定变更只给未匹配 ID 增加定义（没有丢已解 ID、也不是同 ID 换胜者）时的
#: 准确风险文案；不得说成「同 ID 胜者换了」。
BLF_TEXT_BIND_RECOMMEND_GAINED = (
    "{channels} 的未匹配 ID 获得新定义，解码结果可能随之改变"
)
#: 推荐按钮 tooltip 的风险小标题（只列本次实际会写的通道）。
BLF_TEXT_BIND_RECOMMEND_TIP_WINNER = "生效定义将变：{channels}"
BLF_TEXT_BIND_RECOMMEND_TIP_GAINED = (
    "新增定义：{channels}（未匹配 ID 获得新定义，解码结果可能随之改变）"
)
#: I-3：被「会丢失已解 ID」守门拦下的通道要计数级回执；tooltip 再点名。
BLF_TEXT_BIND_RECOMMEND_GUARD = "另有 {count} 个通道因会丢失已解 ID 而未改动"
BLF_TEXT_BIND_RECOMMEND_GUARD_NAMED = (
    "另有 {count} 个通道因会丢失已解 ID 而未改动：{channels}（会丢失已解 ID）"
)
#: 与系统守门分开：这些是用户本次会话手动改过绑定、按既有承诺跳过。
BLF_TEXT_BIND_RECOMMEND_MANUAL = "另有 {count} 个通道因你手动改过绑定而保持不动"
BLF_TEXT_BIND_RECOMMEND_MANUAL_NAMED = (
    "另有 {count} 个通道因你手动改过绑定而保持不动：{channels}"
)
# 两个按钮作用对象不同，名字必须把差别说出来：「置顶」只改库池顺序、
# 不写绑定；「按推荐绑定」才写通道绑定。
BLF_TEXT_BTN_PIN_RECOMMEND = "推荐库置顶"
BLF_TEXT_TIP_PIN_RECOMMEND = (
    "只把推荐库按推荐顺序排到列表最前，不改通道绑定；"
    "池顺序决定同一条报文被多个库定义时用哪个库，解码结果可能随之改变"
)
BLF_TEXT_BTN_BIND_RECOMMEND = "按推荐绑定"
BLF_TEXT_BTN_BIND_RECOMMEND_PENDING = "按推荐绑定（{channels}）"
BLF_TEXT_TIP_BIND_RECOMMEND = (
    "给每条通道写入推荐库，之后该通道只从绑定的库里找定义；"
    "同 ID 多库时可能改变生效定义（解码结果可能随之改变）；"
    "本次会话手动改过绑定的通道不动"
)
BLF_TEXT_TIP_BIND_RECOMMEND_SAMPLED = (
    "当前仅为采样估计，日志后段的稀疏报文可能未被采到；"
    "为避免硬绑定漏解，采样模式下不提供一键绑定"
    "（可在导入扫描全文后从「重选数据库」使用，或手动绑定）"
)
BLF_TEXT_HELP = (
    "BLF 为 Vector 总线日志格式，只存原始报文，必须搭配 DBC 或 ARXML "
    "数据库才能解码出信号。"
)
# ---------------------------------------------------------------------------
# 「分组数据源」判定
#
# MDF 的 channel group 与 BLF 的 (总线通道, CAN ID) 报文桶在 UI 语义上同构：
# 一个组 = 一条独立时间轴 = 变量数值表的一个 tab。原先 12 处
# ``LOADER_TYPE == "mdf"`` 的硬判定会让 BLF 掉进「表格模式 + loader.df」分支，
# 而惰性 loader 的 df 恒为 None —— 直接 AttributeError。收敛成一个谓词后，
# 新增同类数据源只需改这一张表。
# ---------------------------------------------------------------------------
GROUPED_LOADER_TYPES = frozenset({"mdf", "blf"})


def is_grouped_loader(loader) -> bool:
    """数据源是否提供「组」语义（按组独立时间轴 + 无全局 DataFrame）。

    对 CSV / Excel 这类表格型 loader 返回 False；loader 为 None 时同样返回
    False，使调用方可以直接 ``if is_grouped_loader(loader):`` 而不必先判空。
    """
    if loader is None:
        return False
    return getattr(loader, "LOADER_TYPE", "") in GROUPED_LOADER_TYPES

# 默认绘图布局配置
# MAX = 网格容量上限：「修改布局」对话框里可选的格子数，首次加载即按它建满
#       （实测建图约 8.8 ms/图，5×3=15 图约 136 ms）。
# CURRENT = 打开数据后默认可见的行列。与容量刻意分开：容量给到 5×3，默认仍
#       只显示 3×1，用户按需扩，启动观感不变。
# 注：LayoutGridSelector 的默认形参是 MAX 的副本，改这里必须同步那边
#       （test_layout_grid_selector_visual.py 有护栏用例盯着漂移）。
PLOT_ROW_MAX_DEFAULT = 5
PLOT_COL_MAX_DEFAULT = 3
PLOT_ROW_CURRENT_DEFAULT = 3
PLOT_COL_CURRENT_DEFAULT = 1

FLOAT32_REPRESENTABLE_MAX = 3.4028234663852886e+38

# —— float32 下转换的**精度**护栏（全仓审查 P1-8）——
# 只判「能不能表示」不够：float32 尾数 24 位，量级越大间距越粗。
# epoch 秒（~1.7e9）下转换后间距约 128 s，毫秒时间戳会被整体抹平成同一秒 ——
# 数值仍在范围内、不报错，但用户看到的读数已经错位。故下转换前还要确认
# 舍入间距不吃掉数据自身的分辨率。
FLOAT32_EXACT_INTEGER_MAX = float(2 ** 24)  # float32 能连续精确表示的整数上限
FLOAT32_ULP_GUARD_MARGIN = 4.0  # 要求 ulp 至少比全列最小间隔小 4 倍

# —— CSV 读入分阶段计时（日志前缀 [PERF]）——
# 单阶段耗时超过该阈值就落 WARNING。现场出现过「251 行的小文件读失败用了 17 秒」，
# 光有首尾两条 INFO 定不了位，故把阶段边界打进日志（成功与中途抛错都能留下
# 最后一条已写出的阶段行）。
CSV_PERF_LOG_THRESHOLD_S = 2.0

# 单位行自动检测阈值
UNIT_KEYWORD_RATIO_THRESHOLD = 0.2  # 单位关键字列比例超过此值，判定为单位行
VALID_NUMERIC_RATIO_THRESHOLD = 0.6  # 有效数值列比例超过此值，判定为数据行

# Excel 自动检测：最大扫描行数
EXCEL_MAX_SCAN_ROWS = 30

# Excel object 列数值兜底阈值：非空值中可解析为数值的比例须达到此值才转数值，
# 否则保留原文本（状态/枚举/备注列不得被静默销毁成 NaN）
EXCEL_NUMERIC_FALLBACK_RATIO = 0.9

# 单位关键字列表（子字符串匹配，用于自动检测标题行下方的单位行）
_UNIT_KEYWORDS = [
    "m",
    "s",
    "g",
    "A",
    "K",
    "mol",
    "cd",
    "V",
    "Ω",
    "F",
    "H",
    "W",
    "J",
    "N",
    "Nm",
    "Pa",
    "bar",
    "m2",
    "/min",
    "/h",
    "kWh",
    "mm",
    "°CA",
    "L",
    "m3",
    "ppm",
    "ppb",
    "%",
    "rpm",
    "℃",
    "°F",
    "°C",
    "#/",
    "-",
]


def compute_global_x_limits(
    loader, factor: float = 1.0, offset: float = 0.0
) -> tuple[float, float, float, float] | None:
    """计算全局统一的 X 轴数据范围和 limits。

    基于 loader 的全局数据范围（而非 per-plot 曲线数据），
    确保所有 Plot 的 X limits 一致，避免 X-link 同步时被 ViewBox 钳制。

    Args:
        loader: 数据加载器（CSV: datalength, MDF: global_time_range）
        factor: 时间修正系数
        offset: 时间修正偏移

    Returns:
        (min_x, max_x, limits_xMin, limits_xMax) 或 None（loader 无效时）
        - min_x/max_x: 应用 factor/offset 后的数据范围（用于 vline bounds / viewRange）
        - limits_xMin/limits_xMax: 含 5% padding 的边界（用于 ViewBox limits）
    """
    if loader is None:
        return None

    if is_grouped_loader(loader) and hasattr(loader, "global_time_range"):
        raw_min, raw_max = loader.global_time_range
    elif getattr(loader, "datalength", 0) > 0:
        raw_min, raw_max = 1.0, float(loader.datalength)
    else:
        return None

    min_x = offset + factor * float(raw_min)
    max_x = offset + factor * float(raw_max)

    # 安全范围：min == max 时扩展
    if min_x == max_x:
        min_x -= 0.5 * (factor if factor != 0 else 1.0)
        max_x += 0.5 * (factor if factor != 0 else 1.0)

    data_span = max_x - min_x
    limits_xMin = min_x - DEFAULT_PADDING_VAL_X * data_span
    limits_xMax = max_x + DEFAULT_PADDING_VAL_X * data_span

    return (min_x, max_x, limits_xMin, limits_xMax)


def _min_positive_gap(values) -> "float | None":
    """计算全列不同取值之间的最小正间距（= 数据自身的分辨率）。

    返回 ``None`` 表示列里只有一个取值（常量列）—— 没有「间距」可言，
    此时只要该值本身能精确表示就可以下转换。
    """
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    uniq = np.unique(arr)
    if uniq.size < 2:
        return None
    return float(np.diff(uniq).min())


def _float32_spacing_preserves_resolution(arr, abs_max: float) -> bool:
    """float32 在该量级上的间距，是否不吃掉数据自身的分辨率。

    判据：``ulp(abs_max) * FLOAT32_ULP_GUARD_MARGIN <= 全列最小正间距``。
    常量列没有间距可言，改为要求该值在 float32 下**逐位精确**。
    """
    import numpy as np

    if abs_max == 0.0:
        return True
    ulp = float(np.spacing(np.float32(abs_max)))
    if not np.isfinite(ulp) or ulp <= 0:
        return False

    gap = _min_positive_gap(arr)
    if gap is None:
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return False
        value = float(finite[0])
        return float(np.float32(value).astype(np.float64)) == value
    return ulp * FLOAT32_ULP_GUARD_MARGIN <= gap


def _evaluate_float32_safety(values: Any) -> tuple[bool, float | None]:
    """
    判断数值是否能安全表示为 float32。

    两层判据（全仓审查 P1-8）：
    1. **能表示** —— 绝对值最大值不超过 float32 上界；
    2. **不丢分辨率** —— float32 在该量级的间距不会抹掉数据自身的最小正间距。
       只看第 1 条会漏掉真正危险的场景：epoch 秒（~1.7e9）的 float32 间距约
       128 s，毫秒时间戳下转换后被整体抹平，数值不溢出、不报错，读数却错了。

    参数:
        values: pandas Series、NumPy 数组或其它可迭代的数值序列。

    返回:
        tuple[bool, float | None]: (是否安全、绝对值最大值)
            当数据中不存在有限值时，绝对值最大值为 None。
    """
    if values is None:
        return False, None

    import numpy as np
    import pandas as pd

    try:
        if not isinstance(values, (np.ndarray, pd.Series, list, tuple)):
            values = tuple(values)
        integer_source = values
        source_kind = getattr(getattr(integer_source, "dtype", None), "kind", "")
        if source_kind and source_kind in "iu":
            if integer_source.size:
                integer_abs_max = max(
                    abs(int(integer_source.min())), abs(int(integer_source.max()))
                )
                if integer_abs_max > 2**53:
                    return False, float(integer_abs_max)
        has_large_object_integer = source_kind in ("", "O") and any(
            isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53
            for value in integer_source
        )
        if isinstance(values, np.ndarray):
            # 快速路径：已经是 numpy 数组，避免冗余 float64 拷贝
            if values.dtype == np.float32:
                if values.size == 0:
                    return True, 0.0
                # float32 输入：只需检查是否有 inf/nan
                finite_mask = np.isfinite(values)
                if not finite_mask.any():
                    return False, None
                abs_max = float(np.max(np.abs(values[finite_mask])))
                # float32 值必然 <= FLOAT32_REPRESENTABLE_MAX，且本身就是
                # float32 表示 → 不存在进一步的下转换损失
                return abs_max <= FLOAT32_REPRESENTABLE_MAX, abs_max
            elif values.dtype == np.float64:
                if values.size == 0:
                    return True, 0.0
                finite_mask = np.isfinite(values)
                if not finite_mask.any():
                    return False, None
                abs_max = float(np.max(np.abs(values[finite_mask])))
                if abs_max > FLOAT32_REPRESENTABLE_MAX:
                    return False, abs_max
                # 整数型取值（kind 是 f 但值都是整数）量级超过 float32 的连续
                # 整数上限时同样会被抹平，统一交给间距判据
                # 大整数即使间距很大，单个值也可能落在 float32 两个可表示值之间。
                finite_values = values[finite_mask]
                large_ints = finite_values[
                    (np.abs(finite_values) > FLOAT32_EXACT_INTEGER_MAX)
                    & (finite_values == np.trunc(finite_values))
                ]
                if large_ints.size and not np.array_equal(
                    large_ints, large_ints.astype(np.float32).astype(np.float64)
                ):
                    return False, abs_max
                return (
                    _float32_spacing_preserves_resolution(finite_values, abs_max),
                    abs_max,
                )
            else:
                # 其他 dtype（int 等），转 float64 检查
                arr = values.astype(np.float64)
        elif isinstance(values, pd.Series):
            arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
        else:
            try:
                arr = np.asarray(values, dtype=np.float64)
            except (ValueError, TypeError, OverflowError):
                arr = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(
                    dtype=np.float64
                )
    except Exception:
        return False, None

    if arr.size == 0:
        return True, 0.0

    finite_mask = np.isfinite(arr)
    if not finite_mask.any():
        return False, None

    finite_values = arr[finite_mask]
    abs_max = float(np.max(np.abs(finite_values)))
    if abs_max > FLOAT32_REPRESENTABLE_MAX or has_large_object_integer:
        return False, abs_max
    large_ints = finite_values[
        (np.abs(finite_values) > FLOAT32_EXACT_INTEGER_MAX)
        & (finite_values == np.trunc(finite_values))
    ]
    if large_ints.size and not np.array_equal(
        large_ints, large_ints.astype(np.float32).astype(np.float64)
    ):
        return False, abs_max
    return _float32_spacing_preserves_resolution(finite_values, abs_max), abs_max
