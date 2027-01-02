"""全局配置常量和工具函数

包含项目共用的域配置、行为开关与域函数，并**兼容重导出** 4 个子模块的全部符号
（零调用点改动，引用 src.core.config 的调用方无需改导入路径）：
- src.core.qt_safety: widget_alive / safe_callback / safe_qt_op
- src.core.numeric: float32 安全表示范围检测（_evaluate_float32_safety 等）
- src.core.ui_metrics: 绘图外观 / 交互 / 布局等纯 Python UI 常量
- src.core.copy_text: 异步添加状态文案与 BLF 统一文案

monkeypatch 边界约定：
- safe_callback / safe_qt_op 的 logger 名现为 "src.core.qt_safety"（原为 "src.core.config"）；
- evaluate_float32_safety 内部常量从 src.core.numeric 读取；
- 运行时可 monkeypatch 的开关与预算常量（PLOT_ADD_ASYNC_ENABLED、MAX_*、
  DRAW_MODE_ENUM_AS_STEP、MDF_STATS_CHUNK_SIZE 等）均保留在本模块本体，
  既有测试补丁目标无需改动。
"""

from __future__ import annotations

from src.core.copy_text import (
    format_blf_truncated_payload_text,
    format_blf_truncated_text,
)
from src.core.copy_text import (
    BLF_TEXT_APPLY_RECOMMEND as BLF_TEXT_APPLY_RECOMMEND,
    BLF_TEXT_APPLY_RECOMMEND_ORDER as BLF_TEXT_APPLY_RECOMMEND_ORDER,
    BLF_TEXT_BINDING_EXCLUDED as BLF_TEXT_BINDING_EXCLUDED,
    BLF_TEXT_BIND_RECOMMEND as BLF_TEXT_BIND_RECOMMEND,
    BLF_TEXT_BIND_RECOMMEND_GAINED as BLF_TEXT_BIND_RECOMMEND_GAINED,
    BLF_TEXT_BIND_RECOMMEND_GUARD as BLF_TEXT_BIND_RECOMMEND_GUARD,
    BLF_TEXT_BIND_RECOMMEND_GUARD_NAMED as BLF_TEXT_BIND_RECOMMEND_GUARD_NAMED,
    BLF_TEXT_BIND_RECOMMEND_MANUAL as BLF_TEXT_BIND_RECOMMEND_MANUAL,
    BLF_TEXT_BIND_RECOMMEND_MANUAL_NAMED as BLF_TEXT_BIND_RECOMMEND_MANUAL_NAMED,
    BLF_TEXT_BIND_RECOMMEND_TIP_GAINED as BLF_TEXT_BIND_RECOMMEND_TIP_GAINED,
    BLF_TEXT_BIND_RECOMMEND_TIP_WINNER as BLF_TEXT_BIND_RECOMMEND_TIP_WINNER,
    BLF_TEXT_BIND_RECOMMEND_WINNER as BLF_TEXT_BIND_RECOMMEND_WINNER,
    BLF_TEXT_BTN_BIND_RECOMMEND as BLF_TEXT_BTN_BIND_RECOMMEND,
    BLF_TEXT_BTN_BIND_RECOMMEND_PENDING as BLF_TEXT_BTN_BIND_RECOMMEND_PENDING,
    BLF_TEXT_BTN_PIN_RECOMMEND as BLF_TEXT_BTN_PIN_RECOMMEND,
    BLF_TEXT_CANCELLED as BLF_TEXT_CANCELLED,
    BLF_TEXT_DB_MISSING as BLF_TEXT_DB_MISSING,
    BLF_TEXT_FILE_UPDATED as BLF_TEXT_FILE_UPDATED,
    BLF_TEXT_FILTER as BLF_TEXT_FILTER,
    BLF_TEXT_HELP as BLF_TEXT_HELP,
    BLF_TEXT_HINT_GAP as BLF_TEXT_HINT_GAP,
    BLF_TEXT_HINT_GAP_APPROX as BLF_TEXT_HINT_GAP_APPROX,
    BLF_TEXT_HINT_RISKY as BLF_TEXT_HINT_RISKY,
    BLF_TEXT_NO_DB_SELECTED as BLF_TEXT_NO_DB_SELECTED,
    BLF_TEXT_NO_SIGNAL as BLF_TEXT_NO_SIGNAL,
    BLF_TEXT_POOL_EMPTY as BLF_TEXT_POOL_EMPTY,
    BLF_TEXT_PROBE_ESTIMATE as BLF_TEXT_PROBE_ESTIMATE,
    BLF_TEXT_PROBE_EXACT as BLF_TEXT_PROBE_EXACT,
    BLF_TEXT_PROBE_LIMIT as BLF_TEXT_PROBE_LIMIT,
    BLF_TEXT_PROBE_SAMPLING as BLF_TEXT_PROBE_SAMPLING,
    BLF_TEXT_RECOMMEND_CHANNEL as BLF_TEXT_RECOMMEND_CHANNEL,
    BLF_TEXT_RECOMMEND_HINT as BLF_TEXT_RECOMMEND_HINT,
    BLF_TEXT_RECOMMEND_POOL as BLF_TEXT_RECOMMEND_POOL,
    BLF_TEXT_SIDECAR_FOUND as BLF_TEXT_SIDECAR_FOUND,
    BLF_TEXT_SIDECAR_ISSUES as BLF_TEXT_SIDECAR_ISSUES,
    BLF_TEXT_TIP_BIND_RECOMMEND as BLF_TEXT_TIP_BIND_RECOMMEND,
    BLF_TEXT_TIP_BIND_RECOMMEND_SAMPLED as BLF_TEXT_TIP_BIND_RECOMMEND_SAMPLED,
    BLF_TEXT_TIP_PIN_RECOMMEND as BLF_TEXT_TIP_PIN_RECOMMEND,
    PLOT_ADD_BUSY_MESSAGE as PLOT_ADD_BUSY_MESSAGE,
    PLOT_ADD_PENDING_STATUS_LABEL_TEXT as PLOT_ADD_PENDING_STATUS_LABEL_TEXT,
    PLOT_ADD_PENDING_STATUS_TEXT as PLOT_ADD_PENDING_STATUS_TEXT,
    PLOT_ADD_SEARCH_PENDING_SUFFIX as PLOT_ADD_SEARCH_PENDING_SUFFIX,
    PLOT_ADD_WORKER_UNAVAILABLE_MESSAGE as PLOT_ADD_WORKER_UNAVAILABLE_MESSAGE,
)
from src.core.numeric import (
    FLOAT32_EXACT_INTEGER_MAX as FLOAT32_EXACT_INTEGER_MAX,
    FLOAT32_REPRESENTABLE_MAX as FLOAT32_REPRESENTABLE_MAX,
    FLOAT32_ULP_GUARD_MARGIN as FLOAT32_ULP_GUARD_MARGIN,
    _evaluate_float32_safety as _evaluate_float32_safety,
    _float32_spacing_preserves_resolution as _float32_spacing_preserves_resolution,
    _min_positive_gap as _min_positive_gap,
    evaluate_float32_safety as evaluate_float32_safety,
)
from src.core.qt_safety import (
    safe_callback as safe_callback,
    safe_qt_op as safe_qt_op,
    widget_alive as widget_alive,
)
from src.core.ui_metrics import (
    BLF_BANNER_DB_NAME_LIMIT as BLF_BANNER_DB_NAME_LIMIT,
    BLF_BANNER_HEIGHT as BLF_BANNER_HEIGHT,
    BLF_BANNER_NAME_BUDGET as BLF_BANNER_NAME_BUDGET,
    BLF_BANNER_NAME_ELLIDE_AT as BLF_BANNER_NAME_ELLIDE_AT,
    BLF_BANNER_STYLE_NORMAL as BLF_BANNER_STYLE_NORMAL,
    BLF_BANNER_STYLE_TRUNCATED as BLF_BANNER_STYLE_TRUNCATED,
    BLF_BANNER_STYLE_UNMATCHED as BLF_BANNER_STYLE_UNMATCHED,
    BLF_BANNER_TEXT_MIN_WIDTH as BLF_BANNER_TEXT_MIN_WIDTH,
    BLF_DB_COLOR_ERROR as BLF_DB_COLOR_ERROR,
    BLF_DB_COLOR_OK as BLF_DB_COLOR_OK,
    BLF_DB_COLOR_WARN as BLF_DB_COLOR_WARN,
    BLF_DB_COL_WIDTHS as BLF_DB_COL_WIDTHS,
    BLF_DB_DIALOG_MIN_SIZE as BLF_DB_DIALOG_MIN_SIZE,
    BLF_DB_DIALOG_SIZE as BLF_DB_DIALOG_SIZE,
    BLINK_PULSE as BLINK_PULSE,
    BOLD_PRESET_LINE_WIDTH as BOLD_PRESET_LINE_WIDTH,
    CTRL_NOTCH_ZOOM_FACTOR as CTRL_NOTCH_ZOOM_FACTOR,
    CURVE_HIT_TOLERANCE_PX as CURVE_HIT_TOLERANCE_PX,
    CURVE_LIFT_LONG_PRESS_MS as CURVE_LIFT_LONG_PRESS_MS,
    DASH_DOT_PRESET_LINE_WIDTH as DASH_DOT_PRESET_LINE_WIDTH,
    DEFAULT_CURVE_COLOR as DEFAULT_CURVE_COLOR,
    DEFAULT_CURVE_COLORS as DEFAULT_CURVE_COLORS,
    DEFAULT_LINE_WIDTH as DEFAULT_LINE_WIDTH,
    DEFAULT_SHOW_X_AXIS_LABEL as DEFAULT_SHOW_X_AXIS_LABEL,
    FACTOR_SCROLL_ZOOM as FACTOR_SCROLL_ZOOM,
    FROZEN_VIEW_WIDTH_DEFAULT as FROZEN_VIEW_WIDTH_DEFAULT,
    HIGHLIGHT_CURVE_Z as HIGHLIGHT_CURVE_Z,
    HIGHLIGHT_LINE_WIDTH as HIGHLIGHT_LINE_WIDTH,
    HIGHLIGHT_THIN_LINE_WIDTH as HIGHLIGHT_THIN_LINE_WIDTH,
    INVALID_CURVE_COLOR as INVALID_CURVE_COLOR,
    PLOT_COL_CURRENT_DEFAULT as PLOT_COL_CURRENT_DEFAULT,
    PLOT_COL_MAX_DEFAULT as PLOT_COL_MAX_DEFAULT,
    PLOT_ROW_CURRENT_DEFAULT as PLOT_ROW_CURRENT_DEFAULT,
    PLOT_ROW_MAX_DEFAULT as PLOT_ROW_MAX_DEFAULT,
    PRESET_CURVE_Z as PRESET_CURVE_Z,
    SCROLL_APPLY_DT_MAX_MS as SCROLL_APPLY_DT_MAX_MS,
    SCROLL_APPLY_INTERVAL_MS as SCROLL_APPLY_INTERVAL_MS,
    STATUS_DRAWER_EDGE_MARGIN as STATUS_DRAWER_EDGE_MARGIN,
    STATUS_DRAWER_MIN_HEIGHT as STATUS_DRAWER_MIN_HEIGHT,
    STATUS_DRAWER_WIDTH as STATUS_DRAWER_WIDTH,
    STATUS_DRAWER_WIDTH_AXIS as STATUS_DRAWER_WIDTH_AXIS,
    THICK_LINE_WIDTH as THICK_LINE_WIDTH,
    THIN_LINE_WIDTH as THIN_LINE_WIDTH,
    TRACKPAD_MODE_IDLE_MS as TRACKPAD_MODE_IDLE_MS,
    TRACKPAD_PAN_DIRECTION as TRACKPAD_PAN_DIRECTION,
    TRACKPAD_PAN_MAX_RATE as TRACKPAD_PAN_MAX_RATE,
    TRACKPAD_PAN_UNITS_PER_SCREEN as TRACKPAD_PAN_UNITS_PER_SCREEN,
    TRACKPAD_SCAN_UNITS_PER_SCREEN as TRACKPAD_SCAN_UNITS_PER_SCREEN,
    TRACKPAD_ZOOM_MAX_RATE as TRACKPAD_ZOOM_MAX_RATE,
    TRACKPAD_ZOOM_UNITS_PER_2X as TRACKPAD_ZOOM_UNITS_PER_2X,
    UI_DEBOUNCE_DELAY_MS as UI_DEBOUNCE_DELAY_MS,
    VAR_INFO_COL0_MIN_WIDTH as VAR_INFO_COL0_MIN_WIDTH,
    VAR_INFO_COPY_BTN_MARGIN as VAR_INFO_COPY_BTN_MARGIN,
    VAR_INFO_COPY_BTN_SIZE as VAR_INFO_COPY_BTN_SIZE,
    VAR_INFO_ROW_HEIGHT as VAR_INFO_ROW_HEIGHT,
    VAR_PANE_RAIL_WIDTH as VAR_PANE_RAIL_WIDTH,
    WHEEL_NOTCH_UNIT as WHEEL_NOTCH_UNIT,
    Y_AXIS_WIDTH_MAX_PX as Y_AXIS_WIDTH_MAX_PX,
    Y_AXIS_WIDTH_MAX_RATIO as Y_AXIS_WIDTH_MAX_RATIO,
    Y_AXIS_WIDTH_MIN_PX as Y_AXIS_WIDTH_MIN_PX,
    Y_AXIS_WIDTH_PAD_PX as Y_AXIS_WIDTH_PAD_PX,
    Y_AXIS_WIDTH_QUANTUM as Y_AXIS_WIDTH_QUANTUM,
    Y_AXIS_WIDTH_SETTLE_MS as Y_AXIS_WIDTH_SETTLE_MS,
    Y_AXIS_WIDTH_SHRINK_DEADBAND as Y_AXIS_WIDTH_SHRINK_DEADBAND,
)

from src.core.logger import get_logger

logger = get_logger(__name__)

DEFAULT_PADDING_VAL_X = 0.05  # 默认x轴padding，单位为plot宽度
DEFAULT_PADDING_VAL_Y = 0.1  # 默认y轴padding，单位为plot高度
FILE_SIZE_LIMIT_BACKGROUND_LOADING = (
    2  # 2MB：区分平均值文件(<100点)和连续测量文件(~10000点)
)
RATIO_RESET_PLOTS = 0.3  # 重置plot比例，超过此比例时，重置plot
XRANGE_THRESHOLD_FOR_SYMBOLS = 100.0  # 可见点数阈值：估算可见点数（x轴宽度×采样密度）小于此值显示symbols（细线+symbol），否则粗线无symbol
MIN_INDEX_LENGTH = 3  # 每个plot，至少显示MIN_INDEX_LENGTH个点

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
# 枚举通道自动阶梯显示总开关：True 时 MDF/BLF 的枚举通道（is_enum）在
# 绘图时自动用 step-post 连线（枚举码值离散、无中间态，线性插值会画出
# 物理上不存在的过渡值）；False 完全回到直线默认。只影响通道类数据源
# （loader 有 get_metadata），CSV/Excel 永不判定
DRAW_MODE_ENUM_AS_STEP = True
# 变量信息窗口（变量列表右键"变量信息"）
VAR_INFO_MAX_TABS = 50  # 单次提交的最大标签页数，超出截断并提示
VAR_INFO_ENUM_DISPLAY_LIMIT = 200  # 枚举文本表在信息页最多展示条目数
VAR_INFO_STATS_CACHE_MAX = 512  # 统计缓存上限（单条约150字节，共约77KB）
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
BLF_TEXT_TRUNCATED = format_blf_truncated_text(BLF_MAX_MESSAGES)
BLF_TEXT_TRUNCATED_PAYLOAD = format_blf_truncated_payload_text(BLF_MAX_PAYLOAD_BYTES)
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


def is_lazy_loader(loader) -> bool:
    """返回 loader 是否为惰性加载型（无全局 DataFrame，取数走 get_series / get_xy_arrays）。

    与 ``is_grouped_loader`` 正交分离：
    - ``is_grouped_loader`` —— 格式/组语义（MDF/BLF：多组独立时间轴、数值表 tab 模式）。
    - ``is_lazy_loader`` —— 存储/取数能力语义（``loader.df is None``，按列懒读）；
      ``MDFLazyLoader``、``BLFLazyLoader`` 与 ``ColbinLazyLoader`` 显式声明
      ``IS_LAZY = True``，``BaseDataLoader``（CSV 内存模式 / Excel）显式声明
      ``IS_LAZY = False``。
    - 兼容规则：未显式声明 ``IS_LAZY``（或为 ``None``）的旧测试替身回落到
      ``is_grouped_loader(loader)``，显式声明时始终以 ``IS_LAZY`` 为准。
    """
    if loader is None:
        return False
    explicit = getattr(loader, "IS_LAZY", None)
    if explicit is not None:
        return bool(explicit)
    return is_grouped_loader(loader)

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

__all__ = [
    "BLF_BANNER_DB_NAME_LIMIT",
    "BLF_BANNER_HEIGHT",
    "BLF_BANNER_NAME_BUDGET",
    "BLF_BANNER_NAME_ELLIDE_AT",
    "BLF_BANNER_STYLE_NORMAL",
    "BLF_BANNER_STYLE_TRUNCATED",
    "BLF_BANNER_STYLE_UNMATCHED",
    "BLF_BANNER_TEXT_MIN_WIDTH",
    "BLF_DB_COLOR_ERROR",
    "BLF_DB_COLOR_OK",
    "BLF_DB_COLOR_WARN",
    "BLF_DB_COL_WIDTHS",
    "BLF_DB_DIALOG_MIN_SIZE",
    "BLF_DB_DIALOG_SIZE",
    "BLF_MAX_MESSAGES",
    "BLF_MAX_PAYLOAD_BYTES",
    "BLF_PENDING_ROWS_BUDGET",
    "BLF_PRESCAN_SAMPLE_FRAMES",
    "BLF_SCAN_CHUNK_MESSAGES",
    "BLF_TEXT_APPLY_RECOMMEND",
    "BLF_TEXT_APPLY_RECOMMEND_ORDER",
    "BLF_TEXT_BINDING_EXCLUDED",
    "BLF_TEXT_BIND_RECOMMEND",
    "BLF_TEXT_BIND_RECOMMEND_GAINED",
    "BLF_TEXT_BIND_RECOMMEND_GUARD",
    "BLF_TEXT_BIND_RECOMMEND_GUARD_NAMED",
    "BLF_TEXT_BIND_RECOMMEND_MANUAL",
    "BLF_TEXT_BIND_RECOMMEND_MANUAL_NAMED",
    "BLF_TEXT_BIND_RECOMMEND_TIP_GAINED",
    "BLF_TEXT_BIND_RECOMMEND_TIP_WINNER",
    "BLF_TEXT_BIND_RECOMMEND_WINNER",
    "BLF_TEXT_BTN_BIND_RECOMMEND",
    "BLF_TEXT_BTN_BIND_RECOMMEND_PENDING",
    "BLF_TEXT_BTN_PIN_RECOMMEND",
    "BLF_TEXT_CANCELLED",
    "BLF_TEXT_DB_MISSING",
    "BLF_TEXT_FILE_UPDATED",
    "BLF_TEXT_FILTER",
    "BLF_TEXT_HELP",
    "BLF_TEXT_HINT_GAP",
    "BLF_TEXT_HINT_GAP_APPROX",
    "BLF_TEXT_HINT_RISKY",
    "BLF_TEXT_NO_DB_SELECTED",
    "BLF_TEXT_NO_SIGNAL",
    "BLF_TEXT_POOL_EMPTY",
    "BLF_TEXT_PROBE_ESTIMATE",
    "BLF_TEXT_PROBE_EXACT",
    "BLF_TEXT_PROBE_LIMIT",
    "BLF_TEXT_PROBE_SAMPLING",
    "BLF_TEXT_RECOMMEND_CHANNEL",
    "BLF_TEXT_RECOMMEND_HINT",
    "BLF_TEXT_RECOMMEND_POOL",
    "BLF_TEXT_SIDECAR_FOUND",
    "BLF_TEXT_SIDECAR_ISSUES",
    "BLF_TEXT_TIP_BIND_RECOMMEND",
    "BLF_TEXT_TIP_BIND_RECOMMEND_SAMPLED",
    "BLF_TEXT_TIP_PIN_RECOMMEND",
    "BLF_TEXT_TRUNCATED",
    "BLF_TEXT_TRUNCATED_PAYLOAD",
    "BLF_UNMATCHED_REPORT_LIMIT",
    "BLINK_PULSE",
    "BOLD_PRESET_LINE_WIDTH",
    "CSV_PERF_LOG_THRESHOLD_S",
    "CTRL_NOTCH_ZOOM_FACTOR",
    "CURVE_HIT_TOLERANCE_PX",
    "CURVE_LIFT_LONG_PRESS_MS",
    "DASH_DOT_PRESET_LINE_WIDTH",
    "DEFAULT_CURVE_COLOR",
    "DEFAULT_CURVE_COLORS",
    "DEFAULT_LINE_WIDTH",
    "DEFAULT_PADDING_VAL_X",
    "DEFAULT_PADDING_VAL_Y",
    "DEFAULT_SHOW_X_AXIS_LABEL",
    "DRAW_MODE_ENUM_AS_STEP",
    "EXCEL_MAX_SCAN_ROWS",
    "EXCEL_NUMERIC_FALLBACK_RATIO",
    "FACTOR_SCROLL_ZOOM",
    "FILE_SIZE_LIMIT_BACKGROUND_LOADING",
    "FLOAT32_EXACT_INTEGER_MAX",
    "FLOAT32_REPRESENTABLE_MAX",
    "FLOAT32_ULP_GUARD_MARGIN",
    "FROZEN_VIEW_WIDTH_DEFAULT",
    "GROUPED_LOADER_TYPES",
    "GROUP_FP_BONUS_ACQ",
    "GROUP_FP_BONUS_SI_NAME",
    "GROUP_FP_BONUS_SI_PATH",
    "GROUP_FP_BONUS_UNIT",
    "GROUP_FP_COMMENT_MAX_LEN",
    "GROUP_FP_MAX_NAMES",
    "GROUP_FP_MIN_MARGIN",
    "GROUP_FP_MIN_SCORE",
    "GROUP_FP_PENALTY_UNIT_MISMATCH",
    "GROUP_FP_VETO_MAX_LOSS",
    "GROUP_FP_VETO_MIN_SCORE",
    "HIGHLIGHT_CURVE_Z",
    "HIGHLIGHT_LINE_WIDTH",
    "HIGHLIGHT_THIN_LINE_WIDTH",
    "IDENTITY_GROUP_FP_ENABLED",
    "IDENTITY_R3_ENABLED",
    "IDENTITY_R3_MIN_CONTAINMENT",
    "IDENTITY_RELOAD_REMAP_ENABLED",
    "INVALID_CURVE_COLOR",
    "MAX_BATCH_PREPARED_BYTES",
    "MAX_PENDING_ADD_ITEMS",
    "MAX_PENDING_ADD_JOBS",
    "MDF_ATTRIBUTION_ENABLED",
    "MDF_GBK_TEXT_REPAIR",
    "MDF_STATS_CHUNK_SIZE",
    "MIN_INDEX_LENGTH",
    "PATH_COPY_QUOTE",
    "PATH_COPY_STYLE",
    "PLOT_ADD_ASYNC_ENABLED",
    "PLOT_ADD_BUSY_MESSAGE",
    "PLOT_ADD_PENDING_STATUS_LABEL_TEXT",
    "PLOT_ADD_PENDING_STATUS_TEXT",
    "PLOT_ADD_SEARCH_PENDING_SUFFIX",
    "PLOT_ADD_WORKER_UNAVAILABLE_MESSAGE",
    "PLOT_COL_CURRENT_DEFAULT",
    "PLOT_COL_MAX_DEFAULT",
    "PLOT_ROW_CURRENT_DEFAULT",
    "PLOT_ROW_MAX_DEFAULT",
    "PRESET_CURVE_Z",
    "RATIO_RESET_PLOTS",
    "RESULT_QUEUE_DEPTH",
    "SCROLL_APPLY_DT_MAX_MS",
    "SCROLL_APPLY_INTERVAL_MS",
    "SHUTDOWN_SECOND_WARN_AFTER_S",
    "SHUTDOWN_WARN_AFTER_S",
    "STATUS_DRAWER_EDGE_MARGIN",
    "STATUS_DRAWER_MIN_HEIGHT",
    "STATUS_DRAWER_WIDTH",
    "STATUS_DRAWER_WIDTH_AXIS",
    "THICK_LINE_WIDTH",
    "THIN_LINE_WIDTH",
    "TRACKPAD_MODE_IDLE_MS",
    "TRACKPAD_PAN_DIRECTION",
    "TRACKPAD_PAN_MAX_RATE",
    "TRACKPAD_PAN_UNITS_PER_SCREEN",
    "TRACKPAD_SCAN_UNITS_PER_SCREEN",
    "TRACKPAD_ZOOM_MAX_RATE",
    "TRACKPAD_ZOOM_UNITS_PER_2X",
    "UI_DEBOUNCE_DELAY_MS",
    "UNIT_KEYWORD_RATIO_THRESHOLD",
    "VALID_NUMERIC_RATIO_THRESHOLD",
    "VAR_INFO_COL0_MIN_WIDTH",
    "VAR_INFO_COPY_BTN_MARGIN",
    "VAR_INFO_COPY_BTN_SIZE",
    "VAR_INFO_ENUM_DISPLAY_LIMIT",
    "VAR_INFO_MAX_TABS",
    "VAR_INFO_ROW_HEIGHT",
    "VAR_INFO_STATS_CACHE_MAX",
    "VAR_PANE_RAIL_WIDTH",
    "WHEEL_NOTCH_UNIT",
    "XRANGE_THRESHOLD_FOR_SYMBOLS",
    "X_AXIS_FACTOR_MAX",
    "X_AXIS_FACTOR_MIN",
    "X_AXIS_FREQUENCY_PRESETS",
    "Y_AXIS_WIDTH_MAX_PX",
    "Y_AXIS_WIDTH_MAX_RATIO",
    "Y_AXIS_WIDTH_MIN_PX",
    "Y_AXIS_WIDTH_PAD_PX",
    "Y_AXIS_WIDTH_QUANTUM",
    "Y_AXIS_WIDTH_SETTLE_MS",
    "Y_AXIS_WIDTH_SHRINK_DEADBAND",
    "compute_global_x_limits",
    "evaluate_float32_safety",
    "is_grouped_loader",
    "is_lazy_loader",
    "safe_callback",
    "safe_qt_op",
    "widget_alive",
]
