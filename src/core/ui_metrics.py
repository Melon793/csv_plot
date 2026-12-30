"""绘图外观 / 交互防抖 / 布局尺寸等纯 Python UI 常量（R-15 自 src/core/config.py 拆出）

零 Qt、零第三方依赖：独立导入本模块不得拉起 PySide6 / shiboken6 / numpy / pandas。
本模块不得 import src.core.config，也不导入任何兄弟子模块。
"""

DEFAULT_SHOW_X_AXIS_LABEL = False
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
# VALUE_CACHE_MAX_BYTES 本期未启用（保持 value_cache 128 条结构不变，Phase 2 后候选）
# ---- Y 轴左边缘宽度自适应（列级实测 + 量化/死区，见 tmp/2026-12-02 方案 v2）----
Y_AXIS_WIDTH_MIN_PX = 48        # 基础宽度：吸收实测 4~9% 视图的 48 档（"0.0001" 类）
Y_AXIS_WIDTH_MAX_PX = 160       # 绝对上限：极端数值下优先保绘图区
Y_AXIS_WIDTH_MAX_RATIO = 0.35   # 占列宽比例上限（4 列布局仍留 65% 绘图区）
Y_AXIS_WIDTH_QUANTUM = 8        # 宽度吸附网格（≈一个数字位，实测 8px）
Y_AXIS_WIDTH_SHRINK_DEADBAND = 16  # 收缩死区（≈两个数字位），抑制缩放往返振荡
Y_AXIS_WIDTH_PAD_PX = 2         # 防贴边余量（boundingRect 近似误差）
Y_AXIS_WIDTH_SETTLE_MS = 400    # 静默落地：位移不与手势同帧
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
