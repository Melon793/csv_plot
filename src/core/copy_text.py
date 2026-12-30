"""异步添加状态文案与 BLF 统一文案常量（R-15 自 src/core/config.py 拆出）

零第三方依赖。本模块**不得** import src.core.config（会成环）：动态拼接的截断
文案改由下面两个格式化函数提供，src.core.config 调用它们生成 BLF_TEXT_TRUNCATED*
（那两个常量仍留在 config 本体）。
"""

# 以下为界面文案（已拍板：状态栏持久 pending 数量 + 可选摘要；搜索候选「读取中…」后缀）
PLOT_ADD_PENDING_STATUS_TEXT = "正在读取 {count} 个变量…"
PLOT_ADD_PENDING_STATUS_LABEL_TEXT = "正在读取 {count} 个变量…（{label}）"
PLOT_ADD_SEARCH_PENDING_SUFFIX = " (读取中…)"
PLOT_ADD_BUSY_MESSAGE = "正在读取的变量较多，请稍后再试"
PLOT_ADD_WORKER_UNAVAILABLE_MESSAGE = "读取线程未能启动，本次添加未执行，请稍后重试"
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


def format_blf_truncated_text(max_messages: int) -> str:
    return f"BLF 报文数超过上限 {max_messages:,}，已停止扫描（其余报文不生成信号）。"


def format_blf_truncated_payload_text(max_payload_bytes: int) -> str:
    return (
        f"BLF 报文数据超过上限 {max_payload_bytes // (1024 * 1024)} MB，"
        "已停止扫描（其余报文不生成信号）。"
    )
