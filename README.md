# CSV Plot (PySide6)

一个基于 PySide6 + pyqtgraph 的高性能交互式数据可视化工具，支持 CSV、MDF 与 BLF格式文件，专为快速加载、浏览和分析时序数据而设计。支持百万级数据点的流畅绘制和多曲线模式。

![软件截图](docs/snapshot1.png)

## 主要特性

### 数据加载与显示
- **多格式支持**: CSV / TXT / Excel / MDF / BLF 及兼容格式
- **MDF 专属**: 枚举类型通道自动映射文本标签、多 Channel Group 聚合
- **BLF 专属**: 搭配 DBC / ARXML 数据库把原始报文解码成信号
- **拖拽加载**: 直接将文件拖拽到窗口中即可加载
- **智能解析**: CSV 自动检测编码、分隔符、标题行/单位行；MDF 自动识别枚举通道
- **大数据支持**: 后台线程加载，进度显示，支持百万级数据点
- **数据质量指示(mdf/blf不支持)**:
  - 🟢 绿色：变化的有效数值
  - 🟡 黄色：无变化的有效数值（常数）
  - 🔴 红色：非有效数值
- **快速浏览**: 双击变量名打开「变量数值表」查看完整数值
- **关键词筛选**: 左栏按变量名 / 单位过滤，空格分隔多个关键词（任一命中即保留），支持 `*`、`?` 通配符，不区分大小写
- **来源筛选**: 漏斗按钮按「测量设备 / 通道」「源节点 / ECU」「报文（CAN）」排除来源；与关键词为「同时满足」关系，支持搜索、显示全部与一键清除
- **编辑器内搜索**: 绘图变量编辑器内嵌搜索框，输入即筛并按命中情况排序；`Enter` 或单击候选添加，再次点击已添加项移除

### 强大的图表功能
- **拖拽式绘图**: 从变量列表拖拽变量到绘图区域即可绘图；默认为“添加”操作，按住 Shift + 拖拽执行“替换”操作
- **绘图变量编辑器**: 可视化编辑曲线顺序、可见性、Legend 名称、样式、系数与偏移量
- **多绘图页**: 页签 ＋（最多 16 页）、双击重命名、×/中键关闭（仅剩一页时 × 置灰、中键提示）、拖动排序；页签右键菜单提供「清空当前页」等操作
- **清空范围**: 页签右键「清空当前页」清空当前页全部子图（有曲线或失效占位时二次确认）；绘图区右键「清除当前子图」或双击中键只清当前子图
- **灵活布局**: 支持多子图网格排列（行列数可配置），可自由调整布局（见顶部菜单）
- **同步缩放**: 所有图表 X 轴自动同步（XLink），支持鼠标交互缩放
- **图例快捷操作**: 点击曲线名切换显示/隐藏；点击色块 ■/□ 调色并调整曲线样式；中键单击删除该曲线
- **曲线迁移**: 
  - 按住图例拖拽到其他图表 = 移动，按住 Alt（macOS ⌥）= 复制；拖回原图即取消
  - Ctrl/⌘ + 左键在图例上多选（再点一次取消），拖动任意一条即整组搬运；长按约 0.3 秒也可拖动
- **曲线暂存区**: 曲线可拖到页签栏右端暂存（`Ctrl + Shift + S` 打开浮窗）；选中被剪切的条目点「退回原图」或右键选择，可带样式回到原页/原图
- **高性能渲染**:
  - 智能降采样（peak 模式保留峰值特征）
  - 交互期间自适应降低样式更新频率
  - 支持百万级数据点流畅绘制
  - 曲线样式自动切换：缩放至细节时自动显示符号点
- **精确控制**:
  - 鼠标滚轮或触摸板双指竖滑缩放 X 轴（以鼠标位置为中心），触摸板双指横滑平移视图
  - macOS 双指张开放大、捏合缩小 X 轴（需在系统设置中启用触控板缩放）
  - 鼠标右键拉选 X 轴范围，自动缩放至该范围（拖动过短时预览带为虚线，松手等同右键单击）；按住 Shift + 鼠标左键框选可缩放至所选范围
  - 绘图区内 Shift + 滚轮与无修饰相同，仍只缩放 X 轴
  - 绘图区内 Ctrl + 滚轮精细缩放 X 轴（每齿 12%），触摸板竖滑连续缩放
  - 鼠标左键拖拽移动视图
  - 双击中键清除单个图表
  - 鼠标放在坐标轴上，Ctrl/Shift + 滚轮缩放特定轴
- **绘图区右键菜单**: 按 X 范围调节 Y 轴、游标选项（单自由 / 单固定 / 双固定 / 关闭，以及显示/隐藏游标数值）、跳转至变量数值表、复制变量名、绘图变量编辑器、调整高度、清除当前子图（「重排子图」与「导出」为顶栏常驻入口，右键菜单不再重复）
- **触摸板扫选**: 按住 Shift 双指横滑，从光标处刷出 X 区间，松手后自动放大
- **坐标轴设置**: 双击坐标轴标签可设置范围
- **时间轴换算**: 点击底部状态栏「x轴」段，设置采样频率（或手写系数）与偏移量，应用后所有已开子图的横轴同步重算

### 游标与交互功能
- **十字游标**: 实时显示当前鼠标位置的 X/Y 坐标值
- **多游标模式**: 单自由游标 / 单固定游标 / 双固定游标
- **多曲线游标**: 在多曲线模式下同时显示所有曲线在当前 X 位置的值
- **MDF 枚举游标**: 枚举通道自动显示文本标签而非原始整数值
- **同步游标**: 多个图表之间的游标位置自动同步
- **交互优化**: 缩放/拖动期间自动禁用游标更新

### 标记与统计分析
- **区间标记**: 在图表上标记感兴趣的数据区间
- **自动统计**: 实时计算标记区域的统计值（最小/最大/平均值/斜率等）
- **标记统计窗口**: 汇总显示所有图表的标记统计信息

### 变量数值表
- **快速访问**: 双击变量名或点击绘图区右键菜单的「跳转至变量数值表」打开
- **冻结列功能**: 支持列冻结，方便对比查看
- **智能高亮**: 选中单元格高亮 + 所在行/列浅蓝高亮
- **XY 散点图**: 选中两列数据可快速绘制散点图
- **同步滚动**: 冻结列与非冻结列保持同步

## 项目结构

```
csv_plot/
├── csv_plot.py                  # 主入口
├── pyproject.toml               # 项目配置与依赖管理
├── uv.lock                      # uv 依赖锁文件
├── README.md
├── .gitignore
├── assets/                      # 图标资源
│   ├── icon.png
│   ├── icon.ico
│   └── icon.icns
├── docs/                        # 文档
│   ├── help.md                  # 帮助文档
│   ├── snapshot1.png            # 截图
│   └── template.yaml            # YAML 模板示例
├── scripts/                     # 打包与维护脚本
│   ├── build_exe_nuitka         # macOS/Linux Nuitka 编译脚本
│   ├── build_exe_pyinstaller    # macOS/Linux PyInstaller 打包脚本
│   ├── build_exe_pyinstaller.bat # Windows PyInstaller 打包批处理
│   ├── build_win.py             # Windows Nuitka 编译脚本
│   ├── csv_plot_pyinstaller.spec # PyInstaller spec 配置
│   ├── packaging_guard.py       # 打包产物校验（依赖 / 资源完整性）
│   ├── fetch_blf_fixtures.py    # BLF / DBC / ARXML 测试样本拉取（含 licenses 清单）
│   ├── generate_build_info.py   # 从 pyproject 生成 _build_info.py（打包期版本注入）
│   └── measure_startup.py       # 启动耗时采样脚本
├── tests/                       # 测试体系（详见 tests/README.md）
│   ├── conftest.py              #   全局环境：offscreen、路径隔离、marker 分层、耗时护栏
│   ├── pytest_lock.py           #   全量测试互斥锁（跨 worktree，占用时退出码 75）
│   ├── fixtures/                #   合成数据工厂 data_factory / waits / bus_data 样本
│   ├── unit/                    #   纯逻辑（无 Qt）
│   ├── component/               #   offscreen 控件级
│   ├── e2e/                     #   真实 MainWindow 冒烟
│   └── perf/                    #   性能护栏用例
└── src/                         # 模块化源码
    ├── __init__.py
    ├── _version.py              # 版本解析：_build_info > pyproject > importlib.metadata
    ├── app/
    │   └── plot_context.py      # PlotContext 服务层（依赖注入）
    ├── core/
    │   ├── config.py            # 全局常量、float32 安全检查
    │   ├── data_types.py        # AutoDetectError / FormatInfo / CurveInfo 数据类型
    │   ├── curve_strategy.py    # 曲线策略（单/多曲线模式切换）
    │   ├── curve_proposal.py    # 模板匹配提案（纯计算，不写配置、不弹窗）
    │   ├── curve_transform.py   # 逐曲线线性变换投影（Factor / Offset）
    │   ├── scheduler.py         # UnifiedUpdateScheduler 防抖调度器
    │   ├── font_cache.py        # 字体缓存（基于 AppSettings）
    │   ├── keyword_match.py     # 变量过滤关键词匹配（子串 + * ? 通配符）
    │   ├── value_format.py      # 数值显示精度（游标标签 / 标记统计共用）
    │   ├── logger.py            # Logger 日志管理器
    │   ├── crash_handler.py     # 未处理异常写崩溃日志（打包版无控制台时的兜底）
    │   ├── gc_guard.py          # worker 线程屏蔽自动 GC（跨线程析构死锁防护）
    │   ├── startup_metrics.py   # 可选启动耗时遥测（默认关闭时零开销）
    │   ├── settings.py          # AppSettings 统一配置管理器 + ConfigKey 枚举
    │   ├── plot_config.py       # PlotSessionConfig / PlotConfig 配置模型
    │   ├── plot_arrange_model.py # 重排子图的纯数据模型
    │   ├── template_models.py   # PlotTemplate / TemplateMetadata 模板数据模型
    │   ├── template_identity.py # 模板跨文件身份匹配引擎（组指纹 + 序列）
    │   ├── group_fingerprint.py # 组指纹构建与相似度（纯函数）
    │   ├── storage.py           # TemplateStorage 模板持久化存储
    │   ├── template_manager.py  # TemplateManager 模板 CRUD 管理
    │   ├── auto_save_manager.py # AutoSaveManager 自动保存与恢复
    │   ├── undo_stack.py        # 撤销 / 重做命令栈（纯逻辑）
    │   ├── export_models.py     # 导出工作台纯数据模型
    │   ├── export_math.py       # 导出单位 / 画布 / 版框与资源预算计算
    │   ├── export_canvas.py     # 由导出快照与偏好构建画布几何
    │   ├── export_settings.py   # 导出偏好 JSON 编解码
    │   ├── export_svg.py        # SVG 根尺寸规范化与安全校验
    │   └── export_png.py        # PNG 元数据解析与规范化
    ├── data/
    │   ├── loader.py            # FastDataLoader CSV 加载 + DataLoadThread 后台线程
    │   ├── excel_loader.py      # ExcelDataLoader Excel 加载（calamine / openpyxl）
    │   ├── base_loader.py       # BaseDataLoader 基础加载器父类
    │   ├── mdf_lazy_loader.py   # MDFLazyLoader MDF4/DAT 按需加载 + LRU 缓存
    │   ├── mdf_attribution.py   # MDF 变量归属提取（纯函数，无 Qt / asammdf 依赖）
    │   ├── blf_loader.py        # BLFLazyLoader BLF 报文扫描分桶 + 按需解码
    │   ├── can_database.py      # CanDatabaseSet DBC / ARXML 语义层（canmatrix）
    │   ├── can_decode.py        # numpy 向量化位段解码（含 float / 补码 / mux）
    │   ├── can_bindings.py      # BLF 数据库池 + 通道绑定配置
    │   ├── can_db_recommend.py  # 数据库组合推荐（贪心集合覆盖，全局 + 按通道）
    │   ├── var_info.py          # 变量信息统一模型（MDF 枚举 / BLF 信号 / 统计）
    │   ├── file_info.py         # 文件级信息（状态栏「文件信息」抽屉数据源）
    │   ├── file_detail.py       # 文件级明细（「文件详情」弹窗数据源）
    │   └── metadata.py          # VarMetadata 数据类 + 有效性分类工具
    ├── utils/
    │   ├── paths.py             # resource_path 资源路径解析
    │   └── platform_setup.py    # 平台初始化（字体/DPI）
    └── ui/
        ├── main_window.py       # MainWindow 主窗口
        ├── main_window_base_manager.py  # MainWindow 基础管理器
        ├── theme.py             # 界面色板与文字层级（网格选择器 / 状态栏抽屉共用）
        ├── action_receipts.py   # 破坏性动作的状态栏回执文案（多入口共用）
        ├── drag_drop.py         # 拖放解析
        ├── drag_visuals.py      # 拖拽视觉统一层（缩略图 / 热点 / 落点覆盖层）
        ├── drop_overlay.py      # 主窗口共享的拖放落点覆盖层
        ├── transfer_broadcast.py # 曲线跨页搬运播报文案
        ├── glyphs.py            # 共享矢量字形库（24×24 逻辑栅格）
        ├── identity_labels.py   # 身份展示文本工具（变量列表 / 编辑器 / 模板共用）
        ├── tooltip_text.py      # 变量名悬停提示文案
        ├── table_dialog.py      # DataTableDialog + PandasTableModel + XYScatterPlotDialog
        ├── table_selection.py   # 表格程序化整行选中（免疫残留修饰键）
        ├── undo_commands.py     # 撤销 / 重做命令与回放器
        ├── variable_list.py     # MyTableWidget 变量列表面板
        ├── variable_actions.py  # 变量操作共享实现（右键菜单 / 变量信息联动按钮）
        ├── mark_stats.py        # MarkStatsWindow 标记统计窗口（扁平表格 + 筛选/排序/导出）
        ├── plot_config_manager.py  # PlotConfigManager 配置协调
        ├── plot_variable_editor.py  # PlotVariableEditorDialog 变量编辑器
        ├── file_loader_manager.py  # 文件加载管理器
        ├── cursor_sync_manager.py  # 游标同步管理器
        ├── layout_manager.py    # 布局管理器
        ├── splash_screen.py     # SplashScreen 启动画面
        ├── dialogs/
        │   ├── help.py          # HelpDialog 帮助文档
        │   ├── layout_grid_selector.py  # LayoutGridSelector 网格布局选择（类 Word 插入表格）
        │   ├── axis.py          # AxisDialog 坐标轴设置
        │   ├── time_correction.py  # TimeCorrectionDialog 时间修正
        │   ├── sheet_selector.py  # SheetSelectorDialog Excel 工作表选择
        │   ├── log_window.py    # LogWindow 日志窗口
        │   ├── variable_info_dialog.py  # VariableInfoDialog 变量信息窗口（全局单例 + 标签累积）
        │   ├── file_detail_dialog.py  # 文件详情窗口（非模态）
        │   ├── variable_picker.py  # 轻量变量选择对话框（占位「替换变量…」专用）
        │   ├── identity_confirm_dialog.py  # 模板身份匹配确认弹窗
        │   ├── plot_arrange_dialog.py  # 重排子图对话框（拖动格位）
        │   ├── can_db_selector.py  # CanDatabaseSelectorDialog 指定 DBC / ARXML（可调优先级）
        │   ├── can_unmatched_dialog.py  # CanUnmatchedDialog 未在数据库中定义的报文 ID
        │   ├── template_editor_dialog.py  # TemplateEditorDialog 模板编辑器
        │   └── template_manager_dialog.py # TemplateManagerDialog 模板管理器
        ├── widgets/
        │   ├── __init__.py
        │   ├── base_manager.py  # 管理器基类
        │   ├── curve_shelf.py   # CurveShelfDialog 曲线暂存区浮窗（跨页搬运）
        │   ├── curve_style_panel.py # 曲线快捷样式面板（编辑器 / 图例共用）
        │   ├── custom_viewbox.py # 信号化 CustomViewBox
        │   ├── plot_widget.py   # PlotWidget 主绘图组件
        │   ├── plot_container.py # PlotContainerWidget 绘图容器
        │   ├── plot_page.py     # PlotPage 页级模型（每页一份网格与视图状态）
        │   ├── plot_tabs.py     # PlotTabsWidget 多页标签栏（可拖动 / 自绘关闭按钮 / ＋）
        │   ├── plot_ui_manager.py # PlotUIManager 绘图 UI 管理器
        │   ├── plot_data_manager.py # PlotDataManager 绘图数据管理器
        │   ├── plot_arrange_commit.py # 重排结果应用到真实 PlotPage
        │   ├── axis_manager.py  # AxisManager 坐标轴管理器
        │   ├── axis_width_solver.py # Y 轴左边缘宽度求解（纯计算，便于单测）
        │   ├── cursor_manager.py # CursorManager 游标管理器
        │   ├── multi_curve_manager.py # MultiCurveManager 多曲线管理器
        │   ├── mark_region_manager.py # MarkRegionManager 标记区域管理器
        │   ├── event_handler.py # EventHandler 事件处理器
        │   ├── scroll_gesture.py # 滚轮 / 触摸板手势归一化
        │   ├── status_drawer.py # StatusDrawer 状态栏上翻抽屉（文件信息 / x 轴 / CAN）
        │   ├── source_filter_popup.py # 来源筛选浮层
        │   ├── var_pane_rail.py # 变量区折叠态细边栏
        │   ├── variable_search_bar.py # VariableSearchBar 绘图变量编辑器内嵌搜索栏
        │   ├── log_viewer.py    # LogViewer 日志查看器
        │   ├── can_db_banner.py # CanDbBanner BLF 数据库三态横幅（CAN 抽屉头部，非阻塞反馈）
        │   ├── chrome_button.py # ChromeButton 平台按钮壳共享基类
        │   ├── ribbon_button.py # 共享图标按钮（bar：图标+文字 / status：纯图标）
        │   └── elided_label.py  # 单行省略标签（完整文本保留在 tooltip）
        └── export/              # 导出工作台
            ├── workbench.py     # 非模态单实例导出工作台外壳
            ├── popover.py       # 浮层宿主（无边框、非模态、单实例开合）
            ├── ribbon.py        # 顶栏（原生按钮壳 + DPR 无关矢量图标）
            ├── canvas_panel.py  # 画布上下文面板（CanvasSpec + 操作意图）
            ├── canvas_view.py   # 独立快照预览视图（棋盘格 / 页面线 / 留白点阵）
            ├── text_scale_card.py # 字号 / 线宽卡片（随画布缩放 + 步进器 + 三档线宽）
            ├── output_panel.py  # 输出参数、资源估算与最近成品入口
            ├── export_controller.py # 导出会话：快照刷新、任务代号与关闭/取消失效
            ├── export_workbench_service.py # 应用级工作台服务（同一存活源复用会话）
            ├── export_change_hub.py # 源变化候选复核（只比较签名，不改快照）
            ├── snapshot_service.py # GUI 线程内的单子图快照捕获
            ├── snapshot_scene.py # 由不可变快照重建的独立图形场景
            ├── renderer.py      # 预览 / PNG / 矢量输出共用的场景绘制器
            ├── style_parity.py  # 图元样式捕获、规范化与逐字段等价校验
            ├── export_worker.py # 导出 worker（编码冻结图像、写临时文件、校验）
            └── file_commit.py   # 同目录暂存、校验与逐文件原子提交
```

## 快速开始

### 系统要求
- Python 3.12 或更高版本
- 支持的操作系统：Windows、macOS、Linux
- pyqtgraph 建议 0.14.0 以上

### 安装步骤

1. **克隆仓库**
   ```bash
   git clone https://github.com/Melon793/csv_plot.git
   cd csv_plot
   ```

2. **安装依赖**（使用 uv）
   ```bash
   uv sync
   ```

   或使用 pip：
   ```bash
   pip install pyside6 pyqtgraph pandas numpy asammdf charset-normalizer ujson openpyxl python-calamine pyyaml python-can "canmatrix[arxml,dbc]"
   ```

3. **运行程序**
   ```bash
   uv run csv_plot.py
   ```

### 打包为独立应用

项目提供了 `scripts/` 目录下的打包脚本，可直接运行。

首先安装 dev 依赖组（含 pytest / nuitka / pyinstaller）：

```bash
uv sync --group dev
```

然后运行对应的打包脚本：

```bash
# PyInstaller（单目录模式，启动快）
bash scripts/build_exe_pyinstaller

# Nuitka（编译为原生可执行文件，性能更高）
bash scripts/build_exe_nuitka

# 打包为独立应用（Windows）
uv run scripts/build_win.py
```

## 测试

项目使用 pytest + pytest-qt + pytest-cov 构建 offscreen 无头测试体系，测试环境自动隔离，不会污染真实用户配置。命令速查、分层设计、新用例编写指南与已知陷阱清单详见 [tests/README.md](tests/README.md)。

## 使用指南

见 [docs/help.md](docs/help.md)

### MDF 文件特别说明

| MDF 特性 | 支持方式 |
|----------|---------|
| 多 Channel Group | 自动聚合 |
| 枚举类型通道 | 自动构建 `{int→text_label}` 映射，绘图和游标显示文本标签 |
| 时间序列 | 自动提取时间通道作为 X 轴（`t` / `time` / `timestamp`） |
| asammdf 兼容 | 支持 7.x 和 8.x 两种 API |

### BLF 文件特别说明

BLF 为 Vector 总线日志格式，只存原始报文，必须搭配 DBC 或 ARXML 数据库才能解码出信号。

| BLF 环节 | 行为 |
|----------|------|
| 首次导入 | 弹出「指定 CAN 数据库」对话框，可多选 DBC / ARXML 并调优先级（同一报文 ID 取靠前的库） |
| 后续导入 | 默认自动复用上次列表（可在对话框里取消勾选）；记忆文件缺失/解不开时仍弹窗并标红 |
| 扫描过程 | 后台线程逐块扫描（可量化进度 + 可取消），**只扫报文不解码信号**，无中间文件 |
| 变量粒度 | 1 个（总线通道, CAN ID）报文桶 = 1 个 Group；信号按帧时间戳对齐，多路复用非本路采样点为缺口 |
| 未匹配的报文 ID | 不生成信号，仅由状态栏 CAN 段与抽屉横幅非阻塞提醒，在抽屉里点「查看」列出明细 |
| 换数据库 | 点状态栏 CAN 段打开抽屉，用「重选数据库…」重绑即可，**不重新扫描报文**，ms 级完成 |
| 错误帧 / 远程帧 | 跳过，不产生采样点 |
| 上限保护 | 报文数超过 3000 万时停止扫描并在状态栏 CAN 段上明示（只扫到的那一段可用） |

当前仅覆盖 CAN / CAN-FD 报文信号；LIN / FlexRay / 以太网对象、ENV/SYS 变量、报文级通道状态（总线负载/ID 计数）、J1939 PGN 与 UDS 诊断帧不在本项目范围内。


## 技术栈

- **PySide6** — 现代化图形界面框架（LGPL 许可）
- **pyqtgraph** — 高性能科学绘图库
- **pandas** — 数据分析库
- **numpy** — 数值计算基础库
- **asammdf** — ASAM MDF 文件解析
- **python-can** — BLF 二进制层读取（`BLFReader`，LGPL-3.0 许可，打包产物内附许可证）
- **canmatrix** — DBC / ARXML 数据库解析（MIT 许可）
- **openpyxl** — Excel (.xlsx) 文件读写
- **python-calamine** — Rust 引擎 Excel 解析（比 openpyxl 快 10-20 倍）
- **charset-normalizer** — 字符编码检测
- **ujson** — 高性能 JSON 处理
- **pyyaml** — YAML 配置解析

## 支持与反馈

如果您在使用过程中遇到问题或有改进建议，欢迎：

- 提交 Issue: [GitHub Issues](https://github.com/Melon793/csv_plot/issues)
- 参与讨论: [GitHub Discussions](https://github.com/Melon793/csv_plot/discussions)
- 给项目点赞: [GitHub Star](https://github.com/Melon793/csv_plot)

## 许可证

本项目采用开源许可证，供学习与研究使用。欢迎自由修改和扩展。

---

**如果这个项目对您有帮助，请给我们一个 Star！**
