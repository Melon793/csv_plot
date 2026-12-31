# 测试体系说明（唯一入口）

本文件是 CSV Plot 测试体系的完整文档：快速开始、分层设计、环境隔离机制、新用例编写指南、已知陷阱清单与拓展路线图均集中于此。

## 1. 概览与现状

技术栈：**pytest + pytest-qt + pytest-cov + pytest-xdist + pytest-timeout**，`QT_QPA_PLATFORM=offscreen` 无头运行，三层金字塔组织（unit / component / e2e）。

| 层 | 文件数 | 测试函数定义数 | 状态 |
|---|---|---|---|
| unit（纯逻辑，无 Qt） | 85 | 1699 | 稳定运行 |
| component（offscreen 控件级） | 200 | 2884 | 稳定运行 |
| e2e（主窗口冒烟） | 46 | 413 | 稳定运行 |
| perf（性能护栏，默认 skip） | 1 | 2 | 按需 `RUN_PERF=1` |
| **合计 / 全量（含 parametrize 展开）** | **332** | **4998 定义** | **`6091 passed, 5 skipped, 2 xfailed`（~133s，默认并行 `-n auto` 封顶 6 worker）** |

> 上表为 **2026-12-30 基线实测（`main @ 786d53c`，macOS arm64 / offscreen / Python 3.14.8，`-n auto --dist loadfile`）**；
> 文件数与 `test_` 函数定义数按 AST 统计（不含 parametrize 展开），全量结果为 `CSV_PLOT_TEST_LOCK_WAIT=60 uv run pytest -q` 实测 **6091 passed, 5 skipped, 2 xfailed / 132.63s**。
> **改数字时请重跑，别顺手上调。**
> 历史里程碑：2026-12-10 为 `5159 passed / ~98s`；2026-11-22 为 `2924 passed`（串行 ~135s / 并行 ~33s）；
> 2026-10-30 为 1748 例；2026-09-22 为 1126 例；Phase 1 快照为 214 例。

覆盖率现状（历史快照：`--cov=src`，**2026-10-30 实测，待重跑刷新**）：

> 注：下表百分比为 2026-10-30 快照；此后 `core/scheduler.py`、`ui/widgets/log_viewer.py`、`ui/plot_variable_editor.py`、`core/variable_data.py` 等模块均已补充直接测试，最新覆盖率需重跑 `--cov=src` 后更新。

- 总体 **79%**（20905 语句 / 4355 未覆盖），较 2026-09-22 的 71%（15910/4671）提升；
- 本版新模块：`plot_tabs` **98%**、`status_drawer` **96%**、`plot_page` **81%**、
  `mark_stats` **78%**、`plot_context` **81%**、`gc_guard` **100%**、`theme` **100%**；
- 已建测试模块的提升：`cursor_manager` 80%（原 55%）、`file_loader_manager` 70%（原 49%）、
  `cursor_sync_manager` 71%（原 48%）、`variable_list` 66%（原 44%）、`layout_manager` 67%（原 60%）、
  `plot_widget` 68%（原 64%）、`main_window` 84%、`excel_loader` 87%、`mdf_lazy_loader` 80%、
  `mark_region_manager` 83%、`font_cache` 67%、`curve_strategy` 51%；
- 满分：`data_types` / `gc_guard` / `plot_config` / `template_models` / `theme` /
  `can_db_banner` / `sheet_selector` / `utils.paths` 均 100%；
- 仍是短板：`time_correction` **21%**（39 语句里 31 未中，只有抽屉侧的间接覆盖）、
  `splash_screen` **38%**（158 语句里 98 未中，已从 15% 提升，缺启动动画与进度分支）、
  `curve_strategy` **51%**（35 语句里 17 未中）、`plot_variable_editor` **54%**
  （474 语句里 218 未中，绝对缺口最大的非表格模块）、`log_viewer` **55%**。
  `table_dialog` 70%（1764 语句里 528 未中）是绝对缺口最大的单文件。


## 2. 快速开始

```bash
# 1. 安装 dev 依赖（pytest / pytest-qt / pytest-cov 均在 dev 组）
uv sync --group dev
```

命令速查（全部实测可用）：

| 命令 | 用途 | 实测结果 |
|---|---|---|
| `uv run pytest -m unit` | 日常开发高频回归（秒级） | 85 文件 / 1699 定义（2026-12-30） |
| `uv run pytest -m "unit or component"` | 提交前自检 | 285 文件 / 4583 定义（2026-12-30） |
| `uv run pytest` | 全量（默认并行，封顶 6 worker） | 6091 passed, 5 skipped, 2 xfailed / ~133s（2026-12-30 实测） |
| `uv run pytest -m "not slow_timing"` | 跳过刻意等待超时线的时序用例 | 更快反馈（仅跳过标有 `@pytest.mark.slow_timing` 的用例） |
| `uv run pytest -m e2e` | e2e 冒烟（含真实主窗口） | 46 文件 / 413 定义（2026-12-30） |
| `uv run pytest --cov=src --cov-report=term-missing` | 覆盖率（含未覆盖行号） | 总体 79%（2026-10-30 历史快照） |
| `uv run pytest -m component -k legend -n 0` | 精准过滤（marker + 关键字；小筛选并行反而慢） | 153 passed / ~3.4s（2026-11 实测） |
| `uv run pytest -n 0` | 串行全量（定位/需要确定性顺序） | 历史参考：2924 passed / ~135s（2026-11-22） |

> 注：本机 `uv` 不在 PATH 时使用绝对路径 `~/.local/bin/uv`，或先将其加入 shell 配置。

### 2.1 并行（xdist）与护栏

`pytest-xdist` 与 `pytest-timeout` 已在 dev 组：`uv sync --group dev` 即可。

**并行口径**（2026-11-22 实测：全量串行 135s → 默认 `-n auto --dist loadfile` 约 33s；
unit 11.9s → 8.4s）。选型结论：

- `addopts` 默认带 `-n auto --dist loadfile`：同文件的用例落在同一 worker，避免
  "同文件内的用例互相踩环境"；调试、需要确定性顺序或小范围过滤（如 `-k` 单关键词）
  用 `-n 0` 覆盖回串行（worker 启动约 2s，小筛选并行反而慢）；
- e2e 并行整体稳定，但**仍有偶发挂起**的历史记录：2026-10-30 的三次并行全量中有 1 次
  4 个 worker 全部 0% CPU 卡住（陷阱 #10 的残余窗口，其中一个 worker 还被重启过），
  重跑即恢复；2026-11-22 多轮并行全量（`-n4` / `-n auto`）均绿。撞到 `--timeout=120`
  报出全线程栈时按该条排查并重跑，不要当成新回归；
- **合成事件修饰键残留（2026-11-22 已修）**：`QTest` 带 Ctrl/Shift 的合成鼠标事件会写入
  应用级修饰键缓存且不 release；`QAbstractItemView.selectRow` 无事件对象时回退读
  `keyboardModifiers()`，残留 Shift 被当成扩选 → 选中为空（xdist 下固定几例随机失败，
  串行顺序恰好不触发）。`tests/conftest.py::pytest_runtest_setup` 每例前用一次 NoModifier
  合成点击复位；产品侧程序化整行选中统一走 `src/ui/table_selection.select_table_row`；
- 本机 10 核（4 性能核）：默认 `-n auto` 已由 conftest 封顶 6（留 4 核余量给
  GUI/编辑器）。同时跑两套全量会互相拖死——现由全量互斥锁强制串行（见 §2.2），
  抢不到锁以退出码 75 快速失败，子集/单例调试不受影响；
- **Windows 基线（2026-11-22，Windows 10 验证机 2 vCPU / Python 3.12.16 / PySide6 6.12.0 /
  pandas 3.1.1，`-n auto` = 2 worker）**：`2921 passed / 4 failed / 1 skipped / 127.2s`。
  4 个失败均为既有平台差异、非 3.12 切换引入：字体更宽导致轴抽屉 485>440、预览行
  459<540（**已于 2026-12-30 通过 `XAxisDrawer._preferred_width()` 自适应宽度修复，待 Windows 复验**）；
  用例硬编码 POSIX 路径（`/Volumes/...` 被归一成 `C:\Volumes\...`，**该用例已从当前代码移除**）；
  `test_new_tab_aligns_anchor_on_creation` 单跑也失败（首可见行 0.0 vs 锚点 0.4，
  疑为切页时视图未完成布局，待查）。skip 1 条为「仅 POSIX：反斜杠是合法文件名字符」。
- **Windows 固定 Python 3.12（mingw64 打包基线）**：仓库 `.python-version` 仍为 3.14，
  Windows 侧用用户级环境变量 `UV_PYTHON=3.12` 覆盖（等价 `--python 3.12`，优先级高于
  `.python-version`；未设置时会按 3.14 同步并在 zstd 上失败）。选择 3.12 的原因：3.13+
  在 `scripts/build_win.py` 里只能走 `--clang`，只有 3.12 走 `--mingw64`；且 3.14 在
  Windows 装不上（`zstd==1.5.7.2` 无 cp314 Windows 轮子，1.5.7.3 已被上游 yank 且
  not thread safe，`uv sync` 会回退源码构建并因缺 MSVC 失败）。Nuitka 打包仍未验证。

**两道护栏**（`pyproject.toml` 的 `addopts` + `tests/conftest.py`）：

| 护栏 | 行为 |
|---|---|
| `--timeout=120 --timeout-method=thread` | 任何用例超 120s 立即中断并打印全线程栈。历史上"永久挂起"（陷阱 #1/#4/#10）从此是**可诊断失败**而不是静默卡死；实测把 `--timeout=0.05` 加到一个 0.3s 用例上，能准确点名 `tests/component/test_table_dialog_close_destroys.py:54` |
| `--durations=20` + `>1s` 点名 | 每轮收尾都列最慢 20 条；另有 `SLOW_TEST_SECONDS = 1.0` 的钩子（`tests/conftest.py`）把超过 1s 的用例红字点名——当前最慢单例 **1.42s**（`test_blf_import_flow::test_a_given_up_restart_clears_the_force_dialog_flags`），已触及点名线；紧随其后的 0.68s（多标签页标记区间域）与 0.42s 仍在余量内。该例是首条超线用例，下轮若继续增长应优先优化 |

> 护栏的"点名"钩子在 xdist 下由控制器汇总各 worker 的报告，只打印一次（已实测）。

### 2.2 并发运行与锁

多个会话/终端同时跑全量时，`-n auto` 的 worker 会叠加（2 套 × 6 = 12 进程抢 10 核），
`--timeout=120` 会把资源饥饿放大成偶发超时失败。现由 `tests/pytest_lock.py` 加一把
**全机互斥锁**（同用户、跨 worktree 生效）：

- **判定"全量"**：无位置参数（走 `testpaths`）、`pytest tests`（参数覆盖 testpaths）、
  `cd tests && pytest` 三种入口都会加锁；显式路径/nodeid 子集、`-k`/`-m`、
  `--collect-only` 一律放行。
- **冲突行为**：默认快速失败，退出码 **75**，stderr 打印持有者 PID / 开始时间 /
  已跑时长 / 命令行，不排队挂住调用方。需要排队：
  `CSV_PLOT_TEST_LOCK_WAIT=60 uv run pytest`。
- **`--lf/--ff/--sw` 不豁免**：上一轮被中断的会话会让 `lastfailed` 几乎包含全集
  （2026-12-10 实测 `--lf` 跑了 220s）。要快速反馈请带子集路径：
  `uv run pytest tests/unit --lf`。
- **重入保护**：持锁会话内再起 pytest（测试内嵌套）会继承 `CSV_PLOT_TEST_LOCK_HELD`
  跳过加锁，不会自死锁。
- **逃生门**：`CSV_PLOT_TEST_NO_LOCK=1`（仅明确知情时）。锁文件不可创建时只告警、
  不阻断测试。
- **返回码速查**：0 全绿 / 1 测试失败 / 3 内部错误 / **75 = 另一会话在跑全量**。

实测（2026-12-10，macOS 10 逻辑核）：

- 全量 A 进行中，裸全量 / `pytest tests` / `cd tests && pytest` 三个入口均在 ≤1s 内以
  退出码 75 结束；`CSV_PLOT_TEST_LOCK_WAIT=5` 等待 5s 后同样 75；
- 同一时段子集与 `--co` 正常运行；A 的 `-n auto` 实际 worker 数 = 6；
- 干净全量：5159 passed / ~98s；
- Windows 10 验证机（Python 3.12）：`tests/unit/test_pytest_lock.py` 24 passed
  （含双进程互斥与等待-获取路径）。

## 3. 目录结构与分层设计

```
tests/
├── conftest.py                  # 全局环境：offscreen、路径隔离、marker 自动分层、>1s 耗时护栏
├── fixtures/
│   ├── data_factory.py          # 合成数据工厂（make_timeseries / write_csv / write_xlsx / write_mdf）
│   ├── main_window_fixture.py   # 共享 MainWindow 夹具（dialog_stubs + argv 隔离 + 1×1 矩阵替身）
│   ├── waits.py                 # 等待工具：wait_until / settle / flush_deferred_deletes / pump
│   ├── bus_data_access.py       # 公开 BLF / DBC / ARXML 样本的定位与完整性校验
│   └── bus_data/                # 公开总线样本 + manifest + licenses（非合成夹具的唯一例外）
├── unit/                        # unit 层：无 Qt 依赖的纯逻辑测试（85 个用例文件）
│   ├── core/                    #   config / plot_config / settings / storage / template_* /
│   │                            #   auto_save / crash_handler / font_family_memo / variable_data
│   ├── data/                    #   loader / excel / mdf / blf / can_* / var_info / file_info …
│   │   ├── conftest.py          #   var_info 共用的合成 loader 夹具（mdf4/mdf3/attr4/attr3/csv）
│   │   └── test_var_info_{mdf,stats,blf}.py  # var_info 用例按数据源分文件
│   ├── ui/                      #   status_drawer_reveal / plot_style_threshold / action_block_reasons
│   └── utils/                   #   paths
├── component/                   # component 层：offscreen + pytest-qt 控件级测试（200 个用例文件）
│   ├── conftest.py              #   plot_factory + legend/表格/变量信息弹窗/main_window 共享夹具
│   ├── _vid_shared.py           #   变量信息弹窗的替身主窗口与等待 helper（非用例文件）
│   ├── _tab_mode_shared.py      #   数值表 tab 模式的 loader 替身（非用例文件）
│   ├── blf_flow_doubles.py      #   BLF 导入流的后台线程 / 对话框替身（非用例文件）
│   └── test_*.py                #   legend / viewbox / 表格 / 游标 / 抽屉 / 多页 / 生命周期
└── e2e/                         # e2e 层：真实 MainWindow 冒烟（46 个用例文件）
    ├── conftest.py              #   dialog_stubs / main_window / loaded_window 夹具 + 清理竞态过滤
    └── test_*.py                #   启动 / 加载绘图 / 状态栏 / 抽屉 / 多页 / 模板恢复 / 窗口几何
```

四层职责与运行策略：

| 层 | 依赖 | 单用例目标耗时 | 运行时机 | marker |
|---|---|---|---|---|
| unit | 无 Qt | < 50ms | 每次保存 / 高频 | `unit` |
| component | offscreen + QApplication | < 1s | 提交前 | `component` |
| e2e | offscreen + 完整主窗口 | < 10s | CI / 发布前 | `e2e` |
| perf | offscreen + benchmark | 秒级 | 按需手动 | `perf` |

**marker 无需手写**：`tests/conftest.py` 的 `pytest_collection_modifyitems` 按用例所在目录（`/unit/`、`/component/`、`/e2e/`、`/perf/`）自动打 marker，新用例只需放入对应目录。

## 4. 环境隔离机制

由 `tests/conftest.py` 实现，要点如下：

1. **offscreen 先于一切 Qt import**：在模块顶层（import pytest 之前）设置
   `QT_QPA_PLATFORM=offscreen` 与 `QT_LOGGING_RULES=qt.qpa.fonts=false`，
   保证无头 CI 环境可运行且屏蔽字体告警。
2. **路径注入**：`CSV_PLOT_CONFIG_DIR` / `CSV_PLOT_LOG_DIR` 指向会话级临时目录
   （`tempfile.mkdtemp(prefix="csv_plot_test_")`），配合 `src/core/settings.py::_get_config_dir()`
   与 `src/core/logger.py::_get_log_dir()` 的环境变量候选链，测试不会读写真实用户配置与日志。
3. **单例隔离**：`app_settings` fixture 在每个用例前后调用 `AppSettings._reset_for_tests()`，
   防止 QSettings 单例状态跨用例泄漏。
4. **会话级 QApplication**：`qapp` fixture 复用全局唯一实例（`QApplication.instance()`），
   pytest-qt 的 `qtbot` 依赖它；不要在用例内另行创建 QApplication。
5. **原生偏好隔离**：`AppSettings._migrate_from_v0()` 读旧版偏好用的是
   `QSettings("CSVPlot", "AutoSave"/"LogWindow"/"TemplateMenu")`。该形态在 macOS 上
   固定走 CFPreferences（`setDefaultFormat` / `setPath` 对它都无效，实测 `fileName()`
   仍落在 `~/Library/Preferences/com.csvplot.*.plist`），于是每个测试会话新建的临时
   `app.ini` 会被灌进开发者真机偏好（`auto_save/enabled`、`template/last_id`、
   `log_window/geometry`、`font/mono_name`）。`_isolate_v0_migration_source` 会话夹具
   把这一形态重定向到会话临时目录下的空 ini；显式 `(path, format)` 形态
   （AppSettings 自己的 ini）原样放行，迁移逻辑照旧执行。

## 5. 编写新测试指南

### 5.1 unit 层模板

纯逻辑、零 Qt import，数据一律来自合成工厂 `tests/fixtures/data_factory.py`：

```python
# tests/unit/data/test_xxx.py
from tests.fixtures.data_factory import make_simple_rows, write_csv

def test_something(tmp_path):
    csv = write_csv(
        tmp_path / "demo.csv",
        header=["time", "speed", "rpm", "flag"],
        units=["s", "km/h", "rpm", "-"],
        rows=make_simple_rows(20),
    )
    ...
```

工厂能力：`make_timeseries`（固定种子正弦 + 可选窗口外极值注入，用于 Y 轴范围类断言）、
`write_csv`（可控表头/单位行/分隔符/编码/描述行）、`make_simple_rows`（含常量列与非常量列）。
**禁止**依赖 `data/` 下的大文件作为夹具。

### 5.2 component 层模板

使用 `tests/component/conftest.py` 的 `plot_factory` fixture：它会构造可独立绘图的
`DraggableGraphicsLayoutWidget`，并自动注入三层替身：

- `FakePlotContext`：最小 PlotContext 替身（value_cache / loader / _enum_text_maps /
  request_mark_stats_refresh），使绘图主路径脱离 MainWindow 可运行；
- `FakeLayoutManager`：layout_manager 替身（drop/拖拽路径所需方法均 no-op）；
- `FakeHost`：伪宿主窗口，使 `self.window().layout_manager` 可解析（真实应用中
  window() 为 MainWindow，不暴露该属性）。

```python
# tests/component/test_xxx.py
def test_drop_behavior(plot_factory, qapp, monkeypatch):
    dst = plot_factory()          # 默认注入 a/b/c 三列小 DataFrame
    ...
```

参考实现：`test_legend_drop.py`（QDropEvent 构造 + 拖拽注册表登记 + `silent_dialogs`
fixture 用 monkeypatch 替换 QMessageBox 静态方法）。

### 5.3 Qt 事件时序规范

- **禁止** `time.sleep` 硬等待，一律 `qtbot.waitSignal` / `qtbot.waitUntil`；
- **禁止新增固定 `pump(大值)`**：`pump(ms)` 只等钟表不等条件，是本次优化削掉的主要
  虚耗（单文件曾靠 4 处 `pump(600)` 白等 2.4s）。改造/新增用例按 `tests/fixtures/waits.py`
  的选型顺序来：`wait_until(条件)` > `settle()` / `flush_deferred_deletes()` > `pump()`；
  确需 `pump` 时留 3× 余量并在注释里写清"为什么没有可观测条件"；
- **`deleteLater` 的落地口径**：用例不跑 `app.exec()`，`processEvents()` 不消费
  `DeferredDelete`；要让窗口真正析构必须 `flush_deferred_deletes()`（内部
  `sendPostedEvents(None, DeferredDelete)`）。反过来，若后面还要读 C++ 对象，
  就只能 `settle()`——flush 会把对象删掉；
- 范围类断言（viewRange / autoRange）前先 `app.processEvents()` 或
  `qtbot.waitUntil(lambda: vb.targetRange() != old)`，避免读到挂起的 autoRange 状态
  （Y 抖动根因分析中 paint 阶段才消费挂起标志的教训）；
- 拖拽/鼠标用例基于控件自身坐标构造事件（参考 `_drop_legend` 辅助函数），不用绝对屏幕坐标。

### 5.4 隐私红线：不得写入真实标识

本仓库是**公开仓库**，测试与夹具里不得出现真实的内网主机/共享盘名、客户与 OEM/供应商名、
项目号、机型/软件代号，以及本机用户名路径（含 `file:///Users/…` 引用）。需要"现场实测串"
时只取结构、不取字面量——用 `fileserver` / `team-share` / `PRJ-0000-00` / `Demo` / `ENG01`
这类合成标识符，仅保留断言真正依赖的结构特征（UNC 两层前导、空格、`=`、`_`、反斜杠）。

合成夹具是默认路径：测试数据一律来自 `tests/fixtures/data_factory.py`，**禁止**从 `data/`
目录抄真实文件名当夹具（`data/` 本身已被 gitignore，泄漏通道是源码字面量）。

检查方式：提交前跑 `python3 scripts/check_private_terms.py --staged`（字面量清单 +
结构型模式双路；本地词表位于被 gitignore 的 `.opencode/privacy/`，缺清单时默认
报错退出码 2 而非静默放行，跨 worktree 会自动经 `git-common-dir` 定位主仓词表；
公开 CI 无词表时显式加 `--structural-only`）；改写历史或推送远端前跑 `--all`。

> **盲区（会给出假的"干净"）**：检查器各模式底层都是 `git grep`，**未跟踪文件对它不可见**。
> 新增测试文件在 `git add` 之前跑 `--staged` 一定放行。正确姿势二选一：
> ① 先 `git add -N <新文件>` 再 `--tree HEAD`，扫完 `git reset -q -- <新文件>`；
> ② 先真实 `git add` 再 `--staged`。只要本轮有新建文件，就必须走这两条之一。

### 5.5 断言要求：零断言用例视为缺陷

用例名承诺的验证必须真的落在断言里，否则它是恒真的假绿：

- **名字说"会到达 / 会保持 / 会一致"，就必须有对应断言**。只调用一次构造函数就
  结束的用例（名称像 `..._parity` / `..._arrives` / `..._falls_through`）在下游行为
  被破坏时仍恒绿。判据：把被测行为改坏，这条用例必须变红。
- **"不抛异常即为通过"要在名字里说清楚**（`..._does_not_raise` / `..._is_ignored` /
  `..._is_swallowed`）：这类用例的隐含断言是"没有未捕获异常"，本身合法；但一旦
  名字承诺的是一个**正向结果**，就必须补正向断言。
- **正向对照不可省**：只测"坏路径不崩"的用例要配一条"好路径确实生效"的断言，
  否则回调整体退化成 no-op 时它照样绿。
- 校验手段：`tmp/` 下按 AST 扫一遍本地辅助函数展开后的有效断言（含
  `qtbot.waitUntil`——它失败时抛 `TimeoutError`，等价于断言）。

## 6. 已知陷阱清单

| # | 现象 | 根因 | 规避 |
|---|---|---|---|
| 1 | 独立 plot widget 测试在 offscreen 下**永久挂起** | 未注入 `plot_context` 时 `get_value_from_name` 返回 None → `QMessageBox.warning` 模态弹窗无显示器永不返回 | 必须使用 `plot_factory`（自动注入 FakePlotContext）；新路径若弹窗，用 monkeypatch 替身 |
| 2 | dropEvent 测试**段错误（SIGSEGV）** | PySide6 事件不持有 QMimeData 所有权，临时构造的 mimeData 被 GC 后事件访问悬垂指针 | 模块级列表保活（见 `test_legend_drop.py::_keep_alive`） |
| 3 | 默认值断言**偶发失败** | 会话内共享同一测试配置目录，ini 持久化使前面的用例改写了默认值 | 断言默认值前显式 `settings.set(...)` 置位；涉及持久的用例互相不要依赖顺序 |
| 4 | 用例卡死在**任何模态对话框** | QMessageBox / QFileDialog 在 offscreen 下阻塞等待用户输入 | 统一 monkeypatch 静态方法为记录器替身（参考 `silent_dialogs` fixture） |
| 5 | e2e 构造 MainWindow 时**把 pytest 参数当数据文件加载** | `MainWindow._handle_cli_args` 读取 `sys.argv[1:]`，pytest 的命令行参数被当作文件路径，弹模态框永久阻塞 | `main_window` 夹具构造前 `monkeypatch.setattr("sys.argv", [...])` 重置 |
| 6 | e2e 用例后**随机出现不相关用例失败/报错** | 加载链路调度的 `QTimer.singleShot` 延迟回调在窗口销毁后触发，槽函数异常经 `sys.excepthook` 进入 pytest-qt 异常池，被错误归因给其他用例 | `e2e/conftest.py` 的 `main_window` 夹具包装 `sys.excepthook` 过滤已知清理竞态（`_KNOWN_TEARDOWN_RACE_MARKERS`）；收尾先 `qtbot.wait` 排空定时器再 close。**新撞到的回调优先在源码侧收口**（延迟回调先问 `_widget_alive`，见 `layout_manager.py` 与 `test_xlink_sync_dead_containers.py`）：往 marker 里加名字实测无效——`monkeypatch` 自身还原钩子的 teardown 更晚，过滤器会提前失效 |
| 7 | pyqtgraph 范围/autoRange 断言与预期不符 | `vb.state` 中的值是 numpy float，`is True` 断言必败；auto-range 重算依赖宿主窗口 show（有效视图尺寸非零） | 断言用 `bool(...)`；需要真实布局计算的夹具必须 `widget.window().show()` |
| 8 | 临时诊断脚本中 monkeypatch 类方法**污染后续用例** | 直接改 `ClassName.method` 而不走 pytest monkeypatch，不会自动还原 | 一律用 `monkeypatch.setattr(Class, "method", ...)`；诊断脚本用后即删 |
| 9 | 合成 Enter 事件**段错误（SIGSEGV，exit 139）** | `QEvent(QEvent.Type.Enter)` 会被 `QWidget::event` 按 `QEnterEvent` 做 static_cast 读字段，裸事件没有那些字段；`HoverEnter` 同理（按 `QHoverEvent` 转）。实测 offscreen 投 Enter、cocoa 投 HoverEnter 都直接崩进程（exit 139） | 投 `QtGui.QEnterEvent(local, scene, global)`；`Leave` 不做转换，裸 `QEvent` 仍然安全 |
| 10 | 全量 e2e/component **偶发永久挂起或段错误**（`-q` 下撞到，`-v` 下像"跑完了"） | pytest-qt 的 `WaitSignal` 在 Python 侧开嵌套 `QEventLoop.exec()`（`pytestqt/wait_signal.py:26`），其间 Shiboken 的 `mainThreadDeletionHandler` 等一把别的线程持有的锁 → 死锁。**崩与挂是同一条根因的两个落点**：自动分代回收在 worker 线程执行时，会把主线程创建的 `QObject` 包装器拿到 worker 上析构（分代堆是进程级的，**不需要**worker 持有 Qt 引用）；锁序成环就是整窗冻结，抢锁没成环就在主线程定时器链表留下悬垂节点、由下一个事件循环踩中 → 段错误固定停在 `QTimerInfoList::activateTimers` | **根治已落地**：`src/core/gc_guard.no_autogc()` 包住 worker 窗口（`DataLoadThread.run()` 整段、`VarInfoWorker` 按单条任务），窗口内禁自动回收、退出时若 gen-0 越阈值用 `freeze()+unfreeze()` 清零且不做任何析构；护栏 `test_worker_no_autogc.py`（`gc.callbacks` 是自动收集唯一可观测点，打桩 `gc.collect` 拦不到）+ `test_load_worker_no_full_gc.py`（钉显式 collect）。定位手法：挂起时 `sample <pid>`，看 worker 线程栈是否出现 `SbkDeallocWrapperCommon → ~QObject` 且在等 GIL、主线程是否 `mainThreadDeletionHandler → QBasicMutex::lockInternal` 在等 Qt 锁。**判断某条线程要不要包窗口的依据是"它是否让被跟踪容器净增长"**：`logging.QueueListener` 线程实测 5 万条日志、145 次自动收集，0 次落在它身上（短命 dict 自己抵消），故不包 |
| 11 | 抽屉里 `QLineEdit.selectAll()` 后**一 pump 事件选区就没了**（`selectionStart/End` 变 `-1`，`selectedText()` 返回空串） | offscreen 弹窗拿不到键盘（stderr 直说 `This plugin does not support grabbing the keyboard`），`processEvents()` 期间补发一次 FocusOut，`QLineEdit` 随之清空选区；cocoa 上实测不会清 | 选区断言在 `selectAll()`/拖选**当拍**做，中间不要 `processEvents()`；要验像素表现就去 cocoa 截图（`tmp/_p02_hover_shot.py`） |
| 12 | 新用例让**全量耗时悄悄涨回去** | 固定 `pump(600)` 这类"等钟表不等条件"的写法最好抄（历史基线 73.5s 里约 3/4 是这类虚耗） | 按 §5.3 的选型顺序写等待；收尾的 `>1s` 点名与 `--durations=20` 会当场暴露新增慢例 |
| 13 | 测试结果**依赖开发者的本机偏好**（同一份代码在别人机器上挂，或 CI 与本机行为不一致） | v0 偏好迁移读 `QSettings("CSVPlot", *)`，该形态在 macOS 上固定走 CFPreferences，`setDefaultFormat` / `setPath` 都改不动（实测 `fileName()` 仍落在 `~/Library/Preferences/com.csvplot.*.plist`），会把真机的 `auto_save/enabled`、`template/last_id`、`log_window/geometry`、`font/mono_name` 灌进测试会话新建的临时 `app.ini` | `tests/conftest.py` 的 `_isolate_v0_migration_source` 会话夹具把 `(org, app)` 形态重定向到会话临时目录的空 ini；今后新增 `QSettings(org, app)` 读法时同样要纳入隔离 |
| 14 | 用例**恒绿**：被测行为改坏了它也不报 | 零断言用例（函数体只有一次构造调用，无 `assert` / `pytest.raises` / 辅助断言），名字却承诺了一个正向结果 | 按 §5.5 补正向断言与反向验证：把被测行为改坏，用例必须变红 |

## 7. tmp/ 脚本转正流程（五步法）

历史经验：`tmp/` 下的 offscreen 验证脚本是最有价值的测试资产来源，但**不能直接搬运**。
`tmp/` 现已改为按日期归档且被 gitignore，下表提到的脚本在仓库中已不可见、仅作历史记录；
其中已转正的能力见「状态」列的 ✅ 项，其余如需追溯请查 git 历史。标准转正流程：

1. **依赖审计**：grep 脚本对分支特定模块（如 `viewbox_state_compat`、`batched_xlink`）的引用，仅在当前分支存在的才可转正；
2. **API 核对**：对照当前分支现行语义（如 legend 拖拽"默认移动 / Ctrl 复制 / Shift 忽略"），基于旧设计的脚本须按现行语义重写；
3. **试跑识别挂起**：先在 pytest 环境跑一遍，快速暴露 QMessageBox 阻塞类挂起（用 faulthandler 定位）；
4. **重构 + 加断言**：`check()` 打印改为 `assert`；模态框替换身；按第 5 节模板组织；
5. **全量验证**：`uv run pytest -q` 全绿 + `ruff check tests/` 无告警。

### 待转正高价值脚本清单

| 脚本 | 建议目标 | 断言要点 | 状态 |
|---|---|---|---|
| `tmp/verify_freeze_restore_e2e.py` | `component/test_y_freeze.py` | setXRange 后 `autoRange[1]` 保持 True；冻结期 Y 不重算；恢复后 Y 重算正确（7 项断言） | ⚠️ 依赖 `viewbox_state_compat`（perf 分支），已按现行语义改写为 `test_y_autorange.py`；冻结/恢复细节待 perf 合流后补 |
| `tmp/verify_yrange_jitter_claims.py` | `component/test_y_freeze.py` | 可见段 Y 范围数值断言（约 38.71~61.29） | 待转正（依赖可见段重算语义） |
| `tmp/verify_ownership_inversion.py` | `component/test_xlink_sync.py` | XLink 级联下交互所有权归属 | 部分覆盖：`test_viewbox_zoom.py` 已有 XLink 同步用例，级联所有权待补 |
| `tmp/verify_reload_y_visibility.py` | `component/test_plot_widget.py` | reload 后 Y 轴可见性 | 待转正 |
| `tmp/verify_incremental_marks.py` | `component/test_mark_region.py` | 增量区间标记 | 待转正 |
| `tmp/verify_box_zoom_prod_aligned.py` | `component/test_plot_widget.py` | 框选缩放与生产行为一致 | ✅ 已按现行语义改写为 `test_viewbox_zoom.py` 框选用例（原脚本依赖 `batched_xlink`） |
| `tmp/test_template_conflict_choice.py` | `e2e/test_template_roundtrip.py` | 模板冲突选择路径 | 待转正 |

`diagnose_*` / `trace_*` / `watch_*` / `bisect_*` 类一次性诊断脚本不转正，留在 tmp/ 作历史参考。

## 8. 拓展路线图

### 覆盖率短板（e2e 已破冰，剩余为深化项）

| 模块 | 语句数 | 覆盖率 | 破冰/深化途径 |
|---|---|---|---|
| `src/ui/dialogs/time_correction.py` | 39 | **21%** | 唯一仍在 20% 量级的洞：补 `test_time_correction.py`（偏移解析与越界分支） |
| `src/ui/splash_screen.py` | 158 | **38%** | 已从 15% 提升（`test_splash_startup_guard.py`）；剩余为启动动画与进度回调分支 |
| `src/core/curve_strategy.py` | 35 | **51%** | 纯逻辑：补单/多曲线切换与替身降级分支 |
| `src/ui/plot_variable_editor.py` | 474 | **54%** | 绝对缺口 218 行：编辑器增删行/排序/颜色/搜索联动 |
| `src/ui/widgets/log_viewer.py` | 220 | **55%** | 日志窗口过滤/清空/自动滚动 |
| `src/ui/dialogs/axis.py` | 60 | **60%** | 只有打开路径覆盖：补校验与越界分支 |
| `src/ui/widgets/variable_search_bar.py` | 336 | **62%** | 搜索/键盘导航/空结果 |
| `src/ui/layout_manager.py` | 635 | 67% | ✅ 已破冰（60%→67%）；深化拖拽重排与隐藏页脏补建 |
| `src/ui/widgets/event_handler.py` | 184 | 69% | 交互入口分支（框选/双击/中键） |
| `src/ui/plot_config_manager.py` | 272 | 69% | 模板应用失败回退与匹配率提示 |
| `src/ui/table_dialog.py` | 1764 | 70% | 绝对缺口 528 行：tab 模式/冻结列/散点图分支 |
| `src/ui/file_loader_manager.py` | 1341 | 70% | ✅ 已从 49% 提升；深化 reload 错误路径与取消 |
| `src/ui/cursor_sync_manager.py` | 539 | 71% | ✅ 已破冰（48%→71%）；深化链接/解链与恢复路径 |
| `src/ui/main_window.py` | 1174 | 84% | ✅ 已破冰；深化模板菜单/快捷键全集 |

### Phase 3：e2e 从 0 到 1（已完成 ✅ / 剩余项）

- ✅ `test_app_boot.py`：启动 → 主窗口构建 → 初始状态 → 空重载防护；
- ✅ `test_load_and_plot.py`：加载 CSV → 变量列表 → 拖拽绘图 → Ctrl+R/Ctrl+Y 快捷键；
- ✅ 模板恢复：`test_template_restore_range.py`（应用模板后视图对齐数据域）、
  `test_invalid_curve_template.py`（占位进模板的往返不丢不重）、
  `test_plot_tabs_reload_template.py`（多页重载与模板 v2）；
- ✅ reload 全流程：`test_async_load_unlock.py`（加载中解锁）、
  `test_load_failure_state_recovery.py`（失败不清旧数据）、
  `test_plot_tabs_reload_template.py`（隐藏页重载）；
- ✅ 启动冒烟：`test_splash_startup_guard.py`（splash 覆盖率 15%→38%，剩余动画/进度分支）。

### unit / component 补强

- `time_correction`（21%）、`curve_strategy`（51%）、`font_cache`（67%）：src 层遗留空白，
  纯逻辑单元测试即可覆盖；
- `mdf_lazy_loader`（80%）：剩余集中在 asammdf 通道枚举与文件尾解析分支，用合成小型 MDF 补；
- `excel_loader`（87%）：calamine 快路径已覆盖，缺的是 openpyxl 回退与多 sheet 选择分支；
- component：游标管理 `cursor_manager`（916 语句 80%）、区间标记 `mark_region_manager`
  （124 语句 83%）已大幅补强；下一步是 `plot_variable_editor`（474 语句 54%）与
  `table_dialog`（1764 语句 70%，绝对缺口 528 行）。

### Phase 4：护栏与 CI

- ✅ 挂起护栏：`--timeout=120 --timeout-method=thread`（见 2.1，把静默卡死变成可诊断失败）；
- ✅ 耗时护栏：`--durations=20` + `tests/conftest.py` 的 `>1s` 点名钩子；
- ✅ 并行：`pytest-xdist` 默认 `-n auto --dist loadfile`（全量串行 135s → 约 33s；`-n 0` 可覆盖回串行）；
- ✅ 静态检查：`ruff` 已纳入 dev 组并在 `pyproject.toml` 固化（`uv run ruff check src tests scripts/check_private_terms.py`）；
- ✅ 隐私检查器入库：`scripts/check_private_terms.py` 已纳入 Git 跟踪（本地词表仍留 `.opencode/privacy/`，CI 走 `--structural-only`）；
- ✅ GitHub Actions 三平台 CI（统一 Python 3.12 / offscreen）：
  - `.github/workflows/ci.yml`（`push`/`PR` 强门禁）：`lint-and-privacy`（ruff + 结构型隐私检查）+ `ubuntu-latest` / `windows-latest` 单 job 合并跑 `unit` → `component` → `e2e`（互不连坐）；
  - `.github/workflows/ci-macos.yml`（每日定时低峰 + 手动触发）：`macos-15` 单 job 合并跑 `unit` → `component` → `e2e`（避开 macOS arm64 托管池排队超时阻塞主门禁）；
- 覆盖率基线护栏（**待落地**）：计划加 `--cov-fail-under=75` 防回退（2026-10-30 实测总体
  79%，若沿用原计划的 65 只剩 14 点余量、门槛偏松；先确认 CI 平台差异再定值）；
- `pytest-benchmark` 加载/降采样基线，守护滚轮合并节流等历史优化成果；
- 可选：`hypothesis` 属性测试覆盖 loader 边界输入。
