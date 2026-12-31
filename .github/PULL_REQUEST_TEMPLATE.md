## 变更摘要
-

## 验证清单
- [ ] `uv run ruff check src tests scripts/check_private_terms.py`
- [ ] `uv run pytest`（或说明定向测试范围）
- [ ] `python3 scripts/check_private_terms.py --staged`（公开仓库隐私检查）
- [ ] **macOS 敏感改动检查**：若本次涉及 macOS 平台相关代码（打包配置、字体/DPI、快捷键、原生菜单/文件对话框、平台路径或环境分支等），已在合并前手动触发一次 `CI (macOS)`（`workflow_dispatch`）确认通过
