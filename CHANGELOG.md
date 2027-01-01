# 更新日志（Changelog）

**简体中文** | [English](CHANGELOG.en.md)

## v2.0.0-beta.3 · 2027-01-01（抢先体验版）
- **全面补齐中英双语**：新增 `README.en.md`、`CHANGELOG.en.md`、`CONTRIBUTING.en.md`，将 `README.md`、`CHANGELOG.md`、`CONTRIBUTING.md` 统一为简体中文入口并互链，重写中英双语 `RELEASE_NOTES.md`。
- **仪表盘新增 `EN` / `中文` 无刷新切换**：`web/index.html` 右上角加入持久化双语切换按钮（`localStorage`: `hfss-opt-lang`），覆盖所有界面文案、下拉项、KPI、标签页、推荐卡与图表标题，不改写用户 JSON 与报告原文。

## v2.0.0-beta.2 · 2027-01-01（抢先体验版）
- 彻底清理全部遗留 v1 文件（`algorithms/`、`core/`、`config/`、`docs/`、`gui/`、`gui.py`、`gui_pyqt6.py`、`run.py`、`run_dual_line.py`、`tools/`、`utils/`、`user_config.json*`、旧测试与脚本），保持干净精炼的 v2 目录结构。
- 新增 `RELEASE_NOTES.md`、`start.bat` / `start.sh` 与新版 `CONTRIBUTING.md`。
- 更新 GitHub Actions `CI & Release` 工作流：在 Python `3.10–3.13` 跑 `tests/test_hfss_opt_v2.py`，并在推送 `v*` 标签时自动发布含 `RELEASE_NOTES.md` 与 `.zip` 的 GitHub Release（预发布自动标 `Pre-release`）。

## v2.0.0-beta.1 · 2027-01-01（抢先体验版）
- 重构核心为 `hfss_opt/`：实现多版本 HFSS（`2019R1 → 2026R2`）自动探测与三层驱动（`pyaedt` / `com_script` / `mock_benchmark`）。
- 新增免启动 `.aedt` 文本解析器（`hfss_opt/aedt_parser.py`）。
- 实现 5 大纯 `numpy` 寻优算法（`MOPSO`、`NSGA-II`、`MOEA/D`、`CMA-ES`、`DE`）与可解释智能算法选择器（`smart_selector.py`）。
- 使用 AST 白名单求值器（`safe_expr.py`）彻底替换所有 `eval()`。
- 新增 `kairoden_plugin.json` 插件清单、10 工具 stdio MCP 服务（`mcp_plugin.py`）、纯标准库 `server.py`、离线 SVG 仪表盘（`web/index.html`）并切换至 `MITNC-1.0` 协议。
