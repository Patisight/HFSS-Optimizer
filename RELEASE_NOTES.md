# HFSS-Optimizer v2.0.0-beta.3 (Early Access)

> **Early Access / Pre-release**: Full Chinese ↔ English bilingual documentation & dashboard language toggle, clean v2 repository layout, and automated GitHub Release packaging.

## What Changed in `v2.0.0-beta.3`
- **Full Bilingual Documentation**: Added `README.en.md`, `CHANGELOG.en.md`, and `CONTRIBUTING.en.md`, aligned Chinese `README.md`, `CHANGELOG.md`, and `CONTRIBUTING.md` with cross-links.
- **Dashboard `EN` / `中文` Switcher**: Added a persistent top-bar toggle (`localStorage`: `hfss-opt-lang`) in `web/index.html` translating UI labels, dropdowns, KPIs, tabs, Smart Selector output, and chart titles cleanly without mutating user JSON or report data.
- **Clean v2 Core & Kairoden Lab Integration**: Multi-version HFSS auto-discovery (`2019R1 → 2026R2`), 3-tier backends (`pyaedt` / `com_script` / `mock_benchmark`), zero-launch `.aedt` parser, 5 pure-`numpy` optimizers (`MOPSO`, `NSGA-II`, `MOEA/D`, `CMA-ES`, `DE`) + Smart Algorithm Selector, AST-safe expression evaluator, and 10 stdio MCP tools.
- **License**: `MIT + NO CLAUDE License (MITNC-1.0)` (`LicenseRef-MITNC-1.0`).

---

## 中文说明（抢先体验版）

> **抢先体验版（Pre-release）**：全面补齐中英双语文档与仪表盘 `EN` / `中文` 一键切换，保持精炼干净的 v2 仓库结构并自动发布 Release 下载包。

### 本版变更（`v2.0.0-beta.3`）
- **全面补齐中英双语文档**：新增 `README.en.md`、`CHANGELOG.en.md`、`CONTRIBUTING.en.md`，将 `README.md`、`CHANGELOG.md`、`CONTRIBUTING.md` 统一为简体中文入口并互链。
- **仪表盘新增 `EN` / `中文` 切换按钮**：`web/index.html` 右上角支持持久化中英文无刷新切换（`hfss-opt-lang`），覆盖所有标签、下拉项、KPI、标签页、智能推荐卡与图表标题，不改写 JSON 与报告原文。
- **核心与插件集成**：支持多版本 HFSS（`2019R1 → 2026R2`）自动探测、三层驱动（`pyaedt` / `com_script` / `mock_benchmark`）、免启动 `.aedt` 解析、5 大纯 `numpy` 算法（`MOPSO` / `NSGA-II` / `MOEA/D` / `CMA-ES` / `DE`）与智能选择、AST 安全表达式求值以及 10 个 stdio MCP 工具。
- **协议**：`MIT + NO CLAUDE License (MITNC-1.0)`（`LicenseRef-MITNC-1.0`）。

## Quick Start / 快速开始

```bash
pip install -r requirements.txt
python -u server.py --port 8790 --open
python -m unittest -v tests/test_hfss_opt_v2.py
```
