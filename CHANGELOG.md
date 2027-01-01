# 更新日志（Changelog）

**简体中文** | [English](CHANGELOG.en.md)

## v2.0.0-beta.4 · 2027-01-01（抢先体验版 · 联合测试加固）
- **杜绝静默模拟回退（`HF-01`）**：指定 `hfss.project_path` 时，`backend="auto"` 在真实 HFSS 不可用时立即报错，绝不回退 `mock_benchmark`；所有运行/报告/UI 明确标注 `data_source`（`real_hfss` / `mock_simulation` / `failed`），模拟报告顶部附带醒目警告。
- **原始工程只读副本与跨进程锁（`HF-02`）**：默认将 `.aedt` 复制至独立运行目录求解并记录源 SHA-256，PyAEDT 设置 `remove_lock=False`；通过 `<HFSS_OPT_HOME>/locks/` 原子锁防止并发修改或冲突求解；提供显式需确认与备份的 `writeback_project()` 辅助函数。
- **求解失败与陈旧数据拦截（`HF-03`）**：严格检查 `analyze()` 与 `save_project()` 返回值，校验导出 CSV 存在性、非空与时间戳，远场目标显式校验 `Far Fields` + `context`。
- **频率单位换算与频段严格判定（`HF-04`）**：解析 CSV 表头单位（`Hz/kHz/MHz/GHz/THz`）并换算到 `freq_unit`，多列 CSV 禁止猜测末列，空频段立即报错，`freq_range` 强制要求显式指定 `max`/`min`/`mean`。
- **跨会话持久异步任务（`HF-05`）**：`wait=False` 启动独立子进程 `python -m hfss_opt.worker` 并原子写入 `state.json`、`meta.json` 与心跳；`hfss_get_status`/`hfss_stop_optimization` 支持 `run_id`，退出 MCP 会话后任务不丢失且支持 `stop.flag` 协作停止与死进程 `interrupted` 检测。
- **角色/项目隔离与盲审保护（`HF-06`）**：支持 `project_id`/`owner_member`/`task_id`/`room_type`/`share_with` 作用域隔离，盲审房间禁止隐式读取未提交的他方运行结果。
- **评估预算硬上限（`HF-07`）**：5 大算法统一引入 `BudgetExhausted` 硬拦截，覆盖初始化与进化阶段，保证绝不突破 `max_evaluations`。
- **参数严格校验与失败落盘（`HF-08`）**：拒绝非法 `algorithm`/`backend`/负预算/非法约束表达式；运行失败时仍落盘 `meta.json` 与 `state.json`（`status="failed"`），`get_run_results` 返回 `ok=False`。
- **仓库与 CI 加固（`GT-01` / `GT-02`）**：扩展 `.gitignore` 屏蔽 `.aedt`/`.aedtresults/`/`.env*`/`*.db*`/`locks/`，CI 覆盖 `dev` 分支、PR、仓库卫生扫描与严格标签校验。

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
