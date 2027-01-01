# HFSS-Optimizer v2.0.0-beta.4 (Early Access)

> **Early Access / Pre-release**: Reliability and scientific-credibility hardening release addressing all 8 plugin audit findings (`HF-01`–`HF-08`) plus repository hygiene & CI checks (`GT-01`–`GT-02`).

## What Changed in `v2.0.0-beta.4`
- **No Silent Mock Fallback (`HF-01`)**: Explicit `.aedt` projects never fall back to `mock_benchmark`; every run/report/UI badge carries `data_source` (`real_hfss` / `mock_simulation` / `failed`).
- **Read-Only Copy & Cross-Process Locking (`HF-02`)**: Runs copy `.aedt` into isolated run dirs by default, record source SHA-256, set `remove_lock=False`, and lock via `<HFSS_OPT_HOME>/locks/`.
- **Strict Solve & Export Checks (`HF-03` & `HF-04`)**: Rejects failed `analyze()`/`save_project()`, stale CSVs, ambiguous multi-column exports, missing CSV frequency units, empty bands, and omitted `freq_range` aggregation modes.
- **Cross-Session Worker & Scoping (`HF-05` & `HF-06`)**: `wait=False` spawns detached `python -m hfss_opt.worker` with atomic `state.json`, heartbeats, `stop.flag`, dead-PID detection, and `project_id`/`owner_member`/`room_type`/`share_with` isolation.
- **Hard Budgets & Validation (`HF-07` & `HF-08`)**: Enforces `max_evaluations` strictly across all 5 optimizers, validates all config fields/AST constraints upfront, and persists `status="failed"` cleanly.
- **CI & Hygiene (`GT-01` & `GT-02`)**: Hardened `.gitignore`, added `dev`/PR triggers, tracked-file hygiene checks, and strict tag regex validation.
- **License**: `MIT + NO CLAUDE License (MITNC-1.0)` (`LicenseRef-MITNC-1.0`).

---

## 中文说明（抢先体验版）

> **抢先体验版（Pre-release）**：针对联合审计报告完成全部 8 项插件可靠性加固（`HF-01`–`HF-08`）以及仓库卫生与 CI 治理（`GT-01`–`GT-02`）。

### 本版变更（`v2.0.0-beta.4`）
- **杜绝静默模拟回退（`HF-01`）**：指定 `.aedt` 工程时绝不静默回退 `mock_benchmark`；全部运行、报告与界面显式标注 `data_source`（`real_hfss` / `mock_simulation` / `failed`）。
- **只读副本与跨进程锁（`HF-02`）**：默认复制到独立运行目录求解、记录源 SHA-256、`remove_lock=False`，并通过 `<HFSS_OPT_HOME>/locks/` 原子锁防止并发覆写。
- **求解失败与频段严格拦截（`HF-03` / `HF-04`）**：拦截失败的 `analyze()`/`save_project()`、陈旧导出、模糊多列 CSV、缺少单位表头、空频段与未指定 `max/min/mean` 的频段判据。
- **跨会话任务与盲审隔离（`HF-05` / `HF-06`）**：`wait=False` 启动独立 `python -m hfss_opt.worker`，原子落盘 `state.json` 与心跳、支持 `stop.flag` 与死进程检测，并按项目/成员/审稿角色隔离结果。
- **硬预算与严格校验（`HF-07` / `HF-08`）**：5 大算法绝不突破 `max_evaluations`，严格校验所有配置项与约束表达式，失败状态完整落盘。
- **CI 与仓库卫生（`GT-01` / `GT-02`）**：强化 `.gitignore`、CI 增加 `dev`/PR 触发、仓库卫生扫描与严格标签格式校验。
- **协议**：`MIT + NO CLAUDE License (MITNC-1.0)`（`LicenseRef-MITNC-1.0`）。

## Quick Start / 快速开始

```bash
pip install -r requirements.txt
python -u server.py --port 8790 --open
python -m unittest -v tests/test_hfss_opt_v2.py
```
