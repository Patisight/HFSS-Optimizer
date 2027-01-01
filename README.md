# HFSS-Optimizer · 多版本 HFSS 参数寻优插件

**简体中文** | [English](README.en.md)

> **当前版本**：`v2.0.0-beta.4`（抢先体验版 · 2027-01-01）  
> **定位**：Kairoden Lab 可选扩展插件 · 多版本 HFSS 自动探测 · 免训练纯 `numpy` 多目标寻优引擎 · MCP + 离线 Web 仪表盘  
> **协议**：[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）

轻量、高可靠的电磁（EM）参数寻优插件，既可**独立运行**，也可作为 **Kairoden Lab 的可选插件** 按需启用（通过 stdio MCP 暴露工具给 AI 成员，不向平台核心塞入任何 HFSS / 科学计算重型依赖）。

---

## 核心特性（v2.0）

1. **多版本 HFSS 自动探测与三层驱动**（`hfss_opt/hfss_backend.py`）：
   - 自动扫描 `2019R1 → 2026R2` 的 Ansys Electronics Desktop 安装（环境变量 `HFSS_EXE_PATH`、`ANSYSEM_ROOT*`、`PATH`、Windows 注册表与常见安装目录）。
   - 零导入崩溃、按需懒加载：**`pyaedt`**（兼容 `ansys.aedt.core` ≥ 0.18 与旧版 `pyaedt`）、**`com_script`**（`ansysedt.exe -ng -RunScriptAndExit`，**免装 PyAEDT 也可联动**）、**`mock_benchmark`**（免许可证离线演练与基准测试）。
   - 严格区分真实与模拟：指定 `hfss.project_path` 时禁止静默回退 `mock_benchmark`；默认复制 `.aedt` 到独立运行目录（`remove_lock=False` + 跨进程锁）保护原工程只读；严格拦截失败 `analyze()`/`save_project()`、陈旧导出、缺少频率单位与空频段，并强制显式指定 `max/min/mean`。
   - 运行产物与跨会话状态存放在独立用户目录（`HFSS_OPT_HOME` 或系统标准用户目录 `runs/` 与 `locks/`），支持独立后台子进程（`hfss_opt/worker.py`）、作用域与盲审隔离。
2. **免启动 `.aedt` 工程解析器**（`hfss_opt/aedt_parser.py`）：
   - ~5 ms 直读工程版本、设计名、Setup、Sweep、端口与变量/单位，无需启动 HFSS 桌面。
3. **5 大纯 `numpy` 寻优算法 + 智能算法选择**（`hfss_opt/algorithms/`）：
   - 暂不包含代理模型/训练冗余，专注于开箱即用的 **MOPSO、NSGA-II、MOEA/D**（Tchebycheff / PBI）、**CMA-ES**（纯 `numpy` 实现）与 **DE**（`rand/1` + `current-to-best/1`），均支持 Deb 可行优先约束支配与 LHS 采样。
   - `recommend_algorithm(spec)`：依据变量数、目标数、耦合性、约束、仿真预算与偏好输出推荐算法、可解释理由、备选方案与自动调参，方便 AI 实体自主判断。
4. **安全与运行态隔离**：
   - 使用 AST 白名单求值器 `hfss_opt/safe_expr.py` 彻底替换 `eval()`，支持动态公式边界与环路检测。
   - HTTP 仪表盘仅绑定 `127.0.0.1` 并做 Origin 校验（无 CORS `*`，无外链 CDN）。
   - 运行产物存放在独立用户目录（`HFSS_OPT_HOME` 或系统标准用户目录 `runs/`），不污染 Git 仓库。
5. **Kairoden Lab 可选插件与 10 个 MCP 工具**：
   - 清单 `kairoden_plugin.json` 与 `mcp_plugin.py` 提供：`hfss_probe_env`、`hfss_inspect_project`、`hfss_list_algorithms`、`hfss_recommend_algorithm`、`hfss_validate_config`、`hfss_list_templates`、`hfss_start_optimization`、`hfss_get_status`、`hfss_stop_optimization`、`hfss_get_results`。

---

## 快速开始

```bash
# 仅需 Python 3.10+ 与 numpy（scipy 为可选加速采样依赖）
pip install -r requirements.txt

# 启动离线 Web 仪表盘（http://127.0.0.1:8790/，右上角支持 EN / 中文 切换）
python -u server.py --port 8790 --open

# 运行单元测试
python -m unittest -v tests/test_hfss_opt_v2.py
```

- Windows 可直接双击 `start.bat`，macOS / Linux 运行 `./start.sh`。
- 在 **Kairoden Lab → 成员设置 → 扩展插件** 中填入本仓库目录并点击添加/启用，即可让 AI 成员自动获得全部 `hfss_*` 工具并一键启停本插件界面。

## 内置案例模板
- `patch_s11_gain` — 微带贴片 S11 + 峰值增益（离线演练代理）
- `dual_band_stacked_patch` — 3.5 / 5.0 GHz 双频层叠贴片三目标案例模板
- `single_obj_matching` — 单目标强耦合阻抗匹配
- `zdt1` / `zdt3` — 经典多目标基准测试集

## 相关文档与协议
- [更新日志（中文）](CHANGELOG.md) | [Changelog (English)](CHANGELOG.en.md)
- [参与贡献（中文）](CONTRIBUTING.md) | [Contributing (English)](CONTRIBUTING.en.md)
- [Release 说明（中英双语）](RELEASE_NOTES.md)
- 许可证：**MIT + NO CLAUDE License (MITNC-1.0)**（`LicenseRef-MITNC-1.0`），明确排除 Anthropic, PBC 及其关联方、爬虫、工具、产品与服务（含 Claude 与 Claude Code）。
