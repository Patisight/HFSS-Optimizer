# HFSS-Optimizer v2.0.0-beta.2

> **Kairoden Lab Optional Plugin** · Multi-Version HFSS Auto-Discovery · Zero-Training Pure-NumPy Optimization Suite · MCP + Offline Web Dashboard  
> **License**: [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`)

A lightweight, reliability-hardened electromagnetic (EM) parameter optimization plugin built to work both **standalone** and as an **optional extension for Kairoden Lab** (AI agents orchestrate it directly over stdio MCP without coupling HFSS dependencies into Kairoden Lab core).

## What's New in `v2.0.0-beta.2`

1. **Multi-Version HFSS Auto-Discovery & 3-Tier Backend (`hfss_opt/hfss_backend.py`)**:
   - Auto-detects Ansys Electronics Desktop installations (`2019R1 → 2026R2`) via `HFSS_EXE_PATH`, `ANSYSEM_ROOT*`, `PATH`, Windows Registry, and standard OS paths.
   - Zero import-time crashes: lazily chooses **`pyaedt`** (`ansys.aedt.core` ≥ 0.18 or legacy `pyaedt`), **`com_script`** (`ansysedt.exe -ng -RunScriptAndExit`, works **without** PyAEDT!), or **`mock_benchmark`** (instant offline EM proxy & ZDT benchmarks).
   - Embeds HFSS 2023.1+ gRPC safeguards: immediate `save_project()` after `analyze()` and report-export row verification.
2. **Zero-Launch `.aedt` Project Inspector (`hfss_opt/aedt_parser.py`)**:
   - Extracts AEDT version, designs, setups, sweeps, ports, and design variables/units in ~5 ms without starting HFSS.
3. **5 Built-In Pure-NumPy Optimizers + Smart Algorithm Selector (`hfss_opt/algorithms/`)**:
   - No `pymoo`, `pycma`, `optuna`, or ML training bloat required: **MOPSO**, **NSGA-II**, **MOEA/D** (Tchebycheff / PBI), **CMA-ES** (pure-numpy), and **DE** (`rand/1` + `current-to-best/1`), all with Deb feasible-first constraint handling and LHS initialization.
   - **`recommend_algorithm(spec)`**: Transparent rule-based scoring that returns the top algorithm, clear rationale, runner-ups, and tuned hyperparameters so AI agents can reason and pick intelligently.
4. **Security & Reliability Hardening**:
   - Replaced all `eval()` calls with an AST-whitelisted evaluator (`hfss_opt/safe_expr.py`) supporting dynamic formula bounds and cycle detection.
   - Pure Python stdlib HTTP server (`127.0.0.1` loopback + Origin check, no CORS wildcard, no `FastAPI` / `loguru` / CDN dependencies).
   - Run artifacts stored separately in `HFSS_OPT_HOME` / OS standard user-data directory (`runs/`), keeping the Git repository clean.
5. **Kairoden Lab Plugin Manifest & MCP Server**:
   - `kairoden_plugin.json` + `mcp_plugin.py` expose 10 tools: `hfss_probe_env`, `hfss_inspect_project`, `hfss_list_algorithms`, `hfss_recommend_algorithm`, `hfss_validate_config`, `hfss_list_templates`, `hfss_start_optimization`, `hfss_get_status`, `hfss_stop_optimization`, `hfss_get_results`.

## Quick Start

```bash
# Required: Python 3.10+ and numpy (scipy optional for QMC LHS)
pip install -r requirements.txt

# Launch offline Web dashboard on http://127.0.0.1:8790/
python -u server.py --port 8790 --open

# Run unit tests
python -m unittest -v tests/test_hfss_opt_v2.py
```

### Use as a Kairoden Lab Optional Plugin
In Kairoden Lab → **Settings → Extension Plugins**, enter the path to this folder and click **Add Plugin**, then toggle **Enabled**. Kairoden Lab agents immediately gain access to the `hfss_*` MCP tools, and you can launch/stop the dashboard UI from the plugin card.

## Built-In Case Templates
- `patch_s11_gain` — Microstrip patch S11 + peak gain demo proxy
- `dual_band_stacked_patch` — 3.5 / 5.0 GHz dual-band stacked patch 3-objective case template
- `single_obj_matching` — Coupled continuous single-objective matching
- `zdt1` / `zdt3` — Classic multi-objective benchmarks

## License
Licensed under **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`). Excludes Anthropic, PBC and its affiliates, crawlers, tools, products, and services (including Claude and Claude Code).
