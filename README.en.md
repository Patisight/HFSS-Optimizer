# HFSS-Optimizer · Multi-Version HFSS Optimization Plugin

[简体中文](README.md) | **English**

**Version**: `v2.0.0-beta.4` (Early Access) · **License**: [MITNC-1.0](LICENSE) · **Role**: Optional [Kairoden Lab](https://github.com/Patisight/Kairoden-Lab) plugin

A lightweight electromagnetic (EM) parameter optimization plugin built for AI agents: **primarily designed as an optional extension for [Kairoden Lab](https://github.com/Patisight/Kairoden-Lab)**, exposing safe multi-version HFSS inspection and pure-`numpy` multi-objective optimization over stdio MCP (without coupling HFSS dependencies into Kairoden Lab core).

It also includes a minimal standalone Web dashboard (`server.py`) for local debugging, run monitoring, and report inspection; it is intentionally **not** positioned as a full GUI replacement for commercial EM optimization suites.

---

## Key Features (v2.0)

1. **Multi-Version HFSS Auto-Discovery & 3-Tier Backend (`hfss_opt/hfss_backend.py`)**:
   - Auto-detects Ansys Electronics Desktop installations (`2019R1 → 2026R2`) via `HFSS_EXE_PATH`, `ANSYSEM_ROOT*`, `PATH`, Windows Registry, and standard OS paths.
   - Zero import-time crashes with lazy backend loading: **`pyaedt`** (`ansys.aedt.core` ≥ 0.18 or legacy `pyaedt`), **`com_script`** (`ansysedt.exe -ng -RunScriptAndExit`, works **without** PyAEDT!), or **`mock_benchmark`** (instant offline EM proxy & ZDT benchmarks).
   - Strict scientific credibility guards: explicit `.aedt` projects never silently fall back to `mock_benchmark`; default read-only project copies (`remove_lock=False` + cross-process locks); strict checks on `analyze()`/`save_project()`, stale CSVs, CSV frequency units, empty bands, and explicit `max/min/mean` aggregation.
   - Detached background worker (`hfss_opt/worker.py`), atomic `state.json`/`meta.json`, and caller/reviewer scoping stored under `HFSS_OPT_HOME` (`runs/` & `locks/`).
2. **Zero-Launch `.aedt` Project Inspector (`hfss_opt/aedt_parser.py`)**:
   - Extracts AEDT version, designs, setups, sweeps, ports, and design variables/units in ~5 ms without launching HFSS.
3. **5 Built-In Pure-`numpy` Optimizers + Smart Algorithm Selector (`hfss_opt/algorithms/`)**:
   - Focused on practical optimizers with no surrogate/training bloat: **MOPSO**, **NSGA-II**, **MOEA/D** (Tchebycheff / PBI), **CMA-ES** (pure-`numpy`), and **DE** (`rand/1` + `current-to-best/1`), all with Deb feasible-first constraint handling and LHS initialization.
   - **`recommend_algorithm(spec)`**: Transparent rule-based scoring that returns the top algorithm, clear rationale, runner-ups, and tuned hyperparameters so AI agents can reason and pick intelligently.
4. **Security & Artifact Isolation**:
   - Replaced all `eval()` calls with an AST-whitelisted evaluator (`hfss_opt/safe_expr.py`) supporting dynamic formula bounds and cycle detection.
   - Pure Python stdlib HTTP server (`127.0.0.1` loopback + Origin check, no CORS wildcard, no external CDN).
   - Run artifacts stored separately in `HFSS_OPT_HOME` / OS standard user-data directory (`runs/`), keeping the Git repository clean.
5. **Kairoden Lab Plugin Manifest & 10 MCP Tools**:
   - `kairoden_plugin.json` + `mcp_plugin.py` expose: `hfss_probe_env`, `hfss_inspect_project`, `hfss_list_algorithms`, `hfss_recommend_algorithm`, `hfss_validate_config`, `hfss_list_templates`, `hfss_start_optimization`, `hfss_get_status`, `hfss_stop_optimization`, `hfss_get_results`.

---

## Quick Start

```bash
# Required: Python 3.10+ and numpy (scipy optional for QMC LHS)
pip install -r requirements.txt

# Launch offline Web dashboard on http://127.0.0.1:8790/ (includes EN / 中文 switcher)
python -u server.py --port 8790 --open

# Run unit tests
python -m unittest -v tests/test_hfss_opt_v2.py
```

- Launch via `start.bat` (Windows) or `./start.sh` (macOS / Linux).
- In **Kairoden Lab → Settings → Extension Plugins**, enter the path to this folder, register/enable it, and AI agents immediately receive all `hfss_*` MCP tools with one-click dashboard launch/stop.

## Built-In Case Templates
- `patch_s11_gain` — Microstrip patch S11 + peak gain demo proxy
- `dual_band_stacked_patch` — 3.5 / 5.0 GHz dual-band stacked patch 3-objective case template
- `single_obj_matching` — Coupled continuous single-objective matching
- `zdt1` / `zdt3` — Classic multi-objective benchmarks

## Documentation & License
- [更新日志（中文）](CHANGELOG.md) | [Changelog (English)](CHANGELOG.en.md)
- [参与贡献（中文）](CONTRIBUTING.md) | [Contributing (English)](CONTRIBUTING.en.md)
- [Release Notes (Bilingual)](RELEASE_NOTES.md)
- Licensed under [MITNC-1.0](LICENSE). See [LICENSE](LICENSE) for full terms and conditions.
