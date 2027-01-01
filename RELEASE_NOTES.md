# HFSS-Optimizer v2.0.0-beta.2 (Early Access)

> **Early Access / Pre-release**: Clean v2 repository layout + automated GitHub Release packaging for Kairoden Lab integration.

## Highlights

- **Clean Repository Layout**: Removed legacy v1 files (`algorithms/`, `core/`, `gui_pyqt6.py`, `run_dual_line.py`, `user_config.json*`, old broken tests/scripts) — the repository now contains only the clean, auditable `hfss_opt/` v2 package, `mcp_plugin.py`, `server.py`, `web/index.html`, `kairoden_plugin.json`, and `tests/test_hfss_opt_v2.py`.
- **Multi-Version HFSS Auto-Discovery & 3-Tier Backend**: Automatically discovers Ansys Electronics Desktop installations (`2019R1 → 2026R2`) and lazily selects `pyaedt` (`ansys.aedt.core` ≥ 0.18 or legacy `pyaedt`), `com_script` (`ansysedt.exe -ng -RunScriptAndExit`, no PyAEDT required), or `mock_benchmark`.
- **Zero-Launch `.aedt` Inspector**: Extracts AEDT version, designs, setups, sweeps, ports, and variables in ~5 ms without launching HFSS.
- **5 Built-In Pure-NumPy Optimizers + Smart Selector**: `MOPSO`, `NSGA-II`, `MOEA/D`, `CMA-ES`, and `DE` with Deb feasible-first constraint handling and explainable rule-based `recommend_algorithm()`.
- **Kairoden Lab Optional Plugin Integration**: Ships `kairoden_plugin.json` and stdio MCP server exposing 10 `hfss_*` tools plus an offline dark/light Web dashboard (`127.0.0.1:8790`).
- **License**: `MIT + NO CLAUDE License (MITNC-1.0)` (`LicenseRef-MITNC-1.0`).

## Quick Start

```bash
pip install -r requirements.txt
python -u server.py --port 8790 --open
python -m unittest -v tests/test_hfss_opt_v2.py
```
