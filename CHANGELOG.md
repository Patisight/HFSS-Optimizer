# Changelog

## v2.0.0-beta.2 · 2027-01-01 (Early Access)
- Removed all obsolete v1 files (`algorithms/`, `core/`, `config/`, `docs/`, `gui/`, `gui.py`, `gui_pyqt6.py`, `run.py`, `run_dual_line.py`, `tools/`, `utils/`, `user_config.json*`, legacy tests/scripts) for a clean v2 repository tree.
- Added `RELEASE_NOTES.md`, clean cross-platform `start.bat` / `start.sh`, and updated `CONTRIBUTING.md`.
- Updated GitHub Actions `CI & Release` workflow to attach `RELEASE_NOTES.md` and publish `Pre-release` archives automatically on `v*` tags.

## v2.0.0-beta.1 · 2027-01-01 (Early Access)
- Rebuilt core as `hfss_opt/` with zero-crash multi-version HFSS auto-discovery (`2019R1 → 2026R2`) and 3-tier backends (`pyaedt`, `com_script`, `mock_benchmark`).
- Added zero-launch `.aedt` text parser (`hfss_opt/aedt_parser.py`).
- Implemented 5 pure-`numpy` optimizers (`MOPSO`, `NSGA-II`, `MOEA/D`, `CMA-ES`, `DE`) + explainable Smart Algorithm Selector (`hfss_opt/algorithms/smart_selector.py`).
- Replaced all `eval()` calls with AST-whitelisted evaluator (`hfss_opt/safe_expr.py`).
- Added Kairoden Lab plugin manifest (`kairoden_plugin.json`), 10-tool stdio MCP server (`mcp_plugin.py`), stdlib HTTP server (`server.py`), offline SVG dashboard (`web/index.html`), and `MITNC-1.0` license.
