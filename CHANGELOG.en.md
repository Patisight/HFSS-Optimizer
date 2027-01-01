# Changelog (English)

[简体中文](CHANGELOG.md) | **English**

## v2.0.0-beta.3 · 2027-01-01 (Early Access)
- **Full Bilingual Coverage**: Added `README.en.md`, `CHANGELOG.en.md`, and `CONTRIBUTING.en.md`, aligned Chinese `README.md` / `CHANGELOG.md` / `CONTRIBUTING.md` with cross-links, and updated `RELEASE_NOTES.md` in both English and Chinese.
- **Dashboard `EN` / `中文` Switcher**: Added a persistent top-bar language toggle (`localStorage`: `hfss-opt-lang`) in `web/index.html` covering all UI labels, dropdowns, KPIs, tabs, Smart Selector box, and chart titles without mutating user JSON or report contents.

## v2.0.0-beta.2 · 2027-01-01 (Early Access)
- Removed all obsolete v1 files (`algorithms/`, `core/`, `config/`, `docs/`, `gui/`, `gui.py`, `gui_pyqt6.py`, `run.py`, `run_dual_line.py`, `tools/`, `utils/`, `user_config.json*`, legacy tests/scripts) for a clean v2 repository tree.
- Added `RELEASE_NOTES.md`, clean cross-platform `start.bat` / `start.sh`, and updated `CONTRIBUTING.md`.
- Updated GitHub Actions `CI & Release` workflow to test Python `3.10–3.13` and attach `RELEASE_NOTES.md` + `.zip` archives automatically on `v*` tags (with `prerelease: true` for pre-release tags).

## v2.0.0-beta.1 · 2027-01-01 (Early Access)
- Rebuilt core as `hfss_opt/` with zero-crash multi-version HFSS auto-discovery (`2019R1 → 2026R2`) and 3-tier backends (`pyaedt`, `com_script`, `mock_benchmark`).
- Added zero-launch `.aedt` text parser (`hfss_opt/aedt_parser.py`).
- Implemented 5 pure-`numpy` optimizers (`MOPSO`, `NSGA-II`, `MOEA/D`, `CMA-ES`, `DE`) + explainable Smart Algorithm Selector (`hfss_opt/algorithms/smart_selector.py`).
- Replaced all `eval()` calls with AST-whitelisted evaluator (`hfss_opt/safe_expr.py`).
- Added Kairoden Lab plugin manifest (`kairoden_plugin.json`), 10-tool stdio MCP server (`mcp_plugin.py`), stdlib HTTP server (`server.py`), offline SVG dashboard (`web/index.html`), and `MITNC-1.0` license.
