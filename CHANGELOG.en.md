# Changelog (English)

[简体中文](CHANGELOG.md) | **English**

## v2.0.0-beta.4 · 2027-01-01 (Early Access · Audit Hardening)
- **No Silent Mock Fallback (`HF-01`)**: When `hfss.project_path` is set, `backend="auto"` fails loudly if real HFSS backends are unavailable instead of falling back to `mock_benchmark`. Every run, report, and UI badge explicitly reports `data_source` (`real_hfss` / `mock_simulation` / `failed`), with a prominent warning banner on mock reports.
- **Read-Only Source Copy & Cross-Process Locks (`HF-02`)**: Default `copy_project_for_run=True` copies `.aedt` files into isolated run dirs with source SHA-256 tracking; PyAEDT sets `remove_lock=False`; atomic locks under `<HFSS_OPT_HOME>/locks/` serialize real solves and protect working copies; explicit `writeback_project(..., confirm=True)` creates a timestamped backup first.
- **Stale Export Rejection (`HF-03`)**: Strictly check `analyze()` and `save_project()` return values, verify exported CSV existence/size/mtime, and validate `Far Fields` + `context` for far-field targets.
- **CSV Frequency Units & Band Guard (`HF-04`)**: Parse CSV frequency header units (`Hz/kHz/MHz/GHz/THz`), convert to `freq_unit`, reject ambiguous multi-column CSVs, fail on empty requested bands, and require explicit `max`/`min`/`mean` aggregation on `freq_range`.
- **Cross-Session Persistent Async Runs (`HF-05`)**: `wait=False` spawns a detached `python -m hfss_opt.worker` subprocess with atomic `state.json`/`meta.json` and heartbeats; `hfss_get_status`/`hfss_stop_optimization` accept `run_id`, survive MCP session exits, support cooperative `stop.flag`, and mark dead PIDs as `interrupted`.
- **Scope & Blind-Review Isolation (`HF-06`)**: Added `project_id`/`owner_member`/`task_id`/`room_type`/`share_with` scoping so reviewers only see explicitly shared/submitted runs.
- **Hard Evaluation Budget (`HF-07`)**: Unified `BudgetExhausted` enforcement across all 5 algorithms (including init loops) so `max_evaluations` is never exceeded.
- **Strict Validation & Failure Persistence (`HF-08`)**: Reject invalid `algorithm`, `backend`, negative budgets, and invalid constraint expressions; always persist `meta.json` + `state.json` (`status="failed"`) on failures with `ok=False`.
- **Repo & CI Governance (`GT-01` / `GT-02`)**: Hardened `.gitignore` (`*.aedt`, `*.aedtresults/`, `.env*`, `*.db*`, `locks/`), added `dev` branch/PR triggers, tracked-file hygiene checks, and strict tag regex validation.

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
