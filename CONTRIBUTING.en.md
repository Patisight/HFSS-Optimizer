# Contributing to HFSS-Optimizer

[简体中文](CONTRIBUTING.md) | **English**

Welcome! Please keep the core lightweight, secure, and compatible with Kairoden Lab's optional plugin architecture.

## Architecture Principles
- **Zero hard coupling to PyAEDT / pymoo / pycma / FastAPI**: Core optimization requires only Python `3.10+` and `numpy`. Optional backends and libraries must load lazily.
- **No `eval()` / `exec()`**: Route all user- or agent-supplied math/constraint formulas through `hfss_opt/safe_expr.py`.
- **Loopback-only HTTP server**: Keep `server.py` bound to `127.0.0.1` with Origin checks and no wildcard CORS.
- **Separate run artifacts from Git**: Store optimization outputs under `HFSS_OPT_HOME` or OS standard user-data directories, never inside tracked folders.
- **Keep bilingual docs/UI in sync**: When updating user-facing documentation or UI copy, update both Chinese and English versions.

## Local Checks

```bash
python -m py_compile server.py mcp_plugin.py hfss_opt/*.py hfss_opt/algorithms/*.py
python -m unittest -v tests/test_hfss_opt_v2.py
```

## License
Contributions are distributed under **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`).
