"""Detached background worker for cross-session persistent HFSS-Optimizer runs."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hfss_opt.runner import execute_run_dir


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        sys.stderr.write("Usage: python -m hfss_opt.worker <run_dir>\n")
        return 2
    run_dir = Path(args[0]).resolve()
    res = execute_run_dir(run_dir, is_subprocess=True)
    return 0 if res.get("status") in ("completed", "stopped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
