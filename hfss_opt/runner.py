"""Thread-safe optimization runner with JSONL/CSV/Markdown persistence & history API."""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from .algorithms import create_optimizer, recommend_algorithm, validate_config
from .hfss_backend import create_backend, probe_environment

logger = logging.getLogger("hfss_opt.runner")


def resolve_runs_dir() -> Path:
    """Store run artifacts separately from Git code (respects `HFSS_OPT_HOME`)."""
    env_home = (os.getenv("HFSS_OPT_HOME") or "").strip()
    if env_home:
        base = Path(env_home).expanduser().resolve()
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "HFSS-Optimizer"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "HFSS-Optimizer"
    else:
        xdg = (os.environ.get("XDG_DATA_HOME") or "").strip()
        base = (Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")) / "hfss-optimizer"
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    return runs


def _write_markdown_report(run_dir: Path, state: dict[str, Any], pareto: list[dict[str, Any]], knee: dict[str, Any] | None) -> str:
    cfg = state.get("config") or {}
    lines = [
        f"# HFSS-Optimizer Run Report · `{state['run_id']}`",
        "",
        f"- **Status**: `{state['status']}`",
        f"- **Backend**: `{state.get('backend', '')}`" + (f" (`{cfg.get('benchmark')}`)" if cfg.get("benchmark") else ""),
        f"- **Algorithm**: `{state.get('algorithm_used', '')}`",
        f"- **Evaluations**: `{state.get('current', 0)} / {state.get('total', 0)}` (cache hits: `{state.get('cache_hits', 0)}`)",
        f"- **Elapsed**: `{state.get('elapsed_sec', 0):.2f}s`",
        f"- **Pareto Count**: `{len(pareto)}`",
        "",
    ]
    if state.get("recommendation"):
        rec = state["recommendation"]
        lines += [
            "## Smart Selector Decision",
            f"- Recommended: **{rec['recommended_name']}** (score `{rec['score']}`)",
            *[f"- {r}" for r in rec.get("reasons", [])],
            "",
        ]
    if knee:
        lines += ["## Recommended Knee / Best Solution", ""]
        lines.append("| Variable | Value | Unit |")
        lines.append("| :--- | :---: | :---: |")
        units = {v["name"]: str(v.get("unit") or "") for v in (cfg.get("variables") or [])}
        for k, v in (knee.get("parameters") or {}).items():
            lines.append(f"| `{k}` | `{v}` | {units.get(k, '')} |")
        lines += ["", "| Objective | Value | Goal | Met |", "| :--- | :---: | :---: | :---: |"]
        for k, o in (knee.get("objectives") or {}).items():
            lines.append(f"| `{k}` | `{o['actual_value']}` | `{o.get('goal', '')}` | {'YES' if o.get('goal_met') else 'NO'} |")
        lines.append("")
    if pareto:
        lines.append("## Pareto Front (Top 15)")
        lines.append("")
        o_names = [o["name"] for o in (cfg.get("objectives") or [])]
        v_names = [v["name"] for v in (cfg.get("variables") or [])]
        lines.append("| # | Feasible | " + " | ".join(o_names) + " | " + " | ".join(v_names) + " |")
        lines.append("| :---: | :---: | " + " | ".join([":---:"] * (len(o_names) + len(v_names))) + " |")
        for idx, p in enumerate(pareto[:15], 1):
            ov = [str(p["objectives"][n]["actual_value"]) for n in o_names]
            vv = [str(p["parameters"][n]) for n in v_names]
            lines.append(f"| {idx} | {'Y' if p.get('feasible') else 'N'} | " + " | ".join(ov) + " | " + " | ".join(vv) + " |")
        lines.append("")
    report_txt = "\n".join(lines)
    (run_dir / "report.md").write_text(report_txt, encoding="utf-8")
    return report_txt


def _write_csv_summary(run_dir: Path, records: list[dict[str, Any]], cfg: dict[str, Any]) -> None:
    if not records:
        return
    v_names = [v["name"] for v in (cfg.get("variables") or [])]
    o_names = [o["name"] for o in (cfg.get("objectives") or [])]
    with (run_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "phase", "feasible", "violation", *v_names, *o_names])
        for r in records:
            w.writerow([
                r.get("index"),
                r.get("phase"),
                r.get("feasible"),
                r.get("violation"),
                *[r["parameters"].get(n, "") for n in v_names],
                *[r["objectives"].get(n, {}).get("actual_value", "") for n in o_names],
            ])


class OptimizationManager:
    """Single-host thread-safe manager for running, monitoring, and inspecting optimizations."""

    def __init__(self, runs_dir: Path | None = None) -> None:
        self.runs_dir = runs_dir or resolve_runs_dir()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",
            "run_id": "",
            "backend": "",
            "algorithm_used": "",
            "current": 0,
            "total": 0,
            "cache_hits": 0,
            "elapsed_sec": 0.0,
            "error": "",
            "result_dir": "",
            "recommendation": None,
            "recent_evals": [],
            "pareto": [],
            "best_knee": None,
            "config": None,
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] == "running"

    def start(self, config: dict[str, Any], wait: bool = False) -> dict[str, Any]:
        errs = validate_config(config)
        if errs:
            raise ValueError("; ".join(errs))

        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError(f"Optimization {self._state['run_id']!r} is already running. Stop it first.")
            req_alg = str(config.get("algorithm") or "auto").strip().lower()
            rec = recommend_algorithm(config) if req_alg == "auto" else None
            alg_used = rec["recommended_id"] if rec else req_alg
            merged = dict(config)
            if rec:
                for k, v in rec["tuned_config"].items():
                    if k not in config or config.get(k) in (None, "", "auto"):
                        merged[k] = v
                merged["algorithm"] = alg_used
            else:
                merged["algorithm"] = alg_used

            backend_name = str(merged.get("backend") or "auto").strip().lower()
            if backend_name == "auto":
                hfss_cfg = merged.get("hfss") or {}
                backend_name = probe_environment(str(hfss_cfg.get("exe_path") or ""))["recommended_backend"] if hfss_cfg.get("project_path") else "mock_benchmark"
            merged["backend"] = backend_name

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            run_id = f"{alg_used}_{ts}"
            run_dir = self.runs_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "config.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

            self._stop_event = threading.Event()
            total_est = int(merged.get("max_evaluations") or (int(merged.get("population_size") or 24) * int(merged.get("n_generations") or 16)))
            self._state = {
                "status": "running",
                "run_id": run_id,
                "backend": backend_name,
                "algorithm_used": alg_used,
                "current": 0,
                "total": total_est,
                "cache_hits": 0,
                "elapsed_sec": 0.0,
                "error": "",
                "result_dir": str(run_dir),
                "recommendation": rec,
                "recent_evals": [],
                "pareto": [],
                "best_knee": None,
                "config": merged,
            }
            stop_ev = self._stop_event

        def _worker() -> None:
            t0 = time.time()
            backend = None
            eval_log = run_dir / "evaluations.jsonl"
            records: list[dict[str, Any]] = []
            try:
                opt = create_optimizer(merged, stop_event=stop_ev)
                backend = create_backend(backend_name, merged.get("hfss") or {}, benchmark=str(merged.get("benchmark") or "patch_dual_obj"))
                backend.connect()

                with eval_log.open("a", encoding="utf-8") as lf:
                    def _cb(cur: int, tot: int, params: dict[str, float], objs: dict[str, Any], phase: str, viol: float, _pred: bool) -> None:
                        rec_row = opt.records[-1]
                        records.append(rec_row)
                        lf.write(json.dumps(rec_row, ensure_ascii=False) + "\n")
                        if cur % 5 == 0:
                            lf.flush()
                        with self._lock:
                            self._state["current"] = cur
                            self._state["total"] = tot
                            self._state["cache_hits"] = opt.cache_hits
                            self._state["elapsed_sec"] = round(time.time() - t0, 3)
                            self._state["recent_evals"].append(rec_row)
                            if len(self._state["recent_evals"]) > 400:
                                self._state["recent_evals"] = self._state["recent_evals"][-400:]

                    pareto = opt.optimize(lambda p: backend.evaluate(p, opt.objectives, opt.units), callback=_cb)
                    knee = opt.pick_best_knee(pareto)

                final_status = "stopped" if stop_ev.is_set() else "completed"
                with self._lock:
                    self._state["status"] = final_status
                    self._state["elapsed_sec"] = round(time.time() - t0, 3)
                    self._state["cache_hits"] = opt.cache_hits
                    self._state["pareto"] = pareto
                    self._state["best_knee"] = knee
                    snap = dict(self._state)

                (run_dir / "pareto.json").write_text(json.dumps({"run_id": run_id, "status": final_status, "pareto": pareto, "best_knee": knee}, ensure_ascii=False, indent=2), encoding="utf-8")
                _write_csv_summary(run_dir, opt.records, merged)
                _write_markdown_report(run_dir, snap, pareto, knee)
                (run_dir / "meta.json").write_text(json.dumps({
                    "run_id": run_id,
                    "status": final_status,
                    "backend": backend_name,
                    "algorithm_used": alg_used,
                    "evaluations": opt.eval_count,
                    "cache_hits": opt.cache_hits,
                    "elapsed_sec": snap["elapsed_sec"],
                    "pareto_count": len(pareto),
                    "best_knee": knee,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                logger.exception("Optimization %s failed", run_id)
                with self._lock:
                    self._state["status"] = "failed"
                    self._state["error"] = f"{type(exc).__name__}: {exc}"
                    self._state["elapsed_sec"] = round(time.time() - t0, 3)
                (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            finally:
                if backend is not None:
                    try:
                        backend.close()
                    except Exception:
                        pass

        self._thread = threading.Thread(target=_worker, name=f"hfss-opt-{run_id}", daemon=True)
        self._thread.start()
        if wait:
            self._thread.join(timeout=120.0)
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if self._state["status"] != "running":
                return {"ok": True, "message": "No active optimization.", "status": self._state["status"]}
            self._stop_event.set()
            run_id = self._state["run_id"]
        return {"ok": True, "message": f"Stop signal sent to {run_id}.", "run_id": run_id}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._state)
            out["recent_evals"] = list(self._state["recent_evals"])
            out["pareto"] = list(self._state["pareto"])
            return out

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        dirs = sorted([d for d in self.runs_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        out: list[dict[str, Any]] = []
        for d in dirs[: max(1, min(int(limit), 100))]:
            meta_p = d / "meta.json"
            if meta_p.is_file():
                try:
                    out.append(json.loads(meta_p.read_text(encoding="utf-8")))
                    continue
                except Exception:
                    pass
            out.append({"run_id": d.name, "status": "unknown", "result_dir": str(d)})
        return out

    def get_run_results(self, run_id: str = "") -> dict[str, Any]:
        rid = (run_id or "").strip()
        if not rid:
            with self._lock:
                rid = self._state["run_id"]
        if not rid:
            runs = self.list_runs(limit=1)
            rid = runs[0]["run_id"] if runs else ""
        if not rid or "/" in rid or "\\" in rid or ".." in rid:
            return {"ok": False, "error": "No optimization run found."}
        run_dir = self.runs_dir / rid
        if not run_dir.is_dir():
            return {"ok": False, "error": f"Run not found: {rid}"}
        pareto_obj = {}
        if (run_dir / "pareto.json").is_file():
            pareto_obj = json.loads((run_dir / "pareto.json").read_text(encoding="utf-8"))
        report_md = (run_dir / "report.md").read_text(encoding="utf-8") if (run_dir / "report.md").is_file() else ""
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").is_file() else {}
        return {
            "ok": True,
            "run_id": rid,
            "result_dir": str(run_dir),
            "status": pareto_obj.get("status", "unknown"),
            "config": cfg,
            "pareto": pareto_obj.get("pareto", []),
            "best_knee": pareto_obj.get("best_knee"),
            "report_md": report_md,
        }
