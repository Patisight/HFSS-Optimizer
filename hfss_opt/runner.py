"""Persistent cross-session optimization runner with scoping, data-source tagging, and detached worker support."""

from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .algorithms import create_optimizer, recommend_algorithm, validate_config
from .hfss_backend import (
    create_backend,
    is_pid_alive,
    probe_environment,
    resolve_backend_name,
    resolve_data_home,
)

logger = logging.getLogger("hfss_opt.runner")
_PKG_ROOT = Path(__file__).resolve().parent.parent
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_DETACHED_FLAGS = (
    (getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | _NO_WINDOW)
    if os.name == "nt"
    else 0
)


def resolve_runs_dir() -> Path:
    """Store run artifacts separately from Git code (respects `HFSS_OPT_HOME`)."""
    runs = resolve_data_home() / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    return runs


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically via temp file + os.replace (with Windows sharing-lock retry)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    last_err: OSError | None = None
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_err = exc
            time.sleep(0.015 * (attempt + 1))
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    if last_err is not None:
        raise last_err


def read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def resolve_scope(explicit: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build caller scope from explicit args and Kairoden Lab environment variables."""
    exp = explicit or {}
    raw_share = exp.get("share_with")
    if isinstance(raw_share, str):
        share_with = [x.strip() for x in raw_share.split(",") if x.strip()]
    elif isinstance(raw_share, (list, tuple, set)):
        share_with = [str(x).strip() for x in raw_share if str(x).strip()]
    else:
        share_with = []
    return {
        "project_id": str(exp.get("project_id") or os.getenv("KAIRODEN_PROJECT") or "").strip(),
        "owner_member": str(exp.get("owner_member") or os.getenv("KAIRODEN_MEMBER") or "").strip(),
        "task_id": str(exp.get("task_id") or os.getenv("KAIRODEN_TASK") or "").strip(),
        "room_type": str(exp.get("room_type") or os.getenv("KAIRODEN_ROOM_TYPE") or "").strip().lower(),
        "share_with": share_with,
    }


def _can_access_run(meta: dict[str, Any], caller_scope: dict[str, Any], *, explicit_id: bool) -> bool:
    c_proj = caller_scope.get("project_id") or ""
    c_mem = caller_scope.get("owner_member") or ""
    c_room = caller_scope.get("room_type") or ""
    if not c_proj and not c_mem and c_room != "review":
        return True
    r_proj = str(meta.get("project_id") or "")
    r_owner = str(meta.get("owner_member") or "")
    r_share = list(meta.get("share_with") or [])
    if "*" in r_share:
        return True
    if c_mem and c_mem in r_share:
        return True
    if c_proj and f"project:{c_proj}" in r_share:
        return True
    if c_room == "review":
        # Blind review isolation: reviewers only see explicitly shared/submitted runs or their own.
        return bool(explicit_id and c_mem and r_owner == c_mem and (not c_proj or r_proj == c_proj))
    if not explicit_id:
        # Implicit "latest" lookup strictly matches caller's project & owner scope.
        if c_proj and r_proj != c_proj:
            return False
        if c_mem and r_owner != c_mem:
            return False
        return True
    # Explicit run_id lookup: allow same project/owner, deny cross-member unshared runs.
    if c_proj and r_proj and r_proj != c_proj:
        return False
    if c_mem and r_owner and r_owner != c_mem:
        return False
    return True


def _data_source_for_backend(backend_name: str, status: str = "") -> str:
    if status == "failed":
        return "failed"
    if backend_name in ("pyaedt", "com_script"):
        return "real_hfss"
    if backend_name == "mock_benchmark":
        return "mock_simulation"
    return "failed"


def _write_markdown_report(run_dir: Path, state: dict[str, Any], pareto: list[dict[str, Any]], knee: dict[str, Any] | None) -> str:
    cfg = state.get("config") or {}
    ds = state.get("data_source") or _data_source_for_backend(str(state.get("backend") or ""), str(state.get("status") or ""))
    lines = [
        f"# HFSS-Optimizer Run Report · `{state['run_id']}`",
        "",
    ]
    if ds == "mock_simulation":
        lines += [
            "> **WARNING — MOCK SIMULATION**: Results below come from an analytical proxy (`mock_benchmark`), "
            "NOT from Ansys HFSS electromagnetic simulation. **Do NOT cite as real EM or paper evidence.**",
            "",
        ]
    elif ds == "failed":
        lines += [
            "> **FAILED RUN**: Optimization did not complete with valid results. Inspect error details below.",
            "",
        ]
    lines += [
        f"- **Status**: `{state['status']}`",
        f"- **Data Source**: `{ds}`",
        f"- **Backend**: `{state.get('backend', '')}`" + (f" (`{cfg.get('benchmark')}`)" if ds == "mock_simulation" and cfg.get("benchmark") else ""),
        f"- **Algorithm**: `{state.get('algorithm_used', '')}`",
        f"- **Evaluations**: `{state.get('current', 0)} / {state.get('total', 0)}` (cache hits: `{state.get('cache_hits', 0)}`, failed evals: `{state.get('failed_evals', 0)}`)",
        f"- **Elapsed**: `{state.get('elapsed_sec', 0):.2f}s`",
        f"- **Pareto Count**: `{len(pareto)}`",
    ]
    if state.get("source_project_path"):
        lines.append(f"- **Source Project (Read-Only)**: `{state['source_project_path']}` (sha256 `{str(state.get('source_sha256') or '')[:16]}...`)")
    if state.get("working_project_path") and state.get("working_project_path") != state.get("source_project_path"):
        lines.append(f"- **Working Copy**: `{state['working_project_path']}`")
    if state.get("error"):
        lines.append(f"- **Error**: `{state['error']}`")
    lines.append("")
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _refresh_liveness(state: dict[str, Any], run_dir: Path | None = None) -> dict[str, Any]:
    """Mark queued/running disk states as `interrupted` if the owning worker PID has died."""
    out = dict(state)
    st = str(out.get("status") or "")
    pid = out.get("pid")
    if st in ("queued", "running") and isinstance(pid, int) and pid > 0 and pid != os.getpid():
        if not is_pid_alive(pid):
            out["status"] = "interrupted"
            if not out.get("error"):
                out["error"] = f"Worker PID {pid} exited before finalizing run."
            if run_dir is not None and run_dir.is_dir():
                atomic_write_json(run_dir / "state.json", out)
                meta = read_json_safe(run_dir / "meta.json", {}) or {}
                meta.update({
                    "run_id": out.get("run_id") or run_dir.name,
                    "status": "interrupted",
                    "error": out["error"],
                    "updated_at": _now_iso(),
                })
                atomic_write_json(run_dir / "meta.json", meta)
    return out


def execute_run_dir(
    run_dir: Path,
    stop_event: threading.Event | None = None,
    on_state: Any = None,
    *,
    is_subprocess: bool = False,
) -> dict[str, Any]:
    """Execute an initialized run directory (shared by sync runner and detached `worker.py`)."""
    cfg = read_json_safe(run_dir / "config.json")
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid or missing config.json in {run_dir}")
    state = read_json_safe(run_dir / "state.json") or {}
    run_id = str(state.get("run_id") or run_dir.name)
    alg_used = str(state.get("algorithm_used") or cfg.get("algorithm") or "auto")
    backend_name = str(state.get("backend") or cfg.get("backend") or "mock_benchmark")
    data_source = _data_source_for_backend(backend_name)
    stop_ev = stop_event or threading.Event()
    stop_flag = run_dir / "stop.flag"
    if stop_flag.is_file():
        stop_ev.set()

    t0 = time.time()
    pid_val = os.getpid() if is_subprocess else state.get("pid")
    state.update({
        "run_id": run_id,
        "status": "running",
        "backend": backend_name,
        "data_source": data_source,
        "algorithm_used": alg_used,
        "pid": pid_val,
        "started_at": state.get("started_at") or _now_iso(),
        "heartbeat_at": _now_iso(),
        "error": "",
        "result_dir": str(run_dir),
    })
    atomic_write_json(run_dir / "state.json", state)
    if on_state:
        on_state(dict(state))

    hb_done = threading.Event()
    state_lock = threading.Lock()

    def _heartbeat_loop() -> None:
        while not hb_done.wait(0.35):
            if stop_flag.is_file():
                stop_ev.set()
            with state_lock:
                state["heartbeat_at"] = _now_iso()
                state["elapsed_sec"] = round(time.time() - t0, 3)
                if stop_ev.is_set():
                    state["stop_requested"] = True
                snap = dict(state)
            try:
                atomic_write_json(run_dir / "state.json", snap)
            except Exception:
                pass

    hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb_thread.start()

    backend = None
    opt = None
    eval_log = run_dir / "evaluations.jsonl"
    try:
        opt = create_optimizer(cfg, stop_event=stop_ev)
        backend = create_backend(
            backend_name,
            cfg.get("hfss") or {},
            benchmark=str(cfg.get("benchmark") or "patch_dual_obj"),
            run_dir=run_dir,
            run_id=run_id,
        )
        backend.connect()
        bmeta = backend.metadata()
        state["data_source"] = bmeta.get("data_source", data_source)
        if bmeta.get("source_project_path"):
            state["source_project_path"] = bmeta["source_project_path"]
            state["source_sha256"] = bmeta.get("source_sha256", "")
            state["working_project_path"] = bmeta.get("working_project_path", "")

        with eval_log.open("a", encoding="utf-8") as lf:
            def _cb(cur: int, tot: int, params: dict[str, float], objs: dict[str, Any], phase: str, viol: float, _pred: bool) -> None:
                if stop_flag.is_file():
                    stop_ev.set()
                rec_row = opt.records[-1]
                lf.write(json.dumps(rec_row, ensure_ascii=False) + "\n")
                if cur % 5 == 0 or cur == tot:
                    lf.flush()
                with state_lock:
                    state["current"] = cur
                    state["total"] = tot
                    state["requested_budget"] = tot
                    state["executed_evals"] = cur
                    state["cache_hits"] = opt.cache_hits
                    state["failed_evals"] = opt.failed_evals
                    state["elapsed_sec"] = round(time.time() - t0, 3)
                    state["heartbeat_at"] = _now_iso()
                    recent = list(state.get("recent_evals") or [])
                    recent.append(rec_row)
                    state["recent_evals"] = recent[-400:]
                    snap = dict(state)
                atomic_write_json(run_dir / "state.json", snap)
                if on_state:
                    on_state(snap)

            pareto = opt.optimize(lambda p: backend.evaluate(p, opt.objectives, opt.units), callback=_cb)
            knee = opt.pick_best_knee(pareto)

        final_status = "stopped" if stop_ev.is_set() else "completed"
        hb_done.set()
        hb_thread.join(timeout=1.5)
        with state_lock:
            state.update({
            "status": final_status,
            "current": opt.eval_count,
            "total": opt.total_budget,
            "requested_budget": opt.total_budget,
            "executed_evals": opt.eval_count,
            "cache_hits": opt.cache_hits,
            "failed_evals": opt.failed_evals,
            "elapsed_sec": round(time.time() - t0, 3),
            "heartbeat_at": _now_iso(),
            "finished_at": _now_iso(),
            "pareto": pareto,
            "best_knee": knee,
        })
            snap_final = dict(state)
        atomic_write_json(run_dir / "state.json", snap_final)
        atomic_write_json(run_dir / "pareto.json", {
            "run_id": run_id,
            "status": final_status,
            "data_source": state["data_source"],
            "pareto": pareto,
            "best_knee": knee,
        })
        _write_csv_summary(run_dir, opt.records, cfg)
        _write_markdown_report(run_dir, state, pareto, knee)
        meta = {
            "run_id": run_id,
            "status": final_status,
            "data_source": state["data_source"],
            "backend": backend_name,
            "algorithm_used": alg_used,
            "evaluations": opt.eval_count,
            "requested_budget": opt.total_budget,
            "cache_hits": opt.cache_hits,
            "failed_evals": opt.failed_evals,
            "elapsed_sec": state["elapsed_sec"],
            "pareto_count": len(pareto),
            "best_knee": knee,
            "project_id": state.get("project_id", ""),
            "owner_member": state.get("owner_member", ""),
            "task_id": state.get("task_id", ""),
            "room_type": state.get("room_type", ""),
            "share_with": list(state.get("share_with") or []),
            "source_project_path": state.get("source_project_path", ""),
            "source_sha256": state.get("source_sha256", ""),
            "working_project_path": state.get("working_project_path", ""),
            "updated_at": _now_iso(),
        }
        atomic_write_json(run_dir / "meta.json", meta)
        if on_state:
            on_state(dict(state))
        return dict(state)
    except Exception as exc:
        logger.exception("Optimization %s failed", run_id)
        hb_done.set()
        hb_thread.join(timeout=1.5)
        err_msg = f"{type(exc).__name__}: {exc}"
        with state_lock:
            state.update({
                "status": "failed",
                "data_source": "failed",
                "error": err_msg,
                "failed_evals": getattr(opt, "failed_evals", 0),
                "elapsed_sec": round(time.time() - t0, 3),
                "heartbeat_at": _now_iso(),
                "finished_at": _now_iso(),
            })
            snap_err = dict(state)
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        atomic_write_json(run_dir / "state.json", snap_err)
        _write_markdown_report(run_dir, state, [], None)
        atomic_write_json(run_dir / "meta.json", {
            "run_id": run_id,
            "status": "failed",
            "data_source": "failed",
            "backend": backend_name,
            "algorithm_used": alg_used,
            "evaluations": getattr(opt, "eval_count", 0),
            "requested_budget": state.get("total", 0),
            "cache_hits": getattr(opt, "cache_hits", 0),
            "failed_evals": getattr(opt, "failed_evals", 0),
            "elapsed_sec": state["elapsed_sec"],
            "pareto_count": 0,
            "error": err_msg,
            "project_id": state.get("project_id", ""),
            "owner_member": state.get("owner_member", ""),
            "task_id": state.get("task_id", ""),
            "room_type": state.get("room_type", ""),
            "share_with": list(state.get("share_with") or []),
            "updated_at": _now_iso(),
        })
        if on_state:
            on_state(dict(state))
        return dict(state)
    finally:
        hb_done.set()
        hb_thread.join(timeout=1.5)
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass


class OptimizationManager:
    """Persistent cross-session manager for running, monitoring, and inspecting optimizations."""

    def __init__(self, runs_dir: Path | None = None) -> None:
        self.runs_dir = runs_dir or resolve_runs_dir()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = {
            "status": "idle",
            "run_id": "",
            "data_source": "",
            "backend": "",
            "algorithm_used": "",
            "current": 0,
            "total": 0,
            "cache_hits": 0,
            "failed_evals": 0,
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
            if self._state["status"] == "running":
                return True
            rid = self._state.get("run_id") or ""
        if rid:
            st = self.get_status(run_id=rid)
            return st.get("status") in ("queued", "running")
        return False

    def start(self, config: dict[str, Any], wait: bool = False, scope: dict[str, Any] | None = None) -> dict[str, Any]:
        errs = validate_config(config)
        if errs:
            raise ValueError("; ".join(errs))

        # Strictly resolve backend BEFORE creating a run (blocks auto->mock on explicit .aedt path!).
        hfss_cfg = dict(config.get("hfss") or {})
        backend_name = resolve_backend_name(
            str(config.get("backend") or "auto"),
            hfss_cfg,
            probe_fn=probe_environment,
        )
        eff_scope = resolve_scope(scope or (config.get("_scope") if isinstance(config.get("_scope"), dict) else None))

        with self._lock:
            if self._state["status"] == "running":
                raise RuntimeError(f"Optimization {self._state['run_id']!r} is already running. Stop it first.")
            req_alg = str(config.get("algorithm") or "auto").strip().lower()
            rec = recommend_algorithm(config) if req_alg == "auto" else None
            alg_used = rec["recommended_id"] if rec else req_alg
            merged = dict(config)
            merged.pop("_scope", None)
            if rec:
                for k, v in rec["tuned_config"].items():
                    if k not in config or config.get(k) in (None, "", "auto"):
                        merged[k] = v
            merged["algorithm"] = alg_used
            merged["backend"] = backend_name

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:19]
            run_id = f"{alg_used}_{ts}"
            run_dir = self.runs_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            total_est = int(
                merged.get("max_evaluations")
                if merged.get("max_evaluations") not in (None, "")
                else (int(merged.get("population_size") or 24) * int(merged.get("n_generations") or 16))
            )
            data_source = _data_source_for_backend(backend_name)
            init_state: dict[str, Any] = {
                "status": "queued",
                "run_id": run_id,
                "data_source": data_source,
                "backend": backend_name,
                "algorithm_used": alg_used,
                "current": 0,
                "total": total_est,
                "requested_budget": total_est,
                "executed_evals": 0,
                "cache_hits": 0,
                "failed_evals": 0,
                "elapsed_sec": 0.0,
                "error": "",
                "result_dir": str(run_dir),
                "recommendation": rec,
                "recent_evals": [],
                "pareto": [],
                "best_knee": None,
                "config": merged,
                "created_at": _now_iso(),
                "heartbeat_at": _now_iso(),
                "pid": None,
                **eff_scope,
            }
            atomic_write_json(run_dir / "config.json", merged)
            atomic_write_json(run_dir / "state.json", init_state)
            atomic_write_json(run_dir / "meta.json", {
                "run_id": run_id,
                "status": "queued",
                "data_source": data_source,
                "backend": backend_name,
                "algorithm_used": alg_used,
                "evaluations": 0,
                "requested_budget": total_est,
                "cache_hits": 0,
                "failed_evals": 0,
                "elapsed_sec": 0.0,
                "pareto_count": 0,
                "updated_at": _now_iso(),
                **eff_scope,
            })
            self._stop_event = threading.Event()
            self._state = dict(init_state)
            stop_ev = self._stop_event

        if wait:
            def _on_state(snap: dict[str, Any]) -> None:
                with self._lock:
                    self._state = snap
            return execute_run_dir(run_dir, stop_event=stop_ev, on_state=_on_state, is_subprocess=False)

        # Spawn detached worker subprocess so async runs survive MCP session exits.
        log_path = run_dir / "worker.log"
        log_fh = log_path.open("a", encoding="utf-8")
        try:
            env = dict(os.environ)
            env["HFSS_OPT_HOME"] = str(self.runs_dir.parent)
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", "-m", "hfss_opt.worker", str(run_dir)],
                cwd=str(_PKG_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                close_fds=(os.name != "nt"),
                start_new_session=(os.name != "nt"),
                creationflags=_DETACHED_FLAGS,
            )
            with self._lock:
                self._state["pid"] = proc.pid
                self._state["status"] = "running"
                snap = dict(self._state)
            # Only overwrite state.json if worker hasn't already transitioned past queued.
            cur_disk = read_json_safe(run_dir / "state.json", {}) or {}
            if cur_disk.get("status") == "queued":
                cur_disk["pid"] = proc.pid
                cur_disk["heartbeat_at"] = _now_iso()
                atomic_write_json(run_dir / "state.json", cur_disk)
                return _refresh_liveness(cur_disk, run_dir)
            return _refresh_liveness(cur_disk or snap, run_dir)
        finally:
            log_fh.close()

    def stop(self, run_id: str = "", scope: dict[str, Any] | None = None) -> dict[str, Any]:
        rid = (run_id or "").strip()
        if not rid:
            with self._lock:
                if self._state["status"] == "running":
                    self._stop_event.set()
                    rid = self._state["run_id"]
        if not rid:
            st = self.get_status(scope=scope)
            if st.get("status") in ("queued", "running"):
                rid = str(st.get("run_id") or "")
        if not rid or "/" in rid or "\\" in rid or ".." in rid:
            return {"ok": True, "message": "No active optimization.", "status": "idle"}
        run_dir = self.runs_dir / rid
        if not run_dir.is_dir():
            return {"ok": False, "error": f"Run not found: {rid}"}
        meta = read_json_safe(run_dir / "meta.json") or read_json_safe(run_dir / "state.json") or {}
        if not _can_access_run(meta, resolve_scope(scope), explicit_id=bool(run_id)):
            return {"ok": False, "error": f"Access denied for run {rid}."}
        with self._lock:
            if self._state.get("run_id") == rid:
                self._stop_event.set()
        (run_dir / "stop.flag").write_text(_now_iso(), encoding="utf-8")
        return {"ok": True, "message": f"Stop signal sent to {rid}.", "run_id": rid}

    def get_status(self, run_id: str = "", scope: dict[str, Any] | None = None) -> dict[str, Any]:
        eff_scope = resolve_scope(scope)
        rid = (run_id or "").strip()
        if rid:
            if "/" in rid or "\\" in rid or ".." in rid:
                return {"status": "unknown", "error": f"Invalid run_id: {rid!r}"}
            run_dir = self.runs_dir / rid
            if not run_dir.is_dir():
                return {"status": "unknown", "run_id": rid, "error": f"Run not found: {rid}"}
            disk = read_json_safe(run_dir / "state.json")
            meta = read_json_safe(run_dir / "meta.json") or {}
            ref = disk or meta
            if not _can_access_run(ref, eff_scope, explicit_id=True):
                return {"status": "forbidden", "run_id": rid, "error": "Access denied: run is outside your scope or not shared with this reviewer."}
            if isinstance(disk, dict):
                return _refresh_liveness(disk, run_dir)
            if meta:
                return _refresh_liveness(meta, run_dir)
            return {"status": "unknown", "run_id": rid, "result_dir": str(run_dir)}

        with self._lock:
            mem = dict(self._state)
            mem["recent_evals"] = list(self._state["recent_evals"])
            mem["pareto"] = list(self._state["pareto"])
        if mem.get("run_id"):
            run_dir = self.runs_dir / str(mem["run_id"])
            disk = read_json_safe(run_dir / "state.json")
            candidate = disk if isinstance(disk, dict) else mem
            if _can_access_run(candidate, eff_scope, explicit_id=False):
                return _refresh_liveness(candidate, run_dir)

        runs = self.list_runs(limit=1, scope=eff_scope)
        if runs:
            latest_id = runs[0]["run_id"]
            disk = read_json_safe(self.runs_dir / latest_id / "state.json")
            if isinstance(disk, dict):
                return _refresh_liveness(disk, self.runs_dir / latest_id)
            return _refresh_liveness(runs[0], self.runs_dir / latest_id)
        return {
            "status": "idle",
            "run_id": "",
            "data_source": "",
            "backend": "",
            "algorithm_used": "",
            "current": 0,
            "total": 0,
            "cache_hits": 0,
            "failed_evals": 0,
            "elapsed_sec": 0.0,
            "error": "",
            "result_dir": "",
            "recommendation": None,
            "recent_evals": [],
            "pareto": [],
            "best_knee": None,
            "config": None,
        }

    def list_runs(self, limit: int = 30, scope: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        eff_scope = resolve_scope(scope)
        dirs = sorted([d for d in self.runs_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        out: list[dict[str, Any]] = []
        cap = max(1, min(int(limit), 100))
        for d in dirs:
            meta = read_json_safe(d / "meta.json")
            if not isinstance(meta, dict):
                st = read_json_safe(d / "state.json")
                if isinstance(st, dict):
                    meta = {
                        "run_id": st.get("run_id") or d.name,
                        "status": st.get("status", "unknown"),
                        "data_source": st.get("data_source", ""),
                        "backend": st.get("backend", ""),
                        "algorithm_used": st.get("algorithm_used", ""),
                        "evaluations": st.get("current", 0),
                        "pareto_count": len(st.get("pareto") or []),
                        "error": st.get("error", ""),
                        "project_id": st.get("project_id", ""),
                        "owner_member": st.get("owner_member", ""),
                        "share_with": list(st.get("share_with") or []),
                        "pid": st.get("pid"),
                        "result_dir": str(d),
                    }
                else:
                    meta = {"run_id": d.name, "status": "unknown", "result_dir": str(d)}
            meta = _refresh_liveness(meta, d)
            if not _can_access_run(meta, eff_scope, explicit_id=False):
                continue
            out.append(meta)
            if len(out) >= cap:
                break
        return out

    def get_run_results(self, run_id: str = "", scope: dict[str, Any] | None = None) -> dict[str, Any]:
        eff_scope = resolve_scope(scope)
        explicit = bool((run_id or "").strip())
        rid = (run_id or "").strip()
        if not rid:
            with self._lock:
                if self._state.get("run_id") and _can_access_run(self._state, eff_scope, explicit_id=False):
                    rid = str(self._state["run_id"])
        if not rid:
            runs = self.list_runs(limit=1, scope=eff_scope)
            rid = runs[0]["run_id"] if runs else ""
        if not rid or "/" in rid or "\\" in rid or ".." in rid:
            return {"ok": False, "error": "No accessible optimization run found."}
        run_dir = self.runs_dir / rid
        if not run_dir.is_dir():
            return {"ok": False, "error": f"Run not found: {rid}"}
        state_obj = read_json_safe(run_dir / "state.json") or {}
        meta_obj = read_json_safe(run_dir / "meta.json") or {}
        ref = {**meta_obj, **state_obj}
        if not _can_access_run(ref, eff_scope, explicit_id=explicit):
            return {
                "ok": False,
                "run_id": rid,
                "status": "forbidden",
                "error": "Access denied: reviewer can only read runs explicitly submitted/shared to this review.",
            }
        pareto_obj = read_json_safe(run_dir / "pareto.json") or {}
        ref = _refresh_liveness(ref, run_dir)
        status = str(pareto_obj.get("status") or meta_obj.get("status") or ref.get("status") or "unknown")
        data_source = str(pareto_obj.get("data_source") or meta_obj.get("data_source") or ref.get("data_source") or _data_source_for_backend(str(ref.get("backend") or ""), status))
        report_md = (run_dir / "report.md").read_text(encoding="utf-8") if (run_dir / "report.md").is_file() else ""
        cfg = read_json_safe(run_dir / "config.json") or {}
        err_txt = str(meta_obj.get("error") or state_obj.get("error") or "")
        return {
            "ok": status != "failed",
            "run_id": rid,
            "result_dir": str(run_dir),
            "status": status,
            "data_source": data_source,
            "error": err_txt,
            "config": cfg,
            "pareto": pareto_obj.get("pareto", state_obj.get("pareto", [])),
            "best_knee": pareto_obj.get("best_knee", state_obj.get("best_knee")),
            "report_md": report_md,
            "owner_member": ref.get("owner_member", ""),
            "project_id": ref.get("project_id", ""),
        }
