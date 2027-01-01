#!/usr/bin/env python3
"""Zero-extra-dependency stdio MCP server for Kairoden Lab's HFSS-Optimizer plugin."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hfss_opt import __version__
from hfss_opt.aedt_parser import inspect_aedt_file
from hfss_opt.algorithms import list_algorithms, recommend_algorithm, validate_config
from hfss_opt.hfss_backend import probe_environment
from hfss_opt.runner import OptimizationManager
from hfss_opt.templates import list_templates

MANAGER = OptimizationManager()

SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "hfss_probe_env",
        "description": "Detect installed Ansys HFSS versions (2019R1-2026R2), PyAEDT/COM backends, and available numerical packages.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "custom_exe": {"type": "string", "description": "Optional path to ansysedt.exe / ansysedt."},
            },
        },
    },
    {
        "name": "hfss_inspect_project",
        "description": "Inspect an .aedt file WITHOUT launching HFSS to read version, designs, setups, sweeps, variables, units, and ports.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string", "description": "Path to the .aedt project file."},
            },
            "required": ["project_path"],
        },
    },
    {
        "name": "hfss_list_algorithms",
        "description": "List all built-in pure-numpy optimization algorithms (MOPSO, NSGA-II, MOEA/D, CMA-ES, DE) and their strengths.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hfss_recommend_algorithm",
        "description": "Smart Algorithm Selector: recommend the best optimizer, rationale, and tuned hyperparameters for a problem spec.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "variables": {"type": "array", "items": {"type": "object"}},
                "objectives": {"type": "array", "items": {"type": "object"}},
                "constraints": {"type": "array", "items": {"type": "string"}},
                "n_vars": {"type": "integer"},
                "n_objectives": {"type": "integer"},
                "est_eval_sec": {"type": "number"},
                "max_evaluations": {"type": "integer"},
                "coupled_vars": {"type": "boolean"},
                "preference": {
                    "type": "string",
                    "enum": ["auto", "fast_converge", "uniform_pareto", "global_robust", "single_best", "coupled_continuous"],
                },
            },
        },
    },
    {
        "name": "hfss_validate_config",
        "description": "Validate optimization variables, bounds, objectives, aggregation modes, and budget before starting a run.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config": {"type": "object"},
            },
            "required": ["config"],
        },
    },
    {
        "name": "hfss_list_templates",
        "description": "List built-in optimization case templates (microstrip patch, dual-band stacked patch, ZDT1/ZDT3 benchmarks).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hfss_start_optimization",
        "description": "Start an optimization run (algorithm='auto' uses smart selection; explicit .aedt projects never silently fall back to mock_benchmark). Async wait=False runs survive MCP session exits.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "config": {"type": "object"},
                "wait": {"type": "boolean", "default": False, "description": "Wait for fast mock benchmarks to complete."},
                "project_id": {"type": "string", "description": "Optional project scope override."},
                "owner_member": {"type": "string", "description": "Optional owner member scope override."},
                "task_id": {"type": "string", "description": "Optional task ID tag."},
                "share_with": {"type": "array", "items": {"type": "string"}, "description": "Optional list of member IDs or '*' allowed to inspect this run."},
            },
            "required": ["config"],
        },
    },
    {
        "name": "hfss_get_status",
        "description": "Check live status, progress, data_source, elapsed time, and Pareto preview of a run (persisted across MCP sessions).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Optional run ID; omit for latest run in caller scope."},
            },
        },
    },
    {
        "name": "hfss_stop_optimization",
        "description": "Cooperatively stop an active optimization job (cross-session via stop.flag).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Optional run ID; omit for active run in caller scope."},
            },
        },
    },
    {
        "name": "hfss_get_results",
        "description": "Fetch Pareto front, recommended knee-point solution, Markdown report (with mock/real data_source label), or list recent scoped runs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Optional run ID; omit for latest run in caller scope."},
                "list_history": {"type": "boolean", "default": False},
            },
        },
    },
]


def _extract_scope(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("project_id", "owner_member", "task_id", "room_type", "share_with"):
        if args.get(k) not in (None, ""):
            out[k] = args[k]
    return out


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    scope = _extract_scope(args)
    if name == "hfss_probe_env":
        return probe_environment(str(args.get("custom_exe") or ""))
    if name == "hfss_inspect_project":
        return inspect_aedt_file(str(args.get("project_path") or ""))
    if name == "hfss_list_algorithms":
        return {"ok": True, "algorithms": list_algorithms()}
    if name == "hfss_recommend_algorithm":
        return {"ok": True, **recommend_algorithm(args)}
    if name == "hfss_validate_config":
        errs = validate_config(dict(args.get("config") or {}))
        return {"ok": not errs, "valid": not errs, "errors": errs}
    if name == "hfss_list_templates":
        return {"ok": True, "templates": list_templates()}
    if name == "hfss_start_optimization":
        return {"ok": True, **MANAGER.start(dict(args.get("config") or {}), wait=bool(args.get("wait", False)), scope=scope or None)}
    if name == "hfss_get_status":
        st = MANAGER.get_status(run_id=str(args.get("run_id") or ""), scope=scope or None)
        if isinstance(st.get("recent_evals"), list):
            st["recent_evals"] = st["recent_evals"][-25:]
        return {"ok": st.get("status") not in ("forbidden",), **st}
    if name == "hfss_stop_optimization":
        return MANAGER.stop(run_id=str(args.get("run_id") or ""), scope=scope or None)
    if name == "hfss_get_results":
        if args.get("list_history"):
            return {"ok": True, "runs": MANAGER.list_runs(limit=25, scope=scope or None)}
        return MANAGER.get_run_results(str(args.get("run_id") or ""), scope=scope or None)
    raise ValueError(f"Unknown tool: {name}")


def _send(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            continue
        method = req.get("method")
        req_id = req.get("id")
        if method == "initialize":
            params = req.get("params") or {}
            asked = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSIONS[0])
            ver = asked if asked in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": ver,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hfss-optimizer", "version": __version__},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            params = req.get("params") or {}
            tname = str(params.get("name") or "")
            targs = dict(params.get("arguments") or {})
            try:
                res = _dispatch_tool(tname, targs)
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}]},
                })
            except Exception as exc:
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"isError": True, "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}]},
                })
        elif req_id is not None:
            _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
