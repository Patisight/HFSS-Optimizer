"""Zero-launch `.aedt` plain-text project inspector.

Reads Ansys Electronics Desktop `.aedt` files in ~5ms WITHOUT launching HFSS,
extracting desktop version, designs, setups, sweeps, variables (with values,
units, and expression flags), and excitations/ports.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_VER_RE = re.compile(r"Version\((\d{4}),\s*(\d+)\)")
_VAR_PROP_RE = re.compile(r"VariableProp\('([^']+)',\s*'([^']*)',\s*'([^']*)',\s*'([^']*)'\)")
_NUM_UNIT_RE = re.compile(r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z_]*)\s*$")
_BEGIN_RE = re.compile(r"^\s*\$begin '([^']+)'\s*$")
_END_RE = re.compile(r"^\s*\$end '([^']+)'\s*$")
_NAME_RE = re.compile(r"^\s*Name='([^']+)'\s*$")
_BOUND_TYPE_RE = re.compile(r"^\s*BoundType='([^']+)'\s*$")
_KV_RE = re.compile(r"^\s*(SetupType|SolveType|RangeType|RangeStart|RangeEnd|RangeCount|Type|Frequency|MaximumPasses|Delta)='?([^'\r\n]+)'?\s*$")


def _parse_var_value(raw: str) -> dict[str, Any]:
    s = (raw or "").strip()
    m = _NUM_UNIT_RE.match(s)
    if m:
        return {"raw": s, "value": float(m.group(1)), "unit": m.group(2), "is_expression": False}
    return {"raw": s, "value": None, "unit": "", "is_expression": True}


def inspect_aedt_file(project_path: str | Path, max_bytes: int = 80 * 1024 * 1024) -> dict[str, Any]:
    """Parse an `.aedt` project file safely without invoking Ansys Electronics Desktop."""
    p = Path(project_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"AEDT project not found: {p}")
    if p.suffix.lower() != ".aedt":
        raise ValueError(f"Expected an .aedt file, got: {p.name}")
    size = p.stat().st_size
    if size > max_bytes:
        raise ValueError(f"AEDT file exceeds safe text-scan limit ({size} bytes)")

    version = ""
    project_vars: list[dict[str, Any]] = []
    designs: list[dict[str, Any]] = []

    stack: list[str] = []
    cur_design: dict[str, Any] | None = None
    cur_setup: dict[str, Any] | None = None
    cur_sweep: dict[str, Any] | None = None
    cur_bound: dict[str, Any] | None = None
    in_setups = False
    in_sweeps = False
    in_bounds = False

    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not version:
                vm = _VER_RE.search(line)
                if vm:
                    version = f"{vm.group(1)}.{vm.group(2)}"

            bm = _BEGIN_RE.match(line)
            if bm:
                tag = bm.group(1)
                stack.append(tag)
                if tag == "HFSSModel":
                    cur_design = {
                        "name": "",
                        "type": "HFSS",
                        "variables": [],
                        "setups": [],
                        "excitations": [],
                    }
                    in_setups = in_sweeps = in_bounds = False
                elif cur_design is not None:
                    if tag == "SolveSetups":
                        in_setups = True
                    elif tag == "Boundaries":
                        in_bounds = True
                    elif in_setups and cur_setup is None and tag not in ("MultipleAdaptiveFreqsSetup", "MeshLink", "NextUniqueID"):
                        cur_setup = {"name": tag, "sweeps": []}
                    elif cur_setup is not None and tag == "Sweeps":
                        in_sweeps = True
                    elif in_sweeps and cur_sweep is None:
                        cur_sweep = {"name": tag}
                    elif in_bounds and cur_bound is None:
                        cur_bound = {"name": tag, "type": ""}
                continue

            em = _END_RE.match(line)
            if em:
                tag = em.group(1)
                if stack:
                    stack.pop()
                if cur_design is not None:
                    if cur_sweep is not None and tag == cur_sweep["name"]:
                        if cur_setup is not None:
                            cur_setup["sweeps"].append(cur_sweep)
                        cur_sweep = None
                    elif tag == "Sweeps":
                        in_sweeps = False
                    elif cur_setup is not None and tag == cur_setup["name"] and not in_sweeps:
                        cur_design["setups"].append(cur_setup)
                        cur_setup = None
                    elif tag == "SolveSetups":
                        in_setups = False
                    elif cur_bound is not None and tag == cur_bound["name"]:
                        if "port" in (cur_bound.get("type") or "").lower():
                            cur_design["excitations"].append(cur_bound)
                        cur_bound = None
                    elif tag == "Boundaries":
                        in_bounds = False
                    elif tag == "HFSSModel":
                        designs.append(cur_design)
                        cur_design = None
                continue

            # Variables
            vp = _VAR_PROP_RE.search(line)
            if vp:
                vname, scope, _desc, vraw = vp.groups()
                parsed = _parse_var_value(vraw)
                entry = {"name": vname, "scope": scope, **parsed}
                if cur_design is not None:
                    if not any(x["name"] == vname for x in cur_design["variables"]):
                        cur_design["variables"].append(entry)
                elif not any(x["name"] == vname for x in project_vars):
                    project_vars.append(entry)
                continue

            if cur_design is None:
                continue

            if not cur_design["name"]:
                nm = _NAME_RE.match(line)
                if nm and len(stack) >= 1 and stack[-1] == "HFSSModel":
                    cur_design["name"] = nm.group(1)
                    continue

            if cur_bound is not None and not cur_bound["type"]:
                bt = _BOUND_TYPE_RE.match(line)
                if bt:
                    cur_bound["type"] = bt.group(1)
                    continue

            kv = _KV_RE.match(line)
            if kv:
                k, val = kv.group(1), kv.group(2).strip()
                if cur_sweep is not None:
                    cur_sweep[k] = val
                elif cur_setup is not None:
                    cur_setup[k] = val

    return {
        "ok": True,
        "project_path": str(p.resolve()),
        "project_name": p.stem,
        "size_bytes": size,
        "aedt_version": version,
        "project_variables": project_vars,
        "designs": designs,
        "design_count": len(designs),
    }
