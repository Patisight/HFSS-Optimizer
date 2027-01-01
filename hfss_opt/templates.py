"""Built-in optimization templates & analytical EM/multi-objective benchmarks.

No private paths or personal files are hardcoded here. Includes a realistic
dual-band stacked patch analytical proxy so AI Agents and users can validate
algorithms, constraints, and reports instantly without requiring an HFSS license.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TEMPLATES: dict[str, dict[str, Any]] = {
    "patch_s11_gain": {
        "id": "patch_s11_gain",
        "name": "Microstrip Patch · S11 + Gain (Demo Proxy)",
        "name_zh": "微带贴片 · S11 + 增益联合优化（可离线演练）",
        "description": "Balanced 2-objective antenna tuning (return loss vs peak gain) with physical spacing constraint.",
        "backend": "mock_benchmark",
        "benchmark": "patch_dual_obj",
        "variables": [
            {"name": "L_patch", "bounds": [24.0, 36.0], "unit": "mm"},
            {"name": "W_patch", "bounds": [30.0, 44.0], "unit": "mm"},
            {"name": "feed_offset", "bounds": [2.0, 10.0], "unit": "mm"},
            {"name": "h_sub", "bounds": [0.8, 3.2], "unit": "mm"},
        ],
        "objectives": [
            {"name": "S11_dB", "target": "minimize", "goal": -18.0, "weight": 1.2, "formula": "dB(S(1,1))", "freq": 3.5},
            {"name": "Gain_dBi", "target": "maximize", "goal": 7.5, "weight": 1.0, "formula": "Peak(Gain)", "freq": 3.5},
        ],
        "constraints": ["feed_offset <= L_patch * 0.45"],
        "preference": "auto",
        "population_size": 24,
        "n_generations": 18,
    },
    "dual_band_stacked_patch": {
        "id": "dual_band_stacked_patch",
        "name": "Dual-Band Stacked Patch · 3.5 / 5.0 GHz",
        "name_zh": "双频层叠贴片天线 · 3.5 / 5.0 GHz 案例模板",
        "description": "3-objective dual-band stacked patch tuning (low-band S11, high-band S11, broadside gain) with geometry ratio constraints.",
        "backend": "mock_benchmark",
        "benchmark": "dual_band_patch",
        "variables": [
            {"name": "L_low", "bounds": [26.0, 34.0], "unit": "mm"},
            {"name": "W_low", "bounds": [32.0, 42.0], "unit": "mm"},
            {"name": "L_high", "bounds": [14.0, 21.0], "unit": "mm"},
            {"name": "W_high", "bounds": [18.0, 26.0], "unit": "mm"},
            {"name": "h1", "bounds": [0.8, 2.4], "unit": "mm"},
            {"name": "h2", "bounds": [0.8, 2.4], "unit": "mm"},
        ],
        "objectives": [
            {"name": "S11_3p5GHz", "target": "minimize", "goal": -15.0, "weight": 1.0, "formula": "dB(S(1,1))", "freq": 3.5},
            {"name": "S11_5p0GHz", "target": "minimize", "goal": -15.0, "weight": 1.0, "formula": "dB(S(1,1))", "freq": 5.0},
            {"name": "Gain_dBi", "target": "maximize", "goal": 8.0, "weight": 1.2, "formula": "Peak(Gain)", "freq": 3.5},
        ],
        "constraints": ["L_high <= L_low * 0.80", "W_high <= W_low * 0.80"],
        "preference": "uniform_pareto",
        "population_size": 30,
        "n_generations": 20,
    },
    "single_obj_matching": {
        "id": "single_obj_matching",
        "name": "Impedance Matching · Single-Obj Coupled",
        "name_zh": "阻抗匹配 · 单目标强耦合调参",
        "description": "Single-objective coupled continuous search (ideal for CMA-ES or DE).",
        "backend": "mock_benchmark",
        "benchmark": "patch_single",
        "variables": [
            {"name": "L_stub", "bounds": [2.0, 18.0], "unit": "mm"},
            {"name": "W_line", "bounds": [0.5, 4.0], "unit": "mm"},
            {"name": "gap", "bounds": [0.1, 1.5], "unit": "mm"},
            {"name": "feed_x", "bounds": [1.0, 12.0], "unit": "mm"},
        ],
        "objectives": [
            {"name": "S11_dB", "target": "minimize", "goal": -25.0, "weight": 1.0, "formula": "dB(S(1,1))", "freq": 5.8},
        ],
        "constraints": [],
        "preference": "coupled_continuous",
        "population_size": 16,
        "n_generations": 20,
    },
    "zdt1": {
        "id": "zdt1",
        "name": "ZDT1 · Classic 2-Obj Convex Front",
        "name_zh": "ZDT1 · 经典双目标凸前沿基准",
        "description": "Analytical multi-objective benchmark for validating NSGA-II / MOPSO / MOEA/D.",
        "backend": "mock_benchmark",
        "benchmark": "zdt1",
        "variables": [{"name": f"x{i+1}", "bounds": [0.0, 1.0], "unit": ""} for i in range(6)],
        "objectives": [
            {"name": "f1", "target": "minimize", "goal": 0.2, "weight": 1.0},
            {"name": "f2", "target": "minimize", "goal": 0.4, "weight": 1.0},
        ],
        "constraints": [],
        "preference": "uniform_pareto",
        "population_size": 30,
        "n_generations": 20,
    },
    "zdt3": {
        "id": "zdt3",
        "name": "ZDT3 · Disconnected 2-Obj Front",
        "name_zh": "ZDT3 · 不连续双目标前沿基准",
        "description": "Disconnected Pareto front benchmark testing diversity preservation.",
        "backend": "mock_benchmark",
        "benchmark": "zdt3",
        "variables": [{"name": f"x{i+1}", "bounds": [0.0, 1.0], "unit": ""} for i in range(6)],
        "objectives": [
            {"name": "f1", "target": "minimize", "goal": 0.3, "weight": 1.0},
            {"name": "f2", "target": "minimize", "goal": 0.4, "weight": 1.0},
        ],
        "constraints": [],
        "preference": "uniform_pareto",
        "population_size": 32,
        "n_generations": 22,
    },
}


def list_templates() -> list[dict[str, Any]]:
    return [dict(v) for v in TEMPLATES.values()]


def eval_benchmark(name: str, params: dict[str, float], objectives: list[dict[str, Any]]) -> dict[str, float]:
    """Deterministic analytical EM proxy / MOEA benchmark evaluator (no HFSS needed)."""
    b = (name or "patch_dual_obj").strip().lower()
    if b == "zdt1":
        xs = [float(params.get(f"x{i+1}", 0.0)) for i in range(max(2, len(params)))]
        f1 = xs[0]
        g = 1.0 + 9.0 * (sum(xs[1:]) / max(1, len(xs) - 1))
        f2 = g * (1.0 - math.sqrt(max(0.0, f1 / g)))
        return {objectives[0]["name"]: f1, objectives[1]["name"]: f2}

    if b == "zdt3":
        xs = [float(params.get(f"x{i+1}", 0.0)) for i in range(max(2, len(params)))]
        f1 = xs[0]
        g = 1.0 + 9.0 * (sum(xs[1:]) / max(1, len(xs) - 1))
        r = max(0.0, f1 / g)
        f2 = g * (1.0 - math.sqrt(r) - r * math.sin(10.0 * math.pi * f1))
        return {objectives[0]["name"]: f1, objectives[1]["name"]: f2}

    if b == "dual_band_patch":
        ll = float(params.get("L_low", 29.8))
        wl = float(params.get("W_low", 36.8))
        lh = float(params.get("L_high", 17.5))
        wh = float(params.get("W_high", 22.0))
        h1 = float(params.get("h1", 1.6))
        h2 = float(params.get("h2", 1.6))
        # Coupling between lower/upper patches & heights creates realistic Pareto trade-offs
        s11_l = -4.0 - 26.0 * math.exp(-((ll - 29.6 - 0.8 * (h1 - 1.6)) ** 2) / 5.5 - ((wl - 37.2) ** 2) / 40.0)
        s11_h = -4.0 - 25.0 * math.exp(-((lh - 17.4 + 0.5 * (h2 - 1.6) + 0.1 * (ll - 29.8)) ** 2) / 4.0 - ((wh - 22.2) ** 2) / 28.0)
        gain = 5.4 + 2.8 * (1.0 - math.exp(-(h1 + h2) / 2.2)) + 0.9 * math.exp(-((ll - 30.8) ** 2) / 14.0 - ((lh - 18.2) ** 2) / 10.0)
        gain -= 0.08 * abs(wl - 39.0)
        out: dict[str, float] = {}
        vals = [s11_l, s11_h, gain]
        for i, o in enumerate(objectives):
            out[o["name"]] = round(float(vals[i % len(vals)]), 4)
        return out

    if b == "patch_single":
        ls = float(params.get("L_stub", 10.0))
        wl = float(params.get("W_line", 2.0))
        gp = float(params.get("gap", 0.5))
        fx = float(params.get("feed_x", 6.0))
        # Rotated coupled Rosenbrock-like valley mapped to dB return loss
        u1 = (ls - 0.9 * fx - 4.2) / 3.0
        u2 = (wl - 0.8 * gp - 1.7) / 0.8
        u3 = (fx - 5.6) / 3.5
        loss = -34.0 + 3.2 * (u1**2 + 2.5 * (u2 - 0.35 * u1) ** 2 + 0.6 * u3**2)
        loss = min(-0.5, loss)
        return {objectives[0]["name"]: round(float(loss), 4)}

    # Default: patch_dual_obj
    lp = float(params.get("L_patch", 29.5))
    wp = float(params.get("W_patch", 37.0))
    fo = float(params.get("feed_offset", 6.0))
    hs = float(params.get("h_sub", 1.6))
    s11 = -3.0 - 29.0 * math.exp(
        -((lp - (29.2 - 0.7 * hs)) ** 2) / 7.5
        - ((fo - (5.2 + 0.6 * hs)) ** 2) / 6.0
    )
    gain = 4.6 + 2.9 * (1.0 - math.exp(-hs / 1.4)) + 1.15 * math.exp(-((wp - 39.5) ** 2) / 32.0 - ((lp - 31.2) ** 2) / 24.0)
    vals = [s11, gain]
    return {o["name"]: round(float(vals[i % len(vals)]), 4) for i, o in enumerate(objectives)}
