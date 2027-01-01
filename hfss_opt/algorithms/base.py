"""Unified base optimizer with strict validation, hard budget enforcement, Deb constraint-domination, and Pareto metrics."""

from __future__ import annotations

import ast
import logging
import math
import threading
from abc import ABC, abstractmethod
from typing import Any, Callable

import numpy as np

from ..safe_expr import _eval_node, check_constraint, extract_names, resolve_variable_bounds

logger = logging.getLogger("hfss_opt.alg")

ProgressCallback = Callable[[int, int, dict[str, float], dict[str, dict[str, Any]], str, float, bool], None]
VALID_ALGORITHMS = ("auto", "mopso", "nsga2", "moead", "de", "cmaes")
VALID_BACKENDS = ("auto", "pyaedt", "com_script", "mock_benchmark")
VALID_AGG_MODES = ("max", "min", "mean")


class BudgetExhausted(Exception):
    """Internal control-flow signal guaranteeing hard `max_evaluations` enforcement."""


def lhs_sample(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Latin Hypercube Sampling in [0, 1]^dim (uses scipy.stats.qmc if present, else pure numpy)."""
    try:
        from scipy.stats import qmc  # type: ignore[import-not-found]
        sampler = qmc.LatinHypercube(d=dim, seed=int(rng.integers(0, 2**31 - 1)))
        return np.asarray(sampler.random(n=n), dtype=float)
    except Exception:
        out = np.empty((n, dim), dtype=float)
        for j in range(dim):
            perm = rng.permutation(n)
            out[:, j] = (perm + rng.random(n)) / float(n)
        return out


def dominates(f_a: np.ndarray, v_a: float, f_b: np.ndarray, v_b: float) -> bool:
    """Deb's constrained Pareto dominance (all objectives converted to minimize)."""
    fa_feas = v_a <= 1e-12
    fb_feas = v_b <= 1e-12
    if fa_feas and not fb_feas:
        return True
    if not fa_feas and fb_feas:
        return False
    if not fa_feas and not fb_feas:
        return v_a < v_b - 1e-12
    return bool(np.all(f_a <= f_b) and np.any(f_a < f_b))


def fast_non_dominated_sort(objs: np.ndarray, viols: np.ndarray) -> list[list[int]]:
    n = len(objs)
    if n == 0:
        return []
    dom_set: list[list[int]] = [[] for _ in range(n)]
    dom_cnt = [0] * n
    fronts: list[list[int]] = [[]]
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(objs[i], float(viols[i]), objs[j], float(viols[j])):
                dom_set[i].append(j)
                dom_cnt[j] += 1
            elif dominates(objs[j], float(viols[j]), objs[i], float(viols[i])):
                dom_set[j].append(i)
                dom_cnt[i] += 1
        if dom_cnt[i] == 0:
            fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt: list[int] = []
        for i in fronts[k]:
            for j in dom_set[i]:
                dom_cnt[j] -= 1
                if dom_cnt[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    return [f for f in fronts if f]


def crowding_distance(objs: np.ndarray, front: list[int]) -> dict[int, float]:
    dist = {idx: 0.0 for idx in front}
    if len(front) <= 2:
        for idx in front:
            dist[idx] = float("inf")
        return dist
    m = objs.shape[1]
    for obj_i in range(m):
        order = sorted(front, key=lambda idx: float(objs[idx, obj_i]))
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        span = float(objs[order[-1], obj_i] - objs[order[0], obj_i])
        if span <= 1e-12:
            continue
        for k in range(1, len(order) - 1):
            if math.isfinite(dist[order[k]]):
                dist[order[k]] += (float(objs[order[k + 1], obj_i]) - float(objs[order[k - 1], obj_i])) / span
    return dist


def polynomial_mutation(x_norm: np.ndarray, prob: float, eta: float, rng: np.random.Generator) -> np.ndarray:
    """Polynomial mutation operating in normalized [0, 1]^dim space."""
    y = x_norm.copy()
    dim = len(y)
    for j in range(dim):
        if rng.random() > prob:
            continue
        u = float(rng.random())
        d1 = y[j]
        d2 = 1.0 - y[j]
        mut_pow = 1.0 / (eta + 1.0)
        if u < 0.5:
            xy = 1.0 - d1
            val = 2.0 * u + (1.0 - 2.0 * u) * (max(0.0, xy) ** (eta + 1.0))
            delta_q = (max(0.0, val) ** mut_pow) - 1.0
        else:
            xy = 1.0 - d2
            val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (max(0.0, xy) ** (eta + 1.0))
            delta_q = 1.0 - (max(0.0, val) ** mut_pow)
        y[j] = float(np.clip(y[j] + delta_q, 0.0, 1.0))
    return y


def sbx_crossover(p1: np.ndarray, p2: np.ndarray, prob: float, eta: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() > prob:
        return p1.copy(), p2.copy()
    c1, c2 = p1.copy(), p2.copy()
    for j in range(len(p1)):
        if rng.random() > 0.5 or abs(p1[j] - p2[j]) <= 1e-12:
            continue
        y1, y2 = (p1[j], p2[j]) if p1[j] < p2[j] else (p2[j], p1[j])
        u = float(rng.random())
        beta = 1.0 + (2.0 * y1 / max(y2 - y1, 1e-12))
        alpha = 2.0 - beta ** (-(eta + 1.0))
        if u <= 1.0 / alpha:
            beta_q = (u * alpha) ** (1.0 / (eta + 1.0))
        else:
            beta_q = (1.0 / max(2.0 - u * alpha, 1e-12)) ** (1.0 / (eta + 1.0))
        ch1 = 0.5 * ((y1 + y2) - beta_q * (y2 - y1))
        ch2 = 0.5 * ((y1 + y2) + beta_q * (y2 - y1))
        c1[j] = float(np.clip(ch1, 0.0, 1.0))
        c2[j] = float(np.clip(ch2, 0.0, 1.0))
    return c1, c2


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate optimization spec strictly and return human-readable error strings (empty = valid)."""
    errs: list[str] = []
    if not isinstance(config, dict):
        return ["Configuration must be a JSON object."]

    alg = str(config.get("algorithm") if config.get("algorithm") is not None else "auto").strip().lower()
    if alg and alg not in VALID_ALGORITHMS:
        errs.append(f"Unknown algorithm {alg!r}; expected one of: {', '.join(VALID_ALGORITHMS)}.")

    backend = str(config.get("backend") if config.get("backend") is not None else "auto").strip().lower()
    if backend and backend not in VALID_BACKENDS:
        errs.append(f"Unknown backend {backend!r}; expected one of: {', '.join(VALID_BACKENDS)}.")

    hfss_cfg = config.get("hfss") or {}
    if isinstance(hfss_cfg, dict):
        proj = str(hfss_cfg.get("project_path") or "").strip()
        if backend == "mock_benchmark" and proj:
            errs.append("Cannot use backend='mock_benchmark' when hfss.project_path is specified.")

    vs = config.get("variables") or []
    os_ = config.get("objectives") or []
    if not vs:
        errs.append("At least 1 optimization variable is required.")
    seen_v: set[str] = set()
    for i, v in enumerate(vs):
        name = str(v.get("name") or "").strip()
        if not name or not name.isidentifier():
            errs.append(f"Variable #{i+1} has invalid identifier name: {name!r}")
        elif name in seen_v:
            errs.append(f"Duplicate variable name: {name!r}")
        seen_v.add(name)
        b = v.get("bounds") or []
        if len(b) != 2:
            errs.append(f"Variable {name!r} must specify [min, max] bounds.")
        elif not isinstance(b[0], str) and not isinstance(b[1], str):
            try:
                if float(b[0]) >= float(b[1]):
                    errs.append(f"Variable {name!r} lower bound ({b[0]}) must be < upper bound ({b[1]}).")
            except (TypeError, ValueError):
                errs.append(f"Variable {name!r} bounds must be numeric or valid expressions.")
    if not os_:
        errs.append("At least 1 objective is required.")
    seen_o: set[str] = set()
    for i, o in enumerate(os_):
        name = str(o.get("name") or "").strip()
        if not name:
            errs.append(f"Objective #{i+1} name cannot be empty.")
        elif name in seen_o:
            errs.append(f"Duplicate objective name: {name!r}")
        seen_o.add(name)
        tgt = str(o.get("target") or "minimize").lower()
        if tgt not in ("minimize", "maximize"):
            errs.append(f"Objective {name!r} target must be 'minimize' or 'maximize'.")
        fr = o.get("freq_range")
        if fr is not None:
            if not isinstance(fr, (list, tuple)) or len(fr) != 2:
                errs.append(f"Objective {name!r} freq_range must be [lo, hi].")
            else:
                try:
                    if float(fr[0]) >= float(fr[1]):
                        errs.append(f"Objective {name!r} freq_range lower bound must be < upper bound.")
                except (TypeError, ValueError):
                    errs.append(f"Objective {name!r} freq_range values must be numeric.")
            raw_agg = o.get("constraint") or o.get("aggregation") or o.get("agg")
            if raw_agg is not None and str(raw_agg).strip() and str(raw_agg).strip().lower() not in VALID_AGG_MODES:
                errs.append(f"Objective {name!r} aggregation/constraint must be one of {VALID_AGG_MODES}.")

    # Validate constraints syntax & safety
    known_names = seen_v | seen_o
    for c in (config.get("constraints") or []):
        text = str(c or "").strip()
        if not text:
            continue
        try:
            tree = ast.parse(text, mode="eval")
            ref_names = extract_names(text)
            dummy = {n: 1.0 for n in (known_names | ref_names)}
            _eval_node(tree, dummy)
        except Exception as exc:
            errs.append(f"Invalid constraint {text!r}: {exc}")

    raw_pop = config.get("population_size")
    try:
        pop = 24 if raw_pop is None else int(raw_pop)
        if isinstance(raw_pop, bool) or pop < 4:
            errs.append(f"population_size ({raw_pop}) must be an integer >= 4.")
    except (TypeError, ValueError):
        errs.append(f"population_size ({raw_pop!r}) must be an integer >= 4.")

    raw_gens = config.get("n_generations")
    try:
        gens = 16 if raw_gens is None else int(raw_gens)
        if isinstance(raw_gens, bool) or gens < 1:
            errs.append(f"n_generations ({raw_gens}) must be an integer >= 1.")
    except (TypeError, ValueError):
        errs.append(f"n_generations ({raw_gens!r}) must be an integer >= 1.")

    if "max_evaluations" in config and config["max_evaluations"] not in (None, ""):
        raw_max = config["max_evaluations"]
        try:
            me = int(raw_max)
            if isinstance(raw_max, bool) or me < 1:
                errs.append(f"max_evaluations ({raw_max}) must be a positive integer (>= 1).")
        except (TypeError, ValueError):
            errs.append(f"max_evaluations ({raw_max!r}) must be a positive integer (>= 1).")

    if "seed" in config and config["seed"] not in (None, ""):
        try:
            if isinstance(config["seed"], bool):
                raise ValueError("bool")
            int(config["seed"])
        except (TypeError, ValueError):
            errs.append(f"seed ({config['seed']!r}) must be an integer.")
    return errs


class BaseOptimizer(ABC):
    """Base class for all pure-numpy optimization engines."""

    alg_id: str = "base"

    def __init__(self, config: dict[str, Any], stop_event: threading.Event | None = None) -> None:
        errs = validate_config(config)
        if errs:
            raise ValueError("; ".join(errs))
        self.config = dict(config)
        self.variables: list[dict[str, Any]] = list(config["variables"])
        self.objectives: list[dict[str, Any]] = list(config["objectives"])
        self.constraints: list[str] = [str(c).strip() for c in (config.get("constraints") or []) if str(c).strip()]
        self.var_names = [v["name"] for v in self.variables]
        self.obj_names = [o["name"] for o in self.objectives]
        self.units = {v["name"]: str(v.get("unit") or "") for v in self.variables}
        self.dim = len(self.variables)
        self.n_obj = len(self.objectives)
        self.pop_size = int(config.get("population_size") or 24)
        self.n_gen = int(config.get("n_generations") or 16)
        raw_max = config.get("max_evaluations")
        self.total_budget = int(raw_max) if raw_max not in (None, "") else (self.pop_size * self.n_gen)
        self.stop_event = stop_event or config.get("_stop_event")
        self.seed = int(config.get("seed") if config.get("seed") is not None else 42)
        self.rng = np.random.default_rng(self.seed)

        self.lb = np.array([float(v["bounds"][0]) if not isinstance(v["bounds"][0], str) else 0.0 for v in self.variables], dtype=float)
        self.ub = np.array([float(v["bounds"][1]) if not isinstance(v["bounds"][1], str) else 1.0 for v in self.variables], dtype=float)
        self.has_formula_bounds = any(isinstance(v["bounds"][0], str) or isinstance(v["bounds"][1], str) for v in self.variables)

        self.dirs = np.array([1.0 if str(o.get("target") or "minimize").lower() == "minimize" else -1.0 for o in self.objectives], dtype=float)
        self.weights = np.array([max(1e-6, float(o.get("weight") or 1.0)) for o in self.objectives], dtype=float)
        self.weights /= self.weights.sum()

        self._cache: dict[tuple[float, ...], tuple[np.ndarray, dict[str, dict[str, Any]], float]] = {}
        self.records: list[dict[str, Any]] = []
        self.eval_count = 0
        self.cache_hits = 0
        self.failed_evals = 0

    def is_stopped(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def decode(self, x_norm: np.ndarray) -> dict[str, float]:
        clipped = np.clip(x_norm, 0.0, 1.0)
        phys = self.lb + clipped * (self.ub - self.lb)
        params = {self.var_names[j]: round(float(phys[j]), 6) for j in range(self.dim)}
        if self.has_formula_bounds:
            resolved = resolve_variable_bounds(self.variables, params)
            for name, (lo, hi) in resolved.items():
                params[name] = round(min(max(params[name], lo), hi), 6)
        return params

    def scalarize(self, f_vec: np.ndarray, viol: float) -> float:
        """Weighted scalar fitness (with feasibility penalty) for single-obj engines."""
        if viol > 1e-12:
            return 1e6 + 1e4 * viol + float(np.dot(self.weights, f_vec))
        return float(np.dot(self.weights, f_vec))

    def evaluate_point(
        self,
        x_norm: np.ndarray,
        eval_fn: Callable[[dict[str, float]], dict[str, float]],
        phase: str = "search",
        callback: ProgressCallback | None = None,
    ) -> tuple[np.ndarray, float, dict[str, Any]]:
        params = self.decode(x_norm)
        key = tuple(round(params[n], 5) for n in self.var_names)
        if key in self._cache:
            f_vec, obj_info, viol = self._cache[key]
            self.cache_hits += 1
            rec = {
                "index": self.eval_count,
                "parameters": params,
                "objectives": obj_info,
                "f_min": f_vec.tolist(),
                "violation": viol,
                "feasible": viol <= 1e-12,
                "cached": True,
                "phase": phase,
            }
            return f_vec.copy(), viol, rec

        # Hard evaluation budget guard — guarantees eval_count never exceeds total_budget.
        if self.eval_count >= self.total_budget:
            raise BudgetExhausted()

        try:
            raw_objs = eval_fn(params)
        except Exception:
            self.failed_evals += 1
            raise

        f_list: list[float] = []
        obj_info: dict[str, dict[str, Any]] = {}
        for i, o in enumerate(self.objectives):
            name = o["name"]
            if name not in raw_objs:
                raise KeyError(f"Evaluator did not return objective {name!r}")
            actual = float(raw_objs[name])
            goal = o.get("goal")
            tgt = str(o.get("target") or "minimize").lower()
            met = False
            if goal is not None:
                met = (actual <= float(goal)) if tgt == "minimize" else (actual >= float(goal))
            obj_info[name] = {
                "actual_value": round(actual, 6),
                "value": round(self.dirs[i] * actual, 6),
                "goal": goal,
                "target": tgt,
                "goal_met": met,
            }
            f_list.append(self.dirs[i] * actual)

        f_vec = np.array(f_list, dtype=float)
        ctx = {**params, **{k: v["actual_value"] for k, v in obj_info.items()}}
        total_viol = 0.0
        for c_expr in self.constraints:
            ok, vmag = check_constraint(c_expr, ctx)
            if not ok:
                total_viol += max(vmag, 1e-6)

        self._cache[key] = (f_vec.copy(), obj_info, total_viol)
        self.eval_count += 1
        rec = {
            "index": self.eval_count,
            "parameters": params,
            "objectives": obj_info,
            "f_min": [round(float(x), 6) for x in f_vec],
            "violation": round(total_viol, 6),
            "feasible": total_viol <= 1e-12,
            "all_goals_met": all(v["goal_met"] for v in obj_info.values()) if any(o.get("goal") is not None for o in self.objectives) else False,
            "cached": False,
            "phase": phase,
        }
        self.records.append(rec)
        if callback is not None:
            callback(self.eval_count, self.total_budget, params, obj_info, phase, total_viol, False)
        return f_vec, total_viol, rec

    def extract_pareto(self) -> list[dict[str, Any]]:
        """Extract non-dominated feasible (or least-violating) solutions from all records."""
        if not self.records:
            return []
        objs = np.array([r["f_min"] for r in self.records], dtype=float)
        viols = np.array([r["violation"] for r in self.records], dtype=float)
        fronts = fast_non_dominated_sort(objs, viols)
        if not fronts:
            return []
        f0 = fronts[0]
        seen: set[tuple[float, ...]] = set()
        out: list[dict[str, Any]] = []
        for idx in f0:
            r = self.records[idx]
            pk = tuple(round(r["parameters"][n], 5) for n in self.var_names)
            if pk in seen:
                continue
            seen.add(pk)
            out.append(r)
        out.sort(key=lambda r: r["f_min"][0])
        return out

    def pick_best_knee(self, pareto: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
        pts = pareto if pareto is not None else self.extract_pareto()
        if not pts:
            return None
        if len(pts) == 1:
            return pts[0]
        mat = np.array([p["f_min"] for p in pts], dtype=float)
        lo = mat.min(axis=0)
        hi = mat.max(axis=0)
        span = np.where((hi - lo) > 1e-12, hi - lo, 1.0)
        norm = (mat - lo) / span
        scores = np.sqrt(np.sum((norm * self.weights) ** 2, axis=1))
        return pts[int(np.argmin(scores))]

    @abstractmethod
    def optimize(self, eval_fn: Callable[[dict[str, float]], dict[str, float]], callback: ProgressCallback | None = None) -> list[dict[str, Any]]:
        ...
