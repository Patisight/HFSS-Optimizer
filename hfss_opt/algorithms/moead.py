"""Pure-numpy MOEA/D (Tchebycheff / PBI decomposition) — zero `pymoo` dependency."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .base import BaseOptimizer, BudgetExhausted, ProgressCallback, lhs_sample, polynomial_mutation, sbx_crossover


def _make_weight_vectors(n_pop: int, n_obj: int, rng: np.random.Generator) -> np.ndarray:
    if n_obj == 1:
        return np.ones((n_pop, 1), dtype=float)
    if n_obj == 2:
        t = np.linspace(0.0, 1.0, n_pop)
        return np.column_stack([t, 1.0 - t])
    # Simplex lattice + Dirichlet fill for 3+ objectives
    ws = rng.dirichlet(np.ones(n_obj), size=max(0, n_pop - n_obj))
    eye = np.eye(n_obj, dtype=float)
    out = np.vstack([eye, ws]) if len(ws) else eye
    return out[:n_pop]


class MOEADOptimizer(BaseOptimizer):
    alg_id = "moead"

    def optimize(self, eval_fn: Callable[[dict[str, float]], dict[str, float]], callback: ProgressCallback | None = None) -> list[dict[str, Any]]:
        n_pop = self.pop_size
        t_size = min(max(3, int(self.config.get("n_neighbors") or max(4, n_pop // 5))), n_pop)
        decomp = str(self.config.get("decomposition") or "tchebycheff").lower()
        theta = float(self.config.get("theta") or 5.0)

        w_vecs = _make_weight_vectors(n_pop, self.n_obj, self.rng)
        dists = np.linalg.norm(w_vecs[:, None, :] - w_vecs[None, :, :], axis=2)
        neighbors = np.argsort(dists, axis=1)[:, :t_size]

        pop = lhs_sample(n_pop, self.dim, self.rng)
        objs = np.zeros((n_pop, self.n_obj), dtype=float)
        viols = np.zeros(n_pop, dtype=float)
        done = 0
        try:
            for i in range(n_pop):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                f, v, _ = self.evaluate_point(pop[i], eval_fn, "init", callback)
                objs[i], viols[i] = f, v
                done += 1
        except BudgetExhausted:
            return self.extract_pareto()
        if done < 2 or self.eval_count >= self.total_budget:
            return self.extract_pareto()

        z = objs[:done].min(axis=0)

        def _g(f: np.ndarray, w: np.ndarray) -> float:
            diff = np.maximum(f - z, 0.0)
            if decomp == "pbi":
                wn = max(float(np.linalg.norm(w)), 1e-12)
                w_hat = w / wn
                d1 = abs(float(np.dot(diff, w_hat)))
                d2 = float(np.linalg.norm(diff - d1 * w_hat))
                return d1 + theta * d2
            return float(np.max(np.maximum(w, 1e-3) * diff))

        def _better(fa: np.ndarray, va: float, fb: np.ndarray, vb: float, w: np.ndarray) -> bool:
            if va <= 1e-12 and vb > 1e-12:
                return True
            if va > 1e-12 and vb <= 1e-12:
                return False
            if va > 1e-12 and vb > 1e-12:
                return va < vb
            return _g(fa, w) < _g(fb, w)

        for gen in range(1, self.n_gen):
            if self.is_stopped() or self.eval_count >= self.total_budget:
                break
            for i in range(done):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                nb = neighbors[i][neighbors[i] < done]
                if len(nb) < 2:
                    continue
                p_idx = self.rng.choice(nb, size=2, replace=False)
                c1, _ = sbx_crossover(pop[p_idx[0]], pop[p_idx[1]], 0.9, 15.0, self.rng)
                ch = polynomial_mutation(c1, 1.0 / max(1, self.dim), 20.0, self.rng)
                try:
                    f, v, _ = self.evaluate_point(ch, eval_fn, f"gen_{gen}", callback)
                except BudgetExhausted:
                    return self.extract_pareto()
                if v <= 1e-12:
                    z = np.minimum(z, f)
                else:
                    z = np.minimum(z, f) if not np.any(viols[:done] <= 1e-12) else z
                updated = 0
                for j in nb:
                    if _better(f, v, objs[j], float(viols[j]), w_vecs[j]):
                        pop[j] = ch.copy()
                        objs[j] = f.copy()
                        viols[j] = v
                        updated += 1
                        if updated >= max(2, math.ceil(t_size * 0.4)):
                            break

        return self.extract_pareto()
