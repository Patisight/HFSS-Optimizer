"""Pure-numpy NSGA-II with constrained domination, SBX crossover, and polynomial mutation."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .base import (
    BaseOptimizer,
    BudgetExhausted,
    ProgressCallback,
    crowding_distance,
    dominates,
    fast_non_dominated_sort,
    lhs_sample,
    polynomial_mutation,
    sbx_crossover,
)


class NSGA2Optimizer(BaseOptimizer):
    alg_id = "nsga2"

    def optimize(self, eval_fn: Callable[[dict[str, float]], dict[str, float]], callback: ProgressCallback | None = None) -> list[dict[str, Any]]:
        n_pop = self.pop_size
        cx_p = float(self.config.get("crossover_prob") or 0.9)
        mut_p = float(self.config.get("mutation_prob") or (1.0 / max(1, self.dim)))
        eta_c = float(self.config.get("eta_c") or 15.0)
        eta_m = float(self.config.get("eta_m") or 20.0)

        pop = lhs_sample(n_pop, self.dim, self.rng)
        objs = np.zeros((n_pop, self.n_obj), dtype=float)
        viols = np.zeros(n_pop, dtype=float)

        valid_n = 0
        try:
            for i in range(n_pop):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                f, v, _ = self.evaluate_point(pop[i], eval_fn, "init", callback)
                objs[i], viols[i] = f, v
                valid_n += 1
        except BudgetExhausted:
            return self.extract_pareto()
        pop, objs, viols = pop[:valid_n], objs[:valid_n], viols[:valid_n]
        if valid_n < 2 or self.eval_count >= self.total_budget:
            return self.extract_pareto()

        def _tournament() -> np.ndarray:
            a, b = int(self.rng.integers(len(pop))), int(self.rng.integers(len(pop)))
            if dominates(objs[a], float(viols[a]), objs[b], float(viols[b])):
                return pop[a]
            if dominates(objs[b], float(viols[b]), objs[a], float(viols[a])):
                return pop[b]
            return pop[a] if self.rng.random() < 0.5 else pop[b]

        for gen in range(1, self.n_gen):
            if self.is_stopped() or self.eval_count >= self.total_budget:
                break
            children: list[np.ndarray] = []
            while len(children) < n_pop and (self.eval_count + len(children)) < self.total_budget:
                c1, c2 = sbx_crossover(_tournament(), _tournament(), cx_p, eta_c, self.rng)
                children.append(polynomial_mutation(c1, mut_p, eta_m, self.rng))
                if len(children) < n_pop and (self.eval_count + len(children)) < self.total_budget:
                    children.append(polynomial_mutation(c2, mut_p, eta_m, self.rng))

            c_objs: list[np.ndarray] = []
            c_viols: list[float] = []
            evaled: list[np.ndarray] = []
            for ch in children:
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                try:
                    f, v, _ = self.evaluate_point(ch, eval_fn, f"gen_{gen}", callback)
                except BudgetExhausted:
                    break
                evaled.append(ch)
                c_objs.append(f)
                c_viols.append(v)
            if not evaled:
                break

            comb_p = np.vstack([pop, np.array(evaled)])
            comb_f = np.vstack([objs, np.array(c_objs)])
            comb_v = np.concatenate([viols, np.array(c_viols)])

            fronts = fast_non_dominated_sort(comb_f, comb_v)
            sel: list[int] = []
            for fr in fronts:
                if len(sel) + len(fr) <= n_pop:
                    sel.extend(fr)
                else:
                    cd = crowding_distance(comb_f, fr)
                    fr.sort(key=lambda idx: cd[idx], reverse=True)
                    sel.extend(fr[: n_pop - len(sel)])
                    break
            pop = comb_p[sel]
            objs = comb_f[sel]
            viols = comb_v[sel]

        return self.extract_pareto()
