"""Pure-numpy Differential Evolution (DE/rand/1/bin + current-to-best hybrid)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .base import BaseOptimizer, BudgetExhausted, ProgressCallback, lhs_sample


class DEOptimizer(BaseOptimizer):
    alg_id = "de"

    def optimize(self, eval_fn: Callable[[dict[str, float]], dict[str, float]], callback: ProgressCallback | None = None) -> list[dict[str, Any]]:
        n_pop = self.pop_size
        f_scale = float(self.config.get("de_f") or 0.65)
        cr = float(self.config.get("de_cr") or 0.85)

        pop = lhs_sample(n_pop, self.dim, self.rng)
        fit = np.full(n_pop, float("inf"), dtype=float)
        done = 0
        try:
            for i in range(n_pop):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                fv, v, _ = self.evaluate_point(pop[i], eval_fn, "init", callback)
                fit[i] = self.scalarize(fv, v)
                done += 1
        except BudgetExhausted:
            return self.extract_pareto()
        if done < 4 or self.eval_count >= self.total_budget:
            return self.extract_pareto()

        for gen in range(1, self.n_gen):
            if self.is_stopped() or self.eval_count >= self.total_budget:
                break
            best_idx = int(np.argmin(fit[:done]))
            for i in range(done):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                pool = [k for k in range(done) if k != i]
                a, b, c = self.rng.choice(pool, size=3, replace=False)
                if self.rng.random() < 0.4:
                    # Current-to-best/1 for faster exploitation
                    mutant = pop[i] + f_scale * (pop[best_idx] - pop[i]) + f_scale * (pop[a] - pop[b])
                else:
                    # Classic rand/1 for strong global robustness
                    mutant = pop[a] + f_scale * (pop[b] - pop[c])
                mutant = np.clip(mutant, 0.0, 1.0)
                j_rand = int(self.rng.integers(self.dim))
                trial = pop[i].copy()
                for j in range(self.dim):
                    if j == j_rand or self.rng.random() < cr:
                        trial[j] = mutant[j]
                try:
                    fv, v, _ = self.evaluate_point(trial, eval_fn, f"gen_{gen}", callback)
                except BudgetExhausted:
                    return self.extract_pareto()
                sc = self.scalarize(fv, v)
                if sc <= fit[i]:
                    pop[i] = trial
                    fit[i] = sc
                    if sc < fit[best_idx]:
                        best_idx = i

        return self.extract_pareto()
