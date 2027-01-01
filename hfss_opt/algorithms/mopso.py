"""Pure-numpy Multi-Objective Particle Swarm Optimization (MOPSO)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from .base import BaseOptimizer, BudgetExhausted, ProgressCallback, crowding_distance, dominates, fast_non_dominated_sort, lhs_sample, polynomial_mutation


class MOPSOOptimizer(BaseOptimizer):
    alg_id = "mopso"

    def optimize(self, eval_fn: Callable[[dict[str, float]], dict[str, float]], callback: ProgressCallback | None = None) -> list[dict[str, Any]]:
        n_pop = self.pop_size
        w_max = float(self.config.get("w_max") or 0.9)
        w_min = float(self.config.get("w_min") or 0.4)
        c1 = float(self.config.get("c1") or 1.6)
        c2 = float(self.config.get("c2") or 1.8)
        arch_max = int(self.config.get("archive_size") or max(40, n_pop * 2))

        pos = lhs_sample(n_pop, self.dim, self.rng)
        vel = np.zeros_like(pos)
        objs = np.zeros((n_pop, self.n_obj), dtype=float)
        viols = np.zeros(n_pop, dtype=float)

        done_n = 0
        try:
            for i in range(n_pop):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                f, v, _ = self.evaluate_point(pos[i], eval_fn, "init", callback)
                objs[i], viols[i] = f, v
                done_n += 1
        except BudgetExhausted:
            return self.extract_pareto()

        if done_n < 2 or self.eval_count >= self.total_budget:
            return self.extract_pareto()

        pbest_pos = pos[:done_n].copy()
        pbest_obj = objs[:done_n].copy()
        pbest_viol = viols[:done_n].copy()
        pos = pos[:done_n]
        vel = vel[:done_n]
        objs = objs[:done_n]
        viols = viols[:done_n]

        arch_pos: list[np.ndarray] = []
        arch_obj: list[np.ndarray] = []
        arch_viol: list[float] = []

        def _refresh_archive(cand_pos: np.ndarray, cand_obj: np.ndarray, cand_viol: np.ndarray) -> None:
            nonlocal arch_pos, arch_obj, arch_viol
            all_p = (np.vstack([np.array(arch_pos), cand_pos]) if arch_pos else cand_pos.copy())
            all_f = (np.vstack([np.array(arch_obj), cand_obj]) if arch_obj else cand_obj.copy())
            all_v = (np.concatenate([np.array(arch_viol), cand_viol]) if arch_viol else cand_viol.copy())
            fronts = fast_non_dominated_sort(all_f, all_v)
            f0 = fronts[0] if fronts else list(range(len(all_p)))
            # Deduplicate close points
            uniq: list[int] = []
            seen: set[tuple[float, ...]] = set()
            for idx in f0:
                key = tuple(np.round(all_p[idx], 4).tolist())
                if key not in seen:
                    seen.add(key)
                    uniq.append(idx)
            if len(uniq) > arch_max:
                cd = crowding_distance(all_f, uniq)
                uniq.sort(key=lambda idx: cd[idx], reverse=True)
                uniq = uniq[:arch_max]
            arch_pos = [all_p[idx].copy() for idx in uniq]
            arch_obj = [all_f[idx].copy() for idx in uniq]
            arch_viol = [float(all_v[idx]) for idx in uniq]

        if self.eval_count > 0:
            done_n = min(n_pop, self.eval_count)
            _refresh_archive(pos[:done_n], objs[:done_n], viols[:done_n])

        for gen in range(1, self.n_gen):
            if self.is_stopped() or self.eval_count >= self.total_budget:
                break
            frac = gen / max(1, self.n_gen - 1)
            w = w_max - (w_max - w_min) * frac
            mut_p = max(0.02, (1.0 / self.dim) * (1.0 - 0.7 * frac))

            if arch_pos:
                af = np.array(arch_obj)
                cd = crowding_distance(af, list(range(len(arch_pos))))
                weights = np.array([1.0 if not np.isfinite(cd[i]) else (cd[i] + 0.1) for i in range(len(arch_pos))])
                weights /= weights.sum()
            else:
                weights = None

            for i in range(len(pos)):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                if arch_pos and weights is not None:
                    leader = arch_pos[int(self.rng.choice(len(arch_pos), p=weights))]
                else:
                    leader = pbest_pos[i]
                r1 = self.rng.random(self.dim)
                r2 = self.rng.random(self.dim)
                vel[i] = w * vel[i] + c1 * r1 * (pbest_pos[i] - pos[i]) + c2 * r2 * (leader - pos[i])
                vel[i] = np.clip(vel[i], -0.4, 0.4)
                nxt = np.clip(pos[i] + vel[i], 0.0, 1.0)
                if self.rng.random() < 0.35:
                    nxt = polynomial_mutation(nxt, mut_p, 20.0, self.rng)
                pos[i] = nxt
                try:
                    f, v, _ = self.evaluate_point(pos[i], eval_fn, f"gen_{gen}", callback)
                except BudgetExhausted:
                    return self.extract_pareto()
                objs[i], viols[i] = f, v
                if dominates(f, v, pbest_obj[i], float(pbest_viol[i])) or (
                    not dominates(pbest_obj[i], float(pbest_viol[i]), f, v) and self.rng.random() < 0.5
                ):
                    pbest_pos[i] = pos[i].copy()
                    pbest_obj[i] = f.copy()
                    pbest_viol[i] = v

            _refresh_archive(pos, objs, viols)

        return self.extract_pareto()
