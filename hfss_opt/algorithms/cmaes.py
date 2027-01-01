"""Pure-numpy (mu/mu_w, lambda)-CMA-ES — ZERO `pycma` dependency!

Ideal for strongly coupled continuous EM geometry parameters (e.g. patch L/W/feed/slot)
under single-objective or weighted multi-objective formulations.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .base import BaseOptimizer, BudgetExhausted, ProgressCallback


class CMAESOptimizer(BaseOptimizer):
    alg_id = "cmaes"

    def optimize(self, eval_fn: Callable[[dict[str, float]], dict[str, float]], callback: ProgressCallback | None = None) -> list[dict[str, Any]]:
        n = self.dim
        lam = max(self.pop_size, 4 + int(3 * math.log(max(2, n))))
        mu = max(1, lam // 2)
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
        w /= w.sum()
        mu_eff = float(1.0 / np.sum(w**2))

        cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        cs = (mu_eff + 2.0) / (n + mu_eff + 5.0)
        c1 = 2.0 / ((n + 1.3) ** 2 + mu_eff)
        cmu = min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n + 2.0) ** 2 + mu_eff))
        damps = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + cs
        chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        mean = np.full(n, 0.5, dtype=float)
        sigma = float(self.config.get("sigma0") or 0.28)
        pc = np.zeros(n, dtype=float)
        ps = np.zeros(n, dtype=float)
        C = np.eye(n, dtype=float)
        B = np.eye(n, dtype=float)
        D = np.ones(n, dtype=float)

        gen = 0
        while not self.is_stopped() and self.eval_count < self.total_budget:
            gen += 1
            arz = self.rng.standard_normal((lam, n))
            cand_x: list[np.ndarray] = []
            cand_z: list[np.ndarray] = []
            cand_f: list[float] = []

            for k in range(lam):
                if self.is_stopped() or self.eval_count >= self.total_budget:
                    break
                y = B @ (D * arz[k])
                raw_x = mean + sigma * y
                x_clip = np.clip(raw_x, 0.0, 1.0)
                box_pen = float(np.sum((raw_x - x_clip) ** 2))
                try:
                    fv, v, _ = self.evaluate_point(x_clip, eval_fn, f"gen_{gen}", callback)
                except BudgetExhausted:
                    return self.extract_pareto()
                sc = self.scalarize(fv, v) + 50.0 * box_pen
                cand_x.append(x_clip)
                cand_z.append(arz[k])
                cand_f.append(sc)

            if len(cand_f) < max(2, mu):
                break
            order = np.argsort(cand_f)
            sel_x = np.array([cand_x[i] for i in order[:mu]])
            old_mean = mean.copy()
            mean = np.clip(w @ sel_x, 0.0, 1.0)

            step = (mean - old_mean) / max(sigma, 1e-12)
            # invsqrt(C) * step
            inv_step = B @ ((B.T @ step) / np.maximum(D, 1e-12))
            ps = (1.0 - cs) * ps + math.sqrt(cs * (2.0 - cs) * mu_eff) * inv_step
            ps_norm = float(np.linalg.norm(ps))
            hsig = 1.0 if (ps_norm / math.sqrt(max(1e-12, 1.0 - (1.0 - cs) ** (2 * gen))) < (1.4 + 2.0 / (n + 1.0)) * chi_n) else 0.0
            pc = (1.0 - cc) * pc + hsig * math.sqrt(cc * (2.0 - cc) * mu_eff) * step

            artmp = (sel_x - old_mean) / max(sigma, 1e-12)
            rank_mu = np.zeros((n, n), dtype=float)
            for i in range(mu):
                rank_mu += w[i] * np.outer(artmp[i], artmp[i])
            C = (1.0 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1.0 - hsig) * cc * (2.0 - cc) * C) + cmu * rank_mu
            C = 0.5 * (C + C.T)
            sigma = float(np.clip(sigma * math.exp((cs / damps) * (ps_norm / chi_n - 1.0)), 1e-4, 0.8))

            try:
                eigvals, B = np.linalg.eigh(C)
                D = np.sqrt(np.maximum(eigvals, 1e-12))
            except np.linalg.LinAlgError:
                C = np.eye(n, dtype=float)
                B = np.eye(n, dtype=float)
                D = np.ones(n, dtype=float)

            # Soft restart if collapsed prematurely with budget remaining
            if sigma < 1e-3 and (self.total_budget - self.eval_count) >= lam * 2:
                mean = self.rng.uniform(0.15, 0.85, size=n)
                sigma = 0.25
                pc.fill(0.0)
                ps.fill(0.0)
                C = np.eye(n, dtype=float)
                B = np.eye(n, dtype=float)
                D = np.ones(n, dtype=float)

        return self.extract_pareto()
