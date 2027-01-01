"""Intelligent, explainable algorithm selector for AI Agents & engineers."""

from __future__ import annotations

from typing import Any

ALGORITHM_CATALOG: list[dict[str, Any]] = [
    {
        "id": "mopso",
        "name": "MOPSO",
        "full_name": "Multi-Objective Particle Swarm Optimization",
        "n_objectives": "2–3",
        "builtin": True,
        "best_for": "Fast convergence on 2–3 objective antenna tuning under tight HFSS budgets.",
        "strengths": ["Fast early convergence", "Few parameters", "Strong crowding archive"],
    },
    {
        "id": "nsga2",
        "name": "NSGA-II",
        "full_name": "Non-Dominated Sorting Genetic Algorithm II",
        "n_objectives": "2–3",
        "builtin": True,
        "best_for": "Robust constrained 2–3 objective baseline and disconnected Pareto fronts.",
        "strengths": ["Reliable constraint handling", "Great diversity", "Proven EM baseline"],
    },
    {
        "id": "moead",
        "name": "MOEA/D",
        "full_name": "Multi-Objective Evolutionary Algorithm Based on Decomposition",
        "n_objectives": "2–5",
        "builtin": True,
        "best_for": "Uniform Pareto fronts across 3+ objectives (e.g. dual-band S11 + gain + bandwidth).",
        "strengths": ["Uniform Pareto spread", "Scales beyond 3 objectives", "Zero pymoo dependency"],
    },
    {
        "id": "cmaes",
        "name": "CMA-ES",
        "full_name": "Covariance Matrix Adaptation Evolution Strategy",
        "n_objectives": "1 (or weighted)",
        "builtin": True,
        "best_for": "Strongly coupled continuous geometry dimensions (L, W, feed, slot, height).",
        "strengths": ["Learns variable correlations", "Adaptive step size", "Zero pycma dependency"],
    },
    {
        "id": "de",
        "name": "DE",
        "full_name": "Differential Evolution (rand/1 + current-to-best hybrid)",
        "n_objectives": "1 (or weighted)",
        "builtin": True,
        "best_for": "Noisy, non-convex, or multimodal single-objective matching with generous budget.",
        "strengths": ["Strong global exploration", "Simple and resilient", "Feasible-first penalty"],
    },
]


def recommend_algorithm(spec: dict[str, Any]) -> dict[str, Any]:
    """Recommend the best optimization engine, rationale, and tuned parameters.

    Designed for both human UI display and AI Agent autonomous decision-making:
    transparent rule-based scoring with explicit pros/cons and runner-up choices.
    """
    n_vars = len(spec.get("variables") or []) or int(spec.get("n_vars") or 3)
    n_obj = len(spec.get("objectives") or []) or int(spec.get("n_objectives") or 2)
    has_constraints = bool(spec.get("constraints")) or bool(spec.get("has_constraints"))
    coupled = bool(spec.get("coupled_vars", False)) or (n_vars >= 4 and n_obj == 1)
    est_eval_sec = float(spec.get("est_eval_sec") or 0.0)
    pref = str(spec.get("preference") or "auto").strip().lower()
    budget = int(spec.get("max_evaluations") or (int(spec.get("population_size") or 0) * int(spec.get("n_generations") or 0)) or 0)

    scores: dict[str, float] = {a["id"]: 50.0 for a in ALGORITHM_CATALOG}
    notes: dict[str, list[str]] = {a["id"]: [] for a in ALGORITHM_CATALOG}

    if n_obj == 1:
        scores["cmaes"] += 35.0
        notes["cmaes"].append("Single-objective problem matches CMA-ES native strength.")
        scores["de"] += 30.0
        notes["de"].append("DE excels at global non-convex single-objective search.")
        scores["mopso"] -= 15.0
        scores["nsga2"] -= 15.0
        scores["moead"] -= 25.0
        if coupled:
            scores["cmaes"] += 15.0
            notes["cmaes"].append("Learns full covariance across coupled EM dimensions.")
    elif n_obj in (2, 3):
        scores["mopso"] += 24.0
        notes["mopso"].append(f"{n_obj}-objective trade-off with rapid early convergence.")
        scores["nsga2"] += 24.0
        notes["nsga2"].append(f"Proven robustness for {n_obj}-objective antenna design.")
        scores["moead"] += 22.0
        notes["moead"].append("Strong uniform Pareto coverage via decomposition.")
        if n_obj == 3:
            scores["moead"] += 10.0
            notes["moead"].append("3 objectives benefit from MOEA/D reference weight vectors.")
        if has_constraints:
            scores["nsga2"] += 12.0
            notes["nsga2"].append("Deb feasible-first sorting handles constraints cleanly.")
    else:
        scores["moead"] += 42.0
        notes["moead"].append(f"Many-objective ({n_obj} targets): decomposition avoids dominance collapse.")
        scores["nsga2"] += 8.0
        scores["mopso"] += 5.0

    # Budget / simulation runtime awareness
    if (0 < budget <= 200) or est_eval_sec >= 60:
        scores["mopso"] += 10.0
        notes["mopso"].append("Fast convergence suits expensive HFSS runs / tight budgets.")
        scores["cmaes"] += 8.0
        notes["cmaes"].append("Sample-efficient covariance updates under small budgets.")
    elif budget >= 400:
        scores["nsga2"] += 8.0
        scores["de"] += 8.0
        scores["moead"] += 6.0

    # Explicit preference overrides
    pref_boost = {
        "fast_converge": ("mopso", 25.0, "User/Agent requested fast convergence."),
        "uniform_pareto": ("moead", 28.0, "User/Agent requested uniform Pareto spread."),
        "global_robust": ("de" if n_obj == 1 else "nsga2", 26.0, "User/Agent requested maximum global robustness."),
        "single_best": ("cmaes" if coupled else "de", 26.0, "User/Agent prioritized a single best weighted solution."),
        "coupled_continuous": ("cmaes", 30.0, "User/Agent flagged strongly coupled continuous parameters."),
    }
    if pref in pref_boost:
        aid, boost, msg = pref_boost[pref]
        scores[aid] += boost
        notes[aid].insert(0, msg)

    ranked = sorted(ALGORITHM_CATALOG, key=lambda a: scores[a["id"]], reverse=True)
    top = ranked[0]
    aid = top["id"]

    # Smart tuned hyperparameters
    if est_eval_sec >= 90:
        pop = max(8, min(16, 2 * n_vars + 4))
        gens = 10
    elif n_obj >= 3:
        pop = max(24, min(40, 4 * n_vars + 12))
        gens = 20
    elif n_obj == 1:
        pop = max(12, min(28, 3 * n_vars + 6))
        gens = 22
    else:
        pop = max(20, min(36, 4 * n_vars + 8))
        gens = 18

    if budget > 0 and pop * gens > budget:
        gens = max(4, budget // pop)

    tuned: dict[str, Any] = {
        "algorithm": aid,
        "population_size": pop,
        "n_generations": gens,
    }
    if aid == "mopso":
        tuned.update({"w_max": 0.9, "w_min": 0.4, "c1": 1.6, "c2": 1.8})
    elif aid == "nsga2":
        tuned.update({"crossover_prob": 0.9, "mutation_prob": round(1.0 / max(1, n_vars), 3)})
    elif aid == "moead":
        tuned.update({"decomposition": "tchebycheff", "n_neighbors": max(4, pop // 5)})
    elif aid == "cmaes":
        tuned.update({"sigma0": 0.28})
    elif aid == "de":
        tuned.update({"de_f": 0.65, "de_cr": 0.85})

    return {
        "recommended_id": aid,
        "recommended_name": top["name"],
        "score": round(scores[aid], 1),
        "reasons": notes[aid] or [top["best_for"]],
        "tuned_config": tuned,
        "estimated_evaluations": pop * gens,
        "alternatives": [
            {
                "id": a["id"],
                "name": a["name"],
                "score": round(scores[a["id"]], 1),
                "best_for": a["best_for"],
                "reasons": notes[a["id"]],
            }
            for a in ranked[1:4]
        ],
    }
