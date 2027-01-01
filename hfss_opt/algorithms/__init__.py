"""Built-in pure-numpy optimization suite (no pymoo/pycma/optuna required)."""

from __future__ import annotations

from typing import Any

from .base import BaseOptimizer, validate_config
from .cmaes import CMAESOptimizer
from .de import DEOptimizer
from .moead import MOEADOptimizer
from .mopso import MOPSOOptimizer
from .nsga2 import NSGA2Optimizer
from .smart_selector import ALGORITHM_CATALOG, recommend_algorithm

OPTIMIZER_MAP: dict[str, type[BaseOptimizer]] = {
    "mopso": MOPSOOptimizer,
    "nsga2": NSGA2Optimizer,
    "moead": MOEADOptimizer,
    "de": DEOptimizer,
    "cmaes": CMAESOptimizer,
}


def create_optimizer(config: dict[str, Any], stop_event: Any = None) -> BaseOptimizer:
    aid = str(config.get("algorithm") or "auto").strip().lower()
    if aid == "auto":
        rec = recommend_algorithm(config)
        aid = rec["recommended_id"]
        merged = {**rec["tuned_config"], **{k: v for k, v in config.items() if k != "algorithm" and v is not None}}
        merged["algorithm"] = aid
        config = merged
    cls = OPTIMIZER_MAP.get(aid)
    if cls is None:
        raise ValueError(f"Unknown algorithm {aid!r}; choose from: auto, {', '.join(OPTIMIZER_MAP)}")
    return cls(config, stop_event=stop_event)


def list_algorithms() -> list[dict[str, Any]]:
    return [dict(x) for x in ALGORITHM_CATALOG]


__all__ = [
    "ALGORITHM_CATALOG",
    "OPTIMIZER_MAP",
    "BaseOptimizer",
    "create_optimizer",
    "list_algorithms",
    "recommend_algorithm",
    "validate_config",
]
