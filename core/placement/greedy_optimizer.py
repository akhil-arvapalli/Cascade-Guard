"""Monitor placement: choose S* under a cost budget (Eq. 13).

NP-hard (Theorem 2). Plain gain/cost greedy has no constant guarantee under a cost
budget, so we use partial enumeration (Sviridenko 2004): complete every affordable
starting set of up to `seed_size` steps greedily and keep the best. With seed_size=3
and a monotone submodular objective this gives F(S) >= (1 - 1/e) · F(S*).

Runs offline per pipeline template; the live path only looks S* up.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

Objective = Callable[[set[str]], float]
EPS = 1e-12


def _complete_greedily(
    seed: set[str], costs: dict[str, float], budget: float, objective: Objective
) -> tuple[set[str], float]:
    selected = set(seed)
    spent = sum(costs[s] for s in selected)
    value = objective(selected)
    candidates = sorted(set(costs) - selected)  # sorted: deterministic tie-breaks
    while candidates:
        best, best_ratio = None, EPS
        for s in candidates:
            if spent + costs[s] > budget + EPS:
                continue
            ratio = (objective(selected | {s}) - value) / costs[s]
            if ratio > best_ratio:
                best, best_ratio = s, ratio
        if best is None:
            break
        selected.add(best)
        spent += costs[best]
        value = objective(selected)
        candidates.remove(best)
    return selected, value


def optimize_placement(
    costs: dict[str, float], budget: float, objective: Objective, seed_size: int = 3
) -> set[str]:
    """Return the monitor set S* for the given per-step costs and budget."""
    if any(c <= 0 for c in costs.values()):
        raise ValueError("monitoring costs must be positive")
    best, best_value = _complete_greedily(set(), costs, budget, objective)
    for size in range(1, seed_size + 1):
        for seed in combinations(sorted(costs), size):
            if sum(costs[s] for s in seed) > budget + EPS:
                continue
            candidate, value = _complete_greedily(set(seed), costs, budget, objective)
            if value > best_value + EPS:
                best, best_value = candidate, value
    return best


def brute_force_placement(
    costs: dict[str, float], budget: float, objective: Objective, max_nodes: int = 14
) -> tuple[set[str], float]:
    """Exact optimum by exhaustive search — validation oracle for small graphs."""
    if len(costs) > max_nodes:
        raise ValueError(f"brute force limited to {max_nodes} steps")
    best: tuple[set[str], float] = (set(), objective(set()))
    for size in range(1, len(costs) + 1):
        for subset in combinations(sorted(costs), size):
            if sum(costs[s] for s in subset) <= budget + EPS:
                value = objective(set(subset))
                if value > best[1] + EPS:
                    best = (set(subset), value)
    return best
