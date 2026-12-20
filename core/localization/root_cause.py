"""Root cause: which step did the trouble start at? (docs/THEORY.md, section 5)

Own risk H already leaves out what a step inherited, so the origin of a cascade is the
first step with a clearly unsupported claim. Entailment scores pile up near 0 and 1, which
makes small differences between high scores meaningless; steps within NEAR_TIE of the
highest own risk therefore count as equal, and the earliest of them is named first.

`share` says how much of the run's whole risk goes back to a step. It comes from the exact
split Σ_s H_cascade(s) = Σ_o H(o) · Σ_s I(o, s), so the shares sum to 1.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.graph.pipeline_graph import PipelineGraph
from core.scoring.cascade_score import Edge, compute_influence

NEAR_TIE = 0.9


@dataclass(frozen=True)
class RootCause:
    step_id: str
    share: float  # part of the run's total risk that goes back to this step


def risk_shares(
    graph: PipelineGraph, alpha: dict[Edge, float], H: dict[str, float]
) -> dict[str, float]:
    """How much of all risk in the run so far started at each step."""
    started = dict.fromkeys(H, 0.0)
    for row in compute_influence(graph, alpha).values():
        for origin, weight in row.items():
            started[origin] += H[origin] * weight
    total = sum(started.values())
    return {o: v / total if total > 0 else 0.0 for o, v in started.items()}


def localize_root_cause(
    graph: PipelineGraph, alpha: dict[Edge, float], H: dict[str, float], top_n: int = 3
) -> list[RootCause]:
    """Likely origins, most likely first. Empty only when no step carries any risk."""
    top = max(H.values(), default=0.0)
    if top <= 0:
        return []
    shares = risk_shares(graph, alpha, H)
    clear = [s for s in graph.nodes if H[s] >= NEAR_TIE * top]  # in the order they happened
    rest = sorted((s for s in shares if s not in clear and shares[s] > 0), key=lambda s: -shares[s])
    return [RootCause(s, shares[s]) for s in (clear + rest)[:top_n]]
