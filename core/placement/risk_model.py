"""Captured risk F(S) — the monitor-placement objective (Eq. 13, docs/THEORY.md §3).

    F(S) = (1/T) Σ_t Σ_o H_t(o) · max_{s∈S} I_t(o, s)

If step o hallucinated, a monitor at s sees the fraction I(o, s) of it. F is monotone
and submodular (Lemma 1), which is what the optimizer's guarantee needs.
"""

from __future__ import annotations

from core.graph.pipeline_graph import PipelineGraph
from core.scoring.cascade_score import Edge, compute_influence, normalize_alpha

History = list[tuple[PipelineGraph, dict[str, float], dict[Edge, float]]]  # (graph, H, α)


class CapturedRisk:
    def __init__(self, history: History) -> None:
        if not history:
            raise ValueError("captured risk needs at least one run")
        self._n = len(history)
        # Per run: [(H(o), {s: I(o, s)})] for every origin o that carries risk.
        self._origins: list[tuple[float, dict[str, float]]] = []
        for graph, H, alpha in history:
            influence = compute_influence(graph, normalize_alpha(graph, alpha))
            for origin, h in H.items():
                if h > 0:
                    seen = {s: row[origin] for s, row in influence.items() if origin in row}
                    self._origins.append((h, seen))

    def __call__(self, selected: set[str] | frozenset[str]) -> float:
        total = sum(
            h * max((seen.get(s, 0.0) for s in selected), default=0.0) for h, seen in self._origins
        )
        return total / self._n


def structural_prior(graph: PipelineGraph) -> History:
    """Stand-in history for a template never run before: every step equally risky,
    reliance split evenly over its inputs."""
    alpha = {(i, j): 1.0 / len(graph.edges_into(j)) for i, j in graph.edges}
    return [(graph, {n: 1.0 for n in graph.nodes}, alpha)]
