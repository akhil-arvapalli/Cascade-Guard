"""Cascade Score Engine — Eq. 5 (H_cascade), CHAF, inherited risk, influence.

Proofs for everything here are in docs/THEORY.md. Two rules matter:

- H_cascade is computed in ONE topological pass, never by per-node recursion.
- Condition A (reliance budget): the α weights entering a step sum to at most 1.
  `normalize_alpha` enforces it, and Theorem 1 (CHAF <= depth + 1) relies on it.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.graph.pipeline_graph import PipelineGraph

Edge = tuple[str, str]


class Theorem1Violation(AssertionError):
    """CHAF exceeded depth+1: Condition A was not enforced on the α weights."""


def normalize_alpha(graph: PipelineGraph, alpha: dict[Edge, float]) -> dict[Edge, float]:
    """Enforce Condition A: a_ij = â_ij / max(1, Σ_k â_kj).

    Attention-derived weights already satisfy it, so they pass through unchanged.
    """
    out: dict[Edge, float] = {}
    for node_id in graph.nodes:
        preds = graph.edges_into(node_id)
        scale = max(1.0, sum(alpha[(p, node_id)] for p in preds))
        for p in preds:
            out[(p, node_id)] = alpha[(p, node_id)] / scale
    return out


def compute_h_cascade(
    graph: PipelineGraph, alpha: dict[Edge, float], H: dict[str, float]
) -> dict[str, float]:
    """Eq. 5 in a single topological pass, O(|V|+|E|).

    H_cascade(s_j) = H(s_j) + Σ_{(s_i,s_j)∈E} α_ij · H_cascade(s_i)
    """
    h_cascade: dict[str, float] = {}
    for node_id in graph.topo_order():
        total = H[node_id]
        for pred_id in graph.edges_into(node_id):
            total += alpha[(pred_id, node_id)] * h_cascade[pred_id]
        h_cascade[node_id] = total
    return h_cascade


def compute_noisy_or(
    graph: PipelineGraph, exposure: dict[Edge, float], H: dict[str, float]
) -> dict[str, float]:
    """Alternative to Eq. 5: read scores as probabilities of being wrong.

    P(s_j) = 1 − (1 − H(s_j)) · Π_i (1 − e_ij · P(s_i))

    A step is right only if it made no mistake itself and no input passed one on. Stays in
    [0, 1] without Condition A, and one false fact out of three is not averaged away.
    """
    p: dict[str, float] = {}
    for node_id in graph.topo_order():
        ok = 1.0 - H[node_id]
        for pred_id in graph.edges_into(node_id):
            ok *= 1.0 - exposure[(pred_id, node_id)] * p[pred_id]
        p[node_id] = 1.0 - ok
    return p


def compute_max_upstream_h(graph: PipelineGraph, H: dict[str, float]) -> dict[str, float]:
    """M(j) = max H over s_j and all its ancestors (the denominator of CHAF)."""
    m: dict[str, float] = {}
    for node_id in graph.topo_order():
        m[node_id] = max([H[node_id], *(m[p] for p in graph.edges_into(node_id))])
    return m


def compute_chaf(
    graph: PipelineGraph, h_cascade: dict[str, float], H: dict[str, float]
) -> dict[str, float]:
    """CHAF(s_j) = H_cascade(s_j) / M(j); defined as 1.0 when M(j) = 0.

    Differs from the original draft, which divided by H(s_j). That ratio has no
    upper bound (docs/THEORY.md, Proposition 1), so it could not satisfy Theorem 1.
    """
    m = compute_max_upstream_h(graph, H)
    return {n: (h_cascade[n] / m[n]) if m[n] > 0 else 1.0 for n in h_cascade}


def compute_inherited(h_cascade: dict[str, float], H: dict[str, float]) -> dict[str, float]:
    """Inh(s_j) = H_cascade(s_j) − H(s_j): the risk a single-step check cannot see."""
    return {n: max(h_cascade[n] - H[n], 0.0) for n in h_cascade}


def compute_influence(
    graph: PipelineGraph, alpha: dict[Edge, float]
) -> dict[str, dict[str, float]]:
    """I(o, s): total α-weighted path influence of step o on step s.

    Returned as {s: {o: I(o, s)}}. I(s, s) = 1, and I(o, s) <= 1 under Condition A.
    Gives the exact decomposition H_cascade(s) = Σ_o H(o) · I(o, s).
    """
    influence: dict[str, dict[str, float]] = {}
    for node_id in graph.topo_order():
        row = {node_id: 1.0}
        for pred_id in graph.edges_into(node_id):
            a = alpha[(pred_id, node_id)]
            for origin, weight in influence[pred_id].items():
                row[origin] = row.get(origin, 0.0) + a * weight
        influence[node_id] = row
    return influence


@dataclass(frozen=True)
class Theorem1Report:
    violations: list[str]  # node ids where CHAF > depth+1
    max_ratio_observed: float
    checked: int


def check_theorem_1(
    graph: PipelineGraph, chaf: dict[str, float], tolerance: float = 1e-9
) -> Theorem1Report:
    """Check CHAF(s_j) <= depth(s_j) + 1 at every node."""
    violations: list[str] = []
    max_ratio = 0.0
    for node_id, chaf_value in chaf.items():
        bound = graph.depth(node_id) + 1
        max_ratio = max(max_ratio, chaf_value / bound)
        if chaf_value > bound + tolerance:
            violations.append(node_id)
    return Theorem1Report(violations=violations, max_ratio_observed=max_ratio, checked=len(chaf))


def assert_theorem_1(graph: PipelineGraph, chaf: dict[str, float]) -> Theorem1Report:
    """Raise on a violation. For tests and offline evaluation, not the live path."""
    report = check_theorem_1(graph, chaf)
    if report.violations:
        offenders = ", ".join(
            f"{n}: CHAF={chaf[n]:.4f} > {graph.depth(n) + 1}" for n in report.violations[:5]
        )
        raise Theorem1Violation(
            f"Theorem 1 violated on {len(report.violations)} node(s): {offenders}. "
            "Run the weights through normalize_alpha first."
        )
    return report
