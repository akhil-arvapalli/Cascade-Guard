"""Reliance α_ij measured from attention — Eq. 6.

The default α comes from entailment (core/scoring/grounding.py) and works with any
model. This module is the white-box version: it reads the attention of the model that
actually wrote step s_j, so it only works when that model runs locally. The experiments
compare the two (eval/).
"""

from __future__ import annotations

import numpy as np


def attention_reliance(
    attention: np.ndarray, spans: dict[str, tuple[int, int]]
) -> dict[str, float]:
    """Eq. 6 for every predecessor at once.

    `attention` is [output tokens × context tokens]; `spans[i]` is the half-open column
    range holding o_i inside the context. For each output token, take the fraction of its
    attention that falls on the span, then average over output tokens. Because spans are
    disjoint the results sum to at most 1 (Condition A).
    """
    if attention.ndim != 2:
        raise ValueError("attention must be 2-D: [output tokens, context tokens]")
    if not np.isfinite(attention).all():
        raise ValueError("attention contains NaN or infinity (numerical overflow in the model)")
    ordered = sorted(spans.values())
    if any(b_start < a_end for (_, a_end), (b_start, _) in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("predecessor spans overlap")
    totals = attention.sum(axis=1)
    alive = totals > 0
    out: dict[str, float] = {}
    for pred, (start, end) in spans.items():
        if not 0 <= start <= end <= attention.shape[1]:
            raise ValueError(f"span {start, end} for {pred!r} is outside the context")
        mass = attention[:, start:end].sum(axis=1)
        ratio = np.divide(mass, totals, out=np.zeros_like(mass, dtype=float), where=alive)
        out[pred] = float(ratio.mean()) if len(ratio) else 0.0
    return out
