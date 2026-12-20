"""Combined risk — Eq. 10: CHRS = λ · H_cascade + (1 − λ) · SE.

Only for steps where semantic entropy was measured. Elsewhere the engine uses H_cascade
as it is, because scaling it by λ would make an unmonitored step look safer than it is.
"""

from __future__ import annotations


def chrs(h_cascade: float, se: float, lam: float) -> float:
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lambda must be in [0, 1], got {lam}")
    return lam * h_cascade + (1.0 - lam) * se
