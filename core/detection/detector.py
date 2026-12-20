"""The alarm: when is the risk in a run unusual enough to stop it?

Theory: docs/THEORY.md section 4. The detector keeps one number S per run and raises the
alarm when S passes the line h. Two ways to build S:

- "peak" (default): the highest cascade score so far. Reacts at once and needs fewer clean runs.
- "cusum": a running total of how far each step is above normal for its depth (Eq. 11).
  Finds many small deviations in long runs.

Either way h is the conformal quantile of S over clean runs, which bounds the false-alarm
probability PER RUN without assumptions about the scores (Proposition 2).
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

MIN_STD = 0.02  # floor, so a near-constant depth bucket cannot blow up z-scores
SIEGMUND_SHIFT = 1.166
STATISTICS = ("peak", "cusum")

RunScores = list[tuple[int, float]]  # one clean run: (depth, risk) in step order


class CusumConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Calibration:
    """Everything the detector needs, learned from clean runs."""

    h: float  # alarm line
    statistic: str = "peak"  # 'peak' | 'cusum'
    mean: list[float] = field(default_factory=lambda: [0.0])  # cusum: normal level per depth
    std: list[float] = field(default_factory=lambda: [1.0])  # cusum: normal spread per depth
    k: float = 0.5  # cusum: allowance, in spreads
    target_far: float | None = None  # allowed share of clean runs that raise an alarm
    n_runs: int = 0  # clean runs used; 0 means the line is only a placeholder

    @property
    def calibrated(self) -> bool:
        return self.n_runs > 0

    def advance(self, s: float, value: float, depth: int) -> float:
        """S after a step with this risk."""
        if self.statistic == "peak":
            return max(s, value)
        b = min(depth, len(self.mean) - 1)
        return max(0.0, s + (value - self.mean[b]) / self.std[b] - self.k)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Calibration:
        return Calibration(**{f: data[f] for f in Calibration.__dataclass_fields__ if f in data})


UNCALIBRATED = Calibration(h=0.5)


def arl0_approximation(k: float, h: float) -> float:
    """Eq. 12 (Siegmund): mean number of STEPS between false alarms, z ~ N(0,1) i.i.d."""
    if k <= 0:
        raise CusumConfigError("slack k must be positive")
    b = h + SIEGMUND_SHIFT
    return (math.exp(2 * k * b) - 2 * k * b - 1) / (2 * k * k)


def solve_control_limit(k: float, arl0_target: float) -> float:
    """Invert Eq. 12 for h by bisection (ARL0 is increasing in h)."""
    lo, hi = 0.0, 1.0
    if arl0_approximation(k, lo) >= arl0_target:
        return lo
    while arl0_approximation(k, hi) < arl0_target:
        hi *= 2.0
        if 2 * k * hi > 600:
            raise CusumConfigError("ARL0 target unreachable")
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if arl0_approximation(k, mid) < arl0_target else (lo, mid)
    return (lo + hi) / 2


def _fit_depth_stats(runs: list[RunScores], min_per_bucket: int) -> tuple[list[float], list[float]]:
    by_depth: dict[int, list[float]] = {}
    for run in runs:
        for depth, value in run:
            by_depth.setdefault(depth, []).append(value)
    mean: list[float] = []
    std: list[float] = []
    for depth in range(max(by_depth) + 1):
        deeper = [v for d, vs in by_depth.items() if d >= depth for v in vs]
        values = by_depth.get(depth, [])
        # Too few clean steps at this depth: pool it with everything deeper and stop.
        pooled = len(values) < min_per_bucket
        arr = np.asarray(deeper if pooled else values, dtype=float)
        mean.append(float(arr.mean()))
        std.append(max(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, MIN_STD))
        if pooled:
            break
    return mean, std


def run_maximum(run: RunScores, cal: Calibration) -> float:
    """The highest S of one run."""
    s = peak = 0.0
    for depth, value in run:
        s = cal.advance(s, value, depth)
        peak = max(peak, s)
    return peak


def calibrate(
    clean_runs: list[RunScores],
    target_far: float = 0.05,
    statistic: str = "peak",
    k: float = 0.5,
    min_per_bucket: int = 10,
    seed: int = 0,
) -> Calibration:
    """Set the alarm line from clean runs (Proposition 2).

    CUSUM first has to learn what is normal at each depth. It does that on half of the
    runs, because the line must come from runs that had no other influence.
    """
    if statistic not in STATISTICS:
        raise CusumConfigError(f"unknown statistic {statistic!r}; expected one of {STATISTICS}")
    if not 0.0 < target_far < 1.0:
        raise CusumConfigError("target_far must be in (0, 1)")
    runs = [r for r in clean_runs if r]
    share = 1 if statistic == "peak" else 2
    need = share * math.ceil(1.0 / target_far - 1.0)
    if len(runs) < need:
        raise CusumConfigError(
            f"target_far={target_far} needs at least {need} clean runs, got {len(runs)}"
        )
    limit, learned = runs, Calibration(0.0, statistic, k=k)
    if statistic == "cusum":
        shuffled = runs[:]
        random.Random(seed).shuffle(shuffled)
        cut = len(shuffled) // 2
        mean, std = _fit_depth_stats(shuffled[:cut], min_per_bucket)
        limit, learned = shuffled[cut:], replace(learned, mean=mean, std=std)
    rank = math.ceil((len(limit) + 1) * (1.0 - target_far))
    h = sorted(run_maximum(r, learned) for r in limit)[rank - 1]
    return replace(learned, h=h, target_far=target_far, n_runs=len(runs))


class RunDetector:
    """S for one run."""

    def __init__(self, cal: Calibration) -> None:
        self.cal = cal
        self.S = 0.0

    def project(self, value: float, depth: int) -> float:
        """S after this step, without moving on."""
        return self.cal.advance(self.S, value, depth)

    def update(self, value: float, depth: int) -> bool:
        """Move on; True when S is above the line."""
        self.S = self.project(value, depth)
        return self.S > self.cal.h
