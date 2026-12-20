"""Semantic entropy — Eq. 9 (Farquhar et al., Nature 2024).

Ask the model the same question K times, group answers that mean the same thing, and
measure how spread out the groups are. It costs K extra LLM calls, so it only runs on
steps in the monitor set S*; the guard below enforces that.

Answers are grouped by two-way entailment, not by embedding distance.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

from core.scoring.grounding import EntailmentFn, entail_many
from core.scoring.second_look import sample_many


class UnmonitoredStepError(PermissionError):
    """Semantic entropy was requested for a step outside S*."""


def cluster_by_meaning(
    samples: list[str], entail_fn: EntailmentFn, threshold: float = 0.5
) -> list[list[int]]:
    """Group sample indices; a joins b's group iff each entails the other."""
    clusters: list[list[int]] = []
    for idx, sample in enumerate(samples):
        for cluster in clusters:
            rep = samples[cluster[0]]
            if rep == sample:
                cluster.append(idx)
                break
            forward, backward = entail_many(entail_fn, [(rep, sample), (sample, rep)])
            if forward >= threshold and backward >= threshold:
                cluster.append(idx)
                break
        else:
            clusters.append([idx])
    return clusters


def semantic_entropy(
    step_id: str,
    prompt: str,
    generate_fn: Callable[[str], str],
    entail_fn: EntailmentFn,
    selected_steps: set[str],
    K: int = 10,
    cluster_threshold: float = 0.5,
) -> float:
    """SE(s_i) / log K, in [0, 1]: 0 = every sample agrees, 1 = all differ.

    `prompt` is the step's INPUT, so the samples show what else the model might have said.
    Normalising by log K puts SE on the same scale as H.
    """
    if step_id not in selected_steps:
        raise UnmonitoredStepError(f"step {step_id!r} is not in the monitor set S*")
    if K < 2:
        raise ValueError("semantic entropy needs K >= 2 samples")
    samples = sample_many(generate_fn, prompt, K)
    sizes = Counter(len(c) for c in cluster_by_meaning(samples, entail_fn, cluster_threshold))
    entropy = -sum(n * (s / K) * math.log(s / K) for s, n in sizes.items())
    return min(1.0, max(0.0, entropy / math.log(K)))
