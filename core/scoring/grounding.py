"""Grounding: score one step's own risk H and its reliance α on each input, together.

A step's context is c_j = R(s_j) ∪ {o_i : (i, j) ∈ E} (Eq. 1). For each sentence of the
output we ask how well each source in c_j supports it:

- nothing supports it     → the step made it up            → raises H(s_j)
- an earlier step does    → the step relied on that step   → raises α_ij
- a document does         → checked against evidence       → lowers α_ij

So documents compete with earlier steps for the reliance budget, exactly as document
tokens compete for attention in Eq. 6. The α values sum to at most 1 (Condition A).

Two tiers: `nli` (entailment model, sentence level) and `cosine` (embeddings, cheap).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from core.embeddings import EmbeddingFn
from core.graph.pipeline_graph import cosine_similarity

EntailmentFn = Callable[[str, str], float]  # (premise, hypothesis) -> P(entailment)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


@dataclass(frozen=True)
class Grounding:
    H: float | None  # None: the step has no context to be faithful to (e.g. a plan)
    alpha: dict[str, float]  # predecessor id -> reliance
    method: str  # 'nli' | 'cosine'
    # How exposed the step is to an error in each predecessor: support from it that no
    # document confirms, NOT split between predecessors. Used by the noisy-OR variant.
    exposure: dict[str, float] = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" -*\t") for p in _SENTENCE_END.split(text)]
    kept = [p for p in parts if any(c.isalnum() for c in p)]
    return kept or ([text.strip()] if text.strip() else [])


def entail_many(entail_fn: EntailmentFn, pairs: Sequence[tuple[str, str]]) -> list[float]:
    """Use the model's batch method when it has one."""
    batch = getattr(entail_fn, "batch", None)
    if batch is not None:
        return list(batch(pairs))
    return [entail_fn(p, h) for p, h in pairs]


def ground_nli(
    output: str, docs: list[str], preds: dict[str, str], entail_fn: EntailmentFn
) -> Grounding:
    """Sentence-level grounding with an entailment model.

    How much a sentence relies on step i is the larger of two things:
      - how well o_i supports the sentence by itself, and
      - how much support is lost when o_i is removed from the joined earlier outputs.
    The second catches a sentence that combines two facts, which neither step supports
    alone.
    """
    docs = [d for d in docs if d.strip()]
    preds = {p: o for p, o in preds.items() if o.strip()}
    sentences = split_sentences(output)
    if not (docs or preds) or not sentences:
        return Grounding(None, dict.fromkeys(preds, 0.0), "nli")

    ids, n = list(preds), len(preds)
    doc_premises = docs + (["\n".join(docs)] if len(docs) > 1 else [])
    premises = doc_premises + list(preds.values())
    if n > 1:  # all earlier outputs together, then all but one
        premises.append("\n".join(preds.values()))
        premises += ["\n".join(preds[p] for p in ids if p != left_out) for left_out in ids]
    flat = entail_many(entail_fn, [(p, s) for s in sentences for p in premises])
    scores = np.asarray(flat, dtype=float).reshape(len(sentences), len(premises))

    d = len(doc_premises)
    by_docs = scores[:, :d].max(axis=1) if d else np.zeros(len(sentences))
    by_pred = scores[:, d : d + n]
    support = np.maximum(by_docs, by_pred.max(axis=1)) if n else by_docs
    if n > 1:
        together, without = scores[:, d + n : d + n + 1], scores[:, d + n + 1 :]
        by_pred = np.maximum(by_pred, together - without)
        support = np.maximum(support, together[:, 0])
    budget = np.maximum(1.0, by_docs + by_pred.sum(axis=1))
    reliance = (by_pred / budget[:, None]).mean(axis=0)
    exposure = (by_pred * (1.0 - by_docs[:, None])).mean(axis=0)
    return Grounding(
        H=float(np.clip(1.0 - support.mean(), 0.0, 1.0)),
        alpha={p: float(a) for p, a in zip(ids, reliance, strict=True)},
        method="nli",
        exposure={p: float(e) for p, e in zip(ids, exposure, strict=True)},
    )


def ground_cosine(
    output: str, docs: list[str], preds: dict[str, str], embed_fn: EmbeddingFn
) -> Grounding:
    """Whole-text grounding by embedding similarity (Eq. 3-4). Cheap and weaker."""
    docs = [d for d in docs if d.strip()]
    preds = {p: o for p, o in preds.items() if o.strip()}
    if not (docs or preds) or not output.strip():
        return Grounding(None, dict.fromkeys(preds, 0.0), "cosine")
    out_vec = embed_fn(output)
    doc_sims = [max(0.0, cosine_similarity(out_vec, embed_fn(d))) for d in docs]
    pred_sims = {p: max(0.0, cosine_similarity(out_vec, embed_fn(o))) for p, o in preds.items()}
    by_docs = max(doc_sims, default=0.0)
    support = max([by_docs, *pred_sims.values()])
    budget = max(1.0, by_docs + sum(pred_sims.values()))
    return Grounding(
        H=float(np.clip(1.0 - support, 0.0, 1.0)),
        alpha={p: s / budget for p, s in pred_sims.items()},
        method="cosine",
    )
