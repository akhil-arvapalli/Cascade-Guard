"""Second look: ask the model again when a claim seems unsupported.

The entailment model is sometimes wrong, and about one clean run in four contains a step
it objects to for no good reason. Re-asking the language model makes different mistakes:
if it keeps giving the same answer, the first objection was probably unfair; if it answers
differently each time, the claim was probably made up.

    own risk = unsupported × disagreement     when unsupported ≥ GATE
    own risk = unsupported                    otherwise (too low to matter, so not asked)

It costs K model calls, but only on suspicious steps.
"""

from __future__ import annotations

from collections.abc import Callable

from core.scoring.grounding import EntailmentFn, entail_many, split_sentences

GATE = 0.2


def sample_many(generate_fn: Callable[[str], str], prompt: str, k: int) -> list[str]:
    """K answers to one prompt, in one batch when the model can do that."""
    sampler = getattr(generate_fn, "sample", None)
    return list(sampler(prompt, k)) if sampler else [generate_fn(prompt) for _ in range(k)]


def disagreement(output: str, samples: list[str], entail_fn: EntailmentFn) -> float:
    """How little the fresh answers back what the step said, from 0 to 1."""
    sentences = split_sentences(output)
    if not sentences or not samples:
        return 0.0
    backed = entail_many(entail_fn, [(s, claim) for claim in sentences for s in samples])
    return 1.0 - sum(backed) / len(backed)
