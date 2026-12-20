"""Grounding, attention reliance, semantic entropy and CHRS, with hand-checked numbers."""

import math

import numpy as np
import pytest

from core.embeddings import HashingEmbedder
from core.scoring.grounding import ground_cosine, ground_nli, split_sentences
from core.scoring.propagation import attention_reliance
from core.scoring.risk_combiner import chrs
from core.scoring.semantic_entropy import (
    UnmonitoredStepError,
    cluster_by_meaning,
    semantic_entropy,
)


def table(scores: dict[tuple[str, str], float]):
    return lambda premise, claim: scores.get((premise, claim), 0.0)


class TestGroundNli:
    def test_unsupported_claim_is_the_steps_own_risk(self):
        g = ground_nli("Claim.", ["doc"], {"p": "prev"}, table({}))
        assert g.H == 1.0 and g.alpha == {"p": 0.0}

    def test_repeating_an_earlier_step_is_inherited_not_own(self):
        g = ground_nli("Claim.", ["doc"], {"p": "prev"}, table({("prev", "Claim."): 1.0}))
        assert g.H == 0.0 and g.alpha == {"p": 1.0}

    def test_checking_a_document_halves_the_reliance(self):
        both = table({("prev", "Claim."): 1.0, ("doc", "Claim."): 1.0})
        g = ground_nli("Claim.", ["doc"], {"p": "prev"}, both)
        assert g.H == 0.0 and g.alpha == {"p": 0.5}

    def test_averages_over_sentences(self):
        g = ground_nli("One. Two.", ["doc"], {}, table({("doc", "One."): 1.0}))
        assert g.H == pytest.approx(0.5)

    def test_claim_needing_two_documents_uses_them_joined(self):
        g = ground_nli("Claim.", ["d1", "d2"], {}, table({("d1\nd2", "Claim."): 0.9}))
        assert g.H == pytest.approx(0.1)

    def test_sentence_combining_two_steps_relies_on_both(self):
        joint_only = table({("o1\no2", "Claim."): 1.0})
        g = ground_nli("Claim.", [], {"p1": "o1", "p2": "o2"}, joint_only)
        assert g.H == 0.0 and g.alpha == {"p1": 0.5, "p2": 0.5}

    def test_reliance_never_exceeds_the_budget(self):
        preds = {f"p{i}": f"o{i}" for i in range(4)}
        g = ground_nli("Claim.", [], preds, lambda p, c: 1.0)
        assert sum(g.alpha.values()) == pytest.approx(1.0)

    def test_no_context_means_not_applicable(self):
        assert ground_nli("A plan.", [], {}, table({})).H is None


def test_ground_cosine_separates_copy_from_unrelated():
    emb = HashingEmbedder()
    copy = ground_cosine("Paris is in France", ["Paris is in France"], {}, emb)
    other = ground_cosine("Paris is in France", ["quarterly tax ledger"], {}, emb)
    assert copy.H < 0.01 and other.H > 0.6


def test_split_sentences():
    assert split_sentences("It cost 3.5 dollars. He paid!\n- Then left.") == [
        "It cost 3.5 dollars.",
        "He paid!",
        "Then left.",
    ]


class TestAttentionReliance:
    def test_eq6_by_hand(self):
        """Rows give .75/.25 and .25/.75, so each span averages .5."""
        att = np.array([[0.75, 0.25], [0.25, 0.75]])
        assert attention_reliance(att, {"a": (0, 1), "b": (1, 2)}) == {"a": 0.5, "b": 0.5}

    def test_attention_on_documents_is_not_credited_to_steps(self):
        assert attention_reliance(np.array([[0.2, 0.8]]), {"a": (0, 1)}) == pytest.approx(
            {"a": 0.2}
        )

    def test_nan_is_an_error_not_a_zero(self):
        with pytest.raises(ValueError, match="NaN"):
            attention_reliance(np.array([[np.nan, 1.0]]), {"a": (0, 1)})

    def test_overlapping_spans_rejected(self):
        with pytest.raises(ValueError, match="overlap"):
            attention_reliance(np.ones((1, 3)), {"a": (0, 2), "b": (1, 3)})


class TestSemanticEntropy:
    def run(self, answers, entail, K):
        it = iter(answers)
        return semantic_entropy("s", "prompt", lambda p: next(it), entail, {"s"}, K=K)

    def test_agreement_is_zero_and_total_disagreement_is_one(self):
        assert self.run(["same"] * 8, lambda a, b: 1.0, 8) == 0.0
        assert self.run([f"a{i}" for i in range(8)], lambda a, b: 0.0, 8) == pytest.approx(1.0)

    def test_half_and_half(self):
        se = self.run(["x", "x", "y", "y"], lambda a, b: 0.0, 4)
        assert se == pytest.approx(math.log(2) / math.log(4))

    def test_one_way_entailment_does_not_merge(self):
        assert len(cluster_by_meaning(["A", "B"], lambda a, b: 0.9 if a == "A" else 0.1)) == 2

    def test_refuses_unmonitored_steps(self):
        with pytest.raises(UnmonitoredStepError):
            semantic_entropy("s", "p", lambda p: "x", lambda a, b: 1.0, {"other"})


def test_chrs_by_hand():
    assert chrs(0.5, 0.25, lam=0.6) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        chrs(0.5, 0.5, lam=1.5)
