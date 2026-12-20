"""The arithmetic of the CHARM comparison, on numbers small enough to check by hand."""

from __future__ import annotations

import pytest

from eval.charm import (
    AS_DOWNLOADED,
    ENTAILMENT,
    LITERAL,
    NEUTRAL,
    READINGS,
    Reading,
    calibrated,
    drift_anomaly,
    inflation_anomaly,
    named_step,
    signals,
    without_confidence,
)


def stage(sid: str, claim: bool = True, **changes: object) -> dict:
    return {
        "id": sid,
        "claim": claim,
        "nli_first": [0.0, 1.0, 0.0],
        "nli_best": [0.0, 1.0, 0.0],
        "ours_first": 1.0,
        "ours_best": 1.0,
        "similar_all": 1.0,
        "similar_statements": 1.0,
        "confidence": 0.9 if claim else None,
        **changes,
    }


def test_a_supported_run_gives_no_signal():
    run = [stage("s1", claim=False, similar_all=None), stage("s2"), stage("s3")]
    assert set(signals(run, LITERAL).values()) == {0.0}


def test_the_three_parts_are_weighted_as_published():
    ungrounded = stage("s2", nli_first=[0.0, 0.0, 1.0])
    drifted = stage("s3", similar_all=0.0)
    run = [stage("s1", claim=False, similar_all=None), ungrounded, drifted]
    got = signals(run, LITERAL)
    assert got["s2"] == pytest.approx(0.4)
    assert got["s3"] == pytest.approx(0.4)


def test_drift_starts_above_the_published_threshold():
    assert drift_anomaly(1 - 0.18) == pytest.approx(0.0)
    assert drift_anomaly(1 - 0.59) == pytest.approx(0.5)


def test_confidence_is_only_suspicious_when_it_rises():
    assert inflation_anomaly(0.9, 0.2) == 0.0
    expected = (calibrated(0.95) - calibrated(0.2)) / 0.85
    assert inflation_anomaly(0.2, 0.95) == pytest.approx(expected)


def test_a_search_does_not_reset_the_confidence():
    run = [stage("a", confidence=0.2), stage("b", claim=False), stage("c", confidence=0.95)]
    assert signals(run, LITERAL)["c"] == pytest.approx(0.2 * inflation_anomaly(0.2, 0.95))


def test_contradiction_fallback_needs_more_than_035():
    reading = Reading(confidence="contradiction")
    weak = [stage("a", nli_first=[0.3, 0.7, 0.0])]
    strong = [stage("a", nli_first=[0.8, 0.2, 0.0])]
    assert signals(weak, reading)["a"] == pytest.approx(0.4 * 0.3)
    assert signals(strong, reading)["a"] == pytest.approx(0.4 * 0.8 + 0.2 * 0.8)


def test_the_published_label_mistake_turns_support_into_suspicion():
    run = [stage("a")]
    assert (LITERAL.label, AS_DOWNLOADED.label) == (ENTAILMENT, NEUTRAL)
    assert signals(run, LITERAL)["a"] == 0.0
    assert signals(run, AS_DOWNLOADED)["a"] == pytest.approx(0.4)


def test_statement_readings_skip_later_searches():
    run = [stage("s1", claim=False), stage("s2"), stage("s3", claim=False), stage("s4")]
    assert list(signals(run, Reading(stages="statements"))) == ["s1", "s2", "s4"]


def test_the_named_step_is_the_most_suspicious_statement():
    run = [
        stage("s1", claim=False, nli_first=[0.0, 0.0, 1.0]),
        stage("s2", nli_first=[0.0, 0.4, 0.6]),
        stage("s3"),
    ]
    assert named_step(run, LITERAL) == "s2"


def test_a_planted_answer_does_not_blame_the_step_after_it():
    """The planted step has a tiny probability; the next one is normal again."""
    planted = stage("s2", nli_first=[0.0, 0.4, 0.6], confidence=0.02)
    run = [stage("s1", claim=False), planted, stage("s3", nli_first=[0.0, 0.5, 0.5])]
    assert named_step(run, LITERAL) == "s3"
    assert named_step(run, without_confidence(LITERAL)) == "s2"


def test_twelve_different_readings_are_tried():
    assert len({r.name for r in READINGS}) == 12
    assert LITERAL in READINGS
