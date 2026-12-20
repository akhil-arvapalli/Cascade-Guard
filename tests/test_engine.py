"""The engine on whole runs, with a fake entailment model that knows a few facts."""

import pytest

from core.detection.detector import Calibration
from core.embeddings import HashingEmbedder
from core.engine import CascadeGuardEngine
from core.graph.pipeline_graph import Document, PipelineGraph, Step
from core.scoring.cascade_score import compute_h_cascade, compute_influence

DOC = "The Eiffel Tower is in Paris."
LIE = "The Eiffel Tower is in Berlin."


def same_city(premise: str, claim: str) -> float:
    return float(any(c in premise and c in claim for c in ("Paris", "Berlin")))


def make_engine(**kw) -> CascadeGuardEngine:
    kw.setdefault("calibration", Calibration(h=0.5, n_runs=40))
    kw.setdefault("entail_fn", same_city)
    return CascadeGuardEngine(kw.pop("config", {}), HashingEmbedder(), **kw)


def cascade(lie_at: int | None, n: int = 5) -> PipelineGraph:
    """Step 0 reads the document; each later step repeats the one before."""
    g = PipelineGraph("chain")
    for i in range(n):
        lying = lie_at is not None and i >= lie_at
        g.add_step(
            Step(
                id=f"s{i}",
                kind="reason",
                output=LIE if lying else DOC,
                retrieved_docs=[Document("d", DOC)] if i == 0 else [],
                predecessors=[f"s{i - 1}"] if i else [],
                prompt="Where is the tower?",
            )
        )
    return g


class TestRuns:
    def test_clean_run_is_quiet_at_any_length(self):
        for n in (3, 5, 8, 20):
            result = make_engine().analyze_run(cascade(None, n))
            assert not result.alerted and result.max_chrs == 0.0

    def test_lie_is_carried_forward_and_traced_back(self):
        result = make_engine().analyze_run(cascade(lie_at=2))
        s = result.steps
        assert s["s2"].H == 1.0  # the step that lied
        assert s["s3"].H == s["s4"].H == 0.0  # later steps look clean on their own...
        assert s["s4"].inherited == 1.0  # ...but carry the whole risk
        assert result.alerted and result.alerts[0].root_causes[0].step_id == "s2"

    def test_scores_match_the_reference_formulas(self):
        g = cascade(lie_at=1)
        r = make_engine().analyze_run(g)
        assert {n: s.h_cascade for n, s in r.steps.items()} == pytest.approx(
            compute_h_cascade(g, r.alpha, r.H)
        )
        assert max(compute_influence(g, r.alpha)["s4"].values()) <= 1

    def test_analyzing_twice_gives_the_same_answer(self):
        engine, g = make_engine(), cascade(lie_at=2)
        first = engine.analyze_run(g, run_id="r").steps["s4"].s_n
        assert engine.analyze_run(g, run_id="r").steps["s4"].s_n == first


class TestSession:
    def test_alert_comes_during_the_run(self):
        session = make_engine().start_run("live")
        for node in cascade(lie_at=1).nodes.values():
            session.add_step(node)
            if session.alert:
                break
        assert session.alert is not None and len(session.scores) < 5

    def test_preview_changes_nothing(self):
        session = make_engine().start_run("live")
        session.add_step(Step(id="a", kind="retrieve", output=DOC))
        bad = Step(id="b", kind="reason", output=LIE, predecessors=["a"])
        before = session.detector.S
        assert session.preview(bad).H == 1.0
        assert session.detector.S == before and "b" not in session.graph.nodes
        assert session.add_step(bad).s_n == session.detector.S

    def test_unknown_predecessor_is_an_error(self):
        session = make_engine().start_run("live")
        with pytest.raises(ValueError):
            session.preview(Step(id="b", kind="reason", output="x", predecessors=["ghost"]))


def test_plans_and_retrievals_carry_no_risk_but_documents_count_as_evidence():
    session = make_engine().start_run("live")
    plan = Step(id="p", kind="plan", output="Find the tower in Berlin.")
    search = Step(
        id="r",
        kind="retrieve",
        output="Found: d",
        predecessors=["p"],
        retrieved_docs=[Document("d", DOC)],
    )
    assert session.add_step(plan).H is None and session.add_step(search).H is None
    good = session.preview(Step(id="a", kind="reason", output=DOC, predecessors=["r"]))
    bad = session.preview(Step(id="b", kind="reason", output=LIE, predecessors=["p", "r"]))
    assert good.H == 0.0 and bad.H == 1.0 and bad.inherited == 0.0


def test_a_documents_title_is_part_of_the_evidence():
    seen = []
    engine = make_engine(entail_fn=lambda p, c: seen.append(p) or 1.0)
    doc = Document("7", "The current Chief Justice is A. Khan.", title="Chief Justice of Pakistan")
    engine.start_run("t").preview(Step("a", "reason", "Khan is Chief Justice.", [doc]))
    assert seen == ["Chief Justice of Pakistan. The current Chief Justice is A. Khan."]


class TestSecondLook:
    def ask(self, claim, answers):
        asked = []
        engine = make_engine(generate_fn=lambda p: asked.append(p) or answers)
        step = Step("a", "reason", claim, [Document("d", DOC)], prompt="Where is the tower?")
        return engine.start_run("t").preview(step), asked

    def test_supported_claims_are_not_asked_again(self):
        score, asked = self.ask(DOC, DOC)
        assert score.H == 0.0 and score.disagreement is None and asked == []

    def test_a_made_up_claim_is_confirmed(self):
        score, asked = self.ask(LIE, DOC)
        assert asked == ["Where is the tower?"] * 10
        assert score.disagreement == 1.0 and score.H == 1.0 and score.fidelity == "full"

    def test_a_claim_the_model_stands_by_is_cleared(self):
        score, _ = self.ask(LIE, LIE)
        assert score.unsupported == 1.0 and score.disagreement == 0.0 and score.H == 0.0

    def test_without_a_prompt_the_first_judgement_stands(self):
        engine = make_engine(generate_fn=lambda p: LIE)
        score = engine.start_run("t").preview(Step("a", "reason", LIE, [Document("d", DOC)]))
        assert score.disagreement is None and score.H == 1.0


class TestEntropyPlacement:
    def test_entropy_runs_only_on_monitored_steps(self):
        prompts = []
        config = {"semantic_entropy": {"enabled": True}}
        engine = make_engine(config=config, generate_fn=lambda p: prompts.append(p) or DOC)
        engine._placement_cache.put("chain", {"s2"})
        result = engine.analyze_run(cascade(None))
        assert [n for n, s in result.steps.items() if s.se is not None] == ["s2"]
        assert prompts == ["Where is the tower?"] * engine.se_k  # the step's input, not output
        assert result.steps["s2"].fidelity == "full"

    def test_budget_limits_the_monitor_set(self):
        engine = make_engine(config={"monitor_placement": {"budget_B": 2.0}})
        result = engine.analyze_run(cascade(lie_at=2))
        g = cascade(lie_at=2)
        monitors = engine.refresh_placement("chain", [(g, result.H, result.alpha)])
        assert 1 <= len(monitors) <= 2


def test_calibrate_from_results():
    engine = make_engine(entail_fn=lambda p, c: 0.8)
    clean = [engine.analyze_run(cascade(None)) for _ in range(40)]
    cal = engine.calibrate(clean)
    assert cal.calibrated and engine.calibration is cal
    assert not engine.analyze_run(cascade(None)).alerted


def test_nli_tier_requires_a_model():
    with pytest.raises(ValueError, match="entailment"):
        CascadeGuardEngine({"scoring": {"tier": "nli"}}, HashingEmbedder())
