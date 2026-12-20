"""The analysis, on made-up scores where the right answers are known."""

import json
import random
import re
from pathlib import Path

import pytest

from core.engine import CascadeGuardEngine
from eval import paper_numbers
from eval.analyze import Replay, Split, analyze, auroc, conformal_threshold, wilson
from tests.test_engine import cascade, make_engine


def fake_row(q: int, variant: str, rng: random.Random) -> dict:
    """Two reason steps and an answer. A planted error gives s3 high own risk, and the
    final answer relies on both steps, so it inherits half of it."""
    planted = variant != "base"

    def claim(preds, own, alpha):
        score = {"H": own, "alpha": alpha, "exposure": alpha, "ms": 10.0}
        return {
            "kind": "reason",
            "preds": preds,
            "nli": score,
            "cosine": score,
            "attention": alpha,
            "nli_docs_only": own,
            "cosine_docs_only": own,
            "selfcheck": own,
            "se": rng.random() * 0.2,
        }

    noise = lambda: rng.random() * 0.1  # noqa: E731
    return {
        "trace_id": f"q{q}#{variant}",
        "variant": variant,
        "clean": not planted,
        "final_correct": not planted,
        "origin": "s3" if planted else None,
        "meta": {"hops": 2 + q % 3},
        "final_vs_all_docs": noise(),
        "steps": {
            "s1": {"kind": "plan", "preds": []},
            "s3": claim(["s1"], 0.9 if planted else noise(), {}),
            "s5": claim(["s1"], noise(), {}),
            "s6": claim(["s3", "s5"], noise(), {"s3": 0.5, "s5": 0.5}),
        },
    }


def fake_rows(first: int, n: int, rng: random.Random) -> list[dict]:
    natural = fake_row(first + n, "injected0", rng)
    natural |= {"trace_id": f"q{first + n}#base", "variant": "base"}
    return [
        *(fake_row(q, v, rng) for q in range(first, first + n) for v in ("base", "injected0")),
        natural,
    ]


@pytest.fixture(scope="module")
def summary():
    rng = random.Random(0)
    test = fake_rows(1000, 100, rng)
    return analyze(fake_rows(0, 100, rng), test, separate={f"q{q}" for q in range(1000, 1101)})


def by_name(summary):
    return {d["name"]: d for group in summary["detectors"].values() for d in group}


def test_finds_what_is_there_and_nothing_where_nothing_is(summary):
    found = by_name(summary)
    assert found["CascadeGuard"]["detection"]["value"] == 1.0
    assert found["CascadeGuard"]["auroc"] == 1.0
    assert found["Cascade score"]["auroc"] == 1.0  # inherited risk shows at the final step
    for blind in ("Own risk", "Final answer against all documents"):
        assert 0.35 < found[blind]["auroc"] < 0.65


def test_names_the_origin(summary):
    top1 = summary["localization_planted"]["top1"]
    assert top1["CascadeGuard"]["value"] == 1.0
    assert top1["Blame the final step"]["value"] == 0.0


def test_false_alarms_follow_the_target(summary):
    for point in summary["far_curve"]:
        assert point["peak"] <= point["target"] + 0.03
        assert point["cusum"] <= point["target"] + 0.03


def test_a_question_cannot_be_in_both_sets():
    rows = fake_rows(0, 30, random.Random(0))
    with pytest.raises(ValueError, match="both"):
        Split(rows, rows[:1])


def test_statistics():
    assert auroc([0, 1], [1, 2]) == pytest.approx(0.875)
    assert wilson(5, 10) == pytest.approx([0.2366, 0.7634], abs=1e-4)
    assert conformal_threshold([1, 2, 3, 4], 0.2) == 4
    assert conformal_threshold([1, 2, 3], 0.2) == float("inf")


def test_replay_gives_the_same_scores_as_the_live_engine():
    engine: CascadeGuardEngine = make_engine()
    result = engine.analyze_run(cascade(lie_at=2))
    steps = {
        n: {"kind": "reason", "preds": list(s.alpha), "nli": {"H": s.H, "alpha": s.alpha}}
        for n, s in result.steps.items()
    }
    replay = Replay(
        {"steps": {n: {**s, "attention": {}} for n, s in steps.items()}}, second_look=False
    )
    assert replay.series == [(s.depth, s.chrs) for s in result.steps.values()]


def test_every_number_the_paper_uses_comes_from_the_summary(summary):
    numbers = paper_numbers.numbers(summary)
    charm = json.loads(paper_numbers.CHARM.read_text(encoding="utf-8"))
    numbers |= paper_numbers.charm_numbers(charm)
    tables = paper_numbers.tables(summary, charm)
    text = "".join(p.read_text(encoding="utf-8") for p in Path("paper").glob("*.tex"))
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", text)) | set(numbers)
    for name in re.findall(
        r"\\((?:Ours|No[LP]|Step|Final|Loc|Look|Alert|Thm|Lat|Charm|N[A-Z])\w*)", text
    ):
        assert name in defined, f"the paper uses \\{name}, which nothing defines"
    assert all(
        f"\\newcommand{{\\{t}}}" in tables
        for t in ("BaselineRows", "CharmRows", "LocalizationRows")
    )
