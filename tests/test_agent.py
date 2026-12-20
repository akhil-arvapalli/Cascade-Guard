"""The demo agent and the error planter, with a scripted language model."""

import random

from agent.rag_agent import Passage, RagAgent, parse_plan, step_ids
from core.embeddings import HashingEmbedder
from eval.musique import (
    Question,
    WrongAnswers,
    contains_answer,
    plant_error,
    without_shared_parts,
)

EMB = HashingEmbedder()
PASSAGES = [
    Passage("Ann Lee", "Ann Lee was born in Oslo."),
    Passage("Oslo", "Oslo is in Norway."),
    Passage("Rome", "Rome is in Italy."),
]
PLAN = ["Where was Ann Lee born?", "Which country is #1 in?"]


def scripted(prompt: str) -> str:
    if prompt.startswith("Give only"):
        return prompt.split("Sentence: ")[-1].split(" in ")[1].split(".")[0]
    if prompt.startswith("Notes"):
        return "The answer is " + prompt.split(" is in ")[1].split(".")[0] + "."
    asked = prompt.split("Question: ")[-1]
    if "country" in asked:
        return "Rome is in Italy." if "Rome" in asked else "Oslo is in Norway."
    return "Ann Lee was born in Oslo."


def test_planted_error_changes_everything_after_it():
    agent = RagAgent(scripted, lambda texts: [EMB(t) for t in texts], top_k=2)
    question = "Which country was Ann Lee born in?"
    base = list(agent.run(question, PASSAGES, plan=PLAN))
    assert [s.id for s in base] == step_ids(2) and base[-1].output == "The answer is Norway."
    assert base[4].predecessors == ["s3_reason", "s4_search"]

    lie = "Ann Lee was born in Rome."
    bad = list(
        agent.run(
            question,
            PASSAGES,
            plan=PLAN,
            prefix=base[:3],
            tamper=lambda sid, out: lie if sid == "s3_reason" else out,
        )
    )
    searched = [run[3].tool_invocation["query"] for run in (base, bad)]
    assert searched == ["Which country is Oslo in?", "Which country is Rome in?"]
    assert bad[-1].output == "The answer is Italy."


def test_independent_steps_do_not_depend_on_each_other():
    agent = RagAgent(lambda p: "x", lambda texts: [EMB(t) for t in texts])
    steps = {s.id: s for s in agent.run("q", PASSAGES, plan=["A?", "B?", "#1 and #2?"])}
    assert steps["s4_search"].predecessors == ["s1_plan"]
    assert steps["s5_reason"].predecessors == ["s4_search"]
    assert steps["s7_reason"].predecessors == ["s3_reason", "s5_reason", "s6_search"]
    assert steps["s8_answer"].predecessors == ["s3_reason", "s5_reason", "s7_reason"]


def test_parse_plan_falls_back_to_the_question():
    assert parse_plan("1. A?\n2) B #1?", "Q?") == ["A?", "B #1?"]
    assert parse_plan("no idea", "Q?") == ["Q?"]


def test_questions_with_a_common_part_are_found():
    def question(qid, *parts):
        plan, answers = zip(*parts, strict=True)
        return Question(qid, "", ("x",), plan, answers, ())

    dev = [question("d", ("Who wrote A?", "Bo"), ("Where was #1 born?", "Oslo"))]
    same = question("same", ("Who wrote A?", "Bo"), ("How old is #1?", "50"))
    only_wording = question("wording", ("Who wrote C?", "Di"), ("Where was #1 born?", "Rome"))
    assert without_shared_parts([same, only_wording], dev) == ["wording"]


class TestPlantedErrors:
    def test_swaps_the_answer_and_nothing_else(self):
        assert plant_error("Ann was born in Oslo.", "oslo", "Rome") == "Ann was born in Rome."
        assert plant_error("Ann was born in Norway.", "Oslo", "Rome") is None

    def test_wrong_answer_has_the_same_type(self):
        pool = WrongAnswers.__new__(WrongAnswers)
        pool._pool = {"Who directed Green?|name2": {"Tom Hall", "Ann Lee"}, "name2": {"New York"}}
        picked = pool.pick("Who directed Green?", "Ann Lee", "", random.Random(0))
        assert picked == "Tom Hall"

    def test_grading_needs_whole_words(self):
        assert contains_answer("It has twenty-two (22) episodes.", ("22",))
        assert not contains_answer("It was 1975.", ("197",))
