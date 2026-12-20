"""MuSiQue (Trivedi et al., TACL 2022, CC BY 4.0): questions that need 2 to 4 facts.

Each question comes with 20 passages and, unlike most datasets, its sub-questions and the
right answer to EACH of them. So we know not only whether a run failed but at which step
it first went wrong. Downloaded from Hugging Face on first use.
"""

from __future__ import annotations

import random
import re
import string
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from agent.rag_agent import Passage

# The original gives 20 passages per question, built to mislead. A 3B model then almost
# never finishes a run correctly, and correct runs are what a monitor is calibrated on.
DISTRACTORS = 4


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    answers: tuple[str, ...]  # accepted final answers
    plan: tuple[str, ...]  # sub-questions; "#2" means "the answer to sub-question 2"
    step_answers: tuple[str, ...]  # the right answer to each sub-question
    passages: tuple[Passage, ...]

    @property
    def hops(self) -> int:
        return len(self.plan)


# MuSiQue words some sub-questions as database relations; these are the common ones that
# read badly as "What is the <relation> of X?".
_RELATIONS = {
    "located in the administrative territorial entity": "In which county, state or region is {}?",
    "shares border with": "Which place shares a border with {}?",
    "country": "Which country is {} in or from?",
    "country of citizenship": "Which country is {} a citizen of?",
    "place of birth": "Where was {} born?",
    "place of death": "Where did {} die?",
    "performer": "Who is the performer of {}?",
    "spouse": "Who is the spouse of {}?",
    "child": "Who is a child of {}?",
    "father": "Who is the father of {}?",
    "mother": "Who is the mother of {}?",
    "sibling": "Who is a sibling of {}?",
    "cast member": "Who is a cast member of {}?",
    "producer": "Who or what company produced {}?",
    "director": "Who directed {}?",
    "author": "Who wrote {}?",
    "creator": "Who created {}?",
    "winner": "Who won {}?",
    "record label": "What is the record label of {}?",
    "educated at": "Where was {} educated?",
    "employer": "Who employed {}?",
    "work location": "In which city did {} work?",
    "residence": "Where did {} live?",
    "headquarters location": "Where is the headquarters of {}?",
    "location of formation": "Where was {} formed?",
    "named after": "What is {} named after?",
    "part of": "What is {} part of?",
    "owned by": "Who owns {}?",
    "manufacturer": "Who makes {}?",
    "founded by": "Who founded {}?",
    "original network": "On which network did {} first air?",
    "member of political party": "Which political party does {} belong to?",
}


def _readable(sub_question: str) -> str:
    """Turn "Green >> performer" into "Who is the performer of Green?"."""
    subject, arrow, relation = (part.strip() for part in sub_question.partition(" >> "))
    if not arrow:
        return subject[0].upper() + subject[1:]
    return _RELATIONS.get(relation, f"What is the {relation} of {{}}?").format(subject)


def _normalize(text: str) -> str:
    text = "".join(c if c not in string.punctuation else " " for c in text.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains_answer(sentence: str, answers: tuple[str, ...]) -> bool:
    """True when the sentence contains one of the answers as whole words."""
    padded = f" {_normalize(sentence)} "
    return any(_normalize(a) and f" {_normalize(a)} " in padded for a in answers)


def _rows() -> list[dict[str, Any]]:
    from datasets import load_dataset

    return list(load_dataset("dgslibisey/MuSiQue", split="validation"))


def _question(row: dict[str, Any]) -> Question:
    """Keeps every passage that holds a needed fact, plus DISTRACTORS of the others."""
    parts = row["question_decomposition"]
    needed = [p for p in row["paragraphs"] if p["is_supporting"]]
    others = [p for p in row["paragraphs"] if not p["is_supporting"]]
    rng = random.Random(row["id"])
    kept = needed + rng.sample(others, min(DISTRACTORS, len(others)))
    rng.shuffle(kept)
    return Question(
        qid=row["id"],
        text=row["question"],
        answers=(row["answer"], *row["answer_aliases"]),
        plan=tuple(_readable(p["question"]) for p in parts),
        step_answers=tuple(p["answer"] for p in parts),
        passages=tuple(Passage(p["title"], p["paragraph_text"]) for p in kept),
    )


def load_questions(per_hop: int, seed: int = 13, skip: int = 0) -> list[Question]:
    """`per_hop` questions with each of 2, 3 and 4 hops, always the same for a seed.

    `skip` leaves out the first questions of each group: those are the development set.
    """
    groups: dict[int, list[Question]] = defaultdict(list)
    for row in _rows():
        q = _question(row)
        groups[q.hops].append(q)
    picked = []
    for hops in sorted(groups):
        random.Random(f"{seed}-{hops}").shuffle(groups[hops])
        picked.append(groups[hops][skip : skip + per_hop])
    return [q for trio in zip(*picked, strict=False) for q in trio]  # 2, 3, 4, 2, 3, 4, ...


def without_shared_parts(test: list[Question], dev: list[Question]) -> list[str]:
    """Ids of test questions that have no sub-question in common with any of `dev`.

    MuSiQue builds its questions from a pool of sub-questions and reuses many of them.
    """

    def parts(q: Question) -> set[tuple[str, str]]:
        return set(zip(q.plan, q.step_answers, strict=True))

    seen = {p for q in dev for p in parts(q)}
    return [q.qid for q in test if not parts(q) & seen]


def _shape(answer: str) -> str:
    if re.fullmatch(r"\d{4}", answer):
        return "year"
    if any(c.isdigit() for c in answer):
        return "number"
    return f"name{min(len(answer.split()), 4)}" if answer[:1].isupper() else "phrase"


class WrongAnswers:
    """Picks believable wrong answers: right answers to OTHER questions of the same type.

    Same type means the question opens the same way ("Who directed ...") and the answer
    has the same shape (year, number, name of so many words). No model is involved, so the
    planted errors do not favour any detector.
    """

    def __init__(self) -> None:
        self._pool: dict[str, set[str]] = defaultdict(set)
        for row in _rows():
            for part in row["question_decomposition"]:
                for key in self._keys(_readable(part["question"]), part["answer"]):
                    self._pool[key].add(part["answer"])

    @staticmethod
    def _keys(question: str, answer: str) -> list[str]:
        shape = _shape(answer)
        words = question.split()
        return [f"{' '.join(words[:3])}|{shape}", f"{words[0]}|{shape}", shape]

    def pick(self, question: str, right: str, avoid: str, rng: random.Random) -> str | None:
        for key in self._keys(question, right):
            options = sorted(
                a for a in self._pool.get(key, ()) if not contains_answer(avoid + " " + right, (a,))
            )
            if options:
                return rng.choice(options)
        return None


def plant_error(sentence: str, right: str, wrong: str) -> str | None:
    """Swap the right answer for the wrong one inside the sentence."""
    pattern = re.compile(rf"(?<!\w){re.escape(right)}(?!\w)", flags=re.IGNORECASE)
    changed, n = pattern.subn(lambda _: wrong, sentence)
    return changed if n and not contains_answer(changed, (right,)) else None
