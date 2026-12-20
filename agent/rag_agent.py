"""A real multi-step RAG agent: the thing CascadeGuard watches.

    plan → (search → reason) × number of sub-questions → answer

Each `reason` step answers one sub-question from the passages it found, reading the
earlier answers it depends on. The last step sees only the earlier answers, no passages.
A mistake early on really does spread: it changes what later steps search for and read.

`run` yields each step as it finishes, so a monitor can score it live. `tamper` plants an
error at a chosen step; the agent is not told, and carries on.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np

from core.graph.pipeline_graph import Document, Step

PLAN_PROMPT = """Split the question into simpler questions that are answered one after \
another. Use 2 to 4 lines. Write #1 for the answer to line 1, and so on.

Question: What is the capital of the country where the director of Amelie was born?
1. Who directed Amelie?
2. In which country was #1 born?
3. What is the capital of #2?

Question: {question}"""

REASON_PROMPT = """Passages:
{passages}
{notes}
Answer the question in one short full sentence, using only the {sources}.

Example question: Where was Marie Curie born?
Example answer: Marie Curie was born in Warsaw.

Question: {query}
Answer:"""

SHORT_PROMPT = """Give only the name, place, date or number that answers the question.

Question: Where was Marie Curie born?
Sentence: Marie Curie was born in Warsaw.
Short answer: Warsaw

Question: {query}
Sentence: {sentence}
Short answer:"""

ANSWER_PROMPT = """Notes:
{notes}

Question: {question}
Using only the notes, answer the question in one short full sentence that names the answer."""

_REF = re.compile(r"#(\d)")


@dataclass(frozen=True)
class Passage:
    title: str
    text: str


EmbedBatch = Callable[[list[str]], list[np.ndarray]]


class Retriever:
    """Top-k passages by embedding similarity."""

    def __init__(self, passages: Sequence[Passage], embed_batch: EmbedBatch) -> None:
        self.passages = list(passages)
        self._embed = embed_batch
        self._matrix = np.stack(embed_batch([f"{p.title}. {p.text}" for p in passages]))

    def search(self, query: str, k: int) -> list[Passage]:
        scores = self._matrix @ np.asarray(self._embed([query])[0])
        return [self.passages[i] for i in np.argsort(-scores)[:k]]


def parse_plan(text: str, question: str) -> list[str]:
    lines = re.findall(r"^\s*\d+[.)]\s*(.+?)\s*$", text, flags=re.MULTILINE)[:4]
    return lines or [question]


def step_ids(hops: int) -> list[str]:
    """s1_plan, s2_search, s3_reason, s4_search, s5_reason, ..., sN_answer"""
    kinds = ["plan", *(["search", "reason"] * hops), "answer"]
    return [f"s{i}_{kind}" for i, kind in enumerate(kinds, 1)]


class RagAgent:
    def __init__(self, llm: Callable[[str], str], embed_batch: EmbedBatch, top_k: int = 2) -> None:
        self.llm = llm
        self.embed_batch = embed_batch
        self.top_k = top_k

    def run(
        self,
        question: str,
        passages: Sequence[Passage],
        plan: Sequence[str] | None = None,
        tamper: Callable[[str, str], str] | None = None,
        prefix: Sequence[Step] = (),
    ) -> Iterator[Step]:
        """Yield the steps in order.

        `plan` fixes the sub-questions; without it the model writes them. `prefix` reuses
        steps that are already known instead of generating them again.
        """
        known = {s.id: s for s in prefix}
        retriever = Retriever(passages, self.embed_batch)

        def finish(step_id: str, make: Callable[[], Step]) -> Step:
            step = known.get(step_id) or make()
            if tamper is not None:
                step.output = tamper(step_id, step.output)
            return step

        def make_plan() -> Step:
            if plan is not None:
                text = "\n".join(f"{i}. {q}" for i, q in enumerate(plan, 1))
                return Step("s1_plan", "plan", text)
            prompt = PLAN_PROMPT.format(question=question)
            return Step("s1_plan", "plan", self.llm(prompt), prompt=prompt)

        first = finish("s1_plan", make_plan)
        yield first
        queries = parse_plan(first.output, question)
        ids = step_ids(len(queries))
        answers: list[Step] = []
        short: list[str] = []  # the bare answer of each reason step, to fill in "#1"

        for hop, raw_query in enumerate(queries):
            used = sorted({int(n) for n in _REF.findall(raw_query) if 0 < int(n) <= hop})
            sources = [answers[n - 1] for n in used]
            query = raw_query
            for n in used:
                short[n - 1] = short[n - 1] or self._short(queries[n - 1], answers[n - 1].output)
                query = query.replace(f"#{n}", short[n - 1])
            search_id, reason_id = ids[1 + 2 * hop], ids[2 + 2 * hop]
            found = finish(search_id, partial(self._search, search_id, query, retriever, sources))
            yield found
            step = finish(reason_id, partial(self._reason, reason_id, query, found, sources))
            answers.append(step)
            short.append("")
            yield step

        def conclude() -> Step:
            prompt = ANSWER_PROMPT.format(
                notes="\n".join(f"- {s.output}" for s in answers), question=question
            )
            return Step(
                ids[-1], "synthesize", self.llm(prompt), [], [s.id for s in answers], prompt=prompt
            )

        yield finish(ids[-1], conclude)

    def _short(self, query: str, sentence: str) -> str:
        reply = self.llm(SHORT_PROMPT.format(query=query, sentence=sentence)).strip()
        return reply.split("\n")[0].strip(" .\"'") or sentence

    def _search(self, step_id: str, query: str, retriever: Retriever, sources: list[Step]) -> Step:
        docs = [Document(p.title, p.text, p.title) for p in retriever.search(query, self.top_k)]
        return Step(
            step_id,
            "retrieve",
            "Found: " + "; ".join(d.doc_id for d in docs),
            docs,
            [s.id for s in sources] or ["s1_plan"],
            tool_invocation={"tool": "search", "query": query},
        )

    def _reason(self, step_id: str, query: str, found: Step, sources: list[Step]) -> Step:
        notes = "\n".join(f"- {s.output}" for s in sources)
        prompt = REASON_PROMPT.format(
            passages="\n".join(f"[{d.doc_id}] {d.content}" for d in found.retrieved_docs),
            notes=f"\nAlready known:\n{notes}\n" if notes else "",
            sources="passages and what is already known" if notes else "passages",
            query=query,
        )
        preds = [*(s.id for s in sources), found.id]
        return Step(step_id, "reason", self.llm(prompt), found.retrieved_docs, preds, prompt=prompt)
