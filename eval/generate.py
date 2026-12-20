"""Build CascadeBench: real agent runs with the first wrong step known.

    python -m eval.generate --dev     # 660 development questions: design and calibration
    python -m eval.generate           # 360 test questions, never seen during development

For every question the agent runs once untouched ("base"). MuSiQue gives the right answer
to every sub-question, so we can see whether the run was right all the way and, if not,
which step went wrong first. If it was right, the run is repeated up to twice with the
answer of one random step swapped for a wrong one of the same type ("injected"), and the
agent carries on for real from there.

Every question is saved as soon as it finishes and skipped on restart: stop any time.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from agent.rag_agent import RagAgent
from core.graph.pipeline_graph import Step
from eval import traces
from eval.musique import (
    Question,
    WrongAnswers,
    contains_answer,
    load_questions,
    plant_error,
    without_shared_parts,
)

DEV_PER_HOP = 220
PLANTS = 2  # planted errors per fully correct run, each at a different step
OUT = Path("eval/results/traces.jsonl")
DEV_OUT = Path("eval/results/dev_traces.jsonl")
SEPARATE = Path("eval/results/separate_questions.json")  # test questions unlike any dev one


def add_attention(llm: Any, steps: list[Step]) -> None:
    """Measure Eq. 6 for every step that read an earlier claim."""
    outputs = {s.id: s.output for s in steps if s.kind in ("reason", "synthesize")}
    for step in steps:
        inputs = {p: outputs[p] for p in step.predecessors if outputs.get(p)}
        if step.id in outputs and inputs and step.output and step.attention_alpha is None:
            assert step.prompt is not None
            step.attention_alpha = llm.attention_alpha(step.prompt, step.output, inputs)


def to_trace(q: Question, variant: str, steps: list[Step], meta: dict[str, Any], **extra: Any):
    reasons = [s for s in steps if s.kind == "reason"]
    correct = {
        s.id: contains_answer(s.output, (a,)) for s, a in zip(reasons, q.step_answers, strict=True)
    }
    correct[steps[-1].id] = contains_answer(steps[-1].output, q.answers)
    return traces.Trace(
        trace_id=f"{q.qid}#{variant}",
        question=q.text,
        variant=variant,
        steps=[traces.step_record(s) for s in steps],
        step_correct=correct,
        origin=next((sid for sid, ok in correct.items() if not ok), None),
        meta={**meta, "hops": q.hops},
        **extra,
    )


def inject(
    agent: RagAgent, q: Question, base: list[Step], pool: WrongAnswers, rng: random.Random
) -> Iterator[tuple[list[Step], dict[str, str]]]:
    """Rerun from a corrupted step, for up to PLANTS different steps."""
    hops = list(range(q.hops))
    rng.shuffle(hops)
    said = " ".join([q.text, *q.step_answers])
    made = 0
    for hop in hops:
        at = 2 + 2 * hop  # plan, then (search, reason) per hop
        target, right = base[at], q.step_answers[hop]
        wrong = pool.pick(q.plan[hop], right, said, rng)
        output = plant_error(target.output, right, wrong) if wrong else None
        if wrong is None or output is None:
            continue
        changed = dataclasses.replace(target, output=output, attention_alpha=None)
        prefix = [*base[:at], changed]
        yield (
            list(agent.run(q.text, q.passages, plan=q.plan, prefix=prefix)),
            {"right": right, "wrong": wrong},
        )
        made += 1
        if made == PLANTS:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CascadeBench runs.")
    parser.add_argument("--per-hop", type=int, default=120)
    parser.add_argument("--dev", action="store_true", help="the separate development set")
    parser.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or (DEV_OUT if args.dev else OUT)
    questions = (
        load_questions(DEV_PER_HOP) if args.dev else load_questions(args.per_hop, skip=DEV_PER_HOP)
    )
    if not args.dev:
        separate = without_shared_parts(questions, load_questions(DEV_PER_HOP))
        SEPARATE.write_text(json.dumps(separate, indent=0), encoding="utf-8")
    done = {t.qid for t in traces.read(out) if t.variant == "base"}
    todo = [q for q in questions if q.qid not in done]
    print(f"{len(done)} questions done, {len(todo)} to go", flush=True)
    if not todo:
        return 0

    from core.models import LocalLLM, SemanticEmbedder

    llm, pool = LocalLLM(args.llm), WrongAnswers()
    agent = RagAgent(llm, SemanticEmbedder().batch)
    meta = {"llm": args.llm}
    started, clean, injected = time.time(), 0, 0
    for i, q in enumerate(todo, 1):
        base = list(agent.run(q.text, q.passages, plan=q.plan))
        if to_trace(q, "base", base, meta).clean:
            clean += 1
            add_attention(llm, base)
            for n, (steps, planted) in enumerate(
                inject(agent, q, base, pool, random.Random(q.qid))
            ):
                add_attention(llm, steps)
                traces.append(out, to_trace(q, f"injected{n}", steps, meta, planted=planted))
                injected += 1
        base_trace = to_trace(q, "base", base, meta)
        traces.append(out, base_trace)  # last: this marks the question as done
        if i % 5 == 0 or i == len(todo):
            pace = (time.time() - started) / i
            left = pace * (len(todo) - i) / 60
            print(
                f"{i}/{len(todo)}  fully correct={clean}  injected={injected}  "
                f"{pace:.1f}s per question, {left:.0f} min left",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
