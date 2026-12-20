"""Saved agent runs: one JSON object per line, appended as each run finishes."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.graph.pipeline_graph import Document, PipelineGraph, Step


@dataclass
class Trace:
    trace_id: str
    question: str
    variant: str  # 'base' = untouched run | 'injected0', 'injected1' = one planted error
    steps: list[dict[str, Any]]
    step_correct: dict[str, bool]  # for each reason step and the final answer
    origin: str | None  # first step that is wrong (planted or the agent's own mistake)
    planted: dict[str, str] | None = None  # {"right": ..., "wrong": ...}
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return all(self.step_correct.values())

    @property
    def qid(self) -> str:
        return self.trace_id.split("#")[0]

    def graph(self, template_id: str = "multi_hop_rag") -> PipelineGraph:
        g = PipelineGraph(template_id)
        for s in self.steps:
            g.add_step(step_from_record(s))
        return g


def step_record(step: Step) -> dict[str, Any]:
    return {
        "id": step.id,
        "kind": step.kind,
        "output": step.output,
        "docs": [[d.doc_id, d.content] for d in step.retrieved_docs],
        "preds": step.predecessors,
        "prompt": step.prompt,
        "attention": step.attention_alpha,
    }


def step_from_record(s: dict[str, Any]) -> Step:
    return Step(
        id=s["id"],
        kind=s["kind"],
        output=s["output"],
        retrieved_docs=[Document(t, c, title=t) for t, c in s["docs"]],
        predecessors=list(s["preds"]),
        prompt=s.get("prompt"),
        attention_alpha=s.get("attention"),
    )


def append(path: Path, trace: Trace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(trace), ensure_ascii=False) + "\n")


def read(path: Path) -> Iterator[Trace]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.endswith("\n"):  # a line cut off by a crash has no newline
                yield Trace(**json.loads(line))
