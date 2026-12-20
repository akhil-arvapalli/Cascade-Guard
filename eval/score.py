"""Run every model-based measurement once and save the raw numbers.

    python -m eval.score --sample     # 1. LLM: K extra answers per step (slow, about 2 h)
    python -m eval.score              # 2. entailment and embeddings (minutes)

Two passes, so the language model and the entailment model never have to share a 4 GB
GPU. Both resume where they stopped. eval/analyze.py turns the output into tables without
loading any model, so thresholds and ablations can be redone in seconds.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

from core.graph.pipeline_graph import Step
from core.scoring.grounding import ground_cosine, ground_nli, split_sentences
from core.scoring.second_look import disagreement
from core.scoring.semantic_entropy import semantic_entropy
from eval import traces

RESULTS = Path("eval/results")
CLAIM_KINDS = ("reason", "tool_call", "synthesize")
N_NATURAL = 120  # there are far more natural failures than clean runs; score this many


def selected(path: Path) -> list[traces.Trace]:
    """Clean runs, all runs with planted errors, and a fixed random sample of the rest."""
    runs = {t.trace_id: t for t in traces.read(path)}
    natural = sorted(t for t, r in runs.items() if r.variant == "base" and not r.clean)
    random.Random(0).shuffle(natural)
    skip = set(natural[N_NATURAL:])
    return [r for t, r in runs.items() if t not in skip]


class Samples:
    """K answers per distinct prompt, saved to disk. Runs share many prompts."""

    def __init__(self, path: Path, k: int) -> None:
        self.path, self.k = path, k
        self.data: dict[str, list[str]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self.data[row["prompt"]] = row["samples"]

    def add(self, prompt: str, answers: list[str], ms: float) -> None:
        self.data[prompt] = answers
        with self.path.open("a", encoding="utf-8") as fh:
            row = {"prompt": prompt, "samples": answers, "ms": round(ms)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def sample(self, prompt: str, k: int) -> list[str]:
        return self.data[prompt][:k]

    def __call__(self, prompt: str) -> str:
        return self.data[prompt][0]


def draw_samples(runs: list[traces.Trace], samples: Samples, llm_name: str) -> None:
    prompts = {s["prompt"] for r in runs for s in r.steps if s["kind"] in CLAIM_KINDS}
    todo = sorted(prompts - set(samples.data))
    print(f"{len(prompts) - len(todo)} prompts sampled, {len(todo)} to go", flush=True)
    if not todo:
        return
    from core.models import LocalLLM

    llm, started = LocalLLM(llm_name), time.time()
    for i, prompt in enumerate(todo, 1):
        t0 = time.perf_counter()
        answers = llm.sample(prompt, samples.k)
        samples.add(prompt, answers, (time.perf_counter() - t0) * 1000)
        if i % 20 == 0 or i == len(todo):
            pace = (time.time() - started) / i
            print(f"{i}/{len(todo)}  {pace * (len(todo) - i) / 60:.0f} min left", flush=True)


def support(claims: list[str], premises: list[str], nli: Any) -> float:
    """Mean over claims of the best entailment by any premise."""
    if not claims or not premises:
        return 0.0
    flat = nli.batch([(p, c) for c in claims for p in premises])
    rows = [flat[i : i + len(premises)] for i in range(0, len(flat), len(premises))]
    return sum(max(r) for r in rows) / len(rows)


def score_trace(trace: traces.Trace, nli: Any, embed: Any, samples: Samples) -> dict:
    nli.forget()  # cached answers would make the timings look better than they are
    steps = [traces.step_from_record(s) for s in trace.steps]
    outputs = {s.id: s.output for s in steps}
    claims_only = {s.id for s in steps if s.kind in CLAIM_KINDS}
    out: dict[str, Any] = {}
    all_docs = [d.evidence for s in steps for d in s.retrieved_docs]
    for step in steps:
        row: dict[str, Any] = {"preds": step.predecessors, "kind": step.kind}
        if step.id in claims_only:
            row |= _score_claim(step, outputs, claims_only, nli, embed, samples)
        out[step.id] = row

    # End-of-pipe check against everything retrieved: the RAGAS-faithfulness recipe.
    final = split_sentences(steps[-1].output)
    docs = list(dict.fromkeys(all_docs))
    joined = ["\n".join(docs[i : i + 2]) for i in range(0, len(docs), 2)]
    t0 = time.perf_counter()
    final_vs_docs = 1.0 - support(final, docs + joined, nli)
    return {
        "trace_id": trace.trace_id,
        "variant": trace.variant,
        "clean": trace.clean,
        "final_correct": trace.step_correct[steps[-1].id],
        "origin": trace.origin,
        "meta": trace.meta,
        "final_vs_all_docs": final_vs_docs,
        "final_vs_all_docs_ms": (time.perf_counter() - t0) * 1000,
        "steps": out,
    }


def _score_claim(
    step: Step,
    outputs: dict[str, str],
    claims: set[str],
    nli: Any,
    embed: Any,
    samples: Samples,
) -> dict[str, Any]:
    docs = [d.evidence for d in step.retrieved_docs]
    preds = {p: outputs[p] for p in step.predecessors if p in claims}
    t0 = time.perf_counter()
    nli_full = ground_nli(step.output, docs, preds, nli)
    ms = (time.perf_counter() - t0) * 1000
    cos_full = ground_cosine(step.output, docs, preds, embed)
    row: dict[str, Any] = {
        "nli": {
            "H": nli_full.H,
            "alpha": nli_full.alpha,
            "exposure": nli_full.exposure,
            "ms": ms,
        },
        "cosine": {"H": cos_full.H, "alpha": cos_full.alpha},
        "attention": step.attention_alpha or {},
        # What published single-step checks see: this step's own documents, nothing else.
        "nli_docs_only": ground_nli(step.output, docs, {}, nli).H,
        "cosine_docs_only": ground_cosine(step.output, docs, {}, embed).H,
    }
    assert step.prompt is not None
    drawn = samples.sample(step.prompt, samples.k)
    row["selfcheck"] = disagreement(step.output, drawn, nli)
    row["se"] = semantic_entropy(step.id, step.prompt, samples, nli, {step.id}, K=samples.k)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure every run once.")
    parser.add_argument("--sample", action="store_true", help="first pass: draw LLM samples")
    parser.add_argument("--dev", action="store_true", help="use the development set")
    parser.add_argument("--k", type=int, default=10, help="samples per step")
    parser.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    args = parser.parse_args()
    prefix = "dev_" if args.dev else ""
    runs = selected(RESULTS / f"{prefix}traces.jsonl")
    samples = Samples(RESULTS / f"{prefix}samples.jsonl", args.k)
    if args.sample:
        draw_samples(runs, samples, args.llm)
        return 0

    out = RESULTS / f"{prefix}scores.jsonl"
    done = set()
    if out.is_file():
        done = {json.loads(x)["trace_id"] for x in out.read_text("utf-8").splitlines()}
    todo = [r for r in runs if r.trace_id not in done]
    print(f"{len(done)} runs scored, {len(todo)} to go", flush=True)
    if not todo:
        return 0
    from core.models import NliModel, SemanticEmbedder

    nli, embed, started = NliModel(), SemanticEmbedder(), time.time()
    nli("warm", "up")
    for i, trace in enumerate(todo, 1):
        row = score_trace(trace, nli, embed, samples)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if i % 20 == 0 or i == len(todo):
            pace = (time.time() - started) / i
            print(f"{i}/{len(todo)}  {pace * (len(todo) - i) / 60:.0f} min left", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
