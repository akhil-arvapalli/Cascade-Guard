"""Outside test: AgentHallu (Liu et al., EMNLP 2026, CC BY 4.0).

    python -m eval.agenthallu

693 runs of seven real agent systems, with the first hallucinated step marked by people.
Nothing is tuned here: the models, formulas and settings are those of the main experiment.

Get the data from https://github.com/liuxuannan/AgentHallu and put its `AgentHallu` folder
at data/agenthallu/AgentHallu.

How a logged step becomes a CascadeGuard step:
- text the agent wrote is a claim; a step with only a tool call is a search, not a claim
- documents are the tool results seen so far, the parts most similar to the claim
- it is assumed to have read the three claims before it (the logs do not say)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from core.graph.pipeline_graph import PipelineGraph, Step
from core.localization.root_cause import localize_root_cause
from core.scoring.cascade_score import compute_h_cascade, normalize_alpha
from core.scoring.grounding import ground_nli, split_sentences
from eval.analyze import auroc, rate

DATA = Path("data/agenthallu/AgentHallu")
SCORES = Path("eval/results/agenthallu_scores.jsonl")
OUT = Path("eval/results/agenthallu_summary.json")
NAMES = ("CascadeGuard", "Highest own risk", "First claim step", "Random claim step")
CHUNK_WORDS, TOP_CHUNKS, MAX_SENTENCES, READS = 180, 4, 12, 3


def text_of(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def chunks(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i : i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)]


def score_run(run: dict[str, Any], nli: Any, embed: Any) -> dict[str, Any]:
    """H and α for every claim step, keyed by step number."""
    evidence: list[str] = []
    claims: dict[str, str] = {}
    steps = {}
    for entry in run["history"]:
        content = text_of(entry.get("content") or "").strip()
        if content:
            sentences = split_sentences(content)
            if len(sentences) > MAX_SENTENCES:  # keep an even spread of a long text
                picks = np.linspace(0, len(sentences) - 1, MAX_SENTENCES).astype(int)
                sentences = [sentences[i] for i in picks]
            claim = "\n".join(sentences)
            docs: list[str] = []
            if evidence:
                similar = np.stack(embed.batch(evidence)) @ embed(claim)
                docs = [evidence[i] for i in np.argsort(-similar)[:TOP_CHUNKS]]
            reads = dict(list(claims.items())[-READS:])
            g = ground_nli(claim, [str(run["question"])[:2000], *docs], reads, nli)
            steps[str(entry["step"])] = {"H": g.H or 0.0, "alpha": g.alpha}
            claims[str(entry["step"])] = claim
        for response in entry.get("tool_responses") or []:
            evidence += chunks(text_of(response))
    return steps


def analyze(rows: list[dict[str, Any]]) -> dict[str, Any]:
    final: dict[bool, list[float]] = {True: [], False: []}
    top_own: dict[bool, list[float]] = {True: [], False: []}
    right: dict[str, dict[str, list[bool]]] = {}
    for row in rows:
        steps = row["steps"]
        if not steps:  # only tool calls: nothing to score, so every method misses it
            if row["bad"]:
                for group in ("All", row["domain"]):
                    for name in NAMES:
                        right.setdefault(group, {}).setdefault(name, []).append(False)
            continue
        g = PipelineGraph()
        for sid, s in steps.items():
            g.add_step(Step(id=sid, kind="reason", output="", predecessors=list(s["alpha"])))
        H = {sid: s["H"] for sid, s in steps.items()}
        edges = {(p, sid): a for sid, s in steps.items() for p, a in s["alpha"].items()}
        alpha = normalize_alpha(g, edges)
        last = list(steps)[-1]
        final[row["bad"]].append(compute_h_cascade(g, alpha, H)[last])
        top_own[row["bad"]].append(max(H.values()))
        if row["bad"]:
            truth = str(row["origin"])
            named = localize_root_cause(g, alpha, H)
            guess = {
                "CascadeGuard": named[0].step_id if named else last,
                "Highest own risk": max(H, key=lambda s: H[s]),
                "First claim step": next(iter(steps)),
                "Random claim step": random.Random(row["id"]).choice(list(steps)),
            }
            for group in ("All", row["domain"]):
                for name, step in guess.items():
                    right.setdefault(group, {}).setdefault(name, []).append(step == truth)
    reachable = [str(r["origin"]) in r["steps"] for r in rows if r["bad"]]
    return {
        "runs": len(rows),
        "hallucinated": sum(r["bad"] for r in rows),
        "origin_is_a_claim_step": rate(reachable),
        "auroc": {
            "Cascade score at the final step": round(auroc(final[False], final[True]), 4),
            "Highest own risk of any step": round(auroc(top_own[False], top_own[True]), 4),
        },
        "top1": {g: {n: rate(v) for n, v in names.items()} for g, names in right.items()},
        "published_best_llm_top1": 0.411,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Outside test on AgentHallu.")
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    files = sorted(args.data.rglob("*.json"))
    if not files:
        parser.error(f"no runs in {args.data}; see the top of eval/agenthallu.py")
    done = set()
    if SCORES.is_file():
        done = {json.loads(x)["id"] for x in SCORES.read_text("utf-8").splitlines()}
    todo = [f for f in files if f"{f.parent.name}/{f.stem}" not in done]
    print(f"{len(done)} runs scored, {len(todo)} to go", flush=True)
    if todo:
        from core.models import NliModel, SemanticEmbedder

        nli, embed, started = NliModel(batch_size=32), SemanticEmbedder(), time.time()
        for i, path in enumerate(todo, 1):
            run = json.loads(path.read_text(encoding="utf-8"))
            row = {
                "id": f"{path.parent.name}/{path.stem}",
                "domain": run["question_domain"],
                "bad": str(run["is_hallucination"]).lower() == "true",
                "origin": run.get("hallucination_step"),
                "category": run.get("hallucination_category"),
                "steps": score_run(run, nli, embed),
            }
            with SCORES.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            if i % 25 == 0 or i == len(todo):
                left = (time.time() - started) / i * (len(todo) - i) / 60
                print(f"{i}/{len(todo)}  {left:.0f} min left", flush=True)
    rows = [json.loads(x) for x in SCORES.read_text("utf-8").splitlines()]
    summary = analyze(rows)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
