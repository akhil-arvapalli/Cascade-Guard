"""Comparison with CHARM (Mishra, arXiv:2606.04435), the closest related system.

    python -m eval.charm --dev --confidence    # 1. LLM: how sure was the agent? (minutes)
    python -m eval.charm --dev                 # 2. entailment and embeddings, development runs
    python -m eval.charm --confidence          # 3. the same two passes for the test runs
    python -m eval.charm
    python -m eval.charm --check PATH          # our arithmetic against CHARM's own code

The rules were written down before any score was computed: DECISIONS.md, D-19. CHARM gives
every stage a signal 0.4 * (not entailed) + 0.4 * (drift) + 0.2 * (confidence anomaly) and
stops the run when it reaches 0.55. Where its paper and its code leave room, every reading is
tried on the development runs and the best one goes to the test.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from eval import traces
from eval.analyze import (
    TARGET_FAR,
    Split,
    auroc,
    bootstrap_diff,
    conformal_threshold,
    load_rows,
    ours,
    qid,
    rate,
    rate_detector,
)
from eval.score import CLAIM_KINDS, RESULTS, selected

OUT = RESULTS / "charm_summary.json"
NLI, EMBEDDER = "cross-encoder/nli-deberta-v3-base", "all-mpnet-base-v2"
CONTRADICTION, ENTAILMENT, NEUTRAL = 0, 1, 2  # from the model's own config.json
WEIGHTS, THETA = (0.4, 0.4, 0.2), 0.55
DRIFT, TEMPERATURE, INFLATION, CONTRADICTION_FLAG = 0.18, 1.4, 0.15, 0.35
Stage = dict[str, Any]


# -- the arithmetic of CHARM, on saved measurements ------------------------------------


@dataclass(frozen=True)
class Reading:
    """One way to apply CHARM to our runs."""

    stages: str = "all"  # 'all' | 'statements': searches give evidence but get no signal
    evidence: str = "first"  # 'first' search, as published | 'best' passage found so far
    confidence: str = "tokens"  # token probabilities | 'contradiction', its fallback | 'none'
    model: str = "charm"  # CHARM's entailment model | 'ours'
    label: int = ENTAILMENT  # the published code uses NEUTRAL by mistake

    @property
    def name(self) -> str:
        return f"{self.stages}, {self.evidence}, {self.confidence}, {self.model}"


LITERAL = Reading()
AS_DOWNLOADED = Reading(label=NEUTRAL)
# Our entailment model has no "contradiction" label, hence no contradiction fallback.
READINGS = [
    Reading(stages, evidence, confidence, model)
    for stages, evidence, (confidence, model) in product(
        ("all", "statements"),
        ("first", "best"),
        (("tokens", "charm"), ("contradiction", "charm"), ("tokens", "ours")),
    )
]


def drift_anomaly(similarity: float) -> float:
    return min(1.0, max(0.0, 1.0 - similarity - DRIFT) / (1.0 - DRIFT))


def calibrated(confidence: float) -> float:
    p = min(1 - 1e-6, max(1e-6, confidence))
    return 1.0 / (1.0 + math.exp(-math.log(p / (1 - p)) / TEMPERATURE))


def inflation_anomaly(previous: float, current: float) -> float:
    rise = calibrated(current) - calibrated(previous)
    return min(1.0, rise / (1.0 - INFLATION)) if rise > INFLATION else 0.0


def signals(stages: list[Stage], reading: Reading) -> dict[str, float]:
    """CHARM's aggregate signal for every stage it looks at."""
    if reading.stages == "statements":
        stages = [s for i, s in enumerate(stages) if i == 0 or s["claim"]]
    out: dict[str, float] = {}
    sure = None
    for s in stages:
        probs = s[f"nli_{reading.evidence}"]
        entailed = s[f"ours_{reading.evidence}"] if reading.model == "ours" else None
        ungrounded = 1.0 - (probs[reading.label] if entailed is None else entailed)
        similarity = s[f"similar_{reading.stages}"]
        drift = 0.0 if similarity is None else drift_anomaly(similarity)
        if reading.confidence == "contradiction":
            against = probs[CONTRADICTION]
            unsure = against if against > CONTRADICTION_FLAG else 0.0
        else:
            unsure = 0.0
            if (
                reading.confidence == "tokens" and s["confidence"] is not None
            ):  # a search has none; the last one stays valid
                unsure = 0.0 if sure is None else inflation_anomaly(sure, s["confidence"])
                sure = s["confidence"]
        out[s["id"]] = float(np.dot(WEIGHTS, (ungrounded, drift, unsure)))
    return out


# -- measuring ---------------------------------------------------------------------------


def stage_texts(trace: traces.Trace) -> list[dict[str, Any]]:
    """The stages CHARM sees: from the first search on, with the passages as its output."""
    out: list[dict[str, Any]] = []
    for step in (traces.step_from_record(s) for s in trace.steps):
        claim = step.kind in CLAIM_KINDS
        if not claim and not step.retrieved_docs:
            continue  # the plan: nothing has been retrieved yet
        passages = [d.evidence for d in step.retrieved_docs]
        text = step.output if claim else "\n\n".join(passages)
        out.append(
            {
                "id": step.id,
                "claim": claim,
                "text": text,
                "passages": passages,
                "prompt": step.prompt,
            }
        )
    return out


def token_confidence(llm: Any, prompt: str, output: str) -> float:
    """exp(mean log-probability) of the answer, limited to [0.01, 0.99] as in the paper."""
    import torch

    head = llm._chat(prompt)
    enc = llm._tok(head + output, return_tensors="pt", return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    start = next(i for i, (a, b) in enumerate(offsets) if b > a and a >= len(head))
    n = len(offsets) - start
    with torch.inference_mode():
        enc = enc.to(llm._model.device)
        logits = llm._model(**enc, use_cache=False, logits_to_keep=n + 1).logits[0, :-1]
        ids = enc["input_ids"][0, start:, None]
        mean = logits.float().log_softmax(dim=-1).gather(1, ids).mean().item()
    if math.isnan(mean):
        raise ValueError("the language model returned NaN")
    return min(0.99, max(0.01, math.exp(mean)))


def measure_confidence(runs: list[traces.Trace], path: Path, llm_name: str) -> None:
    pairs = {(s["prompt"], s["text"]) for r in runs for s in stage_texts(r) if s["claim"]}
    todo = sorted(pairs - set(read_confidence(path)))
    print(f"{len(pairs) - len(todo)} answers done, {len(todo)} to go", flush=True)
    if not todo:
        return
    from core.models import LocalLLM

    llm, started = LocalLLM(llm_name), time.time()
    with path.open("a", encoding="utf-8") as fh:
        for i, (prompt, output) in enumerate(todo, 1):
            row = {"prompt": prompt, "output": output, "p": token_confidence(llm, prompt, output)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 200 == 0 or i == len(todo):
                left = (time.time() - started) / i * (len(todo) - i) / 60
                print(f"{i}/{len(todo)}  {left:.0f} min left", flush=True)


def read_confidence(path: Path) -> dict[tuple[str, str], float]:
    if not path.is_file():
        return {}
    rows = (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines())
    return {(r["prompt"], r["output"]): r["p"] for r in rows}


class Models:
    """CHARM's two models as its code loads them, and our entailment model."""

    def __init__(self) -> None:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        from core.models import NliModel

        self.nli = CrossEncoder(NLI, num_labels=3)
        self.embed = SentenceTransformer(EMBEDDER)
        self.ours = NliModel()

    def entail(self, pairs: list[tuple[str, str]]) -> list[list[float]]:
        return np.asarray(self.nli.predict(pairs, apply_softmax=True)).tolist()


def measure(trace: traces.Trace, models: Models, sure: dict[tuple[str, str], float]) -> Stage:
    """Everything any reading needs, for one run."""
    stages = stage_texts(trace)
    first = stages[0]["text"]
    vectors = np.asarray(models.embed.encode([s["text"] for s in stages]))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    so_far: list[str] = []
    rows, last_claim = [], 0
    for i, s in enumerate(stages):
        so_far += [p for p in s["passages"] if p not in so_far]
        row: Stage = {"id": s["id"], "claim": s["claim"]}
        t0 = time.perf_counter()
        row["nli_first"] = models.entail([(first, s["text"])])[0]
        models.embed.encode([s["text"]])
        row["ms"] = (time.perf_counter() - t0) * 1000  # what CHARM itself costs per stage
        row["ours_first"] = models.ours(first, s["text"])
        if s["claim"]:
            against = [(p, s["text"]) for p in [first, *so_far]]
            row["nli_best"] = max(models.entail(against), key=lambda p: p[ENTAILMENT])
            row["ours_best"] = max(models.ours.batch(against))
        else:  # passages are the evidence themselves
            row["nli_best"], row["ours_best"] = [0.0, 1.0, 0.0], 1.0
        row["similar_all"] = None if i == 0 else float(vectors[i] @ vectors[i - 1])
        row["similar_statements"] = None if i == 0 else float(vectors[i] @ vectors[last_claim])
        row["confidence"] = sure[(s["prompt"], s["text"])] if s["claim"] else None
        if s["claim"]:
            last_claim = i
        rows.append(row)
    return {"trace_id": trace.trace_id, "stages": rows}


# -- comparing ---------------------------------------------------------------------------


def run_score(measured: dict[str, list[Stage]], reading: Reading) -> Callable[[dict], float]:
    """A run's score: its highest signal. The alarm goes off when it passes the line."""
    cache = {t: max(signals(stages, reading).values()) for t, stages in measured.items()}
    return lambda row: cache[row["trace_id"]]


def without_confidence(reading: Reading) -> Reading:
    """The model never wrote a planted answer, so its probability is tiny and the next step
    looks like a jump in confidence. That makes the highest signal come one step late."""
    return replace(reading, confidence="none")


def named_step(stages: list[Stage], reading: Reading) -> str:
    """The statement with the highest signal."""
    found = signals(stages, reading)
    return max((s["id"] for s in stages if s["claim"]), key=lambda sid: found[sid])


def compare_readings(
    runs: list[traces.Trace], measured: dict[str, list[Stage]]
) -> list[dict[str, Any]]:
    """Development runs only. The first entry is the reading that goes to the test."""
    clean = [{"trace_id": r.trace_id} for r in runs if r.clean]
    planted = [{"trace_id": r.trace_id} for r in runs if r.variant != "base"]
    natural = [{"trace_id": r.trace_id} for r in runs if r.variant == "base" and not r.clean]
    out = []
    for reading in READINGS:
        score = run_score(measured, reading)
        good = [score(r) for r in clean]
        row = {
            "reading": reading.name,
            "planted_auroc": round(auroc(good, [score(r) for r in planted]), 4),
            "natural_auroc": round(auroc(good, [score(r) for r in natural]), 4),
            "false_alarms_at_published_threshold": rate([v >= THETA for v in good]),
        }
        row["mean_auroc"] = round((row["planted_auroc"] + row["natural_auroc"]) / 2, 4)
        out.append(row)
    return sorted(out, key=lambda r: -r["mean_auroc"])


def compare(
    dev: list[dict], test: list[dict], measured: dict[str, list[Stage]], chosen: Reading
) -> dict[str, Any]:
    split = Split(dev, test)
    main = ours(split, TARGET_FAR, "CascadeGuard")
    groups = [qid(r) for r in split.planted]
    out: dict[str, Any] = {}
    for key, reading in (
        ("best", chosen),
        ("literal", LITERAL),
        ("downloaded", AS_DOWNLOADED),
        ("best_without_confidence", without_confidence(chosen)),
    ):
        score = run_score(measured, reading)
        line = conformal_threshold([score(r) for r in split.cal_clean], TARGET_FAR)
        published = math.nextafter(THETA, 0.0)  # CHARM stops at >= 0.55, we compare with >
        entry: dict[str, Any] = {"reading": reading.name, "line": round(line, 4)}
        for rule, threshold in (("same_rule", line), ("published_threshold", published)):
            result = rate_detector("CHARM", score, split, threshold)
            result["ours_minus_this"] = bootstrap_diff(
                main["_caught"], result.pop("_caught"), groups
            )
            del result["roc"]
            entry[rule] = result
        for kind, runs in (("planted", split.planted), ("natural", split.natural)):
            for suffix, how in (("", without_confidence(reading)), ("_full_signal", reading)):
                entry[f"right_step_{kind}{suffix}"] = rate(
                    [named_step(measured[r["trace_id"]], how) == r["origin"] for r in runs]
                )
        out[key] = entry
    ms = [s["ms"] for r in test for s in measured[r["trace_id"]]]
    out["ms_per_stage"] = {f"p{q}": round(float(np.percentile(ms, q)), 1) for q in (50, 95)}
    return out


def check(clone: Path, runs: list[traces.Trace], saved: dict[str, list[Stage]]) -> float:
    """Largest difference between our arithmetic and CHARM's own classes, literal reading."""

    def load(name: str) -> Any:
        spec = importlib.util.spec_from_file_location(name, clone / "charm" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    parts, sfv = load("components"), load("sfv")
    facts, tracker = sfv.StageLevelFactVerifier(), parts.CrossStageConsistencyTracker()
    monitor, trigger = parts.ConfidencePropagationMonitor(), parts.CascadeResolutionTrigger()
    worst = 0.0
    for label, reading in ((NEUTRAL, AS_DOWNLOADED), (ENTAILMENT, LITERAL)):
        sfv._ENTAILMENT_IDX = label
        for trace in runs:
            tracker.reset()
            monitor.reset()
            stages, mine = stage_texts(trace), signals(saved[trace.trace_id], reading)
            for s, row in zip(stages, saved[trace.trace_id], strict=True):
                unsure = monitor.score(row["confidence"]) if row["confidence"] is not None else 0.0
                theirs, _ = trigger.aggregate(
                    facts.score(s["text"], stages[0]["text"]), tracker.score(s["text"]), unsure
                )
                worst = max(worst, abs(theirs - mine[s["id"]]))
    return worst


def load_measured(path: Path) -> dict[str, list[Stage]]:
    return {r["trace_id"]: r["stages"] for r in load_rows(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare with CHARM.")
    parser.add_argument("--dev", action="store_true", help="use the development runs")
    parser.add_argument("--confidence", action="store_true", help="first pass: language model")
    parser.add_argument("--check", type=Path, help="folder with CHARM's own code")
    parser.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct")
    args = parser.parse_args()
    prefix = "dev_" if args.dev or args.check else ""
    runs = selected(RESULTS / f"{prefix}traces.jsonl")
    sure_file = RESULTS / f"{prefix}charm_confidence.jsonl"
    scores = RESULTS / f"{prefix}charm_scores.jsonl"
    if args.confidence:
        measure_confidence(runs, sure_file, args.llm)
        return 0
    if args.check:
        some = [r for r in runs if len(r.steps) > 5][:15]
        print("largest difference:", check(args.check, some, load_measured(scores)))
        return 0

    done = set(load_measured(scores)) if scores.is_file() else set()
    todo = [r for r in runs if r.trace_id not in done]
    print(f"{len(done)} runs measured, {len(todo)} to go", flush=True)
    if todo:
        models, sure, started = Models(), read_confidence(sure_file), time.time()
        for i, trace in enumerate(todo, 1):
            row = measure(trace, models, sure)
            with scores.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            if i % 50 == 0 or i == len(todo):
                left = (time.time() - started) / i * (len(todo) - i) / 60
                print(f"{i}/{len(todo)}  {left:.0f} min left", flush=True)

    dev_measured = load_measured(RESULTS / "dev_charm_scores.jsonl")
    readings = compare_readings(selected(RESULTS / "dev_traces.jsonl"), dev_measured)
    for r in readings:
        false = r["false_alarms_at_published_threshold"]["value"]
        print(f"{r['reading']:<42}{r['planted_auroc']:.3f} {r['natural_auroc']:.3f} {false:.0%}")
    if args.dev:
        return 0
    chosen = next(r for r in READINGS if r.name == readings[0]["reading"])
    dev, test = (load_rows(RESULTS / f"{p}scores.jsonl") for p in ("dev_", ""))
    result = compare(dev, test, dev_measured | load_measured(scores), chosen)
    result["development"] = readings
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "development"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
