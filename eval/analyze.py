"""Turn raw scores into the numbers in the paper. No models needed; runs in seconds.

    python -m eval.analyze

Reads dev_scores.jsonl (development questions) and scores.jsonl (test questions) from
eval/results/ and writes summary.json there.

Protocol, the same for every detector:
- "clean" = untouched run where every step matches the reference answer; "planted" = the
  same run with one step's answer swapped; "natural" = the agent went wrong by itself.
- The method was designed on the development questions. The test questions were generated
  after it was fixed and are used once.
- Each detector gives one number per run. Its alarm line is the conformal quantile of
  that number over the CLEAN DEVELOPMENT runs, so all have the same false-alarm target.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from core.detection.detector import Calibration, RunDetector, calibrate, run_maximum
from core.graph.pipeline_graph import CLAIM_KINDS, PipelineGraph, Step
from core.localization.root_cause import localize_root_cause, risk_shares
from core.placement.greedy_optimizer import optimize_placement
from core.placement.risk_model import CapturedRisk
from core.scoring.cascade_score import (
    check_theorem_1,
    compute_chaf,
    compute_h_cascade,
    compute_noisy_or,
    normalize_alpha,
)
from core.scoring.risk_combiner import chrs as chrs_fn
from core.scoring.second_look import GATE

RESULTS = Path("eval/results")
TARGET_FAR = 0.05
Row = dict[str, Any]


# -- replaying a run from saved measurements ------------------------------------------


def graph_of(row: Row) -> PipelineGraph:
    g = PipelineGraph("multi_hop_rag")
    for sid, s in row["steps"].items():
        g.add_step(Step(id=sid, kind=s["kind"], output="", predecessors=s["preds"]))
    return g


def claims_of(row: Row) -> list[str]:
    return [sid for sid, s in row["steps"].items() if s["kind"] in CLAIM_KINDS]


class Replay:
    """One run scored with a chosen version of the method."""

    def __init__(
        self,
        row: Row,
        tier: str = "nli",
        second_look: bool = True,
        alpha: str = "reliance",
        rule: str = "sum",
        monitors: frozenset[str] = frozenset(),
        lam: float = 0.6,
    ) -> None:
        self.row, self.graph = row, graph_of(row)
        self.claims = claims_of(row)
        self.H = {n: 0.0 for n in self.graph.nodes}
        edges = {e: 0.0 for e in self.graph.edges}
        exposure = dict(edges)
        self.asked_again = 0
        for sid in self.claims:
            s = row["steps"][sid]
            own = s[tier]["H"] or 0.0
            if second_look and own >= GATE:
                own *= s["selfcheck"]
                self.asked_again += 1
            self.H[sid] = own
            source = {"reliance": s[tier]["alpha"], "attention": s["attention"], "none": {}}[alpha]
            for pred, value in source.items():
                edges[(pred, sid)] = value
            for pred, value in s[tier].get("exposure", {}).items():
                exposure[(pred, sid)] = value
        self.alpha = normalize_alpha(self.graph, edges)
        if rule == "sum":  # Eq. 5
            self.hc = compute_h_cascade(self.graph, self.alpha, self.H)
        else:
            self.hc = compute_noisy_or(self.graph, exposure, self.H)
        self.series = []
        for sid in self.claims:
            value = self.hc[sid]
            if sid in monitors:
                value = chrs_fn(value, row["steps"][sid]["se"], lam)
            self.series.append((self.graph.depth(sid), value))

    @property
    def final(self) -> str:
        return self.claims[-1]


def conformal_threshold(clean: list[float], far: float) -> float:
    rank = math.ceil((len(clean) + 1) * (1 - far))
    return sorted(clean)[rank - 1] if rank <= len(clean) else math.inf


# -- statistics ------------------------------------------------------------------------


def auroc(neg: list[float], pos: list[float]) -> float:
    """Probability that a bad run scores above a good one (ties count half)."""
    a, b = np.asarray(neg)[None, :], np.asarray(pos)[:, None]
    return float((b > a).mean() + 0.5 * (b == a).mean())


def wilson(hits: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    z, p = 1.96, hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def rate(flags: list[bool]) -> dict[str, Any]:
    n, hits = len(flags), int(sum(flags))
    return {"value": round(hits / n, 4) if n else None, "n": n, "ci95": wilson(hits, n)}


def bootstrap_diff(
    a: list[bool], b: list[bool], groups: list[str], seed: int = 0, rounds: int = 4000
) -> dict[str, Any]:
    """95% interval for mean(a) − mean(b) on the same runs, resampling whole questions."""
    by_group: dict[str, list[int]] = {}
    for x, y, g in zip(a, b, groups, strict=True):
        by_group.setdefault(g, []).append(int(x) - int(y))
    sums = np.asarray([sum(v) for v in by_group.values()], dtype=float)
    sizes = np.asarray([len(v) for v in by_group.values()], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(sums), (rounds, len(sums)))
    lo, hi = np.percentile(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1), [2.5, 97.5])
    diff = float(sums.sum() / sizes.sum())
    return {"diff": round(diff, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


# -- the experiment ----------------------------------------------------------------------


class Split:
    """Alarm lines come from `dev`; everything reported comes from `test`."""

    def __init__(self, dev: list[Row], test: list[Row]) -> None:
        self.cal_clean = [r for r in dev if r["clean"]]
        self.cal_planted = [r for r in dev if r["variant"] != "base"]
        self.clean = [r for r in test if r["clean"]]
        self.planted = [r for r in test if r["variant"] != "base"]
        self.natural = [r for r in test if r["variant"] == "base" and not r["clean"]]
        if {qid(r) for r in dev} & {qid(r) for r in test}:
            raise ValueError("a question is in both the development and the test set")


def qid(row: Row) -> str:
    return str(row["trace_id"]).split("#")[0]


def step_max(row: Row, read: Callable[[dict], float | None]) -> float:
    return max((read(row["steps"][s]) or 0.0) for s in claims_of(row))


def evaluate(name: str, score: Callable[[Row], float], split: Split, far: float) -> dict:
    return rate_detector(
        name, score, split, conformal_threshold([score(r) for r in split.cal_clean], far)
    )


def rate_detector(
    name: str, score: Callable[[Row], float], split: Split, threshold: float
) -> dict[str, Any]:
    clean, bad = [score(r) for r in split.clean], [score(r) for r in split.planted]
    natural = [score(r) for r in split.natural]
    caught = [v > threshold for v in bad]
    spread = [c for c, r in zip(caught, split.planted, strict=True) if not r["final_correct"]]
    return {
        "name": name,
        "auroc": round(auroc(clean, bad), 4),
        "detection": rate(caught),
        "detection_when_final_answer_became_wrong": rate(spread),
        "false_alarms": rate([v > threshold for v in clean]),
        "natural_auroc": round(auroc(clean, natural), 4),
        "natural_detection": rate([v > threshold for v in natural]),
        "roc": roc(clean, bad),
        "_caught": caught,
    }


def ours(split: Split, far: float, name: str, statistic: str = "peak", **kw: Any) -> dict:
    """A version of CascadeGuard with its own alarm line, as in the live system."""
    cal = fit(split, far, statistic, **kw)
    return rate_detector(name, lambda r: run_maximum(Replay(r, **kw).series, cal), split, cal.h)


def fit(split: Split, far: float, statistic: str = "peak", **kw: Any) -> Calibration:
    runs = [Replay(r, **kw).series for r in split.cal_clean]
    return calibrate(runs, target_far=far, statistic=statistic)


def first_unsupported(run: Replay) -> str:
    named = localize_root_cause(run.graph, run.alpha, run.H)
    return named[0].step_id if named else run.final


def localization(runs: list[Row], cal: Calibration, **kw: Any) -> dict[str, Any]:
    """Which step does each method blame, against the step that really went wrong first?"""
    names = (
        "CascadeGuard",
        "CascadeGuard without second look",
        "Largest share of the run's risk",
        "Highest own risk, documents only",
        "Blame the final step",
        "Random step",
    )
    right: dict[str, list[bool]] = {n: [] for n in names}
    at_alert: list[bool] = []
    delays: list[int] = []
    for row in runs:
        run, truth, steps = Replay(row, **kw), row["origin"], row["steps"]
        claims = run.claims
        detector = RunDetector(cal)
        for i, (depth, value) in enumerate(run.series):
            if detector.update(value, depth):
                # Only what had happened by then may be used to name the origin.
                seen = {s: h if s in claims[: i + 1] else 0.0 for s, h in run.H.items()}
                named = localize_root_cause(run.graph, run.alpha, seen)
                at_alert.append(bool(named) and named[0].step_id == truth)
                delays.append(i - claims.index(truth))
                break
        shares = risk_shares(run.graph, run.alpha, run.H)
        guess = {
            names[0]: first_unsupported(run),
            names[1]: first_unsupported(Replay(row, second_look=False)),
            names[2]: max(claims, key=lambda s: shares[s]),
            names[3]: max(claims, key=lambda s: steps[s]["nli_docs_only"] or 0.0),
            names[4]: claims[-1],
            names[5]: random.Random(row["trace_id"]).choice(claims),
        }
        for name, step in guess.items():
            right[name].append(step == truth)
    return {
        "top1": {name: rate(v) for name, v in right.items()},
        "top1_when_alerted": rate(at_alert),
        "alerts_before_the_error": sum(d < 0 for d in delays),
        "alerts_at_the_error": sum(d == 0 for d in delays),
        "alerts_after_the_error": sum(d > 0 for d in delays),
    }


def analyze(
    dev: list[Row], test: list[Row], separate: set[str], far: float = TARGET_FAR
) -> dict[str, Any]:
    """`separate`: ids of test questions that share no sub-question with the dev set."""
    split = Split(dev, test)
    history = [(x.graph, x.H, x.alpha) for x in map(Replay, [*split.cal_clean, *split.cal_planted])]
    costs = {sid: 1.0 for r in dev for sid in claims_of(r)}
    monitors = frozenset(optimize_placement(costs, 2.0, CapturedRisk(history)))

    def last(r: Row) -> str:
        return claims_of(r)[-1]

    detectors = {
        "baselines": [
            evaluate(name, score, split, far)
            for name, score in (
                ("Final answer against all documents", lambda r: r["final_vs_all_docs"]),
                ("Final answer, asked again", lambda r: r["steps"][last(r)]["selfcheck"]),
                (
                    "Every step, similarity to documents",
                    lambda r: step_max(r, lambda s: s["cosine_docs_only"]),
                ),
                (
                    "Every step, entailment by documents",
                    lambda r: step_max(r, lambda s: s["nli_docs_only"]),
                ),
                ("Every step, asked again", lambda r: step_max(r, lambda s: s["selfcheck"])),
            )
        ],
        "ours": [ours(split, far, "CascadeGuard")],
        "ablations": [
            ours(split, far, "Without second look", second_look=False),
            ours(split, far, "Without inherited risk", alpha="none"),
            ours(split, far, "Reliance from attention", alpha="attention"),
            ours(split, far, "Noisy-OR instead of sum", rule="noisy_or"),
            ours(split, far, "CUSUM alarm", "cusum"),
            ours(
                split,
                far,
                "Entropy on S* instead of second look",
                second_look=False,
                monitors=monitors,
            ),
        ],
        "final_step": [
            evaluate("Own risk", lambda r: Replay(r).H[last(r)], split, far),
            evaluate("Cascade score", lambda r: Replay(r).hc[last(r)], split, far),
        ],
    }
    groups = [qid(r) for r in split.planted]
    main = detectors["ours"][0]
    for d in (d for group in detectors.values() for d in group):
        d["ours_minus_this"] = bootstrap_diff(main["_caught"], d["_caught"], groups)
    for d in (d for group in detectors.values() for d in group):
        del d["_caught"]

    runs = [Replay(r) for r in test]
    reports = [check_theorem_1(x.graph, compute_chaf(x.graph, x.hc, x.H)) for x in runs]
    cal = fit(split, far)
    return {
        "target_far": far,
        "counts": {
            "calibration_clean": len(split.cal_clean),
            "test_clean": len(split.clean),
            "test_planted": len(split.planted),
            "test_planted_final_answer_wrong": sum(not r["final_correct"] for r in split.planted),
            "test_natural": len(split.natural),
        },
        "detectors": detectors,
        "localization_planted": localization(split.planted, cal),
        "localization_natural": localization(split.natural, cal),
        "by_hops": by_hops(split, cal),
        "separate_questions": on_separate_questions(dev, test, separate, far),
        "far_curve": far_curve(split.cal_clean + split.clean),
        "second_look_share": {
            name: rate([again for r in group for again in asked(r)])
            for name, group in (("clean", split.clean), ("natural", split.natural))
        },
        "natural_origins": natural_origins(split.natural),
        "alpha_agreement": alpha_agreement(test),
        "theorem1": {
            "steps_checked": sum(r.checked for r in reports),
            "violations": sum(len(r.violations) for r in reports),
            "max_chaf_over_bound": round(max(r.max_ratio_observed for r in reports), 4),
        },
        "monitors": sorted(monitors),
        "calibration": cal.to_dict(),
        "latency_ms_per_claim_step": latency(test),
    }


def on_separate_questions(
    dev: list[Row], test: list[Row], separate: set[str], far: float
) -> dict[str, Any]:
    """The main results again, on test questions with nothing in common with `dev`."""
    split = Split(dev, [r for r in test if qid(r) in separate])
    main = ours(split, far, "CascadeGuard")
    where = localization(split.planted, fit(split, far))["top1"]["CascadeGuard"]
    keep = ("auroc", "detection", "false_alarms", "natural_auroc", "natural_detection")
    return {**{k: main[k] for k in keep}, "right_step_planted": where}


def natural_origins(runs: list[Row]) -> dict[str, Any]:
    """Why the agent's own mistakes are hard to see."""
    steps = [r["steps"][r["origin"]] for r in runs]
    doubted = [s for s in steps if (s["nli"]["H"] or 0.0) >= GATE]
    return {
        "supported_by_what_it_read": rate([(s["nli"]["H"] or 0.0) < GATE for s in steps]),
        "model_repeats_it_when_asked_again": rate([s["selfcheck"] < 0.5 for s in doubted]),
    }


def second_look_ms(path: Path) -> dict[str, float]:
    """Time to draw ten new answers in one batch."""
    ms = [json.loads(x)["ms"] for x in path.read_text(encoding="utf-8").splitlines()]
    return {f"p{q}": round(float(np.percentile(ms, q))) for q in (50, 95)}


def asked(row: Row) -> list[bool]:
    """For each claim step: did it need a second look?"""
    return [(row["steps"][c]["nli"]["H"] or 0.0) >= GATE for c in claims_of(row)]


def by_hops(split: Split, cal: Calibration) -> dict[str, Any]:
    out = {}
    for hops in (2, 3, 4):
        planted = [r for r in split.planted if r["meta"]["hops"] == hops]
        clean = [r for r in split.clean if r["meta"]["hops"] == hops]
        out[str(hops)] = {
            "detection": rate([run_maximum(Replay(r).series, cal) > cal.h for r in planted]),
            "false_alarms": rate([run_maximum(Replay(r).series, cal) > cal.h for r in clean]),
        }
    return out


def far_curve(clean: list[Row], rounds: int = 500) -> list[dict[str, float]]:
    """Proposition 2 in practice: calibrate on a random half of all clean runs, count false
    alarms on the other half, repeat."""
    series = [Replay(r).series for r in clean]
    rng = random.Random(0)
    out = []
    for target in (0.05, 0.1, 0.15, 0.2, 0.3):
        rates = {"peak": [], "cusum": []}
        for _ in range(rounds):
            rng.shuffle(series)
            half = len(series) // 2
            for statistic, got in rates.items():
                cal = calibrate(series[:half], target, statistic)
                got.append(np.mean([run_maximum(r, cal) > cal.h for r in series[half:]]))
        out.append({"target": target, **{k: round(float(np.mean(v)), 4) for k, v in rates.items()}})
    return out


def roc(neg: list[float], pos: list[float]) -> list[list[float]]:
    """[false-alarm rate, detection rate] for every possible threshold."""
    n, p = np.asarray(neg), np.asarray(pos)
    cuts = [math.inf, *sorted({*neg, *pos}, reverse=True)]
    return [[round(float((n >= c).mean()), 4), round(float((p >= c).mean()), 4)] for c in cuts]


def alpha_agreement(rows: list[Row]) -> dict[str, Any]:
    """Do entailment-based and attention-based reliance rank edges the same way?"""
    from scipy.stats import spearmanr

    pairs = [
        (s["nli"]["alpha"].get(p, 0.0), a)
        for r in rows
        for s in (r["steps"][c] for c in claims_of(r))
        for p, a in s["attention"].items()
    ]
    if len(pairs) < 3:
        return {"edges": len(pairs)}
    x, y = np.asarray(pairs).T
    rho, p = spearmanr(x, y)
    return {
        "edges": len(pairs),
        "spearman": round(float(rho), 4),
        "p_value": float(p),
        "mean_nli": round(float(x.mean()), 4),
        "mean_attention": round(float(y.mean()), 4),
    }


def latency(rows: list[Row]) -> dict[str, float]:
    """Entailment only; the second look adds the time of one sampling call."""
    ms = [r["steps"][c]["nli"]["ms"] for r in rows for c in claims_of(r)]
    return {f"p{q}": round(float(np.percentile(ms, q)), 1) for q in (50, 95)}


def load_rows(path: Path) -> list[Row]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    return list({r["trace_id"]: r for r in rows}.values())


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute all results.")
    parser.add_argument("--far", type=float, default=TARGET_FAR)
    args = parser.parse_args()
    dev, test = (load_rows(RESULTS / f"{p}scores.jsonl") for p in ("dev_", ""))
    separate = json.loads((RESULTS / "separate_questions.json").read_text(encoding="utf-8"))
    s = analyze(dev, test, set(separate), args.far)
    samples = RESULTS / "samples.jsonl"  # not in the repository; keep the saved timing then
    out = RESULTS / "summary.json"
    if samples.is_file():
        s["second_look_ms"] = second_look_ms(samples)
    elif out.is_file():
        s["second_look_ms"] = json.loads(out.read_text(encoding="utf-8"))["second_look_ms"]
    out.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(s["counts"]))
    print(f"\n{'':<40}{'AUROC':>7}{'caught':>8}{'false':>7} |{'natural':>8}{'caught':>8}")
    for group, rows in s["detectors"].items():
        print(group)
        for d in rows:
            print(
                f"  {d['name']:<38}{d['auroc']:>7.3f}{d['detection']['value']:>8.1%}"
                f"{d['false_alarms']['value']:>7.1%} |{d['natural_auroc']:>8.3f}"
                f"{d['natural_detection']['value']:>8.1%}"
            )
    for kind in ("planted", "natural"):
        print(f"\nright step named, {kind}:")
        for name, v in s[f"localization_{kind}"]["top1"].items():
            print(f"  {name:<38}{v['value']:.1%}  {v['ci95']}")
        print("  alarms:", {k: v for k, v in s[f"localization_{kind}"].items() if k != "top1"})
    skip = {"target_far", "counts", "detectors", "localization_planted", "localization_natural"}
    for key in s.keys() - skip:
        print(f"\n{key}:", json.dumps(s[key]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
