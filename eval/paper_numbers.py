"""Write every number in the paper from eval/results/summary.json.

    python -m eval.paper_numbers

Creates paper/numbers.tex (one LaTeX command per number) and paper/tables.tex. The paper
never contains a hand-typed result, so it cannot drift away from the experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUMMARY = Path("eval/results/summary.json")
OUTSIDE = Path("eval/results/agenthallu_summary.json")
CHARM = Path("eval/results/charm_summary.json")
PAPER = Path("paper")

# LaTeX command name -> detector name in the summary
SHORT = {
    "Ours": "CascadeGuard",
    "NoLook": "Without second look",
    "NoProp": "Without inherited risk",
    "Attn": "Reliance from attention",
    "NoisyOr": "Noisy-OR instead of sum",
    "Cusum": "CUSUM alarm",
    "Entropy": "Entropy on S* instead of second look",
    "FinalDocs": "Final answer against all documents",
    "FinalAgain": "Final answer, asked again",
    "StepCos": "Every step, similarity to documents",
    "StepNli": "Every step, entailment by documents",
    "StepAgain": "Every step, asked again",
    "FinalOwn": "Own risk",
    "FinalCasc": "Cascade score",
}


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def interval(rate: dict[str, Any]) -> str:
    lo, hi = rate["ci95"]
    return f"{100 * rate['value']:.1f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def numbers(s: dict[str, Any]) -> dict[str, str]:
    by_name = {d["name"]: d for group in s["detectors"].values() for d in group}
    out = {"TargetFar": pct(s["target_far"], 0)}
    for key, value in s["counts"].items():
        out["N" + "".join(w.capitalize() for w in key.split("_"))] = str(value)
    for short, name in SHORT.items():
        d = by_name[name]
        out[f"{short}Det"] = pct(d["detection"]["value"])
        out[f"{short}Far"] = pct(d["false_alarms"]["value"])
        out[f"{short}Auroc"] = f"{d['auroc']:.3f}"
        out[f"{short}Natural"] = f"{d['natural_auroc']:.3f}"
        out[f"{short}NaturalDet"] = pct(d["natural_detection"]["value"])
        gap, (lo, hi) = d["ours_minus_this"]["diff"], d["ours_minus_this"]["ci95"]
        out[f"{short}Gap"] = f"{100 * gap:+.1f} points [{100 * lo:+.1f}, {100 * hi:+.1f}]"
    for kind in ("planted", "natural"):
        loc = s[f"localization_{kind}"]
        for short, name in zip(
            ("Ours", "NoLook", "Share", "OwnDocs", "Final", "Random"), loc["top1"], strict=True
        ):
            out[f"Loc{kind.capitalize()}{short}"] = pct(loc["top1"][name]["value"])
        out[f"Loc{kind.capitalize()}Alerted"] = pct(loc["top1_when_alerted"]["value"])
        out[f"Alerts{kind.capitalize()}"] = str(loc["top1_when_alerted"]["n"])
        alerts = {k: loc[f"alerts_{k}_the_error"] for k in ("before", "at", "after")}
        for k, n in alerts.items():
            out[f"Alert{k.capitalize()}{kind.capitalize()}"] = str(n)
    a = s["alpha_agreement"]
    out |= {"AlphaEdges": str(a["edges"]), "AlphaRho": f"{a['spearman']:.2f}"}
    why = s["natural_origins"]
    out["NatSupported"] = pct(why["supported_by_what_it_read"]["value"], 0)
    out["NatRepeats"] = pct(why["model_repeats_it_when_asked_again"]["value"], 0)
    curve = {c["target"]: c for c in s["far_curve"]}
    out["FarAverage"] = pct(curve[s["target_far"]]["peak"])
    if "second_look_ms" in s:
        out["LookSeconds"] = f"{s['second_look_ms']['p50'] / 1000:.1f}"
    sep = s["separate_questions"]
    out |= {"SepAuroc": f"{sep['auroc']:.3f}", "SepN": str(sep["detection"]["n"])}
    for short, key in (
        ("Det", "detection"),
        ("Far", "false_alarms"),
        ("Loc", "right_step_planted"),
    ):
        out[f"Sep{short}"] = pct(sep[key]["value"])
    for who in ("clean", "natural"):
        out[f"Look{who.capitalize()}"] = pct(s["second_look_share"][who]["value"], 0)
    t = s["theorem1"]
    out |= {"ThmSteps": str(t["steps_checked"]), "ThmViolations": str(t["violations"])}
    out["ThmMax"] = f"{t['max_chaf_over_bound']:.2f}"
    lat = s["latency_ms_per_claim_step"]
    out |= {"LatMedian": f"{lat['p50']:.0f}", "LatTail": f"{lat['p95']:.0f}"}
    return out


def command(name: str, rows: list[list[str]]) -> str:
    body = "\n".join(" & ".join(row) + " \\\\" for row in rows)
    return f"\\newcommand{{\\{name}}}{{%\n{body}\n}}\n"


def outside_numbers(a: dict[str, Any]) -> dict[str, str]:
    top1 = a["top1"]["All"]
    return {
        "OutRuns": str(a["runs"]),
        "OutBad": str(a["hallucinated"]),
        "OutOurs": interval(top1["CascadeGuard"]),
        "OutRandom": interval(top1["Random claim step"]),
        "OutReach": pct(a["origin_is_a_claim_step"]["value"], 0),
        "OutAuroc": f"{a['auroc']['Cascade score at the final step']:.2f}",
        "OutPublished": pct(a["published_best_llm_top1"]),
    }


def charm_numbers(c: dict[str, Any]) -> dict[str, str]:
    gap = c["best"]["same_rule"]["ours_minus_this"]
    lo, hi = gap["ci95"]
    out = {
        "CharmMs": f"{c['ms_per_stage']['p50']:.0f}",
        "CharmGap": f"{100 * gap['diff']:.0f} points [{100 * lo:.0f}, {100 * hi:.0f}]",
        "CharmNoConfDet": pct(c["best_without_confidence"]["same_rule"]["detection"]["value"]),
    }
    for short, key in (("Charm", "best"), ("CharmLit", "literal"), ("CharmRaw", "downloaded")):
        d, fixed = c[key]["same_rule"], c[key]["published_threshold"]
        out |= {
            f"{short}Det": pct(d["detection"]["value"]),
            f"{short}Far": pct(d["false_alarms"]["value"]),
            f"{short}Auroc": f"{d['auroc']:.3f}",
            f"{short}Natural": f"{d['natural_auroc']:.3f}",
            f"{short}NaturalDet": pct(d["natural_detection"]["value"]),
            f"{short}FixedDet": pct(fixed["detection"]["value"]),
            f"{short}FixedFar": pct(fixed["false_alarms"]["value"]),
            f"{short}Loc": pct(c[key]["right_step_planted"]["value"]),
            f"{short}LocNatural": pct(c[key]["right_step_natural"]["value"]),
        }
    return out


def detector_row(name: str, d: dict[str, Any]) -> list[str]:
    return [
        name,
        f"{d['auroc']:.3f}",
        interval(d["detection"]),
        interval(d["false_alarms"]),
        f"{d['natural_auroc']:.3f}",
        interval(d["natural_detection"]),
    ]


def tables(s: dict[str, Any], c: dict[str, Any]) -> str:
    def rows(group: str) -> list[list[str]]:
        return [detector_row(tex(d["name"]), d) for d in s["detectors"][group]]

    planted, natural = (s[f"localization_{k}"]["top1"] for k in ("planted", "natural"))
    where = [[tex(n), interval(planted[n]), interval(natural[n])] for n in planted]
    cite = "CHARM~\\cite{mishra2026charm}"
    charm = [
        detector_row(f"{cite}, {label}", c[key]["same_rule"])
        for label, key in (("as described", "literal"), ("best reading", "best"))
    ]
    best = c["best"]
    where.append(
        [
            f"{cite}, highest signal",
            interval(best["right_step_planted"]),
            interval(best["right_step_natural"]),
        ]
    )
    hops = [
        [h, str(r["detection"]["n"]), interval(r["detection"]), interval(r["false_alarms"])]
        for h, r in s["by_hops"].items()
    ]
    return (
        command("BaselineRows", rows("baselines"))
        + command("CharmRows", charm)
        + command("OurRows", rows("ours"))
        + command("AblationRows", rows("ablations"))
        + command("FinalStepRows", rows("final_step"))
        + command("LocalizationRows", where)
        + command("HopRows", hops)
    )


def tex(text: str) -> str:
    return text.replace("α", "$\\alpha$").replace("λ", "$\\lambda$").replace("S*", "$S^*$")


def main() -> int:
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    outside = json.loads(OUTSIDE.read_text(encoding="utf-8"))
    charm = json.loads(CHARM.read_text(encoding="utf-8"))
    values = numbers(s) | outside_numbers(outside) | charm_numbers(charm)
    commands = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
    head = "% Written by eval/paper_numbers.py from eval/results/. Do not edit.\n"
    (PAPER / "numbers.tex").write_text(head + "\n".join(commands) + "\n", encoding="utf-8")
    (PAPER / "tables.tex").write_text(head + tables(s, charm), encoding="utf-8")
    print(f"{len(commands)} numbers written to {PAPER / 'numbers.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
