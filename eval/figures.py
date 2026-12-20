"""Draw the paper's figures from eval/results/summary.json.

python -m eval.figures
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("eval/results")
OURS, OTHER = "#257de0", "#8a8a8a"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
COLUMN, PAGE = 3.45, 7.1  # widths in inches of a two-column paper

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": SOFT,
        "ytick.color": INK,
        "ytick.major.size": 0,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    }
)


def save(fig: Any, name: str) -> None:
    out = RESULTS / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)


def interval(ax: Any, y: float, rate: dict[str, Any], color: str) -> None:
    lo, hi = rate["ci95"]
    ax.plot([lo, hi], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot(rate["value"], y, "o", ms=5.5, color=color, mec="white", mew=0.8, zorder=3)
    ax.annotate(f"{rate['value']:.0%}", (hi, y), (4, 0), textcoords="offset points", va="center")


def percent_axis(ax: Any, label: str, top: float = 1.0) -> None:
    ax.set_xlim(0, top)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(label)


def detection(summary: dict[str, Any]) -> None:
    """Every method on planted errors and on the agent's own, with false alarms in text."""
    d = summary["detectors"]
    rows = [*d["baselines"], d["ablations"][0], *d["ours"]][::-1]
    labels = [r["name"] + f"  ({r['false_alarms']['value']:.0%})" for r in rows]
    labels[1] = labels[1].replace("Without second look", "CascadeGuard without second look")
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 1.75), sharey=True)
    for ax, key, title in zip(
        axes,
        ("detection", "natural_detection"),
        ("Planted errors caught", "The agent's own errors caught"),
        strict=True,
    ):
        for y, r in enumerate(rows):
            interval(ax, y, r[key], OURS if y < 2 else OTHER)
        percent_axis(ax, title, 1.12)
    axes[0].set_yticks(range(len(rows)), labels)
    save(fig, "detection")


def localization(summary: dict[str, Any]) -> None:
    names = list(summary["localization_planted"]["top1"])[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 1.35), sharey=True)
    for ax, kind, title in zip(
        axes,
        ("planted", "natural"),
        ("Right step named, planted errors", "Right step named, the agent's own errors"),
        strict=True,
    ):
        for y, name in enumerate(names):
            rate = summary[f"localization_{kind}"]["top1"][name]
            interval(ax, y, rate, OURS if name == "CascadeGuard" else OTHER)
        percent_axis(ax, title, 1.12)
    axes[0].set_yticks(range(len(names)), names)
    save(fig, "localization")


def final_step(summary: dict[str, Any]) -> None:
    """What inheriting risk adds when only the last step is judged."""
    own, cascade = summary["detectors"]["final_step"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
    for r, color, label in ((cascade, OURS, "With inherited risk"), (own, OTHER, "Own risk only")):
        x, y = zip(*r["roc"], strict=True)
        ax.plot(x, y, color=color, lw=1.8, label=f"{label}: AUROC {r['auroc']:.2f}")
    ax.legend(frameon=False, loc="lower right")
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=0.8, zorder=0)
    ax.set(xlabel="False-alarm rate", ylabel="Planted errors caught", xlim=(0, 1), ylim=(0, 1.02))
    ax.grid(color=GRID, lw=0.6)
    save(fig, "final_step")


def false_alarm_control(summary: dict[str, Any]) -> None:
    curve = summary["far_curve"]
    x = [c["target"] for c in curve]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.9))
    ax.plot([0, 0.32], [0, 0.32], color="#c2c2c2", lw=0.8)
    ax.annotate("allowed maximum", (0.23, 0.245), ha="right", color=SOFT)
    ax.plot(x, [c["peak"] for c in curve], "o-", color=OURS, lw=1.6, ms=5, mec="white")
    ax.set(xlabel="Target false-alarm rate per run", ylabel="Measured", xlim=(0, 0.32))
    ax.set_ylim(0, 0.32)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(color=GRID, lw=0.6)
    save(fig, "false_alarms")


def main() -> int:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    for draw in (detection, localization, final_step, false_alarm_control):
        draw(summary)
    print(f"figures written to {RESULTS / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
