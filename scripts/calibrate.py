"""Set the alarm line from runs known to be clean, and save it.

    python -m scripts.calibrate                # from the benchmark's clean runs
    python -m scripts.calibrate --far 0.05     # allow at most 5% of clean runs to alarm

Writes the file named in the config (data/calibration.json); the server reads it at
start-up. For your own pipeline, POST the ids of clean runs to /v1/calibration instead:
risk looks different in every pipeline, so the line should come from the same kind of run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from api.main import calibration_store, load_config
from core.detection.detector import calibrate
from eval.analyze import Replay, load_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate the alarm line.")
    parser.add_argument("--scores", type=Path, default=Path("eval/results/dev_scores.jsonl"))
    parser.add_argument("--far", type=float, help="default: alarm.target_far in the config")
    args = parser.parse_args()
    config = load_config()
    alarm = config["alarm"]
    tier = config["scoring"]["tier"]
    look = bool(config["models"]["load_llm"]) and config["scoring"]["second_look_samples"] > 0
    rows = [r for r in load_rows(args.scores) if r["clean"]]
    runs = [Replay(r, tier=tier, second_look=look).series for r in rows]
    cal = calibrate(
        runs, args.far or alarm["target_far"], alarm["statistic"], float(alarm["cusum_k"])
    )
    store = calibration_store(config)
    if store is None:
        parser.error("the config has no alarm.calibration_path")
    store.save(cal)
    print(f"{len(runs)} clean runs, alarm line {cal.h:.3f}, saved to {store.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
