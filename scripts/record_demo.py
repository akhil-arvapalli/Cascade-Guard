"""Record every demo scenario, clean and with each lie, for showing without a GPU.

    python -m scripts.record_demo

Writes dashboard/public/recordings.json. The dashboard replays it in the browser, so a
recorded demo needs no models, no internet and no server-side scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.scenarios import SCENARIOS
from api.main import create_app
from api.routes.dashboard import run_json
from api.routes.demo import Lie, run_scenario, scenario_json

OUT = Path("dashboard/public/recordings.json")


def main() -> int:
    service = create_app().state.service
    if service.engine.generate_fn is None:
        print("no language model loaded; check configs/default.yaml")
        return 1
    runs = []
    for s in SCENARIOS.values():
        for step_id in (None, *s.lies):
            lie = Lie(step_id=step_id, text=s.lies[step_id]) if step_id else None
            run_id = service.start_run("multi_hop_rag").run_id
            service.notes[run_id] = {"scenario": scenario_json(s), "planted": None, "done": False}
            run_scenario(service, run_id, s, lie)
            run = run_json(service, run_id)
            runs.append({"scenario_id": s.id, "lie_at": step_id, "run": run})
            blamed = [a["root_causes"][0]["step_id"] for a in run["alerts"]]
            print(f"{s.id:<10} lie at {step_id}: alert blames {blamed or 'nothing'}", flush=True)
            print("   final answer:", run["nodes"][-1]["output"], flush=True)
    body = {"scenarios": [scenario_json(s) for s in SCENARIOS.values()], "runs": runs}
    OUT.write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
