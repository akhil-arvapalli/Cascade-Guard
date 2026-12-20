"""The live demo: run the agent on a scenario, optionally plant a lie, watch the scores.

The agent works in a background thread and every finished step goes through the same
service as any other client's, so what the page shows is the real detector at work.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from agent.rag_agent import RagAgent
from agent.scenarios import SCENARIOS, Scenario
from api.routes.ingest import service_of
from api.service import RunService
from core.models import GPU_LOCK

router = APIRouter(prefix="/v1/demo")
log = logging.getLogger("cascadeguard")


def scenario_json(s: Scenario) -> dict[str, Any]:
    return {
        "id": s.id,
        "title": s.title,
        "who": s.who,
        "question": s.question,
        "plan": list(s.plan),
        "lies": s.lies,
    }


@router.get("/scenarios")
def scenarios(request: Request) -> dict[str, Any]:
    return {
        "live": service_of(request).engine.generate_fn is not None,
        "scenarios": [scenario_json(s) for s in SCENARIOS.values()],
    }


class Lie(BaseModel):
    step_id: str
    text: str


class StartIn(BaseModel):
    scenario_id: str
    lie: Lie | None = None


def run_scenario(service: RunService, run_id: str, s: Scenario, lie: Lie | None) -> None:
    """Drive the agent to the end of the run. Also used to make the recordings."""
    engine = service.engine
    assert engine.generate_fn is not None
    note = service.notes[run_id]

    def tamper(step_id: str, output: str) -> str:
        if lie is None or step_id != lie.step_id:
            return output
        note["planted"] = {"step_id": step_id, "original": output}
        return lie.text

    agent = RagAgent(engine.generate_fn, engine.embedder.batch)  # type: ignore[attr-defined]
    for step in agent.run(s.question, s.passages, plan=s.plan, tamper=tamper):
        service.add_step(run_id, step)
    service.finish_run(run_id)
    note["done"] = True


@router.post("/start")
def start(payload: StartIn, request: Request) -> dict[str, str]:
    service = service_of(request)
    if service.engine.generate_fn is None:
        raise HTTPException(503, "no language model loaded; use a recorded run instead")
    scenario = SCENARIOS.get(payload.scenario_id)
    if scenario is None:
        raise HTTPException(404, f"unknown scenario {payload.scenario_id}")
    if payload.lie and payload.lie.step_id not in scenario.lies:
        raise HTTPException(400, f"a lie can be planted at {sorted(scenario.lies)}")
    run_id = service.start_run("multi_hop_rag").run_id
    service.notes[run_id] = {"scenario": scenario_json(scenario), "planted": None, "done": False}

    def work() -> None:
        try:
            with GPU_LOCK:  # one demo run at a time
                run_scenario(service, run_id, scenario, payload.lie)
        except Exception as exc:
            log.exception("demo run %s failed", run_id)
            service.notes[run_id]["error"] = str(exc)

    threading.Thread(target=work, daemon=True).start()
    return {"run_id": run_id}
