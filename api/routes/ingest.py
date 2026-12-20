"""Send a run to CascadeGuard, step by step."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from api.service import RunService, step_from_json
from api.streaming import StreamEventError, parse_event
from core.engine import Alert, StepScore

router = APIRouter(prefix="/v1")

KIND_PATTERN = "^(plan|retrieve|reason|tool_call|synthesize)$"


class DocIn(BaseModel):
    doc_id: str = ""
    title: str = ""
    content: str


class StepIn(BaseModel):
    step_id: str
    kind: str = Field(default="reason", pattern=KIND_PATTERN)
    output: str = ""
    retrieved_docs: list[DocIn] = []
    predecessors: list[str] = []
    tool_invocation: dict[str, Any] | None = None
    prompt: str | None = None  # the step's LLM input; lets a suspicious step be checked again


class RunIn(BaseModel):
    run_id: str | None = None
    pipeline_template_id: str = "adhoc"


def service_of(request: Request) -> RunService:
    service: RunService = request.app.state.service
    return service


def require_run(service: RunService, run_id: str) -> None:
    if run_id not in service.sessions:
        raise HTTPException(404, f"unknown run {run_id}")


def score_json(s: StepScore) -> dict[str, Any]:
    return {
        "step_id": s.step_id,
        "depth": s.depth,
        "H": s.H,
        "unsupported": s.unsupported,
        "disagreement": s.disagreement,
        "h_cascade": s.h_cascade,
        "inherited": s.inherited,
        "chaf": s.chaf,
        "se": s.se,
        "chrs": s.chrs,
        "s_n": s.s_n,
        "above_limit": s.above_limit,
        "alpha": s.alpha,
        "alpha_method": s.alpha_method,
        "fidelity": s.fidelity,
        "elapsed_ms": round(s.elapsed_ms, 2),
    }


def alert_json(a: Alert) -> dict[str, Any]:
    return {
        "alert_id": a.alert_id,
        "run_id": a.run_id,
        "triggered_at_step": a.triggered_at_step,
        "s_n_value": a.s_n_value,
        "root_causes": [{"step_id": rc.step_id, "share": rc.share} for rc in a.root_causes],
    }


@router.post("/runs")
def create_run(payload: RunIn, request: Request) -> dict[str, str]:
    try:
        session = service_of(request).start_run(payload.pipeline_template_id, payload.run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"run_id": session.run_id, "status": "running"}


@router.post("/runs/{run_id}/steps")
def add_step(run_id: str, step: StepIn, request: Request) -> dict[str, Any]:
    """Score one finished step. The answer says at once whether the run is in trouble."""
    service = service_of(request)
    require_run(service, run_id)
    try:
        score = service.add_step(run_id, step_from_json(step.model_dump()))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    alert = service.sessions[run_id].alert
    return {"run_id": run_id, **score_json(score), "alert": alert_json(alert) if alert else None}


@router.post("/runs/{run_id}/finish")
def finish_run(run_id: str, request: Request) -> dict[str, Any]:
    """Mark the run as done and return all scores."""
    service = service_of(request)
    require_run(service, run_id)
    if not service.sessions[run_id].scores:
        raise HTTPException(400, f"run {run_id} has no steps")
    result = service.finish_run(run_id)
    return {
        "run_id": run_id,
        "alerted": result.alerted,
        "alerts": [alert_json(a) for a in result.alerts],
        "analyze_ms": round(result.elapsed_ms, 2),
        "scores": {n: score_json(s) for n, s in result.steps.items()},
    }


class EventIn(BaseModel):
    type: str = Field(pattern="^(step|run_end)$")
    run_id: str
    template_id: str | None = None
    event: dict[str, Any] | None = None


class IngestIn(BaseModel):
    events: list[EventIn]


@router.post("/ingest")
def ingest(payload: IngestIn, request: Request) -> dict[str, Any]:
    """Queue events on the Redis stream; api/worker.py scores them."""
    client = getattr(request.app.state, "redis", None)
    if client is None:
        raise HTTPException(503, "stream ingestion is off: set ingestion.mode=redis_stream")
    stream = request.app.state.config["ingestion"]["stream_name"]
    bodies = [json.dumps(ev.model_dump()) for ev in payload.events]
    for i, body in enumerate(bodies):  # validate all before publishing any
        try:
            parse_event(body)
        except StreamEventError as exc:
            raise HTTPException(422, f"event {i}: {exc}") from exc
    for body in bodies:
        client.xadd(stream, {"payload": body})
    return {"published": len(bodies), "stream": stream}
