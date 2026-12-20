"""Ask before acting: would this step be safe to take?

The agent posts a step it has NOT committed yet. The step is scored against the run so
far, without changing the run, and the answer says whether to block it.

A suspicious step gets its second look here too, so the answer may take a few seconds.
With blocking.mode=notify_only, `block` is always false and the scores are for logging.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from api.routes.ingest import KIND_PATTERN, DocIn, require_run, score_json, service_of
from api.service import step_from_json

router = APIRouter(prefix="/v1")


class DecisionIn(BaseModel):
    kind: str = Field(default="synthesize", pattern=KIND_PATTERN)
    output: str = ""
    retrieved_docs: list[DocIn] = []
    predecessors: list[str] = []


@router.post("/decision/{run_id}/{step_id}")
def decide_step(run_id: str, step_id: str, payload: DecisionIn, request: Request) -> dict[str, Any]:
    service = service_of(request)
    require_run(service, run_id)
    session = service.sessions[run_id]
    if step_id in session.scores:
        raise HTTPException(409, f"step {step_id!r} is already part of run {run_id}")
    try:
        score = session.preview(step_from_json({"step_id": step_id, **payload.model_dump()}))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    cfg = request.app.state.config.get("blocking", {})
    mode = cfg.get("mode", "notify_only")
    max_risk = cfg.get("max_risk")
    reasons = []
    if score.above_limit:
        reasons.append("alarm_line")
    if max_risk is not None and score.chrs > float(max_risk):
        reasons.append("max_risk")
    return {
        "run_id": run_id,
        "mode": mode,
        "block": mode == "block" and bool(reasons),
        "reasons": reasons,
        "s_n_current": session.detector.S,
        "control_limit": session.detector.cal.h,
        **score_json(score),
    }
