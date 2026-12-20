"""Calibration status and monitor placement."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from api.main import calibration_store
from api.routes.ingest import service_of
from core.detection.detector import CusumConfigError

router = APIRouter(prefix="/v1")


@router.get("/calibration")
def get_calibration(request: Request) -> dict[str, Any]:
    return service_of(request).engine.calibration.to_dict()


class CalibrateIn(BaseModel):
    clean_run_ids: list[str]  # finished runs you know to be free of hallucinations
    target_far: float = 0.05


@router.post("/calibration")
def calibrate(payload: CalibrateIn, request: Request) -> dict[str, Any]:
    service = service_of(request)
    missing = [r for r in payload.clean_run_ids if r not in service.sessions]
    if missing:
        raise HTTPException(404, f"unknown runs: {missing[:5]}")
    results = [service.sessions[r].result() for r in payload.clean_run_ids]
    try:
        cal = service.engine.calibrate(results, payload.target_far)
    except CusumConfigError as exc:
        raise HTTPException(422, str(exc)) from exc
    store = calibration_store(request.app.state.config)
    if store:
        store.save(cal)
    return cal.to_dict()


@router.get("/placement/templates")
def list_templates(request: Request) -> dict[str, list[str]]:
    sessions = service_of(request).sessions.values()
    return {"templates": sorted({s.graph.pipeline_template_id for s in sessions})}


class RefreshIn(BaseModel):
    template_id: str


@router.post("/placement/refresh")
def refresh_placement(payload: RefreshIn, request: Request) -> dict[str, Any]:
    """Recompute which steps get semantic entropy, from this template's recent runs."""
    service = service_of(request)
    history = service.history(payload.template_id)
    if not history:
        raise HTTPException(404, f"no scored runs for template {payload.template_id}")
    monitors = service.engine.refresh_placement(payload.template_id, history)
    return {
        "template_id": payload.template_id,
        "monitors": sorted(monitors),
        "history_runs": len(history),
    }
