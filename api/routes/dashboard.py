"""Read-only endpoints for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.routes.ingest import alert_json, require_run, score_json, service_of
from api.service import RunService

router = APIRouter(prefix="/v1")

RESULTS = Path(__file__).resolve().parents[2] / "eval" / "results"


@router.get("/runs")
def list_runs(request: Request) -> dict[str, Any]:
    service = service_of(request)
    runs = []
    for record in service.repository.list_runs():
        session = service.sessions.get(str(record["run_id"]))
        if session is None:
            continue
        result = session.result()
        runs.append(
            {
                **record,
                "step_count": len(result.steps),
                "alerted": result.alerted,
                "max_chrs": result.max_chrs,
                "analyze_ms": round(result.elapsed_ms, 2),
            }
        )
    return {"count": len(runs), "runs": runs}


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request) -> dict[str, Any]:
    """One run with its graph and scores. Safe to poll while the run is going."""
    service = service_of(request)
    require_run(service, run_id)
    return run_json(service, run_id)


def run_json(service: RunService, run_id: str) -> dict[str, Any]:
    session = service.sessions[run_id]
    result = session.result()
    nodes = []
    for nid, score in list(result.steps.items()):
        step = session.graph.nodes[nid]
        nodes.append(
            {
                "id": nid,
                "kind": step.kind,
                "output": step.output,
                "retrieved_docs": [
                    {"doc_id": d.doc_id, "content": d.content} for d in step.retrieved_docs
                ],
                "predecessors": list(step.predecessors),
                "tool_invocation": step.tool_invocation,
                **score_json(score),
            }
        )
    return {
        "run_id": run_id,
        "run_record": service.repository.get_run(run_id),
        "demo": service.notes.get(run_id),
        "nodes": nodes,
        "edges": [
            {"src": p, "dst": n["id"], "alpha": a, "alpha_method": n["alpha_method"]}
            for n in nodes
            for p, a in n["alpha"].items()
        ],
        "alerts": [alert_json(a) for a in result.alerts],
        "control_limit": session.detector.cal.h,
        "statistic": session.detector.cal.statistic,
        "calibrated": session.detector.cal.calibrated,
        "monitors": sorted(session.monitors),
        "analyze_ms": round(result.elapsed_ms, 2),
    }


@router.get("/alerts")
def list_alerts(request: Request, run_id: str | None = None) -> dict[str, Any]:
    records = service_of(request).repository.list_alerts(run_id)
    return {"count": len(records), "alerts": [vars(a) for a in records]}


@router.get("/eval/summary")
def eval_summary() -> dict[str, Any]:
    """The measured results behind the paper (written by eval/analyze.py)."""
    path = RESULTS / "summary.json"
    if not path.is_file():
        raise HTTPException(404, "no results yet; run python -m eval.analyze")
    summary: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return summary
