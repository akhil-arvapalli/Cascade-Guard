"""Run lifecycle shared by the HTTP routes, the demo agent and the queue worker.

start_run → add_step (scored immediately, alert sent immediately) → finish_run.
"""

from __future__ import annotations

import threading
from typing import Any

from core.alerts import AlertDispatcher
from core.engine import AnalysisResult, CascadeGuardEngine, RunSession, StepScore
from core.graph.pipeline_graph import Document, Step
from core.placement.risk_model import History
from storage.repository import AlertRecord, TraceRepository


def step_from_json(data: dict[str, Any]) -> Step:
    """Build a Step from the JSON shape used by the API and the queue."""
    return Step(
        id=data["step_id"],
        kind=data.get("kind", "reason"),
        output=data.get("output", ""),
        retrieved_docs=[
            Document(str(d.get("doc_id", i)), d.get("content", ""), d.get("title", ""))
            for i, d in enumerate(data.get("retrieved_docs") or [])
        ],
        predecessors=list(data.get("predecessors") or []),
        tool_invocation=data.get("tool_invocation"),
        prompt=data.get("prompt"),
    )


class RunService:
    def __init__(
        self, engine: CascadeGuardEngine, repository: TraceRepository, dispatcher: AlertDispatcher
    ) -> None:
        self.engine = engine
        self.repository = repository
        self.dispatcher = dispatcher
        self.sessions: dict[str, RunSession] = {}
        self.notes: dict[str, dict[str, Any]] = {}  # extra facts about demo runs
        self._lock = threading.RLock()

    def start_run(self, template_id: str, run_id: str | None = None) -> RunSession:
        with self._lock:
            if run_id is not None and run_id in self.sessions:
                raise ValueError(f"run {run_id!r} already exists")
            session = self.engine.start_run(template_id, run_id)
            self.sessions[session.run_id] = session
            self.repository.create_run(session.run_id, template_id)
            return session

    def add_step(self, run_id: str, step: Step) -> StepScore:
        with self._lock:
            session = self.sessions[run_id]
            had_alert = session.alert is not None
            score = session.add_step(step)
            self.repository.save_step(
                run_id,
                step,
                {
                    "h": score.H,
                    "h_cascade": score.h_cascade,
                    "chaf": score.chaf,
                    "chrs": score.chrs,
                    "se": score.se,
                    "fidelity": score.fidelity,  # type: ignore[dict-item]
                },
            )
            for pred, alpha in score.alpha.items():
                self.repository.save_edge(run_id, pred, step.id, alpha, score.alpha_method)
            alert = session.alert
            if alert is None or had_alert:
                return score
            self.repository.insert_alert(
                AlertRecord(
                    alert_id=alert.alert_id,
                    run_id=run_id,
                    triggered_at_step=alert.triggered_at_step,
                    s_n_value=alert.s_n_value,
                    root_cause_step=alert.root_causes[0].step_id if alert.root_causes else None,
                )
            )
        # Outside the lock: a slow webhook must not hold up other runs.
        threading.Thread(target=self.dispatcher.dispatch, args=([alert],), daemon=True).start()
        return score

    def finish_run(self, run_id: str) -> AnalysisResult:
        with self._lock:
            session = self.sessions[run_id]
            result = session.result()
            self.repository.complete_run(run_id, "alerted" if result.alerted else "completed")
            template = session.graph.pipeline_template_id
            if not self.engine.monitor_set(template) and session.graph.nodes:
                self.engine.refresh_placement(template, self.history(template))
            return result

    def history(self, template_id: str, limit: int = 50) -> History:
        """Recent scored runs of one template, as input for monitor placement."""
        done = [
            s
            for s in self.sessions.values()
            if s.graph.pipeline_template_id == template_id and s.scores
        ][-limit:]
        return [(s.graph, s.result().H, s.result().alpha) for s in done]
