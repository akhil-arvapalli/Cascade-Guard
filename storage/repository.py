"""Where finished runs are kept: in memory by default, or in Postgres."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from core.graph.pipeline_graph import Step


@dataclass
class AlertRecord:
    alert_id: str
    run_id: str
    triggered_at_step: str
    s_n_value: float
    root_cause_step: str | None = None
    created_at: float = 0.0


class TraceRepository(Protocol):
    """What the API needs from a store."""

    def create_run(self, run_id: str, template_id: str) -> None: ...
    def complete_run(self, run_id: str, status: str) -> None: ...
    def save_step(self, run_id: str, step: Step, scores: dict[str, float | None]) -> None: ...
    def save_edge(
        self, run_id: str, src: str, dst: str, alpha_value: float, alpha_method: str
    ) -> None: ...
    def insert_alert(self, alert: AlertRecord) -> None: ...
    def list_alerts(self, run_id: str | None = None) -> list[AlertRecord]: ...
    def get_run(self, run_id: str) -> dict[str, Any] | None: ...
    def list_runs(self) -> list[dict[str, Any]]: ...


def _now() -> float:
    return time.time()


class InMemoryTraceRepository:
    """Lives as long as the process. Same shape as the Postgres tables."""

    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}
        self._steps: dict[tuple[str, str], tuple[Step, dict]] = {}
        self._edges: dict[tuple[str, str, str], dict] = {}
        self._alerts: list[AlertRecord] = []

    def create_run(self, run_id: str, template_id: str) -> None:
        self._runs[run_id] = {
            "run_id": run_id,
            "pipeline_template_id": template_id,
            "started_at": _now(),
            "completed_at": None,
            "status": "running",
        }

    def complete_run(self, run_id: str, status: str) -> None:
        if run := self._runs.get(run_id):
            run["completed_at"] = _now()
            run["status"] = status

    def save_step(self, run_id: str, step: Step, scores: dict[str, float | None]) -> None:
        self._steps[(run_id, step.id)] = (step, dict(scores))

    def save_edge(
        self,
        run_id: str,
        src: str,
        dst: str,
        alpha_value: float,
        alpha_method: str,
    ) -> None:
        self._edges[(run_id, src, dst)] = {
            "alpha": alpha_value,
            "alpha_method": alpha_method,
        }

    def insert_alert(self, alert: AlertRecord) -> None:
        alert.created_at = alert.created_at or _now()
        self._alerts.append(alert)

    def list_alerts(self, run_id: str | None = None) -> list[AlertRecord]:
        if run_id is None:
            return list(self._alerts)
        return [a for a in self._alerts if a.run_id == run_id]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        return self._runs.get(run_id)

    def list_runs(self) -> list[dict[str, Any]]:
        """All run records, newest first (started_at desc)."""
        runs = [dict(record) for record in self._runs.values()]
        runs.sort(key=lambda r: r.get("started_at") or 0, reverse=True)
        return runs


def make_postgres_repository(dsn: str | None = None) -> Any:
    """Driver-guarded factory: fails loudly if [postgres] extra not installed.

    `dsn` is passed through to PostgresTraceRepository (falls back to
    $CASCADEGUARD_PG_DSN there when omitted).
    """
    try:
        import psycopg  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "storage backend 'postgres' requires pip install cascadeguard[postgres] "
            "(psycopg); set storage.backend=memory or install the extra"
        ) from exc
    from storage.postgres_impl import PostgresTraceRepository

    return PostgresTraceRepository(dsn=dsn)
