"""Sends alarms out: to the log, a web address or Slack. At most one per run."""

from __future__ import annotations

import logging
from typing import Any, Protocol

from core.engine import Alert

log = logging.getLogger("cascadeguard")


class AlertSink(Protocol):
    def send(self, alert: Alert) -> None: ...


class LogSink:
    """Always-available sink; structured log line."""

    def __init__(self) -> None:
        self.sent: list[Alert] = []

    def send(self, alert: Alert) -> None:
        print(
            f"[CASCADEGUARD ALERT] run={alert.run_id} step={alert.triggered_at_step} "
            f"S_n={alert.s_n_value:.4f} root_causes={[c.step_id for c in alert.root_causes]}"
        )
        self.sent.append(alert)


class WebhookSink:
    """Generic webhook (httpx). Configure URL in configs alerts.sinks."""

    def __init__(self, url: str, timeout_s: float = 5.0) -> None:
        self.url = url
        self.timeout_s = timeout_s

    def send(self, alert: Alert) -> None:
        import httpx

        payload = {
            "event": "cascadeguard.alert",
            "run_id": alert.run_id,
            "triggered_at_step": alert.triggered_at_step,
            "s_n_value": alert.s_n_value,
            "root_causes": [{"step_id": rc.step_id, "share": rc.share} for rc in alert.root_causes],
        }
        httpx.post(self.url, json=payload, timeout=self.timeout_s).raise_for_status()


class SlackSink(WebhookSink):
    """Slack Incoming Webhook formatting."""

    def send(self, alert: Alert) -> None:
        import httpx

        causes = ", ".join(f"`{rc.step_id}` ({rc.share:.0%})" for rc in alert.root_causes)
        text = (
            f":rotating_light: CascadeGuard alert — run `{alert.run_id}` tripped at "
            f"step `{alert.triggered_at_step}` (S_n={alert.s_n_value:.3f})"
            + (f"; likely origin: {causes}" if causes else "")
        )
        httpx.post(self.url, json={"text": text}, timeout=self.timeout_s).raise_for_status()


def build_sink(spec: dict[str, Any]) -> AlertSink:
    kind = spec.get("type")
    if kind == "log":
        return LogSink()
    if kind == "webhook":
        return WebhookSink(str(spec["url"]))
    if kind == "slack":
        return SlackSink(str(spec["url"]))
    raise ValueError(f"unknown alert sink type {kind!r}")


class AlertDispatcher:
    """Routes alerts to configured sinks; dedupes per run (fires once per run)."""

    def __init__(self, sinks: list[AlertSink]) -> None:
        self.sinks = sinks
        self._fired_runs: set[str] = set()

    def dispatch(self, result_alerts: list[Alert]) -> int:
        count = 0
        for alert in result_alerts:
            if alert.run_id in self._fired_runs:
                continue
            self._fired_runs.add(alert.run_id)
            for sink in self.sinks:
                try:
                    sink.send(alert)
                except Exception:  # one broken address must not silence the others
                    log.exception("could not send the alarm of run %s", alert.run_id)
            count += 1
        return count
