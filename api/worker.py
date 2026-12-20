"""Queue worker: scores runs that arrive over a Redis stream.

    python -m api.worker

Needs ingestion.mode=redis_stream and a reachable Redis (CASCADEGUARD_REDIS_URL). Each
step is scored as its event arrives; `run_end` closes the run. Malformed messages are
logged and dropped so one bad event cannot block the stream; messages that fail for any
other reason stay pending and are delivered again.

Run one worker per stream: the steps of a run must be scored in order, in one process.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from api.main import create_app
from api.service import RunService, step_from_json
from api.streaming import StreamEventError, parse_event

log = logging.getLogger("cascadeguard.worker")


class TraceWorker:
    """Turns stream events into service calls. Testable without Redis."""

    def __init__(self, service: RunService) -> None:
        self.service = service

    def handle_event(self, event: dict[str, Any]) -> None:
        run_id = event["run_id"]
        if event["type"] == "run_end":
            if run_id not in self.service.sessions:
                log.warning("run_end for unknown run %s; skipping", run_id)
                return
            result = self.service.finish_run(run_id)
            log.info("finished run %s: alerted=%s", run_id, result.alerted)
            return
        if run_id not in self.service.sessions:
            self.service.start_run(event.get("template_id") or "adhoc", run_id)
        elif event["event"]["step_id"] in self.service.sessions[run_id].scores:
            return  # redelivered message: this step is already scored
        self.service.add_step(run_id, step_from_json(event["event"]))

    def process_message(self, msg_id: Any, fields: dict[Any, Any]) -> bool:
        """Consume one stream message; True = ack + delete, False = redeliver."""
        try:
            raw = fields.get(b"payload") or fields.get("payload")
            if raw is None:
                raise StreamEventError("message has no payload field")
            self.handle_event(parse_event(raw))
            return True
        except StreamEventError as exc:
            log.error("dead-lettering message %s: %s", msg_id, exc)
            return True  # consumed: malformed payloads never wedge the stream
        except Exception:
            log.exception("message %s failed; left pending for redelivery", msg_id)
            return False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = create_app()
    cfg = app.state.config.get("ingestion", {})
    client = getattr(app.state, "redis", None)
    if cfg.get("mode") != "redis_stream" or client is None:
        print(
            "worker requires ingestion.mode=redis_stream with a reachable Redis "
            "(CASCADEGUARD_REDIS_URL); see configs/default.yaml"
        )
        return 1

    stream = cfg.get("stream_name", "cascadeguard:trace_events")
    group = cfg.get("consumer_group", "cascadeguard-workers")
    consumer = os.environ.get("CASCADEGUARD_CONSUMER", f"worker-{os.getpid()}")
    try:
        client.xgroup_create(stream, group, id="0", mkstream=True)
    except Exception as exc:
        if "BUSYGROUP" not in str(exc):
            raise
    worker = TraceWorker(app.state.service)
    log.info("worker %s consuming stream=%s group=%s", consumer, stream, group)
    while True:
        batches = client.xreadgroup(group, consumer, {stream: ">"}, count=20, block=2000)
        for _stream_name, entries in batches or []:
            for msg_id, fields in entries:
                if worker.process_message(msg_id, fields):
                    client.xack(stream, group, msg_id)
                    client.xdel(stream, msg_id)


if __name__ == "__main__":
    raise SystemExit(main())
