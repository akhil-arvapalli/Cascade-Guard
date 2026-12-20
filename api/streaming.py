"""Message format of the Redis trace stream.

Stream contract: each message carries field ``payload`` = JSON object:
  {"type": "step",    "run_id": "...", "template_id": "...",
   "event": {"step_id", "kind", "output", "retrieved_docs",
             "predecessors", "tool_invocation", "prompt"}}
  {"type": "run_end", "run_id": "..."}

POST /v1/ingest validates and publishes; api/worker.py consumes.
"""

from __future__ import annotations

import json
from typing import Any

from core.graph.pipeline_graph import VALID_KINDS


class StreamEventError(ValueError):
    """A message that does not follow the format. The worker logs and drops it."""


def parse_event(raw: bytes | str) -> dict[str, Any]:
    """Validate one stream payload; returns the decoded event or raises."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise StreamEventError(f"payload is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise StreamEventError("payload must be a JSON object")
    if data.get("type") not in ("step", "run_end"):
        raise StreamEventError("event.type must be 'step' or 'run_end'")
    if not isinstance(data.get("run_id"), str) or not data["run_id"]:
        raise StreamEventError("event.run_id must be a non-empty string")
    if data["type"] == "step":
        ev = data.get("event")
        if not isinstance(ev, dict) or not ev.get("step_id"):
            raise StreamEventError("step events need event.step_id")
        if ev.get("kind", "reason") not in VALID_KINDS:
            raise StreamEventError(f"event.kind must be one of {sorted(VALID_KINDS)}")
        docs = ev.get("retrieved_docs", [])
        if not isinstance(docs, list) or any(
            not isinstance(d, dict) or "doc_id" not in d or "content" not in d for d in docs
        ):
            raise StreamEventError("event.retrieved_docs entries need doc_id and content")
    return data
