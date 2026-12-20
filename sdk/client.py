"""Send your agent's steps to a running CascadeGuard server.

    from sdk.client import CascadeGuardClient

    guard = CascadeGuardClient("http://127.0.0.1:8000")
    with guard.run("my_pipeline") as run:
        run.record_step("find", "retrieve", docs=["Oslo is the capital of Norway."])
        score = run.record_step("say", "reason", "The capital is Oslo.", reads=["find"])
        if score["alert"]:
            ...  # stop, retry from score["alert"]["root_causes"][0]["step_id"], or ask a human

`reads` names the earlier steps whose output this step was given.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import Any

import httpx


class RemoteRun:
    def __init__(self, http: httpx.Client, template: str) -> None:
        self._http = http
        body = {"pipeline_template_id": template}
        self.run_id: str = _checked(http.post("/v1/runs", json=body))["run_id"]
        self.result: dict[str, Any] | None = None

    def record_step(
        self,
        step_id: str,
        kind: str,
        output: str = "",
        docs: Sequence[str] = (),
        reads: Sequence[str] = (),
        prompt: str | None = None,
    ) -> dict[str, Any]:
        """Report a finished step and get its scores back."""
        return _checked(self._http.post(f"/v1/runs/{self.run_id}/steps", json=_body(locals())))

    def check_step(
        self, step_id: str, output: str, docs: Sequence[str] = (), reads: Sequence[str] = ()
    ) -> dict[str, Any]:
        """Ask about a step BEFORE committing to it. `block` says whether to hold back."""
        body = {
            "output": output,
            "retrieved_docs": [{"content": d} for d in docs],
            "predecessors": list(reads),
        }
        return _checked(self._http.post(f"/v1/decision/{self.run_id}/{step_id}", json=body))

    def __enter__(self) -> RemoteRun:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.result = _checked(self._http.post(f"/v1/runs/{self.run_id}/finish"))


class CascadeGuardClient:
    def __init__(
        self, base_url: str = "http://127.0.0.1:8000", http: httpx.Client | None = None
    ) -> None:
        self._http = http or httpx.Client(base_url=base_url, timeout=60.0)

    def run(self, template: str = "adhoc") -> RemoteRun:
        return RemoteRun(self._http, template)


def _body(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "step_id": args["step_id"],
        "kind": args["kind"],
        "output": args["output"],
        "retrieved_docs": [{"content": d} for d in args["docs"]],
        "predecessors": list(args["reads"]),
        "prompt": args["prompt"],
    }


def _checked(response: httpx.Response) -> dict[str, Any]:
    if response.is_error:
        raise RuntimeError(f"CascadeGuard answered {response.status_code}: {response.text}")
    body: dict[str, Any] = response.json()
    return body
