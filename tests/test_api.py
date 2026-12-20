"""The HTTP API end to end, including alerts, decisions, calibration and the queue worker."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from api.main import calibration_store, create_app, load_config
from api.streaming import StreamEventError, parse_event
from api.worker import TraceWorker
from core.alerts import AlertDispatcher, LogSink
from core.engine import Alert
from tests.test_engine import DOC, LIE, cascade, make_engine


def make_client(**config):
    sink = LogSink()
    cfg = {**load_config(), "alarm": {}, "scoring": {"tier": "nli"}, **config}
    app = create_app(cfg, dispatcher=AlertDispatcher([sink]), engine=make_engine(config=cfg))
    return TestClient(app), sink


def step_json(step) -> dict:
    return {
        "step_id": step.id,
        "kind": step.kind,
        "output": step.output,
        "retrieved_docs": [{"doc_id": d.doc_id, "content": d.content} for d in step.retrieved_docs],
        "predecessors": step.predecessors,
    }


def push(client, graph) -> str:
    run_id = client.post("/v1/runs", json={"pipeline_template_id": "chain"}).json()["run_id"]
    for step in graph.nodes.values():
        res = client.post(f"/v1/runs/{run_id}/steps", json=step_json(step))
        assert res.status_code == 200, res.text
    return run_id


class TestRunFlow:
    def test_alert_is_sent_while_the_run_is_going(self):
        client, sink = make_client()
        run_id = push(client, cascade(lie_at=1))
        for _ in range(100):
            if sink.sent:
                break
            time.sleep(0.01)
        assert len(sink.sent) == 1  # once, not once per later step
        body = client.get(f"/v1/runs/{run_id}").json()
        assert body["run_record"]["status"] == "running"
        assert body["alerts"][0]["root_causes"][0]["step_id"] == "s1"
        assert client.get("/v1/alerts").json()["alerts"][0]["root_cause_step"] == "s1"

    def test_finish_returns_scores_and_places_monitors(self):
        client, _ = make_client()
        run_id = push(client, cascade(None))
        body = client.post(f"/v1/runs/{run_id}/finish").json()
        assert not body["alerted"] and set(body["scores"]) == {f"s{i}" for i in range(5)}
        listed = client.get("/v1/runs").json()["runs"][0]
        assert listed["status"] == "completed" and listed["step_count"] == 5

    def test_errors(self):
        client, _ = make_client()
        assert client.post("/v1/runs/nope/steps", json={"step_id": "a"}).status_code == 404
        assert client.get("/v1/runs/nope").status_code == 404
        run_id = push(client, cascade(None, 1))
        again = client.post(f"/v1/runs/{run_id}/steps", json={"step_id": "s0"})
        assert again.status_code == 400 and "duplicate" in again.json()["detail"]
        assert client.post("/v1/runs", json={"run_id": run_id}).status_code == 409


def test_one_broken_alarm_address_does_not_silence_the_others():
    class Broken:
        def send(self, alert):
            raise ConnectionError("no such host")

    sink = LogSink()
    alert = Alert("a", "run", "s1", 3.0)
    dispatcher = AlertDispatcher([Broken(), sink])
    assert dispatcher.dispatch([alert, alert]) == 1 and len(sink.sent) == 1


class TestDecision:
    def ask(self, client, output):
        run_id = push(client, cascade(None, 2))
        body = {"output": output, "predecessors": ["s1"]}
        return client.post(f"/v1/decision/{run_id}/next", json=body).json()

    def test_block_mode_stops_the_lie_only(self):
        client, _ = make_client(blocking={"mode": "block"})
        assert self.ask(client, LIE)["block"] is True
        assert self.ask(client, DOC)["block"] is False

    def test_notify_only_reports_but_never_blocks(self):
        client, _ = make_client()
        body = self.ask(client, LIE)
        assert body["block"] is False and body["reasons"] == ["alarm_line"]

    def test_bad_requests(self):
        client, _ = make_client()
        run_id = push(client, cascade(None, 2))
        assert client.post(f"/v1/decision/{run_id}/s0", json={}).status_code == 409
        ghost = client.post(f"/v1/decision/{run_id}/x", json={"predecessors": ["ghost"]})
        assert ghost.status_code == 400


def test_calibration_is_saved_and_tied_to_the_scoring_setup(tmp_path):
    path = str(tmp_path / "cal.json")
    client, _ = make_client(alarm={"calibration_path": path})
    runs = [push(client, cascade(None)) for _ in range(40)]
    assert client.post("/v1/calibration", json={"clean_run_ids": runs[:5]}).status_code == 422
    assert client.post("/v1/calibration", json={"clean_run_ids": runs}).status_code == 200

    cfg = client.app.state.config
    assert calibration_store(cfg).load().n_runs == 40
    other = {**cfg, "scoring": {"tier": "cosine"}}  # old limits no longer apply
    assert calibration_store(other).load() is None


def test_placement_refresh():
    client, _ = make_client()
    push(client, cascade(lie_at=2))
    assert client.get("/v1/placement/templates").json() == {"templates": ["chain"]}
    body = client.post("/v1/placement/refresh", json={"template_id": "chain"}).json()
    assert body["monitors"] and body["history_runs"] == 1
    assert client.post("/v1/placement/refresh", json={"template_id": "x"}).status_code == 404


class TestQueue:
    def events(self, run_id, graph):
        for step in graph.nodes.values():
            yield {
                "type": "step",
                "run_id": run_id,
                "template_id": "chain",
                "event": step_json(step),
            }
        yield {"type": "run_end", "run_id": run_id}

    def test_worker_scores_a_run_and_survives_redelivery(self):
        client, _ = make_client()
        service = client.app.state.service
        worker = TraceWorker(service)
        for event in self.events("r1", cascade(lie_at=1)):
            msg = {b"payload": json.dumps(event).encode()}
            assert worker.process_message(b"1", msg) and worker.process_message(b"1", msg)
        assert service.repository.get_run("r1")["status"] == "alerted"
        assert len(service.sessions["r1"].scores) == 5

    def test_malformed_messages_are_dropped(self):
        client, _ = make_client()
        worker = TraceWorker(client.app.state.service)
        assert worker.process_message(b"1", {b"payload": b"{nope"}) is True
        assert worker.process_message(b"2", {}) is True
        with pytest.raises(StreamEventError):
            parse_event('{"type": "step", "run_id": "r"}')

    def test_ingest_needs_redis(self):
        client, _ = make_client()
        assert client.post("/v1/ingest", json={"events": []}).status_code == 503
