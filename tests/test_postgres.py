"""The Postgres store against a real database.

Uses $CASCADEGUARD_PG_DSN when set, otherwise the small embedded Postgres from
`pip install pgserver`. Skipped when neither is there.
"""

import os
import uuid

import pytest
from fastapi.testclient import TestClient

from api.main import create_app, load_config
from core.alerts import AlertDispatcher
from core.graph.pipeline_graph import Document, Step
from tests.test_api import push
from tests.test_engine import cascade, make_engine

psycopg = pytest.importorskip("psycopg")


@pytest.fixture(scope="module")
def dsn(tmp_path_factory):
    server = None
    uri = os.environ.get("CASCADEGUARD_PG_DSN")
    if not uri:
        pgserver = pytest.importorskip("pgserver")
        server = pgserver.get_server(tmp_path_factory.mktemp("pg"))
        uri = server.get_uri()
    from storage.apply_schema import apply_schema

    apply_schema(uri)
    apply_schema(uri)  # safe to repeat
    yield uri
    if server:
        server.cleanup()


@pytest.fixture()
def repo(dsn):
    from storage.postgres_impl import PostgresTraceRepository

    return PostgresTraceRepository(dsn)


def test_two_runs_with_the_same_step_names_through_the_api(repo, dsn):
    cfg = {**load_config(), "alarm": {}, "scoring": {"tier": "nli"}}
    app = create_app(cfg, repo, AlertDispatcher([]), make_engine(config=cfg))
    client = TestClient(app)
    bad, good = push(client, cascade(lie_at=1)), push(client, cascade(None))
    for run_id in (bad, good):
        client.post(f"/v1/runs/{run_id}/finish")

    assert repo.get_run(bad)["status"] == "alerted"
    assert repo.get_run(good)["status"] == "completed"
    assert [a.root_cause_step for a in repo.list_alerts(bad)] == ["s1"]
    assert repo.list_alerts(good) == []
    newest = [r["run_id"] for r in client.get("/v1/runs").json()["runs"]][:2]
    assert newest == [good, bad]
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT h_score, alpha, alpha_method FROM steps JOIN step_edges "
            "ON (steps.run_id, step_id) = (step_edges.run_id, to_step) "
            "WHERE steps.run_id = %s AND step_id = 's2'",
            [bad],
        ).fetchall()
    assert rows == [(0.0, 1.0, "nli")]


def test_step_with_documents_and_a_tool_call(repo, dsn):
    run_id = str(uuid.uuid4())
    repo.create_run(run_id, "t")
    step = Step("s", "retrieve", "Found: d1", [Document("d1", "x")], tool_invocation={"query": "q"})
    repo.save_step(run_id, step, {"h": None, "fidelity": "cheap"})
    repo.save_step(run_id, step, {"h": 0.4, "fidelity": "full"})  # replaces, not duplicates
    with psycopg.connect(dsn) as conn:
        rows = conn.execute(
            "SELECT retrieved_doc_ids, tool_call, h_score FROM steps WHERE run_id = %s", [run_id]
        ).fetchall()
    assert rows == [(["d1"], {"query": "q"}, 0.4)]


def test_retention_deletes_old_finished_runs_only(repo, dsn):
    from jobs.retention import purge_older_than

    old, running = str(uuid.uuid4()), str(uuid.uuid4())
    for run_id in (old, running):
        repo.create_run(run_id, "t")
        repo.save_step(run_id, Step("s", "reason", "x"), {})
    repo.complete_run(old, "completed")
    with psycopg.connect(dsn) as conn:
        conn.execute(
            "UPDATE pipeline_runs SET completed_at = now() - interval '40 days' WHERE run_id = %s",
            [old],
        )
    assert purge_older_than(30, dsn) == 1
    assert repo.get_run(old) is None and repo.get_run(running) is not None
