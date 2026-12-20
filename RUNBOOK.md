# Runbook

For whoever looks after a running CascadeGuard server. To start one, see
[HOW_TO_RUN.md](HOW_TO_RUN.md). All settings are in `configs/default.yaml`.

## When an alarm goes off

1. Open the run: dashboard, **Runs**, **Open**. Or `GET /v1/runs/{id}`.
2. The step marked *Mistake starts here* is the first suspect. Click it and compare what it
   said with the documents it read.
3. **It contradicts its documents:** the model made a mistake. Rerun from that step.
4. **It matches its documents:** either a document is wrong or outdated, or the alarm is
   false. Check the document.
5. **Many alarms at once:** something changed (a new model, prompt or document source).
   Calibrate again.

## Calibrate again

Needed after changing the agent's model, its prompts, its documents, or anything under
`scoring` or `models` in the settings.

1. Run the agent on at least 19 inputs it answers correctly (that is the minimum for a 5%
   false-alarm target; 100 or more is better).
2. `POST /v1/calibration` with `{"clean_run_ids": [...], "target_far": 0.05}`.

The result is saved and used for new runs at once. A saved calibration made with other
models is ignored at start-up, and `/health` then shows `"calibrated": false`.

## Let the server stop an agent

Set `blocking.mode: "block"`. The agent asks `POST /v1/decision/{run}/{step}` before each
step and holds back when `block` is true. `blocking.max_risk` adds a limit for a single
step. With `notify_only`, the default, the server reports but never blocks.

## Send alarms somewhere

```yaml
alerts:
  sinks:
    - { type: slack, url: "https://hooks.slack.com/services/..." }
    - { type: webhook, url: "https://example.com/hook" }
```

Each run sends at most one alarm. Keep real addresses out of the repository.

## Require a password

```yaml
auth: { enabled: true, api_key: "...", header: "X-API-Key" }
```

Everything except `/health` and `/docs` then needs the header. The dashboard has no login
page, so use this only for servers that agents talk to. Without it, do not open the server
to a network you do not trust: runs can contain private text.

## Keep runs in Postgres

1. `docker compose up -d postgres` creates the tables on first start. For an existing
   database run `python -m storage.apply_schema`.
2. Set `storage.backend: "postgres"` and `CASCADEGUARD_PG_DSN`.
3. Delete old runs regularly: `python jobs/retention.py --days 30`.

The dashboard shows runs since the last start; older ones are in the database.

## Use the queue

For many agents at once: `docker compose up -d redis`, set
`ingestion.mode: "redis_stream"`, start the server, and start **one**
`python -m api.worker`. Agents post to `/v1/ingest`. The message format is in
`api/streaming.py`. The worker has been tested with stand-in messages, not under load.

## If something fails

| Failure | What happens |
|---|---|
| Entailment model fails | the step request returns an error; nothing is scored silently |
| Alarm address unreachable | scoring goes on; the error is in the log |
| Redis down (monitor cache) | the server uses its own copy |
| Postgres down | step requests fail until it is back |
| Server restarted mid-run | that run is lost; start it again |
