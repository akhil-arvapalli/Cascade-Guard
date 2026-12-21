# CascadeGuard system design

This document has two parts:

- **High-level design (HLD):** what the parts of the system are, how they talk to each other
  and where they run.
- **Low-level design (LLD):** the modules, classes, database tables, web routes, settings and
  the exact steps the code takes for every step of an agent.

All diagrams are in [uml/](uml/). They are drawn from code by
[uml/draw.py](uml/draw.py) (`.venv\Scripts\python docs/uml/draw.py`), and they use the same names
as the code. The method itself, with proofs, is in [THEORY.md](THEORY.md). Every file and
function is explained in [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

---

# Part 1. High-level design

## 1.1 What the system does

An AI agent answers a question in several steps: it plans, searches, reads documents, reasons
and writes an answer. CascadeGuard receives every step as soon as it is finished. It answers at
once with a score and says whether the run should go on. When an alarm is raised, it names the
step where the error started.

![Data flow diagram, level 0](uml/dfd_context.png)

*Data flow diagram, level 0 (context). Outside the system there are three parties: the agent,
the operator in a browser, and an optional alarm channel.*

## 1.2 Architecture

![System architecture](uml/architecture.png)

| Part | Job | Built with |
|---|---|---|
| AI agent | Does the work; reports each finished step | Own code, or LangChain |
| Client (`sdk/`) | Sends steps over HTTP; can also ask before a step | Python, httpx |
| Web API (`api/`) | Receives steps, keeps one session per run, serves the dashboard | FastAPI, uvicorn |
| Engine (`core/`) | Scores steps, adds up risk, raises the alarm, names the origin | Python, NumPy |
| Three models (`core/models.py`) | Entailment, language model, embeddings | PyTorch, Transformers |
| Run store (`storage/`) | Keeps runs, steps, links between steps and alarms | Memory or PostgreSQL |
| Alarm line (`data/calibration.json`) | The threshold, set from known good runs | JSON file |
| Alarm channels (`core/alerts.py`) | Tell someone about an alarm | Log, webhook, Slack |
| Dashboard (`dashboard/`) | Shows a run live, the results and the demo | React, TypeScript, Vite |
| Queue worker (`api/worker.py`, optional) | Scores steps that arrive through a queue | Redis Streams |

The engine does not depend on the web server: the experiments in `eval/` call it directly. The
web server does not depend on a particular store or alarm channel: both are chosen in
`configs/default.yaml`.

## 1.3 How one step flows through the system

![Data flow diagram, level 1](uml/dfd_level1.png)

*Data flow diagram, level 1. Circles are processes, open boxes are stores of data, closed
boxes are outside parties.*

1. **Receive the step (1.0).** The agent sends the step: its text, the documents it was given
   and the earlier steps it read.
2. **Score its own risk (2.0).** The entailment model checks each sentence against everything
   the step was given. If at least 20% seems unsupported, the language model answers the same
   question ten more times (the second look). The result is the own risk H and the reliance α
   on each earlier step.
3. **Add inherited risk (3.0).** The cascade score adds the risk passed on from earlier steps.
4. **Check the alarm line and name the origin (4.0).** If the cascade score is above the line,
   the first alarm of the run is raised and the faulty step is named. The agent gets the score
   and the alarm at once and can stop.
5. **Show runs (5.0).** The dashboard reads the run from the store about three times a second.
6. **Set the alarm line (6.0).** From runs known to be good, the line is set so that at most a
   chosen share of good runs raises an alarm (5% by default).

The same order, with the messages between the parts, is in the
[sequence diagram](uml/sequence.png). The decisions for one step are in the
[activity diagram](uml/activity.png), and the two actors and what they can do are in the
[use case diagram](uml/use_case.png).

## 1.4 Where it runs

![Deployment diagram](uml/deployment.png)

| Setup | What runs | Needs |
|---|---|---|
| Full system (default) | Server, engine, three models and dashboard on one laptop | NVIDIA GPU with 4 GB, 16 GB RAM, 20 GB disk |
| Recorded demo | Dashboard replays saved runs | Any laptop, no GPU, no internet |
| Larger setup | Agent on another machine; PostgreSQL, Redis and workers added | Same server, plus these services |

## 1.5 Main design choices

The full list, with the reason for each and what was tried before, is in
[DECISIONS.md](../DECISIONS.md).

| Choice | Why |
|---|---|
| A run is a graph of steps (who read whose output) | Errors travel along these links; this is what makes inherited risk possible |
| Entailment model, sentence by sentence | Measures "is this supported by what the step was given", which is the error we look for |
| Second look only above a gate | Asking the model ten times is slow; it is done only for doubtful steps |
| Alarm line from good runs (conformal) | Gives a proven limit on false alarms without assuming how scores are distributed |
| Small local models | Everything runs on one 4 GB laptop GPU, and no data leaves the machine |
| Store and alarm channel behind interfaces | Memory for the demo, PostgreSQL for long-term use, without changing the engine |

## 1.6 Requirements

**Functional.** F1 receive steps; F2 own risk; F3 second look; F4 reliance and inherited risk;
F5 at most one alarm per run, sent to the log, a webhook or Slack; F6 name the origin; F7
dashboard, ask-before-acting and setting the alarm line. They are described in Chapter 3 of the
college report.

**Non-functional.**

| | Requirement | How it is met |
|---|---|---|
| N1 | Scores while the agent runs | One answer per step; measured on an RTX 2050 laptop: 108 ms per step at the median, 352 ms for 95% of steps. A second look adds 3.7 s at the median and is needed for about 1 step in 5 of good runs (`eval/results/summary.json`). |
| N2 | Few false alarms | At most a chosen share of good runs raises an alarm (5% by default), proven in [THEORY.md](THEORY.md) |
| N3 | Small hardware | One laptop with a 4 GB GPU; the recorded demo needs none |
| N4 | Testable | 441 automated tests, including every theorem on random graphs |
| N5 | Works with any agent | Only the text of each step and the links between steps are needed |
| N6 | Security | Optional API key on every route; models run locally, so step texts leave the machine only through an alarm channel you configure |
| N7 | Easy to change | Every tunable number is in `configs/`, not in the code |

Speed depends on the hardware. The numbers above are what was measured, not a promise for other
machines.

---

# Part 2. Low-level design

## 2.1 Modules

| Folder | Job | Main files and classes |
|---|---|---|
| `core/graph/` | A run as a graph | `Step`, `Document`, `PipelineGraph` |
| `core/scoring/` | Own risk, reliance, cascade score, second look | `grounding.py` (`Grounding`), `cascade_score.py`, `second_look.py`, `semantic_entropy.py` |
| `core/detection/` | The alarm line and the alarm | `Calibration`, `RunDetector` |
| `core/localization/` | Naming the origin | `RootCause`, `localize_root_cause` |
| `core/placement/` | Where to spend expensive checks (switched off by default) | `greedy_optimizer.py`, `PlacementCache` |
| `core/` | Puts it together; loads models; sends alarms | `engine.py` (`CascadeGuardEngine`, `RunSession`, `StepScore`, `Alert`), `models.py`, `alerts.py` |
| `api/` | Web server | `main.py` (`create_app`), `service.py` (`RunService`), `routes/`, `worker.py` |
| `storage/` | Saving runs | `TraceRepository`, `InMemoryTraceRepository`, `PostgresTraceRepository`, `schema.sql`, `CalibrationStore` |
| `sdk/` | Client for other agents | `CascadeGuardClient`, `RemoteRun`, LangChain integration |
| `agent/` | The demo agent | `RagAgent`, `Retriever`, `scenarios.py` |
| `eval/` | The experiments behind the paper | `generate.py`, `score.py`, `analyze.py`, `charm.py` |
| `dashboard/src/` | Web page | `DemoPage.tsx`, `RunsPage.tsx`, `ResultsPage.tsx`, `api.ts` |

## 2.2 Classes

![Class diagram](uml/class.png)

The class diagram shows the engine. Around it:

- **Storage.** `TraceRepository` is an interface with eight methods (`create_run`,
  `complete_run`, `save_step`, `save_edge`, `insert_alert`, `list_alerts`, `get_run`,
  `list_runs`). `InMemoryTraceRepository` and `PostgresTraceRepository` both provide it, so the
  rest of the code does not know which one is used.
- **Alarm channels.** `AlertSink` is an interface with one method, `send`. `LogSink`,
  `WebhookSink` and `SlackSink` provide it; `AlertDispatcher` sends each alarm to all of them.
- **Client.** `CascadeGuardClient.run()` returns a `RemoteRun`, which has `record_step` (report a
  finished step) and `check_step` (ask before taking one).

## 2.3 Main data structures

| Structure | Fields | Meaning |
|---|---|---|
| `Step` | `id`, `kind`, `output`, `retrieved_docs`, `predecessors`, `prompt` | One finished step; `predecessors` are the steps it read |
| `StepScore` | `H`, `unsupported`, `disagreement`, `alpha`, `h_cascade`, `chaf`, `depth`, `s_n`, `above_limit` | Everything measured for one step |
| `Calibration` | `h` (the alarm line), `statistic`, `target_far`, `n_runs` | The alarm line and how it was set |
| `Alert` | `alert_id`, `run_id`, `triggered_at_step`, `s_n_value`, `root_causes` | The one alarm of a run |
| `RootCause` | `step_id`, `share` | A candidate origin and its share of the run's risk |

## 2.4 Database

![Entity relationship diagram](uml/er.png)

The tables are created by [storage/schema.sql](../storage/schema.sql). The memory store keeps
the same information in Python dictionaries.

| Table | Key | Holds | Links |
|---|---|---|---|
| `pipeline_runs` | `run_id` | One row per run: template, start and end time, status (`running`, `completed`, `alerted`) | Has many steps and alarms |
| `steps` | `run_id` + `step_id` | Text, document ids, tool call and all scores of one step | Belongs to a run |
| `step_edges` | `run_id` + `from_step` + `to_step` | Reliance α of one step on an earlier one, and how it was measured | Both ends are steps of the same run |
| `alerts` | `alert_id` | Step that raised the alarm, the score, the named origin | Belongs to a run |

Step ids are only unique within a run, so they are always stored together with the run id.
Deleting a run deletes its steps, links and alarms (`ON DELETE CASCADE`).

## 2.5 Web API

All routes are under `/v1`. The full, interactive description is at
`http://127.0.0.1:8000/docs` while the server runs.

| Method | Address | Does |
|---|---|---|
| POST | `/v1/runs` | Start a run; returns its `run_id` |
| POST | `/v1/runs/{run_id}/steps` | Score one finished step; returns the scores and the alarm, if any |
| POST | `/v1/runs/{run_id}/finish` | Close the run; returns all scores |
| POST | `/v1/decision/{run_id}/{step_id}` | Ask before taking a step: would it cross the line? |
| POST | `/v1/ingest` | Put steps on the Redis queue (optional setup) |
| GET | `/v1/runs` | List runs |
| GET | `/v1/runs/{run_id}` | One run with its graph and scores (polled by the dashboard) |
| GET | `/v1/alerts` | List alarms, optionally for one run |
| GET | `/v1/eval/summary` | The measured results behind the paper |
| GET, POST | `/v1/calibration` | Read the alarm line, or set it from good runs |
| GET | `/v1/placement/templates` | Templates with a monitor set (semantic entropy, off by default) |
| POST | `/v1/placement/refresh` | Recompute that set |
| GET | `/v1/demo/scenarios` | Demo questions |
| POST | `/v1/demo/start` | Run the demo agent, optionally with a planted lie |
| GET | `/health` | Is the server up, which store, are the models loaded |

Example: sending step 2 of a run.

```json
POST /v1/runs/7f3c.../steps
{
  "step_id": "s2_reason",
  "kind": "reason",
  "output": "Brightwave was bought by Northwind in 2019.",
  "retrieved_docs": [{"doc_id": "d4", "title": "Brightwave", "content": "..."}],
  "predecessors": ["s1_search"]
}
```

The answer contains the scores (`H`, `unsupported`, `disagreement`, `h_cascade`, `alpha`,
`chaf`, `above_limit`, `elapsed_ms`) and `alert`, which is `null` until the run's alarm is
raised. The alarm lists the candidate origins with their shares.

## 2.6 What happens for every step

`RunSession.add_step` in [core/engine.py](../core/engine.py) does this:

```
add_step(step):
    check that every step it read is already known          (otherwise: error 400)
    add the step to the run's graph
    U, alpha = entailment check of each sentence against the documents
               and the outputs of the steps it read
    scale alpha down so that it adds up to at most 1          (Condition A)
    if U >= 0.2 and a language model is loaded:
        D = share of 10 new answers that do not support the step
        H = U * D
    else:
        H = U
    h_cascade = H + sum of alpha[i] * h_cascade[i] over the steps it read
    depth     = 1 + the largest depth of those steps
    if the step states facts (reason, tool_call, synthesize):
        above_limit = detector.update(h_cascade, depth)
    if above_limit and the run has no alarm yet:
        origin = earliest step whose H is at least 0.9 times the run's highest H
        raise the alarm with origin, save it, send it to the channels
    save the step and its scores; return them
```

Plans and searches do not state facts, so they never raise an alarm themselves; their risk is
still passed on. Every run has its own detector, so runs never affect each other.

## 2.7 Settings

All numbers that can be tuned are in [configs/default.yaml](../configs/default.yaml).
`configs/light.yaml` runs without PyTorch (for tests and machines without a GPU).

| Setting | Default | Meaning |
|---|---|---|
| `scoring.second_look_gate` | 0.2 | Share of unsupported text that triggers the second look |
| `scoring.second_look_samples` | 10 | Answers asked for in a second look; 0 switches it off |
| `models.nli`, `models.llm` | DeBERTa-v3-large, Qwen2.5-3B | Entailment and language model |
| `models.load_llm` | true | false: no demo agent and no second look, about 1.5 GB less GPU memory |
| `alarm.target_far` | 0.05 | Allowed share of good runs with an alarm |
| `alarm.statistic` | peak | `peak` (highest score) or `cusum` (running total, for long runs) |
| `blocking.mode` | notify_only | `block`: `/v1/decision` may tell the agent not to take the step |
| `storage.backend` | memory | or `postgres` (address in `CASCADEGUARD_PG_DSN`) |
| `ingestion.mode` | inline | or `redis_stream`, with `python -m api.worker` |
| `alerts.sinks` | none | Slack or webhook addresses |
| `auth.enabled` | false | true: every route needs the `X-API-Key` header |

## 2.8 Errors

| Situation | Answer |
|---|---|
| Unknown run | 404 |
| A step reads a step that was never sent | 400, with the missing step ids |
| The same step is asked about twice in `/v1/decision` | 409 |
| A run id that already exists | 409 |
| Finishing a run with no steps | 400 |
| A field is missing or has the wrong type | 422, from FastAPI |
| Wrong or missing API key (when switched on) | 401 |
| PostgreSQL chosen without its address, or Redis chosen but not reachable | The server refuses to start, with the reason |

The proven bound of Theorem 1 is checked on every step of the experiments and the tests
(`assert_theorem_1`); a score above it would stop them with `Theorem1Violation`.

## 2.9 Security

- **API key.** With `auth.enabled: true`, every route except `/health`, `/docs` and
  `/openapi.json` needs the key in the `X-API-Key` header. The comparison takes the same time
  whatever the input, so the key cannot be guessed character by character.
- **Local models.** The three models run on the machine itself. Step texts are not sent to any
  outside service, except to an alarm channel that you configure.
- **Secrets.** Database and Redis addresses, which can contain passwords, come from environment
  variables, not from files in the repository.
- **Logs.** With `logging.level: INFO`, each request is logged in JSON with its path, status and
  time. The default level, `WARNING`, logs only problems.

## 2.10 Tests

`.venv\Scripts\python -m pytest -q` runs 441 tests.

| File | Checks |
|---|---|
| `test_theory.py` | Theorem 1, Proposition 2 and Condition A on random graphs |
| `test_engine.py`, `test_scoring.py`, `test_pipeline_graph.py` | Scoring, the alarm and the origin |
| `test_api.py`, `test_hardening.py` | Every route, errors, API key, storage settings, logging |
| `test_postgres.py` | The PostgreSQL store on a real database |
| `test_sdk.py`, `test_agent.py` | Client, LangChain integration, demo agent |
| `test_eval.py`, `test_charm.py` | The experiment code and the CHARM comparison |
| `test_docs.py` | The guide covers every file and function, and links between documents work |
