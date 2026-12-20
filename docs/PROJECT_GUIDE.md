# CascadeGuard, explained from the beginning

Read this top to bottom once and you will be able to explain every part of the project.
Part 1 needs no background. Part 2 is the maths with worked numbers. Part 3 follows one
run through the code. Part 4 lists every file and function.

Related: [HOW_TO_RUN.md](../HOW_TO_RUN.md) to start it, [THEORY.md](THEORY.md) for the
proofs, [VIVA_QUESTIONS.md](VIVA_QUESTIONS.md) for likely exam questions,
[GLOSSARY.md](../GLOSSARY.md) for single terms.

---

# Part 1. The idea

**AI agents work in steps.** Ask one "What was the revenue of the company that bought
Brightwave?" and it plans, searches, works out *which company*, searches again, finds the
*revenue*, and writes an answer. Each step reads what earlier steps wrote.

**AI models sometimes make things up.** This is called a hallucination: a fluent
statement that nothing supports.

**In an agent, one made-up fact spreads.** Say the first step wrongly decides the buyer was
Tessaro. The next step looks up Tessaro's revenue and gets it *right*. The last step
combines them and also does its job properly. The final answer is wrong, yet the last two
steps did nothing wrong. We call this a **cascading hallucination**.

**Ordinary checkers miss it.** They compare one answer with the text that step was given.
The last step matches its notes perfectly, because the notes themselves are wrong.

**CascadeGuard watches the whole chain.** For every step it asks two questions:

1. Did this step say something that nothing it read supports? (its **own risk**)
2. Did it rely on an earlier step that was risky? (its **inherited risk**)

It adds these up as the agent works, raises an alarm when the total is unusual, and names
the step where the trouble started.

**What it is, physically.** A server with a small web API. Any agent sends it each step as
it finishes and gets the scores back. The dashboard is a web page on the same server. The
"SDK" is only a small Python helper for sending steps, so you do not have to write the web
calls yourself.

**Where it could be used.** Anywhere a wrong answer is costly and several AI steps feed
each other: medical information, financial research, legal search, customer support.

---

# Part 2. The maths, with numbers

We use one example all the way through:

| Step | Read | Said | Truth |
|---|---|---|---|
| s1 | a document | "Tessaro bought Brightwave" | wrong, the document says Halden |
| s2 | another document | "Tessaro's revenue was 910 million" | right, that document says so |
| s3 | s1 and s2 | "Brightwave's buyer had revenue of 910 million" | wrong because of s1 |

## 2.1 Own risk, H

*How much of this statement is backed by nothing the step was given?*
0 means fully backed, 1 means not at all.

We split the statement into sentences. For each sentence and each text the step was given,
an **entailment model** returns the probability that the text proves the sentence. We keep
the best one. H is 1 minus the average of those.

| Step | Best support | H |
|---|---|---|
| s1 | 0.00 (its document says Halden) | **1.00** |
| s2 | 0.99 (its document says exactly this) | **0.01** |
| s3 | 0.98 (s1 and s2 together prove it) | **0.02** |

Look at s3: checked alone, it seems fine. That is the blind spot.

## 2.2 Reliance, α (alpha)

*How much did step j lean on step i?* From 0 (not at all) to 1 (completely).

We measure it with the same entailment model: how well step i's statement supports step
j's sentence, or how much support is lost when step i is taken away. Documents compete for
the same budget: if a document also proves the sentence, the step relied less on step i.

In the example s3 needs both s1 and s2, so it leans on each equally:
α(s1→s3) = 0.5 and α(s2→s3) = 0.5. s2 is proved by its own document, so α(s1→s2) = 0.

**The budget rule:** the α values going into one step never add up to more than 1. You
cannot rely 100% on three different things at once.

There is a second way to measure α, by reading the language model's **attention** (which
words it looked at while writing). It needs access to the inside of the model, so it only
works with a local one. The experiments compare the two.

## 2.3 Cascade score, H_cascade

*Own risk plus the share inherited from earlier steps.*

    H_cascade(j) = H(j) + Σ α(i→j) · H_cascade(i)

| Step | Calculation | H_cascade |
|---|---|---|
| s1 | 1.00 | **1.00** |
| s2 | 0.01 + 0 × 1.00 | **0.01** |
| s3 | 0.02 + 0.5 × 1.00 + 0.5 × 0.01 | **0.525** |

s3 went from 0.02 to 0.525: the inherited risk is now visible.

## 2.4 Amplification, CHAF

*How far has risk piled up beyond the worst single step?*

    CHAF(j) = H_cascade(j) / (largest H among j and everything before it)

**Theorem 1** says CHAF is at most depth + 1, where depth is the number of hand-overs
before the step. So risk can build up along a chain, but only linearly. The proof is half a
page in [THEORY.md](THEORY.md). It depends on the budget rule.

## 2.5 The second look

The entailment model is sometimes wrong: about one *good* run in four contains a sentence it
objects to unfairly. So when it objects (risk of 0.2 or more), we ask the language model the
same question again, 10 times, and check whether the new answers back the statement.

    own risk = unsupported part × disagreement

- It gives the same answer again: disagreement is near 0, and the objection is dropped.
- It gives other answers: disagreement is near 1, and the risk stays.

For s1 in the example: nothing supports "Tessaro" (1.00), and all 10 new answers say
"Halden" (disagreement 1.00), so its own risk stays 1.00.

Asking 10 times is slow, but it only happens for suspicious steps.

## 2.6 The alarm

The alarm goes off when the cascade score of any step passes the **alarm line**.

**Where the line comes from.** We run the agent on questions it gets right, note the highest
cascade score of each run, and put the line so that only a chosen share of them, 5%, would
cross it. Proposition 2 in THEORY.md proves that new good runs then raise false alarms at
most that often. This is called conformal calibration.

**CUSUM, the alternative.** Our first design added up small deviations step by step, a
method from factory quality control made for long sequences. Our runs have three to five
steps that state facts. There it catches as many errors as the simple rule, but needs twice
as many good runs to calibrate. It is still built in (`alarm.statistic: "cusum"`) for long
runs, with the same guarantee.

## 2.7 Two parts that are built in but switched off

**Semantic entropy** measures how spread out the model's answers are, whatever the step said
(Eq. 9), and is mixed in with a weight λ (Eq. 10). Used instead of the second look it caught
less than half as many planted errors: a model can be very sure and wrong, and a planted
error does not change how sure the model is.

**Monitor placement** chooses in advance which steps get expensive checks, under a budget
(Eq. 13). **Theorem 2** shows the perfect choice is NP-hard (no fast exact method is known);
our method is guaranteed to reach at least 63% of the best possible value. The second look
makes this choice during the run instead.

## 2.8 Root cause

**Where did it start?** Own risk already leaves out what a step inherited, so we name the
first step whose own claim is clearly unsupported. In the example that is s1 (own risk
1.00). If two steps are nearly tied, the earlier one is named.

**How much damage did it do?** The risk of the whole run can be split exactly into "how much
goes back to each step":

| Goes back to | Calculation | Amount | Share |
|---|---|---|---|
| s1 | 1.00 at s1 + 1.00 × 0.5 at s3 | 1.50 | **98%** |
| s3 | 0.02 at s3 | 0.02 | 1% |
| s2 | 0.01 at s2 + 0.01 × 0.5 at s3 | 0.015 | 1% |

So the system says: the mistake started at s1, and nearly all the risk in this run goes
back to it.

---

# Part 3. One run through the code

What happens when the agent finishes step s3 and reports it:

1. `sdk/client.py`: `RemoteRun.record_step` sends the step to the server.
2. `api/routes/ingest.py`: `add_step` checks the data and calls the service.
3. `api/service.py`: `RunService.add_step` finds the run and passes the step on.
4. `core/engine.py`: `RunSession.add_step` does the work:
   - `core/graph/pipeline_graph.py` adds the step to the run's graph;
   - `core/scoring/grounding.py` says how unsupported it is, and gives **α**;
   - `core/scoring/second_look.py` asks the model again if it looks suspicious, giving **H**;
   - `_score` computes **H_cascade**;
   - `core/detection/detector.py` compares it with the alarm line;
   - on the first alarm, `core/localization/root_cause.py` names the step it started at.
5. Back in `RunService.add_step`, the scores are stored (`storage/`) and an alarm is sent
   out (`core/alerts.py`).
6. The answer goes back to the agent, which can stop, retry or carry on.
7. The dashboard asks `GET /v1/runs/{id}` about three times a second and redraws.

In the demo, the agent itself (`agent/rag_agent.py`) runs inside the server, started by
`api/routes/demo.py`. Its steps take the same path from point 3 on.

---

# Part 4. Every file and function

```
core/        the method itself. No web server, no database
agent/       the AI agent we watch in the demo and the experiments
api/         the web server
sdk/         helpers for sending your own agent's steps
storage/     where runs and the calibration are kept
eval/        the experiments behind the paper
scripts/     small commands: calibrate, record the demo
jobs/        maintenance commands for a running server
dashboard/   the web page
configs/     all settings
tests/       automatic checks
docs/        this guide, the proofs, exam questions, UML diagrams (uml/)
```

## core/: the method

### `core/graph/pipeline_graph.py`: the run as a graph
- `Document`: one text a step was given: id, title and content. `evidence` joins title and
  content, because a text often makes no sense without its title.
- `Step`: one step: id, kind, output, documents, which earlier steps it read, the prompt
  it answered. Refuses an unknown kind.
- `CLAIM_KINDS`: the kinds that state facts (`reason`, `tool_call`, `synthesize`). Plans and
  searches state nothing, so they get no risk score.
- `cosine_similarity(a, b)`: how alike two vectors are, from −1 to 1.
- `PipelineGraph`: all steps of one run.
  - `add_step`: adds a step. Refuses a repeated id or a step that reads something unknown.
  - `edges_into`, `edges_out_of`, `edges`: who read whom.
  - `topo_order`: an order where every step comes after what it read.
  - `depth`: number of hand-overs on the longest path to a step.

### `core/scoring/grounding.py`: own risk H and reliance α
- `split_sentences(text)`: cuts an answer into sentences.
- `entail_many`: asks the entailment model many questions at once when it can.
- `ground_nli(output, docs, preds, entail_fn)`: the main method (section 2.1 and 2.2).
  Returns a `Grounding` with H, α per earlier step, and `exposure` (used by the noisy-OR
  variant).
- `ground_cosine`: a cheaper, weaker version that compares whole texts by meaning.

### `core/scoring/cascade_score.py`: adding risk up
- `normalize_alpha`: enforces the budget rule.
- `compute_h_cascade`: Eq. 5, in one pass.
- `compute_noisy_or`: an alternative rule that treats scores as probabilities.
- `compute_max_upstream_h`, `compute_chaf`: the amplification factor.
- `compute_inherited`: H_cascade minus H.
- `compute_influence`: how much each step influences each later one, along all paths.
- `check_theorem_1`, `assert_theorem_1`: test the bound. The live path does not call them.

### `core/scoring/propagation.py`
- `attention_reliance(attention, spans)`: α from the model's attention (Eq. 6).

### `core/scoring/semantic_entropy.py`: how sure is the model? (off by default)
- `cluster_by_meaning`: puts answers that imply each other in one group.
- `semantic_entropy`: how spread out the groups are, 0 to 1. Refuses steps that were not
  chosen for monitoring.

### `core/scoring/risk_combiner.py`
- `chrs(h_cascade, se, λ)`: Eq. 10, used only with semantic entropy.

### `core/scoring/second_look.py`: ask again
- `sample_many`: gets K answers to one prompt.
- `disagreement`: how little those answers back the statement, 0 to 1.

### `core/detection/detector.py`: the alarm
- `Calibration`: the alarm line and how S is built. `advance` gives S after one more step.
- `calibrate(clean_runs, target_far)`: sets the line from clean runs.
- `run_maximum`: the highest S of one run.
- `RunDetector`: S for one run. `project` says what S would become; `update` moves on.
- `_fit_depth_stats`: for CUSUM: average and spread of clean steps at each depth.
- `arl0_approximation`, `solve_control_limit`: the textbook CUSUM formula (Eq. 12) and its
  inverse, kept as a reference.

### `core/localization/root_cause.py`
- `localize_root_cause`: names the likely origins, most likely first (section 2.8).
- `risk_shares`: how much of the run's risk goes back to each step.

### `core/placement/`: where to spend expensive checks (used only with semantic entropy)
- `risk_model.py`: `CapturedRisk` says how much risk a set of monitored steps would have
  seen in past runs. `structural_prior` is the guess for a pipeline with no past.
- `greedy_optimizer.py`: `optimize_placement` picks the set within the budget.
  `brute_force_placement` tries everything, to check the first one in tests.
- `cache.py`: remembers the chosen set per pipeline, in memory or in Redis.

### `core/models.py`: the three AI models (the only file that needs PyTorch)
- `SemanticEmbedder`: text to a vector that stands for its meaning (bge-small).
- `NliModel`: entailment: does text A prove sentence B? (DeBERTa-v3-large)
- `LocalLLM`: the language model (Qwen2.5-3B, shrunk to 4-bit to fit 4 GB). Calling it
  gives one fixed answer, `sample` gives several random ones, `attention_alpha` reads its
  attention.
- `_LRU`: remembers recent results. `GPU_LOCK`: one model uses the GPU at a time.

### `core/embeddings.py`
- `HashingEmbedder`: counts letter groups; measures spelling, not meaning. For tests only.
- `load_embedder`: picks the embedder named in the settings.

### `core/engine.py`: puts it together
- `StepScore`: all numbers for one step. `AnalysisResult`: all steps of a run and its alarm.
- `RunSession`: one run in progress. `add_step` scores a step for good; `preview` scores a
  step without keeping it; `_score` is the calculation both use.
- `CascadeGuardEngine`: holds models and settings. `ground`, `second_look` and `entropy` call the
  scoring code; `start_run` opens a session; `analyze_run` replays a finished run; `calibrate`
  learns the alarm line; `refresh_placement` and `monitor_set` manage expensive checks.

### `core/alerts.py`: telling someone
- `LogSink`, `WebhookSink`, `SlackSink`: print the alarm, post it to a web address, or post
  it to Slack. `build_sink` creates one from the settings.
- `AlertDispatcher`: sends each run's alarm once.

## agent/: the watched agent

### `agent/rag_agent.py`
- `Passage`, `Retriever.search`: a text, and finding the texts closest to a question.
- `parse_plan`, `step_ids`: read the plan; name the steps (`s1_plan`, `s2_search`, ...).
- `RagAgent.run`: plan, then search and answer for each sub-question, then the final
  answer. Hands over each step as it finishes. `tamper` lets the demo plant a lie; `prefix`
  lets the experiments rerun from the middle.
- `_search`, `_reason`, `_short`: one search, one answer, and cutting an answer down to the
  bare name to use in the next question.

### `agent/scenarios.py`
- `SCENARIOS`: the three demo questions with their texts and lies. All names are made up.

## api/: the web server

- `main.py`: `load_config` reads the settings, `build_engine` loads the models,
  `create_app` builds the server. Also the optional password check (`ApiKeyMiddleware`),
  request timing and log format.
- `service.py`: `RunService`: `start_run`, `add_step`, `finish_run`, shared by every way
  in. `history` collects past runs for monitor placement.
- `streaming.py`, `worker.py`: an optional queue. `parse_event` checks a message,
  `TraceWorker` scores it.

| Address | Function | What it does |
|---|---|---|
| `POST /v1/runs` | `ingest.create_run` | start a run |
| `POST /v1/runs/{id}/steps` | `ingest.add_step` | score a finished step |
| `POST /v1/runs/{id}/finish` | `ingest.finish_run` | close a run, get all scores |
| `POST /v1/decision/{id}/{step}` | `decision.decide_step` | may the agent take this step? |
| `GET /v1/runs`, `GET /v1/runs/{id}` | `dashboard.list_runs`, `get_run` | look at runs |
| `GET /v1/alerts` | `dashboard.list_alerts` | all alarms |
| `GET /v1/eval/summary` | `dashboard.eval_summary` | the measured results |
| `GET`, `POST /v1/calibration` | `calibration.get_calibration`, `calibrate` | see or set the alarm line |
| `POST /v1/placement/refresh` | `calibration.refresh_placement` | choose monitored steps again |
| `GET /v1/demo/scenarios`, `POST /v1/demo/start` | `demo.scenarios`, `start` | the demo |
| `POST /v1/ingest` | `ingest.ingest` | put steps on the queue |
| `GET /health` | in `main.py` | is it running, which models are loaded |

## sdk/: connecting another agent

- `client.py`: `CascadeGuardClient.run` opens a run; `record_step` reports a step;
  `check_step` asks before taking one.
- `integrations/langchain.py`: `build_langchain_handler` records a LangChain agent by
  itself. It works out what a model call read by looking for earlier outputs in its prompt.

## storage/

- `repository.py`: `InMemoryTraceRepository` keeps runs until the server stops.
- `postgres_impl.py`, `schema.sql`, `apply_schema.py`: the same in a Postgres database.
- `calibration_store.py`: saves the alarm line. Remembers which models produced it and
  ignores it when they change.

## eval/: the experiments

- `musique.py`: loads the MuSiQue questions, checks answers (`contains_answer`), picks
  believable wrong answers (`WrongAnswers`) and plants them (`plant_error`).
- `generate.py`: runs the agent on every question and again with planted errors.
- `traces.py`: the file format for saved runs.
- `score.py`: measures every step once with the real models, including the baselines.
- `analyze.py`: turns measurements into results: `Split` keeps development and test apart,
  `Replay` recomputes a run with any settings, `evaluate` rates one detector,
  `localization` rates root-cause naming, `far_curve` checks the false-alarm promise.
- `agenthallu.py`: the outside test on 693 runs of other agents.
- `charm.py`: the comparison with CHARM, the closest published system, on our own runs.
- `figures.py`, `paper_numbers.py`: draw the figures and fill in the paper's numbers.

## scripts/ and jobs/

- `calibrate.py`: sets the alarm line from the benchmark's clean runs.
- `record_demo.py`: records the demo for laptops without a GPU.
- `build_paper.py`: builds the college and the conference version of the paper.
- `open_when_ready.py`: opens the browser when the server answers.
- `jobs/refresh.py`: chooses monitored steps again on a running server.
- `jobs/retention.py`: deletes old runs from Postgres.

## dashboard/src/

- `App.tsx`: the header and the three pages. `api.ts`: talks to the server.
- `DemoPage.tsx`: choose, plant a lie, run live or recorded.
- `RunsPage.tsx`: all runs since the server started. `ResultsPage.tsx`: measured results.
- `components/Pipeline.tsx`: the steps, pipes and dye. `Alarm.tsx`: the alarm chart.
  `Verdict.tsx`: ordinary check against CascadeGuard.

## tests/

| File | Checks |
|---|---|
| `test_theory.py` | every theorem on random graphs, the old counterexamples, false-alarm control |
| `test_scoring.py` | H, α, entropy and CHRS against numbers worked out by hand |
| `test_engine.py` | whole runs: clean stays quiet, a lie is carried and traced back |
| `test_api.py` | the web API, alarms, decisions, calibration, the queue |
| `test_agent.py` | the agent and planted errors |
| `test_eval.py` | the analysis on made-up data with known answers |
| `test_sdk.py` | the client and a real LangChain chain |
| `test_postgres.py` | storage on a real database |
| `test_pipeline_graph.py`, `test_hardening.py` | the graph; password, health and logs |
| `test_docs.py` | this guide names every file and function, and links work |

---

# Part 5. The small helpers

Everything not named in part 4. A leading `_` means "used only inside this file".

| File | Name | What it does |
|---|---|---|
| `core/alerts.py` | `AlertSink` | what any alarm channel must be able to do: `send` |
| `core/detection/detector.py` | `CusumConfigError` | raised for impossible settings, such as too few good runs |
| `core/embeddings.py` | `EmbeddingFn` | the shape of any embedder: text in, vector out |
| `core/localization/root_cause.py` | `RootCause` | a step and its share of the run's risk |
| `core/models.py` | `_device` | graphics card if there is one, else processor |
| `core/placement/cache.py` | `PlacementCache`, `InProcessPlacementCache`, `RedisPlacementCache`, `build_placement_cache` | remember monitored steps in memory or Redis; pick one from the settings |
| `core/placement/greedy_optimizer.py` | `_complete_greedily` | from a starting set, keep adding the best step per cost |
| `core/scoring/cascade_score.py` | `Theorem1Report`, `Theorem1Violation` | result of checking the bound; the error when it fails |
| `core/scoring/semantic_entropy.py` | `UnmonitoredStepError` | raised when entropy is asked for an unplanned step |
| `agent/scenarios.py` | `Scenario` | one demo question with plan, texts and lies |
| `api/main.py` | `JsonFormatter`, `setup_logging`, `RequestTimingMiddleware` | log lines as JSON; how long each request took |
| `api/main.py` | `calibration_store`, `_build_repository` | open the saved alarm line; choose where runs are stored |
| `api/service.py` | `step_from_json` | turn received data into a `Step` |
| `api/streaming.py` | `StreamEventError` | a queue message in the wrong format |
| `api/routes/ingest.py` | `DocIn`, `StepIn`, `RunIn`, `EventIn`, `IngestIn` | what each request must contain; wrong data is refused |
| `api/routes/ingest.py` | `service_of`, `require_run`, `score_json`, `alert_json` | get the service; refuse unknown runs; turn scores and alarms into JSON |
| `api/routes/calibration.py` | `CalibrateIn`, `RefreshIn`, `list_templates` | request contents; names of known pipelines |
| `api/routes/dashboard.py` | `run_json` | one run with all its scores, for the web page |
| `api/routes/decision.py` | `DecisionIn` | the step an agent is asking about |
| `api/routes/demo.py` | `Lie`, `StartIn`, `scenario_json`, `run_scenario` | what to plant and where; run the agent through a scenario |
| `sdk/client.py` | `_body`, `_checked` | build a request; turn an error answer into a Python error |
| `sdk/integrations/langchain.py` | `Recorder` | anything with `record_step`, such as a client run |
| `storage/calibration_store.py` | `CalibrationStore`, `scoring_fingerprint` | save and load the alarm line; which settings it belongs to |
| `storage/repository.py` | `AlertRecord`, `TraceRepository`, `make_postgres_repository`, `_now` | a stored alarm; what any store must do; open Postgres; the time |
| `storage/postgres_impl.py` | `PostgresTraceRepository`, `_as_uuid`, `_run_row_to_dict` | the Postgres store; convert ids and rows |
| `eval/musique.py` | `Question`, `_rows`, `_question`, `load_questions` | one question; load, trim and choose them |
| `eval/musique.py` | `_readable`, `_normalize`, `_shape` | reword machine-written sub-questions; ignore case and punctuation; is an answer a year, a number or a name? |
| `eval/musique.py` | `without_shared_parts` | test questions with no sub-question in common with development |
| `eval/generate.py` | `inject`, `add_attention`, `to_trace` | rerun with a planted error; measure attention; pack a run for saving |
| `eval/traces.py` | `step_record`, `step_from_record`, `append` | write a step, read it back, add a run to the file |
| `eval/score.py` | `selected`, `Samples`, `draw_samples` | which runs to measure; the saved extra answers; ask the model for them |
| `eval/score.py` | `support`, `score_trace`, `_score_claim` | entailment by the best text; measure one run; measure one step |
| `eval/analyze.py` | `load_rows`, `graph_of`, `claims_of`, `qid` | read scores; rebuild the graph; steps that state facts; question id |
| `eval/analyze.py` | `conformal_threshold`, `step_max`, `evaluate`, `rate_detector`, `ours`, `fit` | alarm line from good runs; highest value in a run; rate a method; rate a version of ours; calibrate it |
| `eval/analyze.py` | `auroc`, `roc`, `wilson`, `rate`, `bootstrap_diff` | the statistics: ranking quality, its curve, intervals, shares, difference between methods |
| `eval/analyze.py` | `first_unsupported`, `by_hops`, `on_separate_questions`, `natural_origins`, `asked`, `alpha_agreement`, `latency`, `second_look_ms` | one function per table or figure in the report |
| `eval/agenthallu.py` | `text_of`, `chunks`, `score_run` | read logs of other agents; cut long texts; measure one run |
| `eval/charm.py` | `Reading`, `signals`, `drift_anomaly`, `calibrated`, `inflation_anomaly`, `without_confidence` | one way to apply CHARM; its signal per step and the parts of it |
| `eval/charm.py` | `stage_texts`, `token_confidence`, `measure_confidence`, `read_confidence`, `Models`, `measure`, `load_measured` | what CHARM sees; how sure the agent was; its two models; measure one run and read it back |
| `eval/charm.py` | `run_score`, `named_step`, `compare_readings`, `compare`, `check` | a run's highest signal; the step it points to; choose the best version on development runs; the final comparison; our arithmetic against CHARM's own code |
| `eval/figures.py` | `interval`, `percent_axis`, `save`, `detection`, `final_step`, `false_alarm_control` | drawing helpers and one function per figure |
| `eval/paper_numbers.py` | `numbers`, `outside_numbers`, `charm_numbers`, `detector_row`, `tables`, `command`, `pct`, `interval`, `tex` | write each number and table as a LaTeX command |
| `jobs/refresh.py` | `refresh_once` | one round of choosing monitored steps |
| `jobs/retention.py` | `purge_older_than` | delete finished runs older than N days |
