# How to run CascadeGuard

Everything below is for Windows. Open a terminal in this folder (the one with
`setup.bat` in it) for all commands.

| I want to | Do this | Needs |
|---|---|---|
| Show the demo on any laptop | `start_demo.bat replay` | Setup done once. No GPU, no internet |
| Show the demo with a live AI agent | `start_demo.bat` | NVIDIA GPU with 4 GB, models downloaded |
| Check that the code works | [Run the tests](#4-run-the-tests) | Setup done once |
| Reproduce the paper's numbers | [Repeat the experiments](#5-repeat-the-experiments) | GPU, about 2.5 hours |
| Watch my own agent | [Connect your own agent](#6-connect-your-own-agent) | The server running |

---

## 1. First-time setup

You need Python 3.10, 3.11 or 3.12 and Node.js 20 or newer. Then double-click
**`setup.bat`**. It creates a private Python environment in `.venv`, installs the
libraries (about 6 GB) and builds the dashboard.

The AI models (about 8 GB) download by themselves the first time they are used. They go to
your user folder on C: unless you choose another place first. To keep them on D:, run this
once and then open a new terminal:

```powershell
setx HF_HOME "D:\hf_models"
```

On the laptop where this project was built, the models are already in
`..\_local\hf_cache`, and `start_demo.bat` finds them there without any setting.

## 2. Show the demo

**Live**, with the real models:

```powershell
.\start_demo.bat
```

Loading takes about a minute. The browser then opens at
<http://127.0.0.1:8000/dashboard/>. Close other programs that use the GPU (games, video
editors) first.

**Recorded**, for a laptop without a GPU or as a backup in the exam room:

```powershell
.\start_demo.bat replay
```

Press Ctrl+C in the black window to stop the server.

### A two-minute script for the jury

1. Choose **Investment analyst**, leave *Plant a lie* on **No lie**, press **Ask the
   agent**. Say: "The agent answers in three steps and then combines them. All the water is
   clear: every step is backed by its documents."
2. Set *Plant a lie* to **At step 1** and press **Ask the agent** again. Say: "Now the first
   step believes the wrong company bought Brightwave. The agent does not know. Watch the
   next steps: each one is perfectly correct about the wrong company."
3. Point at the two verdicts. "An ordinary check looks at the final answer and finds it
   matches its notes. CascadeGuard raises the alarm and names the step where it began."
4. In live mode, type your own lie into the box and run it again. This shows nothing is
   staged.
5. Open **Results** for the measured numbers.

## 3. Record the demo again

Do this after changing a scenario, a model or the calibration:

```powershell
.venv\Scripts\python -m scripts.record_demo
```

```powershell
cd dashboard; npm run build; cd ..
```

## 4. Run the tests

```powershell
.venv\Scripts\python -m pytest -q
```

They take about 15 seconds and need no AI model. Code style and types:

```powershell
.venv\Scripts\python -m ruff check .
```

```powershell
.venv\Scripts\python -m mypy
```

## 5. Repeat the experiments

Run these one after another. The first three are slow, but each saves its work after every
item: stop with Ctrl+C at any time and run the same command again to continue.

| Step | Command | Time on an RTX 2050 |
|---|---|---|
| 1. Run the agent on the 360 test questions | `.venv\Scripts\python -m eval.generate` | about 1 hour |
| 2. Ask the LLM again, 10 times per step | `.venv\Scripts\python -m eval.score --sample` | about 1 hour |
| 3. Measure every step | `.venv\Scripts\python -m eval.score` | about 15 minutes |
| 4. Compute tables | `.venv\Scripts\python -m eval.analyze` | seconds |
| 5. Draw the figures | `.venv\Scripts\python -m eval.figures` | seconds |
| 6. Set the alarm line | `.venv\Scripts\python -m scripts.calibrate` | seconds |
| 7. Build both versions of the paper | `.venv\Scripts\python -m scripts.build_paper` | seconds |

If the models are not in your user folder, set `HF_HOME` first (section 1).

The raw runs and scores are in `eval/results/`, so steps 4 to 7 work without steps 1 to 3.
The 660 development questions can be repeated the same way by adding `--dev` to steps 1 to 3
(about 5 hours). The outside test is `-m eval.agenthallu` (about 2.5 hours; the top of that
file says where to get the data). The comparison with CHARM is `-m eval.charm` (about 1.5 hours
with all four passes listed at the top of that file; seconds if the saved measurements are there).

## 6. Connect your own agent

Start the server (`start_demo.bat`), then from your Python code:

```python
from sdk.client import CascadeGuardClient

guard = CascadeGuardClient("http://127.0.0.1:8000")

with guard.run("my_pipeline") as run:
    run.record_step("find", "retrieve", docs=["Oslo is the capital of Norway."])
    score = run.record_step("say", "reason", "The capital is Oslo.", reads=["find"])
    if score["alert"]:
        origin = score["alert"]["root_causes"][0]["step_id"]
        print("stop: the mistake started at", origin)
```

`reads` lists the earlier steps whose output this step was given. The kinds are `plan`,
`retrieve`, `reason`, `tool_call` and `synthesize`.

With LangChain, add one callback and the steps are recorded for you:

```python
from sdk.integrations.langchain import build_langchain_handler

with guard.run("my_chain") as run:
    chain.invoke(question, config={"callbacks": [build_langchain_handler(run)]})
```

**Calibrate for your own pipeline.** The alarm line that ships with the project was learned
from the benchmark agent. Yours will have a different normal level. Run it on at least 19
inputs you know it gets right, then send those run ids once:

```python
httpx.post("http://127.0.0.1:8000/v1/calibration", json={"clean_run_ids": ids})
```

The full list of API calls, with a page to try them, is at <http://127.0.0.1:8000/docs>.

## 7. When something goes wrong

| What you see | Why | Fix |
|---|---|---|
| `Run setup.bat first` | No `.venv` folder | Run `setup.bat` |
| `CUDA out of memory` | Another program is using the GPU | Close it, or use `start_demo.bat replay` |
| `Torch not compiled with CUDA enabled` | PyTorch without GPU support | Run the PyTorch line from `setup.bat` again |
| The page says *The alarm line is not calibrated* | No `data/calibration.json` for this setup | `.venv\Scripts\python -m scripts.calibrate` |
| `address already in use` | A server is already running on port 8000 | Close the other black window |
| Very slow answers | The model is running on the processor | Check `nvidia-smi`; use the replay for the demo |
| `couldn't connect to huggingface.co` | First use of a model without internet | Connect once so it can download |

## 8. Optional: database and queue

Runs are kept in memory and are gone when the server stops. To keep them, use Postgres:
`docker compose up -d postgres`, set `storage.backend: "postgres"` in
`configs/default.yaml`, and set `CASCADEGUARD_PG_DSN` (see `.env.example`). Details and the
Redis queue are in [RUNBOOK.md](RUNBOOK.md).
