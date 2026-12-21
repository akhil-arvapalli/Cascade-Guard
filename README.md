# CascadeGuard

**Finds the step where an AI agent went wrong, while the agent is still running.**

AI agents answer hard questions in steps, and each step reads what earlier steps wrote. If
one step makes something up, later steps can be perfectly careful and still end up wrong,
because they trust it. Checking the final answer does not help: it matches its notes, and
the notes are wrong.

CascadeGuard watches every step. It separates the risk a step *created* from the risk it
*inherited*, raises an alarm, and names the step where the mistake started.

![Results](eval/results/figures/detection.png)

*Runs that raised an alarm, with 95% intervals. In brackets: false alarms on good runs.*

## Results

Measured on 360 questions generated after the method was fixed. Details, including what
does not work, are in [EVAL_REPORT.md](EVAL_REPORT.md).

| | CascadeGuard | Check the final answer | Check every step against its documents | CHARM (2026), best version |
|---|---|---|---|---|
| Planted errors caught | **93%** | 23% | 37% | 61% |
| The agent's own errors caught | **33%** | 7% | 7% | 13% |
| False alarms on good runs (target 5%) | 7% | 6% | 3% | 6% |
| Right step named, planted errors | **98%** | | 88% | 63% |
| Right step named, the agent's own errors | 30% | | **45%** | 35% |

CHARM is the closest published system. We adapted it to our agent ourselves; how, and what to keep
in mind, is in the report.

Asking the model again at *every* step catches slightly more planted errors (95%) but fewer
of the agent's own (20%), and costs about five times as many model calls on good runs.
On the agent's own errors the two rank runs about equally well (AUROC 0.78 and 0.77), so part
of that lead comes from CascadeGuard's higher false-alarm rate.

**Where it does not work:** on logs of other agents full of tool calls and maths it did no
better than guessing. It is made for steps that state facts from documents, and it has to run
next to the agent.

The agent's own errors are hard: it often repeats the same mistake when asked again, or was
misled by a passage that really says so.

## Try it

On Windows, with Python 3.10 to 3.12 and Node 20 or newer:

```powershell
.\setup.bat
.\start_demo.bat replay
```

The demo opens in your browser. Plant a lie in an early step and watch it spread. Without
`replay`, a real agent runs on your own GPU (NVIDIA, 4 GB). Everything else, including how
to connect your own agent, is in **[HOW_TO_RUN.md](HOW_TO_RUN.md)**.

## How it works

1. **Is it supported?** An entailment model checks each sentence of a step against
   everything the step was given.
2. **Second look.** If not, the language model is asked the same question again. If its new
   answers disagree, the step is risky. Only about a fifth of the steps in good runs need
   this.
3. **Inherited risk.** A step that relies on a risky step inherits part of its risk.
4. **Alarm.** The line is set from runs known to be good, so that at most a chosen share of
   good runs ever raises an alarm. This is proved, without assumptions about the scores.

## Documents

| File | For |
|---|---|
| [HOW_TO_RUN.md](HOW_TO_RUN.md) | starting, testing, repeating the experiments, your own agent |
| [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) | the whole project explained, every file and function |
| [docs/VIVA_QUESTIONS.md](docs/VIVA_QUESTIONS.md) | questions a jury may ask |
| [docs/THEORY.md](docs/THEORY.md) | definitions and proofs |
| [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) | high-level and low-level design: parts, data flow, database, web API, settings, errors |
| [docs/uml/](docs/uml/) | architecture, UML, data flow and ER diagrams (redraw: `python docs/uml/draw.py`) |
| [EVAL_REPORT.md](EVAL_REPORT.md) | all results and their limits |
| [GLOSSARY.md](GLOSSARY.md) | every symbol and term |
| [RUNBOOK.md](RUNBOOK.md) | looking after a running server |
| [DECISIONS.md](DECISIONS.md), [CHANGELOG.md](CHANGELOG.md), [TODO.md](TODO.md) | why, what changed, what is left |
| [paper/](paper/) | the paper, as a conference and a college version with the same text; its numbers are filled in from the results |

## Data and licence

Code: [MIT](LICENSE). Saved runs in `eval/results/` contain questions and passages from
[MuSiQue](https://github.com/StonyBrookNLP/musique) (CC BY 4.0). The outside test uses
[AgentHallu](https://github.com/liuxuannan/AgentHallu) (CC BY 4.0), which is not included.
