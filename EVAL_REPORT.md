# Results

Everything here comes from `eval/results/summary.json`, written by
`python -m eval.analyze` (the CHARM section: `charm_summary.json`, `python -m eval.charm`). The runs and scores behind it are in the same folder.

## How it was tested

- **Agent:** plans, searches and reasons over 2 to 4 facts with Qwen2.5-3B (4-bit), then
  writes a final answer.
- **Questions:** MuSiQue, which gives the right answer to every step, so the first wrong
  step of each run is known. Four distractor passages per question instead of 18.
- **Good runs:** every step matches its reference answer.
- **Planted errors:** a good run in which one step's answer is swapped for a wrong one of the
  same type. The agent carries on for real from there.
- **The agent's own errors:** runs that went wrong without our help.
- **Development:** 660 questions, used to design the method and set every alarm line (161
  good runs).
- **Test:** 360 other questions, generated after the method was fixed and used once: 118 good
  runs, 235 planted errors (164 made the final answer wrong), 120 of the agent's own errors.

## Catching errors

Alarm lines allow 5% false alarms. Square brackets: 95% interval.

| Method | Planted: AUROC | Planted: caught | False alarms | Own errors: AUROC | Own errors: caught |
|---|---|---|---|---|---|
| Final answer against all documents | 0.695 | 23% [18, 28] | 6% | 0.622 | 7% |
| Final answer, asked again | 0.622 | 11% [8, 16] | 6% | 0.730 | 20% |
| Every step, similarity to documents | 0.758 | 29% [24, 35] | 5% | 0.643 | 14% |
| Every step, entailment by documents | 0.910 | 37% [31, 43] | 3% | 0.730 | 7% |
| Every step, asked again | **0.992** | **95%** [92, 97] | 3% | 0.774 | 20% |
| **CascadeGuard** | 0.984 | 93% [89, 95] | 7% [3, 13] | **0.783** | **33%** [26, 42] |

- 216 of 218 alarms on planted errors came at the faulty step itself.
- Asking again at every step does slightly better on planted errors. It costs a second look
  at 100% of the steps; CascadeGuard needs it at 21% of the steps of good runs and 45% in
  runs that go wrong. Planted errors also favour asking again, because they sit in steps the
  model had answered correctly.
- On the agent's own errors CascadeGuard catches more (33% against 20%), but the two rank runs
  about equally well (AUROC 0.783 and 0.774). Part of the lead comes from its higher
  false-alarm rate, 7% against 3%.

## Which parts matter

| Change | Planted caught | Own errors caught |
|---|---|---|
| Full method | 93% | 33% |
| No second look | 47% | 18% |
| No inherited risk | 93% | 32% |
| CUSUM instead of highest risk | 93% | 38% |
| Reliance from attention instead of entailment | 93% | 32% |
| Noisy-OR instead of adding risk | 93% | 32% |
| Semantic entropy on planned steps instead of second look | 42% | 28% |

**The second look is what makes the alarm work.** Inherited risk does not change the alarm
when every step is watched, because the faulty step is seen directly. It matters when only
the last step can be judged:

| Judging only the last step | AUROC | Caught |
|---|---|---|
| Its own risk | 0.620 | 23% |
| With inherited risk | **0.878** | **62%** |

## Naming the step where it started

| | Planted | The agent's own |
|---|---|---|
| CascadeGuard | **98%** [95, 99] | 30% [23, 39] |
| Without second look | 87% | 41% |
| Highest risk against documents only | 88% | **45%** [36, 54] |
| Random step | 28% | 23% |

**On the agent's own errors this does not work well,** and a simpler rule is better. Why:

- In 42% of these runs the wrong statement *is* supported by a passage the step read, often
  about something with a similar name. Nothing looks wrong.
- In 55% of the others, the model repeats its mistake when asked again, so the second look
  clears it.
- Some "wrong" steps are only worded differently from the reference answer.

## False alarms

The promise is: at most the chosen share of good runs raises an alarm. Measured over 500
random splits of all good runs:

| Allowed | 5% | 10% | 15% | 20% | 30% |
|---|---|---|---|---|---|
| Measured | 4.8% | 10.1% | 15.2% | 20.0% | 29.6% |

## Other checks

- **Shared questions.** MuSiQue reuses sub-questions, and 277 of the 360 test questions share
  one with a development question. On the 83 that share none, results are the same: 94% of
  planted errors caught, 3% false alarms, right step named in 98%.
- **Theorem 1** held at all 3,584 steps.
- **Attention or entailment for α:** they rank the 1,527 edges similarly (Spearman 0.64).
- **Time per step** on an RTX 2050 laptop: 0.11 s for the entailment check (median), plus 3.7 s
  when a second look is needed (18 s at the 95th percentile).

## Comparison with CHARM

[CHARM](https://arxiv.org/abs/2606.04435) is the closest published system: it also watches every
step of an agent that searches and reasons. We rebuilt its detector from the paper and its public
code and ran it on the same runs, with the same rule for the alarm line.

| | Planted caught | False alarms | Own errors caught | Right step, planted | Right step, own errors |
|---|---|---|---|---|---|
| **CascadeGuard** | **93%** [89, 95] | 7% | **33%** [26, 42] | **98%** | 30% [23, 39] |
| CHARM, best of twelve readings | 61% [55, 67] | 6% | 13% [8, 21] | 63% | 35% [27, 44] |
| CHARM, as its paper describes it | 36% [30, 42] | 6% | 16% [10, 23] | 43% | **39%** [31, 48] |

- **On planted errors CascadeGuard is clearly better:** 31 points [24, 38] ahead of CHARM's best
  reading.
- **On naming the step of the agent's own errors it is not.** CHARM is a little higher there; the
  intervals overlap.
- **CHARM's own threshold (0.55) does not carry over.** With it, the best reading catches 82% but
  stops 15% of good runs, and the version as described stops 72% of them.

**How we kept it fair.** The rules were written down first ([DECISIONS.md](DECISIONS.md), D-19).
Our agent searches several times, but CHARM compares everything with the first search, so we tried
twelve readings on the development runs and gave it the best one, which even uses our stronger
entailment model. Our arithmetic matches CHARM's own classes.

**What to know before quoting these numbers.**

- CHARM's published code does not run as it is: files are missing, and it reads the "neutral"
  label of its entailment model as "entailment". We corrected the label. Uncorrected, it catches 23%.
- A planted answer was never written by the model, so its probability is tiny. This helps CHARM
  raise the alarm (without its confidence signal it catches 37%), but makes the signal peak one step
  late. We leave confidence out when it names a step, which raises it from 30% to 63%. This was
  changed after seeing the first result, in CHARM's favour.
- CHARM's paper reports 86% caught on MuSiQue with GPT-4o. That used another agent, another way of
  planting errors and thresholds tuned on the same data, so our numbers do not contradict it.
- Only detection was compared, not its four ways of repairing a run.

## Outside test: AgentHallu

693 logged runs of seven other agent systems, 443 of them with a hallucination whose first step
was marked by people. CascadeGuard was applied unchanged.

| | Right step named |
|---|---|
| CascadeGuard | 18.5% [15, 22] |
| Random text step | 17.4% [14, 21] |
| Best language model in the benchmark's own study | 41.1% |

**It does not work there.** It is no better than guessing, and its score does not tell
hallucinated runs from correct ones (AUROC 0.52). What is different:

- 56% of the marked steps contain no statement, only a tool call. We cannot score those.
- Much of the text is maths, code or planning, which an entailment model cannot judge.
- The original models are not available, so there is no second look.
- The logs do not say which steps read which.

So CascadeGuard is for agents whose steps state facts from documents, and it has to run next
to the agent.

## Limits

- One small language model, one family of questions, runs of at most five steps that state
  facts.
- A document that is itself wrong cannot be noticed.
- The false-alarm promise holds only while new runs resemble the calibration runs.
- CHARM was adapted to our agent by us, not by its author. VeriTrail, the other close system, was
  not run.

## What happened to the old claims

The first draft of the paper claimed a 34.7% reduction in missed failures on three datasets
at 12 ms per step. That was never measured and has been removed. An early version of the
method, with CUSUM and without the second look, caught 46% of planted errors on what is now
the development set. We then changed the method and tested it on new questions, as above.
