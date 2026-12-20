# Decisions

Why things are the way they are. Newest first. Numbers marked *dev* were measured on the
development questions and are not results of the paper.

### D-19: How CHARM is compared (written before any CHARM score was computed)
CHARM (arXiv 2606.04435, code commit 4060717) is the closest system. Rules for a fair test:

- **Same runs, same alarm rule.** Development and test runs are those of the main experiment.
  A run's score is the highest CHARM signal of any stage. The alarm line is the conformal
  quantile over the clean development runs, as for every other method. CHARM's own threshold,
  0.55, is reported too.
- **The label is corrected.** The published code reads position 2 of its entailment model as
  "entailment"; the model's own settings say position 1, and position 2 is "neutral". We
  follow the paper. The uncorrected version is reported separately.
- **Where paper and code leave room, CHARM gets its best reading.** Twelve readings are tried on
  the development runs: which stages are scored (all, or only those that state something);
  evidence (first search only, or the best passage found so far); confidence (token
  probabilities, or the contradiction fallback); entailment model (CHARM's, or ours). The one
  with the highest mean AUROC over planted and natural errors goes to the test. The literal
  reading is tested as well.
- **Detection only.** Its four repair strategies are not part of this comparison.
- **Nothing in CascadeGuard changes,** so the test runs can be used for one more baseline.

*Changed after the first result, in CHARM's favour:* a planted answer was never written by the
model, so its token probability is tiny and the next step looks like a jump in confidence.
CHARM's highest signal then comes one step late. The named step is therefore taken from the
signal without its confidence part. Both numbers are in `charm_summary.json`. The alarm
results keep the confidence part, as planned; they are better with it.

### D-18: Alarm on the highest cascade score, CUSUM as an option
On our first benchmark, before the second look existed, CUSUM caught 46% of planted errors
and gave 80 of 83 alarms after the faulty step *(dev)*. Runs have three to five steps that
state facts, too few for evidence to add up. The highest score reacts at once and needs half
the calibration runs, with the same guarantee. The final test showed that with the second
look CUSUM catches just as many (93%), so this choice matters less than we thought. CUSUM
stays for long runs with many small deviations, where a test shows it is better.

### D-17: That first benchmark became development data
We had looked at its results, so a changed method could not be judged on it. The method was
fixed, and 360 new questions were generated for the only test.

### D-16: Second look by re-asking
About one clean run in four had a step the entailment model objected to unfairly. Re-asking
makes different mistakes. The product of both did better than either alone *(dev: AUROC 0.99
against 0.92 and 0.98)*. Asking only above 0.2 cost 30% of the calls and lost nothing.

### D-15: No semantic entropy by default
It lowered detection of planted errors in every mixture we tried *(dev)*. A model can be
sure and wrong.

### D-14: Root cause is the first clearly unsupported step
Ranking by the share of the final step's risk named the right step in 40% of planted errors,
the first clearly unsupported step in 85% *(dev, 20 runs)*. The share is still shown, because
it answers another question: how much damage did the step do?

### D-13: Document titles are part of the evidence
"The current Chief Justice is ..." proves nothing without the title "Chief Justice of
Pakistan". Leaving titles out made correct steps look unsupported.

### D-12: Own risk counts earlier outputs as context
If only documents count, a step that repeats an earlier error is blamed too, and the origin
is lost.

### D-11: MuSiQue instead of HotpotQA
MuSiQue gives the right answer to every sub-question, so the first wrong step is known. We
keep the passages that hold the answers and four distractors instead of 18, because a 3B
model almost never finished a run correctly with all of them.

### D-10: Entailment model
`deberta-v3-large-zeroshot-v2.0`. On 150 HaluEval questions it reached AUROC 0.87, against
0.82 and 0.72 for the two others we tried. HaluEval is not used anywhere else.

### D-9: Language model
Qwen2.5-3B in 4-bit, the largest that fits a 4 GB GPU next to the entailment model. With
16-bit floats (float16) its attention overflowed to NaN, so it runs in bfloat16.

### D-8: Planted errors come from a rule, not from a model
A wrong answer is the right answer to another question of the same type. Errors written or
filtered by a model would favour detectors built on similar models.

### D-7: The budget rule for α
Weights into a step add up to at most 1. Attention does this by itself. Without it Theorem 1
is false.

### D-6: Storage in memory by default, Postgres optional
The demo must start without a database.

### D-5: Redis Streams for the optional queue
Enough for this scale and simpler than Kafka.

Decisions D-1 to D-4 and older versions are in the git tag `v0-baseline`.
