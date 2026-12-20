# Glossary

Every symbol and term, in plain words, and where it is in the code. Worked examples are in
[docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md), part 2.

## Symbols

| Symbol | Name | In plain words | Code |
|---|---|---|---|
| G = (V, E) | run graph | the steps of one run and who read whom | `PipelineGraph` |
| s_i | step | one thing the agent did | `Step` |
| o_i | output | what the step wrote | `Step.output` |
| R(s_i) | documents | texts the step was given | `Step.retrieved_docs` |
| c_i | context | its documents plus the outputs it read (Eq. 1) | built in `CascadeGuardEngine.ground` |
| U | unsupported part | share of the output that nothing in its context supports, 0 to 1 | `ground_nli` |
| D | disagreement | how little fresh answers from the model back the output, 0 to 1 | `disagreement` |
| H(s_i) | own risk | U × D for suspicious steps, U for the others | `RunSession._score` |
| α_ij | reliance | how much step j leaned on step i, 0 to 1 | `ground_nli`, or `attention_reliance` (Eq. 6) |
| H_cascade | cascade score | own risk plus the share inherited from earlier steps (Eq. 5) | `compute_h_cascade` |
| Inh | inherited risk | H_cascade minus H | `compute_inherited` |
| M(j) | worst so far | largest H among step j and everything before it | `compute_max_upstream_h` |
| CHAF | amplification factor | H_cascade divided by M (Eq. 7) | `compute_chaf` |
| I(o, s) | influence | how much of step o reaches step s, along all paths | `compute_influence` |
| depth | depth | hand-overs on the longest path into a step | `PipelineGraph.depth` |
| SE | semantic entropy (off by default) | how much the model's answers differ when asked again, 0 to 1 (Eq. 9) | `semantic_entropy` |
| K | samples | how many times we ask again | `second_look_samples` in the config |
| λ | mixing weight | weight of H_cascade against SE (Eq. 10) | `risk_combiner.lambda` |
| CHRS | combined risk | H_cascade, mixed with SE when that is switched on (Eq. 10) | `chrs` |
| S_n | alarm level | highest cascade score so far, or the CUSUM total (Eq. 11) | `RunDetector.S` |
| μ, σ, k | CUSUM settings | normal level, normal spread, allowance | `Calibration.mean`, `.std`, `.k` |
| h | alarm line | the alarm goes off when S passes it | `Calibration.h` |
| F(S), S*, B, w | placement | risk seen by monitored steps S; the best choice; the budget; cost per step (Eq. 13) | `CapturedRisk`, `optimize_placement` |

## Terms

| Term | Meaning |
|---|---|
| Hallucination | a fluent statement that nothing supports |
| Cascading hallucination | a hallucination in one step that later steps take as fact |
| RAG | retrieval-augmented generation: the model answers from documents it looked up |
| Agent | an AI system that works in several steps and can use tools |
| Condition A, the budget rule | the α values going into one step add up to at most 1 |
| Entailment, NLI | does text A prove sentence B? |
| Embedding | a list of numbers that stands for the meaning of a text |
| CUSUM | cumulative sum: a quality-control method that adds up small deviations |
| Second look | asking the model again when a claim seems unsupported |
| Conformal calibration | setting a threshold from known-good examples, with a guaranteed error rate |
| False-alarm rate | share of clean runs that raise an alarm |
| AUROC | chance that a bad run scores above a good one; 0.5 is guessing, 1 is perfect |
| Planted error | a right answer we swapped for a wrong one, to know exactly where the mistake is |
| Noisy-OR | another way to add risk: a step is right only if it and all its inputs are right |
| NP-hard | no known method finds the perfect answer quickly for large cases |
| Submodular | diminishing returns: each extra monitor helps less than the one before |

## The three theorems

| Name | Says | Checked in |
|---|---|---|
| Theorem 1 | CHAF is at most depth + 1, under Condition A | `test_theory.py::TestTheorem1` |
| Theorem 2 | choosing monitored steps perfectly is NP-hard | proof in `docs/THEORY.md`; our method is compared with brute force in `TestPlacement` |
| Proposition 2 | clean runs raise a false alarm at most as often as the target | `TestDetector`, and on real runs in `eval/analyze.py::far_curve` |
