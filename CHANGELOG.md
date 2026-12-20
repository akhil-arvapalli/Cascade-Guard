# Changelog

Newest first. Reasons are in [DECISIONS.md](DECISIONS.md).

## 1.0.0 (December 2026)

The first version that runs on real models and has measured results.

### Changed
- **Related work** now covers VeriTrail (ICLR 2026), which also traces errors through a graph.
- **Comparison with CHARM**, the closest published system, on the same runs (`eval/charm.py`).
- **Theory.** Theorem 1, the NP-hardness proof, the placement guarantee and the false-alarm
  statement of the first draft were wrong or did not apply. All four are corrected, proved
  in `docs/THEORY.md` and tested.
- **Own risk** is measured sentence by sentence with an entailment model, against everything
  the step was given. Before, it compared letter patterns with the documents only.
- **Reliance** divides one budget between documents and earlier steps, so checking a
  document lowers inherited risk.
- **Second look:** suspicious steps are checked again by re-asking the model.
- **The alarm** watches the highest cascade score. Its line is set from real clean runs with
  a guarantee per run. CUSUM and semantic entropy are still available but off by default.
- **Steps are scored as they arrive**, not after the whole run is uploaded.
- **Root cause** names the first step with a clearly unsupported claim. The old demo blamed step 4 for
  an error planted at step 3.
- **Monitor placement** optimises the objective in the paper, with a guarantee that holds
  for budgets.

### Added
- A real agent, three demo scenarios, live and recorded demo, new dashboard.
- A benchmark of 1,020 questions with known origin of every error, baselines, ablations, and
  an outside test on AgentHallu.
- HTTP client and a LangChain callback that finds what each call read.
- `HOW_TO_RUN.md`, project guide, exam questions, one-click setup and start.

### Fixed
- The server crashed on real runs that broke the old Theorem 1.
- Postgres: step names clashed between runs, and steps with a tool call could not be saved.
- Semantic entropy sampled from the step's output instead of its input.
- One unreachable alarm address stopped the others.

### Removed
- The trigram "embedding" as default (kept for unit tests), the cosine function that was
  labelled as NLI, the untested counterfactual estimator and LlamaIndex wrapper, edge
  guessing, and the old evaluation. All of it is in the git tag `v0-baseline`.

## 0.1.0 (August to November 2026)

First prototype: formulas, API, dashboard and tests on placeholder models. Git tag
`v0-baseline`.
