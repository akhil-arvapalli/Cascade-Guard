# Notes for AI coding agents

Read [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) first. It explains every file.

## Rules that must hold

1. **No unmeasured numbers.** Every number in the README, the report and the paper comes
   from `eval/results/summary.json`. If an experiment is rerun, update the text.
2. **The proofs and the code match.** `docs/THEORY.md` and `core/` describe the same
   formulas. Change both or neither, and keep `tests/test_theory.py` passing.
3. **Condition A.** The α values going into a step sum to at most 1. Theorem 1 and the
   root-cause shares depend on it.
4. **Development and test data stay apart.** Design on the `--dev` questions only. The test
   questions have been used once; a changed method needs new ones.
5. **Expensive checks only where needed.** The second look runs only above the gate,
   semantic entropy only on the monitor set S*.
6. **One detector per run.** Its state is never shared.
7. **Settings live in `configs/`,** not in the code.
8. **Say what is real.** Every α carries the method that produced it. A stand-in is never
   labelled as the real thing.

## Before you finish

```powershell
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m black --check .
.venv\Scripts\python -m mypy
.venv\Scripts\python -m pytest -q
```

Dashboard changes: `npm run lint` and `npm run build` in `dashboard/`.

Record decisions in `DECISIONS.md` and changes in `CHANGELOG.md`.
