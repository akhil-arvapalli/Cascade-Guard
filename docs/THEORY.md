# CascadeGuard: the theory, corrected

This note replaces the theory in the original 3-page draft. Two results in that draft
were wrong (Theorem 1 and Theorem 2), one guarantee did not apply to the algorithm, and
the false-alarm statement was per step while being described as per run. Each section
gives the plain-language idea first, then the statement, then the proof.

Notation: a run is a DAG `G = (V, E)`. Step `s_j` has its own hallucination score
`H(j) ∈ [0, 1]`. An edge `(i, j)` means step `j` read step `i`'s output, and
`a_ij ∈ [0, 1]` says how strongly `j` relied on it. `depth(j)` is the number of edges on
the longest path into `j`. `Anc[j]` is `j` together with everything upstream of it.

---

## 1. Cascade score

    Hc(j) = H(j) + Σ_{(i,j)∈E} a_ij · Hc(i)                                   (Eq. 5)

**Condition A (reliance budget).** For every step `j`, `Σ_i a_ij ≤ 1`.

*Idea:* a step has one unit of attention to give out, and it cannot rely 100% on three
different inputs at once.

- The attention definition of `a_ij` (Eq. 6) satisfies this automatically: the
  predecessor spans in the context are disjoint, so the attention fractions on them sum
  to at most 1 in every row, and so does their average.
- For the entailment-based estimate we enforce it:
  `a_ij = â_ij / max(1, Σ_k â_kj)`.

## 2. Theorem 1 (depth bound), corrected

Let `M(j) = max { H(i) : i ∈ Anc[j] }`, the worst single-step score seen so far.

**Theorem 1.** Under Condition A, `Hc(j) ≤ (depth(j) + 1) · M(j)` for every step `j`,
and the bound is tight.

*Proof.* Induction on `d = depth(j)`.
If `d = 0` there are no predecessors, so `Hc(j) = H(j) ≤ M(j)`.
For `d ≥ 1`, each predecessor `i` has `depth(i) ≤ d − 1` and `Anc[i] ⊆ Anc[j]`, so by the
hypothesis `Hc(i) ≤ d · M(i) ≤ d · M(j)`. Then

    Hc(j) ≤ M(j) + Σ_i a_ij · d · M(j) ≤ M(j) + d · M(j) = (d + 1) · M(j).

Tightness: a chain with every `a = 1` and every `H = h` gives `Hc = (d + 1)h`. ∎

**Corollary 1.** If `Σ_i a_ij ≤ ρ < 1` at every step, then
`Hc(j) ≤ M(j) · (1 − ρ^(d+1)) / (1 − ρ) < M(j) / (1 − ρ)`, whatever the depth.
*(Same induction, with `1 + ρ + … + ρ^d` in place of `d + 1`.)*

**Amplification factor.** `CHAF(j) = Hc(j) / M(j)` (and 1 when `M(j) = 0`). Theorem 1
says `CHAF(j) ≤ depth(j) + 1`.

### What was wrong before

The draft defined `CHAF(j) = Hc(j) / H(j)` and claimed the same bound. Counterexample:
two steps, `H = 0.9` then `0.1`, `a = 1`. Then `Hc(2) = 1.0` and the ratio is 10, not
at most 2. The true statement about that ratio is stronger and more useful:

**Proposition 1 (single-step checks can be blind without limit).** For every `B > 0`
there is a two-step run satisfying Condition A with `Hc(2) / H(2) > B`.

*Proof.* Take `H(1) = 1`, `a_12 = 1`, `H(2) = ε` with `0 < ε < 1/B`. Then
`Hc(2) / H(2) = (ε + 1)/ε > B`. ∎

*In words:* a step that faithfully repeats an upstream lie looks perfect to a checker
that only sees that step. This is the motivation for the whole project, and it no
longer needs a false theorem to support it.

We therefore also report **inherited risk**, `Inh(j) = Hc(j) − H(j)`, and its share
`Inh(j)/Hc(j) ∈ [0, 1]`. Unlike the old ratio, it is always finite.

## 3. Monitor placement

Suppose expensive checks must be assigned to a fixed set of steps in advance, under a
budget. Which steps should get them? (The second look decides this during the run instead
and did better in our experiments; this section is for systems that need a fixed plan.)

**What a monitor sees.** Let `I(o, s)` be the total influence of step `o` on step `s`:
`I(o, o) = 1`, and `I(o, s) = Σ_{(i,s)∈E} a_is · I(o, i)`. Under Condition A,
`I(o, s) ≤ 1`. If `o` hallucinated, a monitor at `s` sees a fraction `I(o, s)` of it.

**Objective.** Over past runs `t = 1..T`, choose `S` to maximise the captured risk

    F(S) = (1/T) Σ_t Σ_o H_t(o) · max_{s ∈ S} I_t(o, s)
    subject to  Σ_{s∈S} w_s ≤ B.                                               (Eq. 13)

**Lemma 1.** `F` is non-negative, monotone and submodular, with `F(∅) = 0`.

*Proof.* For fixed `t, o`, `S ↦ max_{s∈S} c_s` with `c_s ≥ 0` is monotone. For `S ⊆ T`
and `x ∉ T`, its gain is `max(0, c_x − max_S c) ≥ max(0, c_x − max_T c)`, which is
submodularity. Non-negative sums preserve both. ∎

**Theorem 2 (hardness), corrected.** Maximising `F` under the budget is strongly
NP-hard, even for DAGs of depth 1 that satisfy Condition A.

*Proof.* Reduce from Exact Cover by 3-Sets: a universe `U` with `|U| = 3q` and triples
`C_1..C_m`; are there `q` triples covering `U`? Build one run with a step `u` for each
element, `H(u) = 1`, and a step `c_k` for each triple, `H(c_k) = 0`, with edges
`u → c_k` of weight `1/3` for `u ∈ C_k`. Condition A holds because `3 · 1/3 = 1`. Set
the cost of each `c_k` to 1, the cost of each `u` to `q + 1`, and `B = q`. No `u` is
affordable, so a feasible `S` is at most `q` triples and `F(S) = |∪ S| / 3`. Hence
`F(S) ≥ q` is achievable iff an exact cover exists. All numbers are polynomial in the
input size, so the hardness is strong. ∎

*What was wrong before:* the draft reduced from "minimum weighted vertex cut", which is
solvable in polynomial time by max-flow, so it proved nothing.

**Guarantee.** Greedy by gain/cost alone has no constant guarantee under a cost budget:
one cheap, nearly useless step can block an expensive, valuable one. We use partial
enumeration (Sviridenko, 2004): try every affordable starting set of up to 3 steps,
complete each greedily by gain/cost, and keep the best. This gives
`F(S) ≥ (1 − 1/e) · F(S*)`. It costs `O(n^5)` evaluations of `F`, which is fine because
pipelines have few steps and placement runs offline.

## 4. The alarm and its false-alarm guarantee

The detector keeps one number `S_n` per run, updated after every step, and raises the alarm
when `S_n > h`. Two choices of `S_n` are built in:

- **Peak** (default): `S_n = max_{i ≤ n} Hc(i)`, the highest cascade score so far.
- **CUSUM** (Eq. 11): `S_n = max(0, S_{n−1} + z_n − k)` with `z_n = (Hc(n) − μ_b) / σ_b`,
  where `b` is the depth of the step and `μ_b, σ_b` come from clean runs.

CUSUM collects many small deviations and suits long runs. Agent runs often have only three
to five steps that state facts, and one large deviation; there the simpler peak is enough,
and it needs half as many clean runs.

**Choosing h from clean runs.** Let `R_1..R_m` be clean runs, not used for anything else in
the detector (for CUSUM: not used to fit `μ, σ`). Let `Q_r = max_n S_n` on run `r`. For a
target rate `γ` with `⌈(m+1)(1−γ)⌉ ≤ m`, set `h` to the `⌈(m+1)(1−γ)⌉`-th smallest `Q_r`.

**Proposition 2 (per-run false-alarm control).** For any statistic `S_n` computed from the
run so far: if a new clean run is exchangeable with `R_1..R_m`, the probability that it ever
raises an alarm is at most `γ`.

*Proof.* `Q_1..Q_m, Q_new` are exchangeable, because each is the same function of its run.
So the rank of `Q_new` among the `m + 1` values is uniform, up to ties, which only help.
`Q_new > h` requires a rank above `⌈(m+1)(1−γ)⌉`, which has probability at most
`1 − ⌈(m+1)(1−γ)⌉/(m+1) ≤ γ`. ∎

This needs no Gaussian assumption and no independence between steps, and it speaks about a
whole run, which is what a user experiences.

**The textbook formula,** for reference. For CUSUM with independent `z ~ N(0,1)`
and `b = h + 1.166` (Siegmund's correction, missing from the draft),
`ARL0 ≈ (e^{2kb} − 2kb − 1) / (2k²)`. ARL0 counts *steps* between false alarms. A run of
`n` steps false-alarms with probability about `n / ARL0`: for `ARL0 = 500` and 10 steps
that is about 2%, not the 0.2% the draft stated.

### The second look

Own risk is the entailment model's verdict `U` (the unsupported part of the output). When
`U ≥ 0.2`, the language model is asked again `K = 10` times, and `D` is how little the new
answers back the output. Then `H = U · D`, otherwise `H = U`.

Every result above holds for any `H ∈ [0, 1]`, so the second look changes none of them.
Since `H ≤ U`, a low verdict can never become a high one, which is why only suspicious steps
need to be asked again.

## 5. Root cause

Own risk `H` is measured against everything a step was given, so a step that repeats an
earlier error has low `H` and high inherited risk. The origin is therefore the **first step
with a clearly unsupported claim**: the earliest step whose `H` is at least 0.9 times the
highest in the run. The tolerance is there because entailment scores pile up near 1, where
0.97 against 0.99 means nothing.

How much damage did it do? Unrolling Eq. 5 gives an exact split of every step's risk,
`Hc(j) = Σ_{o ∈ Anc[j]} H(o) · I(o, j)`, and summing over steps splits the whole run:

    Σ_j Hc(j) = Σ_o H(o) · Σ_j I(o, j).

`share(o) = H(o) · Σ_j I(o, j) / Σ_j Hc(j)` is the part of all risk that goes back to step
`o`. The shares sum to 1.

---

## Limits of these results

- The theorems are about the *scores*. They do not say the scores match the truth; only
  the experiments can show that.
- Proposition 2 fails if live traffic differs from the calibration runs (a new pipeline
  template, a new model). Recalibrate when either changes.
- `a_ij` is an estimate. Root-cause shares are only as good as it is.
