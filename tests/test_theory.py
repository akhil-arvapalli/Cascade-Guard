"""Every numbered claim in docs/THEORY.md, checked on random and hand-made graphs."""

import math
import random

import numpy as np
import pytest

from core.detection.detector import (
    STATISTICS,
    Calibration,
    CusumConfigError,
    RunDetector,
    arl0_approximation,
    calibrate,
    run_maximum,
    solve_control_limit,
)
from core.graph.pipeline_graph import PipelineGraph, Step
from core.localization.root_cause import localize_root_cause, risk_shares
from core.placement.greedy_optimizer import brute_force_placement, optimize_placement
from core.placement.risk_model import CapturedRisk, structural_prior
from core.scoring.cascade_score import (
    Theorem1Violation,
    assert_theorem_1,
    check_theorem_1,
    compute_chaf,
    compute_h_cascade,
    compute_influence,
    compute_inherited,
    compute_noisy_or,
    normalize_alpha,
)


def build(edges: dict[str, list[str]]) -> PipelineGraph:
    g = PipelineGraph("t")
    for node, preds in edges.items():
        g.add_step(Step(id=node, kind="reason", output=node, predecessors=preds))
    return g


def random_case(seed: int, n: int = 8):
    rng = random.Random(seed)
    g = build({f"s{i}": [f"s{j}" for j in range(i) if rng.random() < 0.4] for i in range(n)})
    H = {v: rng.random() for v in g.nodes}
    return g, H, normalize_alpha(g, {e: rng.random() for e in g.edges})


class TestCascadeScore:
    def test_eq5_by_hand(self):
        """s2 = .3 + .4*.5 = .5; s3 = .2 + .6*.5 = .5"""
        g = build({"s1": [], "s2": ["s1"], "s3": ["s2"]})
        hc = compute_h_cascade(
            g, {("s1", "s2"): 0.4, ("s2", "s3"): 0.6}, {"s1": 0.5, "s2": 0.3, "s3": 0.2}
        )
        assert hc == pytest.approx({"s1": 0.5, "s2": 0.5, "s3": 0.5})

    @pytest.mark.parametrize("seed", range(20))
    def test_noisy_or_is_a_probability_and_never_above_eq5(self, seed):
        g, H, a = random_case(seed)
        p, hc = compute_noisy_or(g, a, H), compute_h_cascade(g, a, H)
        assert all(H[n] - 1e-12 <= p[n] <= min(1.0, hc[n]) + 1e-12 for n in g.nodes)

    def test_normalize_only_touches_overspent_steps(self):
        g = build({"a": [], "b": [], "c": ["a", "b"], "d": ["c"]})
        out = normalize_alpha(g, {("a", "c"): 0.9, ("b", "c"): 0.6, ("c", "d"): 0.7})
        assert out == pytest.approx({("a", "c"): 0.6, ("b", "c"): 0.4, ("c", "d"): 0.7})


class TestTheorem1:
    @pytest.mark.parametrize("seed", range(200))
    def test_bound_holds_on_random_graphs(self, seed):
        g, H, a = random_case(seed)
        assert_theorem_1(g, compute_chaf(g, compute_h_cascade(g, a, H), H))

    def test_bound_is_tight_on_a_chain(self):
        g = build({f"s{i}": [f"s{i - 1}"] if i else [] for i in range(6)})
        H = dict.fromkeys(g.nodes, 0.4)
        chaf = compute_chaf(g, compute_h_cascade(g, dict.fromkeys(g.edges, 1.0), H), H)
        assert chaf["s5"] == pytest.approx(6.0)

    def test_old_counterexamples_now_satisfy_the_bound(self):
        """Both broke the original statement (ratios 10 vs 2, and 7 vs 3)."""
        g = build({"s1": [], "s2": ["s1"]})
        H = {"s1": 0.9, "s2": 0.1}
        hc = compute_h_cascade(g, {("s1", "s2"): 1.0}, H)
        assert hc["s2"] / H["s2"] == pytest.approx(10.0)  # Proposition 1: unbounded ratio
        assert compute_chaf(g, hc, H)["s2"] <= 2
        assert compute_inherited(hc, H)["s2"] == pytest.approx(0.9)

        g = build({"a": [], "b1": ["a"], "b2": ["a"], "b3": ["a"], "c": ["b1", "b2", "b3"]})
        H = dict.fromkeys(g.nodes, 0.5)
        a = normalize_alpha(g, dict.fromkeys(g.edges, 1.0))
        assert compute_chaf(g, compute_h_cascade(g, a, H), H)["c"] == pytest.approx(3.0)

    def test_unnormalized_weights_are_caught(self):
        g = build({"a": [], "b": [], "c": ["a", "b"]})
        H = dict.fromkeys(g.nodes, 1.0)
        chaf = compute_chaf(g, compute_h_cascade(g, dict.fromkeys(g.edges, 1.0), H), H)
        assert check_theorem_1(g, chaf).violations == ["c"]
        with pytest.raises(Theorem1Violation):
            assert_theorem_1(g, chaf)


class TestInfluenceAndRootCause:
    @pytest.mark.parametrize("seed", range(50))
    def test_decomposition_is_exact_and_influence_at_most_one(self, seed):
        g, H, a = random_case(seed)
        hc, influence = compute_h_cascade(g, a, H), compute_influence(g, a)
        for s in g.nodes:
            assert hc[s] == pytest.approx(sum(H[o] * w for o, w in influence[s].items()))
            assert max(influence[s].values()) <= 1 + 1e-12

    @pytest.mark.parametrize("seed", range(20))
    def test_shares_split_the_whole_risk(self, seed):
        g, H, a = random_case(seed)
        shares, hc = risk_shares(g, a, H), compute_h_cascade(g, a, H)
        influence = compute_influence(g, a)
        assert sum(shares.values()) == pytest.approx(1.0)
        for o in g.nodes:
            started = H[o] * sum(row.get(o, 0.0) for row in influence.values())
            assert shares[o] * sum(hc.values()) == pytest.approx(started)

    def test_names_the_origin_not_the_carriers(self):
        g = build({"s1": [], "s2": ["s1"], "s3": ["s2"], "s4": ["s3"], "s5": ["s4"]})
        H = {"s1": 0.0, "s2": 0.05, "s3": 0.9, "s4": 0.05, "s5": 0.1}
        causes = localize_root_cause(g, dict.fromkeys(g.edges, 0.9), H)
        assert causes[0].step_id == "s3" and causes[0].share > 0.7

    def test_near_ties_go_to_the_earlier_step(self):
        g = build({"a": [], "b": ["a"], "c": ["b"]})
        H = {"a": 0.2, "b": 0.97, "c": 0.99}
        assert localize_root_cause(g, dict.fromkeys(g.edges, 0.0), H)[0].step_id == "b"

    def test_no_risk_names_nobody(self):
        g = build({"a": [], "b": ["a"]})
        assert localize_root_cause(g, {("a", "b"): 1.0}, {"a": 0.0, "b": 0.0}) == []


class TestPlacement:
    @pytest.mark.parametrize("seed", range(30))
    def test_objective_is_monotone_and_submodular(self, seed):
        F = CapturedRisk([random_case(seed)[:2] + (random_case(seed)[2],)])
        rng = random.Random(seed)
        nodes = [f"s{i}" for i in range(8)]
        small = set(rng.sample(nodes, 2))
        big = small | set(rng.sample(nodes, 3))
        for x in set(nodes) - big:
            gain_small, gain_big = F(small | {x}) - F(small), F(big | {x}) - F(big)
            assert gain_small >= gain_big - 1e-12 and gain_big >= -1e-12

    def test_guarantee_holds_against_brute_force(self):
        ratios = []
        for seed in range(25):
            g, H, a = random_case(seed)
            rng = random.Random(seed + 1000)
            costs = {v: rng.uniform(0.2, 2.0) for v in g.nodes}
            F = CapturedRisk([(g, H, a)])
            chosen = optimize_placement(costs, 2.5, F)
            assert sum(costs[s] for s in chosen) <= 2.5 + 1e-9
            ratios.append(F(chosen) / brute_force_placement(costs, 2.5, F)[1])
        assert min(ratios) >= 1 - 1 / math.e

    def test_cheap_useless_step_does_not_block_the_valuable_one(self):
        """The case where plain gain/cost greedy is arbitrarily bad."""
        g = build({"cheap": [], "good": []})
        F = CapturedRisk([(g, {"cheap": 0.02, "good": 1.0}, {})])
        assert optimize_placement({"cheap": 0.01, "good": 1.0}, 1.0, F) == {"good"}

    def test_structural_prior_works_without_history(self):
        g = build({"a": [], "b": ["a"], "c": ["b"]})
        prior = CapturedRisk(structural_prior(g))
        assert optimize_placement(dict.fromkeys("abc", 1.0), 1.0, prior) == {"c"}


def clean_run(rng, n=6):
    """Risk that drifts up with depth and is correlated between steps, as in practice."""
    base = rng.normal(0, 0.05)
    return [(d, 0.2 + 0.05 * d + base + rng.normal(0, 0.05)) for d in range(n)]


class TestDetector:
    def test_peak_by_hand(self):
        det = RunDetector(Calibration(h=0.5))
        assert not det.update(0.4, 0) and det.S == 0.4
        assert det.project(0.9, 1) == 0.9 and det.S == 0.4  # no side effect
        assert det.update(0.9, 1) and det.update(0.1, 2)  # the run stays contaminated

    def test_cusum_by_hand(self):
        det = RunDetector(Calibration(h=1.0, statistic="cusum", k=0.5))
        assert not det.update(1.0, 0) and det.S == pytest.approx(0.5)
        assert not det.update(-3.0, 1) and det.S == 0.0
        assert det.update(2.0, 2) and det.S == pytest.approx(1.5)

    @pytest.mark.parametrize("statistic", STATISTICS)
    def test_false_alarms_per_run_stay_at_the_target(self, statistic):
        """Proposition 2, with correlated and drifting scores."""
        rng = np.random.default_rng(0)
        rates = []
        for trial in range(40):
            runs = [clean_run(rng) for _ in range(200)]
            cal = calibrate(runs, target_far=0.1, statistic=statistic, seed=trial)
            rates.append(np.mean([run_maximum(clean_run(rng), cal) > cal.h for _ in range(200)]))
        assert 0.06 <= np.mean(rates) <= 0.115

    @pytest.mark.parametrize("statistic", STATISTICS)
    def test_real_shift_is_detected(self, statistic):
        rng = np.random.default_rng(1)
        cal = calibrate([clean_run(rng) for _ in range(100)], 0.05, statistic)
        shifted = [[(d, v + 0.5 * (d >= 2)) for d, v in clean_run(rng)] for _ in range(100)]
        assert np.mean([run_maximum(r, cal) > cal.h for r in shifted]) > 0.9

    def test_cusum_finds_a_small_lasting_shift_that_peak_misses(self):
        """Why CUSUM is kept: long runs with many slightly bad steps."""
        rng = np.random.default_rng(4)

        def run(shift):
            return [(0, 0.2 + rng.normal(0, 0.05) + shift * (i >= 20)) for i in range(60)]

        found = {}
        for statistic in STATISTICS:
            cal = calibrate([run(0.0) for _ in range(200)], 0.05, statistic)
            found[statistic] = np.mean([run_maximum(run(0.04), cal) > cal.h for _ in range(200)])
        assert found["cusum"] > 0.9 > 0.6 > found["peak"]

    def test_too_few_clean_runs_is_an_error(self):
        rng = np.random.default_rng(2)
        for statistic, need in (("peak", 19), ("cusum", 38)):
            with pytest.raises(CusumConfigError, match=f"at least {need} clean runs"):
                calibrate([clean_run(rng) for _ in range(need - 1)], 0.05, statistic)
            calibrate([clean_run(rng) for _ in range(need)], 0.05, statistic)

    def test_siegmund_matches_simulation(self):
        k, target = 0.5, 200
        h = solve_control_limit(k, target)
        assert arl0_approximation(k, h) == pytest.approx(target, rel=1e-6)
        rng = np.random.default_rng(3)
        lengths = []
        for _ in range(400):
            s, n = 0.0, 0
            while s <= h:
                s, n = max(0.0, s + rng.normal() - k), n + 1
            lengths.append(n)
        assert np.mean(lengths) == pytest.approx(target, rel=0.15)
