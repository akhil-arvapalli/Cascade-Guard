"""CascadeGuard engine.

`RunSession.add_step` scores one step the moment it finishes, which is what makes the
detector real-time. `CascadeGuardEngine.analyze_run` replays a finished trace through the
same code, so live and offline scores are identical.

Per step, in order:
  1. ground       how unsupported is it, and how much did it rely on each input (α)?
  2. second look  if it seems unsupported, ask the model again     -> own risk H
  3. cascade      own risk plus inherited risk                     -> H_cascade (Eq. 5)
  4. detect       is the run's risk above the alarm line?
  5. localize     on the alarm, name the step it started at

Semantic entropy on a fixed set of steps (Eq. 9, 10 and 13) is built in but off by
default: in the experiments the second look caught twice as many planted errors.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from core.detection.detector import UNCALIBRATED, Calibration, RunDetector, calibrate
from core.embeddings import EmbeddingFn
from core.graph.pipeline_graph import CLAIM_KINDS, PipelineGraph, Step
from core.localization.root_cause import RootCause, localize_root_cause
from core.placement.cache import build_placement_cache
from core.placement.greedy_optimizer import optimize_placement
from core.placement.risk_model import CapturedRisk, History, structural_prior
from core.scoring.grounding import EntailmentFn, Grounding, ground_cosine, ground_nli
from core.scoring.risk_combiner import chrs as chrs_fn
from core.scoring.second_look import GATE, disagreement, sample_many
from core.scoring.semantic_entropy import semantic_entropy

TIERS = ("cosine", "nli")


@dataclass
class Alert:
    alert_id: str
    run_id: str
    triggered_at_step: str
    s_n_value: float
    root_causes: list[RootCause] = field(default_factory=list)


@dataclass
class StepScore:
    """Everything CascadeGuard knows about one step."""

    step_id: str
    depth: int
    H: float | None  # own risk; None when there is nothing to check against
    unsupported: float | None  # before the second look
    disagreement: float | None  # None when no second look was needed or possible
    h_cascade: float  # own + inherited
    max_h: float  # worst own risk upstream, including this step
    chaf: float  # h_cascade / max_h, at most depth + 1
    alpha: dict[str, float]  # predecessor -> reliance
    alpha_method: str  # 'nli' | 'cosine' | 'attention'
    chrs: float  # what the alarm watches: h_cascade, mixed with entropy if that is on
    s_n: float
    above_limit: bool
    is_claim: bool = True
    se: float | None = None
    elapsed_ms: float = 0.0

    @property
    def own(self) -> float:
        return self.H or 0.0

    @property
    def inherited(self) -> float:
        return max(0.0, self.h_cascade - self.own)

    @property
    def fidelity(self) -> str:
        """'full' when extra model calls were spent on this step."""
        return "full" if self.se is not None or self.disagreement is not None else "cheap"


@dataclass
class AnalysisResult:
    run_id: str
    steps: dict[str, StepScore]  # in execution order
    alerts: list[Alert]  # at most one per run
    elapsed_ms: float

    @property
    def alerted(self) -> bool:
        return bool(self.alerts)

    @property
    def max_chrs(self) -> float:
        return max((s.chrs for s in self.steps.values()), default=0.0)

    @property
    def H(self) -> dict[str, float]:
        return {n: s.own for n, s in self.steps.items()}

    @property
    def alpha(self) -> dict[tuple[str, str], float]:
        return {(p, n): a for n, s in self.steps.items() for p, a in s.alpha.items()}


class RunSession:
    """Scores one pipeline run, step by step."""

    def __init__(self, engine: CascadeGuardEngine, template_id: str, run_id: str) -> None:
        self.engine = engine
        self.run_id = run_id
        self.graph = PipelineGraph(template_id)
        self.scores: dict[str, StepScore] = {}
        self.alert: Alert | None = None
        self.detector = RunDetector(engine.calibration)
        self.monitors = engine.monitor_set(template_id)

    def preview(self, step: Step) -> StepScore:
        """Score a candidate step without committing it (used for block decisions)."""
        return self._score(step, allow_entropy=False)

    def add_step(self, step: Step) -> StepScore:
        """Commit a step: score it, advance the detector, alert if needed."""
        self.graph.add_step(step)
        score = self._score(step, allow_entropy=True)
        if score.is_claim:  # steps that state no facts leave the detector untouched
            score.above_limit = self.detector.update(score.chrs, score.depth)
        self.scores[step.id] = score
        if score.above_limit and self.alert is None:
            H = {n: s.own for n, s in self.scores.items()}
            alpha = {(p, n): a for n, s in self.scores.items() for p, a in s.alpha.items()}
            self.alert = Alert(
                alert_id=str(uuid.uuid4()),
                run_id=self.run_id,
                triggered_at_step=step.id,
                s_n_value=score.s_n,
                root_causes=localize_root_cause(self.graph, alpha, H),
            )
        return score

    def result(self) -> AnalysisResult:
        return AnalysisResult(
            run_id=self.run_id,
            steps=self.scores,
            alerts=[self.alert] if self.alert else [],
            elapsed_ms=sum(s.elapsed_ms for s in self.scores.values()),
        )

    def _score(self, step: Step, allow_entropy: bool) -> StepScore:
        start = time.perf_counter()
        engine = self.engine
        missing = [p for p in step.predecessors if p not in self.scores]
        if missing:
            raise ValueError(f"step {step.id!r} reads unknown steps {missing}")
        preds = [self.graph.nodes[p] for p in step.predecessors]

        grounding = engine.ground(step, preds)
        alpha, method = grounding.alpha, grounding.method
        if step.attention_alpha is not None and engine.use_attention:
            alpha = {p.id: step.attention_alpha.get(p.id, 0.0) for p in preds}
            method = "attention"
        scale = max(1.0, sum(alpha.values()))  # Condition A
        alpha = {p: a / scale for p, a in alpha.items()}

        unsupported, doubt = grounding.H, None
        if unsupported is not None and unsupported >= engine.gate:
            doubt = engine.second_look(step)
        H = unsupported if unsupported is None or doubt is None else unsupported * doubt
        own = H or 0.0
        parents = [self.scores[p] for p in step.predecessors]
        h_cascade = own + sum(alpha[p.step_id] * p.h_cascade for p in parents)
        max_h = max([own, *(p.max_h for p in parents)])
        depth = 1 + max(p.depth for p in parents) if parents else 0

        se: float | None = None
        if allow_entropy and step.id in self.monitors and step.prompt:
            se = engine.entropy(step, self.monitors)
        chrs = h_cascade if se is None else chrs_fn(h_cascade, se, engine.lambda_)
        is_claim = step.kind in CLAIM_KINDS
        s_n = self.detector.project(chrs, depth) if is_claim else self.detector.S
        return StepScore(
            step_id=step.id,
            depth=depth,
            H=H,
            unsupported=unsupported,
            disagreement=doubt,
            h_cascade=h_cascade,
            max_h=max_h,
            chaf=h_cascade / max_h if max_h > 0 else 1.0,
            alpha=alpha,
            alpha_method=method,
            chrs=chrs,
            s_n=s_n,
            above_limit=is_claim and s_n > self.detector.cal.h,
            is_claim=is_claim,
            se=se,
            elapsed_ms=(time.perf_counter() - start) * 1000.0,
        )


class CascadeGuardEngine:
    """Holds the models, the calibration and the monitor sets. Runs share it."""

    def __init__(
        self,
        config: dict[str, Any],
        embedder: EmbeddingFn,
        entail_fn: EntailmentFn | None = None,
        generate_fn: Callable[[str], str] | None = None,
        calibration: Calibration | None = None,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.entail_fn = entail_fn
        self.generate_fn = generate_fn
        self.calibration = calibration or UNCALIBRATED

        scoring = config.get("scoring", {})
        self.tier = str(scoring.get("tier", "nli" if entail_fn else "cosine"))
        if self.tier not in TIERS:
            raise ValueError(f"unknown scoring tier {self.tier!r}; expected one of {TIERS}")
        if self.tier == "nli" and entail_fn is None:
            raise ValueError("scoring.tier='nli' needs an entailment model")
        self.use_attention = bool(scoring.get("use_attention_alpha", False))
        self.gate = float(scoring.get("second_look_gate", GATE))
        self.samples = int(scoring.get("second_look_samples", 10))
        self.lambda_ = float(config.get("risk_combiner", {}).get("lambda", 0.6))
        se_cfg = config.get("semantic_entropy", {})
        self.use_entropy = bool(se_cfg.get("enabled", False))
        self.se_k = int(se_cfg.get("K", 10))
        self.se_threshold = float(se_cfg.get("cluster_threshold", 0.5))
        self.placement_cfg = config.get("monitor_placement", {})
        self._placement_cache = build_placement_cache(
            self.placement_cfg.get("cache_backend", "in_process")
        )

    # -- scoring hooks used by RunSession ------------------------------------

    def ground(self, step: Step, preds: list[Step]) -> Grounding:
        """Check a step against its context: documents as evidence, claims as inputs."""
        if step.kind not in CLAIM_KINDS:
            return Grounding(None, {p.id: 0.0 for p in preds}, self.tier)
        docs = [d.evidence for d in step.retrieved_docs]
        for p in preds:
            if p.kind == "retrieve":  # reading a retrieval step means reading its documents
                docs += [d.evidence for d in p.retrieved_docs] or [p.output]
        docs = list(dict.fromkeys(docs))
        claims = {p.id: p.output for p in preds if p.kind in CLAIM_KINDS}
        if self.tier == "nli" and self.entail_fn is not None:
            found = ground_nli(step.output, docs, claims, self.entail_fn)
        else:
            found = ground_cosine(step.output, docs, claims, self.embedder)
        alpha = {p.id: found.alpha.get(p.id, 0.0) for p in preds}
        return Grounding(found.H, alpha, found.method)

    def second_look(self, step: Step) -> float | None:
        """Ask the same question again; None when that is not possible."""
        if self.samples < 1 or self.generate_fn is None or self.entail_fn is None:
            return None
        if not step.prompt:
            return None
        answers = sample_many(self.generate_fn, step.prompt, self.samples)
        return disagreement(step.output, answers, self.entail_fn)

    def entropy(self, step: Step, monitors: set[str]) -> float | None:
        if not self.use_entropy or self.generate_fn is None or self.entail_fn is None:
            return None
        if not step.prompt:
            return None
        return semantic_entropy(
            step.id,
            step.prompt,
            self.generate_fn,
            self.entail_fn,
            selected_steps=monitors,
            K=self.se_k,
            cluster_threshold=self.se_threshold,
        )

    # -- running ---------------------------------------------------------------

    def start_run(self, template_id: str = "adhoc", run_id: str | None = None) -> RunSession:
        return RunSession(self, template_id, run_id or str(uuid.uuid4()))

    def analyze_run(self, graph: PipelineGraph, run_id: str | None = None) -> AnalysisResult:
        """Replay a finished trace through the live path."""
        if graph.pipeline_template_id not in self._placement_cache:
            self.refresh_placement(graph.pipeline_template_id, structural_prior(graph))
        session = self.start_run(graph.pipeline_template_id, run_id)
        for step in graph.nodes.values():
            session.add_step(step)
        return session.result()

    # -- offline jobs -----------------------------------------------------------

    def calibrate(
        self, clean_results: list[AnalysisResult], target_far: float = 0.05
    ) -> Calibration:
        """Learn μ, σ and the control limit from clean runs (Proposition 2)."""
        runs = [[(s.depth, s.chrs) for s in r.steps.values() if s.is_claim] for r in clean_results]
        alarm = self.config.get("alarm", {})
        self.calibration = calibrate(
            runs, target_far, alarm.get("statistic", "peak"), float(alarm.get("cusum_k", 0.5))
        )
        return self.calibration

    def monitor_set(self, template_id: str) -> set[str]:
        """S* for this template; empty until refresh_placement has run."""
        return self._placement_cache.get(template_id) or set()

    def refresh_placement(
        self, template_id: str, history: History, costs: dict[str, float] | None = None
    ) -> set[str]:
        """Recompute S* from past runs and store it for the live path."""
        kind_costs = self.placement_cfg.get("step_kind_costs", {})
        if costs is None:
            costs = {
                nid: float(kind_costs.get(step.kind, 1.0))
                for graph, _, _ in history
                for nid, step in graph.nodes.items()
            }
        budget = float(self.placement_cfg.get("budget_B", 2.0))
        s_star = optimize_placement(costs, budget, CapturedRisk(history))
        self._placement_cache.put(template_id, s_star)
        return s_star
