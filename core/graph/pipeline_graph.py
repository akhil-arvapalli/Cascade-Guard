"""The run as a graph (paper, Definition 1).

Each step of the agent is a node. An edge (i, j) means step j was given step i's output.
A step can only name steps that were added before it, so the order of adding is already
a valid order for computing Eq. 5, and a cycle cannot be built.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

StepKind = Literal["plan", "retrieve", "reason", "tool_call", "synthesize"]
VALID_KINDS: tuple[str, ...] = ("plan", "retrieve", "reason", "tool_call", "synthesize")

# Steps that state facts. A plan says what to do and a retrieval returns documents, so
# neither can be unfaithful; only these kinds get a risk score of their own.
CLAIM_KINDS: tuple[str, ...] = ("reason", "tool_call", "synthesize")


@dataclass
class Document:
    """One retrieved document in R(s_i)."""

    doc_id: str
    content: str
    title: str = ""

    @property
    def evidence(self) -> str:
        """Title and text. "The current Chief Justice is ..." means nothing without knowing
        that the page is about Pakistan."""
        return f"{self.title}. {self.content}" if self.title else self.content


@dataclass
class Step:
    """A single pipeline step s_i (paper Def. 1)."""

    id: str
    kind: StepKind
    output: str  # o_i (Eq. 2)
    retrieved_docs: list[Document] = field(default_factory=list)  # R(s_i)
    predecessors: list[str] = field(default_factory=list)  # incoming edges {(s_j, s_i)}
    tool_invocation: dict | None = None
    prompt: str | None = None  # the step's LLM input; needed only for semantic entropy
    attention_alpha: dict[str, float] | None = None  # α_ij measured from attention (Eq. 6)

    def __post_init__(self) -> None:
        if self.kind not in VALID_KINDS:
            raise ValueError(f"invalid step kind {self.kind!r}; expected one of {VALID_KINDS}")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / norm) if norm > 0 else 0.0


class PipelineGraph:
    """Steps and the data flow between them."""

    def __init__(self, pipeline_template_id: str = "adhoc") -> None:
        self.pipeline_template_id = pipeline_template_id
        self.nodes: dict[str, Step] = {}  # in the order the steps happened
        self._edges_out: dict[str, list[str]] = {}
        self._depth: dict[str, int] = {}

    def add_step(self, step: Step) -> None:
        if step.id in self.nodes:
            raise ValueError(f"duplicate step id {step.id!r}")
        step.predecessors = list(dict.fromkeys(step.predecessors))
        missing = [p for p in step.predecessors if p not in self.nodes]
        if missing:
            raise ValueError(f"step {step.id!r} reads unknown steps {missing}")
        self.nodes[step.id] = step
        self._edges_out[step.id] = []
        for pred in step.predecessors:
            self._edges_out[pred].append(step.id)
        self._depth[step.id] = 1 + max((self._depth[p] for p in step.predecessors), default=-1)

    def edges_into(self, node_id: str) -> list[str]:
        return self.nodes[node_id].predecessors

    def edges_out_of(self, node_id: str) -> list[str]:
        return self._edges_out[node_id]

    @property
    def edges(self) -> list[tuple[str, str]]:
        return [(p, n) for n, step in self.nodes.items() for p in step.predecessors]

    def topo_order(self) -> list[str]:
        """An order in which every step comes after the steps it read."""
        return list(self.nodes)

    def depth(self, node_id: str) -> int:
        """Edges on the longest path into this step (0 when it read nothing)."""
        return self._depth[node_id]
