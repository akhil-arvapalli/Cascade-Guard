"""The run graph: order, depth and bad input."""

import numpy as np
import pytest

from core.graph.pipeline_graph import PipelineGraph, Step, cosine_similarity


def build(edges: dict[str, list[str]]) -> PipelineGraph:
    g = PipelineGraph()
    for node, reads in edges.items():
        g.add_step(Step(id=node, kind="reason", output="", predecessors=reads))
    return g


def test_diamond():
    g = build({"a": [], "b": ["a"], "c": ["a"], "d": ["b", "c", "b"]})
    assert g.edges == [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]  # repeats dropped
    assert g.edges_into("d") == ["b", "c"] and g.edges_out_of("a") == ["b", "c"]


def test_depth_is_the_longest_path():
    g = build({"a": [], "b": ["a"], "c": ["b"], "d": ["a", "c"], "e": []})
    assert [g.depth(n) for n in "abcde"] == [0, 1, 2, 3, 0]


def test_every_step_comes_after_what_it_read():
    g = build({"z": [], "a": ["z"], "m": ["a", "z"]})
    order = g.topo_order()
    assert all(order.index(i) < order.index(j) for i, j in g.edges)


def test_bad_steps_are_rejected():
    g = build({"a": []})
    with pytest.raises(ValueError, match="duplicate"):
        g.add_step(Step(id="a", kind="reason", output=""))
    with pytest.raises(ValueError, match="unknown steps"):
        g.add_step(Step(id="b", kind="reason", output="", predecessors=["b"]))
    with pytest.raises(ValueError, match="kind"):
        Step(id="c", kind="guess", output="")


def test_cosine_similarity():
    x, y = np.array([1.0, 0.0]), np.array([0.0, 2.0])
    assert cosine_similarity(x, x) == 1.0 and cosine_similarity(x, y) == 0.0
    assert cosine_similarity(x, np.zeros(2)) == 0.0
