"""Tests for the LLM planner: JSON parsing, validation, budget, and safe fallback."""

import json

from industryiq.core.agents.planner import DEFAULT_MAX_NODES, LlmPlanner
from industryiq.core.generation import FakeLLM

CAPS = {"industry_analysis": "analyse one industry from the report corpus"}


def _plan_json(*nodes: dict[str, object]) -> str:
    return json.dumps({"nodes": list(nodes)})


def test_planner_parses_a_fan_out_plan() -> None:
    raw = _plan_json(
        {"node_id": "n1", "capability": "industry_analysis", "inputs": {"industry": "AI"}},
        {"node_id": "n2", "capability": "industry_analysis", "inputs": {"industry": "finance"}},
    )
    plan = LlmPlanner(FakeLLM(raw)).plan("run1", "compare AI and finance", CAPS)
    assert plan.run_id == "run1"
    assert len(plan.nodes) == 2
    assert {node.inputs["industry"] for node in plan.nodes} == {"AI", "finance"}


def test_planner_extracts_json_from_a_code_fence() -> None:
    raw = (
        "Here is the plan:\n```json\n"
        + _plan_json({"node_id": "n1", "capability": "industry_analysis", "inputs": {}})
        + "\n```"
    )
    plan = LlmPlanner(FakeLLM(raw)).plan("r", "q", CAPS)
    assert len(plan.nodes) == 1


def test_planner_preserves_dependency_edges() -> None:
    raw = _plan_json(
        {"node_id": "n1", "capability": "industry_analysis", "inputs": {}},
        {"node_id": "n2", "capability": "industry_analysis", "inputs": {}, "depends_on": ["n1"]},
    )
    plan = LlmPlanner(FakeLLM(raw)).plan("r", "q", CAPS)
    node2 = next(node for node in plan.nodes if node.node_id == "n2")
    assert node2.depends_on == ("n1",)


def test_planner_falls_back_on_non_json() -> None:
    plan = LlmPlanner(FakeLLM("I cannot help with that.")).plan("r", "q about AI", CAPS)
    assert len(plan.nodes) == 1
    assert plan.nodes[0].capability == "industry_analysis"
    assert plan.nodes[0].inputs == {"question": "q about AI"}


def test_planner_falls_back_on_unknown_capability() -> None:
    raw = _plan_json({"node_id": "n1", "capability": "web_search", "inputs": {}})
    plan = LlmPlanner(FakeLLM(raw)).plan("r", "q", CAPS)
    assert plan.nodes[0].capability == "industry_analysis"  # rejected -> fell back


def test_planner_falls_back_on_a_cycle() -> None:
    raw = _plan_json(
        {"node_id": "n1", "capability": "industry_analysis", "inputs": {}, "depends_on": ["n2"]},
        {"node_id": "n2", "capability": "industry_analysis", "inputs": {}, "depends_on": ["n1"]},
    )
    plan = LlmPlanner(FakeLLM(raw)).plan("r", "q", CAPS)
    assert len(plan.nodes) == 1  # cyclic plan rejected -> fell back


def _node(node_id: str, **extra: object) -> dict[str, object]:
    return {"node_id": node_id, "capability": "industry_analysis", "inputs": {}, **extra}


def test_planner_states_the_node_budget_in_its_prompt() -> None:
    llm = FakeLLM(_plan_json(_node("n1")))
    LlmPlanner(llm, max_nodes=3).plan("r", "q", CAPS)
    assert llm.last_prompt is not None
    assert "AT MOST 3 subtasks" in llm.last_prompt


def test_planner_trims_an_over_budget_plan_instead_of_rejecting_it() -> None:
    raw = _plan_json(*(_node(f"n{i}") for i in range(1, 6)))
    plan = LlmPlanner(FakeLLM(raw), max_nodes=3).plan("r", "q", CAPS)
    # Trimmed, not collapsed to the one-node fallback -- 3 of 5 subtasks still run.
    assert [node.node_id for node in plan.nodes] == ["n1", "n2", "n3"]


def test_trimming_keeps_the_plan_dependency_closed() -> None:
    # n1 is emitted last but n2/n3 depend on it, so a naive head-of-list trim would
    # leave them pointing at a node that is no longer in the plan.
    raw = _plan_json(
        _node("n2", depends_on=["n1"]),
        _node("n3", depends_on=["n1"]),
        _node("n1"),
    )
    plan = LlmPlanner(FakeLLM(raw), max_nodes=2).plan("r", "q", CAPS)
    ids = plan.node_ids()
    assert len(ids) == 2
    assert "n1" in ids  # the dependency survived its dependents
    assert all(dep in ids for node in plan.nodes for dep in node.depends_on)
    assert plan.ready(set())  # still schedulable from a standing start


def test_planner_leaves_an_under_budget_plan_in_its_own_order() -> None:
    raw = _plan_json(_node("n2", depends_on=["n1"]), _node("n1"))
    plan = LlmPlanner(FakeLLM(raw), max_nodes=DEFAULT_MAX_NODES).plan("r", "q", CAPS)
    assert [node.node_id for node in plan.nodes] == ["n2", "n1"]


def test_planner_clamps_a_nonsensical_budget_to_one_node() -> None:
    raw = _plan_json(_node("n1"), _node("n2"))
    plan = LlmPlanner(FakeLLM(raw), max_nodes=0).plan("r", "q", CAPS)
    assert len(plan.nodes) == 1
