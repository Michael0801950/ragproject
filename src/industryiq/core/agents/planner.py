"""Planner: decompose a question into a :class:`Plan` over the capabilities.

The planner *is* the dispatch intelligence: it reads the request plus each
capability's prescriptive description and emits a DAG of subtasks (which capability,
what inputs, what it depends on). We let the LLM produce it as JSON and validate the
result hard -- an unparseable, unknown-capability, or cyclic plan falls back to a
single node, so a run never hard-fails on the planner. Opus 4.8 under-reaches on
decomposition, so the prompt explicitly asks it to fan out per distinct entity.

Fan-out is also what a run *costs*: every node is one more LLM call at least, more
pressure on the provider rate limit, and more text in the synthesis prompt. So the
width is budgeted -- ``max_nodes`` is stated in the prompt, and enforced on the parsed
plan because a prompt is a request, not a guarantee.

Enforcement is two-stage, and the order is the point. An over-budget plan is first
sent *back to the model* to regroup within the ceiling: merging two subtasks means
deciding which entities matter least to the question and how to fold them together,
which is a judgment about meaning, and ``inputs`` is an opaque dict only the chosen
capability understands -- so no merge rule here could do it without breaking the
:class:`Planner` contract of routing on descriptions alone. Only if that retry fails
do we trim, which drops subtasks outright and costs real coverage. The count of what
was dropped rides out on :attr:`Plan.trimmed` so the answer can say so.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from industryiq.core.agents.models import Plan, PlanNode
from industryiq.core.agents.ports import Planner
from industryiq.core.generation import LLM

# Bump when _PROMPT changes; the planner's wording drives fan-out width.
PROMPT_VERSION = "planner-v3"

# Default ceiling on plan width. Raise it high to effectively lift the cap; it is
# clamped to >= 1, because a plan with no nodes has nothing to answer from.
DEFAULT_MAX_NODES = 8

_PROMPT = """You are a planning agent. Break the user's request into subtasks, each \
dispatched to exactly one capability below. FAN OUT into parallel subtasks -- one per \
distinct entity/industry/company the request names -- because running them in parallel \
is the whole point; only add a `depends_on` edge when a subtask truly needs another's \
result first. Emit AT MOST {max_nodes} subtasks: if the request names more \
entities than that, group the least central ones into a single subtask rather \
than going over budget.

Capabilities:
{capabilities}

Return ONLY a JSON object of this exact shape (no prose, no code fence):
{{"nodes": [{{"node_id": "n1", "capability": "<one of the names above>", \
"inputs": {{...}}, "depends_on": []}}]}}
- node_id: unique per node.
- depends_on: list of node_ids that must finish before this one (usually []).
- inputs: the argument dict the chosen capability expects.

{correction}Request: {question}
JSON:"""


# Sent only on the retry, in place of the empty ``correction`` slot. It says *regroup*
# rather than *cut*, because the alternative it exists to avoid is us cutting: a model
# that drops the surplus itself has bought us nothing the trim would not have done.
_CORRECTION = (
    "Your previous plan had {emitted} subtasks, over the ceiling of {max_nodes}. Redo it "
    "within the ceiling: keep a separate subtask for whatever is most central to the "
    "request, and group the rest together into shared subtasks. Do not drop any of it."
    "\n\n"
)


class LlmPlanner(Planner):
    """Ask the LLM for a plan; validate it; fall back to a single node on any doubt."""

    def __init__(self, llm: LLM, *, max_nodes: int = DEFAULT_MAX_NODES) -> None:
        self._llm = llm
        self._max_nodes = max(1, max_nodes)

    def plan(self, run_id: str, question: str, capabilities: Mapping[str, str]) -> Plan:
        if not capabilities:
            raise ValueError("cannot plan with no capabilities")
        catalog = "\n".join(f"- {name}: {desc}" for name, desc in capabilities.items())
        nodes = _parse_nodes(self._llm.generate(self._prompt(catalog, question)), capabilities)
        if nodes is None:
            nodes = _fallback_nodes(question, capabilities)
        regrouped = len(nodes) > self._max_nodes
        if regrouped:
            nodes = self._regrouped(catalog, question, capabilities, nodes)
        kept = _trim_to_budget(nodes, self._max_nodes)
        return Plan(
            run_id=run_id,
            question=question,
            nodes=tuple(kept),
            trimmed=len(nodes) - len(kept),
            regrouped=regrouped,
        )

    def _prompt(self, catalog: str, question: str, correction: str = "") -> str:
        return _PROMPT.format(
            capabilities=catalog,
            max_nodes=self._max_nodes,
            correction=correction,
            question=question,
        )

    def _regrouped(
        self,
        catalog: str,
        question: str,
        capabilities: Mapping[str, str],
        over: list[PlanNode],
    ) -> list[PlanNode]:
        """Re-ask for an over-budget plan, grouped to fit; keep whichever is narrower.

        One retry, never a loop: a model that ignored the ceiling twice will ignore it
        a third time, and each attempt is a real call. The retry's output has to *earn*
        its place by being narrower than what we already hold -- a shorter plan drops
        fewer subtasks at the trim, even if it is still over budget. Anything else
        (unparseable, or somehow wider) leaves ``over`` standing, so a failed retry
        costs one call and never the plan in hand.
        """
        correction = _CORRECTION.format(emitted=len(over), max_nodes=self._max_nodes)
        regrouped = _parse_nodes(
            self._llm.generate(self._prompt(catalog, question, correction)), capabilities
        )
        if regrouped is None or len(regrouped) >= len(over):
            return over
        return regrouped


def _fallback_nodes(question: str, capabilities: Mapping[str, str]) -> list[PlanNode]:
    """A safe one-node plan: run the first capability on the whole question."""
    first = next(iter(capabilities))
    return [PlanNode(node_id="n1", capability=first, inputs={"question": question})]


def _parse_nodes(raw: str, capabilities: Mapping[str, str]) -> list[PlanNode] | None:
    """Parse + validate the LLM's JSON plan, or ``None`` if it is not trustworthy."""
    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None
    raw_nodes = data.get("nodes")
    if not isinstance(raw_nodes, list) or not raw_nodes:
        return None

    nodes: list[PlanNode] = []
    ids: set[str] = set()
    for item in raw_nodes:
        if not isinstance(item, dict):
            return None
        node_id = item.get("node_id")
        capability = item.get("capability")
        inputs = item.get("inputs", {})
        depends_on = item.get("depends_on", [])
        if not isinstance(node_id, str) or not node_id or node_id in ids:
            return None
        if not isinstance(capability, str) or capability not in capabilities:
            return None
        if not isinstance(inputs, dict):
            return None
        if not isinstance(depends_on, list) or not all(isinstance(dep, str) for dep in depends_on):
            return None
        ids.add(node_id)
        nodes.append(
            PlanNode(
                node_id=node_id,
                capability=capability,
                inputs=inputs,
                depends_on=tuple(depends_on),
            )
        )

    # Every dependency must name a real node, and the graph must be schedulable
    # (acyclic) -- otherwise the supervisor would deadlock waiting on it.
    if any(dep not in ids for node in nodes for dep in node.depends_on):
        return None
    if not _is_schedulable(nodes):
        return None
    return nodes


def _trim_to_budget(nodes: list[PlanNode], max_nodes: int) -> list[PlanNode]:
    """Trim an over-budget plan down to ``max_nodes`` nodes that still schedule.

    Trimming rather than rejecting keeps most of the decomposition: a 12-node plan
    under a budget of 8 still answers 8 subtasks, where rejecting it would collapse
    to the one-node fallback. What is kept is a *prefix of the schedule order*, and
    that is what makes the result dependency-closed: a kept node's dependencies all
    sort ahead of it, so they are kept too and no dangling ``depends_on`` edge can
    survive. An under-budget plan is returned untouched, in the planner's own order.
    """
    if len(nodes) <= max_nodes:
        return nodes
    return _schedule_order(nodes)[:max_nodes]


def _schedule_order(nodes: list[PlanNode]) -> list[PlanNode]:
    """Order ``nodes`` so every dependency precedes its dependents (Kahn, by layer).

    A node inside a cycle never becomes ready, so it is simply absent from the
    result -- which is what :func:`_is_schedulable` reads as "this plan has a cycle".
    """
    done: set[str] = set()
    ordered: list[PlanNode] = []
    remaining = list(nodes)
    progressed = True
    while remaining and progressed:
        progressed = False
        still: list[PlanNode] = []
        for node in remaining:
            if all(dep in done for dep in node.depends_on):
                done.add(node.node_id)
                ordered.append(node)
                progressed = True
            else:
                still.append(node)
        remaining = still
    return ordered


def _is_schedulable(nodes: list[PlanNode]) -> bool:
    """True if the DAG can be fully ordered -- i.e. it has no cycle."""
    return len(_schedule_order(nodes)) == len(nodes)


def _extract_json(text: str) -> Any:
    """Best-effort JSON extraction: whole string, fenced block, or first {...} span."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None
    return None
