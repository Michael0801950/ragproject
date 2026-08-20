"""Executor tests: Option B (local) vs Option C (supervisor + workers).

The headline is ``test_supervisor_resumes_after_a_worker_crash`` -- the demo, as a
deterministic unit test: a worker dies mid-node, a peer reclaims the task, and the
run still completes. The in-memory queue's injected clock lets us cross the reclaim
idle threshold with no sleeps.
"""

import pytest

from industryiq.core.agents.adapters.blackboard_memory import InMemoryBlackboard
from industryiq.core.agents.adapters.queue_memory import InMemoryTaskQueue
from industryiq.core.agents.capabilities import CrashOnceHook, WorkerCrash
from industryiq.core.agents.executor_local import LocalExecutor
from industryiq.core.agents.models import CapabilityResult, Plan, PlanNode
from industryiq.core.agents.supervisor import Supervisor
from industryiq.core.agents.synthesis import Synthesizer
from industryiq.core.agents.worker import DEFAULT_QUEUE, Worker
from industryiq.core.generation import FakeLLM


class _StubCapability:
    """A deterministic capability: echoes its industry, cites one source."""

    name = "industry_analysis"
    description = "stub"

    def run(self, inputs: dict[str, object]) -> CapabilityResult:
        industry = inputs.get("industry", "?")
        return CapabilityResult(
            summary=f"analysis of {industry}", sources=[{"source": f"doc-{industry}", "score": 1.0}]
        )


class _CountingCapability:
    name = "industry_analysis"
    description = "counts runs"

    def __init__(self) -> None:
        self.calls = 0

    def run(self, inputs: dict[str, object]) -> CapabilityResult:
        self.calls += 1
        return CapabilityResult(summary="done")


class _AlwaysCrash:
    def __call__(self, node_id: str) -> None:
        raise WorkerCrash(f"always crash {node_id}")


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _fanout_plan() -> Plan:
    return Plan(
        run_id="run1",
        question="compare AI and finance",
        nodes=(
            PlanNode("n1", "industry_analysis", {"industry": "AI"}),
            PlanNode("n2", "industry_analysis", {"industry": "finance"}),
        ),
    )


# --- Option B: LocalExecutor ------------------------------------------------------


def test_local_executor_completes_a_dependency_chain() -> None:
    blackboard = InMemoryBlackboard()
    registry = {"industry_analysis": _StubCapability()}
    plan = Plan(
        "r",
        "q",
        (
            PlanNode("n1", "industry_analysis", {"industry": "AI"}),
            PlanNode("n2", "industry_analysis", {"industry": "finance"}, depends_on=("n1",)),
        ),
    )
    result = LocalExecutor(registry, blackboard, Synthesizer()).run(plan)
    assert set(result.completed) == {"n1", "n2"}
    assert result.failed == ()
    assert blackboard.read("r", "n2") is not None


def test_local_executor_loses_the_whole_run_on_a_crash() -> None:
    blackboard = InMemoryBlackboard()
    registry = {"industry_analysis": _StubCapability()}
    plan = Plan("r", "q", (PlanNode("n1", "industry_analysis", {}),))
    with pytest.raises(WorkerCrash):
        LocalExecutor(registry, blackboard, Synthesizer(), failure_hook=CrashOnceHook()).run(plan)
    assert blackboard.read("r", "n1") is None  # nothing persisted -> run lost, no recovery


def test_local_executor_execute_fills_blackboard_without_synthesizing() -> None:
    blackboard = InMemoryBlackboard()
    registry = {"industry_analysis": _StubCapability()}
    results = LocalExecutor(registry, blackboard, Synthesizer()).execute(_fanout_plan())
    assert set(results) == {"n1", "n2"}  # per-node results returned
    assert blackboard.read("run1", "n1") is not None  # and persisted, but not synthesized


# --- streaming synthesis ----------------------------------------------------------


def test_synthesizer_stream_concatenates_to_the_synthesized_answer() -> None:
    plan = _fanout_plan()
    results = {
        "n1": CapabilityResult(summary="A"),
        "n2": CapabilityResult(summary="B"),
    }
    synth = Synthesizer(FakeLLM("combined answer"))
    streamed = "".join(synth.stream(plan, results))
    assert streamed == synth.synthesize(plan, results).answer == "combined answer"


# --- a trimmed plan is declared, not hidden ---------------------------------------


def _trimmed_plan() -> Plan:
    """A fan-out whose planner dropped 3 more subtasks to fit its node budget."""
    whole = _fanout_plan()
    return Plan(whole.run_id, whole.question, whole.nodes, trimmed=3)


def test_synthesize_declares_the_subtasks_the_budget_dropped() -> None:
    plan = _trimmed_plan()
    results = {"n1": CapabilityResult(summary="A"), "n2": CapabilityResult(summary="B")}
    answer = Synthesizer(FakeLLM("combined answer")).synthesize(plan, results).answer
    assert answer.startswith("combined answer")
    assert "2 of the 5 subtasks" in answer


def test_stream_declares_it_too_and_needs_no_grounding_gate_to_do_so() -> None:
    plan = _trimmed_plan()
    results = {"n1": CapabilityResult(summary="A"), "n2": CapabilityResult(summary="B")}
    # No ``grounding=`` wired: the shortfall is a fact about scope, not groundedness.
    streamed = "".join(Synthesizer(FakeLLM("combined answer")).stream(plan, results))
    assert "2 of the 5 subtasks" in streamed


def test_a_whole_plan_says_nothing_about_coverage() -> None:
    plan = _fanout_plan()  # trimmed == 0
    results = {"n1": CapabilityResult(summary="A"), "n2": CapabilityResult(summary="B")}
    synth = Synthesizer(FakeLLM("combined answer"))
    assert synth.synthesize(plan, results).answer == "combined answer"
    assert "".join(synth.stream(plan, results)) == "combined answer"


# --- Option C: Supervisor + Worker ------------------------------------------------


def test_supervisor_completes_a_fan_out() -> None:
    queue = InMemoryTaskQueue()
    blackboard = InMemoryBlackboard()
    registry = {"industry_analysis": _StubCapability()}
    worker = Worker(queue, registry, blackboard, consumer="w1")
    supervisor = Supervisor(queue, blackboard, Synthesizer(), run_timeout_s=1e9)
    result = supervisor.run(_fanout_plan(), on_poll=worker.run_once)
    assert set(result.completed) == {"n1", "n2"}
    assert "doc-AI" in {s["source"] for s in result.sources}


def test_supervisor_resumes_after_a_worker_crash() -> None:
    clock = _Clock()
    queue = InMemoryTaskQueue(clock=clock)
    blackboard = InMemoryBlackboard()
    registry = {"industry_analysis": _StubCapability()}
    # One shared hook so node n1 crashes exactly once (its first attempt, on w1).
    hook = CrashOnceHook(nodes={"n1"})

    def make(name: str) -> Worker:
        return Worker(
            queue, registry, blackboard, consumer=name, failure_hook=hook, reclaim_min_idle_ms=5000
        )

    w1, w2 = make("w1"), make("w2")
    supervisor = Supervisor(queue, blackboard, Synthesizer(), clock=clock, run_timeout_s=1e9)

    def on_poll() -> None:
        w1.run_once()  # claims n1 (crashes, left unacked) and n2 (completes)
        clock.advance(6.0)  # n1 now idle past the 5s reclaim threshold
        w2.run_once()  # reclaims n1 and finishes it

    result = supervisor.run(_fanout_plan(), on_poll=on_poll)
    assert set(result.completed) == {"n1", "n2"}  # crash survived -> run completed
    assert result.failed == ()
    assert queue.pending(DEFAULT_QUEUE) == 0  # everything acked


def test_worker_skips_an_already_completed_node() -> None:
    queue = InMemoryTaskQueue()
    blackboard = InMemoryBlackboard()
    capability = _CountingCapability()
    blackboard.write("r", "n1", CapabilityResult(summary="precomputed").as_dict())
    queue.enqueue(
        DEFAULT_QUEUE,
        {"run_id": "r", "node_id": "n1", "capability": "industry_analysis", "inputs": {}},
    )
    Worker(queue, {"industry_analysis": capability}, blackboard, consumer="w1").run_once()
    assert capability.calls == 0  # memoized: not re-run
    assert queue.pending(DEFAULT_QUEUE) == 0  # but acked (task consumed)


def test_worker_dead_letters_a_poison_task() -> None:
    clock = _Clock()
    queue = InMemoryTaskQueue(clock=clock)
    blackboard = InMemoryBlackboard()
    worker = Worker(
        queue,
        {"industry_analysis": _StubCapability()},
        blackboard,
        consumer="w1",
        failure_hook=_AlwaysCrash(),
        max_attempts=2,
        reclaim_min_idle_ms=1000,
    )
    queue.enqueue(
        DEFAULT_QUEUE,
        {"run_id": "r", "node_id": "n1", "capability": "industry_analysis", "inputs": {}},
    )
    worker.run_once()  # attempt 1: crash, unacked
    clock.advance(2.0)
    worker.run_once()  # attempt 2: reclaim, crash, unacked
    clock.advance(2.0)
    worker.run_once()  # attempt 3 > max_attempts -> dead-letter
    assert len(queue.dead(DEFAULT_QUEUE)) == 1
    assert blackboard.read("r", "n1") is None
