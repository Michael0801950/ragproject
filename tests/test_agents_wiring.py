"""End-to-end wiring smoke test: deps build working orchestrator objects offline.

Uses the default offline providers (RAG_PROVIDER unset -> FakeLLM/FakeEmbedder,
REDIS_URL unset -> in-memory queue/blackboard/ledger), so it needs no network. The
FakeLLM never returns JSON, so the planner exercises its single-node fallback --
which is enough to prove the registry -> planner -> executor chain is wired.

That "offline" was, until 2026-08-23, only true of a machine with no ``.env``. Here
``.env`` sets ``RAG_PROVIDER=anthropic``, and :func:`~industryiq.config.get_settings`
reads the environment fresh on every call -- so these three tests were quietly
building a *real* ``AnthropicLLM`` and spending real tokens on every run, which is
also why they took so long. The autouse fixture below makes the docstring true by
unsetting what selects a provider, rather than trusting the absence of a file.
"""

import pytest

import industryiq.api.deps as deps


@pytest.fixture(autouse=True)
def _force_offline_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make these tests offline *by choice*, not by absence.

    Unsetting is not enough, and this fixture has now been wrong twice in the same way.
    First it claimed offline providers while ``.env`` set ``RAG_PROVIDER=anthropic``, so
    three tests named ``..._runs_offline`` made real paid API calls. Then, once Milvus
    became the default backend, unsetting ``DATABASE_URL`` stopped meaning "in-memory"
    and started meaning "the live Milvus collection" -- these tests searched the real
    1536-dim corpus with a 32-dim ``FakeEmbedder`` and failed on dimension mismatch.

    So the backend is now *pinned* rather than un-set. Absence selects whatever the
    default happens to be, and the default is production.
    """
    for name in ("RAG_PROVIDER", "REDIS_URL", "DATABASE_URL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VECTOR_BACKEND", "memory")


def _clear_caches() -> None:
    # deps owns the list, so a factory added there is reset here automatically.
    deps.reset_caches()


def _plan_for(question: str) -> object:
    registry = deps.get_capability_registry()
    catalog = {name: cap.description for name, cap in registry.items()}
    return deps.get_planner().plan("run-test", question, catalog)


def test_registry_and_planner_wire_up() -> None:
    _clear_caches()
    try:
        registry = deps.get_capability_registry()
        assert "industry_analysis" in registry
        plan = deps.get_planner().plan(
            "r", "compare AI and finance", {n: c.description for n, c in registry.items()}
        )
        assert plan.nodes  # fell back to a single node (FakeLLM output isn't JSON)
    finally:
        _clear_caches()


def test_local_executor_runs_offline() -> None:
    _clear_caches()
    try:
        result = deps.build_local_executor().run(_plan_for("AI market size"))
        assert result.completed
        assert result.answer
    finally:
        _clear_caches()


def test_distributed_executor_runs_offline() -> None:
    _clear_caches()
    try:
        plan = _plan_for("AI market size")
        worker = deps.build_worker("w1")
        result = deps.get_supervisor().run(plan, on_poll=worker.run_once)
        assert result.completed
    finally:
        _clear_caches()
