"""Dependency wiring for the API -- the composition root.

This is the *only* place concrete adapters are chosen and assembled; the core
(`RagPipeline`, `ChatService`) depends solely on abstractions. Selection is
driven by configuration:

* ``RAG_PROVIDER=bedrock`` -> real Bedrock embedder/LLM; otherwise offline fakes.
* ``DATABASE_URL`` set       -> Postgres-backed stores (persist across restarts).
* ``DATABASE_URL`` unset     -> in-memory stores (ephemeral, no setup).

Tests override ``get_pipeline`` / ``get_chat_service`` via FastAPI's
``dependency_overrides``.
"""

from functools import lru_cache
from math import ceil
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

if TYPE_CHECKING:
    from redis import Redis

from industryiq.config import Settings, get_settings
from industryiq.core.agents import (
    Blackboard,
    Capability,
    PlanExecutor,
    Planner,
    RunLedger,
    TaskQueue,
)
from industryiq.core.agents.capabilities import (
    CrashOnceHook,
    IndustryAnalysisCapability,
    WebSearchCapability,
    no_failure,
)
from industryiq.core.agents.executor_local import LocalExecutor
from industryiq.core.agents.planner import LlmPlanner
from industryiq.core.agents.supervisor import Supervisor
from industryiq.core.agents.synthesis import Synthesizer
from industryiq.core.agents.worker import Worker
from industryiq.core.auth import AuthService, User, UserStore
from industryiq.core.auth.adapters.store_memory import InMemoryUserStore
from industryiq.core.auth.adapters.store_pg import PgUserStore
from industryiq.core.chat import (
    AlwaysRetrieveRouter,
    ChatPolicy,
    ChatService,
    ConversationStore,
    InMemoryConversationStore,
    LlmRouter,
    TurnRouter,
)
from industryiq.core.chat.adapters.orchestration import AgentTurnOrchestrator
from industryiq.core.chat.adapters.store_pg import PgConversationStore
from industryiq.core.embeddings import Embedder, FakeEmbedder
from industryiq.core.generation import FakeLLM, GenerativeLLM
from industryiq.core.grounding import (
    DeterministicGroundingGate,
    GroundingGate,
    LlmGroundingGate,
)
from industryiq.core.ingestion import IngestionService, IngestStateStore
from industryiq.core.ingestion.adapters.store_memory import InMemoryIngestStateStore
from industryiq.core.ingestion.adapters.store_pg import PgIngestStateStore
from industryiq.core.pipeline import RagPipeline
from industryiq.core.ratelimit import RateLimiter, RateLimitObserver
from industryiq.core.retrieval import (
    ContextExpander,
    FixedStrategyRouter,
    LlmQueryRewriter,
    LlmStrategyRouter,
    NeighborExpander,
    NoOpExpander,
    RetrievalService,
    Retriever,
    SearchStrategyRouter,
    SessionDocuments,
    SessionDocumentStore,
    ThresholdFilter,
)
from industryiq.core.usage import UsageRecorder
from industryiq.core.vectorstore import InMemoryVectorStore, VectorStore


def _build_ai_providers(settings: Settings) -> tuple[Embedder, GenerativeLLM]:
    """Choose the embedder + LLM from ``RAG_PROVIDER``:

    * ``bedrock``   -- real Bedrock (Titan embeddings + Claude), IAM-authed (AWS).
    * ``anthropic`` -- local CPU embeddings (fastembed) + Claude via the Anthropic
      API key. Real generation and retrieval locally, no AWS.
    * anything else -- offline fakes (the default).

    The LLM is returned as a :class:`GenerativeLLM` (generate *and* stream); the
    pipeline and rewriter use the generate half, chat uses the streaming half.
    Provider imports are deferred so each provider's heavy/optional dependencies
    load only when that provider is selected.

    Whatever is built is then wrapped in the shared rate limiter (when one is
    configured). This is the single chokepoint through which every provider call in
    the app is constructed, so metering here reaches the planner, the synthesizer,
    the router, the rewriter and the grounding judge alike -- and reaches a caller
    added tomorrow without anyone remembering to wire it.
    """
    if settings.provider == "bedrock":
        from industryiq.core.bedrock import BedrockEmbedder, BedrockLLM

        embedder: Embedder = BedrockEmbedder(
            model_id=settings.bedrock_embed_model_id, region=settings.aws_region
        )
        llm: GenerativeLLM = BedrockLLM(
            model_id=settings.bedrock_llm_model_id,
            region=settings.aws_region,
            max_tokens=settings.llm_max_tokens,
            stream_max_tokens=settings.llm_stream_max_tokens,
            usage=get_usage_recorder(),
        )
        return embedder, _metered(llm, settings)
    if settings.provider == "anthropic":
        from industryiq.core.anthropic_llm import AnthropicLLM
        from industryiq.core.local_embeddings import LocalEmbedder

        return LocalEmbedder(), _metered(
            AnthropicLLM(
                model_id=settings.anthropic_llm_model_id,
                api_key=settings.anthropic_api_key,
                max_tokens=settings.llm_max_tokens,
                stream_max_tokens=settings.llm_stream_max_tokens,
                observer=get_rate_limit_observer(),
                usage=get_usage_recorder(),
            ),
            settings,
        )
    return FakeEmbedder(), FakeLLM()


def reset_caches() -> None:
    """Clear every cached factory. For tests that change env or swap providers.

    The factories are ``lru_cache``d singletons, so a test that sets ``RAG_PROVIDER``
    or monkeypatches a provider class gets the *previous* test's object unless the
    cache is dropped first. Enumerating them here rather than in each test file is
    what stops the list going stale: a new ``@lru_cache`` factory is added in one
    place, and every test that resets picks it up automatically.
    """
    for factory in (
        get_ai_providers,
        get_redis,
        get_blackboard,
        get_task_queue,
        get_run_ledger,
        get_capability_registry,
        get_rate_limit_observer,
        get_usage_recorder,
        get_rate_limiter,
        get_planner,
        get_grounding_gate,
        get_supervisor,
        get_turn_orchestrator,
        get_auth_service,
        get_pipeline,
        get_ingestion_service,
        get_session_documents,
        get_retrieval_service,
        get_chat_service,
    ):
        factory.cache_clear()


@lru_cache(maxsize=1)
def get_ai_providers() -> tuple[Embedder, GenerativeLLM]:
    """The process's one embedder + LLM, built once.

    :func:`_build_ai_providers` is cheap in itself, but each call constructs a real
    provider client -- and an ``Anthropic()`` carries its own HTTP connection pool.
    A dozen dependency factories each building their own meant a dozen pools where
    one does. Caching here also means one rate-limit observer subject and one
    metered wrapper, rather than a fresh wrapper per factory over the same bucket.

    Kept separate from the builder so the builder stays a plain function of its
    settings; this is the only thing that decides there should be exactly one.
    Tests that swap provider classes must clear it -- see :func:`reset_caches`.
    """
    return _build_ai_providers(get_settings())


def _metered(llm: GenerativeLLM, settings: Settings) -> GenerativeLLM:
    """Wrap ``llm`` in the shared rate limiter, or return it untouched if disabled.

    The offline fake is deliberately *not* wrapped: it makes no provider call, so
    metering it would only make tests wait on a budget nothing is spending.
    """
    limiter = get_rate_limiter()
    if limiter is None:
        return llm
    from industryiq.core.ratelimit import RateLimitedLLM

    return RateLimitedLLM(llm, limiter, wait_s=settings.llm_rate_limit_wait_s)


def _build_milvus_store(settings: Settings, dim: int) -> VectorStore:
    """Build the Milvus store. The pymilvus import is deferred so it loads only
    when Milvus is actually selected."""
    from industryiq.core.milvusvectorstore import MilvusVectorStore

    return MilvusVectorStore(
        settings.milvus_uri,
        dim=dim,
        collection=settings.milvus_collection,
        token=settings.milvus_token,
        index_type=settings.milvus_index_type,
    )


def _build_vector_store(settings: Settings, dim: int) -> VectorStore:
    """Choose the vector store: Milvus, both (fan-out), persistent Postgres, or
    in-memory (default).

    **Milvus is the vector store.** ``=memory`` is the in-process store, which is what
    the offline test suite must ask for by name.

    pgvector was retired 2026-08-26. It had been the code default long after Milvus
    became the real backend, which is corrosive in a specific way: the default is what a
    fresh clone, CI, and every test that forgets to override it actually run, so the
    legacy path kept being the one under test while production ran the other one.

    **``memory`` is explicit on purpose.** It used to be reachable only by *absence* --
    leave ``DATABASE_URL`` unset and the chain fell through to it -- so a test was
    offline because of something it did not do. Under a Milvus default that same absence
    routes to the *live collection* instead: found 2026-08-26, when `test_agents_wiring`
    searched the real 1536-dim corpus with a 32-dim ``FakeEmbedder``. A test is only
    offline if something *makes* it offline, so offline is now a value you set.
    """
    if settings.vector_backend == "memory":
        return InMemoryVectorStore()
    if settings.vector_backend == "milvus":
        return _build_milvus_store(settings, dim)
    raise ValueError(
        f"unknown VECTOR_BACKEND={settings.vector_backend!r}; expected 'milvus' or 'memory'. "
        "(pgvector and the 'both' fan-out were retired 2026-08-26.)"
    )


def _build_conversation_store(settings: Settings) -> ConversationStore:
    """Choose the conversation store: persistent Postgres, or in-memory (default)."""
    if settings.database_url:
        return PgConversationStore(settings.database_url)
    return InMemoryConversationStore()


def _build_ingest_state_store(settings: Settings) -> IngestStateStore:
    """Choose the ingestion state store: persistent Postgres, or in-memory (default).

    Without Postgres the manifest does not survive a restart, so each process
    re-ingests the whole tree -- fine for local dev; the live service uses Postgres
    so the schedule's dedup is durable.
    """
    if settings.database_url:
        return PgIngestStateStore(settings.database_url)
    return InMemoryIngestStateStore()


def _build_user_store(settings: Settings) -> UserStore:
    """Choose the user store: persistent Postgres, or in-memory (default)."""
    if settings.database_url:
        return PgUserStore(settings.database_url)
    return InMemoryUserStore()


@lru_cache(maxsize=1)
def get_redis() -> "Redis | None":
    """Return the process-wide Redis client, or ``None`` when REDIS_URL is unset.

    The single seam through which Redis-backed features reach the server. Cached
    so one client (and its connection pool) is shared process-wide. ``None`` means
    "Redis not configured" -- callers degrade rather than fail, mirroring how the
    stores treat an unset ``DATABASE_URL``. The client is lazy, so building it here
    opens no socket; use :func:`industryiq.core.redis_client.ping` to check
    reachability.
    """
    settings = get_settings()
    if not settings.redis_url:
        return None
    from industryiq.core.redis_client import build_redis_client

    return build_redis_client(settings.redis_url)


@lru_cache(maxsize=1)
def get_blackboard() -> Blackboard:
    """Return the process-wide agent blackboard (shared working memory).

    Redis-backed when REDIS_URL is set -- so agents in different processes share it
    and it survives a restart, with a per-run TTL -- otherwise the in-process
    :class:`InMemoryBlackboard`. Built once, then cached.
    """
    settings = get_settings()
    redis = get_redis()
    if redis is not None:
        from industryiq.core.agents.adapters.blackboard_redis import RedisBlackboard

        return RedisBlackboard(redis, ttl_seconds=settings.agent_blackboard_ttl_seconds)
    from industryiq.core.agents.adapters.blackboard_memory import InMemoryBlackboard

    return InMemoryBlackboard()


@lru_cache(maxsize=1)
def get_task_queue() -> TaskQueue:
    """Return the process-wide agent task queue (supervisor -> workers dispatch).

    Redis Streams when REDIS_URL is set -- so workers in different processes compete
    for the same tasks with at-least-once delivery -- otherwise the in-process
    :class:`InMemoryTaskQueue`. Built once, then cached.
    """
    redis = get_redis()
    if redis is not None:
        from industryiq.core.agents.adapters.queue_redis import RedisTaskQueue

        return RedisTaskQueue(redis)
    from industryiq.core.agents.adapters.queue_memory import InMemoryTaskQueue

    return InMemoryTaskQueue()


@lru_cache(maxsize=1)
def get_run_ledger() -> RunLedger:
    """Return the process-wide agent run ledger (the per-run event timeline).

    Redis Streams when REDIS_URL is set -- so a run's timeline is visible across the
    supervisor + worker processes and survives a restart, with a per-run TTL --
    otherwise the in-process :class:`InMemoryRunLedger`. Built once, then cached.
    """
    settings = get_settings()
    redis = get_redis()
    if redis is not None:
        from industryiq.core.agents.adapters.ledger_redis import RedisRunLedger

        return RedisRunLedger(redis, ttl_seconds=settings.agent_blackboard_ttl_seconds)
    from industryiq.core.agents.adapters.ledger_memory import InMemoryRunLedger

    return InMemoryRunLedger()


@lru_cache(maxsize=1)
def get_capability_registry() -> dict[str, Capability]:
    """Return the process-wide capability registry (built once, then cached).

    Two capabilities when an Anthropic key is present:

    * ``industry_analysis`` -- the corpus RAG tool. It retrieves through the *same*
      tuned :func:`get_retrieval_service` the chat retrieve-tier uses (as a
      ``CorpusRetriever``), so tier + planner share one retrieval implementation.
    * ``web_search`` -- Anthropic's server-side web search, for current/external
      facts the reports don't cover. Registered only when ``ANTHROPIC_API_KEY`` is
      set (it calls the Anthropic API directly), so offline/fake runs stay
      single-capability. Database lookup slots in here later.
    """
    settings = get_settings()
    _embedder, llm = get_ai_providers()
    capabilities: list[Capability] = [
        IndustryAnalysisCapability(get_retrieval_service(), llm, k=settings.agent_capability_k)
    ]
    if settings.anthropic_api_key:
        capabilities.append(
            WebSearchCapability(
                model_id=settings.anthropic_llm_model_id,
                api_key=settings.anthropic_api_key,
                max_searches=settings.agent_web_search_max_uses,
                # Talks to the SDK directly, so the LLM-port decorator cannot reach
                # it -- and it is a fan-out node, so it is exactly what bursts.
                limiter=get_rate_limiter(),
                limiter_wait_s=settings.llm_rate_limit_wait_s,
            )
        )
    return {capability.name: capability for capability in capabilities}


@lru_cache(maxsize=1)
def get_rate_limit_observer() -> RateLimitObserver:
    """Return the process-wide record of the provider's reported rate limits.

    Cached because it *is* the record -- a fresh observer per caller would forget
    every sighting. Always built, even with the limiter disabled: knowing the real
    ceilings is what tells you whether to switch the limiter on, and at what value.
    """
    return RateLimitObserver()


@lru_cache(maxsize=1)
def get_usage_recorder() -> UsageRecorder:
    """Return the process-wide record of what provider calls actually spend.

    The observer's counterpart: that one records the ceiling the provider reports,
    this one records the consumption measured against it. Cached for the same reason
    -- a fresh recorder per caller would total nothing -- and likewise always built,
    because the whole point is to answer "what rate should the limiter be set to?"
    with a measurement rather than the SOP's assumed 1,000 output tokens per call.
    """
    return UsageRecorder()


@lru_cache(maxsize=1)
def get_rate_limiter() -> RateLimiter | None:
    """Return the process-wide provider rate limiter, or ``None`` when disabled.

    ``LLM_RATE_LIMIT_RPS`` = 0 (the default) means no admission control, so every
    pre-existing caller behaves exactly as before. Redis-backed when REDIS_URL is
    set -- which is the only configuration that actually works for a worker fleet,
    since an in-process bucket gives each worker its own full budget while the
    provider counts them against one. Cached, because the bucket *is* the state:
    two limiter instances are two budgets.
    """
    settings = get_settings()
    rps = settings.llm_rate_limit_rps
    if rps <= 0:
        return None
    from industryiq.core.ratelimit import InMemoryRateLimiter, RedisRateLimiter

    burst = settings.llm_rate_limit_burst or max(1, ceil(rps))
    redis = get_redis()
    if redis is not None:
        return RedisRateLimiter(redis, rate_per_s=rps, burst=burst)
    return InMemoryRateLimiter(rate_per_s=rps, burst=burst)


@lru_cache(maxsize=1)
def get_planner() -> Planner:
    """Return the process-wide LLM planner (built once, then cached).

    ``AGENT_MAX_PLAN_NODES`` bounds how wide a plan may fan out -- the width dial on
    a complex turn's cost and rate-limit pressure (P1-5).
    """
    settings = get_settings()
    _embedder, llm = get_ai_providers()
    return LlmPlanner(llm, max_nodes=settings.agent_max_plan_nodes)


@lru_cache(maxsize=1)
def get_grounding_gate() -> GroundingGate | None:
    """Return the process-wide grounding gate, from ``CHAT_GROUNDING_GATE``.

    "deterministic" (default) is network-free; "llm" adds a model faithfulness check;
    "off" disables the gate (``None`` -> pre-gate behaviour). One instance is shared by
    every answer path -- the chat retrieve tier, each agent node at the executor seam,
    and synthesis -- so a single setting governs how strict the whole system is.

    Note what "llm" costs on a planned run: the node-level check fires once per node,
    so an N-node fan-out spends N+1 extra calls. Until P1-5/P1-6 put a ceiling under
    that, "deterministic" is the honest default.
    """
    settings = get_settings()
    if settings.chat_grounding_gate == "off":
        return None
    if settings.chat_grounding_gate == "llm":
        _embedder, llm = get_ai_providers()
        return LlmGroundingGate(llm)
    return DeterministicGroundingGate()


@lru_cache(maxsize=1)
def get_supervisor() -> Supervisor:
    """Return the process-wide Option-C supervisor (built once, then cached).

    Shares the cached task queue, blackboard, and run ledger with the workers, so a
    distributed run coordinates through Redis when it is configured.
    """
    settings = get_settings()
    _embedder, llm = get_ai_providers()
    return Supervisor(
        get_task_queue(),
        get_blackboard(),
        Synthesizer(llm, grounding=get_grounding_gate()),
        ledger=get_run_ledger(),
        run_timeout_s=settings.agent_run_timeout_s,
    )


def build_worker(consumer: str) -> Worker:
    """Build one Option-C worker (NOT cached -- each process/consumer is distinct).

    ``AGENT_FAILURE_MODE=crash_once`` gives this worker the demo failure hook, so a
    "flaky worker" can be started next to healthy ones to stage a mid-run crash.
    """
    settings = get_settings()
    failure_hook = CrashOnceHook() if settings.agent_failure_mode == "crash_once" else no_failure
    return Worker(
        get_task_queue(),
        get_capability_registry(),
        get_blackboard(),
        consumer=consumer,
        ledger=get_run_ledger(),
        grounding=get_grounding_gate(),
        failure_hook=failure_hook,
        max_attempts=settings.agent_max_attempts,
        reclaim_min_idle_ms=settings.agent_reclaim_min_idle_ms,
        batch=settings.agent_worker_batch,
    )


def build_local_executor(*, inject_failure: bool = False) -> LocalExecutor:
    """Build an Option-B executor (NOT cached; the failure hook is per-request).

    ``inject_failure`` stages the "B breaks" beat -- a node crashes and, with no
    recovery, the whole run is lost.
    """
    _embedder, llm = get_ai_providers()
    failure_hook = CrashOnceHook() if inject_failure else no_failure
    return LocalExecutor(
        get_capability_registry(),
        get_blackboard(),
        Synthesizer(llm, grounding=get_grounding_gate()),
        ledger=get_run_ledger(),
        grounding=get_grounding_gate(),
        failure_hook=failure_hook,
    )


@lru_cache(maxsize=1)
def get_turn_orchestrator() -> AgentTurnOrchestrator:
    """Return the chat->agents orchestrator for complex turns (built once, cached).

    Reuses the shared planner + capability registry (whose retrieve tool is the same
    tuned :func:`get_retrieval_service` the chat tier uses) and a streaming
    synthesizer. ``CHAT_AGENT_EXECUTOR=distributed`` routes complex chat turns
    through the Supervisor + worker queue; the default runs them in-process.
    """
    settings = get_settings()
    _embedder, llm = get_ai_providers()
    executor: PlanExecutor = (
        get_supervisor()
        if settings.chat_agent_executor == "distributed"
        else build_local_executor()
    )
    return AgentTurnOrchestrator(
        rewriter=LlmQueryRewriter(llm),
        planner=get_planner(),
        registry=get_capability_registry(),
        executor=executor,
        synthesizer=Synthesizer(llm, grounding=get_grounding_gate()),
    )


@lru_cache(maxsize=1)
def get_auth_service() -> AuthService:
    """Return the process-wide auth service (built once, then cached)."""
    settings = get_settings()
    return AuthService(
        _build_user_store(settings),
        secret=settings.jwt_secret,
        algorithm=settings.jwt_algorithm,
        expiry_minutes=settings.jwt_expiry_minutes,
    )


# Reads "Authorization: Bearer <token>"; auto_error=False so a missing header
# reaches our handler as None (a 401 we control) instead of FastAPI's 403.
_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    auth: Annotated[AuthService, Depends(get_auth_service)],
) -> User:
    """Resolve the bearer token to a user, or reject the request with 401."""
    user = auth.identify(credentials.credentials) if credentials is not None else None
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


@lru_cache(maxsize=1)
def get_pipeline() -> RagPipeline:
    """Return the process-wide pipeline (built once, then cached)."""
    settings = get_settings()
    embedder, llm = get_ai_providers()
    store = _build_vector_store(settings, embedder.dim)
    retriever = Retriever(embedder, store, min_chunk_chars=settings.retrieval_min_chunk_chars)
    return RagPipeline(retriever, llm, chunk_min_chars=settings.chunk_min_chars)


@lru_cache(maxsize=1)
def get_ingestion_service() -> IngestionService:
    """Return the process-wide ingestion service (built once, then cached).

    Reuses the cached :func:`get_pipeline`, so the scheduled/admin-triggered
    ingest writes through the same embedder + vector store the live app queries
    with -- no chance of an ingest-vs-query dimension mismatch.
    """
    return IngestionService(get_pipeline(), _build_ingest_state_store(get_settings()))


@lru_cache(maxsize=1)
def get_session_documents() -> SessionDocumentStore:
    """Return the process-wide session-document index (built once, then cached).

    Shared between the chat service (which retrieves from it) and the upload route
    (which adds to it). With Redis configured (REDIS_URL set), that shared index is
    Redis-backed -- so it is visible across processes and survives a restart, with
    a sliding TTL; otherwise it is the in-process :class:`SessionDocuments`, which
    only the one process sees and which is cleared on restart.
    """
    settings = get_settings()
    embedder, _ = get_ai_providers()
    redis = get_redis()
    if redis is not None:
        from industryiq.core.retrieval.adapters.session_documents_redis import (
            RedisSessionDocumentStore,
        )

        return RedisSessionDocumentStore(
            redis, embedder, ttl_seconds=settings.session_doc_ttl_seconds
        )
    return SessionDocuments(embedder)


@lru_cache(maxsize=1)
def get_retrieval_service() -> RetrievalService:
    """Return the process-wide retrieval service (built once, then cached).

    The one tuned retrieval pipeline shared by the chat retrieve-tier (as a
    ``ContextRetriever``) and the agents' retrieve capability (as a
    ``CorpusRetriever``, via :meth:`RetrievalService.retrieve_corpus`), so the two
    never drift.
    """
    settings = get_settings()
    embedder, llm = get_ai_providers()
    vector_store = _build_vector_store(settings, embedder.dim)
    # How to search, once we've decided to. "llm" classifies strategy + filter +
    # weights per question (needs a Milvus-class store to exercise the non-default
    # paths); "fixed" reproduces today's hybrid-RRF behaviour on any store.
    strategy_router: SearchStrategyRouter = (
        LlmStrategyRouter(llm, settings.chat_kb_description)
        if settings.chat_strategy_router == "llm"
        else FixedStrategyRouter()
    )
    # Neighbour/context expansion widens hits with their adjacent chunks (over the
    # shared corpus store). Off by default -> identity NoOpExpander.
    expander: ContextExpander = (
        NeighborExpander(
            vector_store,
            radius=settings.chat_context_radius,
            max_chunks=settings.chat_context_max_chunks,
        )
        if settings.chat_context_expansion
        else NoOpExpander()
    )
    return RetrievalService(
        retriever=Retriever(
            embedder, vector_store, min_chunk_chars=settings.retrieval_min_chunk_chars
        ),
        rewriter=LlmQueryRewriter(llm),
        relevance_filter=ThresholdFilter.from_settings(
            settings.chat_relevance_threshold,
            bm25=settings.chat_bm25_threshold,
            normalized=settings.chat_normalized_threshold,
        ),
        strategy_router=strategy_router,
        expander=expander,
        session_documents=get_session_documents(),
    )


def _build_grounding_gate(settings: Settings, llm: GenerativeLLM) -> GroundingGate | None:
    """Choose the retrieve-tier grounding gate from ``CHAT_GROUNDING_GATE``.

    "deterministic" (default) is network-free; "llm" adds a model faithfulness check
    (one extra call per turn); "off" disables the gate (``None`` -> today's behaviour).
    """
    if settings.chat_grounding_gate == "off":
        return None
    if settings.chat_grounding_gate == "llm":
        return LlmGroundingGate(llm)
    return DeterministicGroundingGate()


@lru_cache(maxsize=1)
def get_chat_service() -> ChatService:
    """Return the process-wide chat service (built once, then cached)."""
    settings = get_settings()
    _embedder, llm = get_ai_providers()
    # Tell the router about web search only when the registry actually has it (it is
    # registered only with an Anthropic key), so a "what happened last week" turn is
    # escalated to the tier that can dispatch it -- and is not escalated to a tier
    # that would just run the same corpus lookup, more slowly.
    external_tool = "web_search" if "web_search" in get_capability_registry() else ""
    router: TurnRouter = (
        LlmRouter(llm, settings.chat_kb_description, external_tool)
        if settings.chat_router == "llm"
        else AlwaysRetrieveRouter()
    )
    return ChatService(
        retrieval=get_retrieval_service(),
        router=router,
        llm=llm,
        store=_build_conversation_store(settings),
        orchestrator=get_turn_orchestrator(),
        grounding=get_grounding_gate(),
        session_documents=get_session_documents(),
        policy=ChatPolicy(
            k=settings.chat_retrieval_k,
            history_limit=settings.chat_history_turns,
        ),
    )
