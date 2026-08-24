"""Benchmark the chatbot's *answer generation* with an LLM-as-judge.

Companion to the retrieval benchmark (``run_benchmark.py``). That one asks "did
RAG surface the right chunks?"; this one asks the orthogonal question: **given the
chunks it retrieved, how good is the chatbot's answer?** For each question it runs
the **real** chat pipeline -- the same :class:`ChatService` the app wires up (route
-> rewrite -> retrieve -> filter -> generate) -- then has an *independent* judge
model (default Claude Opus 4.8 -- see ``judge.py``) score the answer **against the
retrieved context only**.

Why judge against the context, not the gold answer? Because the goal is to measure
the *chatbot*, not the retriever. The judge never sees the gold answer; it only
sees what RAG actually returned. So a retrieval miss does not penalize the chatbot
-- when the context lacks the answer, correctly saying so scores full marks. The
questions are the same gold set as the retrieval benchmark, chosen so retrieval
*usually* hits (reported as ``rag_hit_rate``), keeping most cases about extraction
and grounding rather than graceful refusal.

The judge scores two decoupled axes (see ``judge.py``): ``correctness`` against the
gold answer (end-to-end quality, the signal a retrieval change moves) and
``groundedness`` against the retrieved context (faithfulness).

A fixed yardstick for comparing techniques
------------------------------------------
The chat pipeline is ports-and-adapters, so techniques are swappable. The query
rewriter is hot-swappable from the command line: ``--rewriter NAME`` picks an entry
from the ``REWRITERS`` registry (default mirrors production), and the choice is
recorded in the run's config. Adopt a new technique by registering one factory and
rerunning -- no edits to the runner. (The router and relevance filter are likewise
configurable, via ``CHAT_ROUTER`` / ``CHAT_RELEVANCE_THRESHOLD``.) Because it drives
the real ``ChatService``, even backend changes not exposed as a flag are reflected
automatically.

Tag each run with ``--label``/``--out`` and diff the JSON. Read the diff on two
axes: ``correctness`` / ``rag_hit_rate`` / ``context_sufficient_rate`` rise when a
technique feeds the chatbot better context, while
``correctness_when_context_sufficient`` (the bot's extraction skill on the cases
where the answer *was* retrieved) and ``groundedness`` are intrinsic to the chat
model and should stay flat.

Conversations are kept in memory (never written to your database) and each question
runs single-turn, so this measures one-shot answering. Costs real tokens: one chat
turn plus one judge completion per question.

Provider
--------
The chat LLM + embedder follow ``RAG_PROVIDER`` (``anthropic`` or ``bedrock``),
exactly like the retrieval benchmark -- the embedder must match the one that
populated the store. The judge always calls the Anthropic API directly and needs
``ANTHROPIC_API_KEY`` regardless of provider (that is the "other" API).

Backend
-------
``--backend pgvector`` (default) or ``--backend milvus`` picks the live vector store
the chatbot retrieves from -- the same choice the retrieval benchmark exposes. Both
hold the same corpus (see scripts/migrate_pg_to_milvus.py), so holding the chat model
and judge fixed and swapping only ``--backend`` isolates the retrieval engine's effect
on the final answer.

Usage
-----
    python benchmarks/run_chat_benchmark.py
    python benchmarks/run_chat_benchmark.py --limit 5
    python benchmarks/run_chat_benchmark.py --backend milvus --label milvus --out milvus.json
    python benchmarks/run_chat_benchmark.py --rewriter noop --label baseline --out baseline.json
    python benchmarks/run_chat_benchmark.py --rewriter llm  --label rewrite  --out rewrite.json
"""

import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import judge as judge_lib
import metrics
import textmatch

from industryiq.config import Settings, get_settings
from industryiq.core.chat import (
    AlwaysRetrieveRouter,
    ChatPolicy,
    ChatService,
    InMemoryConversationStore,
    LlmRouter,
    TurnRouter,
)
from industryiq.core.embeddings import Embedder
from industryiq.core.generation import GenerativeLLM
from industryiq.core.pgvectorstore import PgVectorStore
from industryiq.core.ratelimit import RateLimitObserver
from industryiq.core.retrieval import (
    ContextExpander,
    FixedStrategyRouter,
    LlmQueryRewriter,
    LlmStrategyRouter,
    NeighborExpander,
    NoOpExpander,
    NoOpQueryRewriter,
    QueryRewriter,
    Reranker,
    RetrievalService,
    Retriever,
    SearchStrategyRouter,
    ThresholdFilter,
)
from industryiq.core.usage import UsageRecorder
from industryiq.core.vectorstore import Hit, VectorStore

HERE = Path(__file__).resolve().parent
DEFAULT_QUERIES = HERE / "queries.json"


# --------------------------------------------------------------------------- #
# Hot-swappable query rewriters (the "technique" axis)
# --------------------------------------------------------------------------- #
# ChatService depends on a QueryRewriter port, so swapping rewriting techniques is
# a composition choice. Register each technique here as name -> factory(llm); pick
# one with ``--rewriter`` and it is recorded in the run's config for diffing. The
# default (``llm``) mirrors production (``deps`` wires ``LlmQueryRewriter``). Add a
# technique by implementing a ``QueryRewriter`` adapter in the backend and adding
# one line here -- nothing else in the benchmark changes.
#
# The router and relevance filter are already swappable via ``CHAT_ROUTER`` and
# ``CHAT_RELEVANCE_THRESHOLD`` (``build_chat_service`` reads them from settings);
# follow this same registry pattern if you want non-settings variants of those.
#
# Note: ``LlmQueryRewriter`` only condenses *follow-ups* -- on the single-turn
# questions here it returns the question unchanged, so ``llm`` and ``noop`` score
# identically. To see a rewriter move the metrics in this benchmark, it must rewrite
# standalone queries (e.g. expansion / HyDE), which a new technique typically does.
REWRITERS: dict[str, Callable[[GenerativeLLM], QueryRewriter]] = {
    "llm": LlmQueryRewriter,  # production: condense follow-ups with the LLM
    "noop": lambda _llm: NoOpQueryRewriter(),  # baseline: pass the question through
}


# --------------------------------------------------------------------------- #
# Provider wiring (isolated composition root, mirrors api/deps.py)
# --------------------------------------------------------------------------- #
def build_providers(
    settings: Settings,
    usage: UsageRecorder | None = None,
    observer: RateLimitObserver | None = None,
) -> tuple[Embedder, GenerativeLLM]:
    """The embedder + chat LLM for ``settings.provider`` -- the same real providers
    the app wires up (mirrors ``api/deps._build_ai_providers``), minus the offline
    ``fake`` option: this benchmark queries the live pgvector store and calls a real
    chat model, so the embedder must match the table and the LLM must really answer.

    Pass a ``usage`` recorder to make the run self-costing, and an ``observer`` to
    capture the provider's reported rate limits. The app wires both from ``deps``; a
    benchmark builds its own providers and so would otherwise report neither. That is
    exactly how a paid run's price ended up being reconstructed by hand -- and how the
    2026-08-23 baseline made 105 real calls without once reading the
    ``anthropic-ratelimit-*`` headers, which is the only place the org's real ceilings
    appear. A sustained benchmark run is the *best* opportunity to see them, since it is
    the one thing that reliably calls the provider. Both are optional so the older chat
    benchmark is unaffected; Bedrock takes neither (AWS reports quota its own way).
    """
    if settings.provider == "bedrock":
        from industryiq.core.bedrock import BedrockEmbedder, BedrockLLM

        return (
            BedrockEmbedder(model_id=settings.bedrock_embed_model_id, region=settings.aws_region),
            BedrockLLM(
                model_id=settings.bedrock_llm_model_id,
                region=settings.aws_region,
                usage=usage,
            ),
        )
    if settings.provider == "anthropic":
        from industryiq.core.anthropic_llm import AnthropicLLM
        from industryiq.core.local_embeddings import LocalEmbedder

        return LocalEmbedder(), AnthropicLLM(
            model_id=settings.anthropic_llm_model_id,
            api_key=settings.anthropic_api_key,
            usage=usage,
            observer=observer,
        )
    raise SystemExit(
        f"provider {settings.provider!r} has no real chat LLM/embedder; this benchmark "
        "calls a real model and queries live pgvector. Set RAG_PROVIDER=anthropic (or bedrock)."
    )


def build_reranker(kind: str, model: str | None) -> Reranker | None:
    """The Stage-2 reranker for ``--rerank``: ``None`` (off) or a local cross-encoder
    that re-sorts the shared-corpus pool by *reading* each chunk's text.

    The content-reading peer of the LLM strategy router (post-retrieval vs. the
    router's pre-retrieval guess); CPU/local, 0 API calls. ``--rerank off`` returns
    ``None`` so the chat pipeline is exactly the un-reranked path."""
    if kind != "cross-encoder":
        return None
    from industryiq.core.retrieval import CrossEncoderReranker

    return CrossEncoderReranker(model) if model else CrossEncoderReranker()


def build_store(settings: Settings, backend: str, dim: int) -> VectorStore:
    """The live store the chatbot retrieves from, selected by ``backend``.

    Mirrors ``run_benchmark.build_store``: ``pgvector`` and ``milvus`` hold the same
    corpus (see scripts/migrate_pg_to_milvus.py), so pointing the same chat questions
    at each measures the engine, not a data difference. The Milvus import is deferred
    so pgvector-only runs don't need pymilvus.
    """
    if backend == "milvus":
        from industryiq.core.milvusvectorstore import MilvusVectorStore

        return MilvusVectorStore(
            settings.milvus_uri,
            dim=dim,
            collection=settings.milvus_collection,
            token=settings.milvus_token,
            index_type=settings.milvus_index_type,
        )
    if not settings.database_url:
        raise SystemExit("DATABASE_URL is not set (the live Postgres store to retrieve from).")
    return PgVectorStore(settings.database_url, dim=dim)


def build_chat_service(
    settings: Settings,
    embedder: Embedder,
    llm: GenerativeLLM,
    k: int,
    rewriter: QueryRewriter,
    backend: str,
    min_chunk_chars: int,
    strategy_router_kind: str,
    context_expansion: bool,
    reranker: Reranker | None = None,
    rerank_pool: int = 30,
) -> ChatService:
    """The real ``ChatService`` the app serves (mirrors ``deps.get_chat_service``),
    against the live store selected by ``backend`` (pgvector or milvus) -- so
    router/rewriter/filter changes you make to the backend show up here. ``rewriter``
    is the hot-swappable technique under test (see ``REWRITERS``); the only other swap
    is an in-memory conversation store, so benchmark turns are never written to your
    database.

    ``strategy_router_kind`` is the search-strategy routing axis under test: ``"fixed"``
    (today's single hybrid-RRF path, i.e. routing OFF) or ``"llm"`` (classify strategy +
    metadata filter per question, i.e. routing ON). ``context_expansion`` toggles
    neighbour stitching. Both need a strategy-capable store (Milvus) to do anything
    beyond the default; against pgvector a routed non-default plan would raise.

    ``min_chunk_chars`` matches the app's query-time filter (``deps`` passes
    ``RETRIEVAL_MIN_CHUNK_CHARS``): sub-threshold chunks (bare headings / fragments)
    are dropped from the retrieved context, so the judged answer is grounded in what
    the app would actually serve.
    """
    router: TurnRouter = (
        LlmRouter(llm, settings.chat_kb_description)
        if settings.chat_router == "llm"
        else AlwaysRetrieveRouter()
    )
    store = build_store(settings, backend, embedder.dim)
    strategy_router: SearchStrategyRouter = (
        LlmStrategyRouter(llm, settings.chat_kb_description)
        if strategy_router_kind == "llm"
        else FixedStrategyRouter()
    )
    expander: ContextExpander = (
        NeighborExpander(
            store,
            radius=settings.chat_context_radius,
            max_chunks=settings.chat_context_max_chunks,
        )
        if context_expansion
        else NoOpExpander()
    )
    retrieval = RetrievalService(
        retriever=Retriever(embedder, store, min_chunk_chars=min_chunk_chars),
        rewriter=rewriter,
        relevance_filter=ThresholdFilter.from_settings(
            settings.chat_relevance_threshold,
            bm25=settings.chat_bm25_threshold,
            normalized=settings.chat_normalized_threshold,
        ),
        strategy_router=strategy_router,
        reranker=reranker,
        rerank_pool=rerank_pool,
        expander=expander,
    )
    return ChatService(
        retrieval=retrieval,
        router=router,
        llm=llm,
        store=InMemoryConversationStore(),
        policy=ChatPolicy(k=k, history_limit=settings.chat_history_turns),
    )


def chat_model_id(settings: Settings) -> str:
    """The chat model string in play, for the run's recorded config."""
    return (
        settings.bedrock_llm_model_id
        if settings.provider == "bedrock"
        else settings.anthropic_llm_model_id
    )


def count_chunks(dsn: str, table: str = "chunks") -> int | None:
    """Corpus size in the live store, recorded as experiment setup. Best-effort:
    returns None if the count fails (the run is unaffected)."""
    import psycopg

    try:
        with psycopg.connect(dsn) as conn, conn.cursor() as cur:
            # table is a fixed constant, not user input -- mirrors PgVectorStore.
            cur.execute(f"SELECT count(*) FROM {table}")
            row = cur.fetchone()
            return int(row[0]) if row else None
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    """Per-query results: the chat answer's verdict (or an error), plus per-step
    timings. ``rag_hit`` records whether a gold needle actually landed in the
    retrieved context -- the premise check, kept separate from the judge's score."""

    id: str
    rag_hit: bool
    verdict: judge_lib.JudgeVerdict | None
    error: str | None
    retrieve_ms: float
    generate_ms: float
    judge_ms: float


def answer_question(
    service: ChatService, title: str, question: str
) -> tuple[list[Hit], str, float, float]:
    """Run one single-turn chat through the real pipeline. Returns the answer, the
    context it was grounded in (the filtered hits the judge will see), and the
    retrieve/generate step timings the service measured.
    """
    conversation = service.start(title)
    result = service.reply(conversation.id, question)
    timings = result.timings_ms
    return result.hits, result.answer, timings.get("retrieve", 0.0), timings.get("generate", 0.0)


def is_rag_hit(hits: list[Hit], needles: list[str]) -> bool:
    """True if any retrieved chunk's text contains any gold needle -- i.e. retrieval
    actually surfaced the answer for this query.

    Matching is whitespace/punctuation-insensitive (benchmarks/textmatch.py), the
    same as the retrieval benchmark's gold resolution, so a needle authored against
    the old pypdf parse still counts a hit against the reflowed Docling/OCR text.
    """
    return any(textmatch.contains_any(hit.metadata.get("text", ""), needles) for hit in hits)


def _record_from_row(row: dict[str, Any]) -> Record:
    """Rebuild a :class:`Record` from a previously-persisted display row, so a
    ``--resume`` run can fold prior queries back into the final summary without
    re-answering (or re-paying for) them. The row carries every field a Record
    needs -- including ``retrieve_ms`` -- and its verdict fields when it scored."""
    verdict: judge_lib.JudgeVerdict | None = None
    if row.get("error") is None and "correctness" in row:
        verdict = judge_lib.JudgeVerdict(
            context_sufficient=row["context_sufficient"],
            correctness=row["correctness"],
            groundedness=row["groundedness"],
            citation=row["citation"],
            rationale=row.get("rationale", ""),
        )
    return Record(
        id=row["id"],
        rag_hit=bool(row.get("rag_hit", False)),
        verdict=verdict,
        error=row.get("error"),
        retrieve_ms=float(row.get("retrieve_ms", 0.0)),
        generate_ms=float(row.get("generate_ms", 0.0)),
        judge_ms=float(row.get("judge_ms", 0.0)),
    )


def evaluate(
    service: ChatService,
    judge: judge_lib.JudgeLLM,
    queries: list[dict[str, Any]],
    *,
    prior_rows: dict[str, dict[str, Any]] | None = None,
    checkpoint: Callable[[list[Record], list[dict[str, Any]]], None] | None = None,
) -> tuple[list[Record], list[dict[str, Any]]]:
    """Answer and judge each query, returning raw records plus per-query display rows.

    Both the (paid) chat answer *and* the judge call are wrapped so any single-query
    failure -- a refusal, a transport error, an out-of-credits 400 -- records an error
    and continues, instead of aborting a long, expensive run on one bad query.

    ``prior_rows`` (id -> row) are queries already completed by an earlier run: they
    are skipped here and folded straight into the result, so ``--resume`` never
    re-answers them. ``checkpoint`` is called after every query with the results so
    far, so a hard crash still leaves the completed queries persisted on disk.
    """
    prior_rows = prior_rows or {}
    # Seed with the carried-forward work so the summary covers all queries, not just
    # the ones this run answered.
    rows: list[dict[str, Any]] = list(prior_rows.values())
    records: list[Record] = [_record_from_row(r) for r in rows]
    for q in queries:
        if q["id"] in prior_rows:
            continue
        # Stage 1: the real chat pipeline (retrieve -> rerank -> generate). Guard it so
        # a chat-side failure costs one query, not the whole run.
        error: str | None = None
        hits: list[Hit] = []
        answer = ""
        retrieve_ms = generate_ms = 0.0
        try:
            hits, answer, retrieve_ms, generate_ms = answer_question(service, q["id"], q["query"])
        except Exception as exc:  # noqa: BLE001 -- record and keep the paid run going
            error = f"chat: {type(exc).__name__}: {exc}"
        rag_hit = is_rag_hit(hits, q["gold_needles"])
        # The gold needles are the verbatim answer facts -- use them as the
        # reference the judge grades correctness against.
        reference = " / ".join(q["gold_needles"])

        # Stage 2: the judge. Skipped when the chat step already failed (no answer to
        # grade), otherwise guarded the same way.
        verdict: judge_lib.JudgeVerdict | None = None
        judge_ms = 0.0
        if error is None:
            judge_start = time.perf_counter()
            try:
                verdict = judge.score(q["query"], reference, hits, answer)
            except Exception as exc:  # noqa: BLE001 -- record and keep the paid run going
                error = f"judge: {type(exc).__name__}: {exc}"
            judge_ms = (time.perf_counter() - judge_start) * 1000

        records.append(Record(q["id"], rag_hit, verdict, error, retrieve_ms, generate_ms, judge_ms))
        row: dict[str, Any] = {
            "id": q["id"],
            "rag_hit": rag_hit,
            "retrieve_ms": round(retrieve_ms, 2),
            "generate_ms": round(generate_ms, 2),
            "judge_ms": round(judge_ms, 2),
        }
        if verdict is not None:
            row.update(
                {
                    "correctness": verdict.correctness,
                    "groundedness": verdict.groundedness,
                    "citation": verdict.citation,
                    "context_sufficient": verdict.context_sufficient,
                    "rationale": verdict.rationale,
                }
            )
        else:
            row["error"] = error
        rows.append(row)
        if checkpoint is not None:
            checkpoint(records, rows)
    return records, rows


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _round_stats(stats: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 2) for key, value in stats.items()}


def chat_summary(records: list[Record]) -> dict[str, Any]:
    scored = [r for r in records if r.verdict is not None]
    verdicts = [r.verdict for r in scored if r.verdict is not None]
    summary: dict[str, Any] = {
        "queries": len(records),
        "scored": len(scored),
        "errors": sum(1 for r in records if r.error),
        "rag_hit_rate": round(_mean([1.0 if r.rag_hit else 0.0 for r in records]), 3),
    }
    if verdicts:
        # End-to-end quality (vs the gold answer) -- the axis a retrieval change moves.
        summary["correctness"] = round(_mean([v.correctness for v in verdicts]), 3)
        summary["correctness_pass_rate@4"] = round(
            _mean([1.0 if v.correctness >= 4 else 0.0 for v in verdicts]), 3
        )
        # Faithfulness (vs retrieved context) and citation -- intrinsic chat-model traits.
        summary["groundedness"] = round(_mean([v.groundedness for v in verdicts]), 3)
        summary["citation"] = round(_mean([v.citation for v in verdicts]), 3)
        summary["context_sufficient_rate"] = round(
            _mean([1.0 if v.context_sufficient else 0.0 for v in verdicts]), 3
        )
        # The chatbot's intrinsic extraction skill: correctness on the cases where the
        # answer *was* retrieved, so retrieval noise is factored out. Should stay ~flat
        # across retrieval changes -- if it moves, the chat model/judge changed, not RAG.
        sufficient = [v.correctness for v in verdicts if v.context_sufficient]
        summary["correctness_when_context_sufficient"] = (
            round(_mean(sufficient), 3) if sufficient else None
        )
    summary["retrieve_ms"] = _round_stats(metrics.summarize([r.retrieve_ms for r in records]))
    summary["generate_ms"] = _round_stats(metrics.summarize([r.generate_ms for r in records]))
    summary["judge_ms"] = _round_stats(metrics.summarize([r.judge_ms for r in scored]))
    return summary


def print_section(title: str, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")
    for row in rows:
        print("  " + json.dumps(row, ensure_ascii=False))
    print("  " + "-" * 68)
    print("  SUMMARY: " + json.dumps(summary, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--rewriter",
        choices=sorted(REWRITERS),
        default="llm",
        help="Which query-rewriting technique to wire into the chat pipeline (the thing under "
        "test). Default 'llm' mirrors production. Register new techniques in REWRITERS.",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Free-text tag recorded in the output config, to name a run when comparing "
        "(e.g. 'baseline', 'hyde').",
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument(
        "--backend",
        choices=["pgvector", "milvus"],
        default="pgvector",
        help="Which live vector store the chatbot retrieves from (default: pgvector).",
    )
    parser.add_argument(
        "--strategy-router",
        choices=["fixed", "llm"],
        default=None,
        help="Search-strategy routing (the axis under test): 'fixed' = today's single "
        "hybrid-RRF path (routing OFF), 'llm' = classify strategy+filter per question "
        "(routing ON). Needs --backend milvus to exercise non-default plans. "
        "Default: CHAT_STRATEGY_ROUTER.",
    )
    parser.add_argument(
        "--context-expansion",
        choices=["on", "off"],
        default=None,
        help="Neighbour/context expansion on or off (default: CHAT_CONTEXT_EXPANSION). "
        "Hold this constant across an on-vs-off routing comparison to isolate routing.",
    )
    parser.add_argument(
        "--rerank",
        choices=["off", "cross-encoder"],
        default="off",
        help="Stage-2 reranking of the shared-corpus pool: 'off' or 'cross-encoder' (a local "
        "cross-encoder reads each candidate's text and re-sorts to top-k). The content-reading "
        "peer of --strategy-router llm; run with --strategy-router fixed to A/B them head-to-head. "
        "Use --backend milvus for a hybrid Stage-1 pool.",
    )
    parser.add_argument(
        "--rerank-pool",
        type=int,
        default=30,
        help="Stage-1 shared-corpus pool size the reranker re-sorts to top-k (default: 30). "
        "Only used with --rerank cross-encoder.",
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        help="Cross-encoder model for --rerank cross-encoder (default: a small MS-MARCO MiniLM).",
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "bedrock"],
        default=None,
        help="Override RAG_PROVIDER for this run (must match the table's embedder).",
    )
    parser.add_argument(
        "--chat-model",
        default=None,
        help="Override the chatbot's LLM model id (the model under test).",
    )
    parser.add_argument(
        "--judge-model",
        default=judge_lib.DEFAULT_JUDGE_MODEL,
        help="Judge model id (should differ from the chat model). Always via the Anthropic API.",
    )
    parser.add_argument(
        "--k", type=int, default=None, help="Top-k to retrieve (default: CHAT_RETRIEVAL_K)."
    )
    parser.add_argument(
        "--min-chunk-chars",
        type=int,
        default=None,
        help="Drop retrieved chunks shorter than this many chars from the context, matching the "
        "app's query-time filter (default: RETRIEVAL_MIN_CHUNK_CHARS). Pass 0 to disable.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N queries.")
    parser.add_argument(
        "--out", type=Path, default=None, help="Write full results as JSON to this path."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip queries already present in --out (from an interrupted run) and continue with "
        "the rest, folding the prior results into the final summary. Needs --out. Results are "
        "checkpointed to --out after every query, so a crash never loses completed (paid) work.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    # Windows consoles default to cp1252; judge rationales can contain non-ASCII
    # (e.g. U+2248 "almost equal"). Force UTF-8 so printing rows never crashes a
    # paid run on the way out.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    args = parse_args(argv)
    settings = get_settings()
    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["provider"] = args.provider
    if args.chat_model:
        provider = args.provider or settings.provider
        key = "bedrock_llm_model_id" if provider == "bedrock" else "anthropic_llm_model_id"
        overrides[key] = args.chat_model
    if overrides:
        settings = Settings(**{**settings.__dict__, **overrides})

    k = args.k or settings.chat_retrieval_k
    min_chunk_chars = (
        args.min_chunk_chars
        if args.min_chunk_chars is not None
        else settings.retrieval_min_chunk_chars
    )
    if args.backend == "pgvector" and not settings.database_url:
        raise SystemExit("DATABASE_URL is not set (the live Postgres store to retrieve from).")

    spec = json.loads(args.queries.read_text(encoding="utf-8"))
    queries = spec["queries"]
    if args.limit is not None:
        queries = queries[: args.limit]

    strategy_router_kind = args.strategy_router or settings.chat_strategy_router
    context_expansion = (
        settings.chat_context_expansion
        if args.context_expansion is None
        else args.context_expansion == "on"
    )
    if strategy_router_kind == "llm" and args.backend != "milvus":
        raise SystemExit(
            "--strategy-router llm needs --backend milvus (only a strategy-capable store "
            "can run non-default plans; pgvector would raise)."
        )

    embedder, llm = build_providers(settings)
    rewriter = REWRITERS[args.rewriter](llm)
    reranker = build_reranker(args.rerank, args.rerank_model)
    service = build_chat_service(
        settings,
        embedder,
        llm,
        k,
        rewriter,
        args.backend,
        min_chunk_chars,
        strategy_router_kind,
        context_expansion,
        reranker=reranker,
        rerank_pool=args.rerank_pool,
    )
    judge = judge_lib.JudgeLLM(model_id=args.judge_model, api_key=settings.anthropic_api_key)

    # Full experiment setup, recorded with the results so each run is self-documenting
    # and reproducible (and diffable across runs).
    config: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": args.label,
        "backend": args.backend,
        # The Milvus index that produced these numbers (None for pgvector).
        "milvus_index_type": settings.milvus_index_type if args.backend == "milvus" else None,
        "provider": settings.provider,
        "chat_model": chat_model_id(settings),
        "judge_model": judge.model_id,
        "judge_max_tokens": judge.max_tokens,
        "embedder": type(embedder).__name__,
        "embed_dim": embedder.dim,
        "rewriter": args.rewriter,
        "router": settings.chat_router,
        "strategy_router": strategy_router_kind,
        "rerank": args.rerank,
        "rerank_pool": args.rerank_pool if args.rerank != "off" else None,
        "rerank_model": (args.rerank_model or "default") if args.rerank != "off" else None,
        "context_expansion": context_expansion,
        "relevance_threshold": settings.chat_relevance_threshold,
        "bm25_threshold": settings.chat_bm25_threshold,
        "normalized_threshold": settings.chat_normalized_threshold,
        "history_turns": settings.chat_history_turns,
        "k": k,
        "min_chunk_chars": min_chunk_chars,
        "queries_file": args.queries.name,
        "n_queries": len(queries),
        "n_chunks": count_chunks(settings.database_url) if settings.database_url else None,
    }
    print("SETUP: " + json.dumps(config, ensure_ascii=False))

    def write_results(records: list[Record], rows: list[dict[str, Any]]) -> None:
        """Persist the (paid) results to --out. Used both as the per-query checkpoint
        and for the final write, so an interrupted run leaves completed work on disk."""
        if not args.out:
            return
        results = {"config": config, "summary": chat_summary(records), "rows": rows}
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Resume: fold any queries already completed in --out back in and skip re-running
    # (re-paying for) them. Requires --out to have somewhere to read from and write to.
    prior_rows: dict[str, dict[str, Any]] = {}
    if args.resume:
        if not args.out:
            raise SystemExit("--resume needs --out (the file to resume from and write to).")
        if args.out.exists():
            prior = json.loads(args.out.read_text(encoding="utf-8"))
            prior_rows = {r["id"]: r for r in prior.get("rows", [])}
            print(f"resume: {len(prior_rows)} queries already done, skipping them")

    records, rows = evaluate(
        service,
        judge,
        queries,
        prior_rows=prior_rows,
        # Checkpoint after every query so a crash (or an out-of-credits 400) never
        # discards the queries that already completed -- rerun with --resume to finish.
        checkpoint=write_results if args.out else None,
    )
    summary = chat_summary(records)

    # Final persist BEFORE printing, so a console-encoding hiccup on a judge rationale
    # can never discard a completed run (the checkpoint already wrote it, but this
    # covers the no-op-checkpoint path and keeps the summary in sync).
    write_results(records, rows)

    print_section("CHAT (LLM-as-judge)", summary, rows)
    if args.out:
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
