"""Benchmark the multi-agent chat service's *tiering* — with answer quality.

Companion to ``run_chat_benchmark.py`` (which measures one-shot RAG answer quality).
This one measures the thing the multi-agent integration adds: **does a turn route to
the right tier, and — for complex turns — how wide does the planner fan out, at what
latency?** Plus, where a query has verified corpus facts (``gold_needles``), it grades
the final answer with the same LLM-as-judge (``judge.py``).

For each query in ``agent_queries.json`` it runs the components the app wires, built from
the *same settings* ``deps`` reads — the 3-way ``LlmRouter``, then the tier it chose —

.. note::
   This file builds its own copies rather than calling ``deps`` (it owns a
   :class:`UsageRecorder` per model so a run can price itself). That duplication drifted
   once already: strategy routing and context expansion were hardcoded to
   fixed/no-expansion while the app ran llm/expansion, so results described a retrieval
   stack nobody served — and flatteringly, by one graded query. Both now follow config.
   **When you add a retrieval component to ``deps``, mirror it here**, and prefer reading
   a setting over hardcoding a choice.


* ``simple``   -> a plain LLM reply,
* ``retrieve`` -> ``RetrievalService.gather`` + grounded answer (today's RAG),
* ``complex``  -> ``LlmPlanner`` -> ``LocalExecutor`` fan-out -> streamed ``Synthesizer``.

and records: **routed_ok** (actual tier == ``expected_tier``), the plan's **fan_out**
(node count) on complex turns, per-tier **latency**, and the judge's **correctness**
where graded. The headline is routing accuracy — especially complex recall (how many
of the labelled-complex queries the router actually sent to the planner).

Capabilities: the planner sees ``industry_analysis`` (corpus RAG) and — when
``ANTHROPIC_API_KEY`` is set — ``web_search`` (Anthropic's server-side web search), so
a complex query can fan out across tools.

Provider / backend / cost: same as ``run_chat_benchmark`` — ``RAG_PROVIDER=anthropic``
(or ``bedrock``) with the embedder that populated the store, a live ``--backend``
(pgvector default / milvus), and real tokens (router + planner + per-subtask + synthesis
+ optional judge per query). Web search and the judge always call the Anthropic API and
need ``ANTHROPIC_API_KEY``.

Usage
-----
    python benchmarks/run_agent_benchmark.py
    python benchmarks/run_agent_benchmark.py --limit 5 --no-judge
    python benchmarks/run_agent_benchmark.py --out agents.json --label baseline
"""

import argparse
import json
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cost as cost_lib
import gate as gate_lib
import judge as judge_lib
import metrics
import textmatch
from run_chat_benchmark import build_providers, build_store, count_chunks

from industryiq.config import Settings, get_settings
from industryiq.core.agents.adapters.blackboard_memory import InMemoryBlackboard
from industryiq.core.agents.capabilities import IndustryAnalysisCapability, WebSearchCapability
from industryiq.core.agents.executor_local import LocalExecutor
from industryiq.core.agents.grounding import hits_from_sources
from industryiq.core.agents.models import Plan
from industryiq.core.agents.planner import PROMPT_VERSION as PLANNER_PROMPT_VERSION
from industryiq.core.agents.planner import LlmPlanner
from industryiq.core.agents.ports import Capability
from industryiq.core.agents.synthesis import PROMPT_VERSION as SYNTHESIS_PROMPT_VERSION
from industryiq.core.agents.synthesis import Synthesizer
from industryiq.core.chat.adapters.routing import LlmRouter
from industryiq.core.chat.models import RouteDecision
from industryiq.core.chat.prompting import PROMPT_VERSION as CHAT_PROMPT_VERSION
from industryiq.core.generation import PROMPT_VERSION as ANSWER_PROMPT_VERSION
from industryiq.core.generation import GenerativeLLM, generate_answer
from industryiq.core.grounding import DeterministicGroundingGate, GroundingGate, LlmGroundingGate
from industryiq.core.ratelimit import RateLimitObserver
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
    ThresholdFilter,
)
from industryiq.core.usage import UsageRecorder
from industryiq.core.vectorstore import Hit

HERE = Path(__file__).resolve().parent
DEFAULT_QUERIES = HERE / "agent_queries.json"

TIERS = ("simple", "retrieve", "complex")


# --------------------------------------------------------------------------- #
# Component wiring (mirrors api/deps, minus the offline `fake` provider)
# --------------------------------------------------------------------------- #
@dataclass
class Components:
    router: LlmRouter
    planner: LlmPlanner
    registry: Mapping[str, Capability]
    executor: LocalExecutor
    synthesizer: Synthesizer
    retrieval: RetrievalService
    llm: GenerativeLLM
    # One recorder per *model*, because they are priced differently: the chat model
    # covers the router, planner, nodes and synthesis, and `web_search` runs on the
    # same model but is the only source of billable server-side searches.
    usage: UsageRecorder
    # The other half of the same telemetry: what the provider says our ceilings are.
    # A sustained run is the best chance to see the headers, and the first baseline
    # made 105 calls without reading one.
    observer: RateLimitObserver


def build_grounding(mode: str, llm: GenerativeLLM) -> GroundingGate | None:
    """Pick the grounding arm this run measures.

    Defaults to ``off`` so the headline numbers stay comparable with every run recorded
    before the gate existed. Run it twice -- ``--grounding off`` and
    ``--grounding deterministic`` -- to see what the gate costs and buys: abstentions
    should pull ``correctness`` down on queries the corpus cannot answer while pulling
    ``groundedness`` up, and that trade is exactly what needs watching.
    """
    if mode == "deterministic":
        return DeterministicGroundingGate()
    if mode == "llm":
        return LlmGroundingGate(llm)
    return None


def build_components(
    settings: Settings, backend: str, k: int, max_web_searches: int, grounding_mode: str = "off"
) -> Components:
    """Build the real router + planner + registry + executor the app serves.

    Everything shares one ``UsageRecorder`` for the chat model, so the run can report
    what it actually cost instead of leaving that to be reconstructed afterwards from
    the console or estimated from call counts.
    """
    usage = UsageRecorder(window=10_000)
    observer = RateLimitObserver()
    embedder, llm = build_providers(settings, usage, observer)
    store = build_store(settings, backend, embedder.dim)
    # Strategy routing and context expansion follow *config*, the same way the app
    # picks them -- they used to be hardcoded to Fixed + NoOp here, which quietly made
    # the benchmark measure a retrieval stack nobody ships.
    #
    # Found 2026-08-29 and it was flattering, not merely different: with
    # `CHAT_STRATEGY_ROUTER=llm` (what .env runs), `retrieve-ai-private-investment`
    # MISSES its needle, while the hardcoded fixed router HITS it. Isolated to the
    # strategy router -- context expansion made no difference. So every `rag_hit_rate`
    # this benchmark has ever reported was at least one query better than production.
    strategy_router: SearchStrategyRouter = (
        LlmStrategyRouter(llm, settings.chat_kb_description)
        if settings.chat_strategy_router == "llm"
        else FixedStrategyRouter()
    )
    expander: ContextExpander = (
        NeighborExpander(
            store,
            radius=settings.chat_context_radius,
            max_chunks=settings.chat_context_max_chunks,
        )
        if settings.chat_context_expansion
        else NoOpExpander()
    )
    retrieval = RetrievalService(
        retriever=Retriever(embedder, store, min_chunk_chars=settings.retrieval_min_chunk_chars),
        rewriter=LlmQueryRewriter(llm),
        relevance_filter=ThresholdFilter.from_settings(
            settings.chat_relevance_threshold,
            bm25=settings.chat_bm25_threshold,
            normalized=settings.chat_normalized_threshold,
        ),
        strategy_router=strategy_router,
        expander=expander,
    )
    registry: dict[str, Capability] = {
        "industry_analysis": IndustryAnalysisCapability(retrieval, llm, k=k),
    }
    if settings.anthropic_api_key:
        registry["web_search"] = WebSearchCapability(
            model_id=settings.anthropic_llm_model_id,
            api_key=settings.anthropic_api_key,
            max_searches=max_web_searches,
            # Same model as the chat LLM, so it shares that recorder -- but it is the
            # only caller that produces billable searches, which are charged on top
            # of tokens and appear in no token total.
            usage=usage,
        )
    return Components(
        # Same web-awareness the app wires, so routing accuracy here reflects
        # production rather than a router blind to half the tool set (P1-10).
        router=LlmRouter(
            llm,
            settings.chat_kb_description,
            "web_search" if "web_search" in registry else "",
        ),
        # Same node budget the app enforces, so measured fan-out is the fan-out
        # production actually runs (P1-5).
        planner=LlmPlanner(llm, max_nodes=settings.agent_max_plan_nodes),
        registry=registry,
        executor=LocalExecutor(
            registry,
            InMemoryBlackboard(),
            Synthesizer(llm, grounding=build_grounding(grounding_mode, llm)),
            grounding=build_grounding(grounding_mode, llm),
        ),
        synthesizer=Synthesizer(llm, grounding=build_grounding(grounding_mode, llm)),
        retrieval=retrieval,
        llm=llm,
        usage=usage,
        observer=observer,
    )


def tier_of(decision: RouteDecision) -> str:
    """Map a router verdict to a tier label."""
    if decision.needs_planning:
        return "complex"
    return "retrieve" if decision.should_retrieve else "simple"


# --------------------------------------------------------------------------- #
# Answering (one path per tier), returning answer + grounding + fan-out
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Answered:
    """What one query produced, plus enough of *how* to diagnose it later.

    ``nodes`` is the reason this is a value object rather than a widening tuple. A run
    used to record ``fan_out: 7`` and nothing else, so a complex answer that missed its
    facts could not say whether the planner sent the work to the corpus or the web, nor
    what it actually asked. That gap has now blocked three separate investigations --
    naming the 2026-08-23 run's biggest cost driver, explaining q20's 8-node plan, and
    telling a bad gold needle apart from a real retrieval miss on 2026-08-29.
    """

    text: str
    hits: list[Hit]
    fan_out: int
    trimmed: int
    nodes: tuple[dict[str, Any], ...] = ()
    regrouped: bool = False


def answer(components: Components, tier: str, query: str, k: int) -> Answered:
    """Answer ``query`` on ``tier``.

    ``fan_out`` is the plan's node count on the complex tier, else 0. ``trimmed`` is how
    many subtasks the node budget dropped after the planner declined to regroup within
    it -- the number that says whether ``AGENT_MAX_PLAN_NODES`` is set anywhere near
    right, and the only place a run's lost coverage is countable.
    """
    if tier == "complex":
        plan: Plan = components.planner.plan(
            f"bench-{time.time_ns()}",
            query,
            {name: cap.description for name, cap in components.registry.items()},
        )
        results = components.executor.execute(plan)
        run_result = components.synthesizer.synthesize(plan, results)
        # Reuse the shared rebuild: it carries each source's chunk ``text``, which the
        # judge needs to score groundedness and the needle matcher needs for rag_hit.
        # The old local copy dropped text, so every complex turn was graded against an
        # empty context -- groundedness floored and rag_hit was always False.
        return Answered(
            run_result.answer,
            hits_from_sources(run_result.sources),
            len(plan.nodes),
            plan.trimmed,
            # `inputs` is an opaque dict only the chosen capability understands, so it is
            # recorded as-is rather than interpreted -- for `industry_analysis` it holds
            # the sub-question, which is exactly what an offline needle check needs.
            tuple(
                {
                    "node_id": n.node_id,
                    "capability": n.capability,
                    "inputs": n.inputs,
                    "depends_on": list(n.depends_on),
                }
                for n in plan.nodes
            ),
            plan.regrouped,
        )
    if tier == "retrieve":
        result = components.retrieval.gather("bench", query, [], k)
        return Answered(generate_answer(query, result.hits, components.llm), result.hits, 0, 0)
    return Answered(components.llm.generate(query), [], 0, 0)  # simple: plain LLM reply


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@dataclass
class Record:
    id: str
    expected_tier: str
    actual_tier: str
    routed_ok: bool
    fan_out: int
    trimmed: int
    route_ms: float
    answer_ms: float
    rag_hit: bool | None
    verdict: judge_lib.JudgeVerdict | None
    error: str | None
    # What the run actually produced, kept so a failure is diagnosable without paying
    # to reproduce it. The 2026-08-29 baseline cost $7.52 and recorded only scores, so
    # five complex queries scoring correctness=1 could not be explained from the
    # artifact -- the cause had to be inferred, and inferring it took several wrong
    # turns. Defaults keep :class:`Record`'s positional shape, which the gate's golden
    # fixture depends on.
    answer: str = ""
    sources: tuple[tuple[str, str], ...] = ()
    needles_found: tuple[str, ...] = ()


def evaluate(
    components: Components,
    judge: judge_lib.JudgeLLM | None,
    queries: list[dict[str, Any]],
    k: int,
    route_only: bool = False,
) -> tuple[list[Record], list[dict[str, Any]]]:
    records: list[Record] = []
    rows: list[dict[str, Any]] = []
    for q in queries:
        expected = q["expected_tier"]
        error: str | None = None
        actual = ""
        fan_out = trimmed = 0
        plan_nodes: tuple[dict[str, Any], ...] = ()
        regrouped = False
        route_ms = answer_ms = 0.0
        hits: list[Hit] = []
        text = ""
        try:
            t0 = time.perf_counter()
            decision = components.router.route([], q["query"])
            route_ms = (time.perf_counter() - t0) * 1000
            actual = tier_of(decision)
            # --route-only stops here: the router has already produced the only signal
            # this mode measures, and answering is ~99% of a run's cost.
            if not route_only:
                t1 = time.perf_counter()
                produced = answer(components, actual, q["query"], k)
                text, hits = produced.text, produced.hits
                fan_out, trimmed, plan_nodes = produced.fan_out, produced.trimmed, produced.nodes
                regrouped = produced.regrouped
                answer_ms = (time.perf_counter() - t1) * 1000
        except Exception as exc:  # noqa: BLE001 -- record and keep the paid run going
            error = f"{type(exc).__name__}: {exc}"

        routed_ok = error is None and actual == expected
        needles = q.get("gold_needles")
        rag_hit: bool | None = None
        needles_found: tuple[str, ...] = ()
        # `not route_only` matters: with no answer there are no hits, so this would
        # score every needled query as a MISS and put a fabricated `rag_hit_rate: 0.0`
        # in the summary. A gated axis that is absent fails loudly by design (P0-4); one
        # that reports a made-up zero fails for a reason that never happened.
        if needles is not None and error is None and not route_only:
            rag_hit = any(textmatch.contains_any(h.metadata.get("text", ""), needles) for h in hits)
            # *Which* needles landed, not just whether any did. On a miss this is the
            # first thing you want and the artifact never had it: an empty list next to
            # the retrieved sources says the retrieval never surfaced the fact, which is
            # a different failure from an answer that had it and did not use it.
            needles_found = tuple(
                n
                for n in needles
                if any(textmatch.contains_needle(h.metadata.get("text", ""), n) for h in hits)
            )

        # Facts researched once from outside the corpus, for questions whose answer is
        # partly current events. They join the judge's REFERENCE but never rag_hit:
        # `web_search` returns {source, title} with no page text, so nothing could match
        # them in retrieved context. Only stable, dated, historical facts belong here --
        # a moving figure would turn the reference into ground truth with an expiry date,
        # and a time-relative question ("last week") is ungradeable however it is sourced.
        external = q.get("gold_external_facts") or []
        reference = " / ".join([*(needles or []), *external])

        verdict: judge_lib.JudgeVerdict | None = None
        if judge is not None and reference and error is None:
            try:
                verdict = judge.score(q["query"], reference, hits, text)
            except Exception as exc:  # noqa: BLE001
                error = f"judge: {type(exc).__name__}: {exc}"

        records.append(
            Record(
                q["id"],
                expected,
                actual,
                routed_ok,
                fan_out,
                trimmed,
                route_ms,
                answer_ms,
                rag_hit,
                verdict,
                error,
                text,
                # One excerpt per retrieved chunk, capped: enough to see what came back
                # instead of the needle, without turning the artifact into a corpus dump.
                tuple(
                    (
                        str(h.metadata.get("title") or h.metadata.get("source") or h.id),
                        " ".join(h.metadata.get("text", "").split())[:400],
                    )
                    for h in hits
                ),
                needles_found,
            )
        )
        row: dict[str, Any] = {
            "id": q["id"],
            "expected_tier": expected,
            "actual_tier": actual,
            "routed_ok": routed_ok,
            "fan_out": fan_out,
            "trimmed": trimmed,
            "route_ms": round(route_ms, 1),
            "answer_ms": round(answer_ms, 1),
        }
        if rag_hit is not None:
            row["rag_hit"] = rag_hit
        if verdict is not None:
            row["correctness"] = verdict.correctness
            row["groundedness"] = verdict.groundedness
            row["citation"] = verdict.citation
        if error is not None:
            row["error"] = error
        if plan_nodes:
            row["plan"] = list(plan_nodes)
            # Distinguishes "the planner produced this width unaided" from "it was sent
            # back to fit the budget" -- trimmed=0 reports both identically.
            row["regrouped"] = regrouped
        if not route_only:
            row["answer"] = text
            row["sources"] = [{"label": lab, "excerpt": exc} for lab, exc in records[-1].sources]
        if external:
            row["external_facts"] = list(external)
        if needles is not None and not route_only:
            row["needles_found"] = list(needles_found)
            row["needles_missed"] = [n for n in needles if n not in needles_found]
        rows.append(row)
    return records, rows


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def summarize(records: list[Record]) -> dict[str, Any]:
    ok = [r for r in records if r.error is None]
    summary: dict[str, Any] = {
        "queries": len(records),
        "errors": sum(1 for r in records if r.error),
        "routing_accuracy": round(_mean([1.0 if r.routed_ok else 0.0 for r in ok]), 3),
    }
    # Per-expected-tier accuracy + the complex recall headline.
    per_tier: dict[str, Any] = {}
    for tier in TIERS:
        group = [r for r in ok if r.expected_tier == tier]
        if group:
            per_tier[tier] = {
                "n": len(group),
                "accuracy": round(_mean([1.0 if r.routed_ok else 0.0 for r in group]), 3),
            }
    summary["per_expected_tier"] = per_tier
    summary["complex_recall"] = per_tier.get("complex", {}).get("accuracy")
    # Fan-out on turns that actually ran the planner.
    fan = [r.fan_out for r in ok if r.actual_tier == "complex"]
    summary["complex_fan_out"] = _round_stats(metrics.summarize([float(v) for v in fan]))
    # How often the budget actually bound, and how much coverage it cost when it did.
    # A run of all-zeros says the ceiling is generous enough to be free.
    cut = [r.trimmed for r in ok if r.actual_tier == "complex"]
    summary["complex_trimmed_queries"] = sum(1 for v in cut if v)
    summary["complex_trimmed_subtasks"] = sum(cut)
    # Latency, split by the tier that actually ran.
    summary["route_ms"] = _round_stats(metrics.summarize([r.route_ms for r in ok]))
    for tier in TIERS:
        lat = [r.answer_ms for r in ok if r.actual_tier == tier]
        if lat:
            summary[f"answer_ms_{tier}"] = _round_stats(metrics.summarize(lat))
    # Judge (where graded).
    judged = [r.verdict for r in records if r.verdict is not None]
    if judged:
        summary["judged"] = len(judged)
        # All three judge axes are promoted, not just correctness: the gate needs
        # groundedness and citation as floors, and they were being computed and thrown
        # away. correctness moves with retrieval; groundedness catches hallucination;
        # citation catches an answer that is right but unattributable.
        summary["correctness"] = round(_mean([v.correctness for v in judged]), 3)
        summary["groundedness"] = round(_mean([v.groundedness for v in judged]), 3)
        summary["citation"] = round(_mean([v.citation for v in judged]), 3)
        summary["rag_hit_rate"] = round(
            _mean([1.0 if r.rag_hit else 0.0 for r in records if r.rag_hit is not None]), 3
        )
        # correctness and rag_hit_rate ALSO split per tier, because only those two depend
        # on the gold needles -- correctness is judged against them as the reference, and
        # rag_hit_rate is literally whether one was retrieved. groundedness and citation
        # judge the answer against whatever context it got, so they mean the same thing on
        # either tier and stay global.
        #
        # The split exists because one number was hiding a difference between the tiers.
        # correctness is judged against the needles, so it means something only where a
        # needle reliably reaches the answer -- true on the retrieve tier, uncharacterised
        # on the complex tier, where retrieval happens inside planner-written subtasks.
        # Averaging the two produced a single 2.917 on 2026-08-29 that read as a
        # regression; split, the same run is retrieve 4.000 and complex 2.143, which is
        # the difference worth seeing.
        #
        # Bucketed by `expected_tier`, not `actual_tier`: the labelled tier keeps the
        # denominator stable across runs, and a mis-route is already caught by
        # routing_accuracy rather than needing to move a query between buckets.
        for tier in TIERS:
            graded = [r for r in records if r.expected_tier == tier and r.verdict is not None]
            if graded:
                summary[f"correctness_{tier}"] = round(
                    _mean([r.verdict.correctness for r in graded if r.verdict]), 3
                )
            hits = [r for r in records if r.expected_tier == tier and r.rag_hit is not None]
            if hits:
                summary[f"rag_hit_rate_{tier}"] = round(
                    _mean([1.0 if r.rag_hit else 0.0 for r in hits]), 3
                )
    return summary


def _round_stats(stats: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 1) for key, value in stats.items()}


def select_queries(
    queries: list[dict[str, Any]],
    tiers: str | None,
    only: str | None,
    limit: int | None,
    exclude: str | None = None,
) -> list[dict[str, Any]]:
    """Narrow the query set before spending anything on it.

    A full run costs about $6 and the complex tier is most of it, so a run asking a
    narrower question can cost cents instead. Pure and ordered (``--tier``, then
    ``--only``, then ``--exclude``, then ``--limit``) so the selection is testable
    offline and reproducible from the recorded config.

    ``exclude`` drops queries by id. It is for **ad-hoc narrowing** -- skipping a query
    that is erroring, or an expensive one you are not asking about right now -- where
    naming the twenty ids you *do* want via ``only`` would be tedious and easy to get
    wrong. It is deliberately **not** part of the baseline recipe: a baseline runs the
    whole set, because excluding queries makes ``routing_accuracy`` a different number
    wearing the same name, and the subset it was first written for (``probe-current-*``)
    is exactly the routing regression guard a baseline most wants present.

    **An unknown id in ``exclude`` raises**, unlike ``only``, and the asymmetry is
    deliberate: a typo in ``--only`` selects nothing and the run exits before spending,
    while a typo in ``--exclude`` silently excludes nothing and spends *more* than
    asked. The failure modes point opposite ways, so only one of them can be allowed to
    pass quietly.

    A narrowed run is **not a baseline**: routing accuracy and complex recall over a
    subset are not comparable with a full run's, and the caller is told so in the
    summary via ``subset``.
    """
    if tiers:
        wanted = {tier.strip() for tier in tiers.split(",") if tier.strip()}
        queries = [q for q in queries if q.get("expected_tier") in wanted]
    if only:
        ids = {qid.strip() for qid in only.split(",") if qid.strip()}
        queries = [q for q in queries if q.get("id") in ids]
    if exclude:
        drop = {qid.strip() for qid in exclude.split(",") if qid.strip()}
        unknown = sorted(drop - {q.get("id") for q in queries})
        if unknown:
            raise ValueError(
                f"--exclude names unknown query id(s): {', '.join(unknown)}. "
                "Excluding nothing would spend more than intended, so this is an error."
            )
        queries = [q for q in queries if q.get("id") not in drop]
    return queries[:limit] if limit is not None else queries


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--backend", choices=["milvus"], default="milvus")
    parser.add_argument("--provider", choices=["anthropic", "bedrock"], default=None)
    parser.add_argument("--k", type=int, default=None, help="Top-k for the retrieve tier.")
    parser.add_argument(
        "--max-web-searches", type=int, default=None, help="Cap web_search uses per call."
    )
    parser.add_argument(
        "--no-judge", action="store_true", help="Skip the LLM judge (routing/latency only)."
    )
    parser.add_argument("--judge-model", default=judge_lib.DEFAULT_JUDGE_MODEL)
    parser.add_argument(
        "--grounding",
        choices=["off", "deterministic", "llm"],
        default="off",
        help="Grounding-gate arm to measure (default off = the pre-gate baseline).",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Fail (exit 1) when the summary falls below the quality thresholds.",
    )
    parser.add_argument(
        "--thresholds",
        type=Path,
        default=None,
        help="JSON file of threshold overrides; defaults to gate.DEFAULT_THRESHOLDS.",
    )
    parser.add_argument("--label", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--tier",
        default=None,
        help=(
            "Comma-separated expected_tier values to run (e.g. 'simple,retrieve'). "
            "The cost lever: the complex tier is ~80%% of a full run's spend. It now "
            "carries gold_needles (added 2026-08-26), so skipping it does forfeit real "
            "judged evidence -- use it to answer a narrow question cheaply, not to "
            "stand in for a baseline."
        ),
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated query ids to run. Applied after --tier.",
    )
    parser.add_argument(
        "--exclude",
        default=None,
        help=(
            "Comma-separated query ids to drop, applied after --only. Ad-hoc narrowing "
            "(skip an erroring or expensive query) -- NOT for baselines, which run the "
            "whole set so routing_accuracy keeps one denominator. An unknown id is an "
            "error: excluding nothing spends more, not less."
        ),
    )
    parser.add_argument(
        "--route-only",
        action="store_true",
        help=(
            "Route every query but answer none -- one LLM call each, no retrieval, no "
            "planning, no judge. The drift alarm for the KB description: an under-"
            "described corpus silently promotes good lookups to the expensive tier, and "
            "a mis-routed retrieve query is the only visible symptom. Pair with "
            "--gate --thresholds benchmarks/thresholds_routing.json."
        ),
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    args = parse_args(argv)
    settings = get_settings()
    if args.provider:
        settings = Settings(**{**settings.__dict__, "provider": args.provider})

    k = args.k or settings.chat_retrieval_k
    max_web = args.max_web_searches or settings.agent_web_search_max_uses
    spec = json.loads(args.queries.read_text(encoding="utf-8"))
    try:
        queries = select_queries(spec["queries"], args.tier, args.only, args.limit, args.exclude)
    except ValueError as exc:  # an unknown --exclude id; fail before spending
        raise SystemExit(str(exc)) from exc
    if not queries:
        raise SystemExit("no queries matched --tier/--only; nothing to run (and nothing spent)")

    components = build_components(settings, args.backend, k, max_web, args.grounding)
    judge_usage = UsageRecorder(window=10_000)
    judge = (
        None
        # --route-only produces no answer to judge; building one would only spend money
        # on a model that never gets called.
        if args.no_judge or args.route_only
        else judge_lib.JudgeLLM(
            model_id=args.judge_model,
            api_key=settings.anthropic_api_key,
            usage=judge_usage,
        )
    )

    config: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "label": args.label,
        "backend": args.backend,
        "provider": settings.provider,
        "chat_model": (
            settings.bedrock_llm_model_id
            if settings.provider == "bedrock"
            else settings.anthropic_llm_model_id
        ),
        "judge_model": None if judge is None else judge.model_id,
        "capabilities": sorted(components.registry),
        "k": k,
        "max_web_searches": max_web,
        "grounding": args.grounding,
        "prompt_versions": {
            "answer": ANSWER_PROMPT_VERSION,
            "chat": CHAT_PROMPT_VERSION,
            "planner": PLANNER_PROMPT_VERSION,
            "synthesis": SYNTHESIS_PROMPT_VERSION,
        },
        # Recorded because it is a *routing input*, not decor: the 2026-08-25 regression
        # was caused by this string, not by any prompt, so a run whose numbers cannot be
        # tied back to the description it used is not reproducible.
        "kb_description": settings.chat_kb_description,
        # Retrieval inputs, recorded for the same reason as kb_description: they change
        # the numbers. Until 2026-08-29 the benchmark hardcoded fixed/no-expansion while
        # the app ran llm/expansion, so runs described a stack nobody served -- and a
        # run that cannot be tied back to the retrieval it used is not reproducible.
        "retrieval": {
            "strategy_router": settings.chat_strategy_router,
            "context_expansion": settings.chat_context_expansion,
            "context_radius": settings.chat_context_radius,
            "context_max_chunks": settings.chat_context_max_chunks,
            "min_chunk_chars": settings.retrieval_min_chunk_chars,
        },
        "queries_file": args.queries.name,
        # Loud, because a narrowed run's routing_accuracy is NOT comparable with a
        # full run's -- and a subset JSON left lying around looks exactly like a
        # baseline unless it says otherwise.
        "subset": None
        if not (args.tier or args.only or args.limit or args.exclude)
        else {
            "tier": args.tier,
            "only": args.only,
            "exclude": args.exclude,
            "limit": args.limit,
        },
        # Same reason as `subset`, louder: a --route-only run answers nothing, so its
        # latencies are zero and its judged axes absent. Left unlabelled in a JSON file
        # it reads as a full run that scored nothing rather than one that measured
        # routing on purpose.
        "route_only": args.route_only,
        "n_queries": len(queries),
        "n_chunks": count_chunks(settings),
    }
    print("SETUP: " + json.dumps(config, ensure_ascii=False))

    records, rows = evaluate(components, judge, queries, k, args.route_only)
    summary = summarize(records)
    # Measured, not modelled: the token counts are exact, and only the per-million
    # rates in cost.PRICES are hand-maintained. Reported even on a run that errored
    # part-way, because a partial run still spent real money.
    # What the provider says we are allowed, next to what we just spent. Empty on
    # Bedrock, which sends no such headers.
    limits = components.observer.latest
    summary["observed_limits"] = None if limits.empty else limits.as_dict()
    summary["cost"] = cost_lib.summarize_cost(
        {
            str(config["chat_model"]): components.usage.total,
            **({} if judge is None else {judge.model_id: judge_usage.total}),
        }
    )

    if args.out:
        args.out.write_text(
            json.dumps(
                {"config": config, "summary": summary, "rows": rows}, indent=2, ensure_ascii=False
            ),
            encoding="utf-8",
        )

    print(f"\n{'=' * 72}\nAGENT TIERING\n{'=' * 72}")
    for row in rows:
        print("  " + json.dumps(row, ensure_ascii=False))
    print("  " + "-" * 68)
    print("  SUMMARY: " + json.dumps(summary, ensure_ascii=False))
    if args.out:
        print(f"\nwrote {args.out}")

    if not args.gate:
        return 0
    thresholds = (
        gate_lib.Thresholds.from_mapping(json.loads(args.thresholds.read_text(encoding="utf-8")))
        if args.thresholds
        else gate_lib.DEFAULT_THRESHOLDS
    )
    result = gate_lib.evaluate_gate(summary, thresholds)
    print("")
    print(result.report())
    # Non-zero exit is the whole point: CI has to be able to fail on quality, not just
    # on a traceback.
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
