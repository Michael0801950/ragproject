"""Check every gold needle two ways: does it EXIST, and can retrieval REACH it?

The distinction is the whole point, and getting it wrong cost a $7.52 benchmark run.

``benchmarks/README.md`` used to teach one check -- count how many corpus chunks contain
the needle -- and call that sufficient. It is not. It proves the fact is *in the corpus*;
it says nothing about whether a query's retrieval *returns* it. Those come apart badly:

* **Exists, unreachable.** ``$285.9 billion`` sits in 3 chunks, so it passed the old
  check. But the query "How much did U.S. private AI investment reach in 2025?" does not
  rank that chunk into the top k under the shipped strategy router, so ``rag_hit`` is
  false and the judge grades the answer against a fact the answer never saw.
* **Reachable, wrong.** Seven complex needles resolved fine and were still wrong, because
  they answer a *different question* than the one asked -- "market size" queries given
  net-income and investment figures. That is what this tool's ``asks``/``needle`` columns
  are for: a human still has to read them together.

**Reachability is measured against the benchmark's own components** (imported, not
rebuilt) so this cannot drift from what a paid run will do. Rebuilding them by hand is
exactly how the benchmark came to retrieve differently from the app -- see the note in
``run_agent_benchmark.build_components``.

**Complex queries need a run.** Their retrieval happens inside planner-written subtasks,
not on the query text, so reachability is undefined until a plan exists. Pass ``--run``
with a benchmark JSON and this reads the ``plan`` each query actually produced (recorded
since 2026-08-29) and checks the needle against those sub-questions.

Cost: existence is free; reachability spends one strategy-router call per query when
``CHAT_STRATEGY_ROUTER=llm``. Cents, against $7+ for discovering the same thing from a
paid run.

Usage
-----
    python scripts/check_needles.py                       # existence + retrieve-tier reach
    python scripts/check_needles.py --run documentation/agent-baseline-2026-08-29.json
    python scripts/check_needles.py --check               # non-zero exit on any failure
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmarks"))

import textmatch  # noqa: E402
from pymilvus import MilvusClient  # noqa: E402
from run_agent_benchmark import build_components  # noqa: E402

from industryiq.config import Settings, get_settings  # noqa: E402

# A needle in more chunks than this matches noise rather than the fact. The bare string
# "233" was in 228 of 38,434 -- page numbers, table cells, and a NIST line number ranked
# above the real answer.
MAX_CHUNKS = 12


@dataclass
class Finding:
    query_id: str
    tier: str
    needle: str
    chunks: int
    reach: str  # "yes" | "no" | "unknown (...)"

    @property
    def ok(self) -> bool:
        """Only *existence* problems are the needle's fault, and only they gate.

        Unreachability is deliberately NOT a failure here. An existing, distinctive
        needle that retrieval never returns means one of two things, and this tool cannot
        tell them apart: the needle answers a different question than the one asked (fix
        the needle), or the system genuinely fails to retrieve the right answer (fix
        retrieval, and the benchmark is doing its job by reporting it). Calling that a
        needle failure would push a maintainer toward grading to the curve -- re-anchoring
        onto whatever retrieval happened to return, which is how a benchmark stops being
        able to detect the very regression it exists for. It is reported loudly and left
        to a human.
        """
        return 0 < self.chunks <= MAX_CHUNKS


def _case_variants(term: str) -> list[str]:
    """Milvus ``like`` is case-sensitive; the Postgres ``ILIKE`` this replaced was not."""
    return list(dict.fromkeys([term.lower(), term.title(), term.upper(), term]))


def count_chunks(client: MilvusClient, collection: str, needle: str) -> int:
    """How many chunks contain the needle -- the *existence* half."""
    expr = " or ".join(f'text like "%{v}%"' for v in _case_variants(needle))
    return int(client.query(collection, filter=expr, output_fields=["count(*)"])[0]["count(*)"])


def reaches(retrieval: Any, query: str, needle: str, k: int) -> bool:
    """Does the real retrieval for ``query`` return a chunk containing ``needle``?"""
    hits = retrieval.gather("check", query, [], k).hits
    return any(textmatch.contains_needle(h.metadata.get("text", ""), needle) for h in hits)


def subquestions(plan: list[dict[str, Any]]) -> list[str]:
    """The text a planner node actually retrieved on.

    ``inputs`` is an opaque dict only the chosen capability understands, so this takes any
    string value rather than assuming a key. ``web_search`` nodes retrieve nothing from the
    corpus and are skipped by the caller.
    """
    out: list[str] = []
    for node in plan:
        if node.get("capability") != "industry_analysis":
            continue
        out.extend(str(v) for v in (node.get("inputs") or {}).values() if isinstance(v, str))
    return out


def check(
    settings: Settings, queries: list[dict[str, Any]], run: dict[str, Any] | None
) -> list[Finding]:
    client = MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)
    collection = settings.milvus_collection
    k = settings.chat_retrieval_k
    components = build_components(settings, "milvus", k, settings.agent_web_search_max_uses)
    plans = {r["id"]: r.get("plan") or [] for r in (run or {}).get("rows", [])}

    findings: list[Finding] = []
    for q in queries:
        # gold_external_facts are researched from outside the corpus on purpose, for the
        # current-events half of a hybrid question. They feed the judge's reference only,
        # never rag_hit, so the corpus checks below would wrongly condemn them -- and a
        # "0 chunks" verdict on one is confirmation it is doing its job, not a fault.
        for needle in q.get("gold_needles") or []:
            chunks = count_chunks(client, collection, needle)
            if q["expected_tier"] == "complex":
                plan = plans.get(q["id"])
                if not plan:
                    # Two different gaps, and conflating them sends you looking in the
                    # wrong place: no --run at all, versus a run made before plans were
                    # recorded (anything before 2026-08-29).
                    reach = (
                        "unknown (pass --run)"
                        if run is None
                        else "unknown (run predates plan recording)"
                    )
                else:
                    subs = subquestions(plan)
                    reach = (
                        "yes"
                        if any(reaches(components.retrieval, s, needle, k) for s in subs)
                        else "no"
                    )
            else:
                reach = "yes" if reaches(components.retrieval, q["query"], needle, k) else "no"
            findings.append(Finding(q["id"], q["expected_tier"], needle, chunks, reach))
    return findings


def render(findings: list[Finding], queries: list[dict[str, Any]]) -> str:
    asks = {q["id"]: q["query"] for q in queries}
    out = [
        "=" * 100,
        "GOLD NEEDLE CHECK  (exists = in the corpus | reaches = retrieval returns it)",
        "=" * 100,
    ]
    last = ""
    for f in findings:
        if f.query_id != last:
            out.append("")
            out.append(f"  {f.query_id}  [{f.tier}]")
            out.append(f"    asks: {asks.get(f.query_id, '')[:88]}")
            last = f.query_id
        mark = "ok " if f.ok else "!! "
        note = (
            ""
            if 0 < f.chunks <= MAX_CHUNKS
            else ("  <-- NOT IN CORPUS" if not f.chunks else "  <-- too generic")
        )
        out.append(f"    {mark}{f.needle:34s} {f.chunks:>5} chunks   reaches: {f.reach}{note}")
    bad = [f for f in findings if not f.ok]
    unreached = [f for f in findings if f.ok and f.reach == "no"]
    out += ["", "-" * 100]
    if bad:
        out.append(f"  {len(bad)} needle(s) BAD -- fix these, they gate:")
        for f in bad:
            why = "not in corpus" if not f.chunks else "too generic"
            out.append(f"    {f.query_id}: {f.needle!r} -- {why}")
    else:
        out.append(f"  All {len(findings)} needles exist and are distinctive.")
    if unreached:
        out.append("")
        out.append(f"  {len(unreached)} exist but retrieval NEVER RETURNS them. Not a verdict --")
        out.append("  either the needle answers a different question, or the system fails the")
        out.append("  query and the benchmark is right to say so. Read each one:")
        for f in unreached:
            out.append(f"    {f.query_id}: {f.needle!r}")
    out.append("")
    out.append("  Reachability is NOT correctness. A needle can resolve and still answer a")
    out.append("  different question than the one asked -- read the 'asks' line against it.")
    out.append("  That is what put five complex queries at correctness=1 on 2026-08-29.")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    # Windows consoles default to cp1252 and die on any non-ASCII output; the
    # benchmark runner does the same thing for the same reason.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--queries", type=Path, default=HERE.parent / "benchmarks/agent_queries.json"
    )
    parser.add_argument(
        "--run",
        type=Path,
        default=None,
        help="A benchmark result JSON; supplies the plans complex queries retrieved on.",
    )
    parser.add_argument("--check", action="store_true", help="Exit non-zero on any failure.")
    args = parser.parse_args(argv)

    queries = json.loads(args.queries.read_text(encoding="utf-8"))["queries"]
    graded = [q for q in queries if q.get("gold_needles")]
    external = [(q["id"], f) for q in queries for f in (q.get("gold_external_facts") or [])]
    run = json.loads(args.run.read_text(encoding="utf-8")) if args.run else None

    findings = check(get_settings(), graded, run)
    print(render(findings, graded))
    if external:
        print()
        print("=" * 100)
        print("EXTERNAL FACTS (researched once, outside the corpus -- judge reference only)")
        print("=" * 100)
        for qid, fact in external:
            print(f"  {qid}")
            print(f"    {fact[:150]}...")
        print()
        print("  Not corpus-checked and not rag_hit-matchable by design. Two things a human")
        print("  must keep true: the fact stays HISTORICAL (a moving figure becomes ground")
        print("  truth with an expiry date), and the QUESTION stays time-anchored -- 'last")
        print("  week' is ungradeable no matter how the fact was sourced.")
    return 1 if (args.check and any(not f.ok for f in findings)) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
