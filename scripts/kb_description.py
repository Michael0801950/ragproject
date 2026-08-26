"""Derive and verify the router's knowledge-base description from the corpus itself.

``chat_kb_description`` (``industryiq.config``) is a **routing input**, not a comment:
:func:`~industryiq.core.chat.prompting.build_route_prompt` opens with "The knowledge
base contains {kb_description}", and the router decides from that sentence whether the
corpus can answer a question -- *before* anyone looks. When the string under-sells the
corpus, good single lookups escalate to the planner tier, which costs ~20x more and
answers them worse. That failure is silent: nothing errors, and it survived two paid
benchmark runs reading as a quality problem rather than a routing one (2026-08-25,
fixed in ``e253f60``).

**The string is two halves with completely different maintenance properties, and
conflating them is why it drifted.**

* **Provenance** -- sectors, publishers, source types, date range, corpus size. Every
  one of these is a scalar field on every chunk in the Milvus collection, so it is
  *exactly* derivable. Hand-writing it is pure downside. ``--derive`` reads it.
* **Fact kinds** -- "market sizes, forecasts, ... incident counts, workforce data".
  There is no structured source for these, so this half **cannot** be generated. What
  it can be is *checked*: ``--verify`` probes the corpus for each kind the description
  claims and reports the support, so a claim the corpus no longer backs shows up.

**What this tool deliberately does not do: find fact kinds nobody thought to look
for.** That was measured before it was built. Ranking section headings by frequency --
the obvious approach -- does not work here: the corpus has 9,862 distinct headings over
38,434 chunks, 90% of them appearing in five chunks or fewer, and the frequent end is
boilerplate ("References", "Contents", "Introduction"). The heading that answers the
query this whole investigation started from, "Cumulative compute capacity (H100)",
ranks **4,103rd**. The signal lives in the long tail, so a top-N digest surfaces
nothing. Omissions are caught by their *symptom* instead -- a labelled ``retrieve``
query that routes ``complex`` -- which is what ``run_agent_benchmark.py --route-only``
against ``thresholds_routing.json`` exists for.

Everything in the provenance half is rendered from the corpus's own vocabulary, with
**no label-mapping table** (categories print as ``AI`` / ``Semiconductor``, source types
as ``government`` / ``consultancy``). A mapping would be one more hand-maintained thing
that drifts, which is the bug this tool exists to stop; and a question about
"semiconductors" is better matched against the word the corpus actually files them
under.

The proposed description is printed for a human to accept, never written back. It is a
routing input the benchmark records per run, so a value that silently regenerated each
ingest would make runs non-reproducible -- and the accept step is where someone notices
"we ingest incident data now", which is the judgment the original failure was missing.

Reads the **live Milvus collection** (``MILVUS_URI`` / ``MILVUS_COLLECTION``), which is
the production vector store. It used to read the Postgres ``chunks`` table; that table
stops being written once ingests go Milvus-only, so deriving from it would have meant
confidently describing a corpus that no longer exists -- the exact silent-staleness
failure this tool was built to catch, one level up.

Usage
-----
    python scripts/kb_description.py                  # derive + verify (default)
    python scripts/kb_description.py --derive         # provenance clause only
    python scripts/kb_description.py --verify         # fact-kind support only
    python scripts/kb_description.py --verify --check # non-zero exit on an unsupported claim
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pymilvus import MilvusClient

from industryiq.config import Settings, get_settings


# --------------------------------------------------------------------------- #
# The claims the shipped description makes, and how to test each against the corpus.
# --------------------------------------------------------------------------- #
# This table mirrors the fact-kind half of ``_DEFAULT_KB_DESCRIPTION``; keep the two in
# step when either changes. ``tests/test_kb_description.py`` asserts every label here is
# represented in the shipped string, so a claim cannot be verified that the router is
# never told about (nor the reverse) without a test failing.
#
# Probes are substrings matched against chunk *text*, not section headings: headings
# cover only 99.6% of chunks and are frequently mis-parsed prose, while text is the
# content a retrieval actually grounds on. They are deliberately stemmed short
# ("regulat" covers regulation/regulatory/regulator) -- this is a support check, not a
# precision instrument. Write them lowercase; :func:`_case_variants` handles casing,
# because Milvus ``like`` is case-sensitive where the Postgres ``ILIKE`` it replaced
# was not.
@dataclass(frozen=True)
class FactKind:
    """One kind of fact the description claims the corpus holds."""

    label: str
    probes: tuple[str, ...]


FACT_KINDS: tuple[FactKind, ...] = (
    FactKind("market sizes", ("market size", "market value", "market is expected")),
    FactKind("forecasts", ("forecast", "projected to", "cagr")),
    FactKind("investment and adoption figures", ("investment", "adoption rate", "adopted")),
    FactKind("financial statistics", ("revenue", "net income", "assets")),
    FactKind("technical and compute benchmarks", ("training compute", "flop", "benchmark")),
    FactKind("safety and incident counts", ("incident", "safety")),
    FactKind("workforce and skills data", ("workforce", "skills", "employment")),
    FactKind("policy and regulation tallies", ("regulat", "policy", "legislat")),
)

# A claim backed by fewer chunks than this is reported as unsupported. Set from the
# corpus's own shape rather than picked round: the rarest kind the 2026-08-25 fix added
# ("compute capacity in H100-equivalents") is backed by ~24 chunks, so a floor above
# that would flag a claim the corpus demonstrably answers questions from.
DEFAULT_MIN_SUPPORT = 20


# --------------------------------------------------------------------------- #
# Corpus facts (the derivable half)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CorpusFacts:
    """Counts read straight off chunk metadata; the provenance half is a render of this.

    Shares are held as raw chunk counts rather than percentages so the pure renderer
    owns all the rounding, and a caller that wants different phrasing has the numbers.
    """

    chunks: int
    documents: int
    categories: tuple[tuple[str, int], ...] = ()
    source_types: tuple[tuple[str, int], ...] = ()
    publishers: tuple[tuple[str, int], ...] = ()
    distinct_publishers: int = 0
    year_low: str = ""
    year_high: str = ""
    dated_chunks: int = 0
    notes: list[str] = field(default_factory=list)


def _share(count: int, total: int) -> str:
    """Percentage of the corpus, as a whole number -- prompt prose, not a report."""
    if total <= 0:
        return "0%"
    return f"{round(100 * count / total)}%"


def _join(parts: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c`` -- the Oxford-comma-free serial join."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def describe_provenance(facts: CorpusFacts, *, top_publishers: int = 5) -> str:
    """Render the derivable half of the description. Pure.

    Proportions are stated rather than implied. The string this replaces said "published
    mainly ... by management consultancies (e.g. McKinsey, BCG, Bain, Deloitte, EY),
    industry associations, academic and think-tank groups ... and government and
    regulatory bodies" -- leading with the source type that is 10% of the corpus and
    trailing the one that is 53%. A router weighing "can this corpus answer a question
    about bank capital ratios?" is reading that order as a signal.
    """
    bits: list[str] = []
    if facts.categories:
        sectors = _join([f"{name} ({_share(n, facts.chunks)})" for name, n in facts.categories])
        bits.append(f"across {len(facts.categories)} sectors -- {sectors}")
    if facts.year_low and facts.year_high:
        bits.append(f"published mostly {facts.year_low}-{facts.year_high}")
    if facts.source_types:
        sources = _join([f"{name} ({_share(n, facts.chunks)})" for name, n in facts.source_types])
        bits.append(f"by {sources} publishers")
    if facts.publishers:
        names = _join([name for name, _ in facts.publishers[:top_publishers]])
        bits.append(f"the largest of {facts.distinct_publishers} sources being {names}")
    head = (
        f"{facts.documents} industry and market-research reports "
        f"({facts.chunks:,} indexed passages)"
    )
    return f"{head} {', '.join(bits)}" if bits else head


def describe_fact_kinds(kinds: Sequence[FactKind] = FACT_KINDS) -> str:
    """Render the fact-kind clause from the claim table. Pure.

    Rendered from ``FACT_KINDS`` rather than carried as its own prose, so the kinds the
    router is *told about* and the kinds ``--verify`` *checks* cannot drift apart -- one
    list, two consumers.
    """
    return f"the reports are dense with {_join([kind.label for kind in kinds])}"


def propose_description(facts: CorpusFacts, kinds: Sequence[FactKind] = FACT_KINDS) -> str:
    """The COMPLETE description: derived provenance + the fact-kind clause. Pure.

    This is the whole string a user pastes. Printing only the provenance half was the
    original design and it was a trap -- the half that is *derived* is not the half that
    is *claimed*, and pasting provenance alone silently drops every fact kind, which is
    exactly the 2026-08-25 regression rebuilt by hand.
    """
    return f"{describe_provenance(facts)}; {describe_fact_kinds(kinds)}"


def _client(settings: Settings) -> MilvusClient:
    return MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)


def _scan(client: MilvusClient, collection: str, fields: Sequence[str]) -> list[dict[str, Any]]:
    """Every row's scalar fields, paged.

    Milvus has no ``GROUP BY`` and no ``percentile_disc``: it is a vector database, not
    an analytics one. So the aggregation happens here instead, over a full scan. At this
    corpus size (~38k rows, a handful of short scalar fields) that is a couple of seconds
    and a few MB -- cheaper than keeping a second store alive to run ``GROUP BY`` on.
    """
    rows: list[dict[str, Any]] = []
    iterator = client.query_iterator(
        collection_name=collection, filter="", output_fields=list(fields), batch_size=2000
    )
    try:
        while True:
            batch = iterator.next()
            if not batch:
                break
            rows.extend(batch)
    finally:
        iterator.close()
    return rows


def read_corpus_facts(settings: Settings, collection: str = "") -> CorpusFacts:
    """Read the provenance half off the Milvus collection's scalar fields."""
    client = _client(settings)
    name = collection or settings.milvus_collection
    chunks = int(client.query(name, filter="", output_fields=["count(*)"])[0]["count(*)"])
    rows = _scan(client, name, ("category", "source_type", "publisher", "source", "published_date"))

    def tally(key: str) -> tuple[tuple[str, int], ...]:
        counts = Counter(str(r[key]) for r in rows if r.get(key))
        return tuple(counts.most_common())

    years = sorted(str(r["published_date"])[:4] for r in rows if r.get("published_date"))
    notes: list[str] = []
    year_low = year_high = ""
    if years:
        # The percentile range, not min/max: this corpus carries a handful of 2000/2003
        # chunks that would render as "published mostly 2000-2026" and tell the router
        # almost nothing. p05-p95 describes where the reports actually are.
        year_low, year_high = years[int(0.05 * len(years))], years[int(0.95 * len(years))]
    if chunks and len(years) < chunks:
        missing = chunks - len(years)
        notes.append(
            f"{missing:,} of {chunks:,} chunks ({_share(missing, chunks)}) carry no "
            f"published_date; the year range describes the {len(years):,} that do."
        )

    return CorpusFacts(
        chunks=chunks,
        documents=len({str(r["source"]) for r in rows if r.get("source")}),
        categories=tally("category"),
        source_types=tally("source_type"),
        publishers=tally("publisher"),
        distinct_publishers=len({str(r["publisher"]) for r in rows if r.get("publisher")}),
        year_low=year_low,
        year_high=year_high,
        dated_chunks=len(years),
        notes=notes,
    )


def _case_variants(term: str) -> list[str]:
    """The casings a probe should match.

    Milvus ``like`` is **case-sensitive**; Postgres ``ILIKE`` was not. Probing only the
    lowercase form under-counts -- "incident" finds 318 chunks where the case-insensitive
    count is 359. OR-ing lower/Title/UPPER recovers exactly that 359, so the support
    numbers stay comparable to the ones this tool reported when it read Postgres.
    """
    return list(dict.fromkeys([term.lower(), term.title(), term.upper(), term]))


def measure_support(
    settings: Settings,
    kinds: Sequence[FactKind] = FACT_KINDS,
    collection: str = "",
) -> dict[str, int]:
    """Chunks whose text matches any probe, per fact kind.

    Server-side in Milvus: one ``count(*)`` per kind with every probe *and* every casing
    OR-ed together, so a kind is supported if any of its phrasings lands in any casing --
    they are synonyms for one claim, not separate claims.
    """
    client = _client(settings)
    name = collection or settings.milvus_collection
    support: dict[str, int] = {}
    for kind in kinds:
        terms = [v for probe in kind.probes for v in _case_variants(probe)]
        expr = " or ".join(f'text like "%{term}%"' for term in dict.fromkeys(terms))
        support[kind.label] = int(
            client.query(name, filter=expr, output_fields=["count(*)"])[0]["count(*)"]
        )
    return support


def unsupported_claims(
    support: Mapping[str, int], min_support: int = DEFAULT_MIN_SUPPORT
) -> tuple[str, ...]:
    """Fact kinds the corpus does not back, in the order they were measured. Pure.

    A kind missing from ``support`` counts as unsupported rather than being skipped --
    the same rule P0-4's gate uses for a missing axis. "Not measured" must not read as
    "fine", or the check rots the moment a probe fails to run.
    """
    return tuple(kind.label for kind in FACT_KINDS if support.get(kind.label, 0) < min_support)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
_RULE = "=" * 78


def _banner(title: str) -> list[str]:
    return [_RULE, title, _RULE]


def render_provenance(facts: CorpusFacts) -> str:
    """The complete proposed description, ready to paste, plus caveats."""
    out = _banner("PROPOSED DESCRIPTION -- copy everything between the dashed lines")
    out.append("-" * 78)
    out.append(propose_description(facts))
    out.append("-" * 78)
    out.extend(f"\n  note: {note}" for note in facts.notes)
    out.append("\n  Paste into _DEFAULT_KB_DESCRIPTION in src/industryiq/config.py, or set")
    out.append("  CHAT_KB_DESCRIPTION in .env to override without a code change. Then run:")
    out.append("    python benchmarks/run_agent_benchmark.py --route-only --gate \\")
    out.append("        --thresholds benchmarks/thresholds_routing.json")
    return "\n".join(out)


def render_support(support: Mapping[str, int], min_support: int) -> str:
    """The per-claim support table, and what it does and does not prove."""
    out = _banner(f"FACT-KIND SUPPORT (claimed vs. corpus; floor {min_support} chunks)")
    width = max(len(kind.label) for kind in FACT_KINDS)
    for kind in FACT_KINDS:
        n = support.get(kind.label, 0)
        mark = "ok " if n >= min_support else "!! "
        out.append(f"  {mark}{kind.label:<{width}}  {n:>7,} chunks")
    missing = unsupported_claims(support, min_support)
    out.append("")
    if missing:
        out.append(f"  UNSUPPORTED: {', '.join(missing)}")
        out.append("  The description promises these; the corpus does not back them.")
    else:
        out.append("  Every claimed fact kind is backed by the corpus.")
    out.append("")
    out.append("  This checks OVER-claiming only. A fact kind the corpus holds and the")
    out.append("  description omits is invisible here by construction -- catch that with")
    out.append("  run_agent_benchmark.py --route-only (see the module docstring).")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derive", action="store_true", help="Provenance clause only.")
    parser.add_argument("--verify", action="store_true", help="Fact-kind support only.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero when a claimed fact kind is unsupported (for CI).",
    )
    parser.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    parser.add_argument(
        "--collection", default="", help="Milvus collection; defaults to MILVUS_COLLECTION."
    )
    args = parser.parse_args(argv)

    # Neither flag given means both, so the bare command does the useful thing.
    do_derive = args.derive or not args.verify
    do_verify = args.verify or not args.derive

    settings = get_settings()
    try:
        facts = read_corpus_facts(settings, args.collection) if do_derive else None
        support = measure_support(settings, FACT_KINDS, args.collection) if do_verify else None
    except Exception as exc:  # noqa: BLE001 -- an ops tool should say what it could not reach
        print(
            f"could not read the Milvus collection "
            f"{args.collection or settings.milvus_collection!r} at {settings.milvus_uri}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2

    sections = []
    if facts is not None:
        sections.append(render_provenance(facts))
    if support is not None:
        sections.append(render_support(support, args.min_support))
    print("\n\n".join(sections))

    if args.check and support is not None and unsupported_claims(support, args.min_support):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
