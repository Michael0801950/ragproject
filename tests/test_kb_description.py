"""The KB-description tool -- pure, offline.

Reading the corpus needs a live Postgres, so what CI can run is the *arithmetic*: how
structured counts render into the routing prose, and the rule for calling a claimed fact
kind unsupported. Both are pure functions of a dataclass, the same split
``benchmarks/gate.py`` uses.

The load-bearing test here is :func:`test_every_claimed_fact_kind_is_in_the_description`
-- it ties the verifier's claim table to the string the router actually reads, so the
tool cannot end up checking claims the description never makes (or, worse, silently stop
checking one it does).
"""

import sys
from pathlib import Path

import pytest

# scripts/ isn't a package (it holds runnable tools, not importable modules); put it on
# the path the way tests/test_benchmark_gate.py does for benchmarks/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kb_description import (  # noqa: E402
    FACT_KINDS,
    CorpusFacts,
    describe_provenance,
    unsupported_claims,
)

from industryiq.config import get_settings  # noqa: E402

# A miniature corpus with the same *shape* as the real one: a dominant sector, a long
# tail, and a source-type mix whose largest member is not the one prose would reach for.
FACTS = CorpusFacts(
    chunks=1000,
    documents=40,
    categories=(("AI", 500), ("Finance", 300), ("Healthcare", 200)),
    source_types=(("government", 600), ("consultancy", 300)),
    publishers=(("imf.org", 400), ("hai.stanford.edu", 350), ("bcg.com", 250)),
    distinct_publishers=12,
    year_low="2020",
    year_high="2026",
    dated_chunks=900,
)


class TestDescribeProvenance:
    def test_states_size_sectors_years_and_sources(self) -> None:
        text = describe_provenance(FACTS)
        assert "40 industry and market-research reports" in text
        assert "1,000 indexed passages" in text
        assert "3 sectors" in text
        assert "published mostly 2020-2026" in text

    def test_shares_are_rendered_per_category(self) -> None:
        text = describe_provenance(FACTS)
        assert "AI (50%)" in text
        assert "Finance (30%)" in text
        assert "Healthcare (20%)" in text

    def test_source_types_lead_with_the_largest(self) -> None:
        """The bug this tool exists to stop, in miniature.

        The shipped description led with "management consultancies" -- 10% of the real
        corpus -- and trailed government at 53%. Order is a signal the router reads, so
        the renderer must follow the counts rather than a writer's mental model.
        """
        text = describe_provenance(FACTS)
        assert text.index("government (60%)") < text.index("consultancy (30%)")

    def test_uses_the_corpus_vocabulary_verbatim(self) -> None:
        """No label-mapping table: a new category flows through without an edit."""
        facts = CorpusFacts(
            chunks=10, documents=1, categories=(("EnergyTransition", 10),), source_types=()
        )
        assert "EnergyTransition (100%)" in describe_provenance(facts)

    def test_untagged_chunks_shrink_the_shares_rather_than_appearing(self) -> None:
        """Shares are over the whole corpus, so partial coverage tells the truth quietly.

        ``source_types`` here covers 900 of 1000 chunks; the rendered shares sum to 90%
        rather than being renormalised to 100% and over-claiming coverage.
        """
        text = describe_provenance(FACTS)
        assert "government (60%)" in text and "consultancy (30%)" in text
        assert "None" not in text

    def test_top_publishers_are_capped(self) -> None:
        text = describe_provenance(FACTS, top_publishers=2)
        assert "imf.org" in text and "hai.stanford.edu" in text
        assert "bcg.com" not in text
        assert "12 sources" in text

    def test_an_empty_corpus_renders_without_crashing(self) -> None:
        """An ops tool run against a fresh database should say so, not raise."""
        text = describe_provenance(CorpusFacts(chunks=0, documents=0))
        assert "0 industry and market-research reports" in text


class TestUnsupportedClaims:
    def _full(self, n: int = 100) -> dict[str, int]:
        return {kind.label: n for kind in FACT_KINDS}

    def test_a_well_supported_corpus_reports_nothing(self) -> None:
        assert unsupported_claims(self._full()) == ()

    def test_a_claim_under_the_floor_is_reported(self) -> None:
        support = self._full()
        support["safety and incident counts"] = 3
        assert unsupported_claims(support, min_support=20) == ("safety and incident counts",)

    def test_a_missing_claim_counts_as_unsupported(self) -> None:
        """ "Not measured" must not read as "fine" -- P0-4's missing-axis rule.

        If a probe fails to run, the claim drops out of the mapping entirely. Skipping
        it would let the check rot silently, which is the failure mode the gate next
        door was written to avoid.
        """
        support = self._full()
        del support["forecasts"]
        assert "forecasts" in unsupported_claims(support)

    def test_the_floor_is_inclusive(self) -> None:
        support = self._full()
        support["market sizes"] = 20
        assert unsupported_claims(support, min_support=20) == ()

    def test_results_follow_the_declared_order(self) -> None:
        """Report order is the table's, not the mapping's, so output is stable."""
        missing = unsupported_claims({}, min_support=1)
        assert list(missing) == [kind.label for kind in FACT_KINDS]


class TestClaimTableMatchesTheShippedDescription:
    def test_every_claimed_fact_kind_is_in_the_description(self) -> None:
        """The verifier must check what the router is actually told, and only that.

        ``FACT_KINDS`` mirrors the fact-kind half of ``_DEFAULT_KB_DESCRIPTION``. If the
        two drift, the tool reports "every claim is backed" while the router reads a
        promise nobody tested -- which is precisely the silent failure of 2026-08-25,
        rebuilt one level up. Matched on the distinctive head noun rather than the whole
        label, so rewording the description's connective tissue stays free.
        """
        description = get_settings().chat_kb_description.lower()
        for kind in FACT_KINDS:
            head = kind.label.split(" and ")[0].split(" ")[0]
            assert head in description, (
                f"FACT_KINDS claims {kind.label!r} but the description never mentions "
                f"{head!r}; the verifier would be checking a claim the router is not told."
            )

    def test_every_fact_kind_declares_at_least_one_probe(self) -> None:
        for kind in FACT_KINDS:
            assert kind.probes, f"{kind.label} has no probe; it would always read as unsupported"

    @pytest.mark.parametrize("kind", FACT_KINDS, ids=lambda k: k.label)
    def test_probes_are_lowercase(self, kind: object) -> None:
        """Probes are matched with ILIKE, so case in the table is a false affordance."""
        for probe in kind.probes:  # type: ignore[attr-defined]
            assert probe == probe.lower()
