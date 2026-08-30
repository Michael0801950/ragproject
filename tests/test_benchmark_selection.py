"""Query selection: the code that decides what a paid run spends money on.

``select_queries`` is the last thing that runs before a benchmark starts billing, so its
whole job is to be predictable *offline*. These tests are pure -- no provider, no store,
no network -- which is the point: the selection logic must be verifiable without paying
to observe it.

The rule worth reading twice is
:func:`test_an_unknown_exclude_id_raises_rather_than_excluding_nothing`. ``--only`` and
``--exclude`` fail in opposite directions, and only one of them can be allowed to fail
quietly.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import run_agent_benchmark as bench  # noqa: E402
from run_agent_benchmark import select_queries  # noqa: E402

QUERIES = [
    {"id": "simple-greeting", "expected_tier": "simple"},
    {"id": "retrieve-ai-incidents", "expected_tier": "retrieve", "gold_needles": ["233 in 2024"]},
    {"id": "retrieve-finance-outlook", "expected_tier": "retrieve"},
    {"id": "complex-overview-three", "expected_tier": "complex"},
    {"id": "probe-current-nvidia-keynote", "expected_tier": "complex"},
    {"id": "probe-current-mistral-headcount", "expected_tier": "complex"},
]


def ids(selected: list[dict[str, object]]) -> list[object]:
    return [q["id"] for q in selected]


class TestNoFilters:
    def test_everything_runs_when_nothing_is_narrowed(self) -> None:
        assert len(select_queries(QUERIES, None, None, None)) == len(QUERIES)

    def test_the_input_list_is_not_mutated(self) -> None:
        """A caller records `spec["queries"]` in the run config; narrowing must not edit it."""
        before = list(QUERIES)
        select_queries(QUERIES, "complex", None, 1, "probe-current-nvidia-keynote")
        assert QUERIES == before


class TestTierAndOnly:
    def test_tier_filters_by_expected_tier(self) -> None:
        assert ids(select_queries(QUERIES, "retrieve", None, None)) == [
            "retrieve-ai-incidents",
            "retrieve-finance-outlook",
        ]

    def test_several_tiers_are_comma_separated(self) -> None:
        assert len(select_queries(QUERIES, "simple,retrieve", None, None)) == 3

    def test_an_unknown_tier_selects_nothing(self) -> None:
        """The safe direction: the runner then exits before spending anything."""
        assert select_queries(QUERIES, "compex", None, None) == []

    def test_only_filters_by_id_after_tier(self) -> None:
        got = select_queries(
            QUERIES, "retrieve", "retrieve-ai-incidents,complex-overview-three", None
        )
        assert ids(got) == ["retrieve-ai-incidents"]  # complex-overview-three lost to --tier

    def test_limit_applies_last(self) -> None:
        assert ids(select_queries(QUERIES, "complex", None, 2)) == [
            "complex-overview-three",
            "probe-current-nvidia-keynote",
        ]


class TestExclude:
    def test_exclude_drops_named_ids(self) -> None:
        got = select_queries(
            QUERIES,
            None,
            None,
            None,
            "probe-current-nvidia-keynote,probe-current-mistral-headcount",
        )
        assert "probe-current-nvidia-keynote" not in ids(got)
        assert "probe-current-mistral-headcount" not in ids(got)
        assert len(got) == 4

    def test_an_unknown_exclude_id_raises_rather_than_excluding_nothing(self) -> None:
        """The asymmetry that justifies the whole flag.

        A typo in ``--only`` selects nothing, so the run exits before spending. A typo in
        ``--exclude`` would exclude nothing and spend *more* than asked -- on this query
        set, the difference is the three probe queries driving the full plan ->
        web-search -> synthesis path for no judged evidence. Failing loudly is the only
        safe behaviour when the mistake costs money.
        """
        with pytest.raises(ValueError, match="unknown query id"):
            select_queries(QUERIES, None, None, None, "probe-current-nvidia-keynot")

    def test_the_error_names_every_unknown_id(self) -> None:
        with pytest.raises(ValueError) as exc:
            select_queries(QUERIES, None, None, None, "nope-one,nope-two")
        assert "nope-one" in str(exc.value) and "nope-two" in str(exc.value)

    def test_exclude_is_validated_against_what_survived_earlier_filters(self) -> None:
        """Excluding something already removed by --tier is an error, not a no-op.

        It means the caller believes the run contains something it does not, and the
        cheapest moment to say so is before the first provider call.
        """
        with pytest.raises(ValueError, match="unknown query id"):
            select_queries(QUERIES, "retrieve", None, None, "probe-current-nvidia-keynote")

    def test_exclude_composes_with_tier(self) -> None:
        got = select_queries(QUERIES, "complex", None, None, "probe-current-nvidia-keynote")
        assert ids(got) == ["complex-overview-three", "probe-current-mistral-headcount"]

    def test_whitespace_around_ids_is_tolerated(self) -> None:
        got = select_queries(QUERIES, None, None, None, " probe-current-nvidia-keynote , ")
        assert "probe-current-nvidia-keynote" not in ids(got)

    def test_an_empty_exclude_is_a_no_op(self) -> None:
        assert len(select_queries(QUERIES, None, None, None, "")) == len(QUERIES)


class TestTheBaselineRecipe:
    """A baseline runs the whole set. This class pins that, and why.

    An earlier version of this file pinned the opposite -- a baseline that excluded the
    ``probe-current-*`` queries, on the reasoning that they carry no ``gold_needles`` and so
    spend the full plan/web-search/synthesis path for no judged evidence. That saves ~16% of
    a run and costs the two things below, which are worth more.
    """

    def test_a_baseline_narrows_nothing(self) -> None:
        assert select_queries(QUERIES, None, None, None) == QUERIES

    def test_the_probes_are_part_of_the_routing_denominator(self) -> None:
        """Excluding them makes ``routing_accuracy`` a different number under one name.

        The ``--route-only`` alarm runs the whole set. A baseline that drops three queries
        reports the same-named axis over a smaller denominator, and the two get compared
        eventually -- so the baseline keeps them.
        """
        probes = [q["id"] for q in QUERIES if str(q["id"]).startswith("probe-current-")]
        assert probes, "fixture must contain probes for this to mean anything"
        full = select_queries(QUERIES, None, None, None)
        narrowed = select_queries(QUERIES, None, None, None, ",".join(str(p) for p in probes))
        assert len(full) != len(narrowed)

    def test_excluding_still_works_for_ad_hoc_narrowing(self) -> None:
        """The flag's actual remaining job: drop one query without retyping the rest."""
        got = select_queries(QUERIES, None, None, None, "complex-overview-three")
        assert "complex-overview-three" not in ids(got)
        assert len(got) == len(QUERIES) - 1


class TestRunRecordIsDiagnosable:
    """A paid run must explain its own failures.

    The 2026-08-29 baseline cost $7.52 and recorded only scores. Five complex queries
    scored correctness=1 and the artifact could not say why -- whether retrieval never
    surfaced the fact, or surfaced it and the answer ignored it. Those are different
    bugs with different fixes, and telling them apart meant inferring from the needle
    text and then re-running retrieval by hand. These fields exist so the next failure
    costs nothing to diagnose.
    """

    def test_new_fields_default_so_the_golden_fixture_still_constructs(self) -> None:
        """``tests/test_benchmark_gate.py`` builds Records positionally with 11 args."""
        r = bench.Record("q", "simple", "simple", True, 0, 0, 1.0, 2.0, None, None, None)
        assert r.answer == ""
        assert r.sources == ()
        assert r.needles_found == ()

    def test_a_populated_record_carries_the_diagnosis(self) -> None:
        r = bench.Record(
            "q",
            "complex",
            "complex",
            True,
            3,
            0,
            10.0,
            100.0,
            False,
            None,
            None,
            "an answer that missed",
            (("Report A", "what came back instead"),),
            (),
        )
        assert r.answer == "an answer that missed"
        assert r.sources[0][0] == "Report A"

    def test_needles_found_distinguishes_the_two_failure_modes(self) -> None:
        """Empty needles_found + populated sources = retrieval never surfaced the fact.

        Populated needles_found + a low correctness score = it was retrieved and the
        answer did not use it. The 2026-08-29 run could not tell these apart at all.
        """
        retrieval_missed = bench.Record(
            "a",
            "complex",
            "complex",
            True,
            3,
            0,
            1.0,
            1.0,
            False,
            None,
            None,
            "answer",
            (("Report A", "unrelated text"),),
            (),
        )
        answer_ignored_it = bench.Record(
            "b",
            "complex",
            "complex",
            True,
            3,
            0,
            1.0,
            1.0,
            True,
            None,
            None,
            "answer",
            (("Report A", "USD 975 billion"),),
            ("USD 975 billion",),
        )
        assert retrieval_missed.needles_found == ()
        assert answer_ignored_it.needles_found == ("USD 975 billion",)
