"""The CI quality gate -- pure, offline.

Producing a real benchmark summary needs a paid provider and a live store, so the
gate's *arithmetic* is what CI can actually run. These tests pin two things:

* :func:`gate.evaluate_gate` -- the pass/fail rules, especially that a gated axis the
  run never reported **fails** rather than silently passing. That single rule is the
  difference between a gate and a decoration.
* :func:`run_agent_benchmark.summarize` over a frozen set of ``Record`` s (the golden
  fixture) -- so a change to the aggregation shows up here, offline, instead of being
  discovered by comparing two paid runs by eye.
"""

import dataclasses
import sys
from pathlib import Path

# The benchmarks dir isn't a package (runners do a bare ``import metrics``); put it on
# the path the same way so ``import gate`` resolves here too.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import gate  # noqa: E402
import pytest  # noqa: E402
import run_agent_benchmark as bench  # noqa: E402
from judge import JudgeVerdict  # noqa: E402

# A summary that clears DEFAULT_THRESHOLDS on every axis.
HEALTHY = {
    "queries": 20,
    "errors": 0,
    "routing_accuracy": 0.9,
    "complex_recall": 0.8,
    "judged": 10,
    "correctness": 4.2,
    # The gated one since 2026-08-29: correctness is floored per tier, on retrieve only.
    # The global mean above is still reported, and deliberately no longer gates -- it
    # mixes two tiers whose measurements mean different things.
    "correctness_retrieve": 4.2,
    "correctness_complex": 2.1,
    "groundedness": 4.5,
    "citation": 4.0,
}


# --- the pass/fail rules ----------------------------------------------------------


def test_a_healthy_summary_passes() -> None:
    result = gate.evaluate_gate(HEALTHY, gate.DEFAULT_THRESHOLDS)
    assert result.passed
    assert result.failures == ()


def test_one_axis_below_its_floor_fails_and_names_itself() -> None:
    result = gate.evaluate_gate({**HEALTHY, "groundedness": 2.1}, gate.DEFAULT_THRESHOLDS)
    assert not result.passed
    assert [f.axis for f in result.failures] == ["groundedness"]
    assert result.failures[0].observed == 2.1


def test_a_missing_gated_axis_fails_rather_than_passing_silently() -> None:
    # The failure mode that makes quality gates decorative: --no-judge, or every query
    # erroring, leaves the judge axes absent. No evidence must not read as "passed".
    without_judge = {key: value for key, value in HEALTHY.items() if key != "groundedness"}
    result = gate.evaluate_gate(without_judge, gate.DEFAULT_THRESHOLDS)
    assert not result.passed
    failure = next(f for f in result.failures if f.axis == "groundedness")
    assert failure.observed is None
    assert "NOT REPORTED" in failure.describe()


def test_a_null_axis_counts_as_missing() -> None:
    # summarize() emits complex_recall=None when no complex query was graded.
    result = gate.evaluate_gate({**HEALTHY, "complex_recall": None}, gate.DEFAULT_THRESHOLDS)
    assert not result.passed


def test_an_ungated_axis_is_never_checked() -> None:
    only_routing = gate.Thresholds(routing_accuracy=0.5)
    result = gate.evaluate_gate({"routing_accuracy": 0.9}, only_routing)
    assert result.passed
    assert result.checked == ("routing_accuracy",)
    assert "groundedness" in result.skipped


def test_errors_are_a_cap_not_a_floor() -> None:
    cap = gate.Thresholds(max_errors=0)
    assert gate.evaluate_gate({**HEALTHY, "errors": 3}, cap).passed is False
    assert gate.evaluate_gate({**HEALTHY, "errors": 0}, cap).passed is True


def test_a_value_exactly_on_the_floor_passes() -> None:
    assert gate.evaluate_gate({"correctness": 3.5}, gate.Thresholds(correctness=3.5)).passed


def test_thresholds_from_mapping_rejects_a_typo() -> None:
    # A misspelled key in a CI thresholds file would otherwise silently gate nothing.
    with pytest.raises(ValueError, match="groundness"):
        gate.Thresholds.from_mapping({"groundness": 4.0})


def test_thresholds_from_mapping_round_trips_known_keys() -> None:
    loaded = gate.Thresholds.from_mapping({"correctness": 4.0, "max_errors": 2})
    assert loaded.correctness == 4.0
    assert loaded.max_errors == 2
    assert loaded.groundedness is None


def test_the_report_names_every_failure() -> None:
    result = gate.evaluate_gate(
        {**HEALTHY, "correctness": 1.0, "citation": 1.0}, gate.DEFAULT_THRESHOLDS
    )
    report = result.report()
    assert "QUALITY GATE: FAIL" in report
    assert "correctness" in report and "citation" in report


# --- the golden fixture over the real aggregation ---------------------------------


def _verdict(correctness: int, groundedness: int, citation: int) -> JudgeVerdict:
    return JudgeVerdict(
        context_sufficient=True,
        correctness=correctness,
        groundedness=groundedness,
        citation=citation,
        rationale="fixture",
    )


def _golden_records() -> list[bench.Record]:
    """A frozen mix: right/wrong routing across all three tiers, two judged answers.

    The field after ``fan_out`` is ``trimmed`` -- how many subtasks the node budget
    dropped. q4 is the one plan the budget bound on, by 2.
    """
    return [
        bench.Record("q1", "simple", "simple", True, 0, 0, 10.0, 100.0, None, None, None),
        bench.Record(
            "q2", "retrieve", "retrieve", True, 0, 0, 12.0, 200.0, True, _verdict(5, 4, 4), None
        ),
        bench.Record(
            "q3", "retrieve", "complex", False, 3, 0, 11.0, 900.0, False, _verdict(2, 3, 2), None
        ),
        bench.Record("q4", "complex", "complex", True, 4, 2, 13.0, 1100.0, None, None, None),
        bench.Record("q5", "complex", "retrieve", False, 0, 0, 9.0, 210.0, None, None, None),
        bench.Record("q6", "complex", "", False, 0, 0, 0.0, 0.0, None, None, "boom"),
    ]


def test_summarize_matches_the_golden_fixture() -> None:
    summary = bench.summarize(_golden_records())
    assert summary["queries"] == 6
    assert summary["errors"] == 1
    # 3 of the 5 non-error rows routed correctly.
    assert summary["routing_accuracy"] == 0.6
    # complex expected on q4/q5 (q6 errored and is excluded); 1 of 2 landed.
    assert summary["complex_recall"] == 0.5
    assert summary["per_expected_tier"]["retrieve"] == {"n": 2, "accuracy": 0.5}
    # q3 and q4 landed on complex; only q4's plan was trimmed, by 2 subtasks. This is
    # what says whether AGENT_MAX_PLAN_NODES is binding, and at what cost in coverage.
    assert summary["complex_trimmed_queries"] == 1
    assert summary["complex_trimmed_subtasks"] == 2


def test_summarize_promotes_all_three_judge_axes() -> None:
    # These were computed by the judge and dropped before the gate existed; the gate
    # cannot floor what the summary does not carry.
    summary = bench.summarize(_golden_records())
    assert summary["judged"] == 2
    assert summary["correctness"] == 3.5  # (5 + 2) / 2
    assert summary["groundedness"] == 3.5  # (4 + 3) / 2
    assert summary["citation"] == 3.0  # (4 + 2) / 2


def test_the_runner_exposes_the_gate_flags() -> None:
    # The gate is only real if main() is actually wired to it -- an earlier revision
    # parsed --gate and then ignored it, and every unit test still passed.
    args = bench.parse_args(["--gate", "--grounding", "deterministic"])
    assert args.gate is True
    assert args.grounding == "deterministic"
    assert args.thresholds is None
    source = Path(bench.__file__).read_text(encoding="utf-8")
    assert "if not args.gate:" in source  # the branch main() takes
    assert "return 0 if result.passed else 1" in source  # the non-zero exit


def test_the_golden_summary_is_gated_end_to_end() -> None:
    # The fixture is deliberately mediocre: it must fail the default floors, so this
    # test would catch a gate that silently stopped failing.
    summary = bench.summarize(_golden_records())
    result = gate.evaluate_gate(summary, gate.DEFAULT_THRESHOLDS)
    assert not result.passed
    assert {f.axis for f in result.failures} >= {"routing_accuracy", "complex_recall", "max_errors"}


class TestPerTierJudgedAxes:
    """correctness is gated where its meaning is established, and not where it is not.

    This narrows the gate, and a narrowing that makes a previously-failing run pass has to
    justify itself. The justification is that correctness is judged *against the gold
    needles* -- the judge rubric forbids excusing it by what was retrieved -- so the axis
    means something only where a needle reliably reaches the answer. On the retrieve tier
    it does. On the complex tier, retrieval happens inside planner-written subtasks and has
    never been characterised, so a complex score's meaning is unknown.

    Unknown is the operative word, and it is deliberately weaker than what an earlier
    version of this docstring claimed. The 2026-08-29 run scored five complex queries at 1
    and recorded only scores, so whether those answers were bad or merely missing one
    figure cannot be recovered from it. Runs record answer text now; read it, then set a
    floor from evidence.

    The cost is real either way: the complex path is ungated on quality until then.
    """

    def test_the_retrieve_tier_is_gated(self) -> None:
        summary = {
            "routing_accuracy": 1.0,
            "complex_recall": 1.0,
            "groundedness": 5.0,
            "citation": 5.0,
            "correctness_retrieve": 2.0,
            "errors": 0,
        }
        result = gate.evaluate_gate(summary, gate.DEFAULT_THRESHOLDS)
        assert not result.passed
        assert any(f.axis == "correctness_retrieve" for f in result.failures)

    def test_the_complex_tier_is_not_gated(self) -> None:
        """A dire complex score must not fail the run while its measurement is unsound."""
        summary = {
            "routing_accuracy": 1.0,
            "complex_recall": 1.0,
            "groundedness": 5.0,
            "citation": 5.0,
            "correctness_retrieve": 5.0,
            "correctness_complex": 1.0,
            "rag_hit_rate_complex": 0.0,
            "errors": 0,
        }
        assert gate.evaluate_gate(summary, gate.DEFAULT_THRESHOLDS).passed

    def test_the_global_correctness_mean_no_longer_gates(self) -> None:
        """It mixes two tiers that measure different things; that is what hid the story."""
        assert gate.DEFAULT_THRESHOLDS.correctness is None
        assert "correctness" not in gate.DEFAULT_THRESHOLDS.gated_axes()

    def test_a_missing_retrieve_score_still_fails(self) -> None:
        """The missing-axis rule survives the split -- no evidence is not a pass."""
        summary = {
            "routing_accuracy": 1.0,
            "complex_recall": 1.0,
            "groundedness": 5.0,
            "citation": 5.0,
            "errors": 0,
        }
        result = gate.evaluate_gate(summary, gate.DEFAULT_THRESHOLDS)
        assert not result.passed
        assert any(f.axis == "correctness_retrieve" for f in result.failures)

    def test_complex_can_be_re_gated_when_p1_12_lands(self) -> None:
        """The dial exists and is merely off, so restoring it is a threshold change."""
        strict = dataclasses.replace(gate.DEFAULT_THRESHOLDS, correctness_complex=3.5)
        summary = {
            "routing_accuracy": 1.0,
            "complex_recall": 1.0,
            "groundedness": 5.0,
            "citation": 5.0,
            "correctness_retrieve": 5.0,
            "correctness_complex": 2.1,
            "errors": 0,
        }
        assert not gate.evaluate_gate(summary, strict).passed
