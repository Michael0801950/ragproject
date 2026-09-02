"""Quality floors: turn a benchmark summary into a pass/fail CI verdict.

The benchmarks already *measure* answer quality -- ``judge.py`` scores every graded
answer on ``correctness`` / ``groundedness`` / ``citation``, and the agent runner adds
routing accuracy on top. What was missing is the step that makes those numbers bite: a
floor, and a non-zero exit when a run falls through it. Without that, a prompt or model
change that quietly degrades answers ships, and the regression is only noticed later by
reading two JSON files side by side.

Deliberately **no new port and no I/O** -- the verifier already exists (``judge.py``);
this is the thin arithmetic layer over its output, so it stays a pure function of a
summary dict plus a frozen :class:`Thresholds`. That purity is what lets CI test the
gate itself offline, with no provider and no live store, even though producing a real
summary needs both.

Two rules shape the semantics, and both are chosen to fail loudly rather than quietly:

* **A gated axis that is missing from the summary FAILS.** If you ask for a
  groundedness floor and the run judged nothing -- ``--no-judge``, every query errored,
  no ``gold_needles`` -- then the gate has no evidence, and "no evidence" must not read
  as "passed". This is the failure mode that makes quality gates decorative.
* **Opting out is explicit.** ``None`` on an axis means *not gated*, written down in the
  threshold set rather than implied by an absent key.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

# Axes where a HIGHER number is better, mapped to the summary key they read.
_FLOOR_AXES = {
    "routing_accuracy": "routing_accuracy",
    "complex_recall": "complex_recall",
    "correctness": "correctness",
    "groundedness": "groundedness",
    "citation": "citation",
    "rag_hit_rate": "rag_hit_rate",
    # Per-tier, for the two axes that depend on the gold needles. See Thresholds.
    "correctness_retrieve": "correctness_retrieve",
    "correctness_complex": "correctness_complex",
    "rag_hit_rate_retrieve": "rag_hit_rate_retrieve",
    "rag_hit_rate_complex": "rag_hit_rate_complex",
}


@dataclass(frozen=True)
class Thresholds:
    """Minimum acceptable value per axis; ``None`` means that axis is not gated.

    Judge axes (``correctness`` / ``groundedness`` / ``citation``) are 1-5 means;
    ``routing_accuracy`` / ``complex_recall`` / ``rag_hit_rate`` are 0-1 rates.
    ``max_errors`` is the one *cap* rather than a floor -- a run that threw more than
    this many per-query exceptions is not a trustworthy measurement in the first place.
    """

    routing_accuracy: float | None = None
    complex_recall: float | None = None
    correctness: float | None = None
    groundedness: float | None = None
    citation: float | None = None
    rag_hit_rate: float | None = None
    # Per-tier variants of the two needle-dependent axes. ``correctness`` is judged
    # against the gold needles as its reference and ``rag_hit_rate`` is whether one was
    # retrieved, so both inherit whatever the needles inherit. ``groundedness`` and
    # ``citation`` judge the answer against the context it actually got, mean the same
    # thing on either tier, and stay global.
    correctness_retrieve: float | None = None
    correctness_complex: float | None = None
    rag_hit_rate_retrieve: float | None = None
    rag_hit_rate_complex: float | None = None
    max_errors: int | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> Thresholds:
        """Build from JSON (a ``--thresholds`` file), ignoring unknown keys loudly.

        CI should pin numbers in a file rather than in code, so a recalibration is a
        config commit and not a source change.
        """
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown threshold keys: {', '.join(unknown)}")
        return cls(**{key: raw[key] for key in known if key in raw})

    def gated_axes(self) -> tuple[str, ...]:
        """The axes this threshold set actually enforces."""
        return tuple(f.name for f in fields(self) if getattr(self, f.name) is not None)


# Provisional floors: **catastrophe detectors, not quality targets.** They are set to
# catch a broken deploy -- routing collapsing, the judge's scores falling off a cliff --
# not to police a few points of drift. Real floors come from a baseline paid run: take
# the observed summary, subtract a tolerance, and pin the numbers in a --thresholds
# file. Until that calibration happens, treat a pass here as "not obviously broken".
DEFAULT_THRESHOLDS = Thresholds(
    routing_accuracy=0.70,
    complex_recall=0.60,
    # correctness is gated on the RETRIEVE tier only -- not globally, and not on complex.
    # correctness is judged *against the gold needles* (the judge rubric is explicit that
    # it must not be excused by what was retrieved), so the axis means something only
    # where a needle reliably reaches the answer. On the retrieve tier it does. On the
    # complex tier retrieval happens inside planner-written subtasks and that has never
    # been characterised, so the number's meaning is unknown rather than known-bad.
    #
    # The global mean is not gated because it hid this entirely: the same run scored
    # retrieve 4.000 and complex 2.143, averaging to 2.917 and failing a 3.5 floor the
    # retrieve tier cleared comfortably.
    correctness_retrieve=3.5,
    # correctness_complex is deliberately NOT gated, and the reason is weaker than it
    # once read here: not "complex scores are noise" but "we do not yet know what they
    # mean". correctness is judged *against the gold needle* -- the judge rubric says so
    # explicitly -- so a needle the retrieval did not return forces a score of 1 whatever
    # the answer said. The 2026-08-29 run scored five complex queries at 1 and recorded
    # only scores, so whether those answers were bad or merely missing one figure is
    # unanswerable from the artifact. Runs record the answer text now; read it, then set
    # a floor from evidence rather than from an assumption about the cause.
    # groundedness and citation do not depend on the needles, so they stay global.
    groundedness=3.5,
    citation=3.0,
    max_errors=0,
)


@dataclass(frozen=True)
class GateFailure:
    """One axis that did not clear its threshold."""

    axis: str
    required: float
    observed: float | None  # None => the run never reported this axis
    reason: str

    def describe(self) -> str:
        if self.observed is None:
            return f"{self.axis}: NOT REPORTED by this run (required >= {self.required})"
        return f"{self.axis}: {self.observed} {self.reason} {self.required}"


@dataclass(frozen=True)
class GateResult:
    """The verdict over one summary: what was checked, and what failed."""

    passed: bool
    failures: tuple[GateFailure, ...] = ()
    checked: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()

    def report(self) -> str:
        """A human-readable block for the CI log."""
        head = "QUALITY GATE: PASS" if self.passed else "QUALITY GATE: FAIL"
        lines = [head, f"  checked: {', '.join(self.checked) or '(nothing)'}"]
        if self.skipped:
            lines.append(f"  not gated: {', '.join(self.skipped)}")
        lines.extend(f"  FAIL {failure.describe()}" for failure in self.failures)
        return "\n".join(lines)


def evaluate_gate(summary: Mapping[str, Any], thresholds: Thresholds) -> GateResult:
    """Check ``summary`` against ``thresholds``; a missing gated axis is a failure.

    Returns a :class:`GateResult` rather than raising or exiting, so the caller owns
    the process contract (the runner turns this into an exit code) and tests can assert
    on the verdict without trapping ``SystemExit``.
    """
    failures: list[GateFailure] = []
    checked: list[str] = []

    for axis, key in _FLOOR_AXES.items():
        floor = getattr(thresholds, axis)
        if floor is None:
            continue
        checked.append(axis)
        observed = summary.get(key)
        if not isinstance(observed, int | float):
            # Absent, or null because the run never populated it. No evidence is not
            # a pass -- see the module docstring.
            failures.append(GateFailure(axis, float(floor), None, "missing"))
        elif observed < floor:
            failures.append(GateFailure(axis, float(floor), float(observed), "<"))

    if thresholds.max_errors is not None:
        checked.append("max_errors")
        errors = summary.get("errors")
        if not isinstance(errors, int | float):
            failures.append(
                GateFailure("max_errors", float(thresholds.max_errors), None, "missing")
            )
        elif errors > thresholds.max_errors:
            failures.append(
                GateFailure("max_errors", float(thresholds.max_errors), float(errors), ">")
            )

    skipped = tuple(f.name for f in fields(thresholds) if getattr(thresholds, f.name) is None)
    return GateResult(
        passed=not failures,
        failures=tuple(failures),
        checked=tuple(checked),
        skipped=skipped,
    )
