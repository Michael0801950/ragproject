"""The needle checker's pure logic -- offline.

Reaching the corpus needs Milvus and reaching *retrieval* costs a provider call, so what
CI can run is the decision rules: what counts as a failure, and how a planner node's
opaque ``inputs`` dict becomes the text it retrieved on.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_needles import MAX_CHUNKS, Finding, subquestions  # noqa: E402


def finding(chunks: int, reach: str) -> Finding:
    return Finding("q", "retrieve", "$1 billion", chunks, reach)


class TestWhatCountsAsAFailure:
    def test_a_distinctive_reachable_needle_passes(self) -> None:
        assert finding(3, "yes").ok

    def test_a_needle_absent_from_the_corpus_fails(self) -> None:
        assert not finding(0, "no").ok

    def test_a_generic_needle_fails(self) -> None:
        """The bare string '233' matched 228 of 38,434 chunks, incl. a NIST line number."""
        assert not finding(MAX_CHUNKS + 1, "yes").ok

    def test_existing_but_unreachable_is_reported_not_failed(self) -> None:
        """Unreachability is ambiguous, so it warns rather than gates.

        It means either the needle answers a different question, or the system genuinely
        fails to retrieve the right answer. Failing the needle would invite re-anchoring
        onto whatever retrieval happened to return -- grading to the curve, which destroys
        the benchmark's ability to detect the regression it exists for.
        `retrieve-finance-outlook` is the live example: its needle is correct and
        retrieval returns agricultural economics for a banking question.
        """
        assert finding(3, "no").ok

    def test_unknown_reachability_does_not_fail(self) -> None:
        """Complex needles are undecidable without a plan; that is not a failure."""
        assert finding(3, "unknown (pass --run)").ok


class TestSubquestions:
    def test_it_reads_the_text_a_corpus_node_retrieved_on(self) -> None:
        plan = [
            {
                "capability": "industry_analysis",
                "inputs": {"industry": "AI", "question": "What is the AI market size?"},
            }
        ]
        assert "What is the AI market size?" in subquestions(plan)

    def test_web_search_nodes_are_skipped(self) -> None:
        """They retrieve nothing from the corpus, so a corpus needle cannot come from them."""
        plan = [{"capability": "web_search", "inputs": {"query": "latest chip rules"}}]
        assert subquestions(plan) == []

    def test_non_string_inputs_are_ignored(self) -> None:
        """``inputs`` is opaque -- only the chosen capability knows its shape."""
        plan = [{"capability": "industry_analysis", "inputs": {"k": 8, "q": "AI market"}}]
        assert subquestions(plan) == ["AI market"]

    def test_a_missing_inputs_dict_does_not_raise(self) -> None:
        assert subquestions([{"capability": "industry_analysis"}]) == []


class TestExternalFacts:
    """Facts researched once from outside the corpus, for the current-events half.

    They join the judge's REFERENCE and nothing else. `web_search` returns
    {source, title} with no page text, so nothing could ever match them in retrieved
    context -- which is why they are a separate field rather than more gold_needles:
    as needles they would fail the corpus check and drag rag_hit to zero.
    """

    def test_the_judge_reference_joins_corpus_needles_and_external_facts(self) -> None:
        q = {"gold_needles": ["USD 975 billion"], "gold_external_facts": ["BIS eased controls"]}
        reference = " / ".join(
            [*(q.get("gold_needles") or []), *(q.get("gold_external_facts") or [])]
        )
        assert reference == "USD 975 billion / BIS eased controls"

    def test_a_query_with_only_external_facts_is_still_judged(self) -> None:
        """No corpus needle is not a reason to leave an answer ungraded."""
        q: dict[str, list[str]] = {"gold_external_facts": ["the EU began enforcing on 2 Aug 2026"]}
        reference = " / ".join(
            [*(q.get("gold_needles") or []), *(q.get("gold_external_facts") or [])]
        )
        assert reference

    def test_external_facts_are_not_corpus_needles(self) -> None:
        """The shipped set keeps them apart, so the corpus checker never sees them."""
        import json
        from pathlib import Path

        spec = json.loads(
            (Path(__file__).resolve().parents[1] / "benchmarks/agent_queries.json").read_text(
                encoding="utf-8"
            )
        )
        for q in spec["queries"]:
            overlap = set(q.get("gold_needles") or []) & set(q.get("gold_external_facts") or [])
            assert not overlap, f"{q['id']}: a fact cannot be both corpus-verified and external"
