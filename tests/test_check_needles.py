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

    def test_existing_but_unreachable_fails(self) -> None:
        """The distinction the old SOP missed, and what cost a $7.52 run.

        The fact is in the corpus and the needle resolves -- but the query's retrieval
        never returns it, so rag_hit is false and the judge grades the answer against
        something the answer never saw.
        """
        assert not finding(3, "no").ok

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
