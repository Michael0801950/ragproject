"""Cost arithmetic: exact token counts, hand-maintained rates, no silent zeros.

The point of pricing a run from measured usage is that the *tokens* stop being a
guess. The *rates* cannot stop being a guess -- no API reports them -- so the tests
that matter here are the ones about what happens when the rate table is wrong or
incomplete: an unknown model must withhold the dollar figure rather than price itself
at zero, because a total that quietly shrinks is worse than one that says it is
partial.

Pure and offline, like ``gate.py``'s suite next door: no provider, no key, no network.
"""

import sys
from pathlib import Path

import pytest

from industryiq.core.usage import UsageSnapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import cost as cost_lib  # noqa: E402
from run_agent_benchmark import select_queries as cost_lib_select  # noqa: E402


def snap(calls: int = 1, inp: int = 0, out: int = 0, searches: int = 0) -> UsageSnapshot:
    return UsageSnapshot(
        calls=calls, input_tokens=inp, output_tokens=out, web_search_requests=searches
    )


def test_a_known_model_prices_input_and_output_separately() -> None:
    # Sonnet 4.6: $3/Mtok in, $15/Mtok out. 1M in + 1M out = 3 + 15.
    assert cost_lib.cost_of(snap(inp=1_000_000, out=1_000_000), "claude-sonnet-4-6") == 18.0


def test_the_judge_model_is_priced_higher_than_the_chat_model() -> None:
    # Not a tautology: the run pools nothing, precisely so the pricier judge cannot be
    # billed at the chat model's rate.
    usage = snap(inp=1_000_000, out=1_000_000)
    assert cost_lib.cost_of(usage, "claude-opus-4-8") > cost_lib.cost_of(  # type: ignore[operator]
        usage, "claude-sonnet-4-6"
    )


def test_server_side_searches_cost_money_on_top_of_their_tokens() -> None:
    # $10 per 1,000 searches. This is the charge that appears in no token total, so a
    # run with web_search would otherwise under-report itself.
    tokens_only = cost_lib.cost_of(snap(inp=1000, out=100), "claude-sonnet-4-6")
    with_searches = cost_lib.cost_of(snap(inp=1000, out=100, searches=50), "claude-sonnet-4-6")
    # approx because the token half is a float sum, not because the fee is fuzzy.
    assert with_searches - tokens_only == pytest.approx(0.5)  # type: ignore[operator]


def test_cached_input_is_still_charged_something() -> None:
    # Priced at the plain input rate today (nothing sets cache_control). The guard is
    # that it is not silently free -- see cost_of's docstring for when this must grow
    # real cache rates.
    cached = UsageSnapshot(calls=1, cache_read_tokens=1_000_000)
    assert cost_lib.cost_of(cached, "claude-sonnet-4-6") == 3.0


def test_a_bedrock_model_id_resolves_to_the_same_price() -> None:
    assert cost_lib.rates_for("us.anthropic.claude-sonnet-4-6") == cost_lib.rates_for(
        "claude-sonnet-4-6"
    )


def test_an_unknown_model_withholds_the_price_rather_than_inventing_one() -> None:
    assert cost_lib.rates_for("claude-something-unreleased") is None
    assert cost_lib.cost_of(snap(inp=999_999), "claude-something-unreleased") is None


def test_an_unpriced_model_is_named_instead_of_shrinking_the_total() -> None:
    # The failure this prevents: the rate table goes stale, a model drops out of it,
    # and the run reports a total that looks fine and is too low.
    summary = cost_lib.summarize_cost(
        {
            "claude-sonnet-4-6": snap(inp=1_000_000),
            "claude-from-the-future": snap(inp=1_000_000),
        }
    )
    assert summary["total_usd"] == 3.0
    assert summary["unpriced_models"] == ["claude-from-the-future"]
    assert summary["per_model"]["claude-from-the-future"]["usd"] is None
    assert summary["per_model"]["claude-from-the-future"]["input_tokens"] == 1_000_000


def test_a_model_that_made_no_calls_is_omitted() -> None:
    # --no-judge leaves an empty judge recorder; reporting it as a $0 line implies a
    # judged run that cost nothing.
    summary = cost_lib.summarize_cost(
        {"claude-sonnet-4-6": snap(inp=1000), "claude-opus-4-8": UsageSnapshot()}
    )
    assert list(summary["per_model"]) == ["claude-sonnet-4-6"]


def test_the_breakdown_survives_json() -> None:
    import json

    summary = cost_lib.summarize_cost({"claude-sonnet-4-6": snap(inp=1000, out=100, searches=2)})
    assert json.loads(json.dumps(summary))["per_model"]["claude-sonnet-4-6"]["web_searches"] == 2


# --- narrowing a run before spending on it ----------------------------------------


def test_tier_filter_drops_the_expensive_tier() -> None:
    # ~80% of a full run's cost is the complex tier, and no complex query carries
    # gold_needles -- so a question about answer quality can skip it entirely.
    qs = [
        {"id": "a", "expected_tier": "simple"},
        {"id": "b", "expected_tier": "retrieve"},
        {"id": "c", "expected_tier": "complex"},
    ]
    kept = cost_lib_select(qs, "simple,retrieve", None, None)
    assert [q["id"] for q in kept] == ["a", "b"]


def test_filters_apply_in_a_fixed_order() -> None:
    # tier, then only, then limit -- so a recorded config replays exactly.
    qs = [{"id": str(i), "expected_tier": "retrieve"} for i in range(5)]
    assert [q["id"] for q in cost_lib_select(qs, "retrieve", "1,2,3", 2)] == ["1", "2"]


def test_an_unmatched_filter_selects_nothing_rather_than_everything() -> None:
    # The failure that matters: a typo in --tier silently running (and paying for)
    # the full set. main() turns the empty list into an exit, before any spend.
    qs = [{"id": "a", "expected_tier": "retrieve"}]
    assert cost_lib_select(qs, "retreive", None, None) == []


def test_no_filters_means_the_whole_set() -> None:
    qs = [{"id": "a", "expected_tier": "retrieve"}]
    assert cost_lib_select(qs, None, None, None) == qs
