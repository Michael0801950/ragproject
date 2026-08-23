"""What a benchmark run cost, in dollars, from measured usage.

A paid run's price used to be a thing you reconstructed afterwards from the Anthropic
console, or estimated from call counts and assumed token sizes. Both are worse than
reading it off the run: the console lags and mixes in other traffic, and an estimate
that guesses output length is wrong by whatever factor the guess was wrong by.

Pure arithmetic over :class:`~industryiq.core.usage.UsageSnapshot`, deliberately with
no I/O and no provider import, so it can be unit-tested with no network and no key --
the same discipline as ``gate.py`` next door.

**The prices below are hand-maintained and will go stale.** They are Anthropic
first-party API list prices as of the date on each row; they are not read from any
API, because there is no endpoint that reports them. Treat a reported cost as an
estimate whose *token counts* are exact and whose *rates* are only as fresh as this
table. A model missing from the table reports tokens and no dollar figure, rather than
silently pricing it at zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from industryiq.core.usage import UsageSnapshot


@dataclass(frozen=True)
class Rates:
    """Dollars per million tokens, plus the server-side search fee per 1,000."""

    input_per_mtok: float
    output_per_mtok: float
    web_search_per_ksearch: float = 10.0


# Anthropic first-party list prices, checked 2026-08-23. Keyed by the model id the
# benchmark actually passes, so a config change that swaps models shows up as a missing
# key rather than as a silently wrong number.
PRICES: dict[str, Rates] = {
    "claude-opus-5": Rates(5.00, 25.00),
    "claude-opus-4-8": Rates(5.00, 25.00),
    "claude-opus-4-7": Rates(5.00, 25.00),
    "claude-opus-4-6": Rates(5.00, 25.00),
    "claude-sonnet-5": Rates(3.00, 15.00),
    "claude-sonnet-4-6": Rates(3.00, 15.00),
    "claude-haiku-4-5": Rates(1.00, 5.00),
    "claude-fable-5": Rates(10.00, 50.00),
}


def rates_for(model_id: str) -> Rates | None:
    """Look up a model's prices, tolerating Bedrock's ``us.anthropic.`` prefixes.

    Returns ``None`` for an unknown model rather than guessing. The caller reports
    tokens either way; only the dollar figure is withheld, because a made-up price is
    worse than an absent one.
    """
    if model_id in PRICES:
        return PRICES[model_id]
    # Bedrock ids look like "us.anthropic.claude-sonnet-4-6" -- same model, same list
    # price for our purposes (AWS bills separately, but at parity for these models).
    tail = model_id.rsplit(".", 1)[-1]
    return PRICES.get(tail)


def cost_of(snapshot: UsageSnapshot, model_id: str) -> float | None:
    """Dollars for one model's measured usage, or ``None`` if the model is unpriced.

    Cache reads and writes are billed at rates this table does not carry (reads are
    heavily discounted, writes carry a premium), so they are priced here at the plain
    input rate. Today nothing in this project sets ``cache_control``, so both are zero
    and the approximation costs nothing -- but if P1-9 ever lands, this is the line
    that has to grow real cache rates rather than quietly under-reporting.
    """
    rates = rates_for(model_id)
    if rates is None:
        return None
    return (
        snapshot.billed_input_tokens / 1e6 * rates.input_per_mtok
        + snapshot.output_tokens / 1e6 * rates.output_per_mtok
        + snapshot.web_search_requests / 1e3 * rates.web_search_per_ksearch
    )


def summarize_cost(usage_by_model: dict[str, UsageSnapshot]) -> dict[str, Any]:
    """A JSON-serializable cost breakdown per model, plus the total.

    ``total_usd`` sums only what could be priced; ``unpriced_models`` names what was
    left out, so a stale :data:`PRICES` table shows up in the output instead of
    quietly shrinking the total.
    """
    per_model: dict[str, Any] = {}
    total = 0.0
    unpriced: list[str] = []
    for model_id, snapshot in sorted(usage_by_model.items()):
        if snapshot.empty:
            continue
        dollars = cost_of(snapshot, model_id)
        if dollars is None:
            unpriced.append(model_id)
        else:
            total += dollars
        per_model[model_id] = {
            "calls": snapshot.calls,
            "input_tokens": snapshot.billed_input_tokens,
            "output_tokens": snapshot.output_tokens,
            "web_searches": snapshot.web_search_requests,
            "usd": None if dollars is None else round(dollars, 4),
        }
    return {
        "per_model": per_model,
        "total_usd": round(total, 4),
        "unpriced_models": unpriced,
        "prices_checked": "2026-08-23",
    }
