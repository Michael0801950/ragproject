"""Token accounting: what each provider call actually spent, measured not estimated.

The rate limiter shipped in :mod:`industryiq.core.ratelimit` meters *requests*, but
requests are not the ceiling this workload reaches first. Every Anthropic usage tier
allows at least 1,000 RPM, while Start-tier output is capped at 400,000 OTPM -- so a
fan-out of long syntheses runs out of tokens long before it runs out of requests.
Metering that axis (P1-6b) needs a number nobody currently has: how many tokens an
average call really produces. This module measures it.

**Measurement before estimation, deliberately.** A pre-call estimate is unavoidable
eventually -- you cannot ask permission to spend what you have not spent yet -- but an
estimator with no measured baseline to fit against is a guess with a decimal point.
Recording real ``usage`` first turns the SOP's one assumed input
(``avg_output_tokens_per_call``, ``documentation/rate-limiting.md`` section 12) into an
observation, and gives the future estimator something to be wrong against.

**Why this is not ``count_tokens``.** That endpoint is itself an HTTP request, so
calling it before each generation would double request volume against the very ceiling
the limiter protects -- a 10-node fan-out would go from 12 provider requests to 24. It
belongs in an offline calibration run, not on the hot path. Reading ``usage`` off a
response we already made costs nothing.

Two properties, both cheap here and expensive to retrofit:

* **Provider-portable.** Unlike the ``anthropic-ratelimit-*`` headers (Anthropic-only;
  Bedrock reports quota through AWS), ``usage`` rides on the *parsed message* -- and
  Bedrock speaks through ``AnthropicBedrock``, the same SDK message shape. One recorder
  therefore serves both adapters, and needs no ``with_raw_response`` handle.
* **Unable to fail the call it measures.** Reading usage is total: an unrecognizable
  object yields an empty snapshot rather than an exception, on the same principle as
  :func:`~industryiq.core.ratelimit.parse_rate_limit_headers`.

Known limitation, stated because it bounds what these numbers can answer:
``LLM.generate(prompt)`` carries no caller identity, so usage aggregates *globally* --
planner, subtask node, synthesis, router and grounding judge all land in one pile.
Splitting it per surface needs the same port change P1-9 is waiting on.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

# How many recent calls the rolling window keeps. Big enough that one unusually long
# synthesis does not swing the mean, small enough that the mean still tracks a prompt
# change made this morning rather than averaging it away against last week.
DEFAULT_WINDOW = 100


@dataclass(frozen=True)
class UsageSnapshot:
    """Tokens over some set of calls -- one call, a recent window, or all of them.

    One type serves all three because they differ only in how many calls were folded
    in, and :attr:`calls` says which: a single-call reading has ``calls == 1``, so the
    means below read as that one call's own numbers.

    ``input_tokens`` excludes cached input, which the API reports separately; see
    :attr:`billed_input_tokens` for why that split is kept rather than summed away.

    ``web_search_requests`` is not a token count at all -- it is the server-side
    `web_search` tool's own billable unit, charged per search on top of the tokens the
    results consume. It rides here because it arrives in the same ``usage`` block and
    is otherwise invisible: a run's search fees do not show up in any token total.
    """

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    web_search_requests: int = 0

    @property
    def empty(self) -> bool:
        """True when nothing readable was ever folded in."""
        return self.calls == 0

    @property
    def billed_input_tokens(self) -> int:
        """Every input token the requests carried, cached or not.

        Kept as a derived view rather than collapsing the fields at record time,
        because how a provider's *input* rate limit treats cache reads is its policy,
        not ours to assume -- and once summed, the split cannot be recovered. When
        P1-6b meters the input axis it should calibrate this against the
        ``input-tokens-remaining`` header rather than trusting either reading alone.
        """
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def mean_input_tokens(self) -> float:
        return self.input_tokens / self.calls if self.calls else 0.0

    @property
    def mean_output_tokens(self) -> float:
        """The SOP's missing input, and the future estimator's starting point."""
        return self.output_tokens / self.calls if self.calls else 0.0

    def __add__(self, other: UsageSnapshot) -> UsageSnapshot:
        return UsageSnapshot(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            web_search_requests=self.web_search_requests + other.web_search_requests,
        )

    def as_dict(self) -> dict[str, Any]:
        """A JSON-serializable view (for the debug route)."""
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "web_search_requests": self.web_search_requests,
            "billed_input_tokens": self.billed_input_tokens,
            "mean_input_tokens": round(self.mean_input_tokens, 1),
            "mean_output_tokens": round(self.mean_output_tokens, 1),
        }


def read_usage(usage: Any) -> UsageSnapshot:
    """Read one response's ``usage`` block into a snapshot.

    Total and duck-typed: anything without the fields -- ``None``, a fake LLM's absent
    block, a future SDK that renames them -- reads as empty rather than raising,
    because telemetry must never be able to fail the request that carried it.
    Duck-typed rather than ``isinstance``-checked against the SDK type so the offline
    tests can exercise this with a plain object and no provider installed.

    A negative or non-integer field counts as zero for the same reason: a nonsense
    reading should not be able to corrupt a running total.
    """

    def count(name: str) -> int:
        value = getattr(usage, name, None)
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    server = getattr(usage, "server_tool_use", None)
    searches = getattr(server, "web_search_requests", None)
    fields = (
        count("input_tokens"),
        count("output_tokens"),
        count("cache_read_input_tokens"),
        count("cache_creation_input_tokens"),
        searches if isinstance(searches, int) and searches >= 0 else 0,
    )
    if not any(fields):
        # Nothing readable. ``calls`` stays 0 so this cannot masquerade as a real call
        # that happened to spend no tokens -- there is no such call.
        return UsageSnapshot()
    return UsageSnapshot(1, *fields)


class UsageRecorder:
    """Running token totals, safe to write from the fan-out's worker threads.

    Two views, because the two consumers want different things. :attr:`total` is the
    lifetime pile the SOP reads off the debug route. :attr:`recent` is a bounded
    window, and its mean is what a pre-call estimator should extrapolate from -- a
    lifetime mean would keep answering with last week's prompt sizes long after a
    prompt change, which is exactly when an estimate matters most.

    The lock is not decoration: ``LocalExecutor`` runs each plan wave on a
    ``ThreadPoolExecutor``, so several nodes finish into this object at once, and a
    read-modify-write over five fields is not atomic whatever the GIL happens to do
    between bytecodes.
    """

    def __init__(self, window: int = DEFAULT_WINDOW) -> None:
        self._lock = threading.Lock()
        self._total = UsageSnapshot()
        self._window: deque[UsageSnapshot] = deque(maxlen=window)

    def record(self, usage: Any) -> UsageSnapshot:
        """Fold one response's usage in; returns what was read (empty if nothing was)."""
        one = read_usage(usage)
        if one.empty:
            # A call we could not read is not a call that spent zero tokens. Counting
            # it would drag every mean toward zero and quietly understate the budget.
            return one
        with self._lock:
            self._total = self._total + one
            self._window.append(one)
        return one

    @property
    def total(self) -> UsageSnapshot:
        """Everything recorded since the process started."""
        with self._lock:
            return self._total

    @property
    def recent(self) -> UsageSnapshot:
        """The last :data:`DEFAULT_WINDOW` calls, folded."""
        with self._lock:
            window = list(self._window)
        folded = UsageSnapshot()
        for one in window:
            folded = folded + one
        return folded

    def as_dict(self) -> dict[str, Any]:
        """Both views, for the debug route the SOP reads."""
        return {"total": self.total.as_dict(), "recent": self.recent.as_dict()}
