"""Rate limiting: admission control in front of the provider's org-wide limit.

The Anthropic account has one requests/tokens-per-minute budget, and *every*
process shares it -- each chat turn, each planner call, each fan-out node, each
grounding judge. A wide fan-out is the pathological case: one complex turn can
issue N+2 calls in a burst, and N concurrent turns multiply that. Past the limit
the provider returns 429s, which the demo has no answer for.

So admission is metered before the call is made, not after it fails.

* :class:`RateLimiter` -- the port. One method, ``try_acquire``, deliberately
  non-blocking: "may I spend this now?" is the only question a backend can answer
  atomically, and it is the only thing the two backends genuinely do differently.
* :func:`acquire` -- the blocking convenience, a *pure function* over the port
  rather than a method on it, so the backoff policy is written once instead of in
  every adapter. Its clock/sleep/jitter are injected, so testing it costs no time.
* :class:`RateLimitedLLM` -- a decorator over the ``GenerativeLLM`` port, which is
  where this plugs into the system. See below for why the decorator, and not the
  call sites the roadmap named.

**Why a decorator over the LLM port.** The hardening roadmap said to inject the
limiter into ``Worker``, ``LocalExecutor``, and the capabilities. Following the
actual call sites says otherwise: the planner, the synthesizer, the router, the
query rewriter, the strategy router and the grounding judge all call the provider
too, and all of them spend from the same org budget. Wrapping the one
``GenerativeLLM`` the app builds meters every one of them in a single place, and
cannot be forgotten when a new caller appears. (The same shape P2-13 proposes for
``CircuitBreaker`` over ``VectorStore`` -- decorate the port, don't grow one.)

**The one call that escapes it.** ``WebSearchCapability`` talks to the Anthropic
SDK directly rather than through the ``LLM`` port, because the server-side
web_search tool has no place in a "prompt in, text out" interface. It therefore
takes a limiter of its own. That is not an oversight to tidy away later: it is the
seam telling us it exists, and it is exactly a fan-out node, so it is precisely
the call that bursts.

**The provider tells us the real limits — :class:`RateLimitObserver` listens.**
Every Anthropic response carries ``anthropic-ratelimit-*`` headers naming the org's
actual ceilings and what is left of them. Configuring a bucket without reading those
is guessing at a number the API is already reporting, so the adapter records the
latest sighting and ``/debug/ratelimit`` shows it. It is deliberately *observation
only*: it does not retune the bucket. A fleet-shared limit cannot be safely resized
from one process's view of ``remaining`` (every worker sees the same drain and would
each react to it), so what this buys is a measured number to configure with, not an
autopilot.

**Requests, not tokens, for now.** ``try_acquire(key, tokens=n)`` carries the
weight, so a TPM bucket is a matter of passing an estimate rather than reshaping
the port -- but estimating a call's tokens before making it needs the same
``count_tokens`` plumbing that P1-9 stalled on, so today every call costs 1 and
the bucket is an RPM bucket.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from industryiq.core.generation import GenerativeLLM

# Backoff bounds for :func:`acquire`. Small floor so a bucket that refills quickly
# is not left idle; ceiling so a long wait does not turn into one enormous sleep
# that overshoots the deadline check.
_MIN_DELAY_S = 0.05
_MAX_DELAY_S = 2.0


@dataclass(frozen=True)
class RateLimitSnapshot:
    """What the provider said about our budget on one response.

    Every field is optional because the headers are the provider's to send: a
    non-Anthropic backend (Bedrock is IAM-authed through AWS and reports none of
    this) or a future API version can simply omit them, and a snapshot of all
    ``None`` is the honest answer rather than a crash or an invented zero.
    """

    requests_limit: int | None = None
    requests_remaining: int | None = None
    input_tokens_limit: int | None = None
    input_tokens_remaining: int | None = None
    output_tokens_limit: int | None = None
    output_tokens_remaining: int | None = None
    reset_at: str | None = None
    observed_at: float = 0.0

    @property
    def empty(self) -> bool:
        """True when the response carried none of the headers we look for."""
        return all(
            value is None
            for value in (
                self.requests_limit,
                self.requests_remaining,
                self.input_tokens_limit,
                self.input_tokens_remaining,
                self.output_tokens_limit,
                self.output_tokens_remaining,
            )
        )

    def as_dict(self) -> dict[str, Any]:
        """A JSON-serializable view (for the debug route)."""
        return {
            "requests": {"limit": self.requests_limit, "remaining": self.requests_remaining},
            "input_tokens": {
                "limit": self.input_tokens_limit,
                "remaining": self.input_tokens_remaining,
            },
            "output_tokens": {
                "limit": self.output_tokens_limit,
                "remaining": self.output_tokens_remaining,
            },
            "reset_at": self.reset_at,
            "observed_at": self.observed_at,
        }


def parse_rate_limit_headers(
    headers: Mapping[str, str], *, now: float | None = None
) -> RateLimitSnapshot:
    """Read the ``anthropic-ratelimit-*`` headers off one response.

    Pure and total: an unparseable or absent value becomes ``None`` rather than an
    exception, because a telemetry read must never be able to fail the request that
    carried it. Header lookup is case-insensitive, since the SDK's mapping and a
    plain dict disagree about casing.
    """
    lowered = {key.lower(): value for key, value in headers.items()}

    def number(name: str) -> int | None:
        raw = lowered.get(f"anthropic-ratelimit-{name}")
        try:
            return int(raw) if raw is not None else None
        except ValueError:
            return None

    return RateLimitSnapshot(
        requests_limit=number("requests-limit"),
        requests_remaining=number("requests-remaining"),
        input_tokens_limit=number("input-tokens-limit"),
        input_tokens_remaining=number("input-tokens-remaining"),
        output_tokens_limit=number("output-tokens-limit"),
        output_tokens_remaining=number("output-tokens-remaining"),
        reset_at=lowered.get("anthropic-ratelimit-requests-reset"),
        observed_at=time.time() if now is None else now,
    )


class RateLimitObserver:
    """Holds the most recent :class:`RateLimitSnapshot` the provider sent.

    Last-write-wins, and that is the whole design: the question it answers is "what
    are our actual limits", which is a slowly-changing account property, not "how
    much is left right now", which is a fleet-wide quantity no single process can
    see. Cheap enough to update on every call, so it never needs a sampling policy.
    """

    def __init__(self) -> None:
        self._latest = RateLimitSnapshot()

    def record(self, headers: Mapping[str, str]) -> None:
        """Record a response's headers, ignoring a response that carried none."""
        snapshot = parse_rate_limit_headers(headers)
        if not snapshot.empty:
            self._latest = snapshot

    @property
    def latest(self) -> RateLimitSnapshot:
        return self._latest


class RateLimitTimeout(RuntimeError):
    """Raised when admission could not be obtained within the caller's budget.

    Deliberately an exception rather than a silent pass-through: proceeding
    unadmitted would defeat the limiter, and returning a sentinel would push the
    decision onto callers that have no better answer. At a worker this surfaces as
    an ordinary node failure -- the task stays unacked and reclaimable, the same
    path a failing grounding gate takes -- so backpressure degrades into a retry
    rather than a lost run.
    """


@runtime_checkable
class RateLimiter(Protocol):
    """Fleet-shared admission to a rate-limited resource (the provider org limit).

    ``key`` names the budget being spent from, so several independent limits can
    share one backend (per-provider, per-model, and later per-tenant). ``tokens``
    is the weight of the call.

    Returns True if the call may proceed *now*, False if it must wait. Never
    blocks: what to do about a refusal is policy, and lives in :func:`acquire`.
    """

    def try_acquire(self, key: str, tokens: int = 1) -> bool:
        """Consume ``tokens`` from ``key``'s budget if they are available."""
        ...


class InMemoryRateLimiter(RateLimiter):
    """Process-local token bucket -- the test double, and the single-process default.

    Correct for one process and useless for a fleet: two workers each get their own
    full budget, which is the whole reason :class:`RedisRateLimiter` exists. The
    clock is injected for the same reason the in-memory task queue injects one --
    so tests can cross a refill boundary without sleeping.
    """

    def __init__(
        self,
        rate_per_s: float,
        burst: int,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rate = rate_per_s
        self._burst = float(burst)
        self._clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}

    def try_acquire(self, key: str, tokens: int = 1) -> bool:
        now = self._clock()
        held, seen = self._buckets.get(key, (self._burst, now))
        held = min(self._burst, held + max(0.0, now - seen) * self._rate)
        if held < tokens:
            self._buckets[key] = (held, now)
            return False
        self._buckets[key] = (held - tokens, now)
        return True


# Refill and spend in one round trip, because the read-modify-write in the middle
# is exactly what two workers would race on. KEYS[1] is the bucket; ARGV carries
# rate, capacity, the caller's clock, and the weight. The bucket expires once a
# full refill would have happened anyway -- past that point an absent key and a
# full bucket mean the same thing, so there is nothing to remember.
_BUCKET_LUA = """
local rate = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local want = tonumber(ARGV[4])
local state = redis.call('HMGET', KEYS[1], 'tokens', 'seen')
local held = tonumber(state[1])
local seen = tonumber(state[2])
if held == nil or seen == nil then
  held = burst
  seen = now
end
local gap = now - seen
if gap < 0 then gap = 0 end
held = math.min(burst, held + gap * rate)
local ok = 0
if held >= want then
  held = held - want
  ok = 1
end
redis.call('HSET', KEYS[1], 'tokens', held, 'seen', now)
redis.call('PEXPIRE', KEYS[1], ARGV[5])
return ok
"""


class RedisRateLimiter(RateLimiter):
    """Token bucket in Redis, so one budget is shared by the whole worker fleet.

    The refill-and-spend is a Lua script because it is a read-modify-write: done as
    separate round trips, two workers both read "1 token left" and both spend it,
    which is the precise failure the limiter exists to prevent. Redis runs a script
    atomically, so the check and the debit cannot interleave.

    The timestamp comes from the *caller*, not from Redis ``TIME``, so the bucket
    is deterministic under an injected clock and testable offline. The cost is that
    the fleet must agree on the time: NTP-level skew of ``s`` seconds lets through
    about ``s * rate`` extra calls in the worst case, which is the same assumption
    the queue's reclaim window already makes.

    ``redis`` is typed ``Any`` for the reason the other Redis adapters are: the
    redis-py stubs do not model ``decode_responses``.
    """

    def __init__(
        self,
        redis: Any,
        rate_per_s: float,
        burst: int,
        *,
        prefix: str = "ratelimit:",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis
        self._rate = rate_per_s
        self._burst = burst
        self._prefix = prefix
        self._clock = clock
        # A full refill, plus a margin, is how long the bucket is worth keeping.
        self._ttl_ms = int(math.ceil(burst / rate_per_s * 1000)) + 1000 if rate_per_s > 0 else 1000
        self._script = redis.register_script(_BUCKET_LUA)

    def try_acquire(self, key: str, tokens: int = 1) -> bool:
        allowed = self._script(
            keys=[f"{self._prefix}{key}"],
            args=[self._rate, self._burst, self._clock(), tokens, self._ttl_ms],
        )
        return bool(int(allowed))


def acquire(
    limiter: RateLimiter,
    key: str,
    *,
    tokens: int = 1,
    wait_s: float,
    sleep: Callable[[float], None] = time.sleep,
    rand: Callable[[], float] = random.random,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Block until ``key`` admits ``tokens``, or raise :class:`RateLimitTimeout`.

    Exponential backoff with jitter, because the callers are a fleet waiting on one
    bucket: undithered retries re-collide every round and the bucket is drained by
    whoever happens to poll first. The jitter spreads them; the ceiling on the
    delay keeps a waiter from sleeping through a refill it could have used.

    A pure function over the port, not a method on it, so every adapter inherits
    the same policy and none can quietly disagree about it.
    """
    if limiter.try_acquire(key, tokens):
        return
    deadline = clock() + wait_s
    delay = _MIN_DELAY_S
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise RateLimitTimeout(f"rate limit: no admission for {key!r} within {wait_s:.1f}s")
        sleep(min(delay * (0.5 + rand()), remaining))
        if limiter.try_acquire(key, tokens):
            return
        delay = min(delay * 2, _MAX_DELAY_S)


class RateLimitedLLM(GenerativeLLM):
    """A ``GenerativeLLM`` that waits its turn before every provider call.

    Wraps rather than replaces, so the provider adapters stay ignorant of rate
    limiting and the decorator stays ignorant of providers -- either can be swapped
    without touching the other.

    Note that :meth:`stream` is a generator, so its admission happens when the
    first chunk is pulled, not when ``stream()`` is called. That is the honest
    place for it: an unconsumed generator never reaches the provider, and metering
    it would spend budget on a call that was never made.
    """

    def __init__(
        self,
        inner: GenerativeLLM,
        limiter: RateLimiter,
        *,
        key: str = "llm",
        wait_s: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        rand: Callable[[], float] = random.random,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._limiter = limiter
        self._key = key
        self._wait_s = wait_s
        self._sleep = sleep
        self._rand = rand
        self._clock = clock

    def _admit(self) -> None:
        acquire(
            self._limiter,
            self._key,
            wait_s=self._wait_s,
            sleep=self._sleep,
            rand=self._rand,
            clock=self._clock,
        )

    def generate(self, prompt: str) -> str:
        self._admit()
        return self._inner.generate(prompt)

    def stream(self, prompt: str) -> Iterator[str]:
        self._admit()
        yield from self._inner.stream(prompt)
