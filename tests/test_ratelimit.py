"""Rate limiter tests: one behaviour spec, honored by both adapters.

The in-memory and Redis buckets are parametrized over the same cases (the pattern
the blackboard and ledger suites use), because the point of the port is that they
are interchangeable -- a bucket that refills differently in prod than in tests
would make every test below a lie. fakeredis runs the Lua script for real, so the
atomic path is exercised offline rather than assumed.

Everything is time-free: the buckets take an injected clock and :func:`acquire`
takes an injected sleep, so a test can cross a refill boundary or exhaust a
30-second wait budget without spending any of it.
"""

from collections.abc import Iterator

import fakeredis
import pytest

from industryiq.core.generation import FakeLLM
from industryiq.core.ratelimit import (
    InMemoryRateLimiter,
    RateLimitedLLM,
    RateLimiter,
    RateLimitObserver,
    RateLimitTimeout,
    RedisRateLimiter,
    acquire,
    parse_rate_limit_headers,
)


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


@pytest.fixture(params=["memory", "redis"])
def bucket(request: pytest.FixtureRequest) -> tuple[RateLimiter, _Clock]:
    """A 2-per-second bucket with a burst of 2, on each backend."""
    clock = _Clock()
    if request.param == "memory":
        return InMemoryRateLimiter(2.0, 2, clock=clock), clock
    redis = fakeredis.FakeStrictRedis(decode_responses=True)
    return RedisRateLimiter(redis, 2.0, 2, clock=clock), clock


# --- the shared behaviour spec ----------------------------------------------------


def test_the_burst_is_spendable_at_once_then_refused(
    bucket: tuple[RateLimiter, _Clock],
) -> None:
    limiter, _clock = bucket
    assert limiter.try_acquire("llm") is True
    assert limiter.try_acquire("llm") is True
    # Burst exhausted with no time passed: this is the fan-out being held back.
    assert limiter.try_acquire("llm") is False


def test_tokens_refill_at_the_configured_rate(bucket: tuple[RateLimiter, _Clock]) -> None:
    limiter, clock = bucket
    limiter.try_acquire("llm", 2)
    assert limiter.try_acquire("llm") is False
    clock.advance(0.5)  # 2/s for half a second = exactly one token
    assert limiter.try_acquire("llm") is True
    assert limiter.try_acquire("llm") is False


def test_refill_never_exceeds_the_burst(bucket: tuple[RateLimiter, _Clock]) -> None:
    limiter, clock = bucket
    limiter.try_acquire("llm", 2)
    clock.advance(3600)  # an idle hour banks a capacity, not an hour's worth
    assert limiter.try_acquire("llm", 2) is True
    assert limiter.try_acquire("llm") is False


def test_budgets_are_isolated_by_key(bucket: tuple[RateLimiter, _Clock]) -> None:
    limiter, _clock = bucket
    limiter.try_acquire("llm", 2)
    assert limiter.try_acquire("llm") is False
    assert limiter.try_acquire("web_search") is True  # a separate budget


def test_a_call_too_heavy_for_the_bucket_is_refused_without_draining_it(
    bucket: tuple[RateLimiter, _Clock],
) -> None:
    limiter, _clock = bucket
    assert limiter.try_acquire("llm", 5) is False  # burst is 2
    assert limiter.try_acquire("llm", 2) is True  # and the tokens are still there


def test_both_adapters_satisfy_the_port(bucket: tuple[RateLimiter, _Clock]) -> None:
    limiter, _clock = bucket
    assert isinstance(limiter, RateLimiter)


# --- the blocking convenience -----------------------------------------------------


class _Sleeps:
    """Records sleeps and advances the clock by them -- time travel, not waiting."""

    def __init__(self, clock: _Clock) -> None:
        self.clock = clock
        self.slept: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.clock.advance(seconds)


def test_acquire_returns_immediately_when_there_is_room() -> None:
    clock = _Clock()
    sleeps = _Sleeps(clock)
    acquire(InMemoryRateLimiter(2.0, 2, clock=clock), "llm", wait_s=30, sleep=sleeps, clock=clock)
    assert sleeps.slept == []  # the common path pays nothing


def test_acquire_waits_out_an_empty_bucket_and_then_proceeds() -> None:
    clock = _Clock()
    sleeps = _Sleeps(clock)
    limiter = InMemoryRateLimiter(2.0, 2, clock=clock)
    limiter.try_acquire("llm", 2)
    acquire(limiter, "llm", wait_s=30, sleep=sleeps, rand=lambda: 0.5, clock=clock)
    assert sleeps.slept  # it did wait
    assert sum(sleeps.slept) >= 0.5  # at least until a token had refilled


def test_acquire_backs_off_and_jitters_rather_than_hammering() -> None:
    clock = _Clock()
    sleeps = _Sleeps(clock)
    # Rate 0 => never refills, so every retry is refused and the delays are visible.
    limiter = InMemoryRateLimiter(0.0, 1, clock=clock)
    limiter.try_acquire("llm")
    with pytest.raises(RateLimitTimeout):
        acquire(limiter, "llm", wait_s=5, sleep=sleeps, rand=lambda: 0.5, clock=clock)
    # Growing, so a long wait is not a busy loop...
    assert sleeps.slept[1] > sleeps.slept[0]
    # ...capped, so a waiter cannot sleep through a refill it could have used...
    assert max(sleeps.slept) <= 2.0
    # ...and never past the caller's deadline (the tolerance is this test's own
    # float accumulation of the clock, not slack in the clamp).
    assert sum(sleeps.slept) == pytest.approx(5.0, abs=1e-6)


def test_acquire_raises_once_the_wait_budget_is_gone() -> None:
    clock = _Clock()
    sleeps = _Sleeps(clock)
    limiter = InMemoryRateLimiter(0.0, 1, clock=clock)
    limiter.try_acquire("llm")
    with pytest.raises(RateLimitTimeout, match="llm"):
        acquire(limiter, "llm", wait_s=5, sleep=sleeps, clock=clock)


# --- the decorator, which is how it reaches the system ----------------------------


def test_the_decorator_admits_before_generating_and_passes_through() -> None:
    clock = _Clock()
    limiter = InMemoryRateLimiter(2.0, 2, clock=clock)
    llm = RateLimitedLLM(FakeLLM("answer"), limiter, clock=clock, sleep=_Sleeps(clock))
    assert llm.generate("hello") == "answer"
    # One token spent by that call; the burst of 2 has 1 left.
    assert limiter.try_acquire("llm") is True
    assert limiter.try_acquire("llm") is False


def test_the_decorator_meters_the_stream_when_it_is_consumed_not_when_it_is_built() -> None:
    clock = _Clock()
    limiter = InMemoryRateLimiter(2.0, 2, clock=clock)
    llm = RateLimitedLLM(FakeLLM("a b"), limiter, clock=clock, sleep=_Sleeps(clock))
    stream: Iterator[str] = llm.stream("hello")
    # Nothing pulled yet, so no provider call is pending and no budget is spent.
    assert limiter.try_acquire("llm", 2) is True
    limiter.try_acquire("llm", 2)  # drain again for a clean read below
    clock.advance(1.0)  # refill the burst
    assert "".join(stream) == "a b"
    assert limiter.try_acquire("llm") is True  # exactly one token went to the stream
    assert limiter.try_acquire("llm") is False


def test_the_decorator_fails_the_call_rather_than_making_it_unadmitted() -> None:
    clock = _Clock()
    limiter = InMemoryRateLimiter(0.0, 1, clock=clock)
    limiter.try_acquire("llm")
    inner = FakeLLM("must not be reached")
    llm = RateLimitedLLM(inner, limiter, wait_s=1, clock=clock, sleep=_Sleeps(clock))
    with pytest.raises(RateLimitTimeout):
        llm.generate("hello")
    assert inner.last_prompt is None  # the provider was never called


# --- reading the limits the provider reports --------------------------------------


HEADERS = {
    "anthropic-ratelimit-requests-limit": "1000",
    "anthropic-ratelimit-requests-remaining": "999",
    "anthropic-ratelimit-input-tokens-limit": "2000000",
    "anthropic-ratelimit-input-tokens-remaining": "1998000",
    "anthropic-ratelimit-output-tokens-limit": "400000",
    "anthropic-ratelimit-output-tokens-remaining": "399000",
    "anthropic-ratelimit-requests-reset": "2026-08-23T12:00:00Z",
}


def test_headers_parse_into_a_snapshot() -> None:
    snapshot = parse_rate_limit_headers(HEADERS, now=123.0)
    assert snapshot.requests_limit == 1000
    assert snapshot.input_tokens_limit == 2_000_000
    assert snapshot.output_tokens_limit == 400_000
    assert snapshot.output_tokens_remaining == 399_000
    assert snapshot.reset_at == "2026-08-23T12:00:00Z"
    assert snapshot.observed_at == 123.0
    assert not snapshot.empty


def test_header_casing_does_not_matter() -> None:
    # The SDK hands back a case-insensitive mapping; a plain dict does not.
    shouty = {key.upper(): value for key, value in HEADERS.items()}
    assert parse_rate_limit_headers(shouty).requests_limit == 1000


def test_a_response_without_the_headers_is_empty_not_an_error() -> None:
    # Bedrock reports quota through AWS and sends none of these.
    snapshot = parse_rate_limit_headers({"content-type": "application/json"})
    assert snapshot.empty
    assert snapshot.requests_limit is None


def test_an_unparseable_value_becomes_none_rather_than_raising() -> None:
    # Telemetry must never be able to fail the request that carried it.
    snapshot = parse_rate_limit_headers({"anthropic-ratelimit-requests-limit": "lots"})
    assert snapshot.requests_limit is None
    assert snapshot.empty


def test_the_observer_keeps_the_latest_sighting() -> None:
    observer = RateLimitObserver()
    assert observer.latest.empty  # nothing seen yet
    observer.record(HEADERS)
    assert observer.latest.requests_remaining == 999
    observer.record({**HEADERS, "anthropic-ratelimit-requests-remaining": "42"})
    assert observer.latest.requests_remaining == 42


def test_a_headerless_response_does_not_erase_what_we_know() -> None:
    observer = RateLimitObserver()
    observer.record(HEADERS)
    observer.record({"content-type": "application/json"})
    assert observer.latest.requests_limit == 1000  # the good sighting survives


def test_the_snapshot_serializes_for_the_debug_route() -> None:
    payload = parse_rate_limit_headers(HEADERS).as_dict()
    assert payload["requests"] == {"limit": 1000, "remaining": 999}
    assert payload["output_tokens"]["limit"] == 400_000
