"""Token accounting tests: the reading is total, and the totals are honest.

Two things carry the weight here. First, :func:`read_usage` must never raise, whatever
it is handed -- a telemetry read that can fail the call it measures is worse than no
telemetry. Second, an unreadable response must not be counted as a call, because the
number this module exists to produce is a *mean*, and phantom zero-token calls drag it
toward zero exactly when it is being used to size a budget.

No SDK object appears below. ``read_usage`` is duck-typed on purpose, so a plain
stand-in exercises the real code path and the suite stays network- and provider-free.
"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from industryiq.core.usage import UsageRecorder, UsageSnapshot, read_usage


class _Usage:
    """Whatever fields the caller names, the way an SDK ``Usage`` block presents them."""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


def usage(inp: int = 100, out: int = 20, **extra: int) -> _Usage:
    return _Usage(input_tokens=inp, output_tokens=out, **extra)


# --- reading one response ---------------------------------------------------------


def test_a_response_reads_as_one_call_with_its_tokens() -> None:
    snapshot = read_usage(usage(inp=1500, out=300))
    assert snapshot.calls == 1
    assert snapshot.input_tokens == 1500
    assert snapshot.output_tokens == 300
    # A single-call snapshot's means are just that call's numbers.
    assert snapshot.mean_output_tokens == 300


def test_cached_input_is_kept_apart_from_fresh_input() -> None:
    snapshot = read_usage(
        usage(inp=100, out=20, cache_read_input_tokens=4000, cache_creation_input_tokens=500)
    )
    assert snapshot.input_tokens == 100  # what the API calls "input", cache excluded
    assert snapshot.cache_read_tokens == 4000
    assert snapshot.cache_write_tokens == 500
    # ...and the sum is available without having destroyed the split to get it.
    assert snapshot.billed_input_tokens == 4600


def test_server_side_searches_are_read_off_the_nested_block() -> None:
    # web_search's billable unit lives at usage.server_tool_use.web_search_requests and
    # is charged per search on top of tokens -- it appears in no token total, so a run
    # that missed it would under-report its own cost.
    snapshot = read_usage(
        _Usage(input_tokens=900, output_tokens=200, server_tool_use=_Usage(web_search_requests=3))
    )
    assert snapshot.web_search_requests == 3


def test_a_response_with_no_server_tools_reports_no_searches() -> None:
    assert read_usage(usage()).web_search_requests == 0
    # ...and a malformed nested block does not raise, same rule as everywhere else.
    assert read_usage(_Usage(input_tokens=5, server_tool_use="nonsense")).web_search_requests == 0


def test_a_search_only_response_still_counts_as_a_call() -> None:
    # Nothing but a search: not "unreadable", so it must not be silently dropped.
    snapshot = read_usage(_Usage(server_tool_use=_Usage(web_search_requests=2)))
    assert snapshot.calls == 1
    assert not snapshot.empty


def test_searches_accumulate_across_the_loop() -> None:
    # WebSearchCapability records once per pause_turn iteration, so a long tool loop
    # is several records that must sum rather than overwrite.
    recorder = UsageRecorder()
    for _ in range(3):
        recorder.record(_Usage(output_tokens=10, server_tool_use=_Usage(web_search_requests=2)))
    assert recorder.total.web_search_requests == 6


def test_an_unreadable_object_is_empty_rather_than_an_error() -> None:
    # None is the realistic case: a fake LLM, or an SDK that stopped sending usage.
    assert read_usage(None).empty
    assert read_usage(object()).empty
    assert read_usage("not a usage block").empty


def test_a_nonsense_field_counts_as_zero_rather_than_corrupting_the_total() -> None:
    snapshot = read_usage(_Usage(input_tokens=-5, output_tokens="lots", cache_read_input_tokens=7))
    assert snapshot.input_tokens == 0
    assert snapshot.output_tokens == 0
    assert snapshot.cache_read_tokens == 7  # the one good field still lands
    assert not snapshot.empty


def test_a_partial_usage_block_still_reads() -> None:
    # Only output_tokens present -- the older shape, and a plausible future one.
    snapshot = read_usage(_Usage(output_tokens=42))
    assert snapshot.calls == 1
    assert snapshot.output_tokens == 42
    assert snapshot.input_tokens == 0


# --- accumulating --------------------------------------------------------------


def test_the_recorder_totals_what_it_is_given() -> None:
    recorder = UsageRecorder()
    recorder.record(usage(inp=1000, out=200))
    recorder.record(usage(inp=2000, out=400))
    assert recorder.total.calls == 2
    assert recorder.total.input_tokens == 3000
    assert recorder.total.mean_output_tokens == 300  # the SOP's missing number


def test_an_unreadable_response_is_not_counted_as_a_zero_token_call() -> None:
    recorder = UsageRecorder()
    recorder.record(usage(out=100))
    recorder.record(None)  # would halve the mean if it counted
    assert recorder.total.calls == 1
    assert recorder.total.mean_output_tokens == 100


def test_record_hands_back_what_it_read() -> None:
    recorder = UsageRecorder()
    assert recorder.record(usage(out=7)).output_tokens == 7
    assert recorder.record(None).empty


def test_a_recorder_that_has_seen_nothing_reports_zero_not_a_division_error() -> None:
    recorder = UsageRecorder()
    assert recorder.total.empty
    assert recorder.total.mean_output_tokens == 0.0
    assert recorder.recent.mean_input_tokens == 0.0


def test_the_window_forgets_old_calls_so_the_mean_tracks_the_present() -> None:
    # A lifetime mean would still be answering with the old prompt size; the rolling
    # one is what a pre-call estimator should extrapolate from.
    recorder = UsageRecorder(window=3)
    for _ in range(3):
        recorder.record(usage(out=100))
    for _ in range(3):
        recorder.record(usage(out=1000))
    assert recorder.recent.calls == 3
    assert recorder.recent.mean_output_tokens == 1000
    assert recorder.total.calls == 6  # while the lifetime pile keeps everything
    assert recorder.total.mean_output_tokens == 550


def test_concurrent_writers_do_not_lose_calls() -> None:
    # LocalExecutor runs a plan's wave on a ThreadPoolExecutor, so this is the real
    # access pattern, not a hypothetical one. Without the lock, the read-modify-write
    # over five fields drops updates.
    recorder = UsageRecorder(window=1000)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in range(400):
            pool.submit(recorder.record, usage(inp=10, out=1))
    assert recorder.total.calls == 400
    assert recorder.total.input_tokens == 4000
    assert recorder.total.output_tokens == 400


# --- the view the SOP reads -------------------------------------------------------


def test_snapshots_add() -> None:
    total = UsageSnapshot(1, 10, 2) + UsageSnapshot(1, 30, 4)
    assert (total.calls, total.input_tokens, total.output_tokens) == (2, 40, 6)


def test_the_recorder_serializes_for_the_debug_route() -> None:
    recorder = UsageRecorder()
    recorder.record(usage(inp=1000, out=250, cache_read_input_tokens=100))
    payload = recorder.as_dict()
    assert payload["total"]["calls"] == 1
    assert payload["total"]["mean_output_tokens"] == 250.0
    assert payload["total"]["billed_input_tokens"] == 1100
    assert payload["recent"] == payload["total"]  # one call is in both views


# --- the adapter that feeds it ----------------------------------------------------
#
# Fake transport, same shape as tests/test_llm_output_ceiling.py: the adapter is real,
# only the HTTP client underneath is not.


class _FakeStream:
    def __init__(self, chunks: list[str], final: object) -> None:
        self.text_stream = iter(chunks)
        self._final = final
        self.finalized = 0

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> object:
        self.finalized += 1
        return self._final


class _FakeMessages:
    def __init__(self, block: object) -> None:
        self.block = block
        self.streams: list[_FakeStream] = []

    def create(self, **kwargs: Any) -> object:
        return _Usage(
            content=[_Usage(type="text", text="answer")],
            usage=self.block,
        )

    def stream(self, **kwargs: Any) -> _FakeStream:
        stream = _FakeStream(
            ["chunk"],
            _Usage(content=[], usage=self.block),
        )
        self.streams.append(stream)
        return stream


def _adapter(block: object) -> tuple[Any, _FakeMessages, UsageRecorder]:
    from industryiq.core.anthropic_llm import AnthropicLLM

    recorder = UsageRecorder()
    llm = AnthropicLLM(model_id="m", usage=recorder)
    messages = _FakeMessages(block)
    llm._client = _Usage(messages=messages)  # type: ignore[assignment]
    return llm, messages, recorder


def test_generate_records_what_the_response_reported() -> None:
    llm, _messages, recorder = _adapter(usage(inp=1200, out=340))
    assert llm.generate("q") == "answer"
    assert recorder.total.calls == 1
    assert recorder.total.output_tokens == 340


def test_a_drained_stream_is_counted_too() -> None:
    # Streamed synthesis is where the long outputs are; excluding it would bias the
    # output-token mean low, which is the one number this whole module exists for.
    llm, messages, recorder = _adapter(usage(inp=800, out=5000))
    assert "".join(llm.stream("q")) == "chunk"
    assert recorder.total.output_tokens == 5000
    assert messages.streams[0].finalized == 1


def test_an_abandoned_stream_records_nothing_rather_than_guessing() -> None:
    llm, _messages, recorder = _adapter(usage(out=5000))
    next(iter(llm.stream("q")))  # take one chunk, walk away
    assert recorder.total.empty


def test_an_adapter_with_no_recorder_still_works() -> None:
    from industryiq.core.anthropic_llm import AnthropicLLM

    llm = AnthropicLLM(model_id="m")
    llm._client = _Usage(messages=_FakeMessages(usage()))  # type: ignore[assignment]
    assert llm.generate("q") == "answer"  # the default path is untouched
    assert "".join(llm.stream("q")) == "chunk"


def test_a_usage_read_that_blows_up_does_not_fail_the_answer() -> None:
    # The guard exists because telemetry must never be the reason a user sees an error.
    class _Exploding(_FakeStream):
        def get_final_message(self) -> object:
            raise RuntimeError("SDK changed under us")

    llm, messages, recorder = _adapter(usage())
    messages.stream = lambda **kwargs: _Exploding(["chunk"], None)  # type: ignore[assignment]
    assert "".join(llm.stream("q")) == "chunk"
    assert recorder.total.empty
