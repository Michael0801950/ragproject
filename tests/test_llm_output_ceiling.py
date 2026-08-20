"""The provider adapters' output ceiling -- pure, offline (fake clients).

``max_tokens`` is a hard cap the model is never told about: past it the answer is
cut off mid-sentence with ``stop_reason="max_tokens"``, with nothing in the response
text to say so. Both adapters shipped with a 1024 default and no override at the
composition root, which silently truncated any long answer -- most visibly a complex
synthesis composed from several subtask findings.

These tests pin the two things that made that a *silent* failure: that the ceiling is
generous by default, and that the streamed path gets the larger one (a non-streamed
request sized for a very long answer risks an SDK HTTP timeout instead).
"""

from types import SimpleNamespace

from industryiq.core.anthropic_llm import AnthropicLLM


class _FakeMessages:
    """Records create()/stream() kwargs, returns a canned message (Anthropic shape)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="answer")])

    def stream(self, **kwargs: object) -> object:
        self.calls.append(kwargs)

        class _Stream:
            text_stream = iter(["chunk"])

            def __enter__(self_inner) -> "_Stream":
                return self_inner

            def __exit__(self_inner, *exc: object) -> None:
                return None

        return _Stream()


class _FakeAnthropic:
    def __init__(self) -> None:
        self.messages = _FakeMessages()


def _adapter() -> tuple[AnthropicLLM, _FakeAnthropic]:
    llm = AnthropicLLM(model_id="m")
    client = _FakeAnthropic()
    llm._client = client  # type: ignore[assignment]  # inject the fake transport
    return llm, client


def test_generate_ceiling_leaves_room_for_a_long_answer() -> None:
    llm, client = _adapter()
    llm.generate("q")
    assert client.messages.calls[0]["max_tokens"] == 16_000


def test_stream_gets_the_larger_ceiling() -> None:
    # Streaming has no HTTP-timeout risk, so that is where the headroom belongs.
    llm, client = _adapter()
    list(llm.stream("q"))
    assert client.messages.calls[0]["max_tokens"] == 64_000


def test_the_two_ceilings_are_independently_configurable() -> None:
    llm = AnthropicLLM(model_id="m", max_tokens=100, stream_max_tokens=200)
    client = _FakeAnthropic()
    llm._client = client  # type: ignore[assignment]
    llm.generate("q")
    list(llm.stream("q"))
    assert [call["max_tokens"] for call in client.messages.calls] == [100, 200]


def test_no_adapter_still_defaults_to_the_old_truncating_ceiling() -> None:
    # Regression guard: 1024 truncated real answers, so neither default may drift
    # back down to it.
    assert AnthropicLLM(model_id="m")._max_tokens > 1024
    assert AnthropicLLM(model_id="m")._stream_max_tokens > 1024
