"""Direct Anthropic API implementation of the LLM interface (local/dev).

The cloud-API counterpart to :class:`industryiq.core.bedrock.BedrockLLM`: the same
Claude models, but authenticated with an ``ANTHROPIC_API_KEY`` instead of an AWS
IAM role. Selected by ``RAG_PROVIDER=anthropic`` for local testing, where real
Bedrock credentials are inconvenient.

Satisfies the same :class:`~industryiq.core.generation.GenerativeLLM` protocol as
the fakes and the Bedrock provider, so it is a drop-in alternative chosen in
:mod:`industryiq.api.deps`.

It is also the one place that sees Anthropic's ``anthropic-ratelimit-*`` response
headers, which name the org's real RPM/ITPM/OTPM ceilings. An optional
:class:`~industryiq.core.ratelimit.RateLimitObserver` records them so the limiter
can be configured against measured limits instead of guessed ones -- the Bedrock
adapter has no equivalent, because AWS reports quota through its own channels.

The second optional listener, a :class:`~industryiq.core.usage.UsageRecorder`, is the
other half of that: the headers say what the ceiling *is*, the recorder says what we
actually spend against it. Unlike the headers, usage rides on the parsed message, so
the Bedrock adapter records it identically.
"""

from collections.abc import Iterator

from anthropic import Anthropic

from industryiq.core.generation import GenerativeLLM
from industryiq.core.ratelimit import RateLimitObserver
from industryiq.core.usage import UsageRecorder


class AnthropicLLM(GenerativeLLM):
    """Text generation from Anthropic's Claude API (api-key auth).

    ``max_tokens`` is a hard ceiling on one response, and the model is not told about
    it -- past the cap the answer is simply cut off with ``stop_reason="max_tokens"``.
    The streamed ceiling is the larger of the two on purpose: a non-streamed request
    sized for a very long answer risks an SDK HTTP timeout, while a streamed one does
    not, so streaming is where the headroom belongs. (The old 1024 default silently
    truncated any long answer -- notably complex synthesis composed from several
    subtask findings.)
    """

    def __init__(
        self,
        model_id: str = "claude-sonnet-4-6",
        api_key: str | None = None,
        max_tokens: int = 16_000,
        stream_max_tokens: int = 64_000,
        observer: RateLimitObserver | None = None,
        usage: UsageRecorder | None = None,
    ) -> None:
        self._model_id = model_id
        self._max_tokens = max_tokens
        self._stream_max_tokens = stream_max_tokens
        # ``None`` = don't look at the headers, which is what every test wants.
        self._observer = observer
        # Likewise optional, but on a different axis: the observer needs the raw
        # response, the recorder only needs the parsed one.
        self._usage = usage
        # api_key=None lets the SDK fall back to the ANTHROPIC_API_KEY env var.
        self._client = Anthropic(api_key=api_key)

    def generate(self, prompt: str) -> str:
        if self._observer is None:
            message = self._client.messages.create(
                model=self._model_id,
                max_tokens=self._max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
        else:
            # ``with_raw_response`` keeps the headers, which the parsed message drops.
            # It is only taken when someone is listening, so the default path stays
            # byte-for-byte the call it always was.
            raw = self._client.messages.with_raw_response.create(
                model=self._model_id,
                max_tokens=self._max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            self._observer.record(raw.headers)
            message = raw.parse()
        if self._usage is not None:
            self._usage.record(message.usage)
        return "".join(block.text for block in message.content if block.type == "text")

    def stream(self, prompt: str) -> Iterator[str]:
        """Stream the completion.

        Deliberately not *observed*: the streaming helper does not hand back a raw
        response, and the limits are an account property that every non-streamed
        call already reports. Reading them here would add a code path for no
        information the observer does not already have.

        Usage is a different matter and *is* recorded, because streamed synthesis is
        exactly where the long outputs live -- excluding it would bias the output-token
        mean low, and that mean is the whole point. Two consequences, both accepted:
        the totals only land once the stream is drained (an abandoned iterator records
        nothing, and the tokens it did spend go uncounted), and the read is guarded,
        because a telemetry failure must not surface as a failed answer.
        """
        with self._client.messages.stream(
            model=self._model_id,
            max_tokens=self._stream_max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            yield from stream.text_stream
            if self._usage is not None:
                try:
                    self._usage.record(stream.get_final_message().usage)
                except Exception:  # noqa: BLE001 -- telemetry never fails the answer
                    pass
