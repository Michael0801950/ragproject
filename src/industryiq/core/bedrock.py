"""Amazon Bedrock implementations of the Embedder and LLM interfaces.

* :class:`BedrockEmbedder` -- Amazon Titan Text Embeddings v2 (via boto3).
* :class:`BedrockLLM` -- Anthropic Claude (via the Anthropic Bedrock SDK).

Both satisfy the same Protocols as the offline fakes, so they are drop-in
replacements selected by configuration in ``api.deps``.

Bedrock reports rate-limit quota through AWS rather than in response headers, so there
is no counterpart here to the Anthropic adapter's ``RateLimitObserver``. Token *usage*
is a different story: ``AnthropicBedrock`` returns the same SDK message shape, so the
same :class:`~industryiq.core.usage.UsageRecorder` measures both providers.
"""

import json
from collections.abc import Iterator

import boto3
from anthropic import AnthropicBedrock

from industryiq.core.embeddings import Embedder
from industryiq.core.generation import GenerativeLLM
from industryiq.core.usage import UsageRecorder


class BedrockEmbedder(Embedder):
    """Text embeddings from Amazon Titan Text Embeddings v2."""

    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region: str = "us-east-1",
        dim: int = 1024,
    ) -> None:
        self._model_id = model_id
        self._dim = dim
        self._client = boto3.client("bedrock-runtime", region_name=region)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Titan embeds one text per call; loop over the batch.
        vectors: list[list[float]] = []
        for text in texts:
            response = self._client.invoke_model(
                modelId=self._model_id,
                body=json.dumps({"inputText": text, "dimensions": self._dim, "normalize": True}),
            )
            payload = json.loads(response["body"].read())
            vectors.append(payload["embedding"])
        return vectors


class BedrockLLM(GenerativeLLM):
    """Text generation from Anthropic Claude on Amazon Bedrock.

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
        model_id: str = "us.anthropic.claude-sonnet-4-6",
        region: str = "us-east-1",
        max_tokens: int = 16_000,
        stream_max_tokens: int = 64_000,
        usage: UsageRecorder | None = None,
    ) -> None:
        self._model_id = model_id
        self._max_tokens = max_tokens
        self._stream_max_tokens = stream_max_tokens
        self._usage = usage
        self._client = AnthropicBedrock(aws_region=region)

    def generate(self, prompt: str) -> str:
        message = self._client.messages.create(
            model=self._model_id,
            max_tokens=self._max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if self._usage is not None:
            self._usage.record(message.usage)
        return "".join(block.text for block in message.content if block.type == "text")

    def stream(self, prompt: str) -> Iterator[str]:
        """Stream the completion, recording usage once the stream is drained.

        Same bargain as the Anthropic adapter: an abandoned iterator records nothing,
        and the read is guarded so a telemetry failure cannot surface as a failed
        answer.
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
