"""Tests for the capabilities (industry-analysis, web-search) and the failure hook."""

from types import SimpleNamespace

import pytest

from industryiq.core.agents.capabilities import (
    MAX_WEB_SEARCH_RESUMES,
    CrashOnceHook,
    IndustryAnalysisCapability,
    WebSearchCapability,
    WorkerCrash,
)
from industryiq.core.agents.ports import Capability
from industryiq.core.generation import FakeLLM
from industryiq.core.vectorstore import Hit


class _FakeCorpus:
    """Records the query it was asked, returns a fixed hit list (CorpusRetriever shape)."""

    def __init__(self, hits: list[Hit]) -> None:
        self._hits = hits
        self.last_query: str | None = None

    def retrieve_corpus(self, question: str, k: int = 6) -> list[Hit]:
        self.last_query = question
        return self._hits


def test_capability_returns_grounded_cited_envelope() -> None:
    hits = [
        Hit(id="1", score=0.91, metadata={"text": "AI market is large", "source": "McKinsey"}),
        Hit(id="2", score=0.80, metadata={"text": "growth continues", "title": "BCG report"}),
    ]
    cap = IndustryAnalysisCapability(_FakeCorpus(hits), FakeLLM("grounded answer"))
    result = cap.run({"industry": "AI", "question": "how big is the market?"})
    assert result.summary == "grounded answer"
    assert result.data == {"industry": "AI", "chunks": 2}
    assert [s["source"] for s in result.sources] == ["McKinsey", "BCG report"]


def test_capability_scopes_query_by_industry() -> None:
    corpus = _FakeCorpus([])
    cap = IndustryAnalysisCapability(corpus, FakeLLM())
    cap.run({"industry": "healthcare", "question": "adoption rate?"})
    assert corpus.last_query == "healthcare: adoption rate?"


def test_capability_satisfies_the_port() -> None:
    assert isinstance(IndustryAnalysisCapability(_FakeCorpus([]), FakeLLM()), Capability)


class _FakeMessages:
    """Records create() calls, returns a canned message (Anthropic client shape)."""

    def __init__(self, message: object) -> None:
        self._message = message
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self._message


class _FakeAnthropic:
    def __init__(self, message: object) -> None:
        self.messages = _FakeMessages(message)


def _web_message(content: list[object], stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(content=content, stop_reason=stop_reason)


def test_web_search_capability_extracts_answer_and_deduped_sources() -> None:
    search_result = SimpleNamespace(
        type="web_search_tool_result",
        content=[
            SimpleNamespace(type="web_search_result", url="https://a.com", title="A"),
            SimpleNamespace(type="web_search_result", url="https://b.com", title="B"),
        ],
    )
    answer = SimpleNamespace(
        type="text",
        text="the web answer",
        citations=[SimpleNamespace(url="https://a.com", title="A")],  # dup of a result
    )
    client = _FakeAnthropic(_web_message([search_result, answer]))
    result = WebSearchCapability(model_id="claude-sonnet-4-6", client=client).run(
        {"question": "latest AI chip news?"}
    )
    assert result.summary == "the web answer"
    assert [s["source"] for s in result.sources] == ["https://a.com", "https://b.com"]  # deduped


def test_web_search_capability_declares_the_server_tool() -> None:
    client = _FakeAnthropic(_web_message([]))
    WebSearchCapability(model_id="claude-sonnet-4-6", client=client, max_searches=3).run(
        {"question": "q"}
    )
    call = client.messages.calls[0]
    tool = call["tools"][0]  # type: ignore[index]
    assert tool["type"] == "web_search_20260209"
    assert tool["name"] == "web_search"
    assert tool["max_uses"] == 3
    assert call["messages"][0]["content"] == "q"  # type: ignore[index]


def test_web_search_capability_satisfies_the_port() -> None:
    capability = WebSearchCapability(model_id="m", client=_FakeAnthropic(_web_message([])))
    assert isinstance(capability, Capability)


def test_crash_once_hook_fires_once_per_node() -> None:
    hook = CrashOnceHook()
    with pytest.raises(WorkerCrash):
        hook("n1")
    hook("n1")  # second time on the same node: passes through
    with pytest.raises(WorkerCrash):
        hook("n2")  # a different node still crashes its first time


def test_no_failure_targeting_limits_crashes() -> None:
    hook = CrashOnceHook(nodes={"n2"})
    hook("n1")  # not targeted -> never crashes
    with pytest.raises(WorkerCrash):
        hook("n2")


class _PausingMessages:
    """Pauses for a fixed number of turns, reporting searches spent on each response."""

    def __init__(self, pauses: int, searches_each: int) -> None:
        self._pauses = pauses
        self._searches_each = searches_each
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        paused = len(self.calls) <= self._pauses
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="answer", citations=[])],
            stop_reason="pause_turn" if paused else "end_turn",
            usage=SimpleNamespace(
                server_tool_use=SimpleNamespace(web_search_requests=self._searches_each)
            ),
        )


class _PausingAnthropic:
    def __init__(self, pauses: int, searches_each: int) -> None:
        self.messages = _PausingMessages(pauses, searches_each)


def _budgets(client: _PausingAnthropic) -> list[int]:
    """max_uses granted per call. A call with no tools is the final answer-only turn."""
    return [
        c["tools"][0]["max_uses"]  # type: ignore[index]
        for c in client.messages.calls
        if c["tools"]  # type: ignore[index]
    ]


def test_the_search_budget_is_spent_down_across_the_resume_loop() -> None:
    """``max_uses`` is per-request, so a resumed loop used to get a fresh budget each time.

    With ``max_searches=5`` and a loop bounded at ``max_searches + 2``, the real ceiling
    was 5 x 7 = 35 searches for a configured 5 -- and searches are the server tool's own
    billable unit, charged on top of the tokens their results consume. The budget now
    carries across iterations.
    """
    client = _PausingAnthropic(pauses=3, searches_each=2)
    WebSearchCapability(model_id="m", client=client, max_searches=5).run({"question": "q"})
    assert _budgets(client) == [5, 3, 1]  # 5 -> spent 2 -> spent 2 -> exhausted


def test_an_exhausted_budget_still_buys_an_answer() -> None:
    """``pause_turn`` means the model stopped mid-turn, so its content so far is search
    results and maybe partial prose -- often with no answer in it. Returning that would
    trade an overspend for an empty summary. The last step withholds the tool and lets
    the model write from what it found."""
    client = _PausingAnthropic(pauses=99, searches_each=5)
    WebSearchCapability(model_id="m", client=client, max_searches=5).run({"question": "q"})
    calls = client.messages.calls
    assert len(calls) == 2  # the search call, then the answer-only call
    assert calls[0]["tools"], "the first call may search"
    assert calls[-1]["tools"] == [], "the last call may not"


def test_total_searches_never_exceed_the_configured_budget() -> None:
    """The property that failed before: the sum of granted budgets, not the per-call one."""
    client = _PausingAnthropic(pauses=99, searches_each=1)
    WebSearchCapability(model_id="m", client=client, max_searches=4).run({"question": "q"})
    assert _budgets(client) == [4, 3, 2, 1]
    # The old behaviour granted `max_searches` on every one of `max_searches + 2` calls.
    assert sum(_budgets(client)) < 4 * (4 + 2)


def test_the_resume_bound_is_independent_of_the_search_budget() -> None:
    """It used to be ``max_searches + 2``, so a wider search budget silently bought more
    round trips. They measure different things: resumes are provider calls, max_uses is
    web reads."""
    client = _PausingAnthropic(
        pauses=99, searches_each=0
    )  # never spends, so only the bound stops it
    WebSearchCapability(model_id="m", client=client, max_searches=20).run({"question": "q"})
    assert len(client.messages.calls) == MAX_WEB_SEARCH_RESUMES


def test_an_unreadable_usage_block_does_not_stall_the_loop() -> None:
    """Telemetry must never fail its request: an unreadable count reads as 0 spent, and
    the independent resume bound is what still terminates it."""
    client = _PausingAnthropic(pauses=99, searches_each=0)
    WebSearchCapability(model_id="m", client=client, max_searches=3).run({"question": "q"})
    assert len(client.messages.calls) == MAX_WEB_SEARCH_RESUMES
