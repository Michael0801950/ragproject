from industryiq.core.chat.adapters.routing import AlwaysRetrieveRouter, LlmRouter
from industryiq.core.chat.models import Turn
from industryiq.core.generation import FakeLLM

KB = "industry analysis reports"


def test_always_router_retrieves_without_planning() -> None:
    decision = AlwaysRetrieveRouter().route([], "anything")
    assert decision.should_retrieve is True
    assert decision.needs_planning is False


def test_llm_router_simple_retrieves_without_planning() -> None:
    decision = LlmRouter(FakeLLM(response="SIMPLE"), KB).route([], "outlook for the EV market?")
    assert decision.should_retrieve is True
    assert decision.needs_planning is False


def test_llm_router_complex_escalates_to_planning() -> None:
    decision = LlmRouter(FakeLLM(response="COMPLEX"), KB).route([], "compare AI and semis")
    assert decision.should_retrieve is True
    assert decision.needs_planning is True


def test_llm_router_none_skips_retrieval() -> None:
    decision = LlmRouter(FakeLLM(response="NONE"), KB).route([], "hello there")
    assert decision.should_retrieve is False
    assert decision.needs_planning is False


def test_llm_router_unrecognized_verdict_defaults_to_simple_retrieve() -> None:
    decision = LlmRouter(FakeLLM(response="???"), KB).route([], "something")
    assert decision.should_retrieve is True
    assert decision.needs_planning is False


def test_llm_router_injects_kb_description_into_the_prompt() -> None:
    llm = FakeLLM(response="SIMPLE")
    LlmRouter(llm, KB).route([Turn("hi", "hello")], "and the pricing?")
    assert llm.last_prompt is not None
    assert KB in llm.last_prompt  # the model is told what the KB holds
    assert "and the pricing?" in llm.last_prompt
    assert "COMPLEX" in llm.last_prompt  # the 3-way vocabulary is in the prompt


# --- web-aware routing (P1-10) ----------------------------------------------------


def test_route_prompt_omits_the_external_cue_when_no_tool_is_wired() -> None:
    # Escalating a web question to a tier with no web tool trades a bad answer for a
    # slower one, so the cue is absent unless the capability actually exists.
    llm = FakeLLM(response="SIMPLE")
    LlmRouter(llm, KB).route([], "what happened last week?")
    assert llm.last_prompt is not None
    assert "CURRENT or EXTERNAL" not in llm.last_prompt


def test_route_prompt_names_the_external_tool_when_one_is_wired() -> None:
    llm = FakeLLM(response="COMPLEX")
    LlmRouter(llm, KB, "web_search").route([], "what happened last week?")
    assert llm.last_prompt is not None
    assert "CURRENT or EXTERNAL" in llm.last_prompt
    assert "web_search" in llm.last_prompt


def test_web_awareness_does_not_change_how_a_verdict_is_read() -> None:
    # The cue steers the model's classification; it must not alter the mapping from
    # verdict to RouteDecision.
    for verdict, retrieve, planning in [
        ("COMPLEX", True, True),
        ("SIMPLE", True, False),
        ("NONE", False, False),
    ]:
        decision = LlmRouter(FakeLLM(response=verdict), KB, "web_search").route([], "q")
        assert (decision.should_retrieve, decision.needs_planning) == (retrieve, planning)
