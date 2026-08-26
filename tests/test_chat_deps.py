import pytest

import industryiq.api.deps as deps
from industryiq.api.deps import get_chat_service
from industryiq.core.chat import ChatService


def _clear_caches() -> None:
    # get_chat_service builds the retrieval service, the turn orchestrator (planner
    # + capability registry) and the shared providers; clear the whole chain so a
    # monkeypatched store is picked up on rebuild. deps owns the list.
    deps.reset_caches()


def test_get_chat_service_uses_in_memory_when_asked_for_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("VECTOR_BACKEND", "memory")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    _clear_caches()
    assert isinstance(get_chat_service(), ChatService)
    _clear_caches()


def test_get_chat_service_stores_conversations_in_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Postgres still owns *conversations* -- retiring pgvector was about vectors only.

    The vector half of this test went away with the pgvector store (2026-08-26); the
    relational half is still load-bearing and is what this now pins.
    """
    recorded: dict[str, object] = {}

    class FakePgConversation:
        def __init__(self, dsn: str) -> None:
            recorded["conversation_dsn"] = dsn

    monkeypatch.setenv("RAG_PROVIDER", "fake")
    monkeypatch.setenv("VECTOR_BACKEND", "memory")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@host/db")
    monkeypatch.setattr("industryiq.api.deps.PgConversationStore", FakePgConversation)
    _clear_caches()
    assert isinstance(get_chat_service(), ChatService)
    assert recorded["conversation_dsn"] == "postgresql://u:p@host/db"
    _clear_caches()
