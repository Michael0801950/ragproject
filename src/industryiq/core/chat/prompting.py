"""Pure prompt construction for chat -- no I/O, no provider, fully testable.

Separated from :class:`ChatService` (Single Responsibility): the service decides
*when* to build a prompt; these functions decide *what* it says. Mirrors the
existing :func:`industryiq.core.generation.build_prompt`.

Only the routing and answer prompts live here. The query-condense prompt is a
retrieval concern and lives in :mod:`industryiq.core.retrieval.prompting`; the
shared :func:`~industryiq.core.conversation.format_history` helper is imported
from the neutral conversation module.
"""

from industryiq.core.conversation import Turn, format_history
from industryiq.core.spotlighting import UNTRUSTED_PREAMBLE, format_context
from industryiq.core.vectorstore import Hit

# Bump when either prompt below changes. v2 = untrusted-content fencing (P0-3).
PROMPT_VERSION = "chat-v2"


def build_route_prompt(
    history: list[Turn], question: str, kb_description: str, external_tool: str = ""
) -> str:
    """Prompt that classifies a question into the three answer tiers.

    ``kb_description`` tells the model what the knowledge base contains, so it can
    judge scope instead of guessing blind. ``external_tool`` names a capability that
    can reach information the corpus does not hold (today: web search) -- when one is
    wired, a question needing current or external facts is COMPLEX, because only the
    planner tier can dispatch that tool. When it is empty the cue is omitted entirely:
    routing a question to a tool the registry does not have would strand it on a tier
    that cannot answer it any better than a plain lookup.

    The reply is one word: ``NONE`` / ``SIMPLE`` / ``COMPLEX``.
    """
    history_block = f"Conversation so far:\n{format_history(history)}\n\n" if history else ""
    external_cue = (
        f"\n- COMPLEX also covers anything needing CURRENT or EXTERNAL information the "
        f"knowledge base does not hold -- recent news, post-cutoff figures, or entities "
        f"outside it -- because the {external_tool} capability is only reachable from this "
        f"tier."
        if external_tool
        else ""
    )
    return (
        f"The knowledge base contains {kb_description}. Classify how to answer the "
        "question, replying with ONE word:\n"
        "- NONE: greetings, small talk, or questions about this conversation itself "
        "-- no lookup needed.\n"
        "- SIMPLE: one focused question answerable by a single knowledge-base lookup.\n"
        "- COMPLEX: needs several lookups, a comparison across multiple industries or "
        "entities, or multi-step reasoning."
        f"{external_cue}\n\n"
        f"{history_block}"
        f"Question: {question}\n\n"
        "Classification (NONE/SIMPLE/COMPLEX):"
    )


def build_chat_prompt(history: list[Turn], question: str, hits: list[Hit]) -> str:
    """Assemble the grounded answer prompt from history, question, and chunks.

    Each chunk is numbered so the model can cite it as ``[n]``, and each chunk's text
    is fenced as untrusted data (:mod:`industryiq.core.spotlighting`). History and the
    question stay unfenced: they are the user's own words, and the trust boundary here
    is drawn around what the *corpus* supplied.
    """
    history_block = f"Conversation so far:\n{format_history(history)}\n\n" if history else ""
    return (
        "You are a helpful assistant. Answer the question using only the context "
        "below and the conversation so far. Cite sources as [n]. If the context "
        "does not contain the answer, say so.\n\n"
        f"{UNTRUSTED_PREAMBLE}\n\n"
        f"{history_block}"
        f"Context:\n{format_context(hits)}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
