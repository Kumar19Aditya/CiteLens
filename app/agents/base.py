"""Shared agent types."""
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field

Emit = Callable[[str, dict], Awaitable[None]]


async def _noop(event: str, data: dict) -> None:  # pragma: no cover
    return None


INTENTS = (
    "page_content",   # questions about specific page(s) → Mongo page text, no vector search
    "contextual",     # semantic question over the documents → hybrid vector search
    "summary",        # whole-document / page-range summary → parallel map-reduce
    "translation",    # translate document pages (or the last answer)
    "chat_history",   # questions about the conversation itself → Mongo messages
    "image_qa",       # questions about images/figures on a page → VLM
    "proofread",      # spelling / grammar / punctuation check
    "smalltalk",      # greetings, thanks
    "out_of_context", # unrelated to the documents → reject
)


@dataclass
class Route:
    intent: str = "contextual"
    pages: list[int] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)       # documents the question targets
    target_language: str | None = None
    translate_target: str = "document"                     # document | last_answer
    standalone_query: str = ""
    time: float | None = None                              # moment in a recording, in seconds
    search_queries: list[str] = field(default_factory=list)
    raw_text: bool = False                                 # user wants verbatim page text
    history_mode: str = "query"                            # list_questions | query
    image_index: int | None = None
    focus: str | None = None                               # summary focus / instructions
    reason: str = ""
    routed_by: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AgentContext:
    session: dict
    question: str
    docs: list[dict]          # ready documents in scope
    route: Route
    history: list[dict]       # recent messages (oldest first), excluding current question
    memory_summary: str | None
    options: dict
    emit: Emit = _noop
    draft: str = ""           # text shown to the user so far, not checked yet
    corrected: int = 0        # unsupported statements taken out after checking

    async def show_draft(self, text: str) -> None:
        self.draft = text
        await self.emit("draft", {"text": text})

    def doc(self, doc_id: str) -> dict | None:
        return next((d for d in self.docs if d["_id"] == doc_id), None)

    @property
    def target_docs(self) -> list[dict]:
        if self.route.doc_ids:
            sel = [d for d in self.docs if d["_id"] in self.route.doc_ids]
            if sel:
                return sel
        return self.docs


@dataclass
class AgentResult:
    answer: str
    citations: list[dict] = field(default_factory=list)
    data: dict = field(default_factory=dict)
    store_response: bool = True
    grounded: bool | None = None
    models: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


NOT_FOUND = "NOT_FOUND"
NOT_FOUND_MESSAGE = (
    "I couldn't find information about this in the selected document(s). "
    "Try rephrasing, mentioning a page number, or attaching the document that covers it."
)
LLM_DOWN_MESSAGE = (
    "The language models are temporarily unavailable (rate limits or provider outage). "
    "Your question was saved — please retry in a minute."
)
