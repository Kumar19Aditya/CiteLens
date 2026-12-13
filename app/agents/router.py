"""Two-stage intent router.

Stage 1 – deterministic rules (regex) extract hard signals: page numbers, history/summary/
          translation/image/proofread keywords. Works even when every LLM is down.
Stage 2 – an LLM (fast tier, JSON mode) sees the question, the documents' profiles, recent
          conversation and the rule hints, and returns a structured route + a standalone
          (coreference-resolved) search query.
The two are merged and validated against the real documents (page ranges, doc ids).
"""
import json
import logging
import re

from app.agents.base import INTENTS, AgentContext, Route
from app.agents.common import history_text
from app.services import llm
from app.services.media import clock, page_at
from app.utils.text import truncate_tokens

log = logging.getLogger(__name__)

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10, "last": -1, "final": -1}
LANGS = ("english hindi bengali marathi tamil telugu kannada malayalam gujarati punjabi urdu odia "
         "french german spanish portuguese italian dutch russian ukrainian polish turkish arabic persian "
         "hebrew chinese mandarin japanese korean vietnamese thai indonesian malay swahili greek czech "
         "swedish norwegian danish finnish romanian hungarian").split()

R_RANGE = re.compile(r"\b(?:pages?|pg\.?|pp\.?)\s*(?:no\.?|number|#)?\s*(\d{1,4})\s*(?:-|–|to|through|till|until)\s*(\d{1,4})", re.I)
R_LIST = re.compile(r"\b(?:pages?|pg\.?|p\.)\s*(?:no\.?|number|#)?\s*(\d{1,4}(?:\s*(?:,|and|&)\s*\d{1,4})*)", re.I)
R_NTH = re.compile(r"\b(\d{1,4})(?:st|nd|rd|th)\s+page", re.I)
R_ORD = re.compile(r"\b(" + "|".join(ORDINALS) + r")\s+page", re.I)
R_TIME = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)(?![\d:])(?!\s*[ap]\.?m)|"
                    r"\b(\d{1,3})\s*(?:minutes?|mins?)\b(?:\s*(?:and\s*)?(\d{1,2})\s*(?:seconds?|secs?)\b)?\s*(?:mark|into|in\b)|"
                    r"\b(?:at|around)\s+(?:the\s+)?(\d{1,3})\s*(?:minutes?|mins?)\b(?:\s*(?:and\s*)?(\d{1,2})\s*(?:seconds?|secs?)\b)?", re.I)
R_PLAYBACK = re.compile(r"\b(sa(?:y|ys|id|ying)|talk\w*|speak\w*|mention\w*|discuss\w*|video|audio|recording|clip|play|jump|go\s+to|take\s+me|moment|mark|frame|screen|shown?|visible|picture|image)\b", re.I)
R_SECONDS = re.compile(r"(?<![\d:.])(\d{1,4})\s*(?:-\s*)?(?:seconds?|secs?|s)\b", re.I)
R_HISTORY = re.compile(
    r"\b((my|previous|earlier|past|last|prior|all)\s+(questions?|queries|chats?|messages?|conversation)|"
    r"what\s+(did|have)\s+i\s+(ask|say|said|asked)|chat\s+history|conversation\s+history|"
    r"what\s+did\s+you\s+(say|answer|tell|reply)|your\s+(previous|last|earlier)\s+(answer|response|reply))", re.I)
R_SUMMARY = re.compile(r"\b(summar\w*|overview|gist|tl;?dr|key\s+(points|takeaways)|main\s+points|synopsis|recap)\b", re.I)
R_TRANSLATE = re.compile(r"\btranslat\w*\b", re.I)
R_LANG = re.compile(r"\b(?:in|into|to)\s+(" + "|".join(LANGS) + r")\b", re.I)
R_IMAGE = re.compile(r"\b(images?|pictures?|photos?|photographs?|figures?|fig\.?|diagrams?|charts?|graphs?|"
                     r"illustrations?|logos?|screenshots?|visuals?|drawings?|maps?|plots?|infographics?)\b", re.I)
R_SEEN = re.compile(r"\b(show(?:n|s|ing)?|see[ns]?|visible|display(?:ed|s)?|on\s+(?:the\s+)?screen|slides?|appears?|look(?:s|ing)?\s+like)\b", re.I)
R_SAID = re.compile(r"\b(sa(?:y|ys|id|ying)|talk\w*|speak\w*|mention\w*|explain\w*|discuss\w*|tell\w*)\b", re.I)
R_PROOF = re.compile(r"\b(spell\w*|grammar\w*|grammatical|typos?|proof\s?read\w*|punctuation|misspell\w*)\b", re.I)
R_SMALLTALK = re.compile(r"^\s*(hi+|hello|hey|hii+|yo|thanks?|thank\s+you|ok(ay)?|cool|great|good\s+(morning|"
                         r"afternoon|evening|night)|bye|who\s+are\s+you|what\s+can\s+you\s+do)\W*$", re.I)
R_RAW = re.compile(r"\b(extract|verbatim|exact\s+text|full\s+text|raw\s+text|give\s+me\s+the\s+text|"
                   r"show\s+(me\s+)?(the\s+)?(text|content)|what\s+is\s+written)\b", re.I)
R_LIST_Q = re.compile(r"\b(list|what\s+(were|are|was)|show)\b.*\b(my|previous|earlier|past|all)\b.*\bquestions?\b", re.I)
R_LAST_ANSWER = re.compile(r"\b(your|the|that|this|above|previous|last)\s+(answer|response|reply|summary|text)\b", re.I)


def extract_pages(q: str) -> list[int]:
    pages: list[int] = []
    for a, b in R_RANGE.findall(q):
        a, b = int(a), int(b)
        if a <= b and b - a <= 2000:
            pages.extend(range(a, b + 1))
    if not pages:
        for grp in R_LIST.findall(q):
            pages.extend(int(n) for n in re.findall(r"\d{1,4}", grp))
    pages.extend(int(n) for n in R_NTH.findall(q))
    pages.extend(ORDINALS[w.lower()] for w in R_ORD.findall(q))
    return list(dict.fromkeys(pages))


def extract_time(q: str) -> float | None:
    """A moment in a recording: "at 2:15", "1:02:15", "at 3 minutes 20 seconds", "5 min into the video"."""
    m = R_TIME.search(q)
    if not m:  # "the 53 sec frame"
        s = R_SECONDS.search(q)
        return int(s[1]) if s and R_PLAYBACK.search(q) else None
    if m[3]:
        return int(m[1] or 0) * 3600 + int(m[2]) * 60 + int(m[3])
    # "blood pressure at 10 minutes" is about a patient, not about the recording
    return int(m[4] or m[6]) * 60 + int(m[5] or m[7] or 0) if R_PLAYBACK.search(q) else None


def rule_route(q: str) -> Route:
    r = Route(standalone_query=q, routed_by="rules")
    r.pages = extract_pages(q)
    lang = R_LANG.search(q)
    if R_SMALLTALK.match(q):
        r.intent = "smalltalk"
    elif R_HISTORY.search(q):
        r.intent = "chat_history"
        r.history_mode = "list_questions" if R_LIST_Q.search(q) else "query"
    elif R_TRANSLATE.search(q):
        r.intent = "translation"
        r.target_language = lang.group(1).title() if lang else None
        r.translate_target = "last_answer" if R_LAST_ANSWER.search(q) and not r.pages else "document"
    elif R_PROOF.search(q):
        r.intent = "proofread"
    elif R_IMAGE.search(q) and r.pages:
        r.intent = "image_qa"
    elif R_SUMMARY.search(q):
        r.intent = "summary"
    elif r.pages:
        r.intent = "page_content"
        r.raw_text = bool(R_RAW.search(q))
    else:
        r.intent = "contextual"
    if lang and r.intent in ("summary", "contextual", "page_content"):
        r.target_language = lang.group(1).title()
    return r


ROUTER_SYSTEM = f"""You are the router of a document question-answering system. Classify the user's latest message and plan how to answer it. Reply with JSON only.

Intents:
- page_content: about specific page number(s) ("what is on page 4", "explain page 2-3"). Needs pages.
- contextual: a question whose answer must be searched in the documents' content.
- summary: summarise / overview of the whole document or of a page range.
- translation: translate the document, some pages, or the assistant's previous answer.
- chat_history: about this conversation itself ("what were my previous questions", "what did you say about X").
- image_qa: about an image, figure, chart, diagram, photo on the page(s), or about what is shown on screen in a video.
- proofread: find spelling, grammar or punctuation errors.
- smalltalk: greetings, thanks, "what can you do".
- out_of_context: clearly unrelated to the documents AND not general conversation (e.g. weather, sports scores, writing unrelated code). If the question could plausibly be answered by the documents, choose contextual instead — when unsure, never choose out_of_context.

JSON schema:
{{"intent": one of {list(INTENTS)},
 "pages": [int]  (page numbers mentioned; use -1 for "last page"; [] if none),
 "documents": [str] (file names the user refers to; [] = all),
 "target_language": str|null,
 "translate_target": "document"|"last_answer",
 "standalone_query": str (the question made self-contained by resolving references to the conversation; same language as the user. Never add names, dates, years or topics that are in neither the message nor the conversation. If nothing needs resolving, repeat the message unchanged),
 "search_queries": [str] (1-3 diverse search queries for retrieval, include an English one if the question is not English),
 "raw_text": bool (user wants the verbatim text of a page),
 "history_mode": "list_questions"|"query",
 "image_index": int|null (1-based, if a specific image on the page is meant),
 "focus": str|null (summary: specific focus/length/style instructions, else null),
 "reason": str (short)}}"""


def _docs_brief(ctx: AgentContext) -> str:
    rows = []
    for d in ctx.docs:
        prof = d.get("profile") or {}
        rows.append({
            "file": d["filename"], "pages": d.get("page_count"), "title": prof.get("title"),
            "summary": prof.get("summary"), "topics": prof.get("topics"), "has_images": bool(d.get("image_count")),
            **({"recording": d["kind"], "length": clock(d["duration"])} if d.get("page_times") else {}),
        })
    return truncate_tokens(json.dumps(rows, ensure_ascii=False), 1500)


def _match_doc(name: str, docs: list[dict]) -> str | None:
    n = (name or "").lower().strip()
    if not n:
        return None
    for d in docs:
        fn = d["filename"].lower()
        title = ((d.get("profile") or {}).get("title") or "").lower()
        if n == fn or n in fn or fn.rsplit(".", 1)[0] in n or (title and (n in title or title in n)):
            return d["_id"]
    return None


async def route(ctx_like: AgentContext) -> Route:
    q = ctx_like.question
    docs = ctx_like.docs
    rules = rule_route(q)
    if rules.intent == "smalltalk":
        return rules

    try:
        data, model = await llm.chat_json(
            [
                {"role": "system", "content": ROUTER_SYSTEM},
                {"role": "user", "content": (
                    f"DOCUMENTS:\n{_docs_brief(ctx_like)}\n\nCONVERSATION SO FAR:\n"
                    f"{history_text(ctx_like, turns=3, max_tokens=900) or '(none)'}\n\n"
                    f"RULE-BASED HINTS: intent={rules.intent}, pages={rules.pages}\n\n"
                    f"USER MESSAGE: {q}"
                )},
            ],
            tier="fast",
            max_tokens=600,
        )
    except Exception as e:  # noqa: BLE001
        log.info("LLM router unavailable, using rules: %s", e)
        return rules
    if not isinstance(data, dict):
        return rules

    r = Route(routed_by="llm")
    intent = str(data.get("intent", "")).strip()
    r.intent = intent if intent in INTENTS else rules.intent
    try:
        r.pages = [int(p) for p in data.get("pages") or [] if str(p).lstrip("-").isdigit()]
    except (TypeError, ValueError):
        r.pages = []
    if not r.pages:
        r.pages = rules.pages
    r.doc_ids = [i for i in (_match_doc(n, docs) for n in data.get("documents") or []) if i]
    r.target_language = data.get("target_language") or rules.target_language
    r.translate_target = data.get("translate_target") if data.get("translate_target") in ("document", "last_answer") else rules.translate_target
    r.standalone_query = (data.get("standalone_query") or q).strip()
    r.search_queries = [s for s in (data.get("search_queries") or []) if isinstance(s, str) and s.strip()][:3]
    r.raw_text = bool(data.get("raw_text")) or rules.raw_text
    r.history_mode = data.get("history_mode") if data.get("history_mode") in ("list_questions", "query") else rules.history_mode
    r.image_index = data.get("image_index") if isinstance(data.get("image_index"), int) else None
    r.focus = data.get("focus") or None
    r.reason = str(data.get("reason", ""))[:200] + f" (model={model})"

    # rules have the final say on unambiguous structural signals
    if rules.intent == "chat_history" and r.intent in ("contextual", "out_of_context"):
        r.intent = "chat_history"
    if rules.intent == "proofread" and r.intent in ("contextual", "out_of_context"):
        r.intent = "proofread"
    return r


def validate(r: Route, ctx: AgentContext) -> Route:
    """Make the route executable against the actual documents in scope."""
    recordings = [d for d in ctx.target_docs if d.get("page_times")]
    t = extract_time(ctx.question) if recordings and r.intent in ("page_content", "contextual", "image_qa", "out_of_context") else None
    if t is not None and any(t <= d["duration"] for d in recordings):
        doc = next(d for d in recordings if t <= d["duration"])
        # "what is shown at 2:15" needs the picture; "what is said at 2:15" only the words; otherwise look at both
        seen = R_SEEN.search(ctx.question) or R_IMAGE.search(ctx.question)
        picture = doc.get("kind") == "video" and (seen or not R_SAID.search(ctx.question))
        r.intent = "image_qa" if picture else "page_content"
        r.doc_ids, r.time, r.raw_text, r.pages = [doc["_id"]], float(t), False, [page_at(doc, t)]
    if r.intent == "page_content" and not r.pages:
        r.intent = "contextual"
    if not r.standalone_query:
        r.standalone_query = ctx.question
    return r
