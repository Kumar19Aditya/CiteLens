"""Grounded question answering.

* contextual   – hybrid retrieval → relevance gate → cited answer → groundedness verification
* page_content – page text straight from MongoDB (no vector search); verbatim mode needs no LLM
"""
import logging
import re

from app.agents.base import (LLM_DOWN_MESSAGE, NOT_FOUND, NOT_FOUND_MESSAGE, AgentContext, AgentResult)
from app.agents.common import citations_from_sources, history_text, load_pages, page_citations, resolve_pages
from app.config import settings
from app.services import llm, media, retrieval, visuals
from app.services.confidence import annotate_sources
from app.services.media import clock, timed_text
from app.services.retrieval import Source
from app.utils.text import estimate_tokens, normalize_ws, parse_json, truncate_tokens

log = logging.getLogger(__name__)

ANSWER_SYSTEM = f"""You are ASK AI, a meticulous document analyst. You answer strictly from the SOURCES provided.

Rules (follow all of them):
1. Use ONLY information stated in the SOURCES. Never use outside knowledge, never guess, never invent numbers, names, dates or quotes.
2. Cite every factual sentence with the source label(s) in square brackets, e.g. "Revenue grew 12% [S2]." Only cite labels that exist, and only in brackets: the reader does not know what "S2" is, so never write it as a word in a sentence.
3. If the SOURCES do not contain the answer, reply with exactly: {NOT_FOUND}
4. If the SOURCES only partially answer, answer the supported part and state clearly what is not covered.
5. Reproduce figures, units and names exactly as written. Prefer short direct quotes for key facts.
6. Answer in the language of the user's question unless asked otherwise. Use concise markdown (lists/tables when helpful)."""

CLARIFY_RULE = """

BEFORE ANSWERING, check whether the QUESTION is unclear. It is unclear when all of these are true:
- it asks for one thing (such as "the dose", "the price", "the deadline") without saying which drug, product, group, person, period or document it is about
- the conversation does not settle which one is meant
- the SOURCES give a different answer for each of 4 or more of them
If it is unclear, do NOT answer and do NOT list the answers. Reply with only this JSON:
{"clarify": "<one short question asking which one, in the language the QUESTION is written in>", "options": [{"label": "<name exactly as written in the SOURCES>", "question": "<the user's question completed with that name>"}]}
Give 4 to 6 options. This overrides rule 4.
With only 2 or 3 possible answers, give all of them, each clearly labelled.
A question that names what it is about, or asks for a list, a comparison, an overview, "all" or "each", is clear: answer it normally."""
ASSUME_RULE = """
7. If the QUESTION could mean several things, answer for the most likely one and begin by saying which one you assumed."""

RECORDING_RULE = """
8. SOURCES marked "recording" are transcripts. Marks like [2:15] are times: use them only when asked when something is said or shown, and never as a citation. Lines that start with "(on screen)" describe what the video shows, and "(text on screen)" lists words read from signs, slides and lists in the picture, separated by ";": call both "shown", never "said". They were read by a machine, so a letter may be wrong; when the user spells a name slightly differently, treat it as the same. When asked for all names, list every one that fits, each once, without leaving any out. Write such a long list compactly: names separated by commas, in one paragraph per source, with the source label once at the end of the paragraph. No table and no bullet per name. Skip headings, slogans and readings that are clearly broken pieces of a name."""

VERIFY_SYSTEM = """You are a strict fact verifier. Given SOURCES and an ANSWER, check every factual claim in the ANSWER against the SOURCES.
Reply JSON: {"verdict": "supported"|"partially_supported"|"unsupported", "unsupported_claims": [str]}
A claim is unsupported if it is not stated in or directly implied by the SOURCES. If a NOTE says two spellings are the same name, accept either. Citations style and wording do not matter."""


async def _answer(question: str, context: str, history: str, extra: str = "", language: str | None = None,
                  rule: str = "", on_draft: llm.OnDraft | None = None, effort: str | None = None) -> llm.LLMResult:
    lang = f"\nRespond in {language}." if language else ""
    user = (
        (f"CONVERSATION CONTEXT (for resolving references only, not a source of facts):\n{history}\n\n" if history else "")
        + f"SOURCES:\n{context}\n\nQUESTION: {question}{lang}{extra}"
    )
    return await llm.chat([{"role": "system", "content": ANSWER_SYSTEM + rule}, {"role": "user", "content": user}],
                          tier="main", max_tokens=2400, temperature=0.1, on_draft=on_draft, reasoning_effort=effort)


async def _verify(context: str, answer: str) -> dict | None:
    try:
        data, _ = await llm.chat_json(
            [{"role": "system", "content": VERIFY_SYSTEM},
             {"role": "user", "content": f"SOURCES:\n{context}\n\nANSWER:\n{answer}"}],
            tier="fast", max_tokens=600,
        )
        return data if isinstance(data, dict) else None
    except Exception as e:  # noqa: BLE001
        log.info("verification skipped: %s", e)
        return None


def _parse_clarify(text: str, question: str, context: str) -> dict | None:
    """The model's request to clarify, keeping only choices that really are in the sources."""
    if '"clarify"' not in text:
        return None
    try:
        data = parse_json(text)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("clarify"), str) or not isinstance(data.get("options"), list):
        return None
    known, options = normalize_ws(context).lower(), {}
    for o in data["options"]:
        label = normalize_ws(o.get("label")) if isinstance(o, dict) and isinstance(o.get("label"), str) else ""
        if label and len(label) <= 80 and label.lower() in known and isinstance(o.get("question"), str) and o["question"].strip():
            options.setdefault(label.lower(), {"label": label, "question": o["question"].strip()[:500]})
    options = list(options.values())[:6]
    if len(options) < 2:
        return None
    names = ", ".join(o["label"] for o in options)
    return {"question": data["clarify"].strip()[:300],
            "options": [*options, {"label": "Show all", "question": f"{question} Answer separately for each of these: {names}"}]}


async def _continue(ctx: AgentContext, question: str, context: str, answer: str, rule: str, models: list[str]) -> tuple[str, bool]:
    """A list that reached the length limit goes on with the sources it has not used yet. Returns it, and whether it is complete."""
    blocks = {m[1]: b for b in context.split("\n\n---\n\n") if (m := re.match(r"\[(S\d+)\]", b))}
    order = list(blocks)
    for _ in range(5):
        ends = [m for m in re.finditer(r"\[(S\d+)\]", answer) if m[1] in blocks]
        if not ends:
            return answer, False
        done = max(order.index(m[1]) for m in ends)
        answer = answer[: ends[-1].end()]  # what follows was cut off, so it is written again
        rest = order[done + 1 :]
        if not rest:
            return answer, True
        head = answer
        await ctx.emit("step", {"step": "answering", "sources": len(rest)})

        async def show(text: str, head: str = head) -> None:
            await ctx.show_draft(f"{head}\n\n{text}" if text else head)

        try:
            res = await _answer(question, "\n\n---\n\n".join(blocks[x] for x in rest), "", language=ctx.route.target_language, on_draft=show, effort="low",
                                rule=rule + "\nThis continues an answer that is already under way: give only what these SOURCES add, in the same form, without a heading or an introduction.")
        except llm.LLMUnavailable:
            return answer, False
        models.append(res.model)
        if NOT_FOUND not in res.text:
            answer = f"{head}\n\n{res.text.strip()}"
        if not res.cut:
            return answer, True
    return answer, False


def _all_in_sources(answer: str, context: str) -> bool:
    """For long lists: every item is literally in the sources. Exact, instant, and better at this than a model."""
    key = lambda t: "".join(c for c in t.lower() if c.isalnum())  # noqa: E731
    known = key(context)
    text = re.sub(r"\[S\d+\]|[*_`#]", " ", answer)
    items = [i for i in (key(x) for x in re.split(r"[,;|•\n]|\s-\s", text)) if 3 <= len(i) <= 60]
    missing = [i for i in items if i not in known]
    return len(items) >= 25 and len(missing) <= max(3, len(items) // 20)  # the rest are headings and joining words


def _may_clarify(ctx: AgentContext) -> bool:
    """Ask at most once: not when the user is already answering such a question."""
    last = next((m for m in reversed(ctx.history) if m["role"] == "assistant"), None)
    return bool(ctx.options.get("clarify", True)) and not (last and last.get("intent") == "clarify")


async def grounded_answer(ctx: AgentContext, question: str, context: str, clarify: bool = False) -> tuple[str | dict, bool | None, list[str], list[str]]:
    """Answer + self-verification + one corrective retry. Returns (answer, grounded, models, warnings).
    With clarify=True the answer can be a dict: {"question", "options"} to put to the user."""
    if clarify and re.search(r"\b(what|which|how|when|where|who|is|are|the|does|can)\b", question, re.I):
        question_rule = CLARIFY_RULE + " The QUESTION is in English, so write the JSON texts in English."
    else:
        question_rule = CLARIFY_RULE if clarify else ASSUME_RULE
    hist = history_text(ctx, max_tokens=800)
    spoken = RECORDING_RULE if any(d.get("page_times") for d in ctx.target_docs) else ""
    res = await _answer(question, context, hist, language=ctx.route.target_language, rule=question_rule + spoken, on_draft=ctx.show_draft)
    if '"clarify"' in res.text:
        ask = _parse_clarify(res.text, question, context) if clarify else None
        if ask:
            return ask, None, [res.model], []
        res = await _answer(question, context, hist, language=ctx.route.target_language, rule=ASSUME_RULE + spoken, on_draft=ctx.show_draft)
    models, warnings = [res.model], []
    answer = res.text.strip()
    if answer.strip().strip(".") == NOT_FOUND or answer.startswith(NOT_FOUND):
        return NOT_FOUND, True, models, warnings
    grounded: bool | None = None
    if res.cut:
        answer, complete = await _continue(ctx, question, context, answer, spoken, models)
    if res.cut and not complete:
        warnings.append("This answer reached its length limit, so it is not complete. Ask for a smaller part, for example “names shown between 0:30 and 0:58”.")
    if _all_in_sources(answer, context):
        return answer, True, models, warnings
    if settings.VERIFY_ANSWERS:
        await ctx.emit("step", {"step": "verifying"})
        v = await _verify(context, answer)
        if v is not None:
            grounded = v.get("verdict") == "supported"
            bad = [c for c in v.get("unsupported_claims") or [] if isinstance(c, str)]
            if not grounded and bad:
                await ctx.emit("step", {"step": "correcting", "unsupported": bad})
                try:
                    fix = await _answer(
                        question, context, hist, language=ctx.route.target_language, rule=spoken, on_draft=ctx.show_draft,
                        extra=("\n\nA previous draft contained these claims that are NOT supported by the sources: "
                               + "; ".join(bad[:8]) + ". Write the answer again without them."),
                    )
                    models.append(fix.model)
                    answer = fix.text.strip()
                    ctx.corrected = len(bad)
                    v2 = await _verify(context, answer)
                    grounded = v2 is None or v2.get("verdict") == "supported"
                    if v2 and not grounded:
                        warnings.append("Some statements could not be fully verified against the document: "
                                        + "; ".join((v2.get("unsupported_claims") or [])[:5]))
                except llm.LLMUnavailable:
                    warnings.append("Answer could not be re-verified; treat uncited statements with caution.")
    return answer, grounded, models, warnings


def _question(ctx: AgentContext) -> str:
    """The rewritten question is only needed to resolve references to earlier turns; otherwise
    answer the user's own words, since a rewrite can add details the user never asked for."""
    return (ctx.route.standalone_query or ctx.question) if ctx.history else ctx.question


def _misheard(sources: list[Source], question: str) -> tuple[str, list[str]]:
    """Names in the question that a transcript spells differently: a note for the model, and a warning for the user."""
    pairs = media.sound_alikes(question, " ".join(x["text"] for s in sources for x in s.segments),
                               " ".join(s.text for s in sources))
    if not pairs:
        return "", []
    note = "\n\nNOTE: " + " ".join(f'The transcript writes "{heard}" for the name "{asked}", as it sounded. They are the same name.' for asked, heard in pairs)
    return note, [f"The transcript spells “{asked}” as “{heard}”. They sound the same, but listen to check it is the name you mean." for asked, heard in pairs]


async def contextual(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    doc_ids = [d["_id"] for d in ctx.target_docs]
    queries = [r.standalone_query or ctx.question, *r.search_queries]
    if r.standalone_query and r.standalone_query != ctx.question:
        queries.append(ctx.question)
    await ctx.emit("step", {"step": "retrieving", "queries": queries})
    pages = None
    if r.pages:
        pages = sorted({p for d in ctx.target_docs for p in resolve_pages(r.pages, d.get("page_count", 0))}) or None
    hits = await retrieval.search(queries, doc_ids, pages=pages)
    best = max((h.dense for h in hits), default=0.0)
    if not pages and (whole := await retrieval.everything(doc_ids, settings.CONTEXT_TOKEN_BUDGET - 300)):
        hits, best = whole, max(best, settings.RELEVANCE_THRESHOLD)  # short material: the model sees all of it and decides itself
    await ctx.emit("step", {"step": "retrieved", "hits": len(hits), "best_score": round(best, 3)})

    if not hits or best < settings.RELEVANCE_THRESHOLD * 0.75:
        return AgentResult(answer=NOT_FOUND_MESSAGE, grounded=True,
                           data={"out_of_context": True, "best_score": round(best, 3)})
    sources = await retrieval.build_sources(hits, questions=[r.standalone_query, ctx.question])
    note, heard = _misheard(sources, r.standalone_query or ctx.question)
    context = retrieval.format_sources(sources) + note
    await ctx.emit("step", {"step": "answering", "sources": len(sources)})
    try:
        answer, grounded, models, warnings = await grounded_answer(ctx, _question(ctx), context, clarify=_may_clarify(ctx))
    except llm.LLMUnavailable:
        # never fail silently: return the most relevant passages verbatim
        top = sources[:3]
        body = "\n\n".join(f"**[{s.label}] {s.filename}, p. {', '.join(map(str, s.pages))}**\n> "
                           + truncate_tokens(s.text, 250).replace("\n", "\n> ") for s in top)
        return AgentResult(answer=f"{LLM_DOWN_MESSAGE}\n\nMost relevant passages found:\n\n{body}",
                           citations=citations_from_sources(top), grounded=True,
                           warnings=["LLM unavailable – showing retrieved passages only"])
    if isinstance(answer, dict):
        r.intent = "clarify"
        return AgentResult(answer=f"{answer['question']}\n\n" + "\n".join(f"- {o['label']}" for o in answer["options"]),
                           models=models, data={"clarify": answer})
    # "not there" is only true when everything has been looked at
    if answer == NOT_FOUND or re.match(r"\W*(no\b|there (is|are) no|the (video|sources?|provided)[^.]{0,60}\b(not|no)\b)", answer, re.I):
        heard += [u for d in ctx.target_docs if (u := visuals.unfinished(d))]
    if answer == NOT_FOUND:
        return AgentResult(answer=NOT_FOUND_MESSAGE, grounded=True, models=models, warnings=heard,
                           data={"out_of_context": True, "best_score": round(best, 3)})
    if any(s.segments for s in sources):
        await ctx.emit("step", {"step": "locating"})
        sources, answer = await retrieval.pinpoint(sources, r.standalone_query or ctx.question, retrieval.cite_moments(sources, answer))
    return AgentResult(answer=answer, citations=citations_from_sources(sources, answer) or citations_from_sources(sources[:2]),
                       grounded=grounded, models=models, warnings=warnings + heard,
                       data={"best_score": round(best, 3), "sources_used": len(sources)})


async def page_content(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    targets = []
    for d in ctx.target_docs:
        pages = resolve_pages(r.pages, d.get("page_count", 0))
        if pages:
            targets.append((d, pages))
    if not targets:
        counts = ", ".join(f"{d['filename']} has {d.get('page_count', 0)} pages" for d in ctx.target_docs)
        return AgentResult(answer=f"That page doesn't exist ({counts}).", grounded=True)

    loaded: list[tuple[dict, list[dict]]] = []
    for d, pages in targets:
        fields = {"text": 1, "page_number": 1, "doc_id": 1, "width": 1, "height": 1, "time_start": 1, "blocks": 1} if d.get("page_times") else None
        loaded.append((d, await load_pages(d["_id"], pages, fields)))
    await ctx.emit("step", {"step": "loaded_pages", "pages": [p["page_number"] for _, ps in loaded for p in ps]})

    citations = [c for d, ps in loaded for c in page_citations(d, ps)]
    multi = len(loaded) > 1

    if r.raw_text and not r.target_language:
        parts = []
        for d, ps in loaded:
            for p in ps:
                head = f"### {d['filename']} — Page {p['page_number']}" if multi else f"### Page {p['page_number']}"
                parts.append(f"{head}\n\n{p.get('text') or '_(no extractable text on this page)_'}")
        return AgentResult(answer="\n\n".join(parts), citations=citations, grounded=True,
                           data={"mode": "verbatim"})

    # Build labelled page sources; if too long for one call, fall back to retrieval inside those pages
    sources: list[Source] = []
    for d, ps in loaded:
        for p in ps:
            sources.append(Source(label=f"S{len(sources) + 1}", doc_id=d["_id"], filename=d["filename"],
                                  pages=[p["page_number"]], section="", text=p.get("text") or "(empty page)",
                                  chunk_ids=[], relevance=1.0,
                                  segments=p["blocks"] if d.get("page_times") else [], time=p.get("time_start"),
                                  bboxes=[{"page": p["page_number"], "bbox": [0, 0, p.get("width", 0), p.get("height", 0)]}]))
    question = _question(ctx)
    if r.time is not None:  # "what is said at 2:15": only the words around that moment
        for s in sources:
            near = [x for x in s.segments if x["end"] >= r.time - 10 and x["start"] <= r.time + 30]
            s.text = timed_text(near, every=10) if near else s.text
        question = f"{question}\n(The SOURCES are exactly what is said around {clock(r.time)}. Answer from them, and do not comment on how the times are marked.)"
    total = sum(estimate_tokens(s.text) for s in sources)
    if total > settings.CONTEXT_TOKEN_BUDGET:
        if len(sources) > 3 and _looks_like_summary(ctx.question):
            from app.agents import summarize

            return await summarize.summary(ctx)
        hits = await retrieval.search([r.standalone_query or ctx.question, *r.search_queries],
                                      [d["_id"] for d, _ in loaded],
                                      pages=sorted({p["page_number"] for _, ps in loaded for p in ps}))
        if hits:
            sources = await retrieval.build_sources(hits)
        else:
            budget = settings.CONTEXT_TOKEN_BUDGET // max(1, len(sources))
            for s in sources:
                s.text = truncate_tokens(s.text, budget)
    await annotate_sources(sources, [r.standalone_query, ctx.question])
    context = retrieval.format_sources(sources)
    await ctx.emit("step", {"step": "answering"})
    try:
        answer, grounded, models, warnings = await grounded_answer(ctx, question, context)
    except llm.LLMUnavailable:
        parts = [f"### Page {p['page_number']}\n\n{p.get('text', '')}" for _, ps in loaded for p in ps]
        return AgentResult(answer=f"{LLM_DOWN_MESSAGE}\n\nHere is the page text:\n\n" + "\n\n".join(parts),
                           citations=citations, grounded=True, warnings=["LLM unavailable"])
    answer = retrieval.cite_moments(sources, answer)
    if r.time is None and answer != NOT_FOUND:
        sources, answer = await retrieval.pinpoint(sources, r.standalone_query or ctx.question, answer)
    for s in sources:
        if r.time is not None and s.segments:  # the user named the moment, so go exactly there
            s.time, s.time_checked = r.time, True
    if answer == NOT_FOUND and r.time is not None and any(s.segments for s in sources):  # the words are there, so show them
        spoken = [x for s in sources for x in s.segments if x["end"] >= r.time - 2 and x["start"] <= r.time + 20]
        answer, grounded = f"Around {clock(r.time)} the recording says:\n\n> " + (timed_text(spoken, every=10) or sources[0].text).replace("\n", "\n>\n> "), True
    for c in citations:
        if r.time is not None and c.get("time") is not None:
            c["time"], c["time_checked"] = r.time, True
    if answer == NOT_FOUND:
        answer = "The requested page(s) don't contain information about that."
    return AgentResult(answer=answer, citations=citations_from_sources(sources, answer) or citations,
                       grounded=grounded, models=models, warnings=warnings)


def _looks_like_summary(q: str) -> bool:
    from app.agents.router import R_SUMMARY

    return bool(R_SUMMARY.search(q)) or any(w in q.lower() for w in ("explain", "describe", "about"))
