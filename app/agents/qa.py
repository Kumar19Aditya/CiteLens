"""Grounded question answering.

* contextual   – hybrid retrieval → relevance gate → cited answer → groundedness verification
* page_content – page text straight from MongoDB (no vector search); verbatim mode needs no LLM
"""
import logging

from app.agents.base import (LLM_DOWN_MESSAGE, NOT_FOUND, NOT_FOUND_MESSAGE, AgentContext, AgentResult)
from app.agents.common import citations_from_sources, history_text, load_pages, page_citations, resolve_pages
from app.config import settings
from app.services import llm, retrieval
from app.services.confidence import annotate_sources
from app.services.retrieval import Source
from app.utils.text import estimate_tokens, truncate_tokens

log = logging.getLogger(__name__)

ANSWER_SYSTEM = f"""You are ASK AI, a meticulous document analyst. You answer strictly from the SOURCES provided.

Rules (follow all of them):
1. Use ONLY information stated in the SOURCES. Never use outside knowledge, never guess, never invent numbers, names, dates or quotes.
2. Cite every factual sentence with the source label(s) in square brackets, e.g. "Revenue grew 12% [S2]." Only cite labels that exist.
3. If the SOURCES do not contain the answer, reply with exactly: {NOT_FOUND}
4. If the SOURCES only partially answer, answer the supported part and state clearly what is not covered.
5. Reproduce figures, units and names exactly as written. Prefer short direct quotes for key facts.
6. Answer in the language of the user's question unless asked otherwise. Use concise markdown (lists/tables when helpful)."""

VERIFY_SYSTEM = """You are a strict fact verifier. Given SOURCES and an ANSWER, check every factual claim in the ANSWER against the SOURCES.
Reply JSON: {"verdict": "supported"|"partially_supported"|"unsupported", "unsupported_claims": [str]}
A claim is unsupported if it is not stated in or directly implied by the SOURCES. Citations style and wording do not matter."""


async def _answer(question: str, context: str, history: str, extra: str = "", language: str | None = None) -> llm.LLMResult:
    lang = f"\nRespond in {language}." if language else ""
    user = (
        (f"CONVERSATION CONTEXT (for resolving references only, not a source of facts):\n{history}\n\n" if history else "")
        + f"SOURCES:\n{context}\n\nQUESTION: {question}{lang}{extra}"
    )
    return await llm.chat([{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}],
                          tier="main", max_tokens=1500, temperature=0.1)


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


async def grounded_answer(ctx: AgentContext, question: str, context: str) -> tuple[str, bool | None, list[str], list[str]]:
    """Answer + self-verification + one corrective retry. Returns (answer, grounded, models, warnings)."""
    hist = history_text(ctx, max_tokens=800)
    res = await _answer(question, context, hist, language=ctx.route.target_language)
    models, warnings = [res.model], []
    answer = res.text.strip()
    if answer.strip().strip(".") == NOT_FOUND or answer.startswith(NOT_FOUND):
        return NOT_FOUND, True, models, warnings
    grounded: bool | None = None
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
                        question, context, hist, language=ctx.route.target_language,
                        extra=("\n\nA previous draft contained these claims that are NOT supported by the sources: "
                               + "; ".join(bad[:8]) + ". Write the answer again without them."),
                    )
                    models.append(fix.model)
                    answer = fix.text.strip()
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
    await ctx.emit("step", {"step": "retrieved", "hits": len(hits), "best_score": round(best, 3)})

    if not hits or best < settings.RELEVANCE_THRESHOLD * 0.75:
        return AgentResult(answer=NOT_FOUND_MESSAGE, grounded=True,
                           data={"out_of_context": True, "best_score": round(best, 3)})
    sources = await retrieval.build_sources(hits, questions=[r.standalone_query, ctx.question])
    context = retrieval.format_sources(sources)
    await ctx.emit("step", {"step": "answering", "sources": len(sources)})
    try:
        answer, grounded, models, warnings = await grounded_answer(ctx, _question(ctx), context)
    except llm.LLMUnavailable:
        # never fail silently: return the most relevant passages verbatim
        top = sources[:3]
        body = "\n\n".join(f"**[{s.label}] {s.filename}, p. {', '.join(map(str, s.pages))}**\n> "
                           + truncate_tokens(s.text, 250).replace("\n", "\n> ") for s in top)
        return AgentResult(answer=f"{LLM_DOWN_MESSAGE}\n\nMost relevant passages found:\n\n{body}",
                           citations=citations_from_sources(top), grounded=True,
                           warnings=["LLM unavailable – showing retrieved passages only"])
    if answer == NOT_FOUND:
        return AgentResult(answer=NOT_FOUND_MESSAGE, grounded=True, models=models,
                           data={"out_of_context": True, "best_score": round(best, 3)})
    return AgentResult(answer=answer, citations=citations_from_sources(sources, answer) or citations_from_sources(sources[:2]),
                       grounded=grounded, models=models, warnings=warnings,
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
        loaded.append((d, await load_pages(d["_id"], pages)))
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
                                  bboxes=[{"page": p["page_number"], "bbox": [0, 0, p.get("width", 0), p.get("height", 0)]}]))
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
        answer, grounded, models, warnings = await grounded_answer(ctx, _question(ctx), context)
    except llm.LLMUnavailable:
        parts = [f"### Page {p['page_number']}\n\n{p.get('text', '')}" for _, ps in loaded for p in ps]
        return AgentResult(answer=f"{LLM_DOWN_MESSAGE}\n\nHere is the page text:\n\n" + "\n\n".join(parts),
                           citations=citations, grounded=True, warnings=["LLM unavailable"])
    if answer == NOT_FOUND:
        answer = "The requested page(s) don't contain information about that."
    return AgentResult(answer=answer, citations=citations_from_sources(sources, answer) or citations,
                       grounded=grounded, models=models, warnings=warnings)


def _looks_like_summary(q: str) -> bool:
    from app.agents.router import R_SUMMARY

    return bool(R_SUMMARY.search(q)) or any(w in q.lower() for w in ("explain", "describe", "about"))
