"""Long-document summarisation and translation: page-wise text from MongoDB processed in
parallel through the LLM fallback chain (map), then hierarchically reduced. Map outputs are
cached per page batch, so a repeated / resumed request on a 1000-page document is cheap."""
import asyncio
import hashlib
import logging

from app.agents.base import LLM_DOWN_MESSAGE, AgentContext, AgentResult
from app.agents.common import (cache_get, cache_key, cache_set, extractive_fallback, gather_limited,
                               load_pages, page_batches, resolve_pages)
from app.config import settings
from app.services import llm
from app.utils.text import estimate_tokens, truncate_tokens

log = logging.getLogger(__name__)

MAP_SYSTEM = """You summarise a section of a long document faithfully.
- Keep every important fact, figure, name, date, definition, decision and conclusion.
- Never add information that is not in the text. No opinions.
- After each point add its page in the form (p. N). If the text is a recording with [m:ss] marks, add the time (m:ss) instead.
- Use compact bullet points. Write in English unless told otherwise."""

REDUCE_SYSTEM = """You merge partial summaries of consecutive parts of ONE document into a single coherent summary.
- Use only the information in the partial summaries; do not invent anything.
- Remove repetition, keep the logical order, keep page references (p. N) or times (m:ss) for key facts."""

FINAL_SYSTEM = """You write the final summary of a document from section summaries.
- Use ONLY information in the section summaries. Do not invent or generalise beyond them.
- Structure: a one-paragraph overview, then the key points by theme/section with page references (p. N) or times (m:ss), then conclusions/outcomes if present.
- Follow the user's instructions on length, focus and language."""

TRANSLATE_SYSTEM = """You are a professional translator. Translate the given document text into {lang}.
- Translate completely and faithfully: do not summarise, omit, explain or add anything.
- Preserve structure: headings, lists, tables (markdown), numbers, names, and the [Page N] markers exactly.
- Output only the translation."""


async def _map_summary(doc: dict, batch: dict, focus: str | None) -> tuple[str, str | None]:
    key = cache_key("sum", doc["_id"], batch["pages"], (focus or "") + (f"|timed{len((doc.get('screen_text') or {}).get('lines') or [])}" if doc.get("page_times") else ""))
    cached = await cache_get(key)
    if cached:
        return cached, None
    focus_line = f"\nPay special attention to: {focus}" if focus else ""
    try:
        res = await llm.chat(
            [{"role": "system", "content": MAP_SYSTEM},
             {"role": "user", "content": f"Document: {doc['filename']}{focus_line}\n\nTEXT:{batch['text']}"}],
            tier="fast", max_tokens=700, temperature=0.1,
        )
        await cache_set(key, doc["_id"], res.text)
        return res.text, res.model
    except llm.LLMUnavailable:
        p0, p1 = batch["pages"][0], batch["pages"][-1]
        return f"- (pages {p0}-{p1}, extractive) {extractive_fallback(batch['text'])}", "extractive"


async def _reduce(parts: list[str], doc: dict) -> list[str]:
    """Merge parts in groups until they fit in one final call."""
    budget = settings.MAP_BATCH_TOKENS
    while sum(estimate_tokens(p) for p in parts) > budget and len(parts) > 1:
        groups, cur, cur_t = [], [], 0
        for p in parts:
            t = estimate_tokens(p)
            if cur and cur_t + t > budget:
                groups.append(cur)
                cur, cur_t = [], 0
            cur.append(p)
            cur_t += t
        if cur:
            groups.append(cur)
        if len(groups) == len(parts):  # cannot merge further – truncate instead
            return [truncate_tokens(p, budget // len(parts)) for p in parts]

        async def merge(g: list[str]) -> str:
            try:
                res = await llm.chat(
                    [{"role": "system", "content": REDUCE_SYSTEM},
                     {"role": "user", "content": f"Document: {doc['filename']}\n\n" + "\n\n---\n\n".join(g)}],
                    tier="fast", max_tokens=900,
                )
                return res.text
            except llm.LLMUnavailable:
                return truncate_tokens("\n".join(g), budget // max(1, len(groups)))

        results = await gather_limited([merge(g) for g in groups], settings.LLM_MAX_CONCURRENCY)
        parts = [r if isinstance(r, str) else "" for r in results]
    return parts


async def summarize_doc(ctx: AgentContext, doc: dict, pages: list[int] | None) -> tuple[str, list[str], list[int]]:
    page_docs = await load_pages(doc["_id"], pages, {"text": 1, "page_number": 1})
    recording = bool(doc.get("page_times"))
    for p in page_docs if recording else []:  # what is written on screen belongs to the story too
        start, end = doc["page_times"][min(p["page_number"], len(doc["page_times"])) - 1]
        shown = "; ".join(x["text"] for x in (doc.get("screen_text") or {}).get("lines") or [] if start <= x["start"] < end)
        if shown:
            p["text"] += f"\n(text on screen) {truncate_tokens(shown, 700)}"
    batches = page_batches(page_docs, number=not recording)  # without page marks the model uses the [m:ss] ones
    if not batches:
        return "_This document has no extractable text._", [], []
    focus = ctx.route.focus
    await ctx.emit("step", {"step": "map", "doc": doc["filename"], "batches": len(batches)})
    done = 0

    async def run(b):
        nonlocal done
        out = await _map_summary(doc, b, focus)
        done += 1
        await ctx.emit("progress", {"doc": doc["filename"], "done": done, "total": len(batches)})
        return out

    results = await gather_limited([run(b) for b in batches], settings.LLM_MAX_CONCURRENCY)
    parts, models = [], []
    for b, r in zip(batches, results):
        if isinstance(r, Exception):
            parts.append(f"- (pages {b['pages'][0]}-{b['pages'][-1]}) {extractive_fallback(b['text'])}")
        else:
            parts.append(r[0])
            if r[1]:
                models.append(r[1])
    await ctx.emit("step", {"step": "reduce", "doc": doc["filename"]})
    parts = await _reduce(parts, doc)
    used_pages = [p for b in batches for p in b["pages"]]
    return "\n\n".join(parts), models, used_pages


async def summary(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    per_doc: list[tuple[dict, str, list[int]]] = []
    models: list[str] = []
    for d in ctx.target_docs:
        pages = resolve_pages(r.pages, d.get("page_count", 0)) if r.pages else None
        if r.pages and not pages:
            continue
        text, m, used = await summarize_doc(ctx, d, pages)
        models += m
        per_doc.append((d, text, used))
    if not per_doc:
        return AgentResult(answer="The requested pages don't exist in the selected document(s).", store_response=False)

    combined = "\n\n".join(f"## {d['filename']}\n{t}" for d, t, _ in per_doc)
    instructions = ctx.question
    if r.target_language:
        instructions += f"\nWrite the summary in {r.target_language}."
    await ctx.emit("step", {"step": "final"})
    try:
        res = await llm.chat(
            [{"role": "system", "content": FINAL_SYSTEM},
             {"role": "user", "content": f"USER REQUEST: {instructions}\n\nSECTION SUMMARIES:\n{truncate_tokens(combined, settings.MAP_BATCH_TOKENS + 800)}"}],
            tier="main", max_tokens=1800, on_draft=ctx.show_draft,
        )
        answer, models = res.text, models + [res.model]
        warnings = []
    except llm.LLMUnavailable:
        answer, warnings = combined, [LLM_DOWN_MESSAGE + " Showing the section summaries instead."]
    citations = [{"label": d["filename"], "doc_id": d["_id"], "filename": d["filename"], "pages": used,
                  **({"time": 0.0} if d.get("page_times") else {})}
                 for d, _, used in per_doc]
    return AgentResult(answer=answer, citations=citations, store_response=False, grounded=None,
                       models=sorted(set(models)), warnings=warnings,
                       data={"pages_summarised": sum(len(u) for _, _, u in per_doc)})


async def _translate_batch(doc: dict, batch: dict, lang: str) -> str:
    # the text hash keeps two parts of one over-long page from sharing a cache entry
    digest = hashlib.sha1(batch["text"].encode()).hexdigest()
    key = cache_key("tr", doc["_id"], batch["pages"], f"{lang.lower()}|{digest}")
    cached = await cache_get(key)
    if cached:
        return cached
    res = await llm.chat(
        [{"role": "system", "content": TRANSLATE_SYSTEM.format(lang=lang)},
         {"role": "user", "content": batch["text"].strip()}],
        tier="main", max_tokens=min(4000, int(batch["tokens"] * 2.2) + 200), temperature=0.1,
    )
    await cache_set(key, doc["_id"], res.text)
    return res.text


def _translation_calls(doc: dict, page_docs: list[dict], multi: bool) -> list[dict]:
    """One LLM call per N pages. Pages too dense for a single request become several calls."""
    size = max(1, settings.TRANSLATE_BLOCK_PAGES)
    calls: list[dict] = []
    for i in range(0, len(page_docs), size):
        for batch in page_batches(page_docs[i : i + size], budget=min(1500, settings.MAP_BATCH_TOKENS)):
            first, last = batch["pages"][0], batch["pages"][-1]
            label = f"Page {first}" if first == last else f"Pages {first}-{last}"
            if calls and first == calls[-1]["batch"]["pages"][-1]:
                label += " (continued)"  # one long page split over two calls
            if multi:
                label = f"{doc['filename']} - {label}"
            calls.append({"doc": doc, "batch": batch, "label": label})
    return calls


async def _run_translation_calls(ctx: AgentContext, calls: list[dict], lang: str) -> list[str]:
    """Run all calls in parallel. Each result is emitted the moment its own call finishes,
    whatever the state of the others. Returns the texts in page order."""
    await ctx.emit("plan", {"blocks": [{"id": n, "label": c["label"]} for n, c in enumerate(calls)]})
    sem = asyncio.Semaphore(settings.LLM_MAX_CONCURRENCY)
    done = 0

    async def run(n: int, call: dict) -> tuple[str, bool]:
        nonlocal done
        ok = True
        try:
            async with sem:
                body = await _translate_batch(call["doc"], call["batch"], lang)
        except Exception as e:  # noqa: BLE001 - one failed call must not affect the others
            log.warning("translation of %s failed: %s", call["label"], e)
            ok, body = False, f"_[translation unavailable for {call['label']}; ask again to retry]_"
        text = f"### {call['label']}\n\n{body}"
        done += 1
        await ctx.emit("partial", {"id": n, "text": text, "ok": ok})
        await ctx.emit("progress", {"done": done, "total": len(calls)})
        return text, ok

    results = await asyncio.gather(*(run(n, c) for n, c in enumerate(calls)))
    for call, (_, ok) in zip(calls, results):
        call["ok"] = ok
    return [text for text, _ in results]


async def translation(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    lang = r.target_language or ctx.options.get("target_language")
    if not lang:
        return AgentResult(answer="Which language should I translate into? e.g. *translate page 3 into Hindi*.",
                           store_response=True)

    if r.translate_target == "last_answer":
        last = next((m for m in reversed(ctx.history) if m["role"] == "assistant" and m.get("content")), None)
        if not last:
            return AgentResult(answer="There is no previous answer to translate.")
        try:
            res = await llm.chat([{"role": "system", "content": TRANSLATE_SYSTEM.format(lang=lang)},
                                  {"role": "user", "content": last["content"]}], tier="main", max_tokens=2500)
            return AgentResult(answer=res.text, models=[res.model], citations=last.get("citations") or [])
        except llm.LLMUnavailable:
            return AgentResult(answer=LLM_DOWN_MESSAGE)

    multi = len(ctx.target_docs) > 1
    calls: list[dict] = []
    for d in ctx.target_docs:
        pages = resolve_pages(r.pages, d.get("page_count", 0)) if r.pages else None
        if r.pages and not pages:
            continue
        calls += _translation_calls(d, await load_pages(d["_id"], pages, {"text": 1, "page_number": 1}), multi)
    if not calls:
        return AgentResult(answer="Nothing to translate in the requested pages.", store_response=False)
    names = ", ".join(dict.fromkeys(c["doc"]["filename"] for c in calls))
    await ctx.emit("step", {"step": "translating", "doc": names, "blocks": len(calls)})
    texts = await _run_translation_calls(ctx, calls, lang)
    parts = [{"doc_id": c["doc"]["_id"], "filename": c["doc"]["filename"], "pages": c["batch"]["pages"], "text": t}
             for c, t in zip(calls, texts)]
    return AgentResult(answer="\n\n".join(texts), store_response=False,
                       warnings=[f"{c['label']} could not be translated; ask again to retry." for c in calls if not c["ok"]],
                       data={"target_language": lang, "parts": parts},
                       citations=[{"label": x["filename"], "doc_id": x["doc_id"], "filename": x["filename"],
                                   "pages": x["pages"]} for x in parts])
