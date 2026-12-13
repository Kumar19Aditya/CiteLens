"""Helpers shared by agents: page loading, history formatting, cache, citations, map-reduce batching."""
import asyncio
import hashlib
import logging

from app.agents.base import AgentContext
from app.config import settings
from app.db.mongo import C, col
from app.services.retrieval import Source
from app.utils.text import estimate_tokens, hard_split, now, truncate_tokens

log = logging.getLogger(__name__)


async def load_pages(doc_id: str, pages: list[int] | None = None, projection: dict | None = None) -> list[dict]:
    q: dict = {"doc_id": doc_id}
    if pages:
        q["page_number"] = {"$in": pages}
    proj = projection or {"text": 1, "page_number": 1, "doc_id": 1, "width": 1, "height": 1, "time_start": 1}
    return await col(C.PAGES).find(q, proj).sort("page_number", 1).to_list(None)


def resolve_pages(pages: list[int], page_count: int) -> list[int]:
    """-1 means 'last page'; drop out-of-range pages."""
    out = []
    for p in pages:
        if p == -1:
            p = page_count
        if 1 <= p <= page_count and p not in out:
            out.append(p)
    return out


def page_batches(pages: list[dict], budget: int | None = None, number: bool = True) -> list[dict]:
    """Group consecutive pages into batches under a token budget; split over-long pages."""
    budget = budget or settings.MAP_BATCH_TOKENS
    batches: list[dict] = []
    cur: dict = {"pages": [], "text": "", "tokens": 0}
    for p in pages:
        text = (p.get("text") or "").strip()
        if not text:
            continue
        t = estimate_tokens(text)
        pieces = [text] if t <= budget else hard_split(text, budget)
        for piece in pieces:
            pt = estimate_tokens(piece)
            if cur["tokens"] + pt > budget and cur["pages"]:
                batches.append(cur)
                cur = {"pages": [], "text": "", "tokens": 0}
            if p["page_number"] not in cur["pages"]:
                cur["pages"].append(p["page_number"])
            cur["text"] += f"\n\n[Page {p['page_number']}]\n{piece}" if number else f"\n\n{piece}"
            cur["tokens"] += pt
    if cur["pages"]:
        batches.append(cur)
    return batches


def history_text(ctx: AgentContext, turns: int | None = None, max_tokens: int = 1500) -> str:
    turns = turns or settings.HISTORY_TURNS
    msgs = ctx.history[-turns * 2:]
    lines = []
    if ctx.memory_summary:
        lines.append(f"(Earlier conversation summary: {ctx.memory_summary})")
    for m in msgs:
        content = m.get("content")
        if (m.get("meta") or {}).get("stopped"):
            content = "[stopped by the user before it was checked]"
        elif content is None:
            content = f"[{m.get('intent', 'response')} not stored]"
        lines.append(f"{m['role'].upper()}: {truncate_tokens(content, 300)}")
    return truncate_tokens("\n".join(lines), max_tokens)


def citations_from_sources(sources: list[Source], answer: str | None = None) -> list[dict]:
    out = []
    for s in sources:
        if answer is not None and f"[{s.label}]" not in answer:
            continue
        out.append({
            "label": s.label, "doc_id": s.doc_id, "filename": s.filename, "pages": s.pages,
            "section": s.section, "chunk_ids": s.chunk_ids, "bboxes": s.bboxes, "relevance": s.relevance,
            "confidence": s.confidence, "chunks": s.chunks,
            "snippet": s.text[:300], "time": s.time, "time_checked": s.time_checked,
        })
    return out


def page_citations(doc: dict, pages: list[dict]) -> list[dict]:
    return [{
        "label": f"p{p['page_number']}", "doc_id": doc["_id"], "filename": doc["filename"],
        "pages": [p["page_number"]],
        "bboxes": [{"page": p["page_number"], "bbox": [0, 0, p.get("width", 0), p.get("height", 0)]}] if p.get("time_start") is None else [],
        "time": p.get("time_start"),
    } for p in pages]


# ── cache for page-level LLM work (summaries, translations, proofreading) ──
def cache_key(kind: str, doc_id: str, pages: list[int], extra: str = "") -> str:
    h = hashlib.sha1(f"{kind}|{doc_id}|{pages}|{extra}".encode()).hexdigest()[:24]
    return f"{kind}:{doc_id}:{h}"


async def cache_get(key: str):
    rec = await col(C.CACHE).find_one({"_id": key})
    return rec["value"] if rec else None


async def cache_set(key: str, doc_id: str, value) -> None:
    await col(C.CACHE).replace_one({"_id": key}, {"_id": key, "doc_id": doc_id, "value": value,
                                                  "created_at": now()}, upsert=True)


async def gather_limited(coros, limit: int):
    sem = asyncio.Semaphore(limit)

    async def run(c):
        async with sem:
            return await c

    return await asyncio.gather(*(run(c) for c in coros), return_exceptions=True)


def extractive_fallback(text: str, max_sentences: int = 4) -> str:
    """Deterministic, hallucination-free stand-in when every LLM failed."""
    from app.utils.text import split_sentences

    sents = [s for s in split_sentences(text.replace("\n", " ")) if len(s) > 30]
    return " ".join(sents[:max_sentences])
