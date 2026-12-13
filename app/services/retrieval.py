"""Hybrid retrieval (BGE-M3 dense + sparse, RRF fused in Qdrant), multi-query fusion,
optional cross-encoder rerank and small-to-big context assembly with citations."""
import asyncio
import logging
import re
import threading
from dataclasses import dataclass, field

from qdrant_client import models as qm

from app.config import settings
from app.db import qdrant
from app.db.mongo import C, col
from app.services.confidence import annotate_sources
from app.services.embeddings import embed_query, embed_texts, embedder
from app.services.media import clock, timed_text
from app.utils.text import estimate_tokens

log = logging.getLogger(__name__)


@dataclass
class Hit:
    chunk_id: str
    score: float  # fused rank score
    dense: float  # best dense cosine across queries (absolute relevance signal)
    chunk: dict = field(default_factory=dict)


@dataclass
class Source:
    label: str
    doc_id: str
    filename: str
    pages: list[int]
    section: str
    text: str
    chunk_ids: list[str]
    bboxes: list[dict]
    relevance: float
    confidence: int | None = None  # % match with the question
    chunks: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)  # recordings: timed pieces of the transcript
    time: float | None = None  # recordings: where the answer is said, in seconds
    time_checked: bool = False  # the line at that time was confirmed to back the answer


async def _search_one(query: str, doc_ids: list[str], pages: list[int] | None) -> tuple[list, list]:
    emb = await embed_query(query)
    client = qdrant.get_qdrant()
    flt = qdrant.doc_filter(doc_ids, pages)
    limit = settings.RETRIEVAL_PREFETCH
    dense_task = client.query_points(
        settings.QDRANT_COLLECTION, query=emb.dense, using=qdrant.DENSE, query_filter=flt, limit=limit,
        with_payload=False,
    )
    if emb.sparse_indices:
        fused_task = client.query_points(
            settings.QDRANT_COLLECTION,
            prefetch=[
                qm.Prefetch(query=emb.dense, using=qdrant.DENSE, filter=flt, limit=limit),
                qm.Prefetch(query=qm.SparseVector(indices=emb.sparse_indices, values=emb.sparse_values),
                            using=qdrant.SPARSE, filter=flt, limit=limit),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            with_payload=False,
        )
        dense_res, fused_res = await asyncio.gather(dense_task, fused_task)
        return dense_res.points, fused_res.points
    dense_res = await dense_task
    return dense_res.points, dense_res.points


async def everything(doc_ids: list[str], budget: int) -> list[Hit] | None:
    """All passages, if they fit into one answer: then nothing can be missed, e.g. in "list all names"."""
    q = {"doc_id": {"$in": doc_ids}}
    cur = await col(C.CHUNKS).aggregate([{"$match": q}, {"$group": {"_id": None, "t": {"$sum": "$token_count"}, "n": {"$sum": 1}}}])
    size = next(iter(await cur.to_list(1)), None)
    if not size or size["t"] > budget:
        return None
    return [Hit(c["_id"], 1.0, 1.0, c) async for c in col(C.CHUNKS).find(q).sort([("doc_id", 1), ("chunk_index", 1)])]


async def search(queries: list[str], doc_ids: list[str], top_k: int | None = None,
                 pages: list[int] | None = None) -> list[Hit]:
    top_k = top_k or settings.RETRIEVAL_TOP_K
    queries = [q for q in dict.fromkeys(q.strip() for q in queries) if q][:4]
    if not queries or not doc_ids:
        return []
    results = await asyncio.gather(*(_search_one(q, doc_ids, pages) for q in queries))
    rrf: dict[str, float] = {}
    dense: dict[str, float] = {}
    for dense_pts, fused_pts in results:
        for p in dense_pts:
            pid = str(p.id)
            dense[pid] = max(dense.get(pid, 0.0), float(p.score))
        for rank, p in enumerate(fused_pts):
            pid = str(p.id)
            rrf[pid] = rrf.get(pid, 0.0) + 1.0 / (60 + rank + 1)
    ranked = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[: max(top_k * 3, 20)]
    ids = [pid for pid, _ in ranked]
    chunks = {c["_id"]: c async for c in col(C.CHUNKS).find({"_id": {"$in": ids}})}
    hits = [Hit(pid, s, dense.get(pid, 0.0), chunks[pid]) for pid, s in ranked if pid in chunks]
    if settings.ENABLE_RERANKER and hits:
        hits = await rerank(queries[0], hits)
    return hits[:top_k]


# ── optional cross-encoder reranker ───────────────────────────
_reranker = None
_rr_lock = threading.Lock()


def _rerank_sync(query: str, texts: list[str]) -> list[float]:
    global _reranker
    with _rr_lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(settings.RERANKER_MODEL, max_length=512)
        return [float(s) for s in _reranker.predict([(query, t) for t in texts])]


async def rerank(query: str, hits: list[Hit]) -> list[Hit]:
    try:
        scores = await asyncio.to_thread(_rerank_sync, query, [h.chunk["text"] for h in hits])
        for h, s in zip(hits, scores):
            h.score = s
        return sorted(hits, key=lambda h: h.score, reverse=True)
    except Exception as e:  # noqa: BLE001
        log.warning("rerank failed, using fused order: %s", e)
        return hits


# ── small-to-big context assembly ─────────────────────────────
async def build_sources(hits: list[Hit], budget: int | None = None, questions: list[str] | None = None) -> list[Source]:
    """Take ranked hits, add neighbouring chunks while budget allows, merge contiguous
    chunks of the same document into a single labelled source."""
    budget = budget or settings.CONTEXT_TOKEN_BUDGET
    if not hits:
        return []
    selected: dict[str, dict] = {}
    relevance: dict[str, float] = {}
    used = 0
    for h in hits:
        t = h.chunk.get("token_count") or estimate_tokens(h.chunk["text"])
        if used + t > budget:
            continue
        selected[h.chunk_id] = h.chunk
        relevance[h.chunk_id] = h.dense
        used += t
    # neighbours of the top 3 hits (small-to-big)
    neighbour_ids = []
    for h in hits[:3]:
        for key in ("prev_id", "next_id"):
            nid = h.chunk.get(key)
            if nid and nid not in selected:
                neighbour_ids.append(nid)
    if neighbour_ids and used < budget:
        async for c in col(C.CHUNKS).find({"_id": {"$in": neighbour_ids}}):
            t = c.get("token_count") or estimate_tokens(c["text"])
            if used + t <= budget:
                selected[c["_id"]] = c
                used += t

    doc_ids = list({c["doc_id"] for c in selected.values()})
    names = {d["_id"]: d["filename"] async for d in col(C.DOCUMENTS).find({"_id": {"$in": doc_ids}}, {"filename": 1})}

    # group contiguous runs per document
    by_doc: dict[str, list[dict]] = {}
    for c in selected.values():
        by_doc.setdefault(c["doc_id"], []).append(c)
    runs: list[list[dict]] = []
    for doc_chunks in by_doc.values():
        doc_chunks.sort(key=lambda c: c["chunk_index"])
        run = [doc_chunks[0]]
        for c in doc_chunks[1:]:
            if c["chunk_index"] == run[-1]["chunk_index"] + 1 and len(run) < 3:
                run.append(c)
            else:
                runs.append(run)
                run = [c]
        runs.append(run)
    # order runs by best relevance inside them
    runs.sort(key=lambda r: max(relevance.get(c["_id"], 0) for c in r), reverse=True)

    sources = []
    for i, run in enumerate(runs, 1):
        pages = sorted({p for c in run for p in c["pages"]})
        texts = []
        for c in run:
            t = c["text"]
            if texts:  # strip sentence overlap with the previous chunk
                prev = texts[-1]
                for k in range(min(len(prev), len(t), 600), 20, -1):
                    if prev.endswith(t[:k]):
                        t = t[k:].lstrip()
                        break
            texts.append(t)
        timed = sorted({s["start"]: s for c in run for s in c.get("segments") or []}.values(), key=lambda s: s["start"])
        if timed:
            texts = [timed_text(timed, every=10)]
        sources.append(Source(
            label=f"S{i}",
            doc_id=run[0]["doc_id"],
            filename=names.get(run[0]["doc_id"], run[0]["doc_id"]),
            pages=pages,
            section=" > ".join(run[0].get("section_path") or []),
            text="\n".join(texts),
            chunk_ids=[c["_id"] for c in run],
            # most relevant chunk first, so a citation opens on the page holding the answer
            bboxes=[b for c in sorted(run, key=lambda c: relevance.get(c["_id"], 0), reverse=True)
                    for b in c.get("rects") or c.get("bboxes", [])],
            relevance=round(max(relevance.get(c["_id"], 0) for c in run), 4),
            segments=timed, time=timed[0]["start"] if timed else None,
        ))
    if questions:
        await annotate_sources(sources, questions)
    return sources


def cite_moments(sources: list[Source], answer: str) -> str:
    """Turn a time used as a citation ([12:35]) into a real one."""
    def as_citation(m: re.Match) -> str:
        t = 0
        for part in m[1].split(":"):
            t = t * 60 + int(part)
        s = next((s for s in sources if s.segments and s.segments[0]["start"] - 1 <= t <= s.segments[-1]["end"]), None)
        return f"[{s.label}]" if s else m[1]

    if any(s.segments for s in sources):
        answer = re.sub(r"\[((?:\d{1,2}:)?\d{1,3}:[0-5]\d)\]", as_citation, answer)
        answer = re.sub(r"(\[S\d+\])(\s*\1)+", r"\1", answer)
    return answer


MOMENT_SYSTEM = """You check where in a recording an ANSWER comes from. Each SOURCE is a list of numbered transcript lines.
Lines that start with "(on screen)" describe what is shown then; they count just like spoken lines.
For every source, find the line where what supports the answer STARTS being said or shown:
- If the question asks whether or when something is mentioned, that is the first line that mentions it.
- Otherwise it is the first line of the sentence that states the answer. Not an introduction, and not a line about something related.
- The transcript is automatic: names may be split or misspelled ("deep mind" is DeepMind).
- If nothing in that source supports the answer, use null. Being about the same general topic is not support.
Reply JSON: {"sources": [{"source": "S1", "line": int or null, "words": "<3 to 8 words copied from that line>"}]}"""


async def _ask_moments(sources: list[Source], question: str, answer: str) -> dict[str, int | None]:
    """Line number per source label; None when the source does not back the answer. Labels without a usable reply are left out."""
    from app.services import llm

    body = "\n\n".join(f"SOURCE {s.label}\n" + "\n".join(f"{i}. {x['text']}" for i, x in enumerate(s.segments)) for s in sources)
    data, _ = await llm.chat_json([{"role": "system", "content": MOMENT_SYSTEM},
                                   {"role": "user", "content": f"QUESTION: {question}\n\nANSWER: {answer}\n\n{body}"}], tier="fast", max_tokens=500)
    by_label = {s.label: s for s in sources}
    out: dict[str, int | None] = {}
    for r in (data.get("sources") if isinstance(data, dict) else None) or []:
        s = by_label.get(str(r.get("source", "")).strip("[] ")) if isinstance(r, dict) else None
        if not s:
            continue
        n = r.get("line")
        if n is None:
            out[s.label] = None
            continue
        # the copied words must really be there; when the number is off, the words decide
        words = re.findall(r"\w+", str(r.get("words") or "").lower())
        match = [sum(w in re.findall(r"\w+", x["text"].lower()) for w in words) / len(words) if words else 0.0 for x in s.segments]
        if isinstance(n, int) and 0 <= n < len(match) and match[n] >= 0.7:
            out[s.label] = n
        elif max(match) >= 0.7:
            out[s.label] = match.index(max(match))
    return out


async def pinpoint(sources: list[Source], question: str, answer: str) -> tuple[list[Source], str]:
    """Check where cited recordings back the answer: sets each one's time, and drops those that don't back it.
    Returns the sources and the answer without citations of dropped ones."""
    timed = [s for s in sources if s.segments]
    cited = [s for s in timed if f"[{s.label}]" in answer] or timed  # nothing cited: look through all of them
    if not cited:
        return sources, answer
    try:
        lines = await _ask_moments(cited[:5], question, answer)
    except Exception as e:  # noqa: BLE001
        log.warning("moment check failed: %s", e)
        lines = {}
    good = [s for s in cited if lines.get(s.label) is not None]
    for s in good:
        s.time, s.time_checked = s.segments[lines[s.label]]["start"], True
    if good:
        first: dict[tuple, Source] = {}
        for s in good:  # overlapping passages can lead to the same moment: keep one
            kept = first.setdefault((s.doc_id, s.time), s)
            if kept is not s:
                answer = answer.replace(f"[{s.label}]", f"[{kept.label}]")
                sources = [x for x in sources if x is not s]
        good = list(first.values())
        answer = re.sub(r"(\[S\d+\])(?:\s*(?:[-*]\s+)?\1)+", r"\1", answer)
        cited = [s for s in cited if s in sources]
        wrong = [s for s in cited if s not in good and s.label in lines]
        for s in wrong:
            answer = answer.replace(f"[{s.label}]", "")
        if not any(f"[{s.label}]" in answer for s in good):
            answer = f"{answer.rstrip()} [{good[0].label}]"
        sources = [s for s in sources if s not in wrong]
    else:  # nothing confirmed: show a best guess, which is not played by itself
        for s in [s for s in cited[:2] if len(s.segments) > 1]:
            await _closest_moment(s, question, answer)
    return sources, answer


async def _closest_moment(s: Source, question: str, answer: str) -> None:
    segs, n = s.segments, len(s.segments)
    # a line alone can be a fragment ("twice a day"), so it is also scored together with the next one
    texts = [f"{question} {re.sub(r'[*_#|`]', ' ', answer)}"[:1200], *(x["text"] for x in segs),
             *(f"{a['text']} {b['text']}" for a, b in zip(segs, segs[1:]))]
    try:
        vec = [e.dense for e in await embed_texts(texts)]
    except Exception as e:  # noqa: BLE001 - the start of the passage is still a useful place to go
        log.warning("finding the closest moment failed: %s", e)
        return
    score = [sum(a * b for a, b in zip(vec[0], v)) for v in vec[1:]]
    total = [0.6 * score[i] + 0.4 * (score[n + i] if i < n - 1 else score[i]) for i in range(n)]
    s.time = segs[total.index(max(total))]["start"]


def format_sources(sources: list[Source]) -> str:
    parts = []
    for s in sources:
        pg = f"recording, {clock(s.segments[0]['start'])}-{clock(s.segments[-1]['end'])}" if s.segments else f"page {s.pages[0]}" if len(s.pages) == 1 else f"pages {s.pages[0]}-{s.pages[-1]}"
        sec = f" | section: {s.section}" if s.section else ""
        parts.append(f"[{s.label}] ({s.filename}, {pg}{sec})\n{s.text}")
    return "\n\n---\n\n".join(parts)


def embedder_ready() -> bool:
    return embedder._loaded  # noqa: SLF001
