"""Hybrid retrieval (BGE-M3 dense + sparse, RRF fused in Qdrant), multi-query fusion,
optional cross-encoder rerank and small-to-big context assembly with citations."""
import asyncio
import logging
import threading
from dataclasses import dataclass, field

from qdrant_client import models as qm

from app.config import settings
from app.db import qdrant
from app.db.mongo import C, col
from app.services.confidence import annotate_sources
from app.services.embeddings import embed_query, embedder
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
        ))
    if questions:
        await annotate_sources(sources, questions)
    return sources


def format_sources(sources: list[Source]) -> str:
    parts = []
    for s in sources:
        pg = f"page {s.pages[0]}" if len(s.pages) == 1 else f"pages {s.pages[0]}-{s.pages[-1]}"
        sec = f" | section: {s.section}" if s.section else ""
        parts.append(f"[{s.label}] ({s.filename}, {pg}{sec})\n{s.text}")
    return "\n\n---\n\n".join(parts)


def embedder_ready() -> bool:
    return embedder._loaded  # noqa: SLF001
