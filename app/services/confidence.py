"""How well a chunk matches the question, as a percentage, and page annotation with it.

The score compares the BGE-M3 vectors of the question and the chunk (dense cosine plus a small
bonus for shared rare words) and maps it to 0-99 with a logistic curve. The curve was fitted on
question/passage pairs: unrelated passages score ~0.2-0.4 cosine (under 25%), answering passages
~0.5-0.72 (over 55%). It measures relevance to the question, not the probability that an answer
is correct.
"""
import asyncio
import io
import logging
import math

from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.db import qdrant
from app.db.mongo import C, col
from app.services.embeddings import embed_query

log = logging.getLogger(__name__)

MIDPOINT = 0.48  # cosine that reads as 50 %
SLOPE = 15.0
RED = (220, 38, 38)


def to_percent(dense: float, sparse: float = 0.0) -> int:
    s = dense + min(0.08, 0.4 * max(0.0, sparse))
    return max(1, min(99, round(100 / (1 + math.exp(-SLOPE * (s - MIDPOINT))))))


async def score_chunks(questions: list[str], chunk_ids: list[str]) -> dict[str, int]:
    """Confidence per chunk: the best match over the given phrasings of the question."""
    questions = [q for q in dict.fromkeys(q.strip() for q in questions if q) if q][:2]
    ids = list(dict.fromkeys(chunk_ids))
    if not questions or not ids:
        return {}
    embs = await asyncio.gather(*(embed_query(q) for q in questions))
    points = await qdrant.get_qdrant().retrieve(settings.QDRANT_COLLECTION, ids=ids, with_vectors=True, with_payload=False)
    out: dict[str, int] = {}
    for p in points:
        vec = p.vector or {}
        sp = vec.get(qdrant.SPARSE)
        weights = dict(zip(sp.indices, sp.values)) if sp else {}
        out[str(p.id)] = max(
            to_percent(sum(a * b for a, b in zip(e.dense, vec[qdrant.DENSE])),
                       sum(v * weights.get(i, 0.0) for i, v in zip(e.sparse_indices, e.sparse_values)))
            for e in embs)
    return out


def chunk_boxes(chunk: dict, confidence: int | None, pages: list[int] | None = None) -> list[dict]:
    return [{"page": b["page"], "bbox": b["bbox"], "chunk_id": chunk["_id"], "confidence": confidence}
            for b in chunk.get("bboxes", []) if not pages or b["page"] in pages]


async def annotate_sources(sources: list, questions: list[str]) -> None:
    """Fill each source's boxes with one box per chunk and page, carrying the confidence (best first)."""
    by_source: list[list[dict]] = []
    for s in sources:
        q = {"_id": {"$in": s.chunk_ids}} if s.chunk_ids else {"doc_id": s.doc_id, "pages": {"$in": s.pages}}
        by_source.append(await col(C.CHUNKS).find(q, {"embed_text": 0, "text": 0}).to_list(None))
    try:
        scores = await score_chunks(questions, [c["_id"] for cs in by_source for c in cs])
    except Exception as e:  # noqa: BLE001 - boxes are still useful without a score
        log.warning("confidence scoring failed: %s", e)
        scores = {}
    for s, chunks in zip(sources, by_source):
        if not chunks:
            continue
        chunks.sort(key=lambda c: scores.get(c["_id"], -1), reverse=True)
        s.bboxes = [b for c in chunks for b in chunk_boxes(c, scores.get(c["_id"]), s.pages)]
        s.chunks = [{"chunk_id": c["_id"], "pages": c["pages"], "confidence": scores.get(c["_id"])} for c in chunks]
        s.confidence = max((scores[c["_id"]] for c in chunks if c["_id"] in scores), default=None)


async def page_annotations(doc_id: str, page: int, question: str, chunk_ids: list[str] | None = None,
                           min_confidence: int = 0) -> list[dict]:
    q: dict = {"doc_id": doc_id, "pages": page}
    if chunk_ids:
        q["_id"] = {"$in": chunk_ids}
    chunks = await col(C.CHUNKS).find(q, {"embed_text": 0}).sort("chunk_index", 1).to_list(None)
    scores = await score_chunks([question], [c["_id"] for c in chunks])
    out = [{**b, "chunk_index": c["chunk_index"], "section_path": c.get("section_path", []), "text": c["text"]}
           for c in chunks for b in chunk_boxes(c, scores.get(c["_id"]), [page])
           if (scores.get(c["_id"]) or 0) >= min_confidence]
    return sorted(out, key=lambda b: b["confidence"] or 0, reverse=True)


def draw(render: bytes, width: float, height: float, boxes: list[dict]) -> bytes:
    """Red boxes with 'Confidence NN%' drawn onto a page image."""
    img = Image.open(io.BytesIO(render)).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    kx, ky = img.width / width, img.height / height
    font = ImageFont.load_default(size=max(13, img.width // 62))
    line = max(2, img.width // 400)
    labels = []
    for b in boxes:
        x0, y0, x1, y1 = b["bbox"]
        r = [max(0, x0 * kx - 3), max(0, y0 * ky - 3), min(img.width - 1, x1 * kx + 3), min(img.height - 1, y1 * ky + 3)]
        d.rectangle(r, outline=RED, width=line, fill=(*RED, 18))
        if b.get("confidence") is not None:
            labels.append((r, f"Confidence {b['confidence']}%"))
    for r, text in labels:  # labels last, so no box is drawn over them
        tb = d.textbbox((0, 0), text, font=font)
        w, h = tb[2] - tb[0] + 12, tb[3] - tb[1] + 10
        x = max(0, min(img.width - w, r[2] - w))
        y = r[1] - h if r[1] >= h else r[1]
        d.rectangle([x, y, x + w, y + h], fill=RED)
        d.text((x + 6 - tb[0], y + 5 - tb[1]), text, fill="white", font=font)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()
