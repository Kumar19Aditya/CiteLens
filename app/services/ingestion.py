"""Document processing pipeline + in-process job queue.

upload → store original → page-wise extraction (text, blocks+bbox, tables, images, renders)
       → OCR scanned pages (tesseract or VLM) → layout-aware chunking → BGE-M3 dense+sparse
       → Qdrant upsert → document profile (for the router) → status=ready
Progress is written to the `documents` collection so the frontend can poll it.
"""
import asyncio
import base64
import logging

from qdrant_client import models as qm

from app.db import qdrant
from app.db.mongo import C, col
from app.db.storage import delete_ref, get_bytes, get_storage
from app.services import docling_client, embeddings, llm
from app.services.chunking import build_chunks
from app.services.extraction import doc_metadata, extract_page, open_document
from app.utils.text import new_id, now, truncate_tokens

log = logging.getLogger(__name__)

_queue: asyncio.Queue[str] | None = None
_workers: list[asyncio.Task] = []
_running: dict[str, asyncio.Task] = {}  # documents being processed now
_deleting: set[asyncio.Task] = set()


async def _set(doc_id: str, **fields) -> None:
    await col(C.DOCUMENTS).update_one({"_id": doc_id}, {"$set": {**fields, "updated_at": now()}})


async def _progress(doc_id: str, stage: str, done: int = 0, total: int = 0) -> None:
    pct = round(100 * done / total, 1) if total else 0
    await _set(doc_id, progress={"stage": stage, "done": done, "total": total, "percent": pct})


async def _vlm_ocr(render: bytes) -> str | None:
    try:
        res = await llm.vision(
            "Transcribe ALL text on this page exactly as written, preserving reading order, headings, "
            "lists and tables (as markdown). Do not summarise, translate or add anything. "
            "If there is no text, reply with an empty string.",
            [("image/jpeg", base64.b64encode(render).decode())],
            max_tokens=3000,
        )
        return res.text.strip()
    except Exception as e:  # noqa: BLE001
        log.warning("VLM OCR failed: %s", e)
        return None


async def _profile(doc_id: str, filename: str, pages_text: list[str]) -> dict | None:
    sample = truncate_tokens("\n\n".join(pages_text[:4]), 2500)
    if not sample.strip():
        return None
    try:
        data, _ = await llm.chat_json(
            [
                {"role": "system", "content": "You describe documents for a routing system. Reply in JSON only."},
                {"role": "user", "content": (
                    f"File name: {filename}\n\nOpening pages:\n{sample}\n\n"
                    'Return JSON: {"title": str, "language": str, "doc_type": str, '
                    '"summary": "2-3 sentences", "topics": [up to 10 short keywords]}'
                )},
            ],
            tier="fast",
            max_tokens=500,
        )
        return data if isinstance(data, dict) else None
    except Exception as e:  # noqa: BLE001
        log.info("profile generation skipped for %s: %s", doc_id, e)
        return None


async def process_document(doc_id: str) -> None:
    doc_rec = await col(C.DOCUMENTS).find_one({"_id": doc_id})
    if not doc_rec or doc_rec.get("status") == "deleting":
        return
    storage = get_storage()
    filename = doc_rec["filename"]
    ocr_tasks: list[tuple[int, asyncio.Task]] = []
    try:
        await _set(doc_id, status="processing", error=None)
        await _cleanup_derived(doc_id)
        data = await get_bytes(doc_rec["file_ref"])
        pdf = await asyncio.to_thread(open_document, data, filename)
        total = pdf.page_count
        meta = await asyncio.to_thread(doc_metadata, pdf)
        await _set(doc_id, page_count=total, metadata=meta)

        # ── 1. page-wise extraction ──────────────────────────────
        seen_xrefs: set[int] = set()
        xref_to_image: dict[int, str] = {}
        page_records: list[dict] = []
        image_count = 0
        scanned: dict[int, bytes] = {}  # pages without a text layer
        for i in range(total):
            pe = await asyncio.to_thread(extract_page, pdf, i, seen_xrefs)
            render_ref = await storage.put(pe.render_jpeg, f"page_{pe.page_number}.jpg", "image/jpeg", doc_id, "page")
            render_id = new_id()
            await col(C.IMAGES).insert_one({
                "_id": render_id, "doc_id": doc_id, "page_number": pe.page_number, "kind": "page_render",
                "bbox": [0, 0, pe.width, pe.height], "mime": "image/jpeg", "storage_ref": render_ref,
                "created_at": now(),
            })
            image_ids = []
            for im in pe.images:
                if im.data is None:  # reused xref (e.g. a logo on every page)
                    if im.xref in xref_to_image:
                        image_ids.append(xref_to_image[im.xref])
                    continue
                mime = f"image/{im.ext}"
                ref = await storage.put(im.data, f"p{pe.page_number}_x{im.xref}.{im.ext}", mime, doc_id, "image")
                iid = new_id()
                await col(C.IMAGES).insert_one({
                    "_id": iid, "doc_id": doc_id, "page_number": pe.page_number, "kind": "embedded",
                    "bbox": im.bbox, "width": im.width, "height": im.height, "mime": mime,
                    "storage_ref": ref, "created_at": now(),
                })
                xref_to_image[im.xref] = iid
                image_ids.append(iid)
                image_count += 1
            rec = {
                "_id": f"{doc_id}:{pe.page_number}", "doc_id": doc_id, "page_number": pe.page_number,
                "width": pe.width, "height": pe.height, "text": pe.text, "blocks": pe.blocks,
                "image_ids": image_ids, "render_id": render_id, "char_count": len(pe.text),
                "ocr": pe.ocr_engine, "needs_ocr": pe.needs_ocr, "extraction": {"engine": "pymupdf"},
            }
            page_records.append(rec)
            await col(C.PAGES).replace_one({"_id": rec["_id"]}, rec, upsert=True)
            if pe.needs_ocr:
                scanned[i] = pe.render_jpeg
            if (i + 1) % 5 == 0 or i + 1 == total:
                await _progress(doc_id, "extracting", i + 1, total)
        # ── 2. Docling: layout, tables, reading order and OCR ─────
        if docling_client.available():
            await _docling_pass(doc_id, pdf, total, page_records)
        pdf.close()

        # ── 3. vision model for pages that are still empty ───────
        if _ocr_enabled():
            ocr_tasks += [(i, asyncio.create_task(_vlm_ocr(img))) for i, img in scanned.items()
                          if page_records[i]["char_count"] < 25]
        if ocr_tasks:
            await _progress(doc_id, "ocr", 0, len(ocr_tasks))
            for n, (i, task) in enumerate(ocr_tasks, 1):
                text = await task
                if text:
                    rec = page_records[i]
                    rec.update(text=text, ocr="vlm", needs_ocr=False, char_count=len(text), extraction={"engine": "vlm"}, blocks=[{
                        "type": "text", "text": text, "bbox": [0, 0, rec["width"], rec["height"]],
                        "font_size": 0, "bold": False, "n_lines": text.count("\n") + 1,
                    }])
                    await col(C.PAGES).replace_one({"_id": rec["_id"]}, rec)
                await _progress(doc_id, "ocr", n, len(ocr_tasks))

        # ── 4. chunking ──────────────────────────────────────────
        await _progress(doc_id, "chunking", 0, 1)
        title = (meta.get("title") or filename).strip()
        chunks = await asyncio.to_thread(build_chunks, page_records, title, meta.get("toc"))
        for c in chunks:
            c["_id"] = new_id()
            c["doc_id"] = doc_id
        for a, b in zip(chunks, chunks[1:]):
            a["next_id"], b["prev_id"] = b["_id"], a["_id"]

        # ── 5. embedding + vector upsert (batched) ───────────────
        batch = 64
        for s in range(0, len(chunks), batch):
            part = chunks[s : s + batch]
            embs = await embeddings.embed_texts([c["embed_text"] for c in part])
            points = []
            for c, e in zip(part, embs):
                vec: dict = {qdrant.DENSE: e.dense}
                if e.sparse_indices:
                    vec[qdrant.SPARSE] = qm.SparseVector(indices=e.sparse_indices, values=e.sparse_values)
                points.append(qm.PointStruct(id=c["_id"], vector=vec, payload={
                    "doc_id": doc_id, "chunk_id": c["_id"], "chunk_index": c["chunk_index"],
                    "pages": c["pages"], "section": " > ".join(c["section_path"]), "type": c["type"],
                }))
            await qdrant.upsert_points(points)
            if part:
                await col(C.CHUNKS).insert_many(part)
            await _progress(doc_id, "embedding", min(s + batch, len(chunks)), len(chunks))

        # ── 6. profile for the router (best effort) ──────────────
        await _progress(doc_id, "profiling", 0, 1)
        profile = await _profile(doc_id, filename, [p["text"] for p in page_records])

        await _set(
            doc_id, status="ready", chunk_count=len(chunks), image_count=image_count, profile=profile,
            ocr_pages=sum(1 for p in page_records if p.get("ocr")),
            progress={"stage": "done", "done": 1, "total": 1, "percent": 100},
        )
        log.info("Document %s ready: %d pages, %d chunks, %d images", doc_id, total, len(chunks), image_count)
    except Exception as e:  # noqa: BLE001
        log.exception("Processing failed for %s", doc_id)
        await _set(doc_id, status="failed", error=f"{type(e).__name__}: {e}")
    finally:
        for _, t in ocr_tasks:
            t.cancel()


async def _docling_pass(doc_id: str, pdf, total: int, page_records: list[dict]) -> None:
    """Replace the basic extraction with Docling's, page by page. Failures keep what we have."""
    done = 0
    await _progress(doc_id, "docling", 0, total)
    try:
        data = await asyncio.to_thread(pdf.tobytes)
        async for page in docling_client.extract(data, total):
            rec = page_records[page["page_number"] - 1]
            blocks = docling_client.to_blocks(page, rec["width"], rec["height"])
            text = "\n\n".join(b["text"] for b in blocks)
            # never trade a page with text for an (almost) empty one
            if len(text.strip()) >= 25 or len(text) >= len(rec["text"]):
                ocr = page.get("ocr_confidence") is not None
                rec.update(text=text, blocks=blocks, char_count=len(text),
                           ocr="docling" if ocr and text.strip() else None,
                           needs_ocr=rec["needs_ocr"] and len(text.strip()) < 25,
                           extraction={"engine": "docling", **{k: page.get(k) for k in (
                               "ocr_confidence", "layout_confidence", "parse_confidence")}})
                await col(C.PAGES).replace_one({"_id": rec["_id"]}, rec, upsert=True)
            done += 1
            await _progress(doc_id, "docling", done, total)
    except Exception as e:  # noqa: BLE001
        log.warning("Docling failed for %s after %d/%d pages, keeping PyMuPDF for the rest: %s: %s",
                    doc_id, done, total, type(e).__name__, e)


def _ocr_enabled() -> bool:
    from app.config import settings

    return settings.OCR_WITH_VLM and bool(settings.GROQ_API_KEY)


async def _cleanup_derived(doc_id: str) -> None:
    """Remove derived data (for reprocessing) but keep the original file."""
    images = col(C.IMAGES)
    async for im in images.find({"doc_id": doc_id}, {"storage_ref": 1}):
        try:
            await delete_ref(im["storage_ref"])
        except Exception:  # noqa: BLE001
            pass
    await images.delete_many({"doc_id": doc_id})
    await col(C.PAGES).delete_many({"doc_id": doc_id})
    await col(C.CHUNKS).delete_many({"doc_id": doc_id})
    await col(C.CACHE).delete_many({"doc_id": doc_id})
    try:
        await qdrant.delete_doc(doc_id)
    except Exception:  # noqa: BLE001
        pass


async def request_delete(doc_id: str) -> None:
    """Cancel processing if it is running, hide the document now, and remove its data in the background."""
    await col(C.DOCUMENTS).update_one({"_id": doc_id}, {"$set": {"status": "deleting", "updated_at": now()}})
    await col(C.SESSIONS).update_many({"doc_ids": doc_id}, {"$pull": {"doc_ids": doc_id}})
    task = asyncio.create_task(_delete_quietly(doc_id))
    _deleting.add(task)
    task.add_done_callback(_deleting.discard)


async def _delete_quietly(doc_id: str) -> None:
    try:
        await delete_document(doc_id)
    except Exception:  # noqa: BLE001 - status stays "deleting"; retried on the next start
        log.exception("deleting %s failed, will retry on restart", doc_id)


async def delete_document(doc_id: str) -> None:
    running = _running.get(doc_id)
    if running:
        running.cancel()
        await asyncio.wait({running}, timeout=60)
    await _cleanup_derived(doc_id)
    await get_storage().delete_doc(doc_id)
    await col(C.DOCUMENTS).delete_one({"_id": doc_id})
    await col(C.SESSIONS).update_many({"doc_ids": doc_id}, {"$pull": {"doc_ids": doc_id}})


# ── queue ─────────────────────────────────────────────────────
async def enqueue(doc_id: str) -> None:
    assert _queue is not None, "ingestion workers not started"
    await _set(doc_id, status="queued", progress={"stage": "queued", "done": 0, "total": 0, "percent": 0})
    await _queue.put(doc_id)


async def _worker(n: int) -> None:
    while True:
        doc_id = await _queue.get()  # type: ignore[union-attr]
        task = asyncio.create_task(process_document(doc_id))
        _running[doc_id] = task
        try:
            await asyncio.wait({task})
        finally:
            task.cancel()  # no-op when finished; stops the job if the worker is shut down
            _running.pop(doc_id, None)
            _queue.task_done()  # type: ignore[union-attr]


async def start_workers(count: int) -> None:
    global _queue
    _queue = asyncio.Queue()
    for n in range(count):
        _workers.append(asyncio.create_task(_worker(n)))


async def resume_interrupted() -> None:
    # resume anything interrupted by a restart
    async for d in col(C.DOCUMENTS).find({"status": {"$in": ["queued", "processing"]}}, {"_id": 1}):
        log.info("Resuming interrupted processing of %s", d["_id"])
        await _queue.put(d["_id"])
    async for d in col(C.DOCUMENTS).find({"status": "deleting"}, {"_id": 1}):
        await request_delete(d["_id"])


async def stop_workers() -> None:
    for t in _workers:
        t.cancel()
    _workers.clear()

