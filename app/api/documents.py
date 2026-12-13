"""Document upload, processing status, page / chunk / image access."""
import asyncio
import hashlib
import re
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response, StreamingResponse

from app.api.projects import get_project_or_404
from app.api.schemas import DocumentMove, doc_out
from app.config import settings
from app.db.mongo import C, col
from app.db.storage import StorageError, file_size, get_bytes, get_storage, read_range
from app.services import confidence, ingestion, media
from app.services.extraction import SUPPORTED_EXT
from app.utils.text import new_id, now

router = APIRouter(prefix="/documents", tags=["documents"])


async def _get_doc(doc_id: str) -> dict:
    d = await col(C.DOCUMENTS).find_one({"_id": doc_id, "status": {"$ne": "deleting"}})
    if not d:
        raise HTTPException(404, "Document not found")
    return d


@router.post("", status_code=202, summary="Upload a document; processing starts in the background")
async def upload(file: UploadFile = File(...), force: bool = Query(False, description="Re-process even if an identical file exists"),
                 project_id: str | None = Query(None, description="Project to store it in; omit for global")):
    ext = Path(file.filename or "").suffix.lower()
    recording = media.is_media(file.filename)
    if ext not in SUPPORTED_EXT and not recording:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXT | media.MEDIA_EXT))}")
    if project_id:
        await get_project_or_404(project_id)
    size = file.size or 0  # already on disk at this point, so recordings are never loaded into memory
    limit = settings.MAX_MEDIA_UPLOAD_MB if recording else settings.MAX_UPLOAD_MB
    if not size:
        raise HTTPException(400, "Empty file")
    if size > limit * 1024 * 1024:
        raise HTTPException(413, f"File larger than {limit} MB")
    sha = (await asyncio.to_thread(hashlib.file_digest, file.file, "sha256")).hexdigest()
    await file.seek(0)
    if not force:
        existing = await col(C.DOCUMENTS).find_one({
            "sha256": sha, "status": {"$in": ["ready", "processing", "queued"]},
            "project_id": {"$in": [None, project_id]}})  # never reuse another project's copy
        if existing:
            return {**doc_out(existing), "duplicate": True}
    doc_id = new_id()
    ref = await get_storage().put_file(file.file, file.filename or f"upload{ext}", file.content_type or "application/octet-stream",
                                  doc_id, "original")
    rec = {"_id": doc_id, "filename": file.filename, "content_type": file.content_type, "size": size,
           "sha256": sha, "file_ref": ref, "project_id": project_id, "status": "queued", "created_at": now(), "updated_at": now()}
    await col(C.DOCUMENTS).insert_one(rec)
    await ingestion.enqueue(doc_id)
    return {**doc_out(rec), "duplicate": False}


@router.get("", summary="List documents")
async def list_documents(status: str | None = None, project_id: str | None = None,
                         scope: Literal["all", "global", "project", "available"] = "all", skip: int = 0, limit: int = Query(50, le=500)):
    q: dict = {"status": status or {"$ne": "deleting"}}
    if scope == "global":
        q["project_id"] = None
    elif scope == "project":
        q["project_id"] = project_id
    elif scope == "available":  # what a session in this project may use
        q["project_id"] = {"$in": [None, project_id]}
    docs = await col(C.DOCUMENTS).find(q).sort("created_at", -1).skip(skip).limit(limit).to_list(None)
    return {"items": [doc_out(d) for d in docs], "total": await col(C.DOCUMENTS).count_documents(q)}


@router.get("/{doc_id}", summary="Document details and processing progress")
async def get_document(doc_id: str):
    return doc_out(await _get_doc(doc_id))


@router.get("/{doc_id}/status", summary="Lightweight status for polling")
async def status(doc_id: str):
    d = await col(C.DOCUMENTS).find_one({"_id": doc_id}, {"status": 1, "progress": 1, "error": 1})
    if not d:
        raise HTTPException(404, "Document not found")
    return {"id": doc_id, "status": d.get("status"), "progress": d.get("progress"), "error": d.get("error")}


@router.delete("/{doc_id}", summary="Delete a document and all derived data (pages, chunks, vectors, images)")
async def delete_document(doc_id: str):
    await _get_doc(doc_id)
    await ingestion.request_delete(doc_id)
    return {"deleted": doc_id}


@router.post("/{doc_id}/cancel", summary="Cancel processing and discard the document")
async def cancel_document(doc_id: str):
    d = await _get_doc(doc_id)
    if d.get("status") not in ("queued", "processing"):
        raise HTTPException(409, "Document has already finished processing")
    await ingestion.request_delete(doc_id)
    return {"cancelled": doc_id}


@router.patch("/{doc_id}", summary="Move a document to a project or to the global library")
async def move_document(doc_id: str, body: DocumentMove):
    await _get_doc(doc_id)
    if body.project_id:
        await get_project_or_404(body.project_id)
        used = await col(C.SESSIONS).find({"doc_ids": doc_id, "project_id": {"$ne": body.project_id}},
                                          {"name": 1}).to_list(5)
        if used:
            names = ", ".join(f"\u201c{s['name']}\u201d" for s in used)
            raise HTTPException(409, f"This document is used by sessions outside that project: {names}. "
                                     "Remove it from them first.")
    await col(C.DOCUMENTS).update_one({"_id": doc_id}, {"$set": {"project_id": body.project_id}})
    return doc_out(await _get_doc(doc_id))


@router.post("/{doc_id}/reprocess", status_code=202, summary="Re-run the processing pipeline")
async def reprocess(doc_id: str):
    d = await _get_doc(doc_id)
    if d.get("status") in ("queued", "processing"):
        raise HTTPException(409, "Document is already being processed")
    await ingestion.enqueue(doc_id)
    return {"id": doc_id, "status": "queued"}


@router.get("/{doc_id}/file", summary="Download the original file")
async def original_file(doc_id: str, request: Request):
    d = await _get_doc(doc_id)
    if media.is_media(d["filename"]):
        return await _ranged(request, d["file_ref"], d.get("content_type") or "application/octet-stream")
    data = await get_bytes(d["file_ref"])
    return Response(data, media_type=d.get("content_type") or "application/octet-stream",
                    headers={"Content-Disposition": f'inline; filename="{d["filename"]}"'})


async def _ranged(request: Request, ref: str, content_type: str) -> Response:
    """Send a file, or only the part asked for, which is how players jump to a moment."""
    try:
        size = await file_size(ref)
    except StorageError as e:
        raise HTTPException(404, "File not found") from e
    first, last, status = 0, size - 1, 200
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=3600"}
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", request.headers.get("range", "").strip())
    if m and (m[1] or m[2]):
        if m[1]:
            first, last = int(m[1]), min(last, int(m[2])) if m[2] else last
        else:
            first = max(0, size - int(m[2]))
        if first > last:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        status = 206
        headers["Content-Range"] = f"bytes {first}-{last}/{size}"
    length = last - first + 1
    return StreamingResponse(read_range(ref, first, length), status, {**headers, "Content-Length": str(length)}, content_type)


async def _get_recording(doc_id: str) -> dict:
    d = await _get_doc(doc_id)
    if not d.get("media_ref"):
        raise HTTPException(404, "Not a recording, or still being processed")
    return d


@router.get("/{doc_id}/media", summary="The recording, for playing (supports seeking)")
async def play(doc_id: str, request: Request):
    d = await _get_recording(doc_id)
    return await _ranged(request, d["media_ref"], d["media_type"])


@router.get("/{doc_id}/transcript", summary="Everything said in a recording, with times in seconds")
async def transcript(doc_id: str):
    d = await _get_recording(doc_id)
    pages = await col(C.PAGES).find({"doc_id": doc_id}, {"blocks": 1}).sort("page_number", 1).to_list(None)
    shown = await col(C.IMAGES).find({"doc_id": doc_id, "kind": "frame", "useful": True}).sort("time", 1).to_list(None)
    return {"duration": d["duration"], "screen_text": (d.get("screen_text") or {}).get("lines") or [], "visuals": [{"image_id": f["_id"], "start": f["time"], "end": f["time_end"], "description": f["description"],
                                                    "text": f["text"]} for f in shown], "segments": [{k: b[k] for k in ("start", "end", "text")} for p in pages for b in p["blocks"]]}


@router.get("/{doc_id}/pages", summary="Page-wise extracted text (paginated)")
async def list_pages(doc_id: str, skip: int = 0, limit: int = Query(20, le=200), include_blocks: bool = False):
    await _get_doc(doc_id)
    proj = {"blocks": 0} if not include_blocks else {}
    pages = await col(C.PAGES).find({"doc_id": doc_id}, proj or None).sort("page_number", 1).skip(skip).limit(limit).to_list(None)
    return {"items": [_page_out(p) for p in pages], "total": await col(C.PAGES).count_documents({"doc_id": doc_id})}


@router.get("/{doc_id}/pages/{page_number}", summary="One page: text, layout blocks with bboxes, images")
async def get_page(doc_id: str, page_number: int):
    p = await col(C.PAGES).find_one({"doc_id": doc_id, "page_number": page_number})
    if not p:
        raise HTTPException(404, "Page not found")
    images = await col(C.IMAGES).find({"doc_id": doc_id, "page_number": page_number, "kind": "embedded"},
                                      {"storage_ref": 0}).to_list(None)
    return {**_page_out(p), "blocks": p.get("blocks", []), "images": [_image_out(i) for i in images]}


@router.get("/{doc_id}/pages/{page_number}/image", summary="Rendered page image (JPEG)")
async def page_image(doc_id: str, page_number: int):
    im = await col(C.IMAGES).find_one({"doc_id": doc_id, "page_number": page_number, "kind": "page_render"})
    if not im:
        raise HTTPException(404, "Page render not found")
    return await _image_response(im)


@router.get("/{doc_id}/pages/{page_number}/chunks", summary="Chunks (with bboxes) that touch a page")
async def page_chunks(doc_id: str, page_number: int):
    chunks = await col(C.CHUNKS).find({"doc_id": doc_id, "pages": page_number}, {"embed_text": 0}) \
        .sort("chunk_index", 1).to_list(None)
    return {"items": [_chunk_out(c) for c in chunks]}


@router.get("/{doc_id}/pages/{page_number}/annotations", summary="Chunk boxes on a page with confidence % for a question")
async def page_annotations(doc_id: str, page_number: int, question: str = Query(..., min_length=1, max_length=2000),
                           min_confidence: int = Query(0, ge=0, le=99)):
    p = await _get_page(doc_id, page_number)
    return {"doc_id": doc_id, "page_number": page_number, "question": question, "width": p["width"], "height": p["height"],
            "items": await confidence.page_annotations(doc_id, page_number, question, None, min_confidence)}


@router.get("/{doc_id}/pages/{page_number}/annotated", summary="Page image with red boxes and confidence %")
async def annotated_page(doc_id: str, page_number: int, question: str = Query(..., min_length=1, max_length=2000),
                         chunk_ids: str | None = Query(None, description="Comma separated; default: all chunks on the page"),
                         min_confidence: int = Query(0, ge=0, le=99)):
    p = await _get_page(doc_id, page_number)
    im = await col(C.IMAGES).find_one({"doc_id": doc_id, "page_number": page_number, "kind": "page_render"})
    if not im:
        raise HTTPException(404, "Page render not found")
    ids = [c for c in (chunk_ids or "").split(",") if c][:200] or None
    boxes = await confidence.page_annotations(doc_id, page_number, question, ids, min_confidence)
    data = await asyncio.to_thread(confidence.draw, await get_bytes(im["storage_ref"]), p["width"], p["height"], boxes)
    return Response(data, media_type="image/jpeg",
                    headers={"Content-Disposition": f'inline; filename="page-{page_number}-annotated.jpg"'})


async def _get_page(doc_id: str, page_number: int) -> dict:
    await _get_doc(doc_id)
    p = await col(C.PAGES).find_one({"doc_id": doc_id, "page_number": page_number}, {"width": 1, "height": 1})
    if not p:
        raise HTTPException(404, "Page not found")
    return p


@router.get("/{doc_id}/chunks", summary="All chunks (paginated)")
async def list_chunks(doc_id: str, skip: int = 0, limit: int = Query(50, le=500)):
    chunks = await col(C.CHUNKS).find({"doc_id": doc_id}, {"embed_text": 0}).sort("chunk_index", 1) \
        .skip(skip).limit(limit).to_list(None)
    return {"items": [_chunk_out(c) for c in chunks], "total": await col(C.CHUNKS).count_documents({"doc_id": doc_id})}


@router.get("/{doc_id}/images", summary="Extracted (embedded) images of a document")
async def list_images(doc_id: str, page: int | None = None):
    q: dict = {"doc_id": doc_id, "kind": "embedded"}
    if page:
        q["page_number"] = page
    ims = await col(C.IMAGES).find(q, {"storage_ref": 0}).sort([("page_number", 1)]).to_list(None)
    return {"items": [_image_out(i) for i in ims]}


images_router = APIRouter(prefix="/images", tags=["documents"])


@images_router.get("/{image_id}", summary="Image bytes (embedded image or page render)")
async def get_image(image_id: str):
    im = await col(C.IMAGES).find_one({"_id": image_id})
    if not im:
        raise HTTPException(404, "Image not found")
    return await _image_response(im)


async def _image_response(im: dict) -> Response:
    try:
        data = await get_bytes(im["storage_ref"])
    except StorageError as e:
        raise HTTPException(404, str(e)) from e
    return Response(data, media_type=im.get("mime", "image/jpeg"), headers={"Cache-Control": "public, max-age=86400"})


def _page_out(p: dict) -> dict:
    return {"doc_id": p["doc_id"], "page_number": p["page_number"], "width": p.get("width"), "height": p.get("height"),
            "text": p.get("text", ""), "char_count": p.get("char_count", 0), "ocr": p.get("ocr"), "extraction": p.get("extraction"),
            "image_ids": p.get("image_ids", []), "render_url": f"{settings.API_PREFIX}/documents/{p['doc_id']}/pages/{p['page_number']}/image"}


def _image_out(i: dict) -> dict:
    return {"id": i["_id"], "page_number": i["page_number"], "kind": i["kind"], "bbox": i.get("bbox"),
            "width": i.get("width"), "height": i.get("height"), "mime": i.get("mime"),
            "url": f"{settings.API_PREFIX}/images/{i['_id']}"}


def _chunk_out(c: dict) -> dict:
    return {"id": c["_id"], "chunk_index": c["chunk_index"], "type": c.get("type"), "text": c["text"],
            "section_path": c.get("section_path", []), "pages": c["pages"], "bboxes": c.get("bboxes", []),
            "rects": c.get("rects", []), "token_count": c.get("token_count")}
