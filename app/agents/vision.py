"""Image Q&A agent: sends a page's extracted images (and its render) to the Groq VLM."""
import asyncio
import base64
import io
import logging

from PIL import Image

from app.agents.base import LLM_DOWN_MESSAGE, AgentContext, AgentResult
from app.agents.common import resolve_pages
from app.db.mongo import C, col
from app.db.storage import get_bytes
from app.services import llm, retrieval, visuals
from app.services.media import clock, page_at, timed_text
from app.utils.text import truncate_tokens

log = logging.getLogger(__name__)

VLM_SYSTEM = """You are a precise visual analyst for documents. Describe and interpret only what is visible in the images.
Read text, numbers, axes, legends and labels carefully. If something is unreadable or not present, say so instead of guessing.
The page text is given for context (captions, references); prefer what the image actually shows."""


def _prepare(data: bytes, max_side: int = 1600) -> tuple[str, str]:
    img = Image.open(io.BytesIO(data))
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "image/jpeg", base64.b64encode(buf.getvalue()).decode()


async def _find_pages_by_search(ctx: AgentContext) -> list[tuple[dict, int]]:
    """No page given: find the most relevant page that actually has images."""
    hits = await retrieval.search([ctx.route.standalone_query or ctx.question], [d["_id"] for d in ctx.target_docs], top_k=10)
    for h in hits:
        for p in h.chunk["pages"]:
            if await col(C.IMAGES).count_documents({"doc_id": h.chunk["doc_id"], "page_number": p, "kind": "embedded"}, limit=1):
                d = ctx.doc(h.chunk["doc_id"])
                if d:
                    return [(d, p)]
    if hits:
        d = ctx.doc(hits[0].chunk["doc_id"])
        return [(d, hits[0].chunk["pages"][0])] if d else []
    return []


VIDEO_SYSTEM = """You explain what a video shows at one moment. You get the picture on screen then, and what the speaker says around it.
First say what the picture shows: what it depicts, its parts, labels and text, and what it is about. Read text and numbers carefully; if something is unreadable, say so.
Then, if the words relate to the picture, use them to explain it. Keep apart what is shown and what is said, and never claim the speaker says something about the picture if they don't."""


async def _video_moment(ctx: AgentContext) -> tuple[dict, float] | None:
    """The video and moment a question about a picture is about."""
    r = ctx.route
    videos = [d for d in ctx.target_docs if d.get("kind") == "video"]
    if not videos:
        return None
    if r.time is not None:
        return videos[0], r.time
    hits = await retrieval.search([r.standalone_query or ctx.question, *r.search_queries], [d["_id"] for d in ctx.target_docs], top_k=12)
    if not hits or not ctx.doc(hits[0].chunk["doc_id"]).get("page_times"):
        return None  # the best match is a page of a document
    best = next((h for h in hits if h.chunk.get("type") == "visual"), hits[0])
    doc = ctx.doc(best.chunk["doc_id"])
    return (doc, best.chunk["segments"][0]["start"]) if doc.get("kind") == "video" else None


async def _video_qa(ctx: AgentContext, doc: dict, t: float) -> AgentResult:
    r = ctx.route
    # a described picture is shown a little after it appears, when it is complete
    frame = None if r.time is not None else await col(C.IMAGES).find_one({"doc_id": doc["_id"], "kind": "frame", "time": t})
    picture = await get_bytes(frame["storage_ref"]) if frame else await visuals.picture_at(doc, t)
    if not picture:
        return AgentResult(answer=f"I couldn't read the picture at {clock(t)}.")
    page = await col(C.PAGES).find_one({"doc_id": doc["_id"], "page_number": page_at(doc, t)}, {"blocks": 1})
    near = [b for b in (page or {}).get("blocks", []) if b["end"] >= t - 12 and b["start"] <= t + 25]
    lang = f"\nAnswer in {r.target_language}." if r.target_language else ""
    await ctx.emit("step", {"step": "vision", "images": 1})
    said = timed_text(near, every=10) or "(nothing is said around this moment)"
    words = "; ".join(visuals.text_at(doc, t)) or "(none)"
    facts = f"WHAT IS SAID AROUND IT:\n{said}\n\nTEXT READ FROM THE SCREEN BY A TEXT READER (trust it for names):\n{truncate_tokens(words, 1200)}\n\nQUESTION: {ctx.question}{lang}"
    warnings = []
    try:
        res = await llm.vision(f"The picture is on screen at {clock(t)} of \"{doc['filename']}\".\n\n{facts}",
                               [await asyncio.to_thread(_prepare, picture)], system=VIDEO_SYSTEM, on_draft=ctx.show_draft)
    except llm.LLMUnavailable:  # the picture model has its own, smaller allowance: the words on screen are still known
        if words == "(none)":
            raise
        res = await llm.chat([{"role": "system", "content": "You tell what is on screen at one moment of a video. You cannot see the picture: you only have the text "
                               "read from it and what is said. Use nothing else, and list the names on screen if that helps the question."},
                              {"role": "user", "content": f"Moment: {clock(t)}.\n\n{facts}"}], max_tokens=1500, on_draft=ctx.show_draft)
        warnings = ["The picture model is at its limit right now, so this is based on the text on screen and the speech, not on the picture itself."]
    return AgentResult(answer=res.text, models=[res.model], warnings=warnings, citations=[{
        "label": "S1", "doc_id": doc["_id"], "filename": doc["filename"], "pages": [page_at(doc, t)], "bboxes": [], "time": t, "time_checked": True,
        "snippet": (frame or {}).get("description") or f"On screen at {clock(t)}"}])


async def image_qa(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    if moment := await _video_moment(ctx):
        return await _video_qa(ctx, *moment)
    targets: list[tuple[dict, int]] = []
    for d in ctx.target_docs:
        for p in resolve_pages(r.pages, d.get("page_count", 0)):
            targets.append((d, p))
    if not targets:
        targets = await _find_pages_by_search(ctx)
    if not targets:
        return AgentResult(answer="I couldn't locate a page with images for this question. Please mention the page number.")
    targets = targets[:2]

    images_payload: list[tuple[str, str]] = []
    citations, descriptions, page_texts = [], [], []
    for d, p in targets:
        embedded = await col(C.IMAGES).find({"doc_id": d["_id"], "page_number": p, "kind": "embedded"}) \
            .sort([("bbox.1", 1), ("bbox.0", 1)]).to_list(None)
        render = await col(C.IMAGES).find_one({"doc_id": d["_id"], "page_number": p, "kind": "page_render"})
        page = await col(C.PAGES).find_one({"doc_id": d["_id"], "page_number": p}, {"text": 1})
        chosen = embedded
        if r.image_index and 1 <= r.image_index <= len(embedded):
            chosen = [embedded[r.image_index - 1]]
        chosen = chosen[:3]
        selected = list(chosen) + ([render] if render else [])
        for i, im in enumerate(selected):
            try:
                data = await get_bytes(im["storage_ref"])
                images_payload.append(await asyncio.to_thread(_prepare, data))
            except Exception as e:  # noqa: BLE001
                log.warning("image load failed %s: %s", im["_id"], e)
                continue
            label = "full page render" if im["kind"] == "page_render" else f"image {embedded.index(im) + 1} of {len(embedded)}"
            descriptions.append(f"Image #{len(images_payload)}: {d['filename']} page {p}, {label}")
            citations.append({"label": f"img{len(images_payload)}", "doc_id": d["_id"], "filename": d["filename"],
                              "pages": [p], "image_id": im["_id"], "bboxes": [{"page": p, "bbox": im.get("bbox")}]})
        if page and page.get("text"):
            page_texts.append(f"[{d['filename']} page {p}]\n{truncate_tokens(page['text'], 1200)}")

    if not images_payload:
        return AgentResult(answer="There are no images on the requested page(s).", grounded=True)
    images_payload = images_payload[:5]
    lang = f"\nAnswer in {r.target_language}." if r.target_language else ""
    prompt = (f"{chr(10).join(descriptions[:5])}\n\nPAGE TEXT (context):\n{truncate_tokens(chr(10).join(page_texts), 2000) or '(none)'}"
              f"\n\nQUESTION: {ctx.question}{lang}\n\nRefer to images by their number.")
    await ctx.emit("step", {"step": "vision", "images": len(images_payload)})
    try:
        res = await llm.vision(prompt, images_payload, system=VLM_SYSTEM, on_draft=ctx.show_draft)
    except llm.LLMUnavailable:
        return AgentResult(answer=LLM_DOWN_MESSAGE, citations=citations[:5])
    return AgentResult(answer=res.text, citations=citations[:5], models=[res.model])
