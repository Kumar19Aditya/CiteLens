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
from app.services import llm, retrieval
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


async def image_qa(ctx: AgentContext) -> AgentResult:
    r = ctx.route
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
        res = await llm.vision(prompt, images_payload, system=VLM_SYSTEM)
    except llm.LLMUnavailable:
        return AgentResult(answer=LLM_DOWN_MESSAGE, citations=citations[:5])
    return AgentResult(answer=res.text, citations=citations[:5], models=[res.model])
