"""Proofreading agent: page-wise spelling / grammar / punctuation review in parallel, each issue
located back to the bounding box of the block it occurs in.
"""
import logging

from app.agents.base import LLM_DOWN_MESSAGE, AgentContext, AgentResult
from app.agents.common import (cache_get, cache_key, cache_set, gather_limited, load_pages, page_batches,
                               resolve_pages)
from app.config import settings
from app.services import llm
from app.utils.text import normalize_ws

log = logging.getLogger(__name__)

PROOF_SYSTEM = """You are a careful proofreader. Find spelling mistakes, grammatical errors, punctuation errors, wrong word usage and obvious typos in the text.
Do NOT flag style preferences, domain terms, names, abbreviations, or text broken by PDF extraction (odd spacing/line breaks).
"original" must be copied exactly from the text (a short span). Reply JSON:
{"issues": [{"page": int, "original": str, "suggestion": str, "type": "spelling"|"grammar"|"punctuation"|"usage", "explanation": str}]}
Return {"issues": []} if there are none."""


def _locate(page: dict, original: str) -> list[float] | None:
    needle = normalize_ws(original).lower()
    if not needle:
        return None
    for b in page.get("blocks", []):
        if needle in normalize_ws(b["text"]).lower():
            return b["bbox"]
    return None


async def proofread(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    all_issues: list[dict] = []
    warnings: list[str] = []
    for d in ctx.target_docs:
        pages = resolve_pages(r.pages, d.get("page_count", 0)) if r.pages else None
        page_docs = await load_pages(d["_id"], pages, {"text": 1, "page_number": 1, "blocks": 1})
        by_num = {p["page_number"]: p for p in page_docs}
        batches = page_batches(page_docs, budget=1800)
        await ctx.emit("step", {"step": "proofreading", "doc": d["filename"], "batches": len(batches)})

        async def check(b, d=d):
            key = cache_key("proof", d["_id"], b["pages"])
            cached = await cache_get(key)
            if cached is not None:
                return cached
            data, _ = await llm.chat_json([{"role": "system", "content": PROOF_SYSTEM},
                                           {"role": "user", "content": b["text"]}], tier="main", max_tokens=1500)
            issues = (data.get("issues") if isinstance(data, dict) else data) or []
            issues = [i for i in issues if isinstance(i, dict) and i.get("original") and i.get("suggestion")
                      and normalize_ws(i["original"]) != normalize_ws(i["suggestion"])]
            await cache_set(key, d["_id"], issues)
            return issues

        res = await gather_limited([check(b) for b in batches], settings.LLM_MAX_CONCURRENCY)
        for b, issues in zip(batches, res):
            if isinstance(issues, Exception):
                warnings.append(f"{d['filename']} pages {b['pages'][0]}-{b['pages'][-1]} not checked (LLM unavailable)")
                continue
            for it in issues:
                pg = it.get("page") if it.get("page") in by_num else b["pages"][0]
                bbox = _locate(by_num[pg], it["original"]) or next(
                    (bb for p in b["pages"] if (bb := _locate(by_num[p], it["original"]))), None)
                # drop issues whose "original" text doesn't exist in the page (hallucinated)
                if bbox is None and normalize_ws(it["original"]).lower() not in normalize_ws(b["text"]).lower():
                    continue
                all_issues.append({**it, "page": pg, "doc_id": d["_id"], "filename": d["filename"], "bbox": bbox})

    if not all_issues:
        msg = "No spelling or grammar issues found." if not warnings else LLM_DOWN_MESSAGE
        return AgentResult(answer=msg, warnings=warnings, data={"issues": []})
    lines = ["| Page | Type | Original | Suggestion | Note |", "|---|---|---|---|---|"]
    for it in all_issues:
        lines.append(f"| {it['page']} | {it.get('type', '')} | {it['original']} | {it['suggestion']} | "
                     f"{normalize_ws(it.get('explanation', ''))[:120]} |")
    answer = f"Found **{len(all_issues)}** issue(s):\n\n" + "\n".join(lines)
    return AgentResult(answer=answer, warnings=warnings, data={"issues": all_issues},
                       citations=[{"label": f"p{i['page']}", "doc_id": i["doc_id"], "pages": [i["page"]],
                                   "bboxes": [{"page": i["page"], "bbox": i["bbox"]}] if i["bbox"] else []}
                                  for i in all_issues[:50]])

