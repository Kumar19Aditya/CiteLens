"""Cross-document verification agents.

fact_check – extract checkable claims from the target document (or take the user's claim),
             retrieve evidence from the reference document, and judge each claim
             (supported / contradicted / not_found) with cited evidence.
proofread  – page-wise spelling / grammar / punctuation review in parallel, each issue
             located back to the bounding box of the block it occurs in.
"""
import logging

from app.agents.base import LLM_DOWN_MESSAGE, AgentContext, AgentResult
from app.agents.common import (cache_get, cache_key, cache_set, gather_limited, load_pages, page_batches,
                               resolve_pages)
from app.config import settings
from app.services import llm, retrieval
from app.utils.text import normalize_ws, truncate_tokens

log = logging.getLogger(__name__)

CLAIMS_SYSTEM = """Extract the specific, checkable factual claims from the text (numbers, dates, names, quantities, definitions, causal statements, requirements).
Skip opinions and vague statements. Each claim must be self-contained and quote figures exactly.
Reply JSON: {"claims": [{"claim": str, "page": int}]} with at most %d claims."""

JUDGE_SYSTEM = """You verify claims against EVIDENCE from a reference document. For each claim decide:
- "supported": the evidence states the same thing
- "contradicted": the evidence states something incompatible (different number, date, name, fact)
- "not_found": the evidence does not address the claim
Use only the evidence. Reply JSON: {"results": [{"id": int, "verdict": str, "explanation": str (short, quote the evidence), "evidence": [source labels]}]}"""

PROOF_SYSTEM = """You are a careful proofreader. Find spelling mistakes, grammatical errors, punctuation errors, wrong word usage and obvious typos in the text.
Do NOT flag style preferences, domain terms, names, abbreviations, or text broken by PDF extraction (odd spacing/line breaks).
"original" must be copied exactly from the text (a short span). Reply JSON:
{"issues": [{"page": int, "original": str, "suggestion": str, "type": "spelling"|"grammar"|"punctuation"|"usage", "explanation": str}]}
Return {"issues": []} if there are none."""


async def _claims_for_batch(doc: dict, batch: dict, per_batch: int) -> list[dict]:
    key = cache_key("claims", doc["_id"], batch["pages"], str(per_batch))
    cached = await cache_get(key)
    if cached is not None:
        return cached
    data, _ = await llm.chat_json(
        [{"role": "system", "content": CLAIMS_SYSTEM % per_batch}, {"role": "user", "content": batch["text"]}],
        tier="fast", max_tokens=900,
    )
    claims = [c for c in (data.get("claims") if isinstance(data, dict) else data) or []
              if isinstance(c, dict) and c.get("claim")]
    await cache_set(key, doc["_id"], claims)
    return claims


async def fact_check(ctx: AgentContext) -> AgentResult:
    r = ctx.route
    ref = ctx.doc(r.reference_doc_id) if r.reference_doc_id else None
    targets = [d for d in ctx.target_docs if not ref or d["_id"] != ref["_id"]]
    if not ref or not targets:
        return AgentResult(answer=("Fact-checking needs two documents in this session: the one to check and a reference. "
                                   "Attach the reference document to the session (or pass `reference_doc_id`)."))
    target = targets[0]
    await ctx.emit("step", {"step": "fact_check", "target": target["filename"], "reference": ref["filename"]})

    # 1. claims
    claims: list[dict]
    if r.claim:
        claims = [{"claim": r.claim, "page": (r.pages or [None])[0]}]
    else:
        pages = resolve_pages(r.pages, target.get("page_count", 0)) if r.pages else None
        batches = page_batches(await load_pages(target["_id"], pages, {"text": 1, "page_number": 1}))
        if not batches:
            return AgentResult(answer="The target document has no extractable text to check.")
        max_claims = settings.MAX_FACT_CHECK_CLAIMS
        per_batch = max(3, min(12, max_claims // max(1, len(batches)) + 1))
        if len(batches) * per_batch > max_claims * 2:  # very long doc: sample batches evenly
            step = len(batches) / max(1, max_claims // 3)
            batches = [batches[int(i * step)] for i in range(max_claims // 3)]
        res = await gather_limited([_claims_for_batch(target, b, per_batch) for b in batches], settings.LLM_MAX_CONCURRENCY)
        claims = [c for x in res if isinstance(x, list) for c in x][:max_claims]
        if not claims:
            failed = all(isinstance(x, Exception) for x in res)
            return AgentResult(answer=LLM_DOWN_MESSAGE if failed else "No checkable factual claims were found.")
    await ctx.emit("step", {"step": "claims", "count": len(claims)})

    # 2. evidence per claim (reference doc only)
    async def evidence(c):
        hits = await retrieval.search([c["claim"]], [ref["_id"]], top_k=4)
        return await retrieval.build_sources(hits, budget=900, questions=[c["claim"]])

    ev = await gather_limited([evidence(c) for c in claims], 4)
    ev = [e if isinstance(e, list) else [] for e in ev]

    # 3. judge in groups of 5 claims
    results: list[dict] = []
    groups = [list(range(i, min(i + 5, len(claims)))) for i in range(0, len(claims), 5)]

    async def judge(idx: list[int]):
        blocks = []
        for i in idx:
            srcs = ev[i]
            for s in srcs:
                s.label = f"E{i}.{s.label[1:]}"
            ev_text = retrieval.format_sources(srcs) if srcs else "(no relevant evidence found)"
            blocks.append(f"CLAIM id={i}: {claims[i]['claim']}\nEVIDENCE:\n{truncate_tokens(ev_text, 900)}")
        data, _ = await llm.chat_json([{"role": "system", "content": JUDGE_SYSTEM},
                                       {"role": "user", "content": "\n\n=====\n\n".join(blocks)}],
                                      tier="main", max_tokens=1200)
        return data.get("results", []) if isinstance(data, dict) else []

    judged = await gather_limited([judge(g) for g in groups], settings.LLM_MAX_CONCURRENCY)
    verdicts: dict[int, dict] = {}
    for g, out in zip(groups, judged):
        if isinstance(out, Exception):
            for i in g:
                verdicts[i] = {"verdict": "unverified", "explanation": "LLM unavailable"}
            continue
        for item in out:
            try:
                verdicts[int(item["id"])] = item
            except (KeyError, ValueError, TypeError):
                continue

    counts = {"supported": 0, "contradicted": 0, "not_found": 0, "unverified": 0}
    rows = []
    for i, c in enumerate(claims):
        v = verdicts.get(i, {"verdict": "unverified", "explanation": ""})
        verdict = v.get("verdict") if v.get("verdict") in counts else "unverified"
        counts[verdict] += 1
        results.append({
            "claim": c["claim"], "page": c.get("page"), "verdict": verdict, "explanation": v.get("explanation", ""),
            "evidence": [{"doc_id": s.doc_id, "pages": s.pages, "confidence": s.confidence, "bboxes": s.bboxes, "snippet": s.text[:300]} for s in ev[i]],
        })
        icon = {"supported": "✅", "contradicted": "❌", "not_found": "❔", "unverified": "⚠️"}[verdict]
        ref_pages = ", ".join(str(p) for s in ev[i][:2] for p in s.pages[:2]) or "—"
        rows.append(f"| {icon} {verdict} | {normalize_ws(c['claim'])[:160]} | {c.get('page') or '—'} | {ref_pages} | "
                    f"{normalize_ws(v.get('explanation', ''))[:200]} |")
    summary = ", ".join(f"{k}: {v}" for k, v in counts.items() if v)
    answer = (f"**Fact check of _{target['filename']}_ against _{ref['filename']}_** — {len(claims)} claims ({summary})\n\n"
              "| Verdict | Claim | Page | Ref. page | Explanation |\n|---|---|---|---|---|\n" + "\n".join(rows))
    return AgentResult(answer=answer, data={"results": results, "counts": counts,
                                            "target_doc_id": target["_id"], "reference_doc_id": ref["_id"]},
                       grounded=True)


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

