"""Layout-aware, section-aware hierarchical chunking.

Pipeline
  1. Boilerplate removal  – repeated headers/footers and page numbers in page margins.
  2. Heading detection    – font size vs. body text, bold short lines, PDF outline (TOC) matches.
  3. Section tracking     – a heading stack gives every chunk its section path (breadcrumb).
  4. Sentence packing     – sentences are packed up to a token target, never cutting a sentence,
                            flushing on section boundaries, with sentence-level overlap.
  5. Tables are atomic    – kept whole, or split by rows with the header row repeated.
  6. Contextual headers   – embed_text = document title + section path + chunk text, which
                            sharply improves retrieval on long documents.
  7. Bounding boxes       – each chunk keeps per-page union bbox and the individual block rects
                            so the UI can highlight exactly where an answer came from.
"""
import re
from collections import Counter
from dataclasses import dataclass, field

from app.config import settings
from app.utils.text import estimate_tokens, hard_split, normalize_ws, split_sentences

_PAGE_NUM = re.compile(r"^\W*(page|pg\.?|p\.)?\s*\d{1,4}(\s*(of|/)\s*\d{1,4})?\W*$", re.I)
MARGIN = 0.09


@dataclass
class _Unit:
    text: str
    page: int
    bbox: list[float]
    block_key: tuple
    tokens: int


@dataclass
class _Draft:
    units: list[_Unit] = field(default_factory=list)
    section: list[str] = field(default_factory=list)
    kind: str = "text"

    @property
    def tokens(self) -> int:
        return sum(u.tokens for u in self.units)


def _norm_boiler(text: str) -> str:
    return re.sub(r"\d+", "#", normalize_ws(text).lower())[:120]


def _boilerplate_keys(pages: list[dict], body: float) -> set[str]:
    counter: Counter = Counter()
    for p in pages:
        h = p["height"] or 1
        seen = set()
        for b in p["blocks"]:
            if (b.get("font_size") or 0) >= body * 1.15:  # headings are never running headers
                continue
            y0, y1 = b["bbox"][1], b["bbox"][3]
            if y1 <= h * MARGIN or y0 >= h * (1 - MARGIN):
                seen.add(_norm_boiler(b["text"]))
        counter.update(seen)
    threshold = max(3, int(len(pages) * 0.4))
    return {k for k, c in counter.items() if c >= threshold and len(pages) >= 3}


def _is_margin(b: dict, height: float) -> bool:
    return b["bbox"][3] <= height * MARGIN or b["bbox"][1] >= height * (1 - MARGIN)


def _body_font_size(pages: list[dict]) -> float:
    sizes: Counter = Counter()
    for p in pages:
        for b in p["blocks"]:
            if b["type"] == "text" and b.get("font_size"):
                sizes[round(b["font_size"])] += len(b["text"])
    return float(sizes.most_common(1)[0][0]) if sizes else 10.0


def clean_blocks(pages: list[dict]) -> list[dict]:
    """Return pages with boilerplate removed. Pages: {page_number, height, blocks}."""
    body = _body_font_size(pages)
    boiler = _boilerplate_keys(pages, body)
    out = []
    for p in pages:
        keep = []
        for b in p["blocks"]:
            if b.get("label") in ("page_header", "page_footer"):
                continue
            small = (b.get("font_size") or 0) < body * 1.15
            if small and _is_margin(b, p["height"]) and (_norm_boiler(b["text"]) in boiler or _PAGE_NUM.match(b["text"])):
                continue
            keep.append(b)
        out.append({**p, "blocks": keep})
    return out


def _heading_level(b: dict, body: float, size_levels: dict[int, int], toc: dict[str, int]) -> int | None:
    if b["type"] != "text":
        return None
    text = b["text"].strip()
    if b.get("label"):  # Docling already classified this block
        if b["label"] == "title":
            return 1
        return min(6, 1 + b.get("level", 1)) if b["label"] == "section_header" and len(text) <= 200 else None
    key = normalize_ws(text).lower()
    if key in toc:
        return toc[key]
    if len(text) > 150 or b.get("n_lines", 1) > 3 or len(text) < 2:
        return None
    if re.search(r"[.;,]$", text) and not re.match(r"^\d+(\.\d+)*\.?\s", text):
        return None
    fs = b.get("font_size") or body
    if fs >= body * 1.18:
        return size_levels.get(round(fs), 3)
    if b.get("bold") and fs >= body * 0.97 and len(text) <= 100:
        return max(size_levels.values(), default=2) + 1
    return None


def build_chunks(pages: list[dict], doc_title: str, toc: list[dict] | None = None) -> list[dict]:
    pages = clean_blocks(pages)
    body = _body_font_size(pages)
    heading_sizes = sorted(
        {round(b["font_size"]) for p in pages for b in p["blocks"]
         if b["type"] == "text" and b.get("font_size", 0) >= body * 1.18 and len(b["text"]) <= 150},
        reverse=True,
    )
    size_levels = {s: i + 1 for i, s in enumerate(heading_sizes[:6])}
    toc_map = {normalize_ws(t["title"]).lower(): t["level"] for t in (toc or []) if t.get("title")}

    target, max_t = settings.CHUNK_TARGET_TOKENS, settings.CHUNK_MAX_TOKENS
    overlap_t, min_t = settings.CHUNK_OVERLAP_TOKENS, settings.CHUNK_MIN_TOKENS

    drafts: list[_Draft] = []
    stack: list[tuple[int, str]] = []
    cur = _Draft()

    def section() -> list[str]:
        return [t for _, t in stack]

    def flush(with_overlap: bool) -> None:
        nonlocal cur
        if not cur.units:
            return
        drafts.append(cur)
        carry: list[_Unit] = []
        if with_overlap and cur.kind == "text":
            acc = 0
            for u in reversed(cur.units):
                if acc + u.tokens > overlap_t:
                    break
                carry.insert(0, u)
                acc += u.tokens
            if len(carry) == len(cur.units):  # never carry an entire chunk
                carry = carry[1:]
        cur = _Draft(units=carry, section=section())

    for p in pages:
        pn = p["page_number"]
        for bi, b in enumerate(p["blocks"]):
            key = (pn, bi)
            if b["type"] == "table":
                flush(with_overlap=False)
                rows = b["text"].splitlines()
                header = rows[:2] if len(rows) > 2 and set(rows[1].replace("|", "").strip()) <= set("-: ") else rows[:1]
                body_rows = rows[len(header):]
                if estimate_tokens(b["text"]) <= max_t:
                    pieces = [b["text"]]
                else:
                    pieces, buf = [], []
                    for r in body_rows:
                        buf.append(r)
                        if estimate_tokens("\n".join(header + buf)) >= target:
                            pieces.append("\n".join(header + buf))
                            buf = []
                    if buf:
                        pieces.append("\n".join(header + buf))
                for piece in pieces:
                    drafts.append(_Draft(units=[_Unit(piece, pn, b["bbox"], key, estimate_tokens(piece))],
                                         section=section(), kind="table"))
                cur = _Draft(section=section())
                continue

            level = _heading_level(b, body, size_levels, toc_map)
            if level is not None:
                if cur.tokens >= min_t:
                    flush(with_overlap=False)
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, normalize_ws(b["text"])[:120]))
                if not cur.units:
                    cur.section = section()
                cur.units.append(_Unit(b["text"].strip(), pn, b["bbox"], key, estimate_tokens(b["text"])))
                continue

            for sent in split_sentences(b["text"]):
                pieces = [sent] if estimate_tokens(sent) <= max_t else hard_split(sent, target)
                for piece in pieces:
                    t = estimate_tokens(piece)
                    if cur.tokens + t > target and cur.tokens >= min_t:
                        flush(with_overlap=True)
                    if not cur.units:
                        cur.section = section()
                    cur.units.append(_Unit(piece, pn, b["bbox"], key, t))
    flush(with_overlap=False)

    # merge tiny trailing drafts into their predecessor when in the same section
    merged: list[_Draft] = []
    for d in drafts:
        if (merged and d.kind == "text" and merged[-1].kind == "text" and d.tokens < min_t
                and merged[-1].section == d.section and merged[-1].tokens + d.tokens <= max_t):
            merged[-1].units.extend(u for u in d.units if u not in merged[-1].units)
        else:
            merged.append(d)

    chunks = []
    for i, d in enumerate(merged):
        text_parts: list[str] = []
        last_key = None
        for u in d.units:
            if last_key is None:
                text_parts.append(u.text)
            elif u.block_key == last_key:
                text_parts[-1] += " " + u.text
            else:
                text_parts.append(u.text)
            last_key = u.block_key
        text = "\n".join(text_parts).strip()
        if not text:
            continue
        per_page: dict[int, list[float]] = {}
        rects: list[dict] = []
        seen_blocks = set()
        for u in d.units:
            bb = per_page.get(u.page)
            per_page[u.page] = list(u.bbox) if bb is None else [min(bb[0], u.bbox[0]), min(bb[1], u.bbox[1]),
                                                                  max(bb[2], u.bbox[2]), max(bb[3], u.bbox[3])]
            if u.block_key not in seen_blocks:
                seen_blocks.add(u.block_key)
                rects.append({"page": u.page, "bbox": u.bbox})
        sec = " > ".join(d.section)
        header = f"Document: {doc_title}" + (f"\nSection: {sec}" if sec else "")
        chunks.append({
            "chunk_index": len(chunks),
            "type": d.kind,
            "text": text,
            "embed_text": f"{header}\n\n{text}",
            "section_path": d.section,
            "pages": sorted(per_page),
            "bboxes": [{"page": pg, "bbox": [round(v, 2) for v in bb]} for pg, bb in sorted(per_page.items())],
            "rects": rects,
            "token_count": estimate_tokens(text),
        })
    return chunks
