"""Page-wise extraction with PyMuPDF: layout blocks + bounding boxes, tables, embedded images,
page renders and scanned-page detection. All functions here are synchronous (run in a thread)."""
import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF

from app.config import settings

log = logging.getLogger(__name__)

SUPPORTED_EXT = {".pdf", ".xps", ".epub", ".mobi", ".fb2", ".cbz", ".txt", ".png", ".jpg", ".jpeg",
                 ".bmp", ".gif", ".tif", ".tiff", ".webp"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}


class UnsupportedDocument(Exception):
    pass


@dataclass
class ExtractedImage:
    xref: int
    bbox: list[float]
    data: bytes | None  # None when this xref was already stored for an earlier page
    ext: str
    width: int
    height: int


@dataclass
class PageExtract:
    page_number: int  # 1-based
    width: float
    height: float
    text: str
    blocks: list[dict] = field(default_factory=list)
    images: list[ExtractedImage] = field(default_factory=list)
    render_jpeg: bytes | None = None
    needs_ocr: bool = False
    ocr_engine: str | None = None
    complex: bool = False  # may hold tables or columns, which plain text extraction gets wrong


def open_document(data: bytes, filename: str) -> fitz.Document:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXT:
        raise UnsupportedDocument(f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXT))}")
    try:
        doc = fitz.open(stream=data, filetype=ext.lstrip("."))
    except Exception as e:  # noqa: BLE001
        raise UnsupportedDocument(f"Could not open document: {e}") from e
    if doc.needs_pass:
        raise UnsupportedDocument("Document is password protected")
    if ext in IMAGE_EXT or not doc.is_pdf:
        # normalise everything to PDF so page geometry / rendering behave identically
        pdf_bytes = doc.convert_to_pdf()
        doc.close()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return doc


def _join_lines(lines: list[str]) -> str:
    out = ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        if out.endswith("-") and ln[:1].islower():
            out = out[:-1] + ln  # de-hyphenate
        elif out:
            out += " " + ln
        else:
            out = ln
    return out


def _overlap_ratio(a: fitz.Rect, b: fitz.Rect) -> float:
    inter = a & b
    if inter.is_empty or a.is_empty:
        return 0.0
    return inter.get_area() / max(a.get_area(), 1e-6)


def _text_blocks(page: fitz.Page, textpage=None) -> list[dict]:
    flags = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES | fitz.TEXT_MEDIABOX_CLIP
    d = page.get_text("dict", sort=True, flags=flags, textpage=textpage)
    blocks = []
    for b in d.get("blocks", []):
        if b.get("type") != 0:
            continue
        lines, sizes, bold_chars, total_chars = [], [], 0, 0
        for line in b.get("lines", []):
            spans = line.get("spans", [])
            lt = "".join(s.get("text", "") for s in spans)
            lines.append(lt)
            for s in spans:
                n = len(s.get("text", "").strip())
                if not n:
                    continue
                total_chars += n
                sizes.append((s.get("size", 0), n))
                if s.get("flags", 0) & 16 or "bold" in s.get("font", "").lower():
                    bold_chars += n
        text = _join_lines(lines)
        if not text.strip():
            continue
        font_size = (sum(sz * n for sz, n in sizes) / max(1, sum(n for _, n in sizes))) if sizes else 0
        blocks.append({
            "type": "text",
            "text": text,
            "bbox": [round(v, 2) for v in b["bbox"]],
            "font_size": round(font_size, 2),
            "bold": total_chars > 0 and bold_chars / total_chars > 0.6,
            "n_lines": len(lines),
        })
    return blocks


try:
    import pymupdf.table as _pt

    _TABLE_ARGS = {"use_layout": False} if "use_layout" in inspect.signature(_pt.find_tables).parameters else {}
except Exception:  # noqa: BLE001 - other versions have no such option
    _TABLE_ARGS = {}


def _is_complex(page: fitz.Page) -> bool:
    """Cheap look at lines and gaps: could this page hold a table or columns?"""
    lines = 0
    for g in page.get_drawings():
        for it in g["items"]:
            if it[0] == "l":
                lines += abs(it[1].y - it[2].y) < 1 or abs(it[1].x - it[2].x) < 1
            elif it[0] == "re":
                lines += 1 if min(it[1].width, it[1].height) < 3 else 2
            if lines >= 6:
                return True
    rows: dict[int, list] = {}
    for w in page.get_text("words"):
        rows.setdefault(round((w[1] + w[3]) / 8), []).append(w)
    gap = page.rect.width * 0.035
    wide = 0
    for r in rows.values():
        r.sort()
        wide += any(b[0] - a[2] > gap for a, b in zip(r, r[1:]))
    return wide >= 4 and wide >= len(rows) * 0.25


def _tables(page: fitz.Page) -> list[dict]:
    if not settings.EXTRACT_TABLES:
        return []
    try:
        # PyMuPDF 1.26+ would first run a layout model here, at about 2 s per page; Docling does that job better
        found = page.find_tables(**_TABLE_ARGS)
    except Exception as e:  # noqa: BLE001
        log.debug("table detection failed p%s: %s", page.number + 1, e)
        return []
    out = []
    for t in found.tables:
        try:
            md = t.to_markdown().strip()
        except Exception:  # noqa: BLE001
            continue
        if md and t.row_count >= 2 and t.col_count >= 2:
            out.append({"type": "table", "text": md, "bbox": [round(v, 2) for v in t.bbox],
                        "font_size": 0, "bold": False, "n_lines": t.row_count})
    return out


def _images(doc: fitz.Document, page: fitz.Page, seen_xrefs: set[int]) -> list[ExtractedImage]:
    out: list[ExtractedImage] = []
    for img in page.get_images(full=True)[:30]:
        xref = img[0]
        try:
            rects = page.get_image_rects(xref)
        except Exception:  # noqa: BLE001
            rects = []
        if not rects:
            continue
        rect = rects[0]
        if rect.width < 20 or rect.height < 20:
            continue
        if xref in seen_xrefs:
            out.append(ExtractedImage(xref, [round(v, 2) for v in rect], None, "", 0, 0))
            continue
        try:
            info = doc.extract_image(xref)
            w, h = info.get("width", 0), info.get("height", 0)
            if w < settings.MIN_IMAGE_PX or h < settings.MIN_IMAGE_PX:
                continue
            data, ext = info["image"], info.get("ext", "png").lower()
            if ext not in ("png", "jpeg", "jpg"):
                pix = fitz.Pixmap(doc, xref)
                if pix.n - pix.alpha >= 4:
                    pix = fitz.Pixmap(fitz.csRGB, pix)
                data, ext = pix.tobytes("png"), "png"
        except Exception as e:  # noqa: BLE001
            log.debug("image extract failed xref %s: %s", xref, e)
            continue
        seen_xrefs.add(xref)
        out.append(ExtractedImage(xref, [round(v, 2) for v in rect], data, "jpeg" if ext == "jpg" else ext, w, h))
    return out


def _try_tesseract(page: fitz.Page):
    try:
        return page.get_textpage_ocr(dpi=200, full=True)
    except Exception:  # tesseract not installed
        return None


def extract_page(doc: fitz.Document, index: int, seen_xrefs: set[int]) -> PageExtract:
    page = doc[index]
    rect = page.rect
    is_complex = _is_complex(page)
    tables = _tables(page) if is_complex else []
    blocks = _text_blocks(page)
    if tables:
        trects = [fitz.Rect(t["bbox"]) for t in tables]
        blocks = [b for b in blocks if all(_overlap_ratio(fitz.Rect(b["bbox"]), tr) < 0.6 for tr in trects)]
        blocks = sorted(blocks + tables, key=lambda b: (round(b["bbox"][1] / 5), b["bbox"][0]))

    images = _images(doc, page, seen_xrefs)
    text = "\n\n".join(b["text"] for b in blocks)

    needs_ocr, engine = False, None
    if len(text.strip()) < 25 and (images or len(page.get_drawings()) > 30):
        tp = _try_tesseract(page)
        if tp is not None:
            ocr_blocks = _text_blocks(page, textpage=tp)
            if sum(len(b["text"]) for b in ocr_blocks) > 25:
                blocks, engine = ocr_blocks, "tesseract"
                text = "\n\n".join(b["text"] for b in blocks)
        needs_ocr = engine is None

    pix = page.get_pixmap(dpi=settings.PAGE_RENDER_DPI, alpha=False)
    render = pix.tobytes("jpg", jpg_quality=settings.PAGE_RENDER_JPEG_QUALITY)

    return PageExtract(
        page_number=index + 1,
        width=round(rect.width, 2),
        height=round(rect.height, 2),
        text=text,
        blocks=blocks,
        images=images,
        render_jpeg=render,
        needs_ocr=needs_ocr,
        ocr_engine=engine,
        complex=is_complex or needs_ocr or engine is not None,
    )


def doc_metadata(doc: fitz.Document) -> dict:
    meta = {k: v for k, v in (doc.metadata or {}).items() if v}
    try:
        meta["toc"] = [{"level": lvl, "title": t, "page": p} for lvl, t, p in doc.get_toc(simple=True)[:500]]
    except Exception:  # noqa: BLE001
        pass
    return meta
