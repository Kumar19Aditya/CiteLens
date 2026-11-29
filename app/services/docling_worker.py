"""Runs inside .venv-docling, never imported by the server.

    python docling_worker.py <file.pdf> <total pages> <batch size> <ocr languages> <threads>

Writes one JSON object per line to stdout: {"ready": true}, then {"page": {...}} for every page
(or {"page_error": {...}}), then {"done": true}. Bounding boxes are top-left origin, in points.
"""
import json
import math
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# libraries print to stdout; keep it for our messages only
OUT = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)


def emit(obj) -> None:
    OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    OUT.flush()


def pct(v):
    try:
        v = float(v)
        return None if math.isnan(v) else round(v * 100)
    except (TypeError, ValueError):
        return None


def build_converter(langs: list[str], threads: int):
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = True
    # the line-direction classifier flips some upright lines and garbles them; rotated pages are
    # still handled by detect_orientation
    extra = {"lang": langs} if langs else {}
    opts.ocr_options = RapidOcrOptions(use_cls=False, detect_orientation=True, **extra)
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.generate_page_images = False
    opts.generate_picture_images = False
    opts.accelerator_options = AcceleratorOptions(num_threads=threads, device="cpu")
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)},
    )


def pages_of(result) -> dict[int, dict]:
    from docling_core.types.doc import ContentLayer, TableItem

    doc = result.document
    conf = getattr(result, "confidence", None)
    pages: dict[int, dict] = {}
    for no, p in doc.pages.items():
        pages[no] = {"page_number": no, "width": p.size.width, "height": p.size.height, "blocks": [],
                     "ocr_confidence": None, "layout_confidence": None, "parse_confidence": None}
        c = conf.pages.get(no) if conf else None
        if c:
            pages[no].update(ocr_confidence=pct(c.ocr_score), layout_confidence=pct(c.layout_score),
                             parse_confidence=pct(c.parse_score))
    for item, _level in doc.iterate_items(
            with_groups=False, traverse_pictures=True,
            included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}):
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        label = str(getattr(item.label, "value", item.label))
        if isinstance(item, TableItem):
            text = item.export_to_markdown(doc).strip()
        else:
            text = (getattr(item, "text", "") or "").strip()
            marker = getattr(item, "marker", None)
            if label == "list_item" and text and marker and marker not in text[:6]:
                text = f"{marker} {text}"
        if not text:
            continue
        for k, pv in enumerate(prov):  # an item can continue on the next page
            page = pages.get(pv.page_no)
            if not page:
                continue
            part = text
            span = getattr(pv, "charspan", None)
            if len(prov) > 1 and not isinstance(item, TableItem):
                part = text[span[0]:span[1]].strip() if span and span[1] > span[0] else (text if k == 0 else "")
            elif k:
                part = ""
            if not part:
                continue
            b = pv.bbox.to_top_left_origin(page_height=page["height"])
            page["blocks"].append({
                "type": "table" if isinstance(item, TableItem) else "text", "label": label,
                "level": int(getattr(item, "level", 1) or 1) if label == "section_header" else 1,
                "text": part, "bbox": [round(v, 2) for v in (b.l, b.t, b.r, b.b)],
            })
    return pages


def main() -> None:
    path, total, size = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    langs = [x for x in sys.argv[4].split(",") if x]
    conv = build_converter(langs, int(sys.argv[5]))
    emit({"ready": True})
    for a in range(1, total + 1, size):
        b = min(total, a + size - 1)
        try:
            got = pages_of(conv.convert(path, page_range=(a, b), raises_on_error=True))
        except Exception as e:  # noqa: BLE001 - retry one by one so a bad page only costs itself
            print(f"pages {a}-{b} failed: {e}", file=sys.stderr)
            got = {}
            for n in range(a, b + 1):
                try:
                    got.update(pages_of(conv.convert(path, page_range=(n, n), raises_on_error=True)))
                except Exception as e2:  # noqa: BLE001
                    emit({"page_error": {"page_number": n, "error": str(e2)[:300]}})
        for n in range(a, b + 1):
            if n in got:
                emit({"page": got[n]})
    emit({"done": True})


if __name__ == "__main__":
    main()
