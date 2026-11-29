"""Build step: fetch Docling's models and prove that extraction, OCR and embeddings work."""
import asyncio
import os
import sys

os.environ.update(MONGODB_URI="mongodb://unused", QDRANT_URL="http://unused", EMBEDDING_MODEL="/models/bge-m3",
                  DOCLING_PYTHON=sys.executable, DOCLING_THREADS="4")
sys.path.insert(0, "/srv")
import fitz  # noqa: E402

from app.services import docling_client  # noqa: E402
from app.services.embeddings import embedder  # noqa: E402

TEXT = "The turbine hall was inspected on 14 March 2024 by the engineering team."
src = fitz.open()
src.new_page().insert_textbox(fitz.Rect(60, 80, 540, 300), TEXT, fontsize=13)
doc = fitz.open()
page = doc.new_page()
for r, row in enumerate([("Site", "2022", "2023"), ("Alder", "120", "134"), ("Brook", "98", "101")]):
    for k, v in enumerate(row):
        box = fitz.Rect(60 + k * 120, 100 + r * 26, 180 + k * 120, 126 + r * 26)
        page.draw_rect(box)
        page.insert_textbox(box + (6, 6, 0, 0), v, fontsize=11)
scan = doc.new_page()
scan.insert_image(scan.rect, pixmap=src[0].get_pixmap(dpi=150))


async def main() -> None:
    pages = [p async for p in docling_client.extract(doc.tobytes(), 2)]
    text = [" ".join(b["text"] for b in p["blocks"]) for p in pages]
    assert "Brook" in text[0], text
    assert "14 March 2024" in text[1], text


asyncio.run(main())
a, b, c = embedder.encode(["Revenue grew 12 percent in 2023.", "राजस्व 2023 में 12 प्रतिशत बढ़ा।", "The cat sat."])
dot = lambda x, y: sum(i * j for i, j in zip(x.dense, y.dense))  # noqa: E731
assert embedder.has_sparse and a.sparse_indices, "sparse head missing"
assert dot(a, b) > 0.8 > 0.5 > dot(a, c), (dot(a, b), dot(a, c))
print("warm-up ok", round(dot(a, b), 3), round(dot(a, c), 3))
