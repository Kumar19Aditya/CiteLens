"""Runs inside .venv-docling, never imported by the server: reads the text in pictures with RapidOCR.

    python ocr_worker.py <picture> [<picture> ...]

Writes one JSON line per picture, in order: [[text, score, x0, y0, x1, y1], ...].
"""
import json
import logging
import os
import sys

logging.disable(logging.INFO)
OUT = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)  # libraries print to stdout; keep it for our messages only


def main() -> None:
    from rapidocr import RapidOCR

    read = RapidOCR()
    for path in sys.argv[1:]:
        rows = []
        try:
            r = read(path)
            for text, score, box in zip(r.txts or [], r.scores or [], r.boxes if r.boxes is not None else []):
                xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
                rows.append([text, round(float(score), 3), min(xs), min(ys), max(xs), max(ys)])
        except Exception as e:  # noqa: BLE001 - one bad picture must not end the rest
            print(f"{path}: {e}", file=sys.stderr)
        OUT.write(json.dumps(rows, ensure_ascii=False) + "\n")
        OUT.flush()


if __name__ == "__main__":
    main()
