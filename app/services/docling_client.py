"""Runs Docling in its own process and streams pages back.

A separate process keeps Docling's dependencies away from BGE-M3's, returns its memory after each
document, and lets a cancel kill it at once. If Docling is missing, crashes or stalls, the pages it
did not deliver keep their PyMuPDF extraction.
"""
import asyncio
import json
import logging
import os
import subprocess
import tempfile
import threading
from collections.abc import AsyncIterator
from pathlib import Path

from app.config import settings

log = logging.getLogger(__name__)
WORKER = Path(__file__).with_name("docling_worker.py")


def available() -> bool:
    return settings.EXTRACTION_ENGINE.lower() == "docling" and Path(settings.DOCLING_PYTHON).exists()


def to_blocks(page: dict, width: float, height: float) -> list[dict]:
    """Docling items → the block format used by the chunker, scaled to our page size."""
    kx = width / page["width"] if page["width"] else 1
    ky = height / page["height"] if page["height"] else 1
    out = []
    for b in page["blocks"]:
        x0, y0, x1, y1 = b["bbox"]
        out.append({**b, "bbox": [round(x0 * kx, 2), round(y0 * ky, 2), round(x1 * kx, 2), round(y1 * ky, 2)],
                    "font_size": 0, "bold": False, "n_lines": b["text"].count("\n") + 1})
    return out


async def extract(pdf_bytes: bytes, total: int) -> AsyncIterator[dict]:
    """Yield worker messages with a "page" until done. Raises on crash or timeout."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    with tempfile.TemporaryDirectory(prefix="askai_", ignore_cleanup_errors=True) as tmp:
        path = os.path.join(tmp, "input.pdf")
        await asyncio.to_thread(Path(path).write_bytes, pdf_bytes)
        # Popen + threads rather than asyncio subprocesses: those fail under `uvicorn --reload` on Windows
        proc = subprocess.Popen(
            [settings.DOCLING_PYTHON, "-I", str(WORKER), path, str(total), str(settings.DOCLING_BATCH_PAGES),
             settings.DOCLING_OCR_LANGS, str(settings.DOCLING_THREADS)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp,
            env={**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}},
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
        )
        tail: list[str] = []

        def put(item) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # loop closed during shutdown
                pass

        def read_out() -> None:
            for raw in proc.stdout:
                try:
                    put(json.loads(raw.decode("utf-8")))
                except ValueError:
                    continue
            put(None)

        def read_err() -> None:
            for raw in proc.stderr:
                tail.append(raw.decode("utf-8", "replace").rstrip())
                del tail[:-15]

        threads = [threading.Thread(target=t, daemon=True) for t in (read_out, read_err)]
        for t in threads:
            t.start()
        done = False
        try:
            while True:
                msg = await asyncio.wait_for(queue.get(), settings.DOCLING_TIMEOUT_S)
                if msg is None:
                    break
                if msg.get("done"):
                    done = True
                    break
                if msg.get("page_error"):
                    log.warning("docling page %s", msg["page_error"])
                elif msg.get("page"):
                    yield msg["page"]
        finally:
            if proc.poll() is None:
                proc.kill()
            await asyncio.shield(asyncio.to_thread(proc.wait))
        if not done:
            raise RuntimeError("Docling stopped early: " + " | ".join(tail[-4:])[:600])
