"""All text that appears on screen in a video: signs, slides, lists, captions.

Read on this machine with RapidOCR (it comes with Docling), so it costs nothing, has no limit and copies names
exactly. The vision model in visuals.py describes pictures; this finds the words in them.
"""
import asyncio
import difflib
import json
import logging
import re
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

import numpy as np

from app.config import settings
from app.services import media
from app.utils.text import estimate_tokens

log = logging.getLogger(__name__)
WORKER = Path(__file__).with_name("ocr_worker.py")
CHUNK_TOKENS = 260


def available() -> bool:
    return settings.READ_SCREEN_TEXT and Path(settings.DOCLING_PYTHON).exists()


def _moments(path: Path, duration: float) -> list[float]:
    """Seconds at which the picture has changed enough to be worth reading."""
    step = max(1.0, duration / 3600)
    w, h = 160, 90
    p = subprocess.run([media.ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(path), "-an", "-map", "0:v:0", "-vf",
                        f"fps=1/{step},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    n = len(p.stdout) // (w * h)
    frames = np.frombuffer(p.stdout[: n * w * h], np.uint8).reshape(n, h, w).astype(np.int16)
    times, last = [], None
    for i, f in enumerate(frames):
        # a new line of text changes a small area a lot, so look at blocks and not at the whole picture
        if last is None or np.abs(f - last).reshape(h // 10, 10, w // 10, 10).mean(axis=(1, 3)).max() > 14:
            times.append(min(i * step + step / 2, max(0.0, duration - 0.1)))
            last = f
    if len(times) > settings.MAX_SCREEN_READS:  # a moving camera changes all the time: spread the reads evenly
        times = [times[i * len(times) // settings.MAX_SCREEN_READS] for i in range(settings.MAX_SCREEN_READS)]
    return times


def join_lines(rows: list[list]) -> list[tuple[str, float]]:
    """Texts in one picture, with names that are broken over several lines put together."""
    boxes = [{"t": r[0].strip(), "s": r[1], "x0": r[2], "y0": r[3], "x1": r[4], "y1": r[5]} for r in rows if r[0].strip()]
    boxes.sort(key=lambda b: (b["y0"], b["x0"]))
    out: list[dict] = []
    for b in boxes:
        h = b["y1"] - b["y0"]
        for a in reversed(out):
            ah = a["y1"] - a["last"]
            gap = b["y0"] - a["y1"]
            overlap = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
            numbered = ENTRY.match(b["t"])  # starts an entry of its own
            centred = abs((a["x0"] + a["x1"]) - (b["x0"] + b["x1"])) / 2 < 0.18 * max(a["x1"] - a["x0"], b["x1"] - b["x0"])
            if not numbered and -0.5 * h < gap < 0.35 * h and 0.7 < ah / max(h, 1) < 1.45 and overlap > 0.6 * min(a["x1"] - a["x0"], b["x1"] - b["x0"]) \
                    and (centred or abs(a["x0"] - b["x0"]) < h or b["x0"] - a["x0"] < 3 * h and re.match(r"^\W*\d", a["t"])):
                a.update(t=f"{a['t']} {b['t']}", s=min(a["s"], b["s"]), x0=min(a["x0"], b["x0"]), x1=max(a["x1"], b["x1"]), last=b["y0"], y1=b["y1"])
                break
        else:
            out.append({**b, "last": b["y0"]})
    return [(ENTRY.sub("", a["t"]).strip(), a["s"]) for a in out]


# the number of an entry in a list, "061. Name" or "162 Name". Digits are often misread ("0s5."), so one is enough
ENTRY = re.compile(r"^\W*(?:(?=\w{0,2}\d)\w{2,3}\s*[.,)]\s*|\d{3}\s*(?=[A-Za-z])|\d{1,2}\.\s*(?=[A-Za-z]))(?=\S)")


def _key(text: str) -> str:
    """What makes a text the same text: letters and digits, without its number in a list."""
    return "".join(c for c in ENTRY.sub("", text).lower() if c.isalnum())


def collect(reads: list[tuple[float, list[list]]], duration: float) -> list[dict]:
    """Every different text once, with the time it is first and last seen, in order of appearance."""
    found: list[dict] = []
    for t, rows in reads:
        for text, score in join_lines(rows):
            k = _key(text)
            if len(k) < 3 or score < 0.6 or not any(c.isalpha() for c in k):
                continue
            same = next((f for f in found if f["key"] == k or (len(k) > 5 and abs(len(f["key"]) - len(k)) <= max(2, len(k) // 6)
                         and difflib.SequenceMatcher(None, f["key"], k).ratio() >= 0.83 and re.findall(r"\d+", f["key"]) == re.findall(r"\d+", k))), None)
            if not same:
                found.append({"key": k, "text": text, "score": score, "start": t, "end": t, "seen": 1})
                continue
            same["seen"] += 1
            same["end"] = t
            if score > same["score"]:  # keep the clearest reading
                same.update(text=text, key=k, score=score)
    # something read once and badly is a blurred sign, not information
    kept = [f for f in found if f["score"] >= 0.88 or (f["seen"] > 1 and f["score"] >= 0.75)]
    # entries that ran together while a list was fading in: the same names are there one by one as well
    kept = [f for f in kept if sum(o is not f and len(o["key"]) > 4 and o["key"] in f["key"] for o in kept) < 2]
    return [{"text": f["text"], "start": round(f["start"], 2), "end": round(min(duration, f["end"] + 1), 2)} for f in kept]


async def read_video(path: Path, duration: float, tmp: Path, progress: Callable[[int, int], Awaitable[None]]) -> list[dict]:
    times = await asyncio.to_thread(_moments, path, duration)
    reads: list[tuple[float, list[list]]] = []
    for i in range(0, len(times), 24):  # in parts, so progress moves and the reader's memory is given back
        files = []
        for j, t in enumerate(times[i : i + 24]):
            out = tmp / f"read_{j}.png"
            try:
                await media.run_ffmpeg("-ss", f"{t:.2f}", "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-vf", "scale='min(1600,iw)':-2", str(out))
                files.append((t, out))
            except media.MediaError:
                continue
        proc = subprocess.Popen([settings.DOCLING_PYTHON, "-I", str(WORKER), *(str(f) for _, f in files)], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        try:
            raw, _ = await asyncio.to_thread(proc.communicate)
        finally:
            if proc.poll() is None:
                proc.kill()
        lines = raw.decode("utf-8", "replace").splitlines()
        if files and len(lines) < len(files):
            raise RuntimeError(f"the text reader stopped early ({len(lines)} of {len(files)})")
        reads += [(t, json.loads(line)) for (t, _), line in zip(files, lines)]
        await progress(min(len(times), i + 24), len(times))
    return collect(reads, duration)


def build_chunks(lines: list[dict], doc: dict, title: str, first: int) -> list[dict]:
    """Searchable passages of on-screen text; lines that appear together stay together."""
    screens: list[dict] = []
    for x in lines:
        if screens and x["start"] - screens[-1]["start"] < 0.6:
            screens[-1]["items"].append(x["text"])
            screens[-1]["end"] = max(screens[-1]["end"], x["end"])
        else:
            screens.append({"start": x["start"], "end": x["end"], "items": [x["text"]]})
    parts: list[dict] = []
    for s in screens:
        cur: list[str] = []
        for item in s["items"]:
            if cur and estimate_tokens("; ".join([*cur, item])) > CHUNK_TOKENS:
                parts.append({**s, "items": cur})
                cur = []
            cur.append(item)
        parts.append({**s, "items": cur})
    packs: list[list[dict]] = []  # several screens in one passage, each still with its own time
    size = 0
    for p in parts:
        p["text"] = "(text on screen) " + "; ".join(p["items"])
        t = estimate_tokens(p["text"])
        if not packs or size + t > CHUNK_TOKENS:
            packs.append([])
            size = 0
        packs[-1].append(p)
        size += t
    chunks = []
    for i, pack in enumerate(packs):
        text = "\n".join(p["text"] for p in pack)
        names = "; ".join(x for p in pack for x in p["items"])
        chunks.append({"chunk_index": first + 2 * i, "type": "screen_text", "text": text, "embed_text": f"Video: {title}\nText on screen: {names}",
                       "section_path": [], "pages": sorted({media.page_at(doc, p["start"]) for p in pack}), "bboxes": [], "rects": [],
                       "segments": [{"start": p["start"], "end": p["end"], "text": p["text"]} for p in pack], "token_count": estimate_tokens(text)})
    return chunks
