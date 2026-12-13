"""What a video shows: find its distinct pictures (slides, diagrams, screens), describe them with the vision
model and make them searchable next to the speech.

Runs in the background after the video is ready, because describing pictures is slow on a small Groq
allowance. Progress is kept on the document as `visuals: {state, done, total, found}`, and every finished
picture is saved, so a pause or a restart continues where it stopped.
"""
import asyncio
import base64
import logging
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from app.config import settings
from app.db import qdrant
from app.db.mongo import C, col
from app.db.storage import get_bytes, get_storage, save_to
from app.services import llm, media, screen_text
from app.utils.text import new_id, normalize_ws, now, parse_json

log = logging.getLogger(__name__)
_tasks: dict[str, asyncio.Task] = {}
_reading = asyncio.Semaphore(1)  # reading text is heavy on the processor
_turn = asyncio.Semaphore(1)  # one video at a time: they all share the same Groq allowance

SAME = 4.0  # mean grey-level difference (0-255) below which two pictures count as the same
PER_CALL = 2
PACE_S = 35.0  # between calls, which leaves room in the per-minute limit for questions about pictures
QUIET_S = 45.0  # no background calls this long after the user asked something
_last_question = float("-inf")
FIRST_CHUNK = 100_000  # chunk numbers of pictures: far from the transcript's and not consecutive, so they are never merged

DESCRIBE = """These are {n} pictures from the video "{title}", numbered 1 to {n}. For each one report what it SHOWS, so that someone can find it by searching.
- "text": all readable text in it, exactly as written, in reading order. "" if there is none. Never guess unreadable words.
- "description": 1 to 3 factual sentences about the images, diagrams, charts, tables, people or app screens: what they depict, their parts and labels, and how they relate. Say what a diagram is about. Don't mention the presenter's looks, watermarks or the video player.
- "useful": false if it is only a person talking, a blank or a blurred picture.
Reply JSON: {{"pictures": [{{"n": int, "text": str, "description": str, "useful": bool}}]}}"""


def user_is_asking() -> None:
    """Questions come first: background work pauses for a moment."""
    global _last_question
    _last_question = time.monotonic()


async def _wait_for_quiet() -> None:
    while (left := _last_question + QUIET_S - time.monotonic()) > 0:
        await asyncio.sleep(left)


# ── finding the pictures ──────────────────────────────────────
def _scan(path: Path) -> tuple[np.ndarray, list[float]]:
    """Small grey copies of the video's key frames, and their times. Reads only key frames, so an hour takes seconds."""
    p = subprocess.run([media.ffmpeg_path(), "-hide_banner", "-nostdin", "-skip_frame", "nokey", "-i", str(path), "-an", "-sn",
                        "-map", "0:v:0", "-vf", "scale=96:54,showinfo", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                       capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    times = [float(x) for x in re.findall(r"pts_time:([\d.]+)", p.stderr.decode("utf-8", "replace"))]
    frames = np.frombuffer(p.stdout, np.uint8)
    n = min(len(times), len(frames) // (54 * 96))
    return frames[: n * 54 * 96].reshape(n, 54, 96).astype(np.int16), times[:n]


def distinct(frames: np.ndarray, times: list[float], duration: float, most: int) -> tuple[list[dict], int]:
    """Stretches of the video with a steady picture: [{"start", "end", "at"}], and how many there were before the limit."""
    shots: list[dict] = []
    for i, t in enumerate(times):
        if shots and np.abs(frames[i] - frames[shots[-1]["first"]]).mean() <= SAME:
            shots[-1]["last"] = i  # the last view is the fullest one when points appear one by one
        else:
            shots.append({"first": i, "last": i, "start": t})
    for a, b in zip(shots, shots[1:]):
        a["end"] = b["start"]
    if shots:
        shots[0]["start"] = 0.0
        shots[-1]["end"] = duration
    kept: list[dict] = []
    for s in shots:  # a slide that comes back is described once, where it first appears
        if frames[s["last"]].std() > 6 and not any(np.abs(frames[s["last"]] - frames[k["last"]]).mean() <= SAME for k in kept):
            kept.append(s)
    total = len(kept)
    if total > most:  # spread over the whole video, longest on screen first within each part
        parts: dict[int, dict] = {}
        for s in kept:
            n = min(most - 1, int(s["start"] / duration * most))
            if n not in parts or s["end"] - s["start"] > parts[n]["end"] - parts[n]["start"]:
                parts[n] = s
        chosen = list(parts.values())
        rest = sorted((s for s in kept if s not in chosen), key=lambda s: s["end"] - s["start"], reverse=True)
        kept = sorted(chosen + rest[: most - len(chosen)], key=lambda s: s["start"])
    return [{"start": round(s["start"], 2), "end": round(s["end"], 2), "at": round(times[s["last"]], 2)} for s in kept], total


# ── describing and indexing ───────────────────────────────────
async def _find(doc: dict) -> None:
    """Save every distinct picture. They are described later, a few at a time."""
    with tempfile.TemporaryDirectory(prefix="askai_", ignore_cleanup_errors=True) as d:
        path = Path(d) / "video.bin"
        await save_to(doc["media_ref"], path)
        frames, times = await asyncio.to_thread(_scan, path)
        shots, found = await asyncio.to_thread(distinct, frames, times, doc["duration"], settings.MAX_VIDEO_PICTURES)
        await col(C.IMAGES).delete_many({"doc_id": doc["_id"], "kind": "frame"})
        for s in shots:
            picture = await media.frame(path, s["at"], Path(d) / "frame.jpg")
            if picture:
                ref = await get_storage().put(picture, f"frame_{s['at']:.0f}.jpg", "image/jpeg", doc["_id"], "frame")
                await col(C.IMAGES).insert_one({
                    "_id": new_id(), "doc_id": doc["_id"], "kind": "frame", "page_number": media.page_at(doc, s["start"]), "time": s["start"],
                    "time_end": s["end"], "mime": "image/jpeg", "storage_ref": ref, "described": False, "created_at": now()})
    n = await col(C.IMAGES).count_documents({"doc_id": doc["_id"], "kind": "frame"})
    await _state(doc["_id"], state="describing", done=0, total=n, found=found)


async def _state(doc_id: str, **kw) -> None:
    await col(C.DOCUMENTS).update_one({"_id": doc_id}, {"$set": {f"visuals.{k}": v for k, v in kw.items()}})


async def _describe(doc: dict, batch: list[dict]) -> None:
    from app.services.ingestion import index_chunks  # it starts this module's work

    title = Path(doc["filename"]).stem
    pictures = [("image/jpeg", base64.b64encode(await get_bytes(f["storage_ref"])).decode()) for f in batch]
    res = await llm.vision(DESCRIBE.format(n=len(batch), title=title), pictures, max_tokens=700 * len(batch))
    try:
        data = parse_json(res.text)
    except ValueError:
        data = {}
    rows = {r.get("n"): r for r in (data.get("pictures") if isinstance(data, dict) else None) or [] if isinstance(r, dict)}
    if not rows and len(batch) > 1:  # an unreadable reply: try them one by one
        for f in batch:
            await _describe(doc, [f])
        return
    chunks = []
    for i, f in enumerate(batch, 1):
        r = rows.get(i) or {}
        text, about = normalize_ws(str(r.get("text") or ""))[:1500], normalize_ws(str(r.get("description") or ""))[:900]
        useful = bool(r.get("useful", True)) and bool(text or about)
        f.update(text=text, description=about, useful=useful)
        if useful:
            shown = " ".join(x for x in (about, f"Text on screen: {text}" if text else "") if x)
            chunks.append({"chunk_index": FIRST_CHUNK + 2 * int(f["time"]), "type": "visual", "text": f"(on screen) {shown}",
                           "embed_text": f"Video: {title}\nShown on screen: {shown}", "section_path": [], "pages": [f["page_number"]],
                           "bboxes": [], "rects": [], "segments": [{"start": f["time"], "end": f["time_end"], "text": f"(on screen) {shown}"}],
                           "image_id": f["_id"], "token_count": media.estimate_tokens(shown)})
    if chunks:
        await index_chunks(doc["_id"], chunks, linked=False, report=False)
    for f in batch:  # last, so a picture only counts as described once it can be found
        await col(C.IMAGES).update_one({"_id": f["_id"]}, {"$set": {"described": True, **{k: f[k] for k in ("text", "description", "useful")}}})


async def _read_text(doc_id: str) -> None:
    from app.services.ingestion import index_chunks

    doc = await col(C.DOCUMENTS).find_one({"_id": doc_id, "status": "ready", "kind": "video"})
    if not doc or not doc.get("media_ref") or (doc.get("screen_text") or {}).get("state") == "done":
        return

    async def state(**kw) -> None:
        await col(C.DOCUMENTS).update_one({"_id": doc_id}, {"$set": {f"screen_text.{k}": v for k, v in kw.items()}})

    try:
        lines = (doc.get("screen_text") or {}).get("lines")  # already read: only the index has to be made again
        if lines is None:
            await state(state="reading", done=0, total=0)
            with tempfile.TemporaryDirectory(prefix="askai_", ignore_cleanup_errors=True) as d:
                path = Path(d) / "video.bin"
                await save_to(doc["media_ref"], path)
                lines = await screen_text.read_video(path, doc["duration"], Path(d), lambda a, b: state(done=a, total=b))
        old = [c["_id"] async for c in col(C.CHUNKS).find({"doc_id": doc_id, "type": "screen_text"}, {"_id": 1})]
        if old:  # left over from a run that was interrupted
            await qdrant.delete_points(old)
            await col(C.CHUNKS).delete_many({"_id": {"$in": old}})
        await index_chunks(doc_id, screen_text.build_chunks(lines, doc, Path(doc["filename"]).stem, 2 * FIRST_CHUNK), linked=False, report=False)
        await state(state="done", lines=lines)
        log.info("Video %s: %d texts read on screen", doc_id, len(lines))
    except Exception:  # noqa: BLE001 - speech and descriptions still work
        log.exception("reading on-screen text of %s failed", doc_id)
        await state(state="failed")


async def _run(doc_id: str) -> None:
    if screen_text.available():
        async with _reading:
            await _read_text(doc_id)
    if settings.DESCRIBE_VIDEO and settings.GROQ_API_KEY:
        async with _turn:
            await _look(doc_id)


async def _look(doc_id: str) -> None:
    waits = 0
    while True:
        doc = await col(C.DOCUMENTS).find_one({"_id": doc_id, "status": "ready", "kind": "video"})
        if not doc or not doc.get("media_ref"):
            return
        try:
            if (doc.get("visuals") or {}).get("state") in (None, "finding"):
                await _state(doc_id, state="finding", done=0, total=0)
                await _find(doc)
            frames = await col(C.IMAGES).find({"doc_id": doc_id, "kind": "frame"}).sort("time", 1).to_list(None)
            todo = [f for f in frames if not f["described"]]
            for i in range(0, len(todo), PER_CALL):
                await _state(doc_id, state="describing", done=len(frames) - len(todo) + i)
                if i:
                    await asyncio.sleep(PACE_S)
                await _wait_for_quiet()
                await _describe(doc, todo[i : i + PER_CALL])
            await _state(doc_id, state="done", done=len(frames), total=len(frames))
            log.info("Video %s: %d pictures described", doc_id, len(frames))
            return
        except llm.LLMUnavailable as e:  # usually the daily allowance; carry on when there is some again
            waits += 1
            if waits > 48:
                await _state(doc_id, state="paused")
                return
            log.info("Describing pictures of %s pauses: %s", doc_id, str(e)[:160])
            await _state(doc_id, state="waiting")
            await asyncio.sleep(900)
        except Exception:  # noqa: BLE001 - the video stays usable through its speech
            log.exception("describing pictures of %s failed", doc_id)
            await _state(doc_id, state="failed")
            return


def start(doc_id: str) -> None:
    if doc_id not in _tasks:
        task = asyncio.create_task(_run(doc_id))
        _tasks[doc_id] = task
        task.add_done_callback(lambda _t: _tasks.pop(doc_id, None))


async def cancel(doc_id: str) -> None:
    task = _tasks.get(doc_id)
    if task:
        task.cancel()
        await asyncio.wait({task}, timeout=30)


async def stop_all() -> None:
    for doc_id in list(_tasks):
        await cancel(doc_id)


async def resume() -> None:
    """Continue after a restart, and look at videos that were added before this existed."""
    async for d in col(C.DOCUMENTS).find({"kind": "video", "status": "ready", "$or": [
            {"visuals.state": {"$nin": ["done", "failed"]}}, {"screen_text.state": {"$nin": ["done", "failed"]}}]}, {"_id": 1}).sort("duration", 1):
        start(d["_id"])


def unfinished(doc: dict) -> str | None:
    """What the app has not looked at yet in a video, in words for the user."""
    if doc.get("kind") != "video":
        return None
    text, seen = doc.get("screen_text") or {}, doc.get("visuals") or {}
    if screen_text.available() and text.get("state") not in ("done", "failed"):
        return f"The text shown in “{doc['filename']}” is still being read, so something may be missing. Ask again in a few minutes."
    if settings.DESCRIBE_VIDEO and seen.get("state") not in ("done", "failed"):
        return (f"Only {seen.get('done', 0)} of {seen.get('total') or '?'} pictures in “{doc['filename']}” have been looked at so far, so something shown may be missing. "
                "You can ask about an exact time, such as “what is shown at 0:53?”.")
    return None


def text_at(doc: dict, t: float) -> list[str]:
    return [x["text"] for x in (doc.get("screen_text") or {}).get("lines") or [] if x["start"] - 1 <= t <= x["end"] + 1]


# ── one moment ────────────────────────────────────────────────
async def picture_at(doc: dict, t: float) -> bytes | None:
    """What is on screen at a time, taken from the video itself."""
    with tempfile.TemporaryDirectory(prefix="askai_", ignore_cleanup_errors=True) as d:
        path = Path(d) / "video.bin"
        await save_to(doc["media_ref"], path)
        return await media.frame(path, min(max(0.0, t), max(0.0, doc["duration"] - 0.5)), Path(d) / "frame.jpg")
