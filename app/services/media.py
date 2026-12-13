"""Audio and video: transcribe the speech with timestamps, so answers can point at a moment.

ffmpeg reads the file; Groq's Whisper turns the sound into timed segments. The transcript is cut into
"pages" of about two minutes, so everything built for documents (search, summaries, translation) works
on recordings too. What a video shows is handled in visuals.py.
"""
import asyncio
import difflib
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from app.config import settings
from app.utils.text import estimate_tokens

log = logging.getLogger(__name__)

VIDEO_EXT = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".wmv", ".mpg", ".mpeg", ".3gp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".wma", ".amr"}
MEDIA_EXT = VIDEO_EXT | AUDIO_EXT

WINDOW_S = 600.0  # audio sent per transcription request
EDGE_S = 5.0  # neighbouring windows share this much, so no word is cut in half
PAGE_S = 120.0
CHUNK_TOKENS = 130  # about 45 seconds of speech: small enough to point at a moment
_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm", ".mp3": "audio/mpeg",
          ".wav": "audio/wav", ".m4a": "audio/mp4", ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg", ".flac": "audio/flac"}


class MediaError(Exception):
    """Has a message that can be shown to the user."""


@dataclass
class Info:
    duration: float
    video: bool
    web_type: str | None  # content type when browsers can play the file as it is
    copy_video: bool = False  # the picture only needs a new container, not re-encoding


def is_media(filename: str | None) -> bool:
    return Path(filename or "").suffix.lower() in MEDIA_EXT


def clock(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _sound(word: str) -> str:
    """Rough sound of a name: its consonants, with letters that sound alike made equal."""
    w = re.sub(r"[^a-z]", "", word.lower())
    for a, b in (("ph", "f"), ("ck", "k"), ("th", "t"), ("qu", "kw"), ("q", "k")):
        w = w.replace(a, b)
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k")
    w = re.sub(r"^x", "s", w).replace("x", "ks").replace("z", "s")
    first = "a" if w[:1] in "aeiouy" else ""
    return first + re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiouyhw]", "", w))


def sound_alikes(question: str, spoken: str, known: str) -> list[tuple[str, str]]:
    """(name in the question, how the transcript spells it) for names that sound the same.
    Strict on purpose: prednisone and prednisolone must never be taken for each other."""
    known_words = {w.lower() for w in re.findall(r"[^\W\d_]{5,}", known)}
    names = {w for w in re.findall(r"[^\W\d_]{5,}", spoken) if w[0].isupper()}
    out = []
    for asked in dict.fromkeys(re.findall(r"[^\W\d_]{5,}", question)):
        if asked.lower() in known_words or len(_sound(asked)) < 3:
            continue
        for heard in names:
            if _sound(heard) == _sound(asked) and difflib.SequenceMatcher(None, asked.lower(), heard.lower()).ratio() >= 0.7:
                out.append((asked, heard))
                break
    return out


def page_at(doc: dict, t: float) -> int:
    """The transcript page that covers a moment."""
    times = doc.get("page_times") or []
    return next((i for i, (_, end) in enumerate(times, 1) if t < end), len(times) or 1)


# ── ffmpeg ────────────────────────────────────────────────────
def ffmpeg_path() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as e:  # noqa: BLE001
            raise MediaError("ffmpeg is not installed, so audio and video can't be read") from e
    return exe


async def run_ffmpeg(*args: str, ok: bool = True) -> str:
    """Run ffmpeg and return its log. Killed if the task is cancelled."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    # Popen + thread rather than asyncio subprocesses: those fail under `uvicorn --reload` on Windows
    proc = subprocess.Popen([ffmpeg_path(), "-hide_banner", "-nostdin", "-y", *args], stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=flags)
    try:
        _, err = await asyncio.to_thread(proc.communicate)
    finally:
        if proc.poll() is None:
            proc.kill()
    out = err.decode("utf-8", "replace")
    if ok and proc.returncode:
        log.warning("ffmpeg failed: %s", out[-600:])
        raise MediaError("This file could not be read. It may be damaged or in an unusual format.")
    return out


def parse_info(text: str, ext: str) -> Info:
    """What ffmpeg prints about a file → Info."""
    m = re.search(r"Duration: (\d+):(\d\d):(\d\d(?:\.\d+)?)", text)
    video = next((ln for ln in re.findall(r"Stream #.*?Video: (.*)", text) if "attached pic" not in ln), None)  # skip cover art
    audio = re.search(r"Stream #.*?Audio: (\w+)", text)
    if not audio:
        raise MediaError("This file has no sound, so there is nothing to transcribe." if video
                         else "This file could not be read. It may be damaged or in an unusual format.")
    a = audio[1]
    mp4, webm = ext in (".mp4", ".m4v", ".mov"), ext == ".webm"
    copy = bool(video and video.startswith("h264") and "yuv420p" in video and "yuv420p10" not in video)
    if video:
        web = (mp4 and copy and a in ("aac", "mp3")) or (webm and video.startswith(("vp8", "vp9", "av1")) and a in ("opus", "vorbis"))
    else:
        web = ((ext, a) in ((".mp3", "mp3"), (".m4a", "aac"), (".flac", "flac")) or (ext == ".wav" and a.startswith("pcm_s16"))
               or (ext in (".ogg", ".oga", ".opus") and a in ("opus", "vorbis")))
    return Info(duration=int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0, video=bool(video),
                web_type=_TYPES.get(ext) if web else None, copy_video=copy)


async def probe(path: Path) -> Info:
    info = parse_info(await run_ffmpeg("-i", str(path), ok=False), path.suffix.lower())
    if info.duration <= 0:  # e.g. browser recordings don't store their length: read the whole file to find out
        times = re.findall(r"time=(\d+):(\d\d):(\d\d(?:\.\d+)?)", await run_ffmpeg("-i", str(path), "-vn", "-f", "null", "-"))
        if times:
            info.duration = int(times[-1][0]) * 3600 + int(times[-1][1]) * 60 + float(times[-1][2])
    if info.duration <= 0:
        raise MediaError("The length of this recording could not be read.")
    return info


async def make_playable(path: Path, info: Info, out_dir: Path) -> tuple[Path, str]:
    """A copy every browser can play and seek in."""
    if not info.video:
        out = out_dir / "playable.m4a"
        await run_ffmpeg("-i", str(path), "-map", "0:a:0", "-vn", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out))
        return out, "audio/mp4"
    out = out_dir / "playable.mp4"
    picture = ["-c:v", "copy"] if info.copy_video else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p",
                                                      "-vf", "scale=-2:'trunc(min(720,ih)/2)*2'"]
    await run_ffmpeg("-i", str(path), "-map", "0:v:0", "-map", "0:a:0", *picture, "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(out))
    return out, "video/mp4"


async def frame(path: Path, at: float, out: Path) -> bytes | None:
    try:
        await run_ffmpeg("-ss", f"{at:.2f}", "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-vf", "scale='min(960,iw)':-2", "-q:v", "4", str(out))
        return out.read_bytes()
    except (MediaError, OSError):
        return None


# ── transcription ─────────────────────────────────────────────
async def _transcribe_window(client: httpx.AsyncClient, audio: bytes, waiting: Callable[[float], Awaitable[None]]) -> tuple[list[dict], list[dict], str | None]:
    models = [m.strip() for m in settings.TRANSCRIBE_MODELS.split(",") if m.strip()]
    deadline = time.monotonic() + settings.TRANSCRIBE_DEADLINE_S
    errors = 0
    while True:
        wait = None
        for model in models:
            try:
                r = await client.post("/audio/transcriptions", files={"file": ("audio.mp3", audio, "audio/mpeg")},
                                      data={"model": model, "response_format": "verbose_json", "temperature": "0",
                                            "timestamp_granularities[]": ["segment", "word"]})
            except httpx.TransportError as e:
                log.warning("transcription with %s failed: %s", model, type(e).__name__)
                errors += 1
                continue
            if r.status_code == 200:
                data = r.json()
                return data.get("segments") or [], data.get("words") or [], data.get("language")
            if r.status_code in (401, 403):
                raise MediaError("Groq refused the API key, so the recording could not be transcribed.")
            if r.status_code == 429:
                try:
                    after = float(r.headers.get("retry-after", 30))
                except ValueError:
                    after = 30.0
                wait = after if wait is None else min(wait, after)
            else:
                log.warning("transcription with %s: %s %s", model, r.status_code, r.text[:200])
                errors += 1
        if wait is None:
            if errors >= 3 * len(models):
                raise MediaError("The transcription service is not answering. Use “Process again” later.")
            wait = 5.0
        if time.monotonic() + wait > deadline:
            raise MediaError("The transcription limit of your Groq account is used up for now. Use “Process again” later.")
        await waiting(wait)
        await asyncio.sleep(wait + 0.5)


def _keep(s: dict) -> bool:
    """Whisper invents text in silence and music; it marks those segments itself."""
    return bool(s.get("text", "").strip()) and not (s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.8) \
        and s.get("compression_ratio", 1) < 2.8


def split_lines(segments: list[dict], words: list[dict]) -> list[dict]:
    """Whisper segments can run for 20 seconds; cut them into lines at sentence ends and pauses, using the word times."""
    lines: list[dict] = []
    for seg in segments:
        a, b = float(seg["start"]), float(seg["end"])
        tokens = seg["text"].split()
        inside = [w for w in words if a - 0.05 <= (float(w["start"]) + float(w["end"])) / 2 < b + 0.05]
        if len(inside) == len(tokens):
            times = [(float(w["start"]), float(w["end"])) for w in inside]
        else:  # no word times for this segment: share its length out by letters
            total = sum(len(t) + 1 for t in tokens)
            times, at = [], a
            for t in tokens:
                end = at + (b - a) * (len(t) + 1) / total
                times.append((at, end))
                at = end
        cur: list[int] = []
        for i, t in enumerate(tokens):
            cur.append(i)
            pause = times[i + 1][0] - times[i][1] if i + 1 < len(tokens) else 0.0
            length = times[i][1] - times[cur[0]][0]
            done = i + 1 == len(tokens) or re.search(r"[.!?।。]$", t) or (len(cur) >= 3 and (
                pause >= 0.45 or (length >= 8 and (pause >= 0.15 or t.endswith(","))) or length >= 14))
            if done:
                line = {"start": times[cur[0]][0], "end": times[i][1], "text": " ".join(tokens[j] for j in cur)}
                if len(cur) < 3 and lines and line["start"] - lines[-1]["end"] < 1:  # the tail of the sentence before
                    lines[-1].update(end=line["end"], text=f"{lines[-1]['text']} {line['text']}")
                else:
                    lines.append(line)
                cur = []
    return lines


async def transcribe(path: Path, duration: float, tmp: Path, progress: Callable[[str, float], Awaitable[None]]) -> tuple[list[dict], str | None]:
    """[{"start", "end", "text"}] for the whole recording, and the language."""
    if not settings.GROQ_API_KEY:
        raise MediaError("Audio and video need GROQ_API_KEY for transcription.")
    segments: list[dict] = []
    language = None

    async def waiting(_s: float) -> None:
        await progress("waiting", start)

    async with httpx.AsyncClient(base_url=settings.GROQ_BASE_URL, timeout=httpx.Timeout(300, connect=15),
                                 headers={"Authorization": f"Bearer {settings.GROQ_API_KEY}"}) as client:
        start = 0.0
        while start < duration:
            last = start + WINDOW_S + EDGE_S >= duration
            await progress("transcribing", start)
            part = tmp / "part.mp3"
            await run_ffmpeg("-ss", f"{start:.2f}", "-t", f"{WINDOW_S + EDGE_S:.2f}", "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "1",
                       "-ar", "16000", "-b:a", "64k", str(part))
            got, words, lang = await _transcribe_window(client, part.read_bytes(), waiting)
            language = language or lang
            # the shared edge is heard twice: each half belongs to one window
            low = start + EDGE_S / 2 if start else -1.0
            high = float("inf") if last else start + WINDOW_S + EDGE_S / 2
            for s in split_lines([s for s in got if _keep(s)], words):
                a, b = start + float(s["start"]), min(duration, start + float(s["end"]))
                if low <= (a + b) / 2 < high:
                    segments.append({"start": round(a, 2), "end": round(max(a, b), 2), "text": s["text"].strip()})
            if last:
                break
            start += WINDOW_S
    segments.sort(key=lambda s: s["start"])
    return segments, language


# ── transcript → pages and chunks ─────────────────────────────
def timed_text(segments: list[dict], every: float = 20.0) -> str:
    """Transcript with a [m:ss] mark at the start of every paragraph."""
    paras: list[list[dict]] = []
    for s in segments:
        if not paras or s["start"] - paras[-1][0]["start"] >= every:
            paras.append([])
        paras[-1].append(s)
    return "\n".join(f"[{clock(p[0]['start'])}] " + " ".join(s["text"] for s in p) for p in paras)


def paginate(segments: list[dict], duration: float) -> list[dict]:
    pages: list[list[dict]] = []
    for s in segments:
        if not pages or s["start"] - pages[-1][0]["start"] >= PAGE_S:
            pages.append([])
        pages[-1].append(s)
    starts = [0.0] + [p[0]["start"] for p in pages[1:]]
    return [{"page_number": i + 1, "segments": p, "text": timed_text(p), "time_start": starts[i],
             "time_end": starts[i + 1] if i + 1 < len(pages) else duration} for i, p in enumerate(pages)]


def build_chunks(pages: list[dict], title: str) -> list[dict]:
    flat = [(p["page_number"], s) for p in pages for s in p["segments"]]
    groups: list[list[tuple[int, dict]]] = []
    cur: list[tuple[int, dict]] = []
    size = 0
    for item in flat:
        t = estimate_tokens(item[1]["text"])
        if cur and size + t > CHUNK_TOKENS:
            groups.append(cur)
            cur = cur[-1:]  # repeat one segment, so a sentence across the border is found from both sides
            size = estimate_tokens(cur[0][1]["text"])
        cur.append(item)
        size += t
    if cur:
        groups.append(cur)
    chunks = []
    for i, g in enumerate(groups):
        text = " ".join(s["text"] for _, s in g)
        chunks.append({"chunk_index": i, "type": "transcript", "text": text, "embed_text": f"Recording: {title}\n\n{text}",
                       "section_path": [], "pages": sorted({n for n, _ in g}), "bboxes": [], "rects": [],
                       "segments": [s for _, s in g], "token_count": estimate_tokens(text)})
    return chunks
