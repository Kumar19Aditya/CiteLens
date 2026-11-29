"""Text helpers: token estimation, multilingual sentence splitting, robust JSON parsing."""
import json
import re
import uuid
from datetime import datetime, timezone

_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_WORD = re.compile(r"\S+")
# sentence enders: latin, CJK, Devanagari danda, Arabic question mark
_SENT_SPLIT = re.compile(r"(?<=[.!?。！？।؟])\s+|(?<=[。！？])")


def now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


def estimate_tokens(text: str) -> int:
    """Fast multilingual token estimate (~XLM-R / GPT tokenizers)."""
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    words = len(_WORD.findall(text))
    return int(cjk + max(0, words - cjk // 2) * 1.35) + 1


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return parts or [text]


def hard_split(text: str, max_tokens: int) -> list[str]:
    """Split an over-long string into pieces of roughly max_tokens."""
    words = text.split()
    if len(words) <= 1:  # CJK or no spaces: split by characters
        step = max(50, max_tokens)
        return [text[i : i + step] for i in range(0, len(text), step)]
    out, cur = [], []
    for w in words:
        cur.append(w)
        if estimate_tokens(" ".join(cur)) >= max_tokens:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return out


def truncate_tokens(text: str, max_tokens: int) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    # binary search on characters
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + " …[truncated]"


def parse_json(text: str):
    """Parse JSON from an LLM reply, tolerating code fences and surrounding prose."""
    if text is None:
        raise ValueError("empty")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I | re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start = t.find(open_c)
        end = t.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(t[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"could not parse JSON from: {t[:200]}")


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()
