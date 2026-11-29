"""BGE-M3 embedder producing dense (1024-d) and sparse (lexical) vectors in one pass.

Implements the BGE-M3 heads directly on top of `transformers` so we don't need FlagEmbedding:
  dense  = L2-normalised CLS hidden state
  sparse = relu(sparse_linear(hidden_states)) max-pooled per token id
"""
import asyncio
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModel, AutoTokenizer

from app.config import settings

log = logging.getLogger(__name__)


@dataclass
class Embedding:
    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]


class BGEM3:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        dev = settings.EMBEDDING_DEVICE
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        log.info("Loading %s on %s", settings.EMBEDDING_MODEL, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.EMBEDDING_MODEL)
        self.model = AutoModel.from_pretrained(settings.EMBEDDING_MODEL)
        if self.device.type == "cuda":
            self.model = self.model.half()
        self.model.to(self.device).eval()
        self.sparse_linear = None
        if settings.ENABLE_SPARSE:
            try:
                local = Path(settings.EMBEDDING_MODEL) / "sparse_linear.pt"
                path = str(local) if local.exists() else hf_hub_download(settings.EMBEDDING_MODEL, "sparse_linear.pt")
                lin = torch.nn.Linear(self.model.config.hidden_size, 1)
                lin.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                if self.device.type == "cuda":
                    lin = lin.half()
                self.sparse_linear = lin.to(self.device).eval()
            except Exception as e:  # noqa: BLE001
                log.warning("Sparse head unavailable, dense-only retrieval: %s", e)
        self.special_ids = set(self.tokenizer.all_special_ids)
        self._loaded = True

    @property
    def has_sparse(self) -> bool:
        return self._loaded and self.sparse_linear is not None

    def ensure_loaded(self) -> None:
        with self._lock:
            self._load()

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str], max_length: int) -> list[Embedding]:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hidden = self.model(**enc).last_hidden_state
        dense = torch.nn.functional.normalize(hidden[:, 0].float(), dim=-1).cpu().tolist()
        out: list[Embedding] = []
        if self.sparse_linear is not None:
            weights = torch.relu(self.sparse_linear(hidden)).squeeze(-1).float().cpu()
            ids = enc["input_ids"].cpu()
            mask = enc["attention_mask"].cpu()
            for i in range(len(texts)):
                tw: dict[int, float] = {}
                for tid, w, m in zip(ids[i].tolist(), weights[i].tolist(), mask[i].tolist()):
                    if not m or tid in self.special_ids or w <= 0:
                        continue
                    if w > tw.get(tid, 0.0):
                        tw[tid] = w
                out.append(Embedding(dense[i], list(tw.keys()), list(tw.values())))
        else:
            out = [Embedding(d, [], []) for d in dense]
        return out

    def encode(self, texts: list[str], max_length: int | None = None) -> list[Embedding]:
        max_length = max_length or settings.EMBED_MAX_LENGTH
        with self._lock:
            self._load()
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
            result: list[Embedding | None] = [None] * len(texts)
            bs = settings.EMBED_BATCH_SIZE
            for s in range(0, len(order), bs):
                idx = order[s : s + bs]
                embs = self._encode_batch([texts[i] or " " for i in idx], max_length)
                for i, e in zip(idx, embs):
                    result[i] = e
            return result  # type: ignore[return-value]


embedder = BGEM3()


async def embed_texts(texts: list[str]) -> list[Embedding]:
    if not texts:
        return []
    return await asyncio.to_thread(embedder.encode, texts)


_query_cache: dict[str, Embedding] = {}


async def embed_query(text: str) -> Embedding:
    """Embed a question; recent ones are kept because search and scoring both need them."""
    if text not in _query_cache:
        emb = (await asyncio.to_thread(embedder.encode, [text], 256))[0]
        if len(_query_cache) >= 128:
            _query_cache.pop(next(iter(_query_cache)), None)
        _query_cache[text] = emb
        return emb
    return _query_cache[text]
