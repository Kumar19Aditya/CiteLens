"""Central configuration, loaded from environment / .env file."""
import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    # ── App ────────────────────────────────────────────
    APP_NAME: str = "ASK AI Backend"
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "*"
    LOG_LEVEL: str = "INFO"
    REQUIRE_PASSWORD: bool = False  # on in the Docker image; see app/auth.py
    APP_PASSWORD: str = ""
    MAX_UPLOAD_MB: int = 200
    MAX_MEDIA_UPLOAD_MB: int = 1000  # audio and video

    # ── MongoDB ────────────────────────────────────────
    MONGODB_URI: str
    MONGODB_DB: str = "ask_ai"

    # ── Qdrant ─────────────────────────────────────────
    QDRANT_URL: str
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "ask_ai_chunks"

    # ── Binary storage (original files, page renders, extracted images) ─
    # "gridfs" keeps everything inside MongoDB; "local" writes to LOCAL_STORAGE_DIR.
    STORAGE_BACKEND: str = "gridfs"
    LOCAL_STORAGE_DIR: str = str(BASE_DIR / "storage")

    # ── Groq LLMs (comma separated, tried in order = fallback chain) ─
    GROQ_API_KEY: str = ""
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    LLM_MODELS: str = "openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
    LLM_FAST_MODELS: str = "openai/gpt-oss-20b,qwen/qwen3.8-27b,openai/gpt-oss-120b"
    VLM_MODELS: str = "qwen/qwen3.8-27b"
    LLM_TIMEOUT_S: float = 90.0
    LLM_CALL_DEADLINE_S: float = 240.0  # total time one logical call may spend waiting on rate limits
    LLM_MAX_CONCURRENCY: int = 4

    # ── Audio and video ────────────────────────────────
    TRANSCRIBE_MODELS: str = "whisper-large-v3,whisper-large-v3-turbo"
    READ_SCREEN_TEXT: bool = True  # read all text shown in videos on this machine (needs the Docling environment)
    MAX_SCREEN_READS: int = 300  # per video; about 2.5 s each
    DESCRIBE_VIDEO: bool = True  # describe what videos show with the vision model, so it can be searched
    MAX_VIDEO_PICTURES: int = 40  # per video; each one costs roughly 1500 tokens of the vision model
    TRANSCRIBE_DEADLINE_S: float = 7200.0  # longest wait for Groq's rate limit before giving up on a recording

    # ── Embeddings ─────────────────────────────────────
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DEVICE: str = "auto"  # auto | cpu | cuda
    EMBED_BATCH_SIZE: int = 12
    EMBED_MAX_LENGTH: int = 1024
    ENABLE_SPARSE: bool = True

    # ── Extraction ─────────────────────────────────────
    EXTRACTION_ENGINE: str = "docling"  # docling | pymupdf
    DOCLING_PYTHON: str = str(BASE_DIR / ".venv-docling" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    DOCLING_ALL_UNDER_PAGES: int = 40  # longer documents use Docling only on pages with tables, columns or scans; 0 = always all
    DOCLING_BATCH_PAGES: int = 4
    DOCLING_THREADS: int = 6
    DOCLING_TIMEOUT_S: float = 900.0  # longest wait for the next page (first run downloads models)
    DOCLING_OCR_LANGS: str = ""  # RapidOCR languages, comma separated; empty = its default (English, Chinese)
    PAGE_RENDER_DPI: int = 110
    PAGE_RENDER_JPEG_QUALITY: int = 80
    MIN_IMAGE_PX: int = 80
    EXTRACT_TABLES: bool = True
    OCR_WITH_VLM: bool = True  # transcribe scanned (text-less) pages with the vision model

    # ── Chunking ───────────────────────────────────────
    CHUNK_TARGET_TOKENS: int = 350
    CHUNK_MAX_TOKENS: int = 520
    CHUNK_OVERLAP_TOKENS: int = 60
    CHUNK_MIN_TOKENS: int = 40

    # ── Retrieval / answering ──────────────────────────
    RETRIEVAL_TOP_K: int = 8
    RETRIEVAL_PREFETCH: int = 40
    RELEVANCE_THRESHOLD: float = 0.5  # min dense cosine to consider a question answerable
    CONTEXT_TOKEN_BUDGET: int = 4500  # keep requests under Groq free-tier TPM limits
    MAP_BATCH_TOKENS: int = 3000  # tokens of page text per map call (summary / translation)
    TRANSLATE_BLOCK_PAGES: int = 5  # translated pages are shown in blocks of this size
    VERIFY_ANSWERS: bool = True
    ENABLE_RERANKER: bool = False
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"

    # ── Memory ─────────────────────────────────────────
    HISTORY_TURNS: int = 6
    MEMORY_COMPACT_AFTER: int = 30  # messages before older turns are folded into a summary

    # ── Workers ────────────────────────────────────────
    INGEST_WORKERS: int = 1

    @property
    def llm_models(self) -> list[str]:
        return _csv(self.LLM_MODELS)

    @property
    def llm_fast_models(self) -> list[str]:
        return _csv(self.LLM_FAST_MODELS)

    @property
    def vlm_models(self) -> list[str]:
        return _csv(self.VLM_MODELS)

    @property
    def cors_origins(self) -> list[str]:
        return _csv(self.CORS_ORIGINS) or ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
