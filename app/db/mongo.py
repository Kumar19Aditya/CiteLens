"""MongoDB (async PyMongo) connection and collection helpers."""
import logging

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase

from app.config import settings

log = logging.getLogger(__name__)

_client: AsyncMongoClient | None = None


def get_client() -> AsyncMongoClient:
    global _client
    if _client is None:
        _client = AsyncMongoClient(settings.MONGODB_URI, uuidRepresentation="standard", tz_aware=True,
                                   serverSelectionTimeoutMS=10000)
    return _client


def get_db() -> AsyncDatabase:
    return get_client()[settings.MONGODB_DB]


class C:
    """Collection names."""

    DOCUMENTS = "documents"
    PAGES = "pages"
    CHUNKS = "chunks"
    IMAGES = "images"
    PROJECTS = "projects"
    SESSIONS = "sessions"
    MESSAGES = "messages"
    CACHE = "llm_cache"  # cached page summaries / translations / proofreads


def col(name: str):
    return get_db()[name]


async def init_indexes() -> None:
    db = get_db()
    await db[C.DOCUMENTS].create_index([("sha256", ASCENDING)])
    await db[C.DOCUMENTS].create_index([("created_at", DESCENDING)])
    await db[C.DOCUMENTS].create_index([("project_id", ASCENDING)])
    await db[C.SESSIONS].create_index([("project_id", ASCENDING)])
    await db[C.PAGES].create_index([("doc_id", ASCENDING), ("page_number", ASCENDING)], unique=True)
    await db[C.CHUNKS].create_index([("doc_id", ASCENDING), ("chunk_index", ASCENDING)])
    await db[C.CHUNKS].create_index([("doc_id", ASCENDING), ("pages", ASCENDING)])
    await db[C.IMAGES].create_index([("doc_id", ASCENDING), ("page_number", ASCENDING)])
    await db[C.SESSIONS].create_index([("updated_at", DESCENDING)])
    await db[C.MESSAGES].create_index([("session_id", ASCENDING), ("created_at", ASCENDING)])
    await db[C.CACHE].create_index([("doc_id", ASCENDING)])
    log.info("MongoDB indexes ensured")


async def ping() -> bool:
    try:
        await get_client().admin.command("ping")
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("Mongo ping failed: %s", e)
        return False


async def close() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None
