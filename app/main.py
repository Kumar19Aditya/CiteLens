"""FastAPI entry point."""
import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pymongo.errors import ConnectionFailure

from app.api import documents, projects, sessions
from app.config import settings
from app.db import mongo, qdrant
from app.services import embeddings, ingestion, llm

logging.basicConfig(level=settings.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("ask_ai")


async def _connect() -> None:
    """Prepare the databases, retrying until they are reachable, so the app can start without them."""
    while True:
        try:
            await mongo.init_indexes()
            await qdrant.ensure_collection()
            await ingestion.resume_interrupted()
            log.info("Databases ready")
            return
        except Exception as e:  # noqa: BLE001
            log.error("Database not reachable, retrying in 15s: %s", str(e)[:160])
            await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # warm the embedding model in the background so the first request isn't slow
    asyncio.create_task(asyncio.to_thread(embeddings.embedder.ensure_loaded))
    await ingestion.start_workers(settings.INGEST_WORKERS)
    setup = asyncio.create_task(_connect())
    if not settings.GROQ_API_KEY:
        log.warning("GROQ_API_KEY is not set – LLM features will degrade to retrieval-only answers")
    yield
    setup.cancel()
    await ingestion.stop_workers()
    await llm.close()
    await qdrant.close()
    await mongo.close()


app = FastAPI(title=settings.APP_NAME, version="1.0.0", lifespan=lifespan,
              description="Agentic, grounded Q&A over very long documents (MongoDB + Qdrant + BGE-M3 + Groq).")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])

app.include_router(projects.router, prefix=settings.API_PREFIX)
app.include_router(documents.router, prefix=settings.API_PREFIX)
app.include_router(documents.images_router, prefix=settings.API_PREFIX)
app.include_router(sessions.router, prefix=settings.API_PREFIX)


@app.exception_handler(ConnectionFailure)  # also covers AutoReconnect and ServerSelectionTimeoutError
async def mongo_down(request: Request, exc: ConnectionFailure):
    log.error("MongoDB unreachable on %s (%s)", request.url.path, type(exc).__name__)
    return JSONResponse(status_code=503, content={
        "detail": "Can't reach MongoDB. Your IP address may have changed: in MongoDB Atlas open "
                  "Network Access and add your current IP. The app reconnects by itself."})


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error", "error": type(exc).__name__})


@app.get("/health", tags=["health"])
async def health():
    m, q = await asyncio.gather(mongo.ping(), qdrant.ping())
    return {
        "status": "ok" if m and q else "degraded",
        "mongodb": m,
        "qdrant": q,
        "embedder_loaded": embeddings.embedder._loaded,  # noqa: SLF001
        "sparse_enabled": embeddings.embedder.has_sparse,
        "llm": await llm.health(),
    }


class FrontendFiles(StaticFiles):
    """Static files the browser must revalidate (ETag), so UI updates show on a normal refresh."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


# ── frontend (served last so API routes take precedence) ──
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", FrontendFiles(directory=FRONTEND_DIR, html=True), name="frontend")
