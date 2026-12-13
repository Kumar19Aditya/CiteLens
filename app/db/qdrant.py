"""Qdrant vector store: hybrid (dense + sparse BGE-M3) collection."""
import logging

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from app.config import settings

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "sparse"
DENSE_DIM = 1024

_client: AsyncQdrantClient | None = None


def get_qdrant() -> AsyncQdrantClient:
    global _client
    if _client is None:
        _client = AsyncQdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=60)
    return _client


async def ensure_collection() -> None:
    client = get_qdrant()
    name = settings.QDRANT_COLLECTION
    if not await client.collection_exists(name):
        await client.create_collection(
            collection_name=name,
            vectors_config={DENSE: qm.VectorParams(size=DENSE_DIM, distance=qm.Distance.COSINE)},
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(index=qm.SparseIndexParams(on_disk=False))},
            optimizers_config=qm.OptimizersConfigDiff(default_segment_number=2),
        )
        log.info("Created Qdrant collection %s", name)
    for field in ("doc_id",):
        try:
            await client.create_payload_index(name, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD)
        except Exception:  # already exists
            pass
    try:
        await client.create_payload_index(name, field_name="pages", field_schema=qm.PayloadSchemaType.INTEGER)
    except Exception:
        pass


def doc_filter(doc_ids: list[str], pages: list[int] | None = None) -> qm.Filter:
    must: list = [qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids))]
    if pages:
        must.append(qm.FieldCondition(key="pages", match=qm.MatchAny(any=pages)))
    return qm.Filter(must=must)


async def upsert_points(points: list[qm.PointStruct]) -> None:
    await get_qdrant().upsert(collection_name=settings.QDRANT_COLLECTION, points=points, wait=True)


async def delete_points(ids: list[str]) -> None:
    await get_qdrant().delete(collection_name=settings.QDRANT_COLLECTION, points_selector=qm.PointIdsList(points=ids), wait=True)


async def delete_doc(doc_id: str) -> None:
    await get_qdrant().delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
        ),
        wait=True,
    )


async def ping() -> bool:
    try:
        await get_qdrant().get_collections()
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("Qdrant ping failed: %s", e)
        return False


async def close() -> None:
    global _client
    if _client is not None:
        await _client.close()
        _client = None
