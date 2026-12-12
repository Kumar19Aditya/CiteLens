"""Binary storage for original files, page renders and extracted images.

Two backends:
  * gridfs – everything lives in MongoDB (default, stateless app servers)
  * local  – files on disk under LOCAL_STORAGE_DIR (cheaper for huge corpora)
"""
import asyncio
import logging
import shutil
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import BinaryIO

from bson import ObjectId
from gridfs import AsyncGridFSBucket
from gridfs.errors import NoFile

from app.config import settings
from app.db.mongo import get_db

log = logging.getLogger(__name__)
PIECE = 512 * 1024


class StorageError(Exception):
    pass


class Storage:
    async def put(self, data: bytes, filename: str, content_type: str, doc_id: str, kind: str) -> str:
        raise NotImplementedError

    async def get(self, ref: str) -> bytes:
        raise NotImplementedError

    async def put_file(self, file: BinaryIO, filename: str, content_type: str, doc_id: str, kind: str) -> str:
        """Like put, but reads from an open file, so large recordings never sit in memory."""
        raise NotImplementedError

    async def size(self, ref: str) -> int:
        raise NotImplementedError

    def read(self, ref: str, start: int, length: int) -> AsyncIterator[bytes]:
        """Part of a file, in pieces."""
        raise NotImplementedError

    async def delete_doc(self, doc_id: str) -> None:
        raise NotImplementedError

    async def delete(self, ref: str) -> None:
        raise NotImplementedError


class GridFSStorage(Storage):
    def __init__(self) -> None:
        self._bucket: AsyncGridFSBucket | None = None

    @property
    def bucket(self) -> AsyncGridFSBucket:
        if self._bucket is None:
            self._bucket = AsyncGridFSBucket(get_db(), bucket_name="files")
        return self._bucket

    async def put(self, data, filename, content_type, doc_id, kind):
        oid = await self.bucket.upload_from_stream(
            filename, data, metadata={"doc_id": doc_id, "kind": kind, "content_type": content_type}
        )
        return f"gridfs:{oid}"

    async def get(self, ref):
        oid = ObjectId(ref.split(":", 1)[1])
        try:
            stream = await self.bucket.open_download_stream(oid)
            return await stream.read()
        except NoFile as e:
            raise StorageError(f"file not found: {ref}") from e

    async def put_file(self, file, filename, content_type, doc_id, kind):
        return await self.put(file, filename, content_type, doc_id, kind)  # GridFS copies it piece by piece

    async def _open(self, ref):
        try:
            return await self.bucket.open_download_stream(ObjectId(ref.split(":", 1)[1]))
        except NoFile as e:
            raise StorageError(f"file not found: {ref}") from e

    async def size(self, ref):
        return (await self._open(ref)).length

    async def read(self, ref, start, length):
        stream = await self._open(ref)
        await stream.seek(start)
        while length > 0 and (data := await stream.read(min(length, PIECE))):
            length -= len(data)
            yield data

    async def delete(self, ref):
        try:
            await self.bucket.delete(ObjectId(ref.split(":", 1)[1]))
        except NoFile:
            pass

    async def delete_doc(self, doc_id):
        files = get_db()["files.files"]
        async for f in files.find({"metadata.doc_id": doc_id}, {"_id": 1}):
            try:
                await self.bucket.delete(f["_id"])
            except NoFile:
                pass


class LocalStorage(Storage):
    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    async def put(self, data, filename, content_type, doc_id, kind):
        ext = Path(filename).suffix or ""
        rel = Path(doc_id) / kind / f"{uuid.uuid4().hex}{ext}"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_bytes, data)
        return f"local:{rel.as_posix()}"

    def _path(self, ref) -> Path:
        path = (self.root / ref.split(":", 1)[1]).resolve()
        if self.root.resolve() not in path.parents or not path.exists():
            raise StorageError(f"file not found: {ref}")
        return path

    async def get(self, ref):
        return await asyncio.to_thread(self._path(ref).read_bytes)

    async def put_file(self, file, filename, content_type, doc_id, kind):
        ref = await self.put(b"", filename, content_type, doc_id, kind)

        def copy() -> None:
            with self._path(ref).open("wb") as out:
                shutil.copyfileobj(file, out, PIECE)

        await asyncio.to_thread(copy)
        return ref

    async def size(self, ref):
        return self._path(ref).stat().st_size

    async def read(self, ref, start, length):
        with self._path(ref).open("rb") as f:
            f.seek(start)
            while length > 0 and (data := await asyncio.to_thread(f.read, min(length, PIECE))):
                length -= len(data)
                yield data

    async def delete(self, ref):
        path = self.root / ref.split(":", 1)[1]
        await asyncio.to_thread(path.unlink, True)

    async def delete_doc(self, doc_id):
        await asyncio.to_thread(shutil.rmtree, self.root / doc_id, True)


_storage: Storage | None = None


def get_storage() -> Storage:
    global _storage
    if _storage is None:
        if settings.STORAGE_BACKEND.lower() == "local":
            _storage = LocalStorage(settings.LOCAL_STORAGE_DIR)
        else:
            _storage = GridFSStorage()
    return _storage


def _backend_for(ref: str) -> Storage:
    if ref.startswith("local:"):
        s = get_storage()
        return s if isinstance(s, LocalStorage) else LocalStorage(settings.LOCAL_STORAGE_DIR)
    if ref.startswith("gridfs:"):
        s = get_storage()
        return s if isinstance(s, GridFSStorage) else GridFSStorage()
    raise StorageError(f"unknown storage ref: {ref}")


async def file_size(ref: str) -> int:
    return await _backend_for(ref).size(ref)


def read_range(ref: str, start: int, length: int) -> AsyncIterator[bytes]:
    return _backend_for(ref).read(ref, start, length)


async def save_to(ref: str, path: Path) -> None:
    """Copy a stored file to disk without loading it into memory."""
    with path.open("wb") as f:
        async for piece in read_range(ref, 0, await file_size(ref)):
            await asyncio.to_thread(f.write, piece)


async def delete_ref(ref: str) -> None:
    await _backend_for(ref).delete(ref)


async def get_bytes(ref: str) -> bytes:
    """Fetch from whichever backend the ref belongs to."""
    return await _backend_for(ref).get(ref)
