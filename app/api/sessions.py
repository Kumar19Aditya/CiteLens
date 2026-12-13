"""Chat sessions (each with its own memory) and the chat endpoints."""
import asyncio
import json

from fastapi import APIRouter, HTTPException, Query
from sse_starlette.sse import EventSourceResponse

from app.agents import orchestrator
from app.api.projects import get_project_or_404
from app.api.schemas import ChatRequest, ChatResponse, SessionCreate, SessionDocs, SessionUpdate, message_out, session_out
from app.db.mongo import C, col
from app.utils.text import new_id, now

router = APIRouter(prefix="/sessions", tags=["sessions"])
_tasks: set[asyncio.Task] = set()
_answering: dict[str, asyncio.Task] = {}  # session → the answer being written


async def _get_session(session_id: str) -> dict:
    s = await col(C.SESSIONS).find_one({"_id": session_id})
    if not s:
        raise HTTPException(404, "Session not found")
    return s


async def _check_docs(doc_ids: list[str], project_id: str | None) -> None:
    """Documents must exist and be global or belong to the session's own project."""
    if not doc_ids:
        return
    found = {d["_id"]: d async for d in col(C.DOCUMENTS).find(
        {"_id": {"$in": doc_ids}, "status": {"$ne": "deleting"}}, {"project_id": 1, "filename": 1})}
    missing = [d for d in doc_ids if d not in found]
    if missing:
        raise HTTPException(404, f"Unknown document id(s): {', '.join(missing)}")
    foreign = [d["filename"] for d in found.values() if d.get("project_id") not in (None, project_id)]
    if foreign:
        raise HTTPException(422, f"Not available to this session (belongs to another project): {', '.join(foreign)}")


@router.post("", status_code=201, summary="Create a named session")
async def create_session(body: SessionCreate):
    if body.project_id:
        await get_project_or_404(body.project_id)
    await _check_docs(body.doc_ids, body.project_id)
    s = {"_id": new_id(), "name": body.name.strip(), "project_id": body.project_id, "doc_ids": list(dict.fromkeys(body.doc_ids)),
         "message_count": 0, "memory_summary": None, "created_at": now(), "updated_at": now()}
    await col(C.SESSIONS).insert_one(s)
    return session_out(s)


@router.get("", summary="List sessions")
async def list_sessions(skip: int = 0, limit: int = Query(50, le=500), doc_id: str | None = None,
                        project_id: str | None = None):
    q: dict = {"doc_ids": doc_id} if doc_id else {}
    if project_id:
        q["project_id"] = project_id
    items = await col(C.SESSIONS).find(q).sort("updated_at", -1).skip(skip).limit(limit).to_list(None)
    return {"items": [session_out(s) for s in items], "total": await col(C.SESSIONS).count_documents(q)}


@router.get("/{session_id}", summary="Session details")
async def get_session(session_id: str):
    s = await _get_session(session_id)
    docs = await col(C.DOCUMENTS).find({"_id": {"$in": s.get("doc_ids", [])}},
                                       {"filename": 1, "status": 1, "page_count": 1}).to_list(None)
    return {**session_out(s), "documents": [{"id": d["_id"], "filename": d["filename"], "status": d.get("status"),
                                             "page_count": d.get("page_count")} for d in docs]}


@router.patch("/{session_id}", summary="Rename a session or replace its documents")
async def update_session(session_id: str, body: SessionUpdate):
    s = await _get_session(session_id)
    upd: dict = {"updated_at": now()}
    if body.name is not None:
        upd["name"] = body.name.strip()
    if body.doc_ids is not None:
        await _check_docs(body.doc_ids, s.get("project_id"))
        upd["doc_ids"] = list(dict.fromkeys(body.doc_ids))
    await col(C.SESSIONS).update_one({"_id": session_id}, {"$set": upd})
    return session_out(await _get_session(session_id))


@router.post("/{session_id}/documents", summary="Attach documents to a session")
async def add_documents(session_id: str, body: SessionDocs):
    s = await _get_session(session_id)
    await _check_docs(body.doc_ids, s.get("project_id"))
    await col(C.SESSIONS).update_one({"_id": session_id}, {"$addToSet": {"doc_ids": {"$each": body.doc_ids}},
                                                           "$set": {"updated_at": now()}})
    return session_out(await _get_session(session_id))


@router.delete("/{session_id}/documents/{doc_id}", summary="Detach a document from a session")
async def remove_document(session_id: str, doc_id: str):
    await _get_session(session_id)
    await col(C.SESSIONS).update_one({"_id": session_id}, {"$pull": {"doc_ids": doc_id}, "$set": {"updated_at": now()}})
    return session_out(await _get_session(session_id))


@router.delete("/{session_id}", summary="Delete a session and its memory")
async def delete_session(session_id: str):
    await _get_session(session_id)
    await col(C.MESSAGES).delete_many({"session_id": session_id})
    await col(C.SESSIONS).delete_one({"_id": session_id})
    return {"deleted": session_id}


@router.get("/{session_id}/messages", summary="Conversation history (memory) of a session")
async def list_messages(session_id: str, skip: int = 0, limit: int = Query(100, le=1000), role: str | None = None):
    await _get_session(session_id)
    q: dict = {"session_id": session_id}
    if role:
        q["role"] = role
    items = await col(C.MESSAGES).find(q).sort("created_at", 1).skip(skip).limit(limit).to_list(None)
    return {"items": [message_out(m) for m in items], "total": await col(C.MESSAGES).count_documents(q)}


@router.delete("/{session_id}/messages", summary="Clear a session's memory")
async def clear_messages(session_id: str):
    await _get_session(session_id)
    r = await col(C.MESSAGES).delete_many({"session_id": session_id})
    await col(C.SESSIONS).update_one({"_id": session_id}, {"$set": {"message_count": 0, "memory_summary": None,
                                                                    "memory_upto": None, "updated_at": now()}})
    return {"deleted_messages": r.deleted_count}


@router.post("/{session_id}/chat", response_model=ChatResponse, summary="Ask a question (agentic routing)")
async def chat(session_id: str, body: ChatRequest):
    s = await _get_session(session_id)
    return await orchestrator.handle(s, body.question.strip(), body.model_dump(exclude_none=True))


@router.post("/{session_id}/chat/stop", summary="Stop the answer being written; its text so far is kept, marked as unchecked")
async def stop_chat(session_id: str):
    task = _answering.get(session_id)
    if task:
        task.cancel()
    return {"stopped": bool(task)}


@router.post("/{session_id}/chat/stream", summary="Ask a question; Server-Sent Events with agent steps, progress and the final answer")
async def chat_stream(session_id: str, body: ChatRequest):
    s = await _get_session(session_id)
    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: str, data: dict) -> None:
        await queue.put((event, data))

    async def run():
        try:
            result = await orchestrator.handle(s, body.question.strip(), body.model_dump(exclude_none=True), emit)
            await queue.put(("final", result))
        except asyncio.CancelledError:  # stopped before anything was started
            await queue.put(("error", {"detail": "Stopped"}))
        except Exception as e:  # noqa: BLE001
            await queue.put(("error", {"detail": str(e)}))
        finally:
            await queue.put(None)

    # the task keeps running even if the client disconnects, so memory stays consistent
    _tasks.add(task := asyncio.create_task(run()))
    _answering[session_id] = task

    def finished(t: asyncio.Task) -> None:
        _tasks.discard(t)
        if _answering.get(session_id) is t:
            del _answering[session_id]

    task.add_done_callback(finished)

    async def events():
        while True:
            item = await queue.get()
            if item is None:
                break
            event, data = item
            yield {"event": event, "data": json.dumps(data, default=str, ensure_ascii=False)}

    return EventSourceResponse(events())
