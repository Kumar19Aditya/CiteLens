"""Request / response models."""
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    doc_ids: list[str] = []
    project_id: str | None = None


class SessionUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=200)
    doc_ids: list[str] | None = None


class DocumentMove(BaseModel):
    project_id: str | None = Field(..., description="Target project id, or null for the global library")


class SessionDocs(BaseModel):
    doc_ids: list[str]


class SessionOut(BaseModel):
    id: str
    name: str
    doc_ids: list[str]
    message_count: int = 0
    memory_summary: str | None = None
    created_at: datetime
    updated_at: datetime


IntentName = Literal["page_content", "contextual", "summary", "translation", "chat_history", "image_qa",
                     "proofread", "smalltalk", "out_of_context"]


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=8000)
    doc_ids: list[str] | None = Field(None, description="Restrict to these session documents (default: all)")
    target_language: str | None = Field(None, description="Default language for translation requests")
    clarify: bool = Field(True, description="May ask which one is meant when the question fits several things")
    intent: IntentName | None = Field(None, description="Force an intent, skipping the router")


class ChatResponse(BaseModel):
    message_id: str
    question_id: str
    session_id: str
    intent: str
    answer: str
    citations: list[dict[str, Any]]
    grounded: bool | None
    warnings: list[str]
    data: dict[str, Any]
    route: dict[str, Any]
    corrected: int = Field(0, description="Unsupported statements removed after checking")
    stopped: bool = Field(False, description="Stopped by the user; the text was not checked")
    models: list[str]
    response_stored: bool
    elapsed_s: float


def doc_out(d: dict) -> dict:
    return {
        "id": d["_id"], "filename": d["filename"], "project_id": d.get("project_id"), "status": d.get("status"),
        "kind": d.get("kind") or "document", "duration": d.get("duration"), "visuals": d.get("visuals"),
        "screen_text": {k: v for k, v in d["screen_text"].items() if k != "lines"} if d.get("screen_text") else None, "progress": d.get("progress"),
        "error": d.get("error"), "size_bytes": d.get("size"), "content_type": d.get("content_type"),
        "page_count": d.get("page_count"), "chunk_count": d.get("chunk_count"), "image_count": d.get("image_count"),
        "ocr_pages": d.get("ocr_pages"), "profile": d.get("profile"),
        "metadata": {k: v for k, v in (d.get("metadata") or {}).items() if k != "toc"},
        "toc": (d.get("metadata") or {}).get("toc", []),
        "created_at": d.get("created_at"), "updated_at": d.get("updated_at"),
    }


def session_out(s: dict) -> dict:
    return {"id": s["_id"], "name": s["name"], "project_id": s.get("project_id"), "doc_ids": s.get("doc_ids", []),
            "message_count": s.get("message_count", 0), "memory_summary": s.get("memory_summary"),
            "created_at": s["created_at"], "updated_at": s["updated_at"]}


def message_out(m: dict) -> dict:
    return {"id": m["_id"], "role": m["role"], "content": m.get("content"), "intent": m.get("intent"),
            "response_stored": m.get("response_stored", True), "citations": m.get("citations", []),
            "meta": m.get("meta"), "reply_to": m.get("reply_to"), "created_at": m["created_at"]}
