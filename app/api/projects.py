"""Projects: a workspace with its own sessions and documents.

A document or session with project_id = None is global. Sessions inside a project can use
that project's documents plus every global document, never another project's documents.
"""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.db.mongo import C, col
from app.services import ingestion
from app.utils.text import new_id, now

router = APIRouter(prefix="/projects", tags=["projects"])


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field("", max_length=600)
    color: int = Field(0, ge=0, le=7)


class ProjectUpdate(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    description: str | None = Field(None, max_length=600)
    color: int | None = Field(None, ge=0, le=7)


async def get_project_or_404(project_id: str) -> dict:
    p = await col(C.PROJECTS).find_one({"_id": project_id})
    if not p:
        raise HTTPException(404, "Project not found")
    return p


def _clean_name(name: str) -> str:
    name = name.strip()
    if not name:
        raise HTTPException(422, "Project name cannot be blank")
    return name


async def _counts(collection: str, match: dict) -> dict[str, int]:
    cur = await col(collection).aggregate([
        {"$match": match}, {"$group": {"_id": "$project_id", "n": {"$sum": 1}}},
    ])
    return {r["_id"]: r["n"] async for r in cur}


def _out(p: dict, docs: int, sessions: int) -> dict:
    return {"id": p["_id"], "name": p["name"], "description": p.get("description", ""), "color": p.get("color", 0),
            "document_count": docs, "session_count": sessions,
            "created_at": p["created_at"], "updated_at": p["updated_at"]}


async def _one(project_id: str) -> dict:
    p = await get_project_or_404(project_id)
    return _out(p, await col(C.DOCUMENTS).count_documents({"project_id": project_id, "status": {"$ne": "deleting"}}),
                await col(C.SESSIONS).count_documents({"project_id": project_id}))


@router.post("", status_code=201, summary="Create a project")
async def create_project(body: ProjectCreate):
    p = {"_id": new_id(), "name": _clean_name(body.name), "description": body.description.strip(),
         "color": body.color, "created_at": now(), "updated_at": now()}
    await col(C.PROJECTS).insert_one(p)
    return _out(p, 0, 0)


@router.get("", summary="List projects with document and session counts")
async def list_projects():
    projects = await col(C.PROJECTS).find().sort("updated_at", -1).to_list(None)
    docs = await _counts(C.DOCUMENTS, {"project_id": {"$ne": None}, "status": {"$ne": "deleting"}})
    sess = await _counts(C.SESSIONS, {"project_id": {"$ne": None}})
    return {"items": [_out(p, docs.get(p["_id"], 0), sess.get(p["_id"], 0)) for p in projects]}


@router.get("/{project_id}", summary="Project details")
async def get_project(project_id: str):
    return await _one(project_id)


@router.patch("/{project_id}", summary="Rename or edit a project")
async def update_project(project_id: str, body: ProjectUpdate):
    await get_project_or_404(project_id)
    upd: dict = {"updated_at": now()}
    if body.name is not None:
        upd["name"] = _clean_name(body.name)
    if body.description is not None:
        upd["description"] = body.description.strip()
    if body.color is not None:
        upd["color"] = body.color
    await col(C.PROJECTS).update_one({"_id": project_id}, {"$set": upd})
    return await _one(project_id)


@router.delete("/{project_id}", summary="Delete a project; contents are kept as global unless delete_contents=true")
async def delete_project(project_id: str, delete_contents: bool = Query(False)):
    await get_project_or_404(project_id)
    if delete_contents:
        ids = [s["_id"] async for s in col(C.SESSIONS).find({"project_id": project_id}, {"_id": 1})]
        await col(C.MESSAGES).delete_many({"session_id": {"$in": ids}})
        await col(C.SESSIONS).delete_many({"project_id": project_id})
        async for d in col(C.DOCUMENTS).find({"project_id": project_id}, {"_id": 1}):
            await ingestion.request_delete(d["_id"])
    else:
        await col(C.DOCUMENTS).update_many({"project_id": project_id}, {"$set": {"project_id": None}})
        await col(C.SESSIONS).update_many({"project_id": project_id}, {"$set": {"project_id": None}})
    await col(C.PROJECTS).delete_one({"_id": project_id})
    return {"deleted": project_id, "contents": "deleted" if delete_contents else "kept as global"}
