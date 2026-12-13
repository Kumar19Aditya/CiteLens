"""Agent orchestrator: loads session memory, routes the question, dispatches to the right
specialist agent, guarantees a response (never raises to the client) and persists memory."""
import asyncio
import logging
import time

from app.agents import history, qa, router, summarize, verify, vision
from app.agents.base import LLM_DOWN_MESSAGE, AgentContext, AgentResult, Emit, Route
from app.config import settings
from app.db.mongo import C, col
from app.services import llm, visuals
from app.utils.text import new_id, now, truncate_tokens

log = logging.getLogger(__name__)

SMALLTALK = ("Hi! I'm ASK AI. I can answer questions about the documents in this session — "
             "ask about a specific page, search the content, summarise or translate the whole document, "
             "explain images on a page, proofread, "
             "or recall your previous questions.")
OUT_OF_CONTEXT = ("That question doesn't appear to be related to the documents in this session, so I can't answer it. "
                  "Ask me something about their content.")


async def _smalltalk(ctx: AgentContext) -> AgentResult:
    return AgentResult(answer=SMALLTALK, grounded=True)


async def _out_of_context(ctx: AgentContext) -> AgentResult:
    # second opinion from retrieval: the router only knows a summary of the opening pages. Unrelated questions score
    # up to ~0.38 and covered ones from ~0.5; a wrong guess here is harmless, since the answer must still cite a source
    if ctx.docs:
        from app.services import retrieval

        hits = await retrieval.search([ctx.route.standalone_query or ctx.question], [d["_id"] for d in ctx.docs], top_k=3)
        if hits and max(h.dense for h in hits) >= settings.RELEVANCE_THRESHOLD - 0.05:
            ctx.route.intent = "contextual"
            await ctx.emit("route", {"override": "contextual", "reason": "retrieval found strong matches"})
            return await qa.contextual(ctx)
    return AgentResult(answer=OUT_OF_CONTEXT, grounded=True, data={"rejected": True})


AGENTS = {
    "page_content": qa.page_content,
    "contextual": qa.contextual,
    "summary": summarize.summary,
    "translation": summarize.translation,
    "chat_history": history.chat_history,
    "image_qa": vision.image_qa,
    "proofread": verify.proofread,
    "smalltalk": _smalltalk,
    "out_of_context": _out_of_context,
}
NEEDS_DOCS = {"page_content", "contextual", "summary", "image_qa", "proofread"}


async def _recent_history(session_id: str) -> list[dict]:
    n = settings.HISTORY_TURNS * 2
    msgs = await col(C.MESSAGES).find({"session_id": session_id}).sort("created_at", -1).limit(n).to_list(None)
    return list(reversed(msgs))


async def handle(session: dict, question: str, options: dict | None = None, emit: Emit | None = None) -> dict:
    options = options or {}
    t0 = time.monotonic()
    visuals.user_is_asking()

    async def _emit(event: str, data: dict) -> None:
        if emit:
            try:
                await emit(event, data)
            except Exception:  # client disconnected etc.
                pass

    doc_ids = options.get("doc_ids") or session.get("doc_ids", [])
    all_ids = list(dict.fromkeys(doc_ids))
    docs_all = await col(C.DOCUMENTS).find({
        "_id": {"$in": all_ids}, "status": {"$ne": "deleting"},
        "project_id": {"$in": [None, session.get("project_id")]},  # project isolation
    }).to_list(None)
    docs = [d for d in docs_all if d.get("status") == "ready"]
    pending = [d["filename"] for d in docs_all if d.get("status") != "ready"]

    history_msgs = await _recent_history(session["_id"])
    user_msg = {"_id": new_id(), "session_id": session["_id"], "role": "user", "content": question,
                "created_at": now()}
    await col(C.MESSAGES).insert_one(user_msg)

    ctx = AgentContext(session=session, question=question, docs=docs, route=Route(), history=history_msgs,
                       memory_summary=session.get("memory_summary"), options=options, emit=_emit)
    await _emit("step", {"step": "routing"})
    stopped = False  # the user pressed Stop, which cancels this task
    try:
        forced = options.get("intent")
        if forced in AGENTS:
            ctx.route = router.rule_route(question)
            ctx.route.intent, ctx.route.routed_by = forced, "client"
        else:
            ctx.route = await router.route(ctx)
        ctx.route = router.validate(ctx.route, ctx)
    except asyncio.CancelledError:
        stopped = True
    except Exception:  # noqa: BLE001
        log.exception("routing failed")
        ctx.route = router.rule_route(question)
    if not stopped:
        await _emit("route", ctx.route.to_dict())

    intent = ctx.route.intent
    try:
        if stopped:
            raise asyncio.CancelledError
        if intent in NEEDS_DOCS and not docs:
            msg = ("No processed documents are attached to this session yet."
                   + (f" Still processing: {', '.join(pending)}." if pending else " Upload a document and add it to the session."))
            result = AgentResult(answer=msg)
        else:
            result = await AGENTS[intent](ctx)
    except asyncio.CancelledError:
        stopped = True
        result = AgentResult(answer=ctx.draft)  # keep what was shown; it is marked as unchecked
    except llm.LLMUnavailable as e:
        log.warning("LLM unavailable for intent %s: %s", intent, e)
        result = AgentResult(answer=LLM_DOWN_MESSAGE, warnings=[str(e)[:300]])
    except Exception as e:  # noqa: BLE001
        log.exception("agent %s failed", intent)
        result = AgentResult(answer="Something went wrong while answering. Please try again.",
                             warnings=[f"{type(e).__name__}: {str(e)[:200]}"])

    intent = ctx.route.intent  # an agent may have changed it (answered after all, or asked back)
    elapsed = round(time.monotonic() - t0, 2)
    assistant_msg = {
        "_id": new_id(), "session_id": session["_id"], "role": "assistant",
        "content": result.answer if result.store_response else None,
        "response_stored": result.store_response, "intent": intent, "reply_to": user_msg["_id"],
        "citations": result.citations if result.store_response else [],
        "meta": {"route": ctx.route.to_dict(), "models": result.models, "grounded": result.grounded,
                 "warnings": result.warnings, "elapsed_s": elapsed, "clarify": result.data.get("clarify"), "corrected": ctx.corrected, "stopped": stopped},
        "created_at": now(),
    }
    await col(C.MESSAGES).insert_one(assistant_msg)
    await col(C.SESSIONS).update_one({"_id": session["_id"]},
                                     {"$set": {"updated_at": now()}, "$inc": {"message_count": 2}})
    user_msg_intent = {"$set": {"intent": intent}}
    await col(C.MESSAGES).update_one({"_id": user_msg["_id"]}, user_msg_intent)
    asyncio.create_task(_maybe_compact(session["_id"]))

    return {
        "message_id": assistant_msg["_id"],
        "question_id": user_msg["_id"],
        "session_id": session["_id"],
        "intent": intent,
        "answer": result.answer,
        "citations": result.citations,
        "grounded": result.grounded,
        "warnings": result.warnings + ([f"Still processing: {', '.join(pending)}"] if pending else []),
        "data": result.data,
        "corrected": ctx.corrected,
        "stopped": stopped,
        "route": ctx.route.to_dict(),
        "models": result.models,
        "response_stored": result.store_response,
        "elapsed_s": elapsed,
    }


_compacting: set[str] = set()


async def _maybe_compact(session_id: str) -> None:
    """Fold older turns into a rolling session memory summary (long conversations)."""
    if session_id in _compacting:
        return
    _compacting.add(session_id)
    try:
        session = await col(C.SESSIONS).find_one({"_id": session_id})
        if not session:
            return
        keep = settings.HISTORY_TURNS * 2
        q: dict = {"session_id": session_id}
        if session.get("memory_upto"):
            q["created_at"] = {"$gt": session["memory_upto"]}
        newer = await col(C.MESSAGES).find(q).sort("created_at", 1).to_list(None)
        if len(newer) < settings.MEMORY_COMPACT_AFTER:
            return
        to_fold = newer[:-keep]
        lines = []
        for m in to_fold:
            c = m.get("content") or f"[{m.get('intent')} result]"
            lines.append(f"{m['role'].upper()}: {truncate_tokens(c, 200)}")
        prev = session.get("memory_summary") or ""
        res = await llm.chat(
            [{"role": "system", "content": "Maintain a compact memory of a conversation between a user and a document "
                                           "assistant: topics asked, key facts established, user preferences. Max 200 words."},
             {"role": "user", "content": f"EXISTING MEMORY:\n{prev or '(empty)'}\n\nNEW TURNS:\n{truncate_tokens(chr(10).join(lines), 3000)}"}],
            tier="fast", max_tokens=500,
        )
        await col(C.SESSIONS).update_one({"_id": session_id}, {"$set": {
            "memory_summary": res.text.strip(), "memory_upto": to_fold[-1]["created_at"]}})
    except Exception as e:  # noqa: BLE001
        log.info("memory compaction skipped: %s", e)
    finally:
        _compacting.discard(session_id)
