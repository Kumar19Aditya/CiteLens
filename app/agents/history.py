"""Chat-history agent: answers questions about the conversation straight from MongoDB."""
from app.agents.base import LLM_DOWN_MESSAGE, AgentContext, AgentResult
from app.db.mongo import C, col
from app.services import llm
from app.utils.text import truncate_tokens


async def _all_messages(session_id: str) -> list[dict]:
    return await col(C.MESSAGES).find({"session_id": session_id}).sort("created_at", 1).to_list(None)


async def chat_history(ctx: AgentContext) -> AgentResult:
    msgs = await _all_messages(ctx.session["_id"])
    # drop the current question (already saved by the orchestrator)
    if msgs and msgs[-1]["role"] == "user" and msgs[-1]["content"] == ctx.question:
        msgs = msgs[:-1]
    questions = [m for m in msgs if m["role"] == "user"]
    if not questions:
        return AgentResult(answer="This session has no previous questions yet.", grounded=True)

    if ctx.route.history_mode == "list_questions":
        lines = [f"{i}. {m['content']}  _({m['created_at']:%Y-%m-%d %H:%M})_" for i, m in enumerate(questions, 1)]
        return AgentResult(answer=f"Your previous questions in **{ctx.session['name']}**:\n\n" + "\n".join(lines),
                           grounded=True, data={"questions": [m["content"] for m in questions]})

    transcript = []
    for m in msgs[-60:]:
        content = m.get("content")
        if content is None:
            content = f"[{m.get('intent')} result was not stored]"
        transcript.append(f"[{m['created_at']:%H:%M}] {m['role'].upper()}: {truncate_tokens(content, 250)}")
    try:
        res = await llm.chat(
            [{"role": "system", "content": "Answer the user's question about THIS conversation using only the transcript. "
                                           "If the transcript doesn't contain it, say so. Be concise."},
             {"role": "user", "content": f"TRANSCRIPT:\n{truncate_tokens(chr(10).join(transcript), 3500)}\n\nQUESTION: {ctx.question}"}],
            tier="fast", max_tokens=800, on_draft=ctx.show_draft,
        )
        return AgentResult(answer=res.text, models=[res.model], grounded=True)
    except llm.LLMUnavailable:
        lines = [f"{i}. {m['content']}" for i, m in enumerate(questions, 1)]
        return AgentResult(answer=f"{LLM_DOWN_MESSAGE}\n\nYour previous questions:\n" + "\n".join(lines))
