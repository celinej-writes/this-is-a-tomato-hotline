"""Tools the character can call in the middle of a live call.

Schemas are kept in a provider-neutral shape and converted per model provider
in llm.py. Every tool writes to the same SQLite store, which is what makes the
"she remembers you next time" promise real rather than scripted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .store import Store

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_reader_state",
        "description": (
            "Read where this reader is in the book and what the character remembers "
            "about them. Use it when the caller mentions a chapter or refers to an "
            "earlier call."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "set_progress",
        "description": (
            "Record the chapter the reader says they have reached. Call this only "
            "after the caller states their progress."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chapter": {
                    "type": "integer",
                    "description": "Chapter number the reader has reached (1-24).",
                }
            },
            "required": ["chapter"],
        },
    },
    {
        "name": "remember",
        "description": (
            "Store one short fact about the caller to bring up in a future call "
            "(their name, what they do, something that moved them)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "fact": {
                    "type": "string",
                    "description": "One short sentence in the character's own words.",
                }
            },
            "required": ["fact"],
        },
    },
    {
        "name": "promise_callback",
        "description": (
            "Promise to call the reader back at a later time and schedule the real "
            "outbound call. Use when the reader says they will keep reading or asks "
            "for a call later."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "minutes": {
                    "type": "integer",
                    "description": "How many minutes from now to call back (1-1440).",
                },
                "topic": {
                    "type": "string",
                    "description": "What the callback is about, in a few words.",
                },
            },
            "required": ["minutes"],
        },
    },
    {
        "name": "send_followup_text",
        "description": (
            "Send the caller a text message after the call, for example a link to a "
            "chapter or to the author's page."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Text message body."},
                "url": {"type": "string", "description": "Optional link to include."},
            },
            "required": ["message"],
        },
    },
]

SmsSender = Callable[[str, str], Awaitable[bool]]


@dataclass
class ToolContext:
    store: Store
    phone: str
    sms_sender: SmsSender | None = None
    outbox: list[dict[str, str]] | None = None


async def run_tool(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    """Execute one tool call and return a JSON-serialisable result."""
    if name == "get_reader_state":
        return ctx.store.dump_reader(ctx.phone)

    if name == "set_progress":
        chapter = int(args.get("chapter") or 0)
        chapter = max(0, chapter)
        reader = ctx.store.update_reader(ctx.phone, progress_chapter=chapter)
        return {"ok": True, "progress_chapter": reader.progress_chapter}

    if name == "remember":
        fact = (args.get("fact") or "").strip()
        if not fact:
            return {"ok": False, "error": "empty fact"}
        ctx.store.add_memory(ctx.phone, fact[:280])
        return {"ok": True, "remembered": fact[:280]}

    if name == "promise_callback":
        minutes = int(args.get("minutes") or 0)
        topic = (args.get("topic") or "").strip()
        due = ctx.store.schedule_callback(ctx.phone, minutes, topic)
        return {"ok": True, "callback_due_at": due, "topic": topic}

    if name == "send_followup_text":
        message = (args.get("message") or "").strip()
        url = (args.get("url") or "").strip()
        body = f"{message} {url}".strip()
        sent = False
        if ctx.sms_sender is not None and body:
            sent = await ctx.sms_sender(ctx.phone, body)
        if ctx.outbox is not None:
            ctx.outbox.append({"to": ctx.phone, "body": body, "sent": str(sent)})
        return {"ok": True, "sent": sent}

    return {"ok": False, "error": f"unknown tool {name}"}


def result_to_text(result: dict[str, Any]) -> str:
    return json.dumps(result, ensure_ascii=False)
