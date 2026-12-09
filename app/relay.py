"""Conversation Relay session handling.

One RelaySession exists per live call. It speaks the Conversation Relay
WebSocket protocol directly:

  Twilio -> app : setup, prompt, interrupt, dtmf, error
  app -> Twilio : {type: "text", token, last, interruptible}, {type: "end"}

The model never talks to Twilio directly; every reply is validated by the
spoiler guard before a single token is spoken.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Awaitable, Callable

from .config import Settings
from .llm import LLM, LLMReply
from .persona import Persona, apply_spoiler_guard, build_system_prompt
from .store import Store
from .tools import TOOL_SCHEMAS, SmsSender, ToolContext, run_tool

logger = logging.getLogger("hotline.relay")

SendFn = Callable[[dict[str, Any]], Awaitable[None]]
SPEECH_CHUNK = 90  # characters per text message sent to Twilio


def split_for_speech(text: str, size: int = SPEECH_CHUNK) -> list[str]:
    """Split a reply into speakable chunks without cutting mid-word."""
    words = text.split()
    chunks: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) > size and current:
            chunks.append(current + " ")
            current = word
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks or [""]


class RelaySession:
    def __init__(
        self,
        *,
        send: SendFn,
        store: Store,
        persona: Persona,
        llm: LLM,
        settings: Settings,
        phone: str,
        call_sid: str | None = None,
        sms_sender: SmsSender | None = None,
    ) -> None:
        self._send = send
        self._store = store
        self._persona = persona
        self._llm = llm
        self._settings = settings
        self._phone = phone
        self._call_sid = call_sid
        self._sms_sender = sms_sender

        self.history: list[dict[str, Any]] = []
        self.turns = 0
        self.closed = False
        self.spoiler_blocks = 0
        self._call_id: int | None = None
        self._outbox: list[dict[str, str]] = []
        self._lock = asyncio.Lock()

        self.reader = store.get_or_create_reader(phone)
        self.memories = store.list_memories(phone)

    # -- lifecycle -------------------------------------------------------
    def _system_prompt(self) -> str:
        return build_system_prompt(
            self._persona,
            self.reader,
            self.memories,
            list(self._store.pending_callbacks(self._phone)),
        )

    def _start_call(self) -> None:
        if self._call_id is None:
            self._call_id = self._store.start_call(self._phone, self._call_sid)
            if not self.reader.is_new:
                self._store.update_reader(
                    self._phone, return_calls=self.reader.return_calls + 1
                )
                self.reader = self._store.get_or_create_reader(self._phone)

    async def close(self, summary: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        if self._call_id is not None:
            self._store.end_call(self._call_id, self.turns, summary)

    # -- protocol --------------------------------------------------------
    async def on_message(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "setup":
            self._call_sid = message.get("callSid") or self._call_sid
            self._phone = message.get("from") or self._phone
            self._start_call()
            logger.info("call %s from %s", self._call_sid, self._phone)
            return
        if kind == "prompt":
            if not message.get("last"):
                return  # partial transcript; wait for the end of the turn
            text = (message.get("voicePrompt") or "").strip()
            if not text:
                return
            async with self._lock:
                await self._handle_user_turn(text)
            return
        if kind == "interrupt":
            heard = message.get("utteranceUntilInterrupt") or ""
            if self.history and self.history[-1].get("role") == "assistant":
                self.history[-1]["interrupted_after"] = heard
            return
        if kind == "error":
            logger.warning("relay error: %s", message.get("description"))
            return
        if kind == "dtmf":
            logger.info("dtmf %s", message.get("digit"))
            return
        logger.debug("unhandled relay message %s", kind)

    async def _handle_user_turn(self, text: str) -> None:
        self.history.append({"role": "user", "text": text})
        reply = await self._run_with_tools()
        if not reply.text:
            return
        safe_text, blocked = apply_spoiler_guard(
            self._persona, reply.text, self.reader.progress_chapter
        )
        if blocked is not None:
            self.spoiler_blocks += 1
            logger.info("spoiler rule %s fired", blocked.id)
        self.history.append({"role": "assistant", "text": safe_text})
        self.turns += 1
        await self._speak(safe_text)

    async def _run_with_tools(self) -> LLMReply:
        system = self._system_prompt()
        ctx = ToolContext(
            store=self._store,
            phone=self._phone,
            sms_sender=self._sms_sender,
            outbox=self._outbox,
        )
        reply = LLMReply()
        for _ in range(max(1, self._settings.max_tool_rounds)):
            reply = await self._llm.reply(system, self.history)
            if not reply.tool_calls:
                return reply
            self.history.append(
                {
                    "role": "assistant",
                    "text": reply.text,
                    "tool_calls": [
                        {"id": call.id, "name": call.name, "args": call.args}
                        for call in reply.tool_calls
                    ],
                }
            )
            for call in reply.tool_calls:
                result = await run_tool(call.name, call.args, ctx)
                self.history.append(
                    {"role": "tool", "id": call.id, "name": call.name, "result": result}
                )
            # keep the prompt current: the model may have just changed progress
            self.reader = self._store.get_or_create_reader(self._phone)
            self.memories = self._store.list_memories(self._phone)
            system = self._system_prompt()
        return reply

    async def _speak(self, text: str) -> None:
        chunks = split_for_speech(text)
        for index, chunk in enumerate(chunks):
            await self._send(
                {
                    "type": "text",
                    "token": chunk,
                    "last": index == len(chunks) - 1,
                    "interruptible": True,
                }
            )

    async def say(self, text: str) -> None:
        """Speak something the model did not produce (errors, goodbyes)."""
        await self._speak(text)


def normalize_phone(raw: str | None) -> str:
    digits = re.sub(r"[^0-9+]", "", raw or "")
    return digits or "unknown"
