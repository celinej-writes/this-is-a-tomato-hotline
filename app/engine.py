"""The conversation itself, independent of how the audio arrives.

Both transports — Conversation Relay (WebSocket text tokens) and Media Streams
(mu-law audio in and out over WebRTC/PSTN) — run the same engine: reader state,
LLM tool loop, deterministic spoiler guard, memory, callbacks. Keeping it in one
place is what makes "she behaves the same on the phone and in the browser" true
rather than a claim.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .llm import LLM, LLMReply
from .persona import Persona, build_system_prompt
from .reading import (
    ReadingPosition,
    chapter_from_speech,
    direction_from_speech,
    normalize_direction,
)
from .speech import script_of
from .store import Reader, Store
from .tools import SmsSender, ToolContext, run_tool

logger = logging.getLogger("hotline.engine")

# A caller states their place; they also ask questions about chapters they have
# not reached. Only the first may move the reader's position.
_POSITION_CUE = re.compile(
    r"(i'?m (at|on|reading|up to)|i am (at|on|reading|up to)|i'?ve read|i have read"
    r"|i read (up )?to|read up to|up to chapter|just finished|finished chapter"
    r"|까지 읽|읽고 있|읽었|장이야|장이에요|장입니다)",
    re.I,
)


# If the model answers in the other language anyway, it is asked once more in
# the caller's language before that answer is spoken.
_LANGUAGE_NUDGES = {
    "en": (
        "THIS REPLY ONLY: the caller spoke English, so write the reply in English "
        "and use no Korean words or characters."
    ),
    "ko": (
        "THIS REPLY ONLY: the caller spoke Korean, so write the reply in Korean "
        "and do not answer in English."
    ),
}


@dataclass
class TurnResult:
    """What the character says back, and why it was changed if it was."""

    text: str = ""
    rule_id: str | None = None
    guard_reason: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class ConversationEngine:
    def __init__(
        self,
        *,
        store: Store,
        persona: Persona,
        llm: LLM,
        settings: Settings,
        phone: str,
        call_sid: str | None = None,
        sms_sender: SmsSender | None = None,
    ) -> None:
        self.store = store
        self.persona = persona
        self.llm = llm
        self.settings = settings
        self.phone = phone
        self.call_sid = call_sid
        self.sms_sender = sms_sender

        self.history: list[dict[str, Any]] = []
        self.turns = 0
        self.spoiler_blocks = 0
        self.blocked_rules: list[str] = []
        self.outbox: list[dict[str, str]] = []
        self.reader: Reader = store.get_or_create_reader(phone)
        self.memories: list[str] = store.list_memories(phone)
        self.was_new: bool | None = None
        self._call_id: int | None = None

    # -- lifecycle -------------------------------------------------------
    @property
    def position(self) -> ReadingPosition:
        return self.reader.position(self.persona.chapters_total)

    def begin(self) -> Reader:
        """Open the call row once and count it against the caller's history."""
        if self._call_id is not None:
            return self.reader
        self._call_id = self.store.start_call(self.phone, self.call_sid)
        self.was_new = self.reader.is_new
        self.store.update_reader(
            self.phone, return_calls=self.reader.return_calls + 1
        )
        self.refresh()
        return self.reader

    def greeting(self) -> str:
        """The greeting for this call, decided before the call was counted."""
        is_new = self.was_new if self.was_new is not None else self.reader.is_new
        return self.persona.greeting_for(self.reader, is_new=is_new)

    def refresh(self) -> Reader:
        self.reader = self.store.get_or_create_reader(self.phone)
        self.memories = self.store.list_memories(self.phone)
        return self.reader

    async def close(self, summary: str | None = None) -> None:
        if self._call_id is None:
            return
        self.store.end_call(self._call_id, self.turns, summary)

    # -- conversation ----------------------------------------------------
    def system_prompt(self) -> str:
        return build_system_prompt(
            self.persona,
            self.reader,
            self.memories,
            list(self.store.pending_callbacks(self.phone)),
            max_words=self.settings.max_reply_words,
        )

    def set_position(self, chapter: int, direction: str | None = None) -> ReadingPosition:
        fields: dict[str, Any] = {"progress_chapter": chapter}
        if direction:
            fields["reading_direction"] = normalize_direction(direction)
        self.store.update_reader(self.phone, **fields)
        self.refresh()
        return self.position

    def hear_position(self, text: str) -> bool:
        """Record a chapter/direction the caller stated, even if the model doesn't.

        The model still gets `set_progress` for nuance ("I'm on chapter twelve, the
        part in Busan"), but the demo must not depend on that call landing.
        """
        chapter = chapter_from_speech(text, self.persona.chapters_total)
        direction = direction_from_speech(text)
        if chapter is None and direction is None:
            return False
        if "?" in text or not _POSITION_CUE.search(text):
            # "What happens in chapter 30?" must not move the reader forward.
            return False
        return bool(
            self.set_position(
                chapter if chapter is not None else self.position.chapter,
                direction,
            )
        )

    async def respond(self, user_text: str) -> TurnResult:
        """One caller turn: LLM (+ tools) → spoiler guard → speakable text."""
        text = (user_text or "").strip()
        if not text:
            return TurnResult()
        self.history.append({"role": "user", "text": text})
        self.hear_position(text)

        reply = await self._reply_in_the_callers_language(text)
        result = TurnResult(text=reply.text)

        guard_text, fact, reason = self.persona.guard(reply.text, self.position)
        if reason is not None:
            self.spoiler_blocks += 1
            result.rule_id = fact.id if fact is not None else None
            result.guard_reason = reason
            result.text = guard_text
            self.blocked_rules.append(reason)
            logger.info("spoiler guard fired: %s", reason)
        if not result.text:
            return result

        self.history.append({"role": "assistant", "text": result.text})
        self.turns += 1
        return result

    async def _reply_in_the_callers_language(self, caller_text: str) -> LLMReply:
        """One reply, in the language the caller just used.

        The prompt says so, but a bilingual character can slip. Anything spoken
        back to someone who just spoke English has to be English, so a reply in
        the wrong script is asked for once more; if that also misses, the first
        answer stands rather than leaving the caller in silence.
        """
        reply = await self._run_with_tools()
        wanted = script_of(caller_text)
        heard = script_of(reply.text)
        if not wanted or heard in {"", wanted}:
            return reply
        logger.info(
            "reply came back in %s for a %s turn; asking once more in %s",
            heard,
            wanted,
            wanted,
        )
        retried = await self._run_with_tools(extra=_LANGUAGE_NUDGES[wanted])
        if retried.text and script_of(retried.text) in {"", wanted}:
            return retried
        return reply

    async def _run_with_tools(self, extra: str = "") -> LLMReply:
        system = self.system_prompt()
        if extra:
            system = f"{system}\n\n{extra}"
        utterance = next(
            (m.get("text", "") for m in reversed(self.history) if m.get("role") == "user"),
            "",
        )
        ctx = ToolContext(
            store=self.store,
            phone=self.phone,
            sms_sender=self.sms_sender,
            outbox=self.outbox,
            chapters_total=self.persona.chapters_total,
            utterance=utterance,
        )
        reply = LLMReply()
        for _ in range(max(1, self.settings.max_tool_rounds)):
            reply = await self.llm.reply(system, self.history)
            if not reply.tool_calls:
                return reply
            self.history.append(
                {
                    "role": "assistant",
                    "text": reply.text,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "name": call.name,
                            "args": call.args,
                            "signature": call.signature,
                        }
                        for call in reply.tool_calls
                    ],
                }
            )
            for call in reply.tool_calls:
                result = await run_tool(call.name, call.args, ctx)
                self.history.append(
                    {"role": "tool", "id": call.id, "name": call.name, "result": result}
                )
            # The model may have just moved the reader; keep the prompt current.
            self.refresh()
            system = self.system_prompt()
            if extra:
                system = f"{system}\n\n{extra}"
        return reply
