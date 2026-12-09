"""Conversation Relay session handling.

One RelaySession exists per live call. It speaks the Conversation Relay
WebSocket protocol directly:

  Twilio -> app : setup, prompt, interrupt, dtmf, error
  app -> Twilio : {type: "text", token, last, interruptible}, {type: "end"}

Conversation Relay is the lowest-effort transport (Twilio does STT, turn
detection and TTS), but it is not part of a trial account's allowance. The demo
therefore defaults to the WebRTC + Media Streams path in app/media.py, which
runs on trial; this module stays as the upgrade path and keeps the same engine.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

from .config import Settings
from .engine import ConversationEngine
from .llm import LLM
from .persona import Persona
from .store import Store
from .tools import SmsSender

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
    """Transport adapter: Relay JSON in, Relay text tokens out."""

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
        self._persona = persona
        self.engine = ConversationEngine(
            store=store,
            persona=persona,
            llm=llm,
            settings=settings,
            phone=phone,
            call_sid=call_sid,
            sms_sender=sms_sender,
        )
        self.closed = False
        self._lock = asyncio.Lock()

    # -- views kept for the dashboard, simulator and tests ---------------
    @property
    def history(self) -> list[dict[str, Any]]:
        return self.engine.history

    @property
    def turns(self) -> int:
        return self.engine.turns

    @property
    def spoiler_blocks(self) -> int:
        return self.engine.spoiler_blocks

    @property
    def reader(self):
        return self.engine.reader

    @property
    def phone(self) -> str:
        return self.engine.phone

    # -- lifecycle -------------------------------------------------------
    async def close(self, summary: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        await self.engine.close(summary)

    # -- protocol --------------------------------------------------------
    async def on_message(self, message: dict[str, Any]) -> None:
        kind = message.get("type")
        if kind == "setup":
            self.engine.call_sid = message.get("callSid") or self.engine.call_sid
            if message.get("from"):
                self.engine.phone = message["from"]
            self.engine.begin()
            logger.info(
                "call %s from %s at %s",
                self.engine.call_sid,
                self.engine.phone,
                self.engine.position.describe(),
            )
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
        result = await self.engine.respond(text)
        if not result.text:
            return
        await self._speak(result.text)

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
