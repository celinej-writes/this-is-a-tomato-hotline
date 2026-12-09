"""Twilio Media Streams bridge — the WebRTC (and PSTN) voice path.

Why this exists: Conversation Relay is not included in a trial account, and the
hackathon demo has to run without a card. `<Connect><Stream>` (Media Streams) is
included, so a browser call through the Voice JS SDK can reach us on trial.

Wire format (both directions 8 kHz, 8-bit mu-law, base64, 20 ms frames):

    Twilio → us : connected, start (customParameters), media, mark, dtmf, stop
    us → Twilio : media {payload}, mark {name}, clear

The session does four things with that audio:

1. endpointing — energy-based voice activity detection turns a stream of frames
   into utterances (pre-roll, minimum speech, trailing silence, max length);
2. transcription — SpeechPipeline.transcribe();
3. reply — the same ConversationEngine as the Relay path, so persona, tools,
   memory and the spoiler guard are identical;
4. synthesis + barge-in — SpeechPipeline.synthesize() frames are pushed back;
   if the caller starts talking while audio is queued, we send `clear` so the
   character stops mid-sentence like a person would.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any, Awaitable, Callable

from .audio import FRAME_BYTES, FRAME_MS, ulaw_rms
from .config import Settings
from .engine import ConversationEngine
from .reading import normalize_direction
from .speech import SpeechPipeline

logger = logging.getLogger("hotline.media")

SendFn = Callable[[dict[str, Any]], Awaitable[None]]

PRE_ROLL_MS = 300


class MediaStreamSession:
    def __init__(
        self,
        *,
        send: SendFn,
        engine: ConversationEngine,
        speech: SpeechPipeline,
        settings: Settings,
        phone: str,
        call_sid: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        self._send = send
        self.engine = engine
        self.speech = speech
        self.settings = settings
        self.phone = phone
        self.call_sid = call_sid
        self.params = {str(k): str(v) for k, v in (params or {}).items()}

        self.stream_sid: str | None = None
        self.closed = False
        self.turns = 0
        self.barge_ins = 0
        self.transcripts: list[dict[str, str]] = []

        self._buffer = bytearray()
        self._speech_ms = 0
        self._silence_ms = 0
        self._playback_until = 0.0
        self._turn_task: asyncio.Task | None = None
        self._reply_index = 0

    # -- Twilio → us -----------------------------------------------------
    async def on_message(self, message: dict[str, Any]) -> None:
        event = message.get("event")
        if event == "connected":
            return
        if event == "start":
            start = message.get("start") or {}
            self.stream_sid = start.get("streamSid") or message.get("streamSid")
            self.call_sid = start.get("callSid") or self.call_sid
            self.params.update(
                {str(k): str(v) for k, v in (start.get("customParameters") or {}).items()}
            )
            await self._begin_call()
            return
        if event == "media":
            payload = (message.get("media") or {}).get("payload") or ""
            if payload:
                await self._on_audio(base64.b64decode(payload))
            return
        if event == "mark":
            # Playback of what we sent finished.
            self._playback_until = 0.0
            return
        if event == "dtmf":
            logger.info("dtmf %s", (message.get("dtmf") or {}).get("digit"))
            return
        if event == "stop":
            await self.close()
            return
        logger.debug("unhandled media event %s", event)

    async def _begin_call(self) -> None:
        chapter = self.params.get("chapter") or ""
        direction = self.params.get("direction") or ""
        if chapter.isdigit():
            self.engine.set_position(int(chapter), direction or None)
        self.engine.begin()
        self.engine.call_sid = self.call_sid or self.engine.call_sid
        logger.info(
            "media stream %s call %s from %s at %s",
            self.stream_sid,
            self.call_sid,
            self.phone,
            self.engine.position.describe(),
        )
        greeting = self.engine.greeting()
        if not self.engine.position.started:
            followup = self.engine.persona.opening_followup(
                self.engine.reader, is_new=self.engine.was_new
            )
            if followup:
                greeting = f"{greeting} {followup}"
        await self.speak(greeting, record=False)

    # -- audio in --------------------------------------------------------
    async def _on_audio(self, frame: bytes) -> None:
        if not frame:
            return
        level = ulaw_rms(frame)
        voiced = level >= self.settings.media_energy_threshold

        if voiced and time.monotonic() < self._playback_until:
            await self._barge_in()

        if voiced:
            self._speech_ms += FRAME_MS
            self._silence_ms = 0
            self._buffer.extend(frame)
        else:
            if self._speech_ms >= self.settings.media_min_speech_ms:
                self._silence_ms += FRAME_MS
                self._buffer.extend(frame)
            else:
                # Nothing said yet: keep only a short pre-roll.
                self._buffer.extend(frame)
                limit = int(PRE_ROLL_MS / FRAME_MS) * FRAME_BYTES
                if len(self._buffer) > limit:
                    del self._buffer[: len(self._buffer) - limit]

        too_long = self._speech_ms >= self.settings.media_max_utterance_ms
        if self._speech_ms >= self.settings.media_min_speech_ms and (
            self._silence_ms >= self.settings.media_silence_ms or too_long
        ):
            await self._endpoint()

    async def _endpoint(self) -> None:
        audio = bytes(self._buffer)
        speech_ms = self._speech_ms
        self._buffer.clear()
        self._speech_ms = 0
        self._silence_ms = 0
        if speech_ms < self.settings.media_min_speech_ms or not audio:
            return
        # A new utterance starts: don't let two turns overlap.
        if self._turn_task is not None and not self._turn_task.done():
            return
        self._turn_task = asyncio.create_task(self._handle_audio_utterance(audio))

    async def _handle_audio_utterance(self, audio: bytes) -> None:
        language = self.engine.persona.transcription_language
        try:
            text = await self.speech.transcribe(audio, language)
        except Exception:
            logger.exception("transcription failed")
            text = ""
        if not text:
            return
        self.transcripts.append({"role": "user", "text": text})
        try:
            result = await self.engine.respond(text)
        except Exception:
            # A provider hiccup must not end the call silently.
            logger.exception("reply failed for %r", text[:120])
            return
        if result.text:
            self.transcripts.append({"role": "character", "text": result.text})
            await self.speak(result.text)

    async def wait_for_turn(self) -> None:
        """Await the pending utterance turn (tests and the debug endpoint)."""
        task = self._turn_task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def handle_text(self, text: str) -> str:
        """A typed turn. Used by tests and by the page's text fallback."""
        self.transcripts.append({"role": "user", "text": text})
        result = await self.engine.respond(text)
        if result.text:
            self.transcripts.append({"role": "character", "text": result.text})
            await self.speak(result.text)
        return result.text

    # -- audio out -------------------------------------------------------
    async def speak(self, text: str, record: bool = True) -> None:
        if not text or not self.stream_sid:
            return
        try:
            frames = await self.speech.synthesize(text, self.engine.persona.tts_language)
        except Exception:
            logger.exception("synthesis failed")
            return
        if not frames:
            return
        total_bytes = sum(len(frame) for frame in frames)
        self._playback_until = time.monotonic() + total_bytes / 8000.0
        for frame in frames:
            if not frame:
                continue
            await self._send(
                {
                    "event": "media",
                    "streamSid": self.stream_sid,
                    "media": {"payload": base64.b64encode(frame).decode()},
                }
            )
        self._reply_index += 1
        await self._send(
            {
                "event": "mark",
                "streamSid": self.stream_sid,
                "mark": {"name": f"reply-{self._reply_index}"},
            }
        )
        if record:
            self.turns += 1

    async def _barge_in(self) -> None:
        self.barge_ins += 1
        self._playback_until = 0.0
        await self._send({"event": "clear", "streamSid": self.stream_sid})
        logger.info("barge-in on stream %s", self.stream_sid)

    async def close(self, summary: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        await self.engine.close(summary or f"{self.turns} turns")


def parse_client_params(raw: dict[str, Any]) -> dict[str, str]:
    """Normalise the direction/chapter knobs a browser sends with connect()."""
    params: dict[str, str] = {}
    for key in ("character", "direction", "chapter"):
        value = raw.get(key)
        if _is_empty(value):
            continue
        if key == "direction":
            params[key] = normalize_direction(value)
        else:
            params[key] = str(value)
    return params


def _is_empty(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {"", "none", "null"}
