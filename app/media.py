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
4. synthesis + barge-in — SpeechPipeline.synthesize() is called one sentence at a
   time, so the first words leave as soon as they exist; if the caller really
   does cut in while audio is queued, we send `clear` so the character stops
   mid-sentence like a person would.

Two guards keep the phone from talking to itself. A call on a speaker leaks the
character's own voice back into the microphone at roughly -12 dB (measured RMS
618, against a real voice at 3,621), so the energy threshold sits above that
leak, and a barge-in has to clear its own higher threshold for three frames in
a row once the first 400 ms of playback has passed.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import struct
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from .audio import FRAME_BYTES, FRAME_MS, ulaw_rms, ulaw_to_pcm16
from .config import Settings
from .engine import ConversationEngine
from .reading import normalize_direction
from .speech import SpeechPipeline, script_of

logger = logging.getLogger("hotline.media")

SendFn = Callable[[dict[str, Any]], Awaitable[None]]
StateFn = Callable[[dict[str, Any]], None]

PRE_ROLL_MS = 300

# A sentence ends at . ? or ! followed by a space (Korean and Japanese marks
# included), which is what lets the first sentence be spoken while the rest of
# the reply is still being synthesized. A period that is part of an ellipsis
# (... or ..) is not a sentence end.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?。？！…])(?<!\.\.)\s+")
# Anything this long without a break is spoken as its own chunk.
_MAX_SENTENCE_CHARS = 220


def split_sentences(text: str) -> list[str]:
    """Cut a reply into speakable pieces, keeping every character."""
    value = (text or "").strip()
    if not value:
        return []
    pieces: list[str] = []
    for part in _SENTENCE_BREAK.split(value):
        part = part.strip()
        while len(part) > _MAX_SENTENCE_CHARS:
            cut = part.rfind(" ", 0, _MAX_SENTENCE_CHARS)
            cut = cut if cut > 0 else _MAX_SENTENCE_CHARS
            pieces.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            pieces.append(part)
    return pieces


def peak_and_mean(ulaw: bytes) -> tuple[int, int]:
    """Peak and RMS of a mu-law buffer, for the "was that even a voice" log."""
    pcm = ulaw_to_pcm16(ulaw)
    count = len(pcm) // 2
    if count == 0:
        return 0, 0
    samples = struct.unpack("<%dh" % count, pcm[: count * 2])
    peak = max(max(samples), -min(samples))
    total = 0
    for sample in samples:
        total += sample * sample
    return peak, int((total / count) ** 0.5)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        on_state: StateFn | None = None,
    ) -> None:
        self._send = send
        self.engine = engine
        self.speech = speech
        self.settings = settings
        self.phone = phone
        self.call_sid = call_sid
        self.params = {str(k): str(v) for k, v in (params or {}).items()}
        self._on_state = on_state

        self.stream_sid: str | None = None
        self.closed = False
        self.turns = 0
        self.barge_ins = 0
        self.barge_ins_ignored = 0
        self.transcripts: list[dict[str, str]] = []
        # Script of the last thing understood ("en" / "ko" / ""): it decides
        # how a short, ambiguous next word is read, and what she answers in.
        self.heard_language = ""

        self._buffer = bytearray()
        self._speech_ms = 0
        self._silence_ms = 0
        self._playback_until = 0.0
        self._playback_started = 0.0
        self._loud_streak = 0
        self._barge_generation = 0
        self._reply_index = 0
        self._turn_task: asyncio.Task | None = None
        self._pending: list[bytes] = []

        # What the browser page polls while the call is up.
        self.live: dict[str, Any] = {
            "status": "idle",
            "heard": "",
            "said": "",
            "turns": 0,
            "barge_ins": 0,
            "chapter": 0,
            "direction": "forward",
            "started_at": None,
            "updated_at": None,
        }

    # -- state for the page ----------------------------------------------
    def _publish(self, **fields: Any) -> None:
        """Record what just happened and hand it to the /demo/live registry."""
        self.live.update(fields)
        self.live["turns"] = self.turns
        self.live["barge_ins"] = self.barge_ins
        self.live["chapter"] = self.engine.position.chapter
        self.live["direction"] = self.engine.position.direction
        self.live["updated_at"] = _now_iso()
        if self._on_state is not None:
            try:
                self._on_state(dict(self.live))
            except Exception:  # a broken page must never break the call
                logger.exception("live state publish failed")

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
            self._playback_started = 0.0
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
        self._publish(status="speaking", started_at=_now_iso())
        await self.speak(greeting, record=False)
        self._publish(status="listening")

    # -- audio in --------------------------------------------------------
    async def _on_audio(self, frame: bytes) -> None:
        if not frame:
            return
        level = ulaw_rms(frame)
        voiced = level >= self.settings.media_energy_threshold

        if level >= self.settings.barge_in_threshold:
            self._loud_streak += 1
        else:
            self._loud_streak = 0

        if voiced and time.monotonic() < self._playback_until:
            await self._maybe_barge_in(level)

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

    async def _maybe_barge_in(self, level: int) -> None:
        """Stop the character only when a real voice cuts in."""
        now = time.monotonic()
        guard = self.settings.barge_in_guard_ms / 1000.0
        if self._playback_started and now - self._playback_started < guard:
            # Still inside her own first 400 ms: this is the speaker leaking.
            self.barge_ins_ignored += 1
            return
        if level < self.settings.barge_in_threshold:
            self.barge_ins_ignored += 1
            return
        if self._loud_streak < max(1, self.settings.barge_in_frames):
            self.barge_ins_ignored += 1
            return
        await self._barge_in()

    async def _endpoint(self) -> None:
        audio = bytes(self._buffer)
        speech_ms = self._speech_ms
        self._buffer.clear()
        self._speech_ms = 0
        self._silence_ms = 0
        if speech_ms < self.settings.media_min_speech_ms or not audio:
            return
        if self._turn_task is not None and not self._turn_task.done():
            # Never drop what the caller just said; run it after this turn.
            peak, mean = peak_and_mean(audio)
            logger.info(
                "utterance %.2fs peak=%d mean=%d queued behind the running turn",
                len(audio) / 8000.0,
                peak,
                mean,
            )
            self._pending.append(audio)
            return
        self._turn_task = asyncio.create_task(self._run_turns(audio))

    async def _run_turns(self, audio: bytes) -> None:
        """One utterance, then whatever arrived while it was being answered."""
        current: bytes | None = audio
        while current is not None:
            await self._handle_audio_utterance(current)
            current = self._pending.pop(0) if self._pending else None

    async def _handle_audio_utterance(self, audio: bytes) -> None:
        peak, mean = peak_and_mean(audio)
        logger.info(
            "utterance %.2fs peak=%d mean=%d",
            len(audio) / 8000.0,
            peak,
            mean,
        )
        self._publish(status="thinking")
        language = self.engine.persona.transcription_language
        try:
            text = await self.speech.transcribe(
                audio, language, hint=self.heard_language
            )
        except Exception:
            logger.exception("transcription failed")
            text = ""
        if not text:
            logger.info("heard nothing in that utterance")
            self._publish(status="listening")
            return
        heard_language = script_of(text)
        logger.info("heard %r (%s)", text[:200], heard_language or "script?")
        if heard_language:
            self.heard_language = heard_language
        self.transcripts.append({"role": "user", "text": text})
        self._publish(status="thinking", heard=text)
        try:
            result = await self.engine.respond(text)
        except Exception:
            # A provider hiccup must not end the call silently.
            logger.exception("reply failed for %r", text[:120])
            self._publish(status="listening")
            return
        if result.text:
            logger.info("said %r", result.text[:200])
            self.transcripts.append({"role": "character", "text": result.text})
            self._publish(status="speaking", said=result.text)
            await self.speak(result.text)
        self._publish(status="listening")

    async def wait_for_turn(self) -> None:
        """Await the pending utterance turn (tests and the debug endpoint)."""
        task = self._turn_task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def handle_text(self, text: str) -> str:
        """A typed turn. Used by tests and by the page's text fallback."""
        self.transcripts.append({"role": "user", "text": text})
        if script_of(text):
            self.heard_language = script_of(text)
        self._publish(status="thinking", heard=text)
        result = await self.engine.respond(text)
        if result.text:
            self.transcripts.append({"role": "character", "text": result.text})
            self._publish(status="speaking", said=result.text)
            await self.speak(result.text)
        self._publish(status="listening")
        return result.text

    # -- audio out -------------------------------------------------------
    async def speak(self, text: str, record: bool = True) -> None:
        """Synthesize and send one reply, a sentence at a time.

        The first sentence is sent the moment it is ready, so the caller hears
        the character start talking instead of waiting out the whole reply. A
        barge-in stops the remaining sentences from being made at all.
        """
        if not text or not self.stream_sid:
            return
        sentences = split_sentences(text)
        generation = self._barge_generation
        played = 0
        for index, sentence in enumerate(sentences):
            if generation != self._barge_generation:
                logger.info(
                    "reply cut short by barge-in after %d/%d sentences",
                    index,
                    len(sentences),
                )
                break
            try:
                frames = await self.speech.synthesize(
                    sentence, self.engine.persona.tts_language
                )
            except Exception:
                logger.exception("synthesis failed for %r", sentence[:80])
                continue
            if generation != self._barge_generation:
                break
            if not frames:
                continue
            await self._play(frames)
            played += 1
        if not played:
            return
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

    async def _play(self, frames: list[bytes]) -> None:
        """Queue frames on the stream and keep the playback clock honest."""
        now = time.monotonic()
        if self._playback_until <= now:
            # Nothing is playing: this is where a reply (and its echo) begins.
            self._playback_started = now
        queued = 0
        for frame in frames:
            if not frame:
                continue
            queued += len(frame)
            await self._send(
                {
                    "event": "media",
                    "streamSid": self.stream_sid,
                    "media": {"payload": base64.b64encode(frame).decode()},
                }
            )
        if queued:
            self._playback_until = max(
                self._playback_until, time.monotonic() + queued / 8000.0
            )

    async def _barge_in(self) -> None:
        self.barge_ins += 1
        self._barge_generation += 1
        self._loud_streak = 0
        self._playback_until = 0.0
        self._playback_started = 0.0
        logger.info("barge-in on stream %s", self.stream_sid)
        await self._send({"event": "clear", "streamSid": self.stream_sid})
        self._publish(status="listening")

    async def close(self, summary: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        task = self._turn_task
        if task is not None and not task.done():
            logger.info("closing stream %s with a turn in flight", self.stream_sid)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("in-flight turn failed while closing")
        self._pending.clear()
        await self.engine.close(summary or f"{self.turns} turns")
        logger.info(
            "media stream %s closed: %d turns, %d barge-ins (%d ignored)",
            self.stream_sid,
            self.turns,
            self.barge_ins,
            self.barge_ins_ignored,
        )
        self._publish(status="ended")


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
