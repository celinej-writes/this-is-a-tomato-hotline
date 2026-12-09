"""Speech in / speech out for the Media Streams path.

Twilio Media Streams hands us raw 8 kHz mu-law audio and expects raw 8 kHz
mu-law audio back; it does not transcribe or synthesize. This module is the
seam where a speech provider plugs in, with two implementations:

* ``StubSpeech`` — deterministic, no network, no key. Used by tests and by the
  offline simulator so the whole call path can be exercised for free.
* ``OpenAISpeech`` — transcription (``/audio/transcriptions``) and voice
  (``/audio/speech``); the returned PCM is resampled to 8 kHz and mu-law
  encoded for Twilio.

Any other vendor (ElevenLabs ``ulaw_8000``, Deepgram, Google) fits the same two
methods; nothing else in the app changes.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol

import httpx

from .audio import (
    FRAME_BYTES,
    SAMPLE_RATE,
    frame_chunks,
    pcm16_to_ulaw,
    resample_pcm16,
    silence_ulaw,
    ulaw_to_wav,
)
from .config import Settings

logger = logging.getLogger("hotline.speech")

_LANGUAGE_CODES = {"en-us": "en", "en-gb": "en", "ko-kr": "ko", "ja-jp": "ja"}


def short_language(language: str | None, default: str = "en") -> str:
    code = (language or "").strip().lower()
    if not code:
        return default
    return _LANGUAGE_CODES.get(code, code.split("-")[0] or default)


class SpeechPipeline(Protocol):
    name: str

    async def transcribe(self, ulaw: bytes, language: str) -> str: ...

    async def synthesize(self, text: str, language: str) -> list[bytes]: ...


class StubSpeech:
    """Rule-based stand-in: returns the next scripted line, speaks silence.

    It keeps the timing and framing of a real provider (20 ms mu-law frames) so
    the Media Streams session, endpointing and barge-in are all exercised.
    """

    name = "stub"

    def __init__(self, script: list[str] | None = None) -> None:
        self.script = list(script or [])
        self.transcribed: list[str] = []
        self.spoken: list[str] = []

    async def transcribe(self, ulaw: bytes, language: str) -> str:
        if not ulaw:
            return ""
        text = self.script.pop(0) if self.script else ""
        if text:
            self.transcribed.append(text)
        return text

    async def synthesize(self, text: str, language: str) -> list[bytes]:
        self.spoken.append(text)
        await asyncio.sleep(0)
        milliseconds = max(400, min(15000, len(text) * 55))
        return frame_chunks(silence_ulaw(milliseconds), FRAME_BYTES)


class OpenAISpeech:
    """Transcription + TTS through the OpenAI audio endpoints."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._settings.openai_api_key}"}

    async def transcribe(self, ulaw: bytes, language: str) -> str:
        if not ulaw:
            return ""
        wav = ulaw_to_wav(ulaw, rate=SAMPLE_RATE)
        url = f"{self._settings.openai_base_url.rstrip('/')}/audio/transcriptions"
        data = {
            "model": self._settings.stt_model,
            "response_format": "json",
            "language": short_language(language),
        }
        files = {"file": ("utterance.wav", wav, "audio/wav")}
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(url, data=data, files=files, headers=self._auth)
        if response.status_code >= 300:
            logger.warning("stt failed %s: %s", response.status_code, response.text[:200])
            return ""
        return (response.json().get("text") or "").strip()

    async def synthesize(self, text: str, language: str) -> list[bytes]:
        if not text.strip():
            return []
        url = f"{self._settings.openai_base_url.rstrip('/')}/audio/speech"
        payload = {
            "model": self._settings.tts_model,
            "voice": self._settings.tts_voice,
            "input": text,
            "response_format": "pcm",  # 24 kHz, 16-bit, little-endian
            "speed": self._settings.openai_tts_speed,
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(url, json=payload, headers=self._auth)
        if response.status_code >= 300:
            logger.warning("tts failed %s: %s", response.status_code, response.text[:200])
            return []
        pcm24 = response.content
        pcm8 = resample_pcm16(pcm24, 24000, SAMPLE_RATE)
        return frame_chunks(pcm16_to_ulaw(pcm8), FRAME_BYTES)


def build_speech(settings: Settings) -> SpeechPipeline:
    provider = (settings.speech_provider or "stub").lower()
    if provider == "openai" and settings.openai_api_key:
        return OpenAISpeech(settings)
    if provider != "stub":
        logger.warning(
            "speech provider %s unavailable (no key); falling back to stub", provider
        )
    return StubSpeech()
