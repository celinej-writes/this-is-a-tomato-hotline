"""Speech in / speech out for the Media Streams path.

Twilio Media Streams hands us raw 8 kHz mu-law audio and expects raw 8 kHz
mu-law audio back; it does not transcribe or synthesize. This module is the
seam where a speech provider plugs in, with three implementations:

* ``StubSpeech`` — deterministic, no network, no key. Used by tests and by the
  offline simulator so the whole call path can be exercised for free.
* ``OpenAISpeech`` — transcription (``/audio/transcriptions``) and voice
  (``/audio/speech``); the returned PCM is resampled to 8 kHz and mu-law
  encoded for Twilio.
* ``FreeSpeech`` — the zero-cost path. Gemini (the same free key the model
  already uses) transcribes the caller, and Microsoft Edge neural voices
  (``edge-tts``, no key, no quota) speak the reply. gTTS is a second free
  engine if Edge's endpoint is unreachable from the host.

Any other vendor (ElevenLabs ``ulaw_8000``, Deepgram, Google) fits the same two
methods; nothing else in the app changes.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import re
import sys
from typing import Any, Protocol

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

try:  # optional at import time so the stub path never needs them
    import edge_tts  # type: ignore
    from gtts import gTTS  # type: ignore
    import miniaudio  # type: ignore
    _FREE_IMPORTS = True
    _FREE_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised only on a bare install
    edge_tts = None  # type: ignore
    gTTS = None  # type: ignore
    miniaudio = None  # type: ignore
    _FREE_IMPORTS = False
    _FREE_IMPORT_ERROR = str(exc)

logger = logging.getLogger("hotline.speech")

_LANGUAGE_CODES = {"en-us": "en", "en-gb": "en", "ko-kr": "ko", "ja-jp": "ja"}

# Edge neural voices used when TTS_VOICE is not itself an Edge voice name.
_EDGE_VOICES = {
    "en": "en-US-AriaNeural",
    "ko": "ko-KR-SunHiNeural",
    "ja": "ja-JP-NanamiNeural",
}
_HANGUL = re.compile(r"[\uac00-\ud7a3]")
_MARKUP = re.compile(r"[*_#`>~\[\]{}<>|\\]")

# Transcription is a pure formatting job: one line, no commentary, no answer.
# The model used to translate short English turns into Korean ("what are you
# doing?" came back as "뭐 하고 있어요?", "yeah" as "야"), and the character then
# answered in Korean because that is what she was shown. The instructions name
# that failure explicitly, and the language of the call is passed in as a hint.
_FREE_STT_PROMPT = (
    "You transcribe an 8 kHz telephone recording. Write exactly the words the "
    "caller says, in the language and the script they actually spoke, and "
    "nothing else.\n"
    "- English is written in English letters, word for word. Never translate "
    "English into Korean, and never write Korean characters for an English "
    "sound: someone saying \"what are you doing?\" is written \"what are you "
    "doing?\", and someone saying \"yeah\" is written \"yeah\", never \"야\".\n"
    "- Korean is written in Korean, as spoken. Never translate Korean into "
    "English.\n"
    "- Do not answer, summarise, explain or comment, and add no labels, "
    "quotation marks or speaker names.\n"
    "- If the recording holds only silence, noise, a cough or unintelligible "
    "sound, return nothing at all."
)

# The language this call has been running in, so a short word is not guessed
# from nothing. Never forces the language; it only settles an ambiguous one.
_STT_HINT_LINES = {
    "en": (
        "- On this call the caller has been speaking English. Keep English "
        "unless the audio is clearly Korean."
    ),
    "ko": (
        "- On this call the caller has been speaking Korean. Keep Korean "
        "unless the audio is clearly English."
    ),
}

# A second listen, used only when a transcript came back in the wrong script.
_STT_RELISTEN_LINES = {
    "en": (
        "Listen again. This utterance is English: write the English words you "
        "hear, in English letters only — no Korean words and no Korean "
        "characters."
    ),
    "ko": (
        "Listen again. This utterance is Korean: write the Korean words you "
        "hear, in Korean only — no English translation."
    ),
}

# Only a word or two can be a mislabelled short utterance ("야." for "yeah",
# "뭐 하고 있어요?" for "what are you doing?"). A longer transcript is a sentence
# in its own right, and a second listen forced into the other language could
# replace a genuine Korean sentence with romanised noise, so it stands.
_SHORT_TRANSCRIPT_CHARS = 16
_LATIN = re.compile(r"[A-Za-z]")


def script_of(text: str) -> str:
    """Which script a transcript is written in: ``en``, ``ko``, or ``""``.

    Mixed or unlettered text (numbers, "...") answers ``""`` — it says nothing
    about the language, so it is never used to judge one.
    """
    value = text or ""
    korean = bool(_HANGUL.search(value))
    latin = bool(_LATIN.search(value))
    if korean and not latin:
        return "ko"
    if latin and not korean:
        return "en"
    return ""


def _stt_prompt(hint: str = "", relisten: str = "") -> str:
    lines = [_FREE_STT_PROMPT]
    if relisten in _STT_RELISTEN_LINES:
        lines.append(_STT_RELISTEN_LINES[relisten])
    elif hint in _STT_HINT_LINES:
        lines.append(_STT_HINT_LINES[hint])
    return "\n".join(lines)


def _clean_for_tts(text: str) -> str:
    """Strip markdown that a voice would read out as noise, and cap the length."""
    value = _MARKUP.sub("", text or "")
    value = re.sub(r"\s+", " ", value).strip()
    return value[:1200]


def _pad_frames(frames: list[bytes], size: int = FRAME_BYTES) -> list[bytes]:
    """Twilio expects whole 20 ms frames; pad the tail with mu-law silence."""
    out: list[bytes] = []
    for frame in frames:
        if not frame:
            continue
        if len(frame) < size:
            frame = frame + b"\x7f" * (size - len(frame))
        out.append(frame)
    return out


def mp3_to_pcm8(mp3: bytes) -> bytes:
    """Decode MP3 (24 kHz or anything else) to 8 kHz mono 16-bit PCM."""
    if miniaudio is None:  # pragma: no cover
        raise RuntimeError(f"miniaudio unavailable: {_FREE_IMPORT_ERROR}")
    decoded = miniaudio.decode(
        mp3,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=SAMPLE_RATE,
    )
    samples = decoded.samples
    if sys.byteorder != "little":  # pragma: no cover - x86/ARM hosts are LE
        samples = samples[:]
        samples.byteswap()
    return samples.tobytes()


async def _edge_mp3(text: str, voice: str, rate: str = "+0%", timeout: float = 25.0) -> bytes:
    """One utterance through Microsoft's Edge read-aloud endpoint (free, keyless)."""
    if edge_tts is None:  # pragma: no cover
        raise RuntimeError(f"edge-tts unavailable: {_FREE_IMPORT_ERROR}")
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    buffer = bytearray()

    async def collect() -> None:
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                buffer.extend(chunk["data"])

    await asyncio.wait_for(collect(), timeout=timeout)
    if not buffer:
        raise RuntimeError("edge-tts returned no audio")
    return bytes(buffer)


def _gtts_mp3_sync(text: str, lang: str) -> bytes:
    if gTTS is None:  # pragma: no cover
        raise RuntimeError(f"gTTS unavailable: {_FREE_IMPORT_ERROR}")
    buffer = io.BytesIO()
    gTTS(text=text, lang=lang, slow=False).write_to_fp(buffer)
    return buffer.getvalue()


async def _gtts_mp3(text: str, lang: str, timeout: float = 20.0) -> bytes:
    return await asyncio.wait_for(
        asyncio.to_thread(_gtts_mp3_sync, text, lang), timeout=timeout
    )


def _gemini_text(payload: dict[str, Any]) -> str:
    """Pull the transcript out of a generateContent response."""
    for candidate in payload.get("candidates") or []:
        parts = (candidate.get("content") or {}).get("parts") or []
        chunks = [
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and not part.get("thought")
        ]
        text = "".join(chunks).strip()
        if text:
            return _tidy_transcript(text)
    return ""


def _tidy_transcript(text: str) -> str:
    value = text.strip().strip('"').strip()
    value = re.sub(r"\s+", " ", value)
    if value.lower() in {"(silence)", "[silence]", "(no speech)", "[no speech]", "none"}:
        return ""
    return value


async def gemini_transcribe(
    settings: Settings,
    wav: bytes,
    language: str,
    hint: str = "",
    relisten: str = "",
) -> str:
    """Speech-to-text through Gemini's inline-audio input (free tier)."""
    if not wav or not settings.gemini_api_key:
        return ""
    model = settings.gemini_stt_model or settings.llm_model
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    payload: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": _stt_prompt(hint, relisten)},
                    {
                        "inline_data": {
                            "mime_type": "audio/wav",
                            "data": base64.b64encode(wav).decode("ascii"),
                        }
                    },
                ],
            }
        ],
        # Room for the model's own thinking tokens, so a short transcript is
        # never cut off before it starts.
        "generationConfig": {"temperature": 0, "maxOutputTokens": 1024},
    }
    response = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.post(
                    url,
                    # Header, not ?key=…: query strings land in access logs.
                    headers={"x-goog-api-key": settings.gemini_api_key},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            logger.warning("stt request failed (%s)", exc)
            if attempt == 0:
                await asyncio.sleep(0.4)
                continue
            return ""
        if response.status_code < 300:
            return _gemini_text(response.json())
        if response.status_code in {429, 500, 502, 503, 504} and attempt == 0:
            await asyncio.sleep(0.6)
            continue
        logger.warning("stt failed %s: %s", response.status_code, response.text[:200])
        return ""
    return ""


def short_language(language: str | None, default: str = "en") -> str:
    code = (language or "").strip().lower()
    if not code:
        return default
    return _LANGUAGE_CODES.get(code, code.split("-")[0] or default)


class SpeechPipeline(Protocol):
    name: str

    async def transcribe(self, ulaw: bytes, language: str, hint: str = "") -> str: ...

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

    async def transcribe(self, ulaw: bytes, language: str, hint: str = "") -> str:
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


class FreeSpeech:
    """Zero-cost speech: Gemini listens, Edge neural voices answer.

    Both halves are free and keyless-or-free-key: the transcription reuses the
    ``GEMINI_API_KEY`` the model already runs on (inline WAV, ~1-2 s for a
    phone-length utterance) and the voice comes from ``edge-tts``, which needs
    no account at all. ``gTTS`` is a second free engine used when the Edge
    endpoint cannot be reached from the host, so a call is never left silent.
    """

    name = "free"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.last_tts_engine = ""

    # -- in --------------------------------------------------------------
    async def transcribe(self, ulaw: bytes, language: str, hint: str = "") -> str:
        if not ulaw:
            return ""
        wav = ulaw_to_wav(ulaw, rate=SAMPLE_RATE)
        try:
            text = await gemini_transcribe(self._settings, wav, language, hint=hint)
        except Exception:
            logger.exception("free transcription failed")
            return ""
        return await self._confirm_language(wav, language, text, hint)

    async def _confirm_language(
        self, wav: bytes, language: str, text: str, hint: str
    ) -> str:
        """Listen once more when a short transcript is in the other script.

        A caller who has been speaking English and says one word can come back
        as Korean ("yeah" → "야"). The second listen is asked for in the
        language the call has been running in, and replaces the transcript only
        when it actually returns that language; otherwise the first one stands.
        """
        expected = hint if hint in {"en", "ko"} else ""
        if not text or not expected:
            return text
        heard = script_of(text)
        if not heard or heard == expected or len(text) > _SHORT_TRANSCRIPT_CHARS:
            return text
        try:
            retry = await gemini_transcribe(
                self._settings, wav, language, relisten=expected
            )
        except Exception:
            logger.exception("relisten failed")
            return text
        if retry and script_of(retry) == expected:
            logger.info("heard %r, relistened as %r", text[:60], retry[:60])
            return retry
        logger.info("heard %r in the other language; kept it", text[:60])
        return text

    # -- out -------------------------------------------------------------
    def voice_for(self, text: str, language: str) -> str:
        configured = (self._settings.tts_voice or "").strip()
        if configured.lower().endswith("neural"):
            return configured
        if _HANGUL.search(text):
            return _EDGE_VOICES["ko"]
        return _EDGE_VOICES.get(short_language(language), _EDGE_VOICES["en"])

    async def synthesize(self, text: str, language: str) -> list[bytes]:
        spoken = _clean_for_tts(text)
        if not spoken:
            return []
        mp3 = await self._mp3(spoken, language)
        if not mp3:
            return []
        try:
            pcm = mp3_to_pcm8(mp3)
        except Exception:
            logger.exception("mp3 decode failed")
            return []
        if not pcm:
            return []
        return _pad_frames(frame_chunks(pcm16_to_ulaw(pcm), FRAME_BYTES))

    async def _mp3(self, text: str, language: str) -> bytes:
        """Fetch speech audio, preferring the configured engine."""
        voice = self.voice_for(text, language)
        lang = "ko" if _HANGUL.search(text) else short_language(language)
        if self._settings.free_tts_engine == "gtts":
            return await self._try(lambda: _gtts_mp3(text, lang), "gtts")
        audio = await self._try(
            lambda: _edge_mp3(text, voice, rate=self._settings.free_tts_rate), "edge"
        )
        if audio or not self._settings.free_tts_fallback:
            return audio
        logger.warning("edge-tts unavailable here; falling back to gTTS")
        return await self._try(lambda: _gtts_mp3(text, lang), "gtts")

    async def _try(self, factory, engine: str) -> bytes:
        try:
            audio = await factory()
        except Exception as exc:
            logger.warning("%s tts failed (%s)", engine, exc)
            return b""
        if audio:
            self.last_tts_engine = engine
        return audio


class OpenAISpeech:
    """Transcription + TTS through the OpenAI audio endpoints."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def _auth(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._settings.openai_api_key}"}

    async def transcribe(self, ulaw: bytes, language: str, hint: str = "") -> str:
        if not ulaw:
            return ""
        wav = ulaw_to_wav(ulaw, rate=SAMPLE_RATE)
        url = f"{self._settings.openai_base_url.rstrip('/')}/audio/transcriptions"
        data = {
            "model": self._settings.stt_model,
            "response_format": "json",
            "language": hint if hint in {"en", "ko"} else short_language(language),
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
    if provider == "free" and settings.gemini_api_key:
        return FreeSpeech(settings)
    if provider == "openai" and settings.openai_api_key:
        return OpenAISpeech(settings)
    if provider != "stub":
        logger.warning(
            "speech provider %s unavailable (no key); falling back to stub", provider
        )
    return StubSpeech()
