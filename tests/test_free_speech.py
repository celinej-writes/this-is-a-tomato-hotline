"""The 0원 speech path: Gemini listens, an Edge neural voice answers.

Nothing here touches the network. The Gemini endpoint is replaced by a fake
HTTP client, and the voice engines are patched at the module seam, so the tests
cover exactly what the live service does: payload shape, parsing, voice choice,
engine fallback, frame framing, and a whole media-stream turn.
"""

from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import speech as speech_module  # noqa: E402
from app.audio import FRAME_BYTES, pcm16_to_ulaw, ulaw_rms, ulaw_to_wav  # noqa: E402
from app.config import Settings  # noqa: E402
from app.engine import ConversationEngine  # noqa: E402
from app.llm import StubLLM  # noqa: E402
from app.media import MediaStreamSession  # noqa: E402
from app.persona import load_persona  # noqa: E402
from app.speech import (  # noqa: E402
    FreeSpeech,
    StubSpeech,
    build_speech,
    mp3_to_pcm8,
    _clean_for_tts,
    _pad_frames,
)
from app.store import Store  # noqa: E402

PERSONA_PATH = Path(__file__).resolve().parents[1] / "personas" / "dajung.json"

# 0.3 s of a 300 Hz tone, 24 kHz mono MP3 at 8 kbps — a stand-in for what
# edge-tts / gTTS return, small enough to keep in the test file.
TONE_MP3 = base64.b64decode(
    "SUQzBAAAAAAAIlRTU0UAAAAOAAADTGF2ZjYzLjEuMTAyAAAAAAAAAAAAAAD/84TAAAAAAAAAAAAASW5mbwAAAA8AAAAP"
    "AAACKABkZGRkZGRvb29vb29venp6enp6hYWFhYWFhZCQkJCQkJCbm5ubm5umpqampqamsrKysrKysr29vb29vcjIyMjIyM"
    "jT09PT09PT3t7e3t7e6enp6enp6fT09PT09PT///////8AAAAATGF2YzYzLjEuAAAAAAAAAAAAAAAAJANgAAAAAAAAAihD6Ei"
    "NAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAD/8xTEAAHAKsABQwABd3c9EQWHj4Uby+T/8xTEBANANswBjwABDTbBNH5GZrHb//3/"
    "8xTEAgLYMqQB2QAAWtJLi/yunZpbCtX/8xTEAQKYNqQABhIE2gKtxGSVtiwtte7/8xTEAQKQNqAABowENMX1DTD5GAhFlX"
    "j/8xTEAQKoNqQAAbIABxgwBqw5SRaf4nr/8xTEAQKYNqAAAbIAEjKx0iy7GLyLlUD/8xTEAQJYMqygAPIAnEMrG2ovXq4K1"
    "uj/8xTEAgJoNqgABhIECrEVBNzFj212FIj/8xTEAwJQMqQAALQAIeAg6pSWVXgWOED/8xTEBAJwMqgAAbIAHBhyknp93qZIV"
    "Af/8xTEBQJgNqgABgwEnLnHjsXzMvkHAvL/8xTEBgJgMrQBUwAAJ9ZqpbLlZPLHAAD/8xTEBwQQQrgBjwAAdYC65fOvNH0mV"
    "RP/8xTEAQB4AgihwAAC0ExBTUU0LjEgKGE="
)

LOUD = b"\x00" * 160  # mu-law near full scale


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None, text: str = ""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class FakeGemini:
    """Stands in for httpx.AsyncClient, recording every POST."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def __call__(self, *args, **kwargs):
        return _FakeClient(self)


class _FakeClient:
    def __init__(self, factory: FakeGemini):
        self.factory = factory

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, params=None, json=None, headers=None, **kwargs):
        self.factory.calls.append(
            {"url": url, "params": params, "json": json, "headers": headers or {}}
        )
        item = self.factory.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def gemini_answer(text: str) -> FakeResponse:
    return FakeResponse(
        200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    )


def free_settings(**overrides) -> Settings:
    base = dict(gemini_api_key="test-key", speech_provider="free")
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------------------
# Configuration and construction
# ---------------------------------------------------------------------------
def test_speech_ready_for_free_needs_only_the_gemini_key() -> None:
    assert free_settings().speech_ready() is True
    assert Settings(speech_provider="free", gemini_api_key="").speech_ready() is False


def test_build_speech_returns_the_free_provider() -> None:
    pipeline = build_speech(free_settings())
    assert isinstance(pipeline, FreeSpeech)
    assert pipeline.name == "free"


def test_build_speech_without_a_key_stays_safe() -> None:
    pipeline = build_speech(Settings(speech_provider="free", gemini_api_key=""))
    assert isinstance(pipeline, StubSpeech)


def test_default_model_is_the_free_lite_model() -> None:
    # gemini-2.5-flash is closed to new accounts; the default must not 404.
    assert Settings().llm_model == "gemini-3.1-flash-lite"
    assert Settings().gemini_stt_model == "gemini-3.1-flash-lite"


# ---------------------------------------------------------------------------
# Listening
# ---------------------------------------------------------------------------
def test_transcribe_sends_the_utterance_as_8k_inline_wav(monkeypatch) -> None:
    gemini = FakeGemini([gemini_answer(" I'm at chapter twelve. ")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)

    ulaw = pcm16_to_ulaw(b"\x00\x10" * 160)
    text = asyncio.run(FreeSpeech(free_settings()).transcribe(ulaw, "en-US"))

    assert text == "I'm at chapter twelve."
    call = gemini.calls[0]
    assert call["url"].endswith(":generateContent")
    assert "gemini-3.1-flash-lite" in call["url"]
    assert call["params"] is None
    # The key travels in a header; a query string would land in access logs.
    assert call["headers"] == {"x-goog-api-key": "test-key"}
    part = call["json"]["contents"][0]["parts"][1]
    wav = base64.b64decode(part["inline_data"]["data"])
    assert part["inline_data"]["mime_type"] == "audio/wav"
    assert wav == ulaw_to_wav(ulaw, rate=8000)
    assert call["json"]["generationConfig"]["temperature"] == 0


def test_transcribe_ignores_thinking_parts(monkeypatch) -> None:
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "internal reasoning", "thought": True},
                        {"text": "I'm reading from the back."},
                    ]
                }
            }
        ]
    }
    monkeypatch.setattr(
        speech_module.httpx, "AsyncClient", FakeGemini([FakeResponse(200, payload)])
    )
    text = asyncio.run(FreeSpeech(free_settings()).transcribe(LOUD * 10, "multi"))
    assert text == "I'm reading from the back."


def test_transcribe_returns_empty_for_silence_and_no_audio(monkeypatch) -> None:
    gemini = FakeGemini([gemini_answer("")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)
    speech = FreeSpeech(free_settings())

    assert asyncio.run(speech.transcribe(b"", "en-US")) == ""
    assert asyncio.run(speech.transcribe(LOUD * 10, "en-US")) == ""
    assert gemini.calls  # one request went out, the empty audio produced none


def test_transcribe_retries_once_on_a_transient_failure(monkeypatch) -> None:
    gemini = FakeGemini([FakeResponse(503, text="busy"), gemini_answer("Hello?")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)
    text = asyncio.run(FreeSpeech(free_settings()).transcribe(LOUD * 10, "en-US"))
    assert text == "Hello?"
    assert len(gemini.calls) == 2


def test_transcribe_gives_up_quietly(monkeypatch) -> None:
    gemini = FakeGemini([FakeResponse(400, text="bad model")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)
    assert asyncio.run(FreeSpeech(free_settings()).transcribe(LOUD * 10, "en-US")) == ""


def test_transcribe_without_a_key_does_not_call_out(monkeypatch) -> None:
    gemini = FakeGemini([gemini_answer("should not happen")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)
    speech = FreeSpeech(Settings(speech_provider="free", gemini_api_key=""))
    assert asyncio.run(speech.transcribe(LOUD * 10, "en-US")) == ""
    assert gemini.calls == []


# ---------------------------------------------------------------------------
# Speaking
# ---------------------------------------------------------------------------
def test_mp3_decodes_to_8k_pcm() -> None:
    pcm = mp3_to_pcm8(TONE_MP3)
    assert len(pcm) > 4000  # ~0.3 s at 8 kHz, 16-bit
    samples = memoryview(pcm).cast("h")
    assert max(max(samples), -min(samples)) > 1000


def test_synthesize_returns_whole_20ms_ulaw_frames(monkeypatch) -> None:
    seen: dict = {}

    async def fake_edge(text, voice, rate="+0%"):
        seen.update(text=text, voice=voice, rate=rate)
        return TONE_MP3

    monkeypatch.setattr(speech_module, "_edge_mp3", fake_edge)
    settings = free_settings()
    frames = asyncio.run(FreeSpeech(settings).synthesize("Hello there.", "en-US"))

    assert frames
    assert all(len(frame) == FRAME_BYTES for frame in frames)
    assert ulaw_rms(b"".join(frames)) > 100
    assert seen["voice"] == "en-US-AriaNeural"
    # the configured pace is what reaches edge-tts (default is a touch faster
    # than natural speed so a short reply does not run long)
    assert seen["rate"] == settings.free_tts_rate == "+8%"


def test_korean_sentences_use_the_korean_voice(monkeypatch) -> None:
    seen: dict = {}

    async def fake_edge(text, voice, rate="+0%"):
        seen["voice"] = voice
        return TONE_MP3

    monkeypatch.setattr(speech_module, "_edge_mp3", fake_edge)
    asyncio.run(FreeSpeech(free_settings()).synthesize("안녕, 나는 다정이야.", "en-US"))
    assert seen["voice"] == "ko-KR-SunHiNeural"


def test_a_configured_edge_voice_wins(monkeypatch) -> None:
    seen: dict = {}

    async def fake_edge(text, voice, rate="+0%"):
        seen["voice"] = voice
        return TONE_MP3

    monkeypatch.setattr(speech_module, "_edge_mp3", fake_edge)
    speech = FreeSpeech(free_settings(tts_voice="en-US-JennyNeural"))
    asyncio.run(speech.synthesize("Hello.", "en-US"))
    assert seen["voice"] == "en-US-JennyNeural"


def test_edge_failure_falls_back_to_gtts(monkeypatch) -> None:
    seen: dict = {}

    async def broken_edge(text, voice, rate="+0%"):
        raise RuntimeError("endpoint unreachable")

    async def fake_gtts(text, lang, timeout=20.0):
        seen.update(text=text, lang=lang)
        return TONE_MP3

    monkeypatch.setattr(speech_module, "_edge_mp3", broken_edge)
    monkeypatch.setattr(speech_module, "_gtts_mp3", fake_gtts)
    speech = FreeSpeech(free_settings())

    frames = asyncio.run(speech.synthesize("Hello there.", "en-US"))
    assert frames and all(len(frame) == FRAME_BYTES for frame in frames)
    assert speech.last_tts_engine == "gtts"
    assert seen["lang"] == "en"


def test_both_engines_failing_leaves_the_call_quiet(monkeypatch) -> None:
    async def broken_edge(text, voice, rate="+0%"):
        raise RuntimeError("down")

    async def broken_gtts(text, lang, timeout=20.0):
        raise RuntimeError("down too")

    monkeypatch.setattr(speech_module, "_edge_mp3", broken_edge)
    monkeypatch.setattr(speech_module, "_gtts_mp3", broken_gtts)
    assert asyncio.run(FreeSpeech(free_settings()).synthesize("Hello.", "en-US")) == []


def test_markup_is_stripped_before_speaking(monkeypatch) -> None:
    seen: dict = {}

    async def fake_edge(text, voice, rate="+0%"):
        seen["text"] = text
        return TONE_MP3

    monkeypatch.setattr(speech_module, "_edge_mp3", fake_edge)
    asyncio.run(FreeSpeech(free_settings()).synthesize("**Mm.** _Say that_ again?", "en-US"))
    assert seen["text"] == "Mm. Say that again?"


def test_pad_frames_fills_the_tail() -> None:
    frames = _pad_frames([b"\x00" * 160, b"\x7f" * 37])
    assert [len(frame) for frame in frames] == [160, 160]
    assert frames[1][37:] == b"\x7f" * 123


# ---------------------------------------------------------------------------
# A whole turn through the media bridge, with the free provider
# ---------------------------------------------------------------------------
def test_media_turn_listens_and_answers_through_free_speech(tmp_path, monkeypatch) -> None:
    async def fake_transcribe(settings, wav, language, hint="", relisten=""):
        assert wav.startswith(b"RIFF")
        return "I'm at chapter 20, reading from the back"

    async def fake_edge(text, voice, rate="+0%"):
        return TONE_MP3

    monkeypatch.setattr(speech_module, "gemini_transcribe", fake_transcribe)
    monkeypatch.setattr(speech_module, "_edge_mp3", fake_edge)

    settings = free_settings(media_energy_threshold=700, media_silence_ms=200)
    store = Store(tmp_path / "free.sqlite3")
    engine = ConversationEngine(
        store=store,
        persona=load_persona(PERSONA_PATH),
        llm=StubLLM(),
        settings=settings,
        phone="client:free",
    )
    sent: list[dict] = []

    async def send(payload):
        sent.append(payload)

    session = MediaStreamSession(
        send=send,
        engine=engine,
        speech=FreeSpeech(settings),
        settings=settings,
        phone="client:free",
    )

    async def go():
        await session.on_message(
            {
                "event": "start",
                "streamSid": "MZfree",
                "start": {
                    "streamSid": "MZfree",
                    "callSid": "CA_free",
                    "customParameters": {"caller": "client:free"},
                },
            }
        )
        for _ in range(200):  # let the greeting finish, as a caller would
            await session.on_message(
                {
                    "event": "media",
                    "streamSid": "MZfree",
                    "media": {"payload": base64.b64encode(b"\x7f" * 160).decode()},
                }
            )
        for _ in range(10):
            await session.on_message(
                {
                    "event": "media",
                    "streamSid": "MZfree",
                    "media": {"payload": base64.b64encode(LOUD).decode()},
                }
            )
        for _ in range(15):
            await session.on_message(
                {
                    "event": "media",
                    "streamSid": "MZfree",
                    "media": {"payload": base64.b64encode(b"\x7f" * 160).decode()},
                }
            )
        await session.wait_for_turn()

    asyncio.run(go())

    state = store.dump_reader("client:free", total=40)
    assert state["reader"]["progress_chapter"] == 20
    assert state["reader"]["reading_direction"] == "backward"
    heard = [item["text"] for item in session.transcripts if item["role"] == "user"]
    assert heard == ["I'm at chapter 20, reading from the back"]
    medias = [m for m in sent if m["event"] == "media"]
    # Two utterances came back as audio (the greeting and the answer), each
    # the 0.3 s fixture, in whole 20 ms frames.
    assert len(medias) >= 25
    assert all(len(base64.b64decode(m["media"]["payload"])) == FRAME_BYTES for m in medias)


# ---------------------------------------------------------------------------
# The language of the call
#
# A live call showed the failure this guards: "what are you doing?" was
# transcribed as '뭐 하고 있어요?' and "yeah" as '야.', so the character answered
# in Korean to an English caller. The transcript has to stay in the language
# that was spoken, and a short word is read in the language of the call.
# ---------------------------------------------------------------------------
def test_script_of_tells_the_languages_apart() -> None:
    assert speech_module.script_of("What are you doing?") == "en"
    assert speech_module.script_of("뭐 하고 있어요?") == "ko"
    assert speech_module.script_of("Chapter 3") == "en"
    assert speech_module.script_of("야.") == "ko"
    assert speech_module.script_of("3") == ""  # numbers say nothing
    assert speech_module.script_of("") == ""
    assert speech_module.script_of("I'm reading 3장") == ""  # mixed


def test_the_stt_prompt_forbids_translating_english_into_korean() -> None:
    prompt = speech_module._stt_prompt()
    assert "Never translate English into Korean" in prompt
    assert "never \"야\"" in prompt
    assert "return nothing at all" in prompt


def test_the_stt_prompt_carries_the_language_of_the_call() -> None:
    assert "has been speaking English" in speech_module._stt_prompt(hint="en")
    assert "has been speaking Korean" in speech_module._stt_prompt(hint="ko")
    # A relisten replaces the hint: it is an instruction, not a nudge.
    relisten = speech_module._stt_prompt(hint="ko", relisten="en")
    assert "This utterance is English" in relisten
    assert "has been speaking Korean" not in relisten


def test_transcribe_sends_the_language_hint(monkeypatch) -> None:
    gemini = FakeGemini([gemini_answer("What are you doing?")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)

    text = asyncio.run(
        FreeSpeech(free_settings()).transcribe(LOUD * 10, "multi", hint="en")
    )

    assert text == "What are you doing?"
    prompt = gemini.calls[0]["json"]["contents"][0]["parts"][0]["text"]
    assert "has been speaking English" in prompt


def test_a_short_transcript_in_the_wrong_script_is_relistened(monkeypatch) -> None:
    # The exact live failure: English in, Korean out.
    gemini = FakeGemini(
        [gemini_answer("뭐 하고 있어요?"), gemini_answer("What are you doing?")]
    )
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)

    text = asyncio.run(
        FreeSpeech(free_settings()).transcribe(LOUD * 10, "multi", hint="en")
    )

    assert text == "What are you doing?"
    assert len(gemini.calls) == 2
    relisten = gemini.calls[1]["json"]["contents"][0]["parts"][0]["text"]
    assert "Listen again" in relisten
    assert "no Korean" in relisten


def test_a_relisten_that_stays_korean_keeps_the_first_transcript(monkeypatch) -> None:
    gemini = FakeGemini([gemini_answer("야."), gemini_answer("어.")])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)

    text = asyncio.run(
        FreeSpeech(free_settings()).transcribe(LOUD * 10, "multi", hint="en")
    )

    assert text == "야."  # never left silent by a failed second opinion
    assert len(gemini.calls) == 2


def test_a_korean_sentence_is_never_relistened_into_english(monkeypatch) -> None:
    korean = "나 지금 삼 장까지 읽었어. 재밌더라."
    gemini = FakeGemini([gemini_answer(korean)])
    monkeypatch.setattr(speech_module.httpx, "AsyncClient", gemini)

    text = asyncio.run(
        FreeSpeech(free_settings()).transcribe(LOUD * 10, "multi", hint="en")
    )

    assert text == korean
    assert len(gemini.calls) == 1  # a whole sentence is not second-guessed


def test_the_language_of_the_last_turn_is_the_next_hint(tmp_path) -> None:
    class HintSpeech(StubSpeech):
        def __init__(self) -> None:
            super().__init__(["Hello.", "What are you doing?"])
            self.hints: list[str] = []

        async def transcribe(self, ulaw, language, hint=""):
            self.hints.append(hint)
            return await super().transcribe(ulaw, language, hint)

    speech = HintSpeech()
    settings = Settings()
    session = MediaStreamSession(
        send=_noop_send,
        engine=ConversationEngine(
            store=Store(tmp_path / "hint.sqlite3"),
            persona=load_persona(PERSONA_PATH),
            llm=StubLLM(),
            settings=settings,
            phone="client:hint",
        ),
        speech=speech,
        settings=settings,
        phone="client:hint",
    )

    asyncio.run(session._handle_audio_utterance(LOUD * 10))
    asyncio.run(session._handle_audio_utterance(LOUD * 10))

    assert speech.hints == ["", "en"]
    assert session.heard_language == "en"


async def _noop_send(payload):
    return None
