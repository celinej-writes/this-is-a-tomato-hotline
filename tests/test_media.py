"""Media Streams path: audio helpers, endpointing, barge-in, and the bridge.

Everything here runs with the stub speech provider, so it needs no Twilio
account, no API key and no network — the same guarantee as the text path.
"""

from __future__ import annotations

import asyncio
import base64
import math
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.audio import (  # noqa: E402
    pcm16_to_ulaw,
    pcm16_to_wav,
    resample_pcm16,
    rms_energy,
    ulaw_rms,
    ulaw_to_pcm16,
)
from app.config import Settings  # noqa: E402
from app.engine import ConversationEngine  # noqa: E402
from app.llm import StubLLM  # noqa: E402
from app.media import MediaStreamSession, parse_client_params  # noqa: E402
from app.persona import load_persona  # noqa: E402
from app.speech import StubSpeech  # noqa: E402
from app.store import Store  # noqa: E402

PERSONA_PATH = Path(__file__).resolve().parents[1] / "personas" / "dajung.json"

LOUD = b"\x00" * 160  # mu-law, near full scale
QUIET = b"\x7f" * 160  # mu-law, zero


def voiced(n: int = 10) -> list[bytes]:
    return [LOUD] * n


def silent(n: int = 40) -> list[bytes]:
    return [QUIET] * n


# ---------------------------------------------------------------------------
# Audio primitives
# ---------------------------------------------------------------------------
def test_ulaw_round_trip_keeps_the_signal() -> None:
    samples = [int(9000 * math.sin(i / 7.0)) for i in range(160)]
    pcm = struct.pack("<160h", *samples)
    decoded = ulaw_to_pcm16(pcm16_to_ulaw(pcm))
    assert len(decoded) == len(pcm)
    before, after = rms_energy(pcm), rms_energy(decoded)
    assert 0.75 < after / before < 1.25


def test_energy_separates_speech_from_silence() -> None:
    assert ulaw_rms(LOUD) > 10000
    assert ulaw_rms(QUIET) < 100


def test_resample_24k_to_8k() -> None:
    pcm = b"\x10\x00" * 2400  # 100 ms at 24 kHz
    out = resample_pcm16(pcm, 24000, 8000)
    assert len(out) // 2 == 800


def test_wav_wrapper() -> None:
    wav = pcm16_to_wav(b"\x00\x00" * 800)
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
def make_session(tmp_path, script: list[str] | None = None, params: dict | None = None):
    store = Store(tmp_path / "media.sqlite3")
    persona = load_persona(PERSONA_PATH)
    settings = Settings()
    engine = ConversationEngine(
        store=store,
        persona=persona,
        llm=StubLLM(),
        settings=settings,
        phone="client:test",
    )
    speech = StubSpeech(script)
    sent: list[dict] = []

    async def send(payload):
        sent.append(payload)

    session = MediaStreamSession(
        send=send,
        engine=engine,
        speech=speech,
        settings=settings,
        phone="client:test",
        params=params or {},
    )
    return session, sent, speech, store


def start_message(params: dict | None = None) -> dict:
    return {
        "event": "start",
        "streamSid": "MZ1",
        "start": {
            "streamSid": "MZ1",
            "callSid": "CA_web_1",
            "customParameters": {"caller": "client:test", **(params or {})},
        },
    }


def audio_frames(frames: list[bytes]) -> list[dict]:
    return [
        {"event": "media", "streamSid": "MZ1", "media": {"payload": base64.b64encode(frame).decode()}}
        for frame in frames
    ]


def test_start_applies_the_readers_position_and_speaks(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path)

    async def go():
        await session.on_message({"event": "connected"})
        await session.on_message(start_message({"direction": "backward", "chapter": "12"}))

    asyncio.run(go())
    state = store.dump_reader("client:test", total=40)
    assert state["reader"]["reading_direction"] == "backward"
    assert state["reader"]["progress_chapter"] == 12
    assert session.stream_sid == "MZ1"
    medias = [m for m in sent if m["event"] == "media"]
    assert medias and all(m["streamSid"] == "MZ1" for m in medias)
    assert any(m["event"] == "mark" for m in sent)
    # greeting is spoken before anyone says anything
    assert speech.spoken and speech.spoken[0].startswith("Hello?")
    assert session.turns == 0


def test_utterance_is_transcribed_and_answered(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path, script=["I'm at chapter 20"])

    async def go():
        await session.on_message(start_message({"direction": "forward", "chapter": "5"}))
        for message in audio_frames(voiced(10) + silent(40)):
            await session.on_message(message)
        await session.wait_for_turn()

    asyncio.run(go())
    assert speech.transcribed == ["I'm at chapter 20"]
    state = store.dump_reader("client:test", total=40)
    assert state["reader"]["progress_chapter"] == 20
    assert any("chapter 20" in line["text"] for line in session.transcripts)
    assert session.turns >= 1
    # every spoken reply is answered with media + a mark
    assert len([m for m in sent if m["event"] == "mark"]) >= 2


def test_short_noise_does_not_open_a_turn(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path, script=["hello"])

    async def go():
        await session.on_message(start_message())
        for message in audio_frames(voiced(2) + silent(40)):
            await session.on_message(message)
        await session.wait_for_turn()

    asyncio.run(go())
    assert speech.transcribed == []


def test_barge_in_clears_queued_audio(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path)

    async def go():
        await session.on_message(start_message())
        for message in audio_frames(voiced(3)):
            await session.on_message(message)

    asyncio.run(go())
    assert session.barge_ins == 1
    clears = [m for m in sent if m["event"] == "clear"]
    assert len(clears) == 1 and clears[0]["streamSid"] == "MZ1"


def test_typed_fallback_uses_the_same_engine(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path)

    async def go():
        await session.on_message(start_message())
        return await session.handle_text("I'm at chapter 7, reading from the back")

    reply = asyncio.run(go())
    state = store.dump_reader("client:test", total=40)
    assert state["reader"]["reading_direction"] == "backward"
    assert state["reader"]["progress_chapter"] == 7
    assert "from the back" in reply.lower()
    assert session.transcripts[-1]["role"] == "character"


def test_stop_closes_the_call(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path)

    async def go():
        await session.on_message(start_message())
        await session.on_message({"event": "stop"})

    asyncio.run(go())
    assert session.closed
    assert store.call_log(5)  # a call row exists


def test_parse_client_params() -> None:
    assert parse_client_params({"direction": "from the back", "chapter": "12"}) == {
        "direction": "backward",
        "chapter": "12",
    }
    assert parse_client_params({"chapter": "", "direction": "none"}) == {}
