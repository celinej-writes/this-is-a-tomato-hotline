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
from app.media import (  # noqa: E402
    MediaStreamSession,
    parse_client_params,
    split_sentences,
)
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


def tone_frame(rms: int) -> bytes:
    """One 20 ms frame of a steady tone at (about) the given RMS."""
    amplitude = rms * math.sqrt(2)
    samples = [int(amplitude * math.sin(index / 3.0)) for index in range(160)]
    return pcm16_to_ulaw(struct.pack("<160h", *samples))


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
def make_session(
    tmp_path,
    script: list[str] | None = None,
    params: dict | None = None,
    speech: StubSpeech | None = None,
):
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
    speech = speech or StubSpeech(script)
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


def test_barge_in_waits_out_the_guard_and_needs_three_frames(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path)

    async def go():
        await session.on_message(start_message())
        # Two loud frames are not a voice cutting in.
        for message in audio_frames(voiced(2)):
            await session.on_message(message)
        assert session.barge_ins == 0
        # Three more, still inside her own first 400 ms: that is the speaker.
        for message in audio_frames(voiced(3)):
            await session.on_message(message)
        assert session.barge_ins == 0
        # Past the guard, a held loud voice does stop her.
        session._playback_started -= 1.0
        for message in audio_frames(voiced(3)):
            await session.on_message(message)
        assert session.barge_ins == 1

    asyncio.run(go())
    clears = [m for m in sent if m["event"] == "clear"]
    assert len(clears) == 1 and clears[0]["streamSid"] == "MZ1"
    assert session.barge_ins_ignored >= 5


def test_speaker_echo_never_barges_in(tmp_path) -> None:
    """The character's own voice at -12 dB leaking back is not the caller."""
    session, sent, speech, store = make_session(tmp_path)
    echo = tone_frame(618)
    assert 450 < ulaw_rms(echo) < 850  # matches the measured iPhone leak

    async def go():
        await session.on_message(start_message())
        for message in audio_frames([echo] * 300):  # 6 s of it
            await session.on_message(message)
        await session.wait_for_turn()

    asyncio.run(go())
    assert session.barge_ins == 0
    assert not [m for m in sent if m["event"] == "clear"]
    # and it is not mistaken for an utterance either
    assert speech.transcribed == []
    assert session.turns == 0


def test_a_real_voice_still_barges_in_at_telephone_level(tmp_path) -> None:
    session, sent, speech, store = make_session(tmp_path)
    voice = tone_frame(3621)  # the measured RMS of a real utterance

    async def go():
        await session.on_message(start_message())
        session._playback_started -= 1.0
        for message in audio_frames([voice] * 4):
            await session.on_message(message)

    asyncio.run(go())
    assert session.barge_ins == 1
    assert [m for m in sent if m["event"] == "clear"]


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


# ---------------------------------------------------------------------------
# Sentence-at-a-time speech
# ---------------------------------------------------------------------------
def test_split_sentences_keeps_every_character() -> None:
    assert split_sentences("Hello? ... Yes, this is Da-jung. Who is this?") == [
        "Hello?",
        "... Yes, this is Da-jung.",
        "Who is this?",
    ]
    assert split_sentences("안녕. 나는 지금 삼 장까지 읽었어! 재밌더라?") == [
        "안녕.",
        "나는 지금 삼 장까지 읽었어!",
        "재밌더라?",
    ]
    assert split_sentences("   ") == []
    long_text = "word " * 100
    pieces = split_sentences(long_text)
    assert "".join(pieces).replace(" ", "") == long_text.replace(" ", "")


class RecordingSpeech(StubSpeech):
    """A speech stub that records the order of synthesis and sending."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str]] = []
        self.gate = asyncio.Event()
        self.block_after_first = False

    async def synthesize(self, text: str, language: str) -> list[bytes]:
        self.events.append(("synth", text))
        if self.block_after_first and len([e for e in self.events if e[0] == "synth"]) > 1:
            await self.gate.wait()
        return await super().synthesize(text, language)


def test_first_sentence_is_sent_before_the_second_is_made(tmp_path) -> None:
    speech = RecordingSpeech()
    session, sent, _, store = make_session(tmp_path, speech=speech)

    async def send(payload):
        sent.append(payload)
        if payload["event"] == "media":
            speech.events.append(("send", ""))

    session._send = send

    async def go():
        session.stream_sid = "MZ1"
        await session.speak("First sentence here. Second one follows. Third one too.")

    asyncio.run(go())
    order = [kind for kind, _ in speech.events]
    assert order[0] == "synth" and speech.events[0][1] == "First sentence here."
    # audio leaves the server before the next sentence is synthesized
    assert "send" in order[1:3]
    assert order.index("send") < order.index("synth", 1)
    assert speech.spoken == [
        "First sentence here.",
        "Second one follows.",
        "Third one too.",
    ]
    assert session.turns == 1  # one reply, one turn — not one per sentence
    assert len([m for m in sent if m["event"] == "mark"]) == 1


def test_barge_in_stops_the_sentences_not_yet_made(tmp_path) -> None:
    speech = RecordingSpeech()
    speech.block_after_first = True
    session, sent, _, store = make_session(tmp_path, speech=speech)

    async def go():
        session.stream_sid = "MZ1"
        task = asyncio.create_task(session.speak("One. Two. Three."))
        for _ in range(50):
            await asyncio.sleep(0.01)
            if speech.spoken:
                break
        await session._barge_in()
        speech.gate.set()
        await task

    asyncio.run(go())
    assert speech.spoken == ["One.", "Two."] or speech.spoken == ["One."]
    # the third sentence is never made once the caller has cut in
    made = [payload for kind, payload in speech.events if kind == "synth"]
    assert made == ["One.", "Two."]
    assert [m for m in sent if m["event"] == "clear"]
    # she did start answering, so the interrupted reply still counts as one turn
    assert session.turns == 1


def test_utterance_during_a_turn_is_answered_next(tmp_path) -> None:
    class SlowSpeech(StubSpeech):
        def __init__(self) -> None:
            super().__init__(["I'm at chapter 20", "I'm at chapter 30"])
            self.gate = asyncio.Event()
            self.started = asyncio.Event()
            self.calls = 0

        async def transcribe(
            self, ulaw: bytes, language: str, hint: str = ""
        ) -> str:
            self.calls += 1
            if self.calls == 1:
                self.started.set()
                await self.gate.wait()
            return await super().transcribe(ulaw, language, hint)

    speech = SlowSpeech()
    session, sent, _, store = make_session(tmp_path, speech=speech)

    async def go():
        await session.on_message(start_message())
        for message in audio_frames(voiced(10) + silent(40)):
            await session.on_message(message)
        await speech.started.wait()
        # The caller says something else while the first turn is in flight.
        for message in audio_frames(voiced(10) + silent(40)):
            await session.on_message(message)
        assert len(session._pending) == 1
        speech.gate.set()
        await session.wait_for_turn()

    asyncio.run(go())
    assert speech.transcribed == ["I'm at chapter 20", "I'm at chapter 30"]
    assert session.turns == 2
    assert store.dump_reader("client:test", total=40)["reader"]["progress_chapter"] == 30


def test_close_ends_the_call_even_with_a_turn_in_flight(tmp_path) -> None:
    class StuckSpeech(StubSpeech):
        def __init__(self) -> None:
            super().__init__(["I'm at chapter 20"])
            self.gate = asyncio.Event()
            self.started = asyncio.Event()

        async def transcribe(
            self, ulaw: bytes, language: str, hint: str = ""
        ) -> str:
            self.started.set()
            await self.gate.wait()
            return ""

    speech = StuckSpeech()
    session, sent, _, store = make_session(tmp_path, speech=speech)

    async def go():
        await session.on_message(start_message())
        for message in audio_frames(voiced(10) + silent(40)):
            await session.on_message(message)
        await speech.started.wait()
        await session.close()  # no `stop` event, the socket just went away

    asyncio.run(go())
    assert session.closed
    calls = store.call_log(5)
    assert calls and calls[0]["ended_at"] is not None


def test_live_state_reports_what_was_heard_and_said(tmp_path) -> None:
    published: list[dict] = []
    store = Store(tmp_path / "live.sqlite3")
    persona = load_persona(PERSONA_PATH)
    settings = Settings()
    engine = ConversationEngine(
        store=store,
        persona=persona,
        llm=StubLLM(),
        settings=settings,
        phone="client:live",
    )

    async def send(payload):
        return None

    session = MediaStreamSession(
        send=send,
        engine=engine,
        speech=StubSpeech(["I'm at chapter 20"]),
        settings=settings,
        phone="client:live",
        on_state=published.append,
    )

    async def go():
        await session.on_message(start_message())
        for message in audio_frames(voiced(10) + silent(40)):
            await session.on_message(message)
        await session.wait_for_turn()

    asyncio.run(go())
    assert [state["status"] for state in published][:2] == ["speaking", "listening"]
    assert any(state["status"] == "thinking" for state in published)
    last = published[-1]
    assert last["heard"] == "I'm at chapter 20"
    assert last["said"] and last["turns"] == 1
    assert last["status"] == "listening"
    assert last["chapter"] == 20
