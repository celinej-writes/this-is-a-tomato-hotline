"""End-to-end checks that run without Twilio, an API key, or the network.

    pip install -r requirements-dev.txt
    pytest -q
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.engine import ConversationEngine  # noqa: E402
from app.llm import LLMReply, StubLLM  # noqa: E402
from app.main import twilio_signature, valid_signature  # noqa: E402
from app.persona import (  # noqa: E402
    Persona,
    apply_spoiler_guard,
    build_system_prompt,
    load_persona,
)
from app.reading import (  # noqa: E402
    BACKWARD,
    FORWARD,
    ReadingPosition,
    chapter_from_speech,
    direction_from_speech,
)
from app.relay import RelaySession, split_for_speech  # noqa: E402
from app.store import Store  # noqa: E402
from app.tools import TOOL_SCHEMAS, ToolContext, run_tool  # noqa: E402

PERSONA_PATH = Path(__file__).resolve().parents[1] / "personas" / "dajung.json"


@pytest.fixture()
def persona() -> Persona:
    return load_persona(PERSONA_PATH)


@pytest.fixture()
def store(tmp_path) -> Store:
    return Store(tmp_path / "test.sqlite3")


def make_session(store: Store, persona: Persona, phone="+15550100"):
    spoken: list[str] = []

    async def send(payload):
        if payload.get("type") == "text":
            spoken.append(payload["token"])

    async def sms(to, body):
        return True

    session = RelaySession(
        send=send,
        store=store,
        persona=persona,
        llm=StubLLM(),
        settings=Settings(),
        phone=phone,
        sms_sender=sms,
    )
    return session, spoken


# ---------------------------------------------------------------------------
# The book as data
# ---------------------------------------------------------------------------
def test_persona_book_map_is_complete(persona: Persona) -> None:
    assert persona.chapters_total == 40
    numbers = [chapter.number for chapter in persona.chapters]
    assert numbers == list(range(1, 41))
    for chapter in persona.chapters:
        assert chapter.title and chapter.date and chapter.place
        assert chapter.lead in {"dajung", "hannah"}
        assert chapter.scene
        # Facing chapters happen in the same week, so both sides exist.
        facing = persona.chapter(41 - chapter.number)
        assert facing is not None
    leads = [chapter.number for chapter in persona.chapters if chapter.lead == persona.lead]
    # The novel alternates sides: odd chapters are Da-jung's, even are Hannah's.
    assert leads == list(range(1, 41, 2))
    assert len(leads) >= 15  # Da-jung's own scenes, used as her clock


def test_persona_facts_are_gated(persona: Persona) -> None:
    ids = {fact.id for fact in persona.facts}
    assert {"mother-death", "night-truth", "ending", "sister"} <= ids
    her_scenes = {
        chapter.number for chapter in persona.chapters if chapter.lead == persona.lead
    }
    for fact in persona.facts:
        for number in list(fact.revealed_in) + list(fact.learned_in):
            assert 1 <= number <= persona.chapters_total
        # learned_in is expressed as one of her own scenes, since that is the
        # clock she is on (her scenes run in date order, 1 → 39).
        assert set(fact.learned_in) <= her_scenes
        if not fact.hidden:
            assert fact.label


# ---------------------------------------------------------------------------
# Reading position
# ---------------------------------------------------------------------------
def test_legacy_persona_schema_still_loads() -> None:
    # Older author files used a world-facts dict plus "spoilers" with a
    # single reveal_after_chapter. They must keep working.
    legacy = {
        "id": "miso",
        "display_name": "Miso",
        "chapters_total": 24,
        "facts": {"cast": "two sisters"},
        "spoilers": [
            {
                "id": "ending",
                "phrases": ["how does it end"],
                "reveal_after_chapter": 20,
                "deflection": "I haven't lived that yet.",
            }
        ],
    }
    persona = Persona.from_dict(legacy)
    assert persona.world["cast"] == "two sisters"
    assert persona.facts[0].revealed_in == (20,)
    early = ReadingPosition(5, FORWARD, 24)
    assert persona.guard("how does it end?", early)[0] == "I haven't lived that yet."
    late = ReadingPosition(21, FORWARD, 24)
    assert persona.guard("how does it end?", late)[2] is None


def test_reading_position_forward_and_backward() -> None:
    forward = ReadingPosition(chapter=5, direction=FORWARD, total=40)
    assert forward.is_read(1) and forward.is_read(5) and not forward.is_read(6)
    assert forward.read_chapters() == [1, 2, 3, 4, 5]

    backward = ReadingPosition(chapter=35, direction=BACKWARD, total=40)
    assert backward.is_read(40) and backward.is_read(35) and not backward.is_read(34)
    assert backward.read_chapters() == [35, 36, 37, 38, 39, 40]
    assert "35-40" in backward.describe()


def test_direction_and_chapter_from_speech() -> None:
    assert direction_from_speech("I'm reading from the back") == BACKWARD
    assert direction_from_speech("거꾸로 읽고 있어") == BACKWARD
    assert direction_from_speech("I started at the beginning") == FORWARD
    assert direction_from_speech("hello there") is None

    assert chapter_from_speech("I'm at chapter 12") == 12
    assert chapter_from_speech("chapter twelve") == 12
    assert chapter_from_speech("12장까지 읽었어") == 12
    assert chapter_from_speech("I'm at chapter 90") is None


def test_moment_follows_the_readers_direction(persona: Persona) -> None:
    forward = persona.moment(ReadingPosition(5, FORWARD, 40))
    assert forward is not None and forward.number == 5

    # Backward: the last Da-jung scene the reader saw is the nearest one above
    # their position.
    backward = persona.moment(ReadingPosition(12, BACKWARD, 40))
    assert backward is not None and backward.number == 13

    # Before any of her scenes appear there is no moment at all.
    assert persona.moment(ReadingPosition(40, BACKWARD, 40)) is None
    assert persona.moment(ReadingPosition(0, FORWARD, 40)) is None


# ---------------------------------------------------------------------------
# Spoiler guard
# ---------------------------------------------------------------------------
def test_spoiler_guard_blocks_before_reveal_forward(persona: Persona) -> None:
    position = ReadingPosition(3, FORWARD, 40)
    safe, fact, reason = persona.guard("She died in July, in Queens.", position)
    assert reason == "fact" and fact is not None and fact.id == "mother-death"
    assert "died" not in safe.lower()


def test_spoiler_guard_allows_after_reveal(persona: Persona) -> None:
    position = ReadingPosition(20, FORWARD, 40)
    safe, fact, reason = persona.guard("She died in July, in Queens.", position)
    assert reason is None and fact is None and safe.startswith("She died")


def test_spoiler_guard_respects_the_character_clock(persona: Persona) -> None:
    # Reading backward at 12 the reader has already read ch.39, so the fact is
    # in their book — but Da-jung on July 6 has not lived July 15 yet.
    position = ReadingPosition(12, BACKWARD, 40)
    safe, fact, reason = persona.guard("She died in July.", position)
    assert reason == "fact" and "died" not in safe.lower()


def test_spoiler_guard_blocks_a_borrowed_name_and_the_night(persona: Persona) -> None:
    early = ReadingPosition(4, FORWARD, 40)
    assert persona.guard("The nursing home calls her Sunny Suh.", early)[2] == "fact"
    assert persona.guard("Nobody pushed him. He stepped on the basket.", early)[2] == "fact"
    late = ReadingPosition(39, FORWARD, 40)
    assert persona.guard("Nobody pushed him. He stepped on the basket.", late)[2] is None


def test_guard_blocks_a_chapter_the_reader_has_not_reached(persona: Persona) -> None:
    position = ReadingPosition(5, FORWARD, 40)
    safe, fact, reason = persona.guard(
        "Come back when you get to chapter 30 and we'll talk.", position
    )
    assert reason == "future-chapter:30" and "30" not in safe
    # A chapter they have read is fine to mention.
    assert persona.guard("You're at chapter 5, then.", position)[2] is None


def test_guard_never_breaks_the_fourth_wall(persona: Persona) -> None:
    position = ReadingPosition(39, FORWARD, 40)
    for line in ("The author wrote me tired on purpose.", "This novel is about tomatoes."):
        safe, fact, reason = persona.guard(line, position)
        assert reason == "fact" and fact is not None and fact.id == "meta"
        assert "author" not in safe.lower() and "novel" not in safe.lower()


def test_guard_is_case_insensitive_and_passes_ordinary_lines(persona: Persona) -> None:
    position = ReadingPosition(5, FORWARD, 40)
    assert persona.guard("I LOCKED THE GATE.", position)[2] is None
    assert persona.guard("The teacher said she ate a tomato.", position)[2] is None


def test_apply_spoiler_guard_accepts_a_plain_chapter_number(persona: Persona) -> None:
    safe, fact = apply_spoiler_guard(persona, "She dies at the end.", 3)
    assert fact is not None and fact.id == "mother-death"
    safe, fact = apply_spoiler_guard(persona, "She dies at the end.", 20)
    assert fact is None and safe == "She dies at the end."


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def test_store_reader_memory_and_callbacks(store: Store) -> None:
    reader = store.get_or_create_reader("+15550100")
    assert reader.is_new and reader.progress_chapter == 0
    store.add_memory("+15550100", "They teach high school English.")
    store.update_reader("+15550100", progress_chapter=7, reading_direction="backward")
    due = store.schedule_callback("+15550100", 5, "chapter seven")
    assert due
    state = store.dump_reader("+15550100", total=40)
    assert state["reader"]["progress_chapter"] == 7
    assert state["reader"]["reading_direction"] == "backward"
    assert state["reading"]["read_chapters"] == "7-40"
    assert "high school English" in state["memories"][0]
    assert len(list(store.pending_callbacks("+15550100"))) == 1


def test_store_migrates_an_old_database(tmp_path) -> None:
    path = tmp_path / "legacy.sqlite3"
    raw = sqlite3.connect(path)
    raw.executescript(
        """
        CREATE TABLE readers (
            phone TEXT PRIMARY KEY,
            name TEXT,
            progress_chapter INTEGER NOT NULL DEFAULT 0,
            relationship TEXT NOT NULL DEFAULT 'stranger',
            return_calls INTEGER NOT NULL DEFAULT 0,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL
        );
        INSERT INTO readers VALUES ('+1555', NULL, 4, 'stranger', 0, 'x', 'x');
        """
    )
    raw.commit()
    raw.close()

    store = Store(path)  # migration runs on open
    reader = store.get_or_create_reader("+1555")
    assert reader.progress_chapter == 4
    assert reader.reading_direction == "forward"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def test_tools_write_through(store: Store) -> None:
    ctx = ToolContext(store=store, phone="+15550101", outbox=[], chapters_total=40)

    async def go():
        await run_tool("set_progress", {"chapter": 9, "direction": "backward"}, ctx)
        await run_tool("remember", {"fact": "Their mother also kept receipts."}, ctx)
        await run_tool("promise_callback", {"minutes": 3, "topic": "chapter ten"}, ctx)
        await run_tool("send_followup_text", {"message": "here you go", "url": "https://example.com"}, ctx)

    asyncio.run(go())
    state = store.dump_reader("+15550101", total=40)
    assert state["reader"]["progress_chapter"] == 9
    assert state["reader"]["reading_direction"] == "backward"
    assert state["memories"]
    assert state["pending_callbacks"]
    assert ctx.outbox and ctx.outbox[0]["to"] == "+15550101"


def test_set_progress_clamps_and_keeps_direction(store: Store) -> None:
    ctx = ToolContext(store=store, phone="+15550102", chapters_total=40)

    async def go():
        await run_tool("set_progress", {"chapter": 12, "direction": "backward"}, ctx)
        result = await run_tool("set_progress", {"chapter": 99}, ctx)
        assert result["chapter"] == 40 and result["direction"] == "backward"

    asyncio.run(go())


# ---------------------------------------------------------------------------
# Relay session (text transport)
# ---------------------------------------------------------------------------
def test_session_forward_turn_sets_progress(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona)

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA1", "from": "+15550100"})
        await session.on_message({"type": "prompt", "voicePrompt": "I'm at chapter 5", "last": True})

    asyncio.run(go())
    state = store.dump_reader("+15550100", total=40)
    assert state["reader"]["progress_chapter"] == 5
    assert state["reader"]["reading_direction"] == "forward"
    assert session.turns == 1
    assert "chapter 5" in "".join(spoken).lower()


def test_session_backward_turn_is_stored_and_spoken(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona, phone="+15550104")

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA4", "from": "+15550104"})
        await session.on_message(
            {
                "type": "prompt",
                "voicePrompt": "I'm at chapter 12, reading from the back",
                "last": True,
            }
        )

    asyncio.run(go())
    state = store.dump_reader("+15550104", total=40)
    assert state["reader"]["reading_direction"] == "backward"
    assert state["reading"]["read_chapters"] == "12-40"
    assert "from the back" in "".join(spoken).lower()
    # The prompt handed to the model carries the direction and her moment.
    prompt = session.engine.system_prompt()
    assert "reading from the back" in prompt
    assert "Chapter 13" in prompt


def test_session_blocks_spoiler_end_to_end(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona, phone="+15550102")

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA2", "from": "+15550102"})
        await session.on_message({"type": "prompt", "voicePrompt": "how does it end?", "last": True})

    asyncio.run(go())
    said = "".join(spoken).lower()
    assert session.spoiler_blocks == 1
    assert "dies" not in said
    deflections = {fact.deflection.lower() for fact in persona.facts if fact.deflection}
    assert said.strip() in deflections


def test_question_about_a_chapter_does_not_move_the_reader(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona, phone="+15550130")

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA30", "from": "+15550130"})
        await session.on_message({"type": "prompt", "voicePrompt": "I'm at chapter 5", "last": True})
        await session.on_message(
            {"type": "prompt", "voicePrompt": "what happens in chapter 30?", "last": True}
        )

    asyncio.run(go())
    assert store.dump_reader("+15550130", total=40)["reader"]["progress_chapter"] == 5


def test_session_ignores_partial_prompts(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona, phone="+15550103")

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA3", "from": "+15550103"})
        await session.on_message({"type": "prompt", "voicePrompt": "I'm at", "last": False})

    asyncio.run(go())
    assert session.turns == 0 and spoken == []


def test_session_counts_calls_and_greets_a_return(persona: Persona, store: Store) -> None:
    async def go():
        first, _ = make_session(store, persona, phone="+15550109")
        await first.on_message({"type": "setup", "callSid": "CA9", "from": "+15550109"})
        was_new_first = first.engine.was_new
        await first.close()
        second, _ = make_session(store, persona, phone="+15550109")
        await second.on_message({"type": "setup", "callSid": "CA10", "from": "+15550109"})
        return was_new_first, second.engine.was_new, second.engine.reader.return_calls, second.engine.greeting()

    was_new_first, was_new_second, calls, greeting = asyncio.run(go())
    assert was_new_first is True and was_new_second is False
    assert calls == 2
    assert greeting.endswith(persona.greeting_return)


def test_engine_records_a_stated_position_without_relying_on_the_model(
    persona: Persona, store: Store
) -> None:
    engine = ConversationEngine(
        store=store,
        persona=persona,
        llm=StubLLM(),
        settings=Settings(),
        phone="+15550120",
    )
    engine.begin()
    assert engine.hear_position("I'm at chapter 12, reading from the back")
    assert engine.position.chapter == 12
    assert engine.position.direction == BACKWARD
    # A chapter alone keeps the direction they already gave.
    assert engine.hear_position("sorry, I'm at chapter 14")
    assert engine.position.chapter == 14 and engine.position.direction == BACKWARD
    assert not engine.hear_position("how are you doing")
    # A question about a chapter must not move the reader.
    assert not engine.hear_position("what happens in chapter 30?")
    assert engine.position.chapter == 14


# ---------------------------------------------------------------------------
# Protocol helpers
# ---------------------------------------------------------------------------
def test_split_for_speech_keeps_words() -> None:
    text = "One two three four five six seven eight nine ten eleven twelve thirteen"
    chunks = split_for_speech(text, size=20)
    assert " ".join(chunks).split() == text.split()
    assert all(len(chunk) <= 21 for chunk in chunks)


def test_signature_round_trip() -> None:
    token = "secret"
    params = {"From": "+15550100", "To": "+15550199"}
    url = "https://example.com/voice"
    signature = twilio_signature(url, params, token)
    assert valid_signature(url, params, signature, token=token)
    assert not valid_signature(url, params, "wrong", token=token)


def test_tool_schemas_are_well_formed() -> None:
    names = [schema["name"] for schema in TOOL_SCHEMAS]
    assert names == [
        "get_reader_state",
        "set_progress",
        "remember",
        "promise_callback",
        "send_followup_text",
    ]
    for schema in TOOL_SCHEMAS:
        assert schema["parameters"]["type"] == "object"
    progress = next(s for s in TOOL_SCHEMAS if s["name"] == "set_progress")
    assert progress["parameters"]["properties"]["direction"]["enum"] == [
        "forward",
        "backward",
    ]


# ---------------------------------------------------------------------------
# The language of the caller
#
# She is a bilingual Korean character, and a live call caught her answering in
# Korean to a caller speaking English. The rule is in the prompt, and a reply
# that ignores it is asked for once more before it is spoken.
# ---------------------------------------------------------------------------
def test_the_system_prompt_holds_the_language_rule(persona: Persona, store: Store) -> None:
    reader = store.get_or_create_reader("+15550170")
    prompt = build_system_prompt(persona, reader, [], [], max_words=35)
    assert "LANGUAGE: the language of the caller's latest message" in prompt
    assert "answer only in English" in prompt
    assert "single word like \"yeah\"" in prompt


def test_an_english_turn_is_never_answered_in_korean(persona: Persona, store: Store) -> None:
    class BilingualLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.systems: list[str] = []

        async def reply(self, system, history):
            self.systems.append(system)
            self.calls += 1
            if self.calls == 1:
                return LLMReply(text="지금 짐 싸고 있어요. 왜요?")
            return LLMReply(text="I'm just packing a bag. What about you?")

    llm = BilingualLLM()
    engine = ConversationEngine(
        store=store, persona=persona, llm=llm, settings=Settings(), phone="+15550171"
    )

    result = asyncio.run(engine.respond("What are you doing?"))

    assert llm.calls == 2
    assert result.text == "I'm just packing a bag. What about you?"
    assert "the caller spoke English" in llm.systems[1]


def test_a_korean_turn_is_answered_in_korean(persona: Persona, store: Store) -> None:
    class BilingualLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def reply(self, system, history):
            self.calls += 1
            if self.calls == 1:
                return LLMReply(text="Fine. What's on your mind?")
            return LLMReply(text="지금 짐 싸고 있어요. 왜요?")

    llm = BilingualLLM()
    engine = ConversationEngine(
        store=store, persona=persona, llm=llm, settings=Settings(), phone="+15550172"
    )

    result = asyncio.run(engine.respond("뭐 하고 있어요?"))

    assert llm.calls == 2
    assert result.text == "지금 짐 싸고 있어요. 왜요?"


def test_a_reply_that_stays_wrong_is_still_spoken(persona: Persona, store: Store) -> None:
    class StubbornLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def reply(self, system, history):
            self.calls += 1
            return LLMReply(text="지금 짐 싸고 있어요.")

    llm = StubbornLLM()
    engine = ConversationEngine(
        store=store, persona=persona, llm=llm, settings=Settings(), phone="+15550173"
    )

    result = asyncio.run(engine.respond("What are you doing?"))

    assert llm.calls == 2  # one retry, then the caller is not left in silence
    assert result.text == "지금 짐 싸고 있어요."
