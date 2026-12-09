"""End-to-end checks that run without Twilio, an API key, or the network.

    pip install -r requirements-dev.txt
    pytest -q
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings  # noqa: E402
from app.llm import StubLLM  # noqa: E402
from app.main import twilio_signature, valid_signature  # noqa: E402
from app.persona import Persona, apply_spoiler_guard, load_persona  # noqa: E402
from app.relay import RelaySession, split_for_speech  # noqa: E402
from app.store import Store  # noqa: E402
from app.tools import TOOL_SCHEMAS, ToolContext, run_tool  # noqa: E402

PERSONA_PATH = Path(__file__).resolve().parents[1] / "personas" / "miso.json"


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


def test_split_for_speech_keeps_words() -> None:
    text = "One two three four five six seven eight nine ten eleven twelve thirteen"
    chunks = split_for_speech(text, size=20)
    assert " ".join(chunks).split() == text.split()
    assert all(len(chunk) <= 21 for chunk in chunks)


def test_store_reader_memory_and_callbacks(store: Store) -> None:
    reader = store.get_or_create_reader("+15550100")
    assert reader.is_new and reader.progress_chapter == 0
    store.add_memory("+15550100", "They teach high school English.")
    store.update_reader("+15550100", progress_chapter=7)
    due = store.schedule_callback("+15550100", 5, "chapter seven")
    assert due
    state = store.dump_reader("+15550100")
    assert state["reader"]["progress_chapter"] == 7
    assert "high school English" in state["memories"][0]
    assert len(list(store.pending_callbacks("+15550100"))) == 1


def test_spoiler_guard_blocks_early_reveal(persona: Persona) -> None:
    safe, rule = apply_spoiler_guard(persona, "She dies at the end.", progress_chapter=3)
    assert rule is not None and rule.id == "mother-death"
    assert "dies" not in safe.lower()

    safe, rule = apply_spoiler_guard(persona, "She dies at the end.", progress_chapter=20)
    assert rule is None and safe == "She dies at the end."


def test_tools_write_through(persona: Persona, store: Store) -> None:
    ctx = ToolContext(store=store, phone="+15550101", outbox=[])

    async def go():
        await run_tool("set_progress", {"chapter": 9}, ctx)
        await run_tool("remember", {"fact": "Their mother also kept receipts."}, ctx)
        await run_tool("promise_callback", {"minutes": 3, "topic": "chapter ten"}, ctx)
        await run_tool("send_followup_text", {"message": "here you go", "url": "https://example.com"}, ctx)

    asyncio.run(go())
    state = store.dump_reader("+15550101")
    assert state["reader"]["progress_chapter"] == 9
    assert state["memories"]
    assert state["pending_callbacks"]
    assert ctx.outbox and ctx.outbox[0]["to"] == "+15550101"


def test_session_runs_tool_then_speaks(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona)

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA1", "from": "+15550100"})
        await session.on_message({"type": "prompt", "voicePrompt": "I'm at chapter 5", "last": True})

    asyncio.run(go())
    state = store.dump_reader("+15550100")
    assert state["reader"]["progress_chapter"] == 5
    assert session.turns == 1
    assert spoken and "chapter 5" in "".join(spoken).lower()


def test_session_blocks_spoiler_end_to_end(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona, phone="+15550102")

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA2", "from": "+15550102"})
        await session.on_message({"type": "prompt", "voicePrompt": "how does it end?", "last": True})

    asyncio.run(go())
    said = "".join(spoken).lower()
    assert session.spoiler_blocks == 1
    assert "dies" not in said
    deflections = {rule.deflection.lower() for rule in persona.spoilers}
    assert said.strip() in deflections


def test_session_ignores_partial_prompts(persona: Persona, store: Store) -> None:
    session, spoken = make_session(store, persona, phone="+15550103")

    async def go():
        await session.on_message({"type": "setup", "callSid": "CA3", "from": "+15550103"})
        await session.on_message({"type": "prompt", "voicePrompt": "I'm at", "last": False})

    asyncio.run(go())
    assert session.turns == 0 and spoken == []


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
