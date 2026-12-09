"""Talk to the character from a terminal, without Twilio or an API key.

This is the fastest way to feel the conversation and to check that reading
direction, memory, progress tracking and the spoiler guard work before a real
call.

    python -m scripts.simulate                       # interactive
    python -m scripts.simulate --direction backward --chapter 12
    python -m scripts.simulate --phone +821012345678
    python -m scripts.simulate --script "hello|I'm at chapter 5|how does it end|call me back in 2 minutes"

Every line you type is delivered as a Conversation Relay `prompt` message and the
character's reply is printed exactly as it would be spoken. The same engine also
runs the WebRTC/Media Streams path, so what you hear here is what a caller hears.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.llm import build_llm  # noqa: E402
from app.persona import load_persona  # noqa: E402
from app.relay import RelaySession  # noqa: E402
from app.store import Store  # noqa: E402
from app.tools import TOOL_SCHEMAS  # noqa: E402


def describe(session: RelaySession) -> str:
    persona = session.engine.persona
    position = session.engine.position
    moment = persona.moment(position)
    where = f"[{position.describe()}]"
    if moment is not None:
        where += f" your moment: ch.{moment.number} {moment.date}"
    elif persona.chapters and position.started:
        where += " your moment: before chapter 1"
    return where


async def run(
    phone: str,
    script: list[str] | None,
    direction: str,
    chapter: int,
    persona_path: str | None,
) -> None:
    store = Store(settings.database_path)
    persona = load_persona(persona_path or settings.persona_path)
    llm = build_llm(settings, TOOL_SCHEMAS)
    spoken: list[str] = []

    async def send(payload: dict) -> None:
        if payload.get("type") == "text":
            spoken.append(payload["token"])

    session = RelaySession(
        send=send,
        store=store,
        persona=persona,
        llm=llm,
        settings=settings,
        phone=phone,
    )
    if chapter or direction != "forward":
        store.update_reader(phone, progress_chapter=chapter, reading_direction=direction)
        session.engine.refresh()
    await session.on_message({"type": "setup", "callSid": "SIMULATED", "from": phone})
    print(f"\n{persona.display_name}: {session.engine.greeting()}\n")
    print(f"({describe(session)})\n")

    def flush() -> None:
        if spoken:
            print(f"{persona.display_name}: {''.join(spoken).strip()}\n")
            spoken.clear()

    if script:
        for line in script:
            print(f"you: {line}")
            await session.on_message({"type": "prompt", "voicePrompt": line, "last": True})
            flush()
    else:
        while True:
            try:
                line = input("you: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line in {"exit", "quit"}:
                break
            if not line:
                continue
            await session.on_message({"type": "prompt", "voicePrompt": line, "last": True})
            flush()
            print(f"({describe(session)})\n")

    await session.close(summary="simulated call")
    print("--- reader state ---")
    print(store.dump_reader(phone, total=persona.chapters_total))
    if session.spoiler_blocks:
        print(f"(spoiler guard fired {session.spoiler_blocks} time(s))")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Character Hotline simulator")
    parser.add_argument("--phone", default="+821000000000", help="caller number to simulate")
    parser.add_argument("--script", help="pipe-separated lines to send instead of typing")
    parser.add_argument(
        "--direction",
        default="forward",
        choices=["forward", "backward"],
        help="where the reader started: forward = 1→40, backward = 40→1",
    )
    parser.add_argument("--chapter", type=int, default=0, help="chapter the reader is at (0-40)")
    parser.add_argument("--persona", help="path to a persona JSON (default: settings)")
    args = parser.parse_args()
    script = args.script.split("|") if args.script else None
    asyncio.run(run(args.phone, script, args.direction, args.chapter, args.persona))


if __name__ == "__main__":
    main()
