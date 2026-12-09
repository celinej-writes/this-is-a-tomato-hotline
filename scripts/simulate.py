"""Talk to the character from a terminal, without Twilio or an API key.

This is the fastest way to feel the conversation and to check that memory,
progress tracking and the spoiler guard work before a real phone call.

    python -m scripts.simulate                 # interactive
    python -m scripts.simulate --phone +821012345678
    python -m scripts.simulate --script "hello|I'm at chapter 5|how does it end|call me back in 2 minutes"

Every line you type is delivered as a Conversation Relay `prompt` message and the
character's reply is printed exactly as it would be spoken.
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


async def run(phone: str, script: list[str] | None) -> None:
    store = Store(settings.database_path)
    persona = load_persona(settings.persona_path)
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
    await session.on_message({"type": "setup", "callSid": "SIMULATED", "from": phone})
    print(f"\n{persona.display_name}: {persona.greeting}\n")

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

    await session.close(summary="simulated call")
    print("--- reader state ---")
    print(store.dump_reader(phone))
    if session.spoiler_blocks:
        print(f"(spoiler guard fired {session.spoiler_blocks} time(s))")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Character Hotline simulator")
    parser.add_argument("--phone", default="+821000000000", help="caller number to simulate")
    parser.add_argument("--script", help="pipe-separated lines to send instead of typing")
    args = parser.parse_args()
    script = args.script.split("|") if args.script else None
    asyncio.run(run(args.phone, script))


if __name__ == "__main__":
    main()
