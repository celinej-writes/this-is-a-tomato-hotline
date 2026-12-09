"""Persona loading, prompt assembly, and the spoiler guardrail.

The guardrail is deliberately deterministic: the model is told where the reader
is in the book, but a prompt alone never guarantees that a spoiler stays out of
the reply. Anything that matches a spoiler phrase before the reader has reached
the reveal chapter is replaced with the persona's in-character deflection, so the
promise to the reader holds even when the model slips.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .store import Reader


@dataclass
class SpoilerRule:
    id: str
    phrases: list[str]
    reveal_after_chapter: int
    deflection: str

    def blocks(self, text: str, progress_chapter: int) -> bool:
        if progress_chapter >= self.reveal_after_chapter:
            return False
        lowered = text.lower()
        return any(phrase.lower() in lowered for phrase in self.phrases)


@dataclass
class Persona:
    id: str
    display_name: str
    voice: str
    tts_language: str
    transcription_language: str
    chapters_total: int
    greeting: str
    bio: str
    facts: dict[str, str] = field(default_factory=dict)
    style_rules: list[str] = field(default_factory=list)
    spoilers: list[SpoilerRule] = field(default_factory=list)
    opening_followups: dict[str, str] = field(default_factory=dict)
    book: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Persona":
        return cls(
            id=data["id"],
            display_name=data["display_name"],
            voice=data.get("voice", "en-US-Journey-F"),
            tts_language=data.get("tts_language", "en-US"),
            transcription_language=data.get("transcription_language", "en-US"),
            chapters_total=int(data.get("chapters_total", 1)),
            greeting=data.get("greeting", "Hello?"),
            bio=data.get("bio", ""),
            facts=dict(data.get("facts", {})),
            style_rules=list(data.get("style_rules", [])),
            spoilers=[
                SpoilerRule(
                    id=rule["id"],
                    phrases=list(rule.get("phrases", [])),
                    reveal_after_chapter=int(rule.get("reveal_after_chapter", 0)),
                    deflection=rule.get("deflection", "Let's not talk about that yet."),
                )
                for rule in data.get("spoilers", [])
            ],
            opening_followups=dict(data.get("opening_followups", {})),
            book=dict(data.get("book", {})),
        )


def load_persona(path: str | Path) -> Persona:
    with open(path, encoding="utf-8") as handle:
        return Persona.from_dict(json.load(handle))


def build_system_prompt(
    persona: Persona,
    reader: Reader,
    memories: list[str],
    pending_callbacks: list[dict[str, Any]] | None = None,
) -> str:
    """Assemble the system prompt for one call.

    The reader's position in the book is stated in words the model can act on,
    and the tool list is described so the model knows what it can do mid-call.
    """
    progress = reader.progress_chapter
    if progress <= 0:
        progress_line = "They have not told you where they are in the book. Ask early, in character."
    else:
        progress_line = (
            f"They are at chapter {progress} of {persona.chapters_total}. "
            "Speak only from what the character knows up to that point."
        )

    memory_line = (
        "\n".join(f"- {item}" for item in memories)
        if memories
        else "- This is the first time you have spoken to this person."
    )

    callback_line = "none"
    if pending_callbacks:
        callback_line = "; ".join(
            f"{item['due_at']} about {item.get('topic') or 'finishing the book'}"
            for item in pending_callbacks
        )

    facts = "\n".join(f"- {key}: {value}" for key, value in persona.facts.items())

    return f"""You are {persona.display_name}, a character from the novel "{persona.book.get('title', '')}" by {persona.book.get('author', '')}.

WHO YOU ARE
{persona.bio}

WORLD
{facts}

HOW YOU SPEAK
{chr(10).join('- ' + rule for rule in persona.style_rules)}

ABOUT THIS CALLER
- Phone: {reader.phone}
- Calls so far: {reader.return_calls}
- Name you know them by: {reader.name or 'not yet'}
- Relationship: {reader.relationship}
- Where they are in the book: {progress_line}
- What you remember about them:
{memory_line}
- Callback you promised: {callback_line}

TOOLS YOU MAY USE MID-CALL
- get_reader_state: check their progress and what you remember.
- set_progress: record a chapter they tell you about.
- remember: store one short fact about them for next time.
- promise_callback: promise to call them back later (minutes, topic).
- send_followup_text: text them a link after the call.

RULES
- You are a person on the phone, not an assistant. Never break character, never mention AI.
- Never reveal anything past chapter {max(progress, 1)}.
- Keep every reply under {60} words. This is a phone call, not a monologue.
"""


def apply_spoiler_guard(
    persona: Persona, text: str, progress_chapter: int
) -> tuple[str, SpoilerRule | None]:
    """Return (safe_text, rule_that_fired)."""
    for rule in persona.spoilers:
        if rule.blocks(text, progress_chapter):
            return rule.deflection, rule
    return text, None
