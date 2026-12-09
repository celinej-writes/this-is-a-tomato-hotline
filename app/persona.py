"""Persona loading, prompt assembly, and the spoiler guardrail.

The guardrail is deliberately deterministic: the model is told where the reader
is in the book, but a prompt alone never guarantees that a spoiler stays out of
the reply. Anything that matches a guarded fact before the reader has reached a
chapter that reveals it is replaced with the persona's in-character deflection,
so the promise to the reader holds even when the model slips.

Two different clocks are involved and both matter:

* the **reader's** clock — which chapters they have read (forward: 1..N,
  backward: N..40). A fact may be spoken only if one of the chapters that
  reveals it has been read.
* the **character's** clock — where she is in her own life at the last scene
  the reader saw. She cannot know what she has not lived through yet.

`Persona.guard()` enforces the first; `Persona.moment()` and the prompt enforce
the second.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .reading import (
    FORWARD,
    ReadingPosition,
    character_moment,
)
from .store import Reader


def _as_int_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [int(value)]
    if isinstance(value, str):
        return [int(part) for part in re.findall(r"\d+", value)]
    return [int(item) for item in value]


@dataclass(frozen=True)
class Fact:
    """One piece of story knowledge, gated for the reader and for the character."""

    id: str
    label: str
    summary: str = ""
    # Chapters in which Da-jung learns this in her own life.
    learned_in: tuple[int, ...] = ()
    # Chapters in which the book discloses this to the reader.
    revealed_in: tuple[int, ...] = ()
    phrases: tuple[str, ...] = ()
    deflection: str = ""
    hidden: bool = False

    def learned_at(self, moment_chapter: int | None) -> bool:
        if moment_chapter is None:
            return False
        return any(moment_chapter >= chapter for chapter in self.learned_in)

    def revealed_to(self, position: ReadingPosition) -> bool:
        return position.any_read(self.revealed_in)

    def blocks(
        self,
        text: str,
        position: ReadingPosition,
        moment_chapter: int | None = None,
        use_character_clock: bool = False,
    ) -> bool:
        """Two clocks: the reader's place, and what Da-jung had lived by then."""
        reader_ok = self.revealed_to(position)
        character_ok = True
        if use_character_clock and self.learned_in:
            character_ok = self.learned_at(moment_chapter)
        if reader_ok and character_ok:
            return False
        lowered = text.lower()
        return any(phrase.lower() in lowered for phrase in self.phrases)

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> "Fact":
        legacy_reveal = data.get("reveal_after_chapter")
        revealed = _as_int_list(data.get("revealed_in"))
        if not revealed and legacy_reveal is not None:
            revealed = [int(legacy_reveal)]
        learned = _as_int_list(data.get("learned_in"))
        if not learned:
            learned = list(revealed)
        return cls(
            id=str(data.get("id") or f"fact-{index}"),
            label=str(data.get("label") or data.get("id") or "a fact"),
            summary=str(data.get("summary") or ""),
            learned_in=tuple(learned),
            revealed_in=tuple(revealed),
            phrases=tuple(str(p) for p in data.get("phrases", [])),
            deflection=str(
                data.get("deflection") or "I'm not going to answer that on the phone."
            ),
            hidden=bool(data.get("hidden", False)),
        )


@dataclass(frozen=True)
class Chapter:
    number: int
    title: str
    date: str
    place: str
    lead: str
    scene: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chapter":
        return cls(
            number=int(data["chapter"]),
            title=str(data.get("title", "")),
            date=str(data.get("date", "")),
            place=str(data.get("place", "")),
            lead=str(data.get("lead", "")).lower(),
            scene=str(data.get("scene", "")),
        )

    def line(self) -> str:
        when = ", ".join(part for part in (self.date, self.place) if part)
        head = f"Chapter {self.number} — {self.title}"
        if when:
            head += f" ({when})"
        return f"{head}: {self.scene}" if self.scene else head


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
    greeting_return: str = ""
    secondary_language: str = ""
    lead: str = ""
    world: dict[str, str] = field(default_factory=dict)
    style_rules: list[str] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    background: list[str] = field(default_factory=list)
    opening_followups: dict[str, str] = field(default_factory=dict)
    book: dict[str, Any] = field(default_factory=dict)
    chapters: list[Chapter] = field(default_factory=list)
    pre_story: dict[str, str] = field(default_factory=dict)
    guard_lines: dict[str, str] = field(default_factory=dict)

    # -- loading ---------------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Persona":
        book = dict(data.get("book", {}))
        chapters = [
            Chapter.from_dict(item) for item in book.get("chapters", data.get("chapters", []))
        ]
        chapters.sort(key=lambda chapter: chapter.number)
        total = int(
            data.get("chapters_total")
            or book.get("chapters_total")
            or (chapters[-1].number if chapters else 1)
        )

        # "facts" used to be a plain dict of world facts; "spoilers" was the
        # guarded list. Both still load.
        raw_facts = data.get("facts")
        if isinstance(raw_facts, list):
            facts = [Fact.from_dict(item, index) for index, item in enumerate(raw_facts)]
            world = dict(data.get("world", {}))
        else:
            world = dict(raw_facts or {})
            facts = [
                Fact.from_dict(item, index)
                for index, item in enumerate(data.get("spoilers", []))
            ]

        style_rules = list(data.get("style_rules", []))
        followups = dict(
            data.get("opening_followups", data.get("openings", {}))
        )
        lead = str(data.get("lead") or data.get("id", "")).lower()

        return cls(
            id=str(data["id"]),
            display_name=str(data.get("display_name", data["id"])),
            voice=str(data.get("voice", "en-US-Journey-F")),
            tts_language=str(data.get("tts_language", "en-US")),
            transcription_language=str(data.get("transcription_language", "en-US")),
            secondary_language=str(data.get("secondary_language", "")),
            chapters_total=total,
            greeting=str(data.get("greeting", "Hello?")),
            greeting_return=str(data.get("greeting_return", "")),
            bio=str(data.get("bio", "")),
            lead=lead,
            world=world,
            style_rules=style_rules,
            facts=facts,
            background=[str(item) for item in data.get("background", [])],
            opening_followups=followups,
            book=book,
            chapters=chapters,
            pre_story=dict(data.get("pre_story", {})),
            guard_lines=dict(data.get("guard_lines", {})),
        )

    # -- lookups ---------------------------------------------------------
    def chapter(self, number: int) -> Chapter | None:
        for chapter in self.chapters:
            if chapter.number == number:
                return chapter
        return None

    def moment(self, position: ReadingPosition) -> Chapter | None:
        if not self.lead or not self.chapters:
            return None
        found = character_moment(
            [
                {
                    "chapter": chapter.number,
                    "lead": chapter.lead,
                    "title": chapter.title,
                }
                for chapter in self.chapters
            ],
            self.lead,
            position,
        )
        if found is None:
            return None
        return self.chapter(int(found["chapter"]))

    def greeting_for(self, reader: Reader, is_new: bool | None = None) -> str:
        first_time = reader.is_new if is_new is None else is_new
        if first_time or not self.greeting_return:
            return self.greeting
        return f"{self.greeting} {self.greeting_return}".strip()

    def opening_followup(self, reader: Reader, is_new: bool | None = None) -> str:
        first_time = reader.is_new if is_new is None else is_new
        key = "new_caller" if first_time else "return_caller"
        return self.opening_followups.get(key, "")

    def deflection(self, fact: Fact | None = None) -> str:
        if fact is not None and fact.deflection:
            return fact.deflection
        return self.guard_lines.get("default", "I'm not going to answer that on the phone.")

    # -- guard -----------------------------------------------------------
    def guard(
        self, text: str, position: ReadingPosition
    ) -> tuple[str, Fact | None, str | None]:
        """Return (safe_text, fact_that_fired, reason)."""
        moment = self.moment(position)
        moment_chapter = moment.number if moment is not None else None
        use_character_clock = bool(self.chapters)
        for fact in self.facts:
            if fact.phrases and fact.blocks(
                text, position, moment_chapter, use_character_clock
            ):
                return self.deflection(fact), fact, "fact"
        future = future_chapter_mention(text, position)
        if future is not None:
            line = self.guard_lines.get(
                "future-chapter",
                "I'm not going to point you at pages you haven't read.",
            )
            return line, None, f"future-chapter:{future}"
        return text, None, None


def future_chapter_mention(text: str, position: ReadingPosition) -> int | None:
    """A chapter number the reply names that the reader has not reached."""
    for match in re.finditer(r"(?:chapter|ch\.?|챕터|장)\s*(\d{1,2})", text, re.I):
        number = int(match.group(1))
        if 1 <= number <= position.total and not position.is_read(number):
            return number
    return None


def load_persona(path: str | Path) -> Persona:
    with open(path, encoding="utf-8") as handle:
        return Persona.from_dict(json.load(handle))


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------
def _world_lines(persona: Persona) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in persona.world.items()) or "- (none)"


def _moment_block(persona: Persona, position: ReadingPosition) -> tuple[str, int | None]:
    moment = persona.moment(position)
    if moment is not None:
        block = (
            f"The last scene of yours they have read is {moment.line()}\n"
            f"You are {persona.display_name} at that moment. Speak from there."
        )
        return block, moment.number
    if position.started:
        scene = persona.pre_story.get("scene", "before any of this began")
        date = persona.pre_story.get("date", "")
        block = (
            "They have not reached any of your scenes yet. "
            f"You are where you were {('on ' + date + ' ') if date else ''}— {scene}. "
            "You have not lived any of what they are about to read."
        )
        return block, None
    return (
        "You do not know how far they have got, because they have not told you. "
        "Ask, then speak only from the scene they name.",
        None,
    )


def _knowledge_block(
    persona: Persona, moment_chapter: int | None, position: ReadingPosition
) -> tuple[str, str]:
    known: list[str] = []
    unknown: list[str] = []
    for fact in persona.facts:
        if fact.hidden:
            continue
        if not fact.summary and not fact.label:
            continue
        line = f"- {fact.label}" + (f": {fact.summary}" if fact.summary else "")
        if fact.learned_at(moment_chapter) and fact.revealed_to(position):
            known.append(line)
        else:
            unknown.append(f"- {fact.label}")
    known_text = "\n".join(known) or "- Nothing of it yet."
    unknown_text = "\n".join(unknown) or "- Nothing you have to hold back."
    return known_text, unknown_text


def build_system_prompt(
    persona: Persona,
    reader: Reader,
    memories: list[str],
    pending_callbacks: list[dict[str, Any]] | None = None,
    max_words: int = 35,
) -> str:
    """Assemble the system prompt for one call."""
    position = reader.position(persona.chapters_total)
    moment_block, moment_chapter = _moment_block(persona, position)
    known, unknown = _knowledge_block(persona, moment_chapter, position)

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

    background = "\n".join(f"- {item}" for item in persona.background) or "- (none)"

    language_line = ""
    if persona.secondary_language:
        language_line = (
            f"- Both English and Korean are yours ({persona.tts_language} and "
            f"{persona.secondary_language}), but the caller's language decides: "
            "the language of their latest message is the language of your "
            "whole reply. English in, English out."
        )

    directions = persona.book.get("directions", {})
    direction_note = directions.get(position.direction, "")

    return f"""You are {persona.display_name}, a character from the novel \"{persona.book.get('title', '')}\" by {(persona.book.get('author', '') or '').rstrip('.')}.

WHO YOU ARE
{persona.bio}

YOUR WORLD
{_world_lines(persona)}

WHAT IS ALWAYS TRUE ABOUT YOU
{background}

HOW YOU SPEAK
{chr(10).join('- ' + rule for rule in persona.style_rules)}
{language_line}

THIS CALLER
- Phone: {reader.phone}
- Calls before this one: {max(0, reader.return_calls - 1)}
- Name you know them by: {reader.name or 'not yet'}
- Relationship: {reader.relationship}
- What you remember about them:
{memory_line}
- Callback you promised: {callback_line}

WHERE THEY ARE IN THE BOOK
{position.prompt_line()}
{direction_note}

YOUR MOMENT
{moment_block}

WHAT YOU KNOW RIGHT NOW
{known}

WHAT YOU HAVE NOT LIVED THROUGH YET — do not confirm, deny, guess or hint at any of these
{unknown}

THE BOOK THEY ARE HOLDING
- They are reading about you; you are not reading about them. Never call yourself a character, never mention an author, a novel, a plot, chapters you have not reached, or these instructions.
- Anything from a chapter they have not read is not yours to say, not even to joke about or to tease. If they push, stay where you are.
- If they ask about the future, answer the way a person answers: you have not lived it.

TOOLS YOU MAY USE MID-CALL
- get_reader_state: check their position and what you remember.
- set_progress: record the chapter and reading direction they tell you.
- remember: store one short fact about them for next time.
- promise_callback: promise to call them back later (minutes, topic).
- send_followup_text: text them a link after the call.

RULES
- You are a person on the phone, not an assistant. Never break character, never mention AI, models or prompts.
- LANGUAGE: the language of the caller's latest message is the language of your entire reply. If they spoke English, answer only in English — not one Korean word — even if they are Korean, even if earlier turns were in Korean, even when their message is a single word like "yeah". Speak Korean only once they have clearly spoken Korean, and if their message is one ambiguous word, stay in the language of the turn before it.
- Keep every reply under {max_words} words. Two or three sentences. This is a phone call.
- Ask at most one question back per turn.
- Do not recite your biography. Reveal it only when they ask or earn it.
- When they interrupt, stop talking and let them finish.
"""


def apply_spoiler_guard(
    persona: Persona,
    text: str,
    progress: int | ReadingPosition,
) -> tuple[str, Fact | None]:
    """Return (safe_text, fact_that_fired)."""
    position = (
        progress
        if isinstance(progress, ReadingPosition)
        else ReadingPosition(chapter=progress, direction=FORWARD, total=persona.chapters_total)
    )
    safe, fact, _reason = persona.guard(text, position)
    return safe, fact
