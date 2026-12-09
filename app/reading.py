"""Reading position: where a caller is in a two-way (palindrome) novel.

*This Is a Tomato* can be read from either end. Reading forward (1 → 40),
Da-jung's scenes run forward in time and Hannah's run backward; reading
backward (40 → 1) it is the other way round. A character on the phone
therefore needs two things the old single-number `progress_chapter` could not
express:

1. **Which chapters the reader has actually read.** That is what may be
   spoken about. Forward: 1..N. Backward: N..40.
2. **Which of the character's own scenes the reader saw last.** That is the
   moment the character is speaking from. Forward it is the highest
   her-side chapter at or below the reader's position; backward it is the
   lowest one at or above it.

Everything here is pure and deterministic, so the spoiler guard can be tested
without a model or a phone line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

FORWARD = "forward"
BACKWARD = "backward"
DIRECTIONS = (FORWARD, BACKWARD)

_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40,
}

_BACKWARD_WORDS = (
    "backward", "backwards", "from the back", "back to front", "back-to-front",
    "in reverse", "reverse", "last chapter first", "from the end",
    "뒤에서", "거꾸로", "역방향", "뒤부터", "40에서", "마지막부터",
)
_FORWARD_WORDS = (
    "forward", "forwards", "from the front", "front to back", "front-to-back",
    "from the beginning", "at the beginning", "beginning", "start to finish",
    "앞에서", "정방향", "처음부터", "1에서", "앞부터",
)


def normalize_direction(value: Any) -> str:
    """Map free text ('from the back', '거꾸로', 'backward') to a direction."""
    text = str(value or "").strip().lower()
    if text in DIRECTIONS:
        return text
    for word in _BACKWARD_WORDS:
        if word in text:
            return BACKWARD
    return FORWARD


def direction_from_speech(text: str) -> str | None:
    """Return the direction a caller just described, or None if they did not."""
    lowered = (text or "").lower()
    for word in _BACKWARD_WORDS:
        if word in lowered:
            return BACKWARD
    for word in _FORWARD_WORDS:
        if word in lowered:
            return FORWARD
    return None


def chapter_from_speech(text: str, total: int = 40) -> int | None:
    """Find a chapter number a caller said ('chapter 12', '12장', 'chapter twelve')."""
    lowered = (text or "").lower()
    match = re.search(r"(?:chapter|chap\.?|ch\.?)\s*(\d{1,2})", lowered)
    if not match:
        match = re.search(r"(\d{1,2})\s*(?:장|챕터|번째)", lowered)
    if match:
        number = int(match.group(1))
        return number if 1 <= number <= total else None
    match = re.search(r"chapter\s+([a-z]+)", lowered)
    if match and match.group(1) in _WORD_NUMBERS:
        number = _WORD_NUMBERS[match.group(1)]
        return number if 1 <= number <= total else None
    return None


@dataclass(frozen=True)
class ReadingPosition:
    """One caller's place in the book."""

    chapter: int = 0
    direction: str = FORWARD
    total: int = 40

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", normalize_direction(self.direction))
        try:
            chapter = int(self.chapter)
        except (TypeError, ValueError):
            chapter = 0
        total = max(1, int(self.total or 1))
        object.__setattr__(self, "total", total)
        object.__setattr__(self, "chapter", max(0, min(chapter, total)))

    @property
    def started(self) -> bool:
        return self.chapter > 0

    def is_read(self, chapter: int) -> bool:
        """Has the reader read this chapter yet?"""
        if not self.started:
            return False
        if chapter < 1 or chapter > self.total:
            return False
        if self.direction == FORWARD:
            return chapter <= self.chapter
        return chapter >= self.chapter

    def read_chapters(self) -> list[int]:
        if not self.started:
            return []
        if self.direction == FORWARD:
            return list(range(1, self.chapter + 1))
        return list(range(self.chapter, self.total + 1))

    def unread_chapters(self) -> list[int]:
        read = set(self.read_chapters())
        return [n for n in range(1, self.total + 1) if n not in read]

    def any_read(self, chapters: Iterable[int]) -> bool:
        return any(self.is_read(int(c)) for c in chapters)

    def range_label(self, chapters: Iterable[int]) -> str:
        """'3-9, 14' — compact form used in the prompt."""
        numbers = sorted({int(c) for c in chapters})
        if not numbers:
            return "none"
        spans: list[str] = []
        start = prev = numbers[0]
        for number in numbers[1:]:
            if number == prev + 1:
                prev = number
                continue
            spans.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = number
        spans.append(str(start) if start == prev else f"{start}-{prev}")
        return ", ".join(spans)

    def describe(self) -> str:
        if not self.started:
            return "has not started the book"
        read = self.range_label(self.read_chapters())
        if self.direction == FORWARD:
            return (
                f"chapter {self.chapter} of {self.total}, reading forward "
                f"(1 → {self.total}); read {read}"
            )
        return (
            f"chapter {self.chapter} of {self.total}, "
            f"reading backward ({self.total} → 1); read {read}"
        )

    def prompt_line(self) -> str:
        if not self.started:
            return (
                "They have not told you where they are in the book. Ask early, "
                "in character, and do not assume they have read anything."
            )
        if self.direction == FORWARD:
            return (
                f"They are at chapter {self.chapter} of {self.total} and reading "
                f"from the front (1 → {self.total}). They have read chapters "
                f"{self.range_label(self.read_chapters())}; they have not read "
                f"{self.range_label(self.unread_chapters())}."
            )
        return (
            f"They are at chapter {self.chapter} of {self.total} and reading from "
            f"the back ({self.total} → 1). They have read chapters "
            f"{self.range_label(self.read_chapters())}; they have not read "
            f"{self.range_label(self.unread_chapters())}."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chapter": self.chapter,
            "direction": self.direction,
            "total": self.total,
            "started": self.started,
            "read_chapters": self.range_label(self.read_chapters()),
            "unread_chapters": self.range_label(self.unread_chapters()),
        }


def character_moment(
    chapters: list[dict[str, Any]],
    lead: str,
    position: ReadingPosition,
) -> dict[str, Any] | None:
    """The last scene of this character that the reader has seen.

    `chapters` is the book's chapter map; entries carry ``chapter`` and
    ``lead`` (whose side of the story the scene is on).
    Returns None when the reader has not seen the character yet.
    """
    mine = [c for c in chapters if str(c.get("lead", "")).lower() == lead.lower()]
    if not mine:
        return None
    if not position.started:
        return None
    if position.direction == FORWARD:
        seen = [c for c in mine if int(c["chapter"]) <= position.chapter]
        if not seen:
            return None
        return max(seen, key=lambda c: int(c["chapter"]))
    seen = [c for c in mine if int(c["chapter"]) >= position.chapter]
    if not seen:
        return None
    return min(seen, key=lambda c: int(c["chapter"]))
