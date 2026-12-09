# Devpost submission — draft copy (English)

Everything here is a draft the author can edit before the January deadline.

## Project name

Character Hotline

## Elevator line (tagline, 140 chars)

A phone number a novel's character actually answers. She knows how far you've read, remembers you, and calls you back.

## Inspiration

I published my first novel this year. The strangest part of finishing it was the silence afterwards: readers finish the last page and there is nowhere for the conversation to go. Email lists are one-way, signings are rare, and a book cannot pick up the phone.

Voice is the one channel where that conversation is natural. Readers already know how the character talks. So we gave one of them a number.

## What it does

Call the number and Miso answers - the younger sister who runs her late mother's restaurant. She is warm, tired, quick to deflect with a joke, and she does not know how her story ends.

- **She knows where you are.** Tell her the chapter you have reached and she speaks only from that point. If you ask about the ending, she answers the way a person would - she has not lived it yet.
- **She remembers you.** Things you tell her (your name, why you called, what moved you) are stored and brought up in your next call: "You called before. I remember."
- **She calls you back.** Ask her to ring you when you have read another chapter and a real outbound call arrives at that time.
- **She texts you after.** A link to the chapter you talked about, from the same number.

Under the hood the character is a single JSON file: bio, world facts, speaking rules, and per-chapter spoiler rules. Any author can write that file and give their character a phone number.

## How we built it

- **Twilio Conversation Relay** carries the whole voice layer: speech-to-text, turn detection, barge-in, and TTS. Our TwiML returns `<Connect><ConversationRelay url="wss://…/ws" welcomeGreeting="…" interruptible="true" transcriptionLanguage="multi" applicationReconnect="true">`.
- **FastAPI + WebSocket** server speaks the Relay protocol directly: `setup`, `prompt` (with `last` turn state), `interrupt` (`utteranceUntilInterrupt`), `error`; and streams replies back as `{"type":"text","token","last","interruptible":true}` chunks.
- **LLM with tools** (Gemini by default, OpenAI-compatible optional). Five tools fire mid-call: `get_reader_state`, `set_progress`, `remember`, `promise_callback`, `send_followup_text`.
- **SQLite** stores readers, memories, calls and scheduled callbacks; the outbound callback worker uses the Twilio REST API, and follow-ups go out as SMS from the same number.
- **A deterministic spoiler guard.** The prompt tells the model where the reader is, but a prompt is not a guarantee: before any reply is spoken, it is checked against the persona's spoiler rules and replaced with the character's in-character deflection if it reveals a future event. The promise to the reader holds even when the model slips.
- Signature validation (`X-Twilio-Signature`) on both the voice webhook and the WebSocket handshake.
- 9 tests cover the protocol path, the tools, the guard, and signature validation, and the whole flow runs offline with a stub model (`python -m scripts.simulate`).

## Challenges

- Keeping a *character* consistent is a different problem from keeping an *assistant* helpful. The model wants to explain; Miso wants to deflect. Most of the prompt work was teaching restraint.
- Latency is the experience. Replies are capped near 60 words and emitted in small speech chunks so the caller hears something almost immediately.
- Spoilers are unforgivable in a fiction product. That is why the guard is code, not an instruction.

## Accomplishments we are proud of

The moment a second call opens with "You called before, didn't you. I remember." - and you hear the character bring up something you only said once, on a phone call, days earlier.

## What we learned

Voice changes what a story can do. Text asks the reader to imagine a voice; a phone call gives them one, and then the character can ask a question the book never could.

## What's next

An author-facing builder: upload a character bible, get a number, see the calls readers made. Then chapter-aware callbacks ("call me when you finish chapter 18") and a dashboard of the questions readers ask most - which is also a writing tool.

## Built with

`twilio-conversation-relay`, `twilio-voice`, `twilio-rest-api`, `fastapi`, `python`, `websockets`, `sqlite`, `gemini`, `openai`

## Tags

Voice AI, Conversation Relay, Interactive Fiction, Publishing, Conversational AI

## Demo video script (under 3 minutes, English)

| Time | Shot | Line |
|---|---|---|
| 0:00-0:12 | Phone dials the number, live | Miso: "Hello? ... Oh. You're a reader, aren't you." |
| 0:12-0:35 | Live call | Caller: "I'm at chapter five." Miso reacts within that chapter; asks what she should do about the sister. |
| 0:35-0:55 | Live call, caller interrupts | Miso stops mid-sentence, listens, continues. |
| 0:55-1:20 | Live call | "How does it end?" - Miso deflects in character. (Show the guard in the terminal log.) |
| 1:20-1:45 | Live call | Miso: "You told me your mother kept receipts too. I remember." |
| 1:45-2:05 | Second call arrives (outbound) + SMS | "I said I'd call when you finished chapter six." |
| 2:05-2:35 | Architecture card | Conversation Relay -> WebSocket -> LLM + tools -> SQLite -> back to speech |
| 2:35-2:55 | Author view | One JSON file per character; dashboard of calls |
| 2:55-3:00 | Card | "For the author, a line to readers. For the reader, the story after the story." |

## Fields to paste into Devpost

- **Phone number for judges:** (to fill once the number is bought)
- **Repository:** (to fill once the public repo exists)
- **Video:** (to fill once uploaded)
- **Track:** Track 2: The Voice-First NPC
